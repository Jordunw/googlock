"""Item <-> enemy-hero counters.

Two independent signals; a real hard counter should show up in both.

item_vs_hero_win   For item X and enemy hero B: state-adjusted effect of X in matches where B
                   is on the enemy team minus its effect where B is not. ("Phantom Strike is
                   worth +4% more when the enemy has Vindicta.") Counters are bought when B is
                   already fed, which team state does not show: on the with-B side X is compared
                   with other items bought against a B in the same state (souls share within its
                   team x K-D at the purchase tick).
item_vs_hero_kill  Kill-share rate ratio, standardized by hero and lane. Who a player kills depends on
                   their hero and lane (90% of kills before 10 min are on the lane opponent), so each
                   kill gets an expected chance of landing on each enemy from a choice model fitted on
                   all kills: P(victim = B | killer hero, enemy team) ~ w[killer hero, B] x
                   lane[phase] if B shares the killer's lane. Within each match x 5-minute stratum,
                   kills on B by players *holding* X (bought, not yet sold/upgraded) are compared with
                   kills by non-holders, each against its expected count (Mantel-Haenszel rate ratio,
                   expected counts as exposure). >1 = holders of X kill B more than their hero and lane
                   predict (offensive counter). Defensive version: deaths of holders caused by B, each
                   against P(killer = B | victim hero, enemy team, lane). <1 = X protects against B.

item_vs_hero_ttk   Time to kill (first damage to death) of the pair itself: do X's holders take longer to
                   die to B (defensive) / kill B faster (offensive) than X does against other heroes, beyond
                   B's general effect on everyone's time to kill. Residual log TTK after victim hero, killer
                   hero, time, bracket and the two players' souls; difference-in-differences per (X, B).

All computed once with (bracket, match_mode) as keys and rolled up to scopes.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..gamedata import GameData
from .common import Store, bh_fdr, eb_shrink_effect, scopes, z_pvalue

log = logging.getLogger("dla.analysis.counters")


def _rollup(df: pd.DataFrame, keys: list[str], sums: list[str], st: Store) -> pd.DataFrame:
    parts = []
    for sc in scopes(st.s):
        d = df
        if sc.bracket:
            d = d[d.bracket == sc.bracket]
        if sc.ranked_only:
            d = d[d.match_mode == "Ranked"]
        a = d.groupby(keys, as_index=False)[sums].sum()
        a["scope"] = sc.name
        parts.append(a)
    return pd.concat(parts, ignore_index=True)


def _design_effects(st: Store) -> dict[str, dict[int, float]]:
    """scope -> item -> design effect (match-clustered / model variance of the item's effect, >= 1)."""
    p = st.results / "item_effects.parquet"
    if not p.exists():
        return {}
    ie = pd.read_parquet(p)
    if "effect_se_cluster" not in ie:
        return {}
    ie["deff"] = (ie.effect_se_cluster / ie.effect_se_model).pow(2).clip(lower=1.0)
    return {s: dict(zip(g.item_id, g.deff)) for s, g in ie.groupby("scope")}


def b_state(st: Store, share_cuts: list[float], kd_cuts: list[float]):
    """bst: each player's state at each stats tick as one of 9 strata, 3 x souls share within its team
    (share_cuts) + K-D (kd_cuts): how fed an enemy is when someone buys against it."""
    st.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE bst AS
        WITH u AS (SELECT match_id, player_slot, team, unnest(stats_time_stamp_s)::INT t,
                          unnest(stats_net_worth)::DOUBLE nw, unnest(stats_kills)::DOUBLE k, unnest(stats_deaths)::DOUBLE d
                   FROM players_s),
        v AS (SELECT match_id, player_slot, t, k - d kd,
                     nw * 6 / greatest(sum(nw) OVER (PARTITION BY match_id, team, t), 1) - 1 share FROM u)
        SELECT match_id, player_slot, t,
               (CASE WHEN share < {share_cuts[0]} THEN 0 WHEN share < {share_cuts[1]} THEN 1 ELSE 2 END) * 3
               + CASE WHEN kd < {kd_cuts[0]} THEN 0 WHEN kd <= {kd_cuts[1]} THEN 1 ELSE 2 END bs
        FROM v""")


def item_vs_hero_win(st: Store, min_tier: int, min_n: int, share_cuts=(-0.06, 0.04), kd_cuts=(-1, 1)) -> pd.DataFrame:
    """Requires the `scored` table from items.run (same session).

    Effect of item X with enemy B present vs absent, where *each side has its own
    baseline*: X is compared with other items of the same tier bought at the same tick in
    matches with B as an enemy (resp. without B). Otherwise anything that shifts every
    residual in B's matches (e.g. a hero the state model under-rates late) would show up
    as every item "countering" B. With B, the baseline is also per B state stratum (bst):
    a counter bought because B is fed is compared with other items bought against a fed B, not
    with the average purchase (that would drag real counters toward zero / negative)."""
    b_state(st, list(share_cuts), list(kd_cuts))
    # residual sums at (bracket, mode, item, tier, tick[, enemy, B state]) grain; everything else in pandas
    fine_e = st.q(f"""
        SELECT s.bracket, s.match_mode, s.item_id, s.tier, s.tick, e.hero_id enemy_hero, coalesce(b.bs, 4) bs,
               count(*) n, sum(s.y - s.pe) s_res, sum(s.pe * (1 - s.pe)) s_var
        FROM scored s JOIN players_s e ON e.match_id = s.match_id AND e.team <> s.team
        LEFT JOIN bst b ON b.match_id = s.match_id AND b.player_slot = e.player_slot AND b.t = s.tick
        WHERE s.in_scope AND s.tier >= {min_tier}
        GROUP BY ALL
    """)
    st.con.execute("DROP TABLE bst")
    fine = st.q(f"""
        SELECT bracket, match_mode, item_id, tier, tick, count(*) n, sum(y - pe) s_res, sum(pe * (1 - pe)) s_var
        FROM scored WHERE in_scope AND tier >= {min_tier} GROUP BY ALL
    """)
    deffs = _design_effects(st)
    out = []
    for sc in scopes(st.s):
        fe, fa = fine_e, fine
        if sc.bracket:
            fe, fa = fe[fe.bracket == sc.bracket], fa[fa.bracket == sc.bracket]
        if sc.ranked_only:
            fe, fa = fe[fe.match_mode == "Ranked"], fa[fa.match_mode == "Ranked"]
        fs = fe.groupby(["item_id", "tier", "tick", "enemy_hero", "bs"], as_index=False)[["n", "s_res"]].sum()
        fe = fe.groupby(["item_id", "tier", "tick", "enemy_hero"], as_index=False)[["n", "s_res", "s_var"]].sum()
        fa = fa.groupby(["item_id", "tier", "tick"], as_index=False)[["n", "s_res", "s_var"]].sum()
        # with B: residual vs the baseline of all same-tier purchases at the tick against B in the same state
        bs = fs.groupby(["tier", "tick", "enemy_hero", "bs"], as_index=False)[["n", "s_res"]].sum()
        bs["base"] = bs.s_res / bs.n
        fs = fs.merge(bs[["tier", "tick", "enemy_hero", "bs", "base"]], on=["tier", "tick", "enemy_hero", "bs"])
        fs["rr_with"] = fs.s_res - fs.n * fs.base
        rw = fs.groupby(["item_id", "tier", "tick", "enemy_hero"], as_index=False).rr_with.sum()
        # without B: baseline per (tier, tick) over purchases in matches without B
        bw = fe.groupby(["tier", "tick", "enemy_hero"], as_index=False)[["n", "s_res"]].sum()
        ba = fa.groupby(["tier", "tick"], as_index=False)[["n", "s_res"]].sum()
        bw = bw.merge(ba, on=["tier", "tick"], suffixes=("", "_all"))
        bw["base_wo"] = (bw.s_res_all - bw.s_res) / (bw.n_all - bw.n).clip(lower=1)
        x = fe.merge(fa, on=["item_id", "tier", "tick"], suffixes=("", "_all"))
        x = x.merge(bw[["tier", "tick", "enemy_hero", "base_wo"]], on=["tier", "tick", "enemy_hero"])
        x = x.merge(rw, on=["item_id", "tier", "tick", "enemy_hero"])
        x["n_wo"] = x.n_all - x.n
        x["rr_wo"] = (x.s_res_all - x.s_res) - x.n_wo * x.base_wo
        x["var_wo"] = x.s_var_all - x.s_var
        g = x.groupby(["item_id", "enemy_hero"], as_index=False)[["n", "n_wo", "rr_with", "rr_wo", "s_var", "var_wo"]].sum()
        g["effect_with"] = g.rr_with / g.n
        g["effect_without"] = g.rr_wo / g.n_wo.clip(lower=1)
        g["delta"] = g.effect_with - g.effect_without
        # purchases in one match share its outcome: inflate by the item's design effect (cluster / model
        # variance of its overall effect in this scope, from the items stage)
        deff = g.item_id.map(deffs.get(sc.name, {})).fillna(1.0)
        g["delta_se"] = np.sqrt((g.s_var / g.n ** 2 + g.var_wo / g.n_wo.clip(lower=1) ** 2) * deff)
        g["delta_shrunk"], g["delta_shrunk_sd"], _ = eb_shrink_effect(g.delta, g.delta_se)
        g["p_value"] = z_pvalue(g.delta, g.delta_se)
        g["q_value"] = bh_fdr(g.p_value)
        g["scope"] = sc.name
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    df["low_sample"] = df.n < min_n
    return df.drop(columns=["rr_with", "rr_wo", "s_var", "var_wo", "n_wo"])


LANE_PHASES = (600, 1200)       # kill time classes for the same-lane effect: < 10 min, 10-20 min, later


def kill_events(st: Store, bucket_s: int):
    """kev: in-scope hero kills (no denies) with both parties' slot, hero, team and lane, the time bucket
    (stratum) and its lane phase (from the bucket's start, so constant within a stratum)."""
    b0, b1 = LANE_PHASES
    st.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE kev AS
        SELECT d.match_id, d.t, d.t // {bucket_s} tb,
               CASE WHEN (d.t // {bucket_s}) * {bucket_s} < {b0} THEN 0
                    WHEN (d.t // {bucket_s}) * {bucket_s} < {b1} THEN 1 ELSE 2 END phase,
               d.killer_slot, kp.hero_id killer_hero, kp.team killer_team, kp.assigned_lane killer_lane,
               d.victim_slot, vp.hero_id victim_hero, vp.team victim_team, vp.assigned_lane victim_lane,
               m.bracket, m.match_mode, d.time_to_kill_s ttk
        FROM deaths_s d JOIN matches_s m USING (match_id)
        JOIN players_s kp ON kp.match_id = d.match_id AND kp.player_slot = d.killer_slot
        JOIN players_s vp ON vp.match_id = d.match_id AND vp.player_slot = d.victim_slot
        WHERE m.in_scope AND kp.team <> vp.team
    """)
    st.con.execute("""
        CREATE OR REPLACE TEMP TABLE roster AS
        SELECT match_id, player_slot slot, hero_id, team, assigned_lane lane FROM players_s
    """)


def ttk_residuals(st: Store, sample_rows: int = 3_000_000, pair_lam: float = 50.0):
    """tt: in-scope hero kills with a time to kill, and r = log TTK minus what the matchup (victim hero x killer
    hero), the 5-minute bucket, bracket and the killer's / victim's souls (log ratio, last stats tick) predict.
    The matchup term matters: items are bought by particular heroes, so without it "holders of a spirit item die
    faster to Haze" would just be "spirit heroes die faster to Haze"; so does each hero's own curve over time
    (victim / killer hero x 5-minute bucket): late items are held late, when Haze's kills are faster and Shiv
    is harder to kill anyway. Base model: least squares, one-hot, victim and killer hero effects plus pair and
    hero x time deviations shrunk toward them (pair_lam); fitted on a hash sample of about sample_rows kills."""
    st.con.execute("""
        CREATE OR REPLACE TEMP TABLE nwt AS
        SELECT match_id, player_slot, unnest(stats_time_stamp_s)::INT t, unnest(stats_net_worth)::DOUBLE nw FROM players_s;
        CREATE OR REPLACE TEMP TABLE tt AS
        SELECT k.match_id, k.t, k.killer_slot, k.victim_slot, k.killer_hero, k.victim_hero, k.bracket, k.match_mode,
               least(k.t // 300, 9) tb, ln(k.ttk) y, coalesce(ln(greatest(a.nw, 1)) - ln(greatest(b.nw, 1)), 0) nwr
        FROM kev k
        ASOF LEFT JOIN nwt a ON a.match_id = k.match_id AND a.player_slot = k.killer_slot AND a.t <= k.t
        ASOF LEFT JOIN nwt b ON b.match_id = k.match_id AND b.player_slot = k.victim_slot AND b.t <= k.t
        WHERE k.ttk > 0;
        DROP TABLE nwt;
    """)
    n = st.con.execute("SELECT count(*) FROM tt").fetchall()[0][0]
    mod = max(1, n // sample_rows)
    d = st.q(f"SELECT y, victim_hero, killer_hero, tb, coalesce(bracket, 'none') bracket, nwr FROM tt WHERE hash(match_id) % {mod} = 0")
    d["pair"] = d.victim_hero.astype(np.int64) * 100000 + d.killer_hero.astype(np.int64)
    d["vtb"] = d.victim_hero.astype(np.int64) * 100 + d.tb.astype(np.int64)
    d["ktb"] = d.killer_hero.astype(np.int64) * 100 + d.tb.astype(np.int64)
    import scipy.sparse as sp
    blocks, names, lam = [sp.csr_matrix(np.ones((len(d), 1)))], [("intercept", 0)], [0.0]
    for col, l in (("victim_hero", 1e-3), ("killer_hero", 1e-3), ("tb", 1e-3), ("bracket", 1e-3), ("pair", pair_lam),
                   ("vtb", pair_lam), ("ktb", pair_lam)):
        lv = sorted(d[col].unique())
        ix = d[col].map({v: i for i, v in enumerate(lv)}).to_numpy()
        blocks.append(sp.csr_matrix((np.ones(len(d)), (np.arange(len(d)), ix)), shape=(len(d), len(lv))))
        names += [(col, v) for v in lv]
        lam += [l] * len(lv)
    blocks.append(sp.csr_matrix(d[["nwr"]].to_numpy()))
    names.append(("nwr", 0))
    lam.append(0.0)
    X = sp.hstack(blocks, format="csr")
    G = (X.T @ X).toarray()
    G[np.diag_indices_from(G)] += np.asarray(lam)
    b = np.linalg.solve(G, X.T @ d.y.to_numpy())
    coef = pd.DataFrame(names, columns=["term", "level"]).assign(b=b)
    sd = float(np.std(d.y.to_numpy() - X @ b))
    log.info("ttk base model: %d kills (fit on %d), residual sd %.3f (log TTK sd %.3f), souls-ratio slope %.3f, "
             "%d matchup pairs", n, len(d), sd, d.y.std(), b[-1], int((coef.term == "pair").sum()))
    terms = ("victim_hero", "killer_hero", "tb", "bracket", "pair", "vtb", "ktb")
    for term in terms:
        c = coef[coef.term == term][["level", "b"]].rename(columns={"level": term})
        st.con.register(f"c_{term}", c.astype({term: d[term].dtype}))
    st.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE tt AS
        SELECT t.*, t.y - ({b[0]} + coalesce(cv.b, 0) + coalesce(ck.b, 0) + coalesce(cb.b, 0) + coalesce(cr.b, 0)
                          + coalesce(cp.b, 0) + coalesce(cvt.b, 0) + coalesce(ckt.b, 0) + {b[-1]} * t.nwr) r
        FROM tt t LEFT JOIN c_victim_hero cv USING (victim_hero) LEFT JOIN c_killer_hero ck USING (killer_hero)
        LEFT JOIN c_tb cb USING (tb) LEFT JOIN c_bracket cr ON cr.bracket = coalesce(t.bracket, 'none')
        LEFT JOIN c_pair cp ON cp.pair = t.victim_hero::BIGINT * 100000 + t.killer_hero::BIGINT
        LEFT JOIN c_vtb cvt ON cvt.vtb = t.victim_hero::BIGINT * 100 + t.tb
        LEFT JOIN c_ktb ckt ON ckt.ktb = t.killer_hero::BIGINT * 100 + t.tb""")
    for term in terms:
        st.con.unregister(f"c_{term}")


def item_vs_hero_ttk(st: Store, min_tier: int, min_n: int, holder: str, chunks: int = 16) -> pd.DataFrame:
    """Time-to-kill counter signal (needs tt from ttk_residuals). holder='victim' (defensive): players holding X
    when killed by hero B vs X's holders killed by others, against the same contrast for non-holders:
        delta = (mean r | X, killer B - mean r | no X, killer B) - (mean r | X, other killer - mean r | no X, other)
    > 0 = X makes its holder take longer to kill for B in particular. holder='killer' (offensive): kills by X's
    holders on victim B, same contrast; < 0 = X kills B faster than it kills others. A pair-level measure (the
    killer and victim of one death), unlike the enemy's total output. SE: the holder x B cell match-clustered,
    the three large cells iid scaled by the same design effect."""
    me, ot = ("victim", "killer") if holder == "victim" else ("killer", "victim")
    parts = []
    for c in range(chunks):
        parts.append(st.q(f"""
            WITH h AS (
              SELECT t.match_id, t.bracket, t.match_mode, t.{ot}_hero b, pu.item_id, t.r
              FROM (SELECT * FROM tt WHERE hash(match_id) % {chunks} = {c}) t
              JOIN purchases_s pu ON pu.match_id = t.match_id AND pu.player_slot = t.{me}_slot
              WHERE pu.tier >= {min_tier} AND pu.buy_t <= t.t AND coalesce(pu.sold_t, 1e9) > t.t
            ), m AS (SELECT bracket, match_mode, item_id, b, match_id, count(*)::DOUBLE nm, sum(r) sm, sum(r * r) ssm
                     FROM h GROUP BY ALL)
            SELECT bracket, match_mode, item_id, b, sum(nm) n, sum(sm) s, sum(ssm) ss,
                   sum(sm * sm) cq, sum(sm * nm) csn, sum(nm * nm) cnn
            FROM m GROUP BY ALL"""))
    cell = pd.concat(parts, ignore_index=True)
    btot = st.q(f"""SELECT bracket, match_mode, {ot}_hero b, count(*)::DOUBLE n, sum(r) s, sum(r * r) ss
                    FROM tt GROUP BY ALL""")
    out = []
    for sc in scopes(st.s):
        x, bt = cell, btot
        if sc.bracket:
            x, bt = x[x.bracket == sc.bracket], bt[bt.bracket == sc.bracket]
        if sc.ranked_only:
            x, bt = x[x.match_mode == "Ranked"], bt[bt.match_mode == "Ranked"]
        x = x.groupby(["item_id", "b"], as_index=False)[["n", "s", "ss", "cq", "csn", "cnn"]].sum()
        bt = bt.groupby("b")[["n", "s", "ss"]].sum()
        N, S, SS = bt.n.sum(), bt.s.sum(), bt.ss.sum()
        sig2 = SS / N - (S / N) ** 2
        it = x.groupby("item_id")[["n", "s"]].sum()
        n1K, s1K = x.n, x.s
        n1, s1 = x.item_id.map(it.n), x.item_id.map(it.s)
        nK, sK = x.b.map(bt.n), x.b.map(bt.s)
        n0K, s0K = nK - n1K, sK - s1K
        n1o, s1o = n1 - n1K, s1 - s1K
        n0o, s0o = N - nK - n1o, S - sK - s1o
        ok = (n0K > 0) & (n1o > 0) & (n0o > 0)
        m1K = s1K / n1K
        g = x[["item_id", "b", "n"]].copy()
        g["delta"] = (m1K - s0K / n0K) - (s1o / n1o - s0o / n0o)
        var_cl = ((x.cq - 2 * m1K * x.csn + m1K ** 2 * x.cnn) / n1K ** 2).clip(lower=0)
        var_iid = (x.ss / n1K - m1K ** 2).clip(lower=0) / n1K
        deff = (var_cl / var_iid.where(var_iid > 0)).fillna(1).clip(lower=1)
        g["delta_se"] = np.sqrt(np.maximum(var_cl, var_iid) + sig2 * (1 / n0K + 1 / n1o + 1 / n0o) * deff)
        g = g[ok].rename(columns={"b": "enemy_hero"})
        g["ttk_ratio"] = np.exp(g.delta)
        g["delta_shrunk"], g["delta_shrunk_sd"], _ = eb_shrink_effect(g.delta, g.delta_se)
        g["p_value"] = z_pvalue(g.delta, g.delta_se)
        g["q_value"] = bh_fdr(g.p_value)
        g["scope"] = sc.name
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    df["direction"] = holder
    df["low_sample"] = df.n < min_n
    return df


def _roles(holder: str) -> dict[str, str]:
    """Column names of the party whose items are checked (chooser) and of the other party (choice)."""
    if holder == "killer":
        return dict(me="killer", other="victim")
    return dict(me="victim", other="killer")


def fit_party_choice(st: Store, holder: str, iters: int = 8, sample_mod: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Who the chooser's party ends up being: for kills (holder='killer'), which enemy the killer kills;
    for deaths (holder='victim'), which enemy kills the victim. Conditional logit over the 6 enemies with
    a weight per (chooser hero, enemy hero) and a same-lane factor per lane phase, fitted by iterative
    proportional fitting on a hash sample of kills (1 / sample_mod). Returns (w, lane)."""
    r = _roles(holder)
    me, ot = r["me"], r["other"]
    st.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE cand AS
        SELECT k.kid, k.{me}_hero h, c.hero_id e, k.phase,
               (c.lane = k.{me}_lane)::INT sl, (c.slot = k.{ot}_slot)::INT chosen
        FROM (SELECT row_number() OVER () kid, * FROM kev WHERE hash(match_id) % {sample_mod} = 0) k
        JOIN roster c ON c.match_id = k.match_id AND c.team = k.{ot}_team
    """)
    pairs = st.q("SELECT h, e, sum(chosen) o FROM cand GROUP BY ALL")
    w = pairs[["h", "e"]].assign(w=1.0)
    lane = pd.DataFrame({"phase": [0, 1, 2], "r": [1.0, 1.0, 1.0]})
    for it in range(iters):
        st.con.register("w_df", w)
        st.con.register("lane_df", lane)
        x = st.q("""
            WITH p AS (
              SELECT c.kid, c.h, c.e, c.phase, c.sl, c.chosen,
                     w.w * CASE WHEN c.sl = 1 THEN l.r ELSE 1.0 END u
              FROM cand c JOIN w_df w USING (h, e) JOIN lane_df l USING (phase)
            ), q AS (SELECT *, u / sum(u) OVER (PARTITION BY kid) pr FROM p)
            SELECT h, e, phase, sl, sum(pr) ex, sum(chosen) ob FROM q GROUP BY ALL
        """)
        pe = x.groupby(["h", "e"])[["ex", "ob"]].sum().reset_index()
        w = w.merge(pe, on=["h", "e"], how="left")
        w["w"] = (w.w * (w.ob.clip(lower=0.5) / w.ex.clip(lower=1e-9))).clip(lower=1e-3)
        w = w[["h", "e", "w"]]
        ls = x[x.sl == 1].groupby("phase")[["ex", "ob"]].sum()
        lane["r"] = lane.r * lane.phase.map(ls.ob / ls.ex).fillna(1.0)
        gap = float((pe.ob - pe.ex).abs().sum() / pe.ob.sum())
    # only ratios within a chooser hero matter: normalize each hero's weights to geometric mean 1, so a pair
    # missing from the fitting sample can default to a neutral 1.0
    w["w"] = w.w / np.exp(np.log(w.w).groupby(w.h).transform("mean"))
    log.info("party choice (%s): lane factor by phase %s, residual misfit %.4f", holder,
             dict(zip(lane.phase, lane.r.round(2))), gap)
    st.con.execute("DROP TABLE cand")
    for t in ("w_df", "lane_df"):
        st.con.unregister(t)
    return w, lane


def item_vs_hero_kill(st: Store, min_tier: int, bucket_s: int, min_kills: int, holder: str,
                      chunks: int = 16) -> pd.DataFrame:
    """holder='killer' (offensive) or 'victim' (defensive). Mantel-Haenszel rate ratio of kills involving
    hero B for holders vs non-holders of X, each against the hero- and lane-standardized expected count,
    stratified by match x time bucket (B's side is fixed by B). Strata never span matches, so the sums are
    built over `chunks` disjoint match-hash chunks (bounded memory) and added up."""
    r = _roles(holder)
    me, ot = r["me"], r["other"]
    w, lane = fit_party_choice(st, holder)
    st.con.register("w_df", w)
    st.con.register("lane_df", lane)
    # Everything below is built per match-hash chunk straight from the sources, so nothing full-size is held
    # in memory: the chunk's events (kv), the chooser holdings (hd), and es = the expected share of each enemy
    # hero for every (match, bucket, chooser slot) with events (constant within a stratum: the chooser's hero,
    # the enemy team, lanes and the phase do not change)
    parts = []
    for ch in range(chunks):
      cf = f"hash(match_id) % {chunks} = {ch}"
      parts.append(st.q(f"""
        WITH kv AS (SELECT * FROM kev WHERE {cf}),
        hd AS (SELECT match_id, player_slot slot, item_id, buy_t, coalesce(sold_t, 1e9) end_t
               FROM purchases_s WHERE tier >= {min_tier} AND {cf}),
        sl AS (SELECT DISTINCT match_id, tb, phase, {me}_slot slot, {me}_hero h, {me}_lane lane, {ot}_team ot_team FROM kv),
        pu AS (
          SELECT sl.match_id, sl.tb, sl.slot, c.hero_id b,
                 coalesce(w.w, 1.0) * CASE WHEN c.lane = sl.lane THEN l.r ELSE 1.0 END u
          FROM sl JOIN (SELECT * FROM roster WHERE {cf}) c ON c.match_id = sl.match_id AND c.team = sl.ot_team
          LEFT JOIN w_df w ON w.h = sl.h AND w.e = c.hero_id JOIN lane_df l ON l.phase = sl.phase
        ),
        es AS (SELECT match_id, tb, slot, b, u / sum(u) OVER (PARTITION BY match_id, tb, slot) e FROM pu),
        ev AS (   -- every event x every item the chooser holds at that moment (streamed, not stored)
          SELECT k.match_id, k.tb, k.{me}_slot slot, k.{ot}_hero b, h.item_id
          FROM kv k JOIN hd h ON h.match_id = k.match_id AND h.slot = k.{me}_slot AND k.t >= h.buy_t AND k.t < h.end_t
        ),
        hn AS (SELECT match_id, tb, slot, item_id, count(*) n_hold FROM ev GROUP BY ALL),
        ea AS (     -- expected events with B among holders' events
          SELECT hn.match_id, hn.tb, hn.item_id, e.b, sum(hn.n_hold * e.e) t1
          FROM hn JOIN es e USING (match_id, tb, slot) GROUP BY ALL
        ),
        oa AS (SELECT match_id, tb, item_id, b, count(*) a FROM ev GROUP BY ALL),
        nk AS (SELECT match_id, tb, {me}_slot slot, count(*) n FROM kv GROUP BY ALL),
        et AS (     -- expected events with B among all choosers' events in the stratum
          SELECT nk.match_id, nk.tb, e.b, sum(nk.n * e.e) t FROM nk JOIN es e USING (match_id, tb, slot) GROUP BY ALL
        ),
        ot AS (SELECT match_id, tb, {ot}_hero b, count(*) m FROM kv GROUP BY ALL),
        mm AS (SELECT DISTINCT match_id, bracket, match_mode FROM kv),
        cells AS (
          SELECT mm.bracket, mm.match_mode, ea.item_id, ea.b, coalesce(oa.a, 0) a, ea.t1,
                 coalesce(ot.m, 0) - coalesce(oa.a, 0) c, et.t - ea.t1 t0, et.t, coalesce(ot.m, 0) m
          FROM ea JOIN et USING (match_id, tb, b) JOIN mm USING (match_id)
          LEFT JOIN oa USING (match_id, tb, item_id, b) LEFT JOIN ot USING (match_id, tb, b)
          WHERE et.t - ea.t1 > 1e-9          -- the stratum needs events by non-holders too
        )
        SELECT bracket, match_mode, item_id, b other_hero, sum(a) a, sum(t1) e_a, sum(c) c, sum(t0) e_c,
               sum(a * t0 / t) rn, sum(c * t1 / t) rd, sum(m * t1 * t0 / (t * t)) rv
        FROM cells GROUP BY ALL
      """))
    sums = ["a", "e_a", "c", "e_c", "rn", "rd", "rv"]
    df = pd.concat(parts, ignore_index=True).groupby(["bracket", "match_mode", "item_id", "other_hero"], dropna=False,
                                                       as_index=False)[sums].sum()
    st.con.unregister("w_df")
    st.con.unregister("lane_df")
    df = _rollup(df, ["item_id", "other_hero"], ["a", "e_a", "c", "e_c", "rn", "rd", "rv"], st)
    # an empty side makes the ratio 0 or inf; leave those undefined (they are low-sample)
    R, S = df.rn.where(df.rn > 0), df.rd.where(df.rd > 0)
    df["rate_ratio"] = R / S
    df["log_rr"] = np.log(df.rate_ratio)
    df["log_rr_se"] = np.sqrt(df.rv / (R * S))      # Greenland-Robins variance for a MH rate ratio
    out = []
    for sc, g in df.groupby("scope"):
        g = g.copy()
        g["log_rr_shrunk"], g["log_rr_shrunk_sd"], _ = eb_shrink_effect(g.log_rr, g.log_rr_se)
        g["p_value"] = z_pvalue(g.log_rr, g.log_rr_se)
        g["q_value"] = bh_fdr(g.p_value)
        out.append(g)
    df = pd.concat(out)
    df["holder_events"] = df.a
    df["holder_expected"] = df.e_a
    df["low_sample"] = df.a < min_kills
    df["direction"] = "offensive" if holder == "killer" else "defensive"
    return df.drop(columns=["rn", "rd", "rv", "e_a"]).rename(columns={"other_hero": "enemy_hero"})


def run(st: Store, scored_ready: bool = True):
    s = st.s
    cfg = s["analysis"]["counters"]
    g = GameData(s)
    items = g.items[["name", "tier", "slot"]]
    heroes = g.heroes["name"]

    def label(df):
        df["item"] = df.item_id.map(items["name"])
        df["tier"] = df.item_id.map(items["tier"])
        df["enemy"] = df.enemy_hero.map(heroes)
        return df

    if scored_ready:
        bcfg = cfg.get("b_state", {})
        st.write("item_vs_hero_win", label(item_vs_hero_win(st, cfg["min_tier"], cfg["min_purchases"],
                                                             bcfg.get("share_cuts", (-0.06, 0.04)),
                                                             bcfg.get("kd_cuts", (-1, 1)))))
    kill_events(st, cfg["time_bucket_s"])
    if st.con.execute("SELECT count(ttk) FROM kev").fetchall()[0][0]:
        ttk_residuals(st)
        ttk = pd.concat([item_vs_hero_ttk(st, cfg["min_tier"], cfg.get("min_ttk_events", 200), h, cfg.get("kill_chunks", 16))
                         for h in ("victim", "killer")])
        st.write("item_vs_hero_ttk", label(ttk))
        st.con.execute("DROP TABLE tt")
    else:
        log.warning("no time-to-kill data in deaths (re-ingest with death_details.time_to_kill_s); item_vs_hero_ttk skipped")
    kills = pd.concat([
        item_vs_hero_kill(st, cfg["min_tier"], cfg["time_bucket_s"], cfg["min_kill_events"], "killer", cfg.get("kill_chunks", 16)),
        item_vs_hero_kill(st, cfg["min_tier"], cfg["time_bucket_s"], cfg["min_kill_events"], "victim", cfg.get("kill_chunks", 16)),
    ])
    st.write("item_vs_hero_kill", label(kills))
    # free the kill tables: later stages in the same session (output) otherwise run against the memory limit
    for t in ("kev", "roster", "cand"):
        st.con.execute(f"DROP TABLE IF EXISTS {t}")
    for v in ("w_df", "lane_df"):
        try:
            st.con.unregister(v)
        except Exception:
            pass
