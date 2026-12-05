"""Crowd control: static profiles and what purchases reveal about CC and its counters.

cc_items, hero_cc_profile  static profiles from game data and dla/cc_rules.yaml (see dla/cc.py)
hero_counter_holdings      per hero x counter item x minute: share of the hero's players holding it (Dispel
                           Magic, Unstoppable, Counterspell, ...): when a hero can cleanse, block or resist
cc_provocation             per item (CC items and counters) x enemy hero: how much having that hero on the
                           enemy team raises the chance a player has bought the item by the landmark minute,
                           after the player's own hero and the skill bracket. Logistic model: buyer-hero and
                           bracket fixed effects + one indicator per enemy hero. Revealed preference: what
                           players treat as a counter to that hero, i.e. purchases that hero has to answer.
cc_counter_response        per counter item x target hero x CC item: how much each enemy holding the CC item
                           at minute L raises the target's chance of buying the counter within the next
                           window_s, among players without it yet. Logistic hazard over landmark rows: hero and
                           landmark fixed effects, the player's own souls share and team souls lead, one
                           indicator per enemy hero (so an item's slope is not the heroes who buy it), one slope
                           per CC item (all heroes) plus a per-hero deviation for each (shrunk to 0 by L2).

Runs on all in-scope matches except where analysis.cc.sample_fraction says otherwise (hash sample, like
the heavy stages). Needs no other stage.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .. import cc as ccmod
from .. import itemvalue
from ..gamedata import GameData
from .common import Store

log = logging.getLogger("dla.analysis.cc")

def _sample(frac: float) -> str:
    return "TRUE" if frac >= 1 else f"(hash(match_id) % 10000) < {int(frac * 10000)}"


def counter_items(rules: dict) -> list[str]:
    """Item keys bought to answer CC (counters with answer: true in the rules)."""
    out = []
    for k, v in rules["counters"].items():
        key = v.get("item", k)
        if v.get("answer") and key not in out:
            out.append(key)
    return out


def hero_counter_holdings(st: Store, ids: dict[str, int], minutes: list[int]) -> pd.DataFrame:
    idl = ", ".join(str(i) for i in ids.values())
    parts = []
    for m in minutes:
        t = m * 60
        parts.append(st.q(f"""
            WITH p AS (SELECT p.match_id, p.player_slot, p.hero_id FROM players p JOIN matches m USING (match_id)
                       WHERE m.in_scope AND m.duration_s > {t}),
            h AS (SELECT DISTINCT match_id, player_slot, item_id FROM purchases
                  WHERE item_id IN ({idl}) AND buy_t <= {t} AND coalesce(sold_t, 1e9) > {t})
            SELECT p.hero_id, h.item_id, {m} AS "minute", count(*) holders, any_value(n.players) players
            FROM p JOIN h USING (match_id, player_slot)
            JOIN (SELECT hero_id, count(*) players FROM p GROUP BY 1) n USING (hero_id)
            GROUP BY ALL
        """))
    df = pd.concat(parts, ignore_index=True)
    df["share"] = df.holders / df.players
    return df


def _fit(X, y, C: float, groups: np.ndarray | None = None):
    """L2 logistic fit; returns (model, coefficient covariance, intercept first). With groups (match ids),
    the covariance is the match-clustered sandwich H^-1 (sum over matches of score score') H^-1, H = the
    penalized Fisher information: players in one match share its enemy line-up and buy together, so they
    are not independent rows. Without groups: H^-1."""
    mdl = LogisticRegression(C=C, max_iter=300, solver="lbfgs")
    mdl.fit(X, y)
    p = mdl.predict_proba(X)[:, 1]
    Xi = sp.hstack([sp.csr_matrix(np.ones((X.shape[0], 1))), X]).tocsr()
    info = (Xi.T.multiply(p * (1 - p)) @ Xi).toarray()
    info[1:, 1:] += np.eye(X.shape[1]) / C
    Hi = np.linalg.pinv(info)
    if groups is None:
        return mdl, Hi
    _, gi = np.unique(groups, return_inverse=True)
    A = sp.csr_matrix((np.ones(len(gi)), (gi, np.arange(len(gi)))), shape=(gi.max() + 1, len(gi)))
    S = A @ Xi.multiply((y - p)[:, None]).tocsr()
    return mdl, Hi @ (S.T @ S).toarray() @ Hi


def provocation(st: Store, items: pd.DataFrame, frac: float, C: float = 10.0) -> pd.DataFrame:
    """items: item_id, key, name, tier. Landmark: 20 min for tiers 1-3, 30 min for tier 4."""
    smp = _sample(frac)
    rows = st.q(f"""
        WITH p AS (SELECT p.match_id, p.player_slot, p.hero_id, p.team, coalesce(m.bracket, 'none') bracket, m.duration_s
                   FROM players p JOIN matches m USING (match_id)
                   WHERE m.in_scope AND m.duration_s > 1260 AND {smp.replace('match_id', 'p.match_id')})
        SELECT p.*, list(e.hero_id) enemies FROM p JOIN p e ON e.match_id = p.match_id AND e.team <> p.team GROUP BY ALL
    """)
    heroes = sorted(rows.hero_id.unique())
    hix = {h: i for i, h in enumerate(heroes)}
    H = len(heroes)
    n = len(rows)
    rows["r"] = np.arange(n)
    en = rows[["r", "enemies"]].explode("enemies")
    Xb = sp.csr_matrix((np.ones(n), (rows.r, rows.hero_id.map(hix))), shape=(n, H))       # buyer hero
    Xe = sp.csr_matrix((np.ones(len(en)), (en.r.to_numpy(), en.enemies.map(hix).to_numpy())), shape=(n, H))  # enemies
    br = sorted(rows.bracket.unique())
    Xk = sp.csr_matrix((np.ones(n), (rows.r, rows.bracket.map({b: i for i, b in enumerate(br)}))), shape=(n, len(br)))
    X_all = sp.hstack([Xb, Xk, Xe]).tocsr()
    st.con.register("rows_df", rows[["match_id", "player_slot", "r"]])
    bought = st.q(f"""
        SELECT r.r, pu.item_id, min(pu.buy_t) t FROM purchases pu JOIN rows_df r USING (match_id, player_slot)
        WHERE pu.item_id IN ({', '.join(str(i) for i in items.item_id)}) GROUP BY ALL
    """)
    st.con.unregister("rows_df")
    out = []
    eoff = H + len(br) + 1                                      # +1: intercept in the covariance
    for it in items.itertuples():
        L = 1800 if it.tier >= 4 else 1200
        keep = (rows.duration_s > L + 60).to_numpy()
        b = bought[(bought.item_id == it.item_id) & (bought.t <= L)]
        y = np.zeros(n, int)
        y[b.r.to_numpy()] = 1
        X, yk = X_all[keep], y[keep]
        if yk.sum() < 200:
            continue
        mdl, cov = _fit(X, yk, C, rows.match_id.to_numpy()[keep])
        beta = mdl.coef_[0]
        # Every row has exactly 6 enemy indicators, so their level is not identified (it trades off with the
        # intercept): report each relative to the average enemy faced (weights = how often it is faced),
        # with the covariance of the centred coefficients (Cm cov Cm', Cm = I - 1 w')
        Xe_csc = Xe[keep].tocsc()
        nf = np.diff(Xe_csc.indptr)                       # rows facing each hero
        wts = nf / nf.sum()
        raw_e = beta[H + len(br):]
        be = raw_e - wts @ raw_e
        Cm = np.eye(H) - np.outer(np.ones(H), wts)
        ce = cov[eoff:, eoff:]
        se = np.sqrt(np.clip(np.diag(Cm @ ce @ Cm.T), 0, None))
        # expected extra buyers on the enemy team because the hero is there instead of an average enemy: over
        # its 6 opponents, P(buy) - P(buy facing an average hero instead), averaged over the matches it plays
        eta = mdl.decision_function(X)
        res = []
        for j, h in enumerate(heroes):
            idx = Xe_csc[:, j].nonzero()[0]
            dp = expit(eta[idx]) - expit(eta[idx] - be[j])
            res.append(dict(item_id=it.item_id, enemy_hero=h, coef=be[j], se=se[j], n_facing=len(idx),
                            buy_rate_facing=float(yk[idx].mean()) if len(idx) else np.nan,
                            extra_buyers=float(dp.sum() / max(len(idx), 1) * 6)))
        r = pd.DataFrame(res)
        r["landmark_min"] = L // 60
        r["base_rate"] = float(yk.mean())
        out.append(r)
        log.info("provocation %-22s rate %.3f by %d min; top: %s", it.name, yk.mean(), L // 60,
                 ", ".join(f"{h} x{np.exp(c):.2f}" for h, c in r.sort_values("coef", ascending=False).head(3)[["enemy_hero", "coef"]].itertuples(index=False)))
    df = pd.concat(out, ignore_index=True)
    df["odds_ratio"] = np.exp(df.coef)
    return df


def counter_response(st: Store, counters: pd.DataFrame, cc: pd.DataFrame, frac: float, landmarks: list[int],
                     window_s: int, C: float = 1.0, min_exposed: int = 200, enemy_controls: bool = True) -> pd.DataFrame:
    """counters / cc: item_id, name. Rows: (player, landmark) without the counter yet.

    enemy_controls: one indicator per enemy hero. Without them a CC item's slope also carries the heroes who
    buy it (an enemy holding Majestic Leap says something about which heroes are on that team, and those
    heroes' kits may be what makes the counter worth buying); with them it is the response to the item at a
    given enemy line-up."""
    smp = _sample(frac)
    ccl = ", ".join(str(i) for i in cc.item_id)
    parts = []
    for L in landmarks:
        parts.append(st.q(f"""
            WITH p AS (SELECT p.match_id, p.player_slot, p.hero_id, p.team,
                              p.stats_net_worth[list_position(p.stats_time_stamp_s, {L})]::DOUBLE nw
                       FROM players p JOIN matches m USING (match_id)
                       WHERE m.in_scope AND m.duration_s > {L + window_s + 60} AND {smp.replace('match_id', 'p.match_id')}
                         AND list_position(p.stats_time_stamp_s, {L}) IS NOT NULL),
            tt AS (SELECT match_id, team, sum(nw) tnw FROM p GROUP BY ALL),
            h AS (SELECT DISTINCT pu.match_id, pu.player_slot, pu.item_id FROM purchases pu
                  WHERE pu.item_id IN ({ccl}) AND pu.buy_t <= {L} AND coalesce(pu.sold_t, 1e9) > {L}),
            k AS (SELECT p.match_id, p.team, h.item_id, count(*) n FROM p JOIN h USING (match_id, player_slot) GROUP BY ALL),
            e AS (SELECT pl.match_id, pl.team, list(pl.hero_id) heroes FROM players pl
                  WHERE pl.match_id IN (SELECT DISTINCT match_id FROM p) GROUP BY ALL)
            SELECT p.match_id, p.player_slot, p.hero_id, {L} landmark,
                   p.nw * 6 / greatest(a.tnw, 1) - 1 own_share, (a.tnw - b.tnw) / greatest(a.tnw + b.tnw, 1) lead_rel,
                   {", ".join(f"any_value(e.heroes)[{i}] e{i}" for i in range(1, 7))},
                   list(struct_pack(i := k.item_id, n := k.n)) FILTER (WHERE k.item_id IS NOT NULL) enemy_cc
            FROM p JOIN tt a ON a.match_id = p.match_id AND a.team = p.team
            JOIN tt b ON b.match_id = p.match_id AND b.team <> p.team
            JOIN e ON e.match_id = p.match_id AND e.team <> p.team
            LEFT JOIN k ON k.match_id = p.match_id AND k.team <> p.team
            GROUP BY ALL
        """))
    rows = pd.concat(parts, ignore_index=True)
    n = len(rows)
    rows["r"] = np.arange(n)
    heroes = sorted(rows.hero_id.unique())
    hix, H = {h: i for i, h in enumerate(heroes)}, len(heroes)
    cix = {i: j for j, i in enumerate(cc.item_id)}
    K = len(cix)
    lms = sorted(rows.landmark.unique())
    # sparse enemy CC holdings: (row, cc index, count)
    ec = rows[["r", "enemy_cc"]].explode("enemy_cc").dropna()
    ec_r = ec.r.to_numpy()
    ec_j = np.array([cix[x["i"]] for x in ec.enemy_cc])
    ec_n = np.array([float(x["n"]) for x in ec.enemy_cc])
    h_of = rows.hero_id.map(hix).to_numpy()
    Xh = sp.csr_matrix((np.ones(n), (rows.r, h_of)), shape=(n, H))
    Xl = sp.csr_matrix((np.ones(n), (rows.r, rows.landmark.map({l: i for i, l in enumerate(lms)}))), shape=(n, len(lms)))
    Xc = sp.csr_matrix(rows[["own_share", "lead_rel"]].fillna(0).to_numpy())
    Xk = sp.csr_matrix((ec_n, (ec_r, ec_j)), shape=(n, K))                       # all-hero slope per CC item
    Xhk = sp.csr_matrix((ec_n, (ec_r, h_of[ec_r] * K + ec_j)), shape=(n, H * K))  # per-hero deviation
    blocks = [Xh, Xl, Xc]
    if enemy_controls:
        ecols = [f"e{i}" for i in range(1, 7)]
        en = rows[["r"] + ecols].melt("r", value_name="hero").dropna()
        eix = {h: i for i, h in enumerate(sorted(en.hero.unique()))}
        blocks.append(sp.csr_matrix((np.ones(len(en)), (en.r.to_numpy(), en.hero.map(eix).to_numpy())),
                                    shape=(n, len(eix))))
    off_k = sum(b.shape[1] for b in blocks)
    X_all = sp.hstack(blocks + [Xk, Xhk]).tocsr()
    # rows where the hero faced at least one holder of the CC item
    expo = (pd.DataFrame({"hero_id": rows.hero_id.to_numpy()[ec_r], "cc_item_id": np.asarray(cc.item_id)[ec_j]})
            .value_counts().rename("exposed").reset_index())
    ex_mat = np.zeros((H, K))
    ex_mat[expo.hero_id.map(hix).to_numpy(), expo.cc_item_id.map(cix).to_numpy()] = expo.exposed.to_numpy()
    st.con.register("rows_df", rows[["match_id", "player_slot", "landmark", "r"]])
    first = st.q(f"""
        SELECT r.r, r.landmark, pu.item_id, min(pu.buy_t) t FROM purchases pu JOIN rows_df r USING (match_id, player_slot)
        WHERE pu.item_id IN ({', '.join(str(i) for i in counters.item_id)}) GROUP BY ALL
    """)
    st.con.unregister("rows_df")
    out = []
    for c in counters.itertuples():
        f = first[first.item_id == c.item_id]
        before = np.zeros(n, bool)
        before[f.r[f.t <= f.landmark].to_numpy()] = True
        y = np.zeros(n, int)
        y[f.r[(f.t > f.landmark) & (f.t <= f.landmark + window_s)].to_numpy()] = 1
        keep = ~before
        if y[keep].sum() < 200:
            continue
        mdl, cov = _fit(X_all[keep], y[keep], C, rows.match_id.to_numpy()[keep])
        beta = mdl.coef_[0]
        gk = beta[off_k:off_k + K]
        dev = beta[off_k + K:].reshape(H, K)
        # All heroes: the exposure-weighted mean of the per-hero slopes. (The shared slope gk alone is not
        # it: with a deviation per hero, gk vs the mean deviation is pinned only by the L2 prior, so its SE is
        # ~ prior sd / sqrt(heroes), not data.)
        all_c, all_se = np.zeros(K), np.zeros(K)
        for j in range(K):
            w = ex_mat[:, j] / max(ex_mat[:, j].sum(), 1)
            idx = [1 + off_k + j] + [1 + off_k + K + hi * K + j for hi in range(H)]
            v = np.r_[w.sum(), w]
            all_c[j] = w.sum() * gk[j] + w @ dev[:, j]
            all_se[j] = np.sqrt(max(v @ cov[np.ix_(idx, idx)] @ v, 0))
        # per-hero total slope = shared slope + deviation; its SE from the covariance of the two terms
        res = []
        for hi, h in enumerate(heroes):
            for j, iid in enumerate(cc.item_id):
                a, b = 1 + off_k + j, 1 + off_k + K + hi * K + j
                v = cov[a, a] + cov[b, b] + 2 * cov[a, b]
                res.append(dict(counter_id=c.item_id, hero_id=h, cc_item_id=iid, coef=gk[j] + dev[hi, j],
                                se=float(np.sqrt(max(v, 0))), coef_all_heroes=all_c[j], se_all_heroes=all_se[j]))
        r = pd.DataFrame(res).merge(expo, on=["hero_id", "cc_item_id"], how="left")
        r["exposed"] = r.exposed.fillna(0).astype(int)
        base = pd.Series(y[keep]).groupby(h_of[keep]).mean()
        r["base_hazard"] = r.hero_id.map(hix).map(base)
        r["window_min"] = window_s / 60
        out.append(r[r.exposed >= min_exposed])
        log.info("counter response %-16s base hazard %.4f per %d min", c.name, y[keep].mean(), window_s // 60)
    df = pd.concat(out, ignore_index=True)
    df["odds_ratio_per_holder"] = np.exp(df.coef)
    return df


def run(st: Store):
    s = st.s
    cfg = s["analysis"].get("cc", {})
    g = GameData(s)
    rules = ccmod.load_rules()
    problems = ccmod.validate(g, rules)
    if problems:
        for p in problems:
            log.error("cc_rules.yaml: %s", p)
        raise ValueError(f"{len(problems)} problems in cc_rules.yaml")
    items = ccmod.cc_items(g, rules)
    profile = ccmod.hero_cc_profile(g, rules, itemvalue.build_inputs(s))
    st.write("cc_items", items)
    st.write("hero_cc_profile", profile)
    names, heroes = g.items["name"], g.heroes["name"]
    gi = g.items.reset_index().set_index("key")
    ckeys = counter_items(rules)
    counters = pd.DataFrame({"key": ckeys, "item_id": [int(gi.loc[k, "item_id"]) for k in ckeys],
                             "name": [gi.loc[k, "name"] for k in ckeys], "tier": [int(gi.loc[k, "tier"]) for k in ckeys]})
    hold = hero_counter_holdings(st, dict(zip(counters.key, counters.item_id)), cfg.get("holding_minutes", [10, 15, 20, 25, 30]))
    hold["hero"], hold["item"] = hold.hero_id.map(heroes), hold.item_id.map(names)
    st.write("hero_counter_holdings", hold)
    frac = float(cfg.get("sample_fraction", 0.5))
    prov_items = pd.concat([items[["item_id", "key", "name", "tier"]], counters], ignore_index=True).drop_duplicates("item_id")
    prov = provocation(st, prov_items, frac)
    prov["item"], prov["enemy"] = prov.item_id.map(names), prov.enemy_hero.map(heroes)
    st.write("cc_provocation", prov)
    active_cc = items[items.delivery.isin(ccmod.ACTIVE_DELIVERY | {"on_hit", "on_ability", "on_melee"})]
    resp = counter_response(st, counters, active_cc[["item_id", "name"]], float(cfg.get("response_sample_fraction", 0.5)),
                            cfg.get("response_landmarks_s", [540, 900, 1200, 1500]), int(cfg.get("response_window_s", 300)))
    resp["counter"], resp["hero"], resp["cc_item"] = resp.counter_id.map(names), resp.hero_id.map(heroes), resp.cc_item_id.map(names)
    st.write("cc_counter_response", resp)
