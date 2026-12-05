"""What enemy CC does to its targets, beyond win rate (Phase 3 of the CC model).

Win rate cannot show it: the counter-buy balance (the target buys Dispel, the CC buyer could have bought
something else) pulls win effects to ~0. So this measures the channels CC works through, at stats ticks:

rows      (player, landmark tick L) in in-scope matches (hash sample); window = (L, next stats tick]
outcomes  deaths in the window (Poisson, offset = window minutes); hero damage dealt in the window
          (quasi-Poisson, same offset: suppression); takedowns (kills + assists) in the window (Poisson: what
          an item the player holds pays off in kills, for supports too); log time to kill of each death in
          the window (Gaussian: how fast the player dies once focused)
features  own hero, landmark and bracket fixed effects; own souls share, team souls lead, own kills and deaths
          per minute before L (a player who keeps dying buys counters: without this, counters look useless);
          one indicator per enemy hero (an item's effect is not the heroes who buy it);
          per CC item j: some enemy holds it (a_j), two or more do (b_j, the extra from a second holder: one
          Dispel answers one Slowing Hex at a time), an enemy in the player's lane holds it (l_j, landmarks
          up to lane_until_s), the player holds it (o_j: self-risk / own payoff), a teammate holds it (q_j:
          peel); the player's own counters (c_m: Dispel Magic, Divine Barrier, Unstoppable, ...);
          a_j x c_m and b_j x c_m where the rules say m answers j (Dispel: dispellable; Divine Barrier:
          anything but a landed stun; Unstoppable: stun, silence, sleep, immobilize, disarm; Counterspell:
          spells; Debuff Reducer: what status resist shortens; Enduring Speed: slows);
          per-hero deviations of a_j and of a_j x c_m (L2-shrunk to the all-hero value), and of o_j: what
          holding j does for this hero beyond the average holder (combos: Abrams with Phantom Strike, a
          Doorman's Vortex Web)
SEs       sandwich, clustered by match (rows of one match share fights)

Effects are rate ratios at a given game state, line-up and own history: comparisons of the same hero
facing an enemy who holds the item vs facing one who spent those souls on something else (holding it vs
spending them on something else, for o_j).

cc_channel_items   per outcome x CC item (x counter): all-hero effects (a, b, lane, own, ally; per counter: the
                   change in the a effect and in the b effect for a player holding it)
cc_channel_hero    per outcome x target hero x CC item x counter held (0 = none that answers it)
cc_channel_holder  per outcome x holder hero x CC item: holding it vs not, for that hero
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .. import cc as ccmod
from ..gamedata import GameData
from .common import Store

log = logging.getLogger("dla.analysis.cc_channels")

UNSTOPPABLE_STATUSES = ("stun", "silence", "sleep", "immobilize", "disarm")


def _sample(frac: float) -> str:
    return "TRUE" if frac >= 1 else f"(hash(match_id) % 10000) < {int(frac * 10000)}"


def counter_pairs(rules: dict, cc: pd.DataFrame, counters: pd.DataFrame) -> list[tuple[int, int]]:
    """(cc item id, counter item id) pairs where the counter answers the item, from the rules."""
    kinds = {}
    for k, v in rules["counters"].items():
        if v.get("answer"):
            kinds[v.get("item", k)] = v
    out = []
    for c in counters.itertuples():
        v = kinds.get(c.key, {})
        kind = v.get("kind")
        for r in cc.itertuples():
            d = r._asdict()
            has = lambda s: d.get(f"{s}_s") is not None and not pd.isna(d.get(f"{s}_s"))
            if kind == "cleanse_self":
                ok = bool(r.dispellable)
            elif kind == "cleanse_ally":
                ok = bool(r.barrier_removable)
            elif kind == "immunity":
                ok = any(has(s) for s in v.get("immune_to", UNSTOPPABLE_STATUSES))
            elif kind == "block":
                ok = bool(r.counterspell_blockable)
            elif kind == "status_resist":
                ok = len(r.status_resist_shortens) > 0
            elif kind == "slow_resist":
                ok = has("slow")
            else:
                ok = False
            if ok:
                out.append((int(r.item_id), int(c.item_id)))
    return out


def build_rows(st: Store, frac: float, landmarks: list[int], cc_ids: list[int], counter_ids: list[int],
               lane_until_s: int) -> dict[str, pd.DataFrame]:
    """Temp tables -> numpy-friendly frames: rows (one per player x landmark, sorted by match) and long
    tables keyed by row number r."""
    smp = _sample(frac)
    ids = ", ".join(str(i) for i in sorted(set(cc_ids) | set(counter_ids)))
    parts = []
    for L in landmarks:
        # window: to the player's next stats tick; rows whose next tick is the match's last one (the final
        # push, a short odd window) are left out by requiring the match to run a minute past it
        parts.append(f"""
            SELECT match_id, player_slot, hero_id, team, lane, bracket, {L} landmark, ts[i + 1] land_next,
                   nw[i]::DOUBLE nw, greatest(dmg[i + 1] - dmg[i], 0)::DOUBLE dmg, k[i]::DOUBLE k0, d[i]::DOUBLE d0,
                   greatest(k[i + 1] + ast[i + 1] - k[i] - ast[i], 0)::DOUBLE td
            FROM (SELECT p.match_id, p.player_slot, p.hero_id, p.team, coalesce(p.assigned_lane, -1) lane,
                         coalesce(m.bracket, 'none') bracket, m.duration_s, list_position(p.stats_time_stamp_s, {L}) i,
                         p.stats_time_stamp_s ts, p.stats_net_worth nw, p.stats_player_damage dmg, p.stats_kills k,
                         p.stats_deaths d, p.stats_assists ast
                  FROM players p JOIN matches m USING (match_id)
                  WHERE m.in_scope AND m.duration_s > {L} AND {smp.replace('match_id', 'p.match_id')})
            WHERE i IS NOT NULL AND ts[i + 1] IS NOT NULL AND duration_s > ts[i + 1] + 60""")
    st.con.execute(f"CREATE OR REPLACE TEMP TABLE ccx_p AS {' UNION ALL '.join(parts)}")
    st.con.execute("""
        CREATE OR REPLACE TEMP TABLE ccx_r AS
        WITH tt AS (SELECT match_id, landmark, team, sum(nw) tnw FROM ccx_p GROUP BY ALL)
        SELECT row_number() OVER (ORDER BY p.match_id, p.landmark, p.player_slot) - 1 r, p.*,
               p.nw * 6 / greatest(a.tnw, 1) - 1 own_share, (a.tnw - b.tnw) / greatest(a.tnw + b.tnw, 1) lead_rel,
               p.k0 * 60 / p.landmark kills_pm, p.d0 * 60 / p.landmark deaths_pm
        FROM ccx_p p JOIN tt a ON a.match_id = p.match_id AND a.landmark = p.landmark AND a.team = p.team
        JOIN tt b ON b.match_id = p.match_id AND b.landmark = p.landmark AND b.team <> p.team""")
    st.con.execute("DROP TABLE ccx_p")
    # who holds which CC item / counter at each landmark
    st.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ccx_h AS
        SELECT DISTINCT r.match_id, r.landmark, r.player_slot, r.team, r.lane, pu.item_id
        FROM ccx_r r JOIN purchases pu ON pu.match_id = r.match_id AND pu.player_slot = r.player_slot
        WHERE pu.item_id IN ({ids}) AND pu.buy_t <= r.landmark AND coalesce(pu.sold_t, 1e9) > r.landmark""")
    out = {"rows": st.q("""SELECT r, match_id, hero_id, bracket, landmark, (land_next - landmark) / 60.0 win_min,
                                  own_share, lead_rel, kills_pm, deaths_pm, dmg y_dmg, td y_td FROM ccx_r ORDER BY r""")}
    out["deaths"] = st.q("""
        SELECT r.r, d.time_to_kill_s ttk FROM ccx_r r JOIN deaths d
          ON d.match_id = r.match_id AND d.victim_slot = r.player_slot AND d.t > r.landmark AND d.t <= r.land_next""")
    out["enemies"] = st.q("""
        SELECT r.r, p.hero_id FROM ccx_r r JOIN players p ON p.match_id = r.match_id AND p.team <> r.team""")
    out["enemy_cc"] = st.q("""
        SELECT r.r, h.item_id, count(*) n FROM ccx_r r JOIN ccx_h h
          ON h.match_id = r.match_id AND h.landmark = r.landmark AND h.team <> r.team GROUP BY ALL""")
    out["lane_cc"] = st.q(f"""
        SELECT DISTINCT r.r, h.item_id FROM ccx_r r JOIN ccx_h h
          ON h.match_id = r.match_id AND h.landmark = r.landmark AND h.team <> r.team AND h.lane = r.lane
        WHERE r.landmark <= {lane_until_s} AND r.lane >= 0""")
    out["own"] = st.q("""
        SELECT r.r, h.item_id FROM ccx_r r JOIN ccx_h h
          ON h.match_id = r.match_id AND h.landmark = r.landmark AND h.player_slot = r.player_slot""")
    out["ally_cc"] = st.q("""
        SELECT DISTINCT r.r, h.item_id FROM ccx_r r JOIN ccx_h h
          ON h.match_id = r.match_id AND h.landmark = r.landmark AND h.team = r.team AND h.player_slot <> r.player_slot""")
    st.con.execute("DROP TABLE ccx_h")
    st.con.execute("DROP TABLE ccx_r")
    return out


class Design:
    """Sparse design matrix with named column blocks and per-column L2 penalties. A block added with
    min_count keeps only the columns with that many rows (the rest are fixed at 0: for per-hero deviations,
    the all-hero value); col() is None for a dropped column."""

    def __init__(self, n: int):
        self.n, self.blocks, self.names, self.lam, self.off, self.keep = n, [], [], [], {}, {}

    def add(self, name: str, M: sp.spmatrix, labels: list, lam: float, min_count: int | None = None):
        M = M.tocsc()
        if min_count is not None:
            kept = np.flatnonzero(np.asarray(M.sum(0)).ravel() >= min_count)
            M = M[:, kept]
            self.keep[name] = {int(i): k for k, i in enumerate(kept)}
            labels = [labels[i] for i in kept]
        self.off[name] = sum(b.shape[1] for b in self.blocks)
        self.blocks.append(M.tocsr().astype(np.float32))
        self.names += [(name, x) for x in labels]
        self.lam += [lam] * M.shape[1]

    def col(self, name: str, i: int) -> int | None:
        if name in self.keep:
            k = self.keep[name].get(i)
            return None if k is None else self.off[name] + k
        return self.off[name] + i

    def build(self):
        return sp.hstack(self.blocks, format="csr", dtype=np.float32), np.asarray(self.lam, float)


def _ind(r: np.ndarray, j: np.ndarray, n: int, m: int, v: np.ndarray | None = None) -> sp.csr_matrix:
    v = np.ones(len(r), np.float32) if v is None else v.astype(np.float32)
    M = sp.csr_matrix((v, (r, j)), shape=(n, m))
    M.sum_duplicates()
    M.data = np.minimum(M.data, 1)          # indicators
    return M


def build_design(d: dict, cc_ids: list[int], counter_ids: list[int], pairs: list[tuple[int, int]],
                 lam_main: float, lam_dev: float, min_dev: int = 50) -> tuple[Design, dict]:
    rows = d["rows"]
    n = len(rows)
    assert (rows.r.to_numpy() == np.arange(n)).all()
    heroes = sorted(rows.hero_id.unique())
    hix = {h: i for i, h in enumerate(heroes)}
    H = len(heroes)
    h_of = rows.hero_id.map(hix).to_numpy()
    cix = {i: j for j, i in enumerate(cc_ids)}
    mix = {i: j for j, i in enumerate(counter_ids)}
    K, M = len(cc_ids), len(counter_ids)
    D = Design(n)
    D.add("intercept", sp.csr_matrix(np.ones((n, 1))), ["1"], 0.0)
    D.add("hero", _ind(np.arange(n), h_of, n, H), heroes, lam_main)
    lms = sorted(rows.landmark.unique())
    D.add("landmark", _ind(np.arange(n), rows.landmark.map({l: i for i, l in enumerate(lms)}).to_numpy(), n, len(lms)), lms, lam_main)
    brs = sorted(rows.bracket.unique())
    D.add("bracket", _ind(np.arange(n), rows.bracket.map({b: i for i, b in enumerate(brs)}).to_numpy(), n, len(brs)), brs, lam_main)
    ctl = ["own_share", "lead_rel", "kills_pm", "deaths_pm"]
    D.add("control", sp.csr_matrix(rows[ctl].fillna(0).to_numpy(np.float32)), ctl, 0.0)
    en = d["enemies"]
    eh = sorted(en.hero_id.unique())
    D.add("enemy", _ind(en.r.to_numpy(), en.hero_id.map({h: i for i, h in enumerate(eh)}).to_numpy(), n, len(eh)), eh, lam_main)
    ec = d["enemy_cc"]
    ec = ec[ec.item_id.isin(cix)]
    er, ej, en_ = ec.r.to_numpy(), ec.item_id.map(cix).to_numpy(), ec.n.to_numpy()
    A = _ind(er, ej, n, K)
    B = _ind(er[en_ >= 2], ej[en_ >= 2], n, K)
    D.add("a", A, cc_ids, lam_main)
    D.add("b", B, cc_ids, lam_main)
    lc = d["lane_cc"]
    lc = lc[lc.item_id.isin(cix)]
    D.add("lane", _ind(lc.r.to_numpy(), lc.item_id.map(cix).to_numpy(), n, K), cc_ids, lam_main)
    own = d["own"]
    oc = own[own.item_id.isin(cix)]
    oj = oc.item_id.map(cix).to_numpy()
    D.add("own", _ind(oc.r.to_numpy(), oj, n, K), cc_ids, lam_main)
    ac = d["ally_cc"]
    ac = ac[ac.item_id.isin(cix)]
    D.add("ally", _ind(ac.r.to_numpy(), ac.item_id.map(cix).to_numpy(), n, K), cc_ids, lam_main)
    om = own[own.item_id.isin(mix)]
    Cm = _ind(om.r.to_numpy(), om.item_id.map(mix).to_numpy(), n, M)
    D.add("counter", Cm, counter_ids, lam_main)
    # counter x CC interactions (rows facing j while holding m)
    Ac, Bc, Cc = A.tocsc(), B.tocsc(), Cm.tocsc()
    pa, pb = [], []
    for j_id, m_id in pairs:
        pa.append(sp.csc_matrix(Ac[:, cix[j_id]].multiply(Cc[:, mix[m_id]])))
        pb.append(sp.csc_matrix(Bc[:, cix[j_id]].multiply(Cc[:, mix[m_id]])))
    PA = sp.hstack(pa, format="csr") if pa else sp.csr_matrix((n, 0))
    PB = sp.hstack(pb, format="csr") if pb else sp.csr_matrix((n, 0))
    D.add("a_counter", PA, pairs, lam_main)
    D.add("b_counter", PB, pairs, lam_main)
    # per-hero deviations: a_j x hero and (a_j x c_m) x hero
    AH = _ind(er, h_of[er] * K + ej, n, H * K)
    D.add("a_hero", AH, [(h, j) for h in heroes for j in cc_ids], lam_dev, min_dev)
    PAc = PA.tocoo()
    P = len(pairs)
    PH = _ind(PAc.row, h_of[PAc.row] * P + PAc.col, n, H * P)
    D.add("a_counter_hero", PH, [(h, pr) for h in heroes for pr in pairs], lam_dev, min_dev)
    # holder x hero: what holding j does for this hero beyond the average holder (combos, per-hero risk)
    OH = _ind(oc.r.to_numpy(), h_of[oc.r.to_numpy()] * K + oj, n, H * K)
    D.add("own_hero", OH, [(h, j) for h in heroes for j in cc_ids], lam_dev, min_dev)
    # full hero x item (x counter) indicators, for exposure counts of any row subset (dropped columns too)
    meta = dict(heroes=heroes, K=K, M=M, P=P, cix=cix, mix=mix, pairs=pairs, AH=AH.tocsr(), PH=PH.tocsr(), OH=OH.tocsr())
    return D, meta


def _blocks(groups: np.ndarray, size: int = 400_000) -> list[tuple[int, int]]:
    """Row ranges of about `size` rows that do not split a match (rows are sorted by match)."""
    n = len(groups)
    cuts = [0]
    while cuts[-1] < n:
        e = min(cuts[-1] + size, n)
        while e < n and groups[e] == groups[e - 1]:
            e += 1
        cuts.append(e)
    return list(zip(cuts[:-1], cuts[1:]))


def fit(X: sp.csr_matrix, y: np.ndarray, lam: np.ndarray, groups: np.ndarray, family: str,
        offset: np.ndarray | None = None, maxiter: int = 300, newton: int = 6, tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Penalized GLM (poisson: log link with offset; gaussian: identity). Returns (beta, cluster-robust cov):
    sandwich H^-1 (sum over matches of score score') H^-1, H = penalized information."""
    n, p = X.shape
    off = np.zeros(n) if offset is None else offset
    Xt = X.T.tocsr()
    if family == "poisson":
        b0 = np.zeros(p)
        b0[0] = np.log(max(y.sum(), 1e-9) / np.exp(off).sum())

        def f(b):
            eta = X @ b + off
            mu = np.exp(eta)
            return float((mu - y * eta).sum() + 0.5 * (lam * b * b).sum()), Xt @ (mu - y) + lam * b

        res = minimize(f, b0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=30))
        beta = res.x
        log.info("poisson fit: L-BFGS %d iterations (%s)", res.nit, res.message)
    else:
        beta = np.zeros(p)
    # Newton steps with the exact (penalized) information polish what L-BFGS leaves loose on rare columns
    # (the gaussian is solved by the first); a last pass at the final coefficients gives the information
    # and the clustered score outer products for the sandwich
    def info(beta, with_meat):
        eta = X @ beta + off
        w = np.exp(eta) if family == "poisson" else np.ones(n)
        resid = y - (w if family == "poisson" else eta)
        Hm = np.zeros((p, p))
        meat = np.zeros((p, p)) if with_meat else None
        for a, e in _blocks(groups):
            Xb = X[a:e]
            Hm += (Xb.T @ Xb.multiply(w[a:e, None]).tocsr()).toarray()
            if with_meat:
                _, gi = np.unique(groups[a:e], return_inverse=True)
                Ag = sp.csr_matrix((np.ones(e - a), (gi, np.arange(e - a))), shape=(gi.max() + 1, e - a))
                S = Ag @ Xb.multiply(resid[a:e, None]).tocsr()
                meat += (S.T @ S).toarray()
        Hm[np.diag_indices(p)] += lam
        return Hm, resid, meat

    for it in range(newton):
        Hm, resid, _ = info(beta, False)
        step = cho_solve(cho_factor(Hm), Xt @ resid - lam * beta)
        beta = beta + step
        log.info("%s fit: Newton step %d, max |step| %.2e", family, it + 1, np.abs(step).max())
        if np.abs(step).max() < tol:
            break
    else:
        log.warning("%s fit: Newton not converged after %d steps (max |step| %.2e)", family, newton, np.abs(step).max())
    Hm, _, meat = info(beta, True)
    Hi = cho_solve(cho_factor(Hm), np.eye(p))
    return beta, Hi @ meat @ Hi


def _lin(beta: np.ndarray, cov: np.ndarray, idx: list[int], w: np.ndarray | None = None) -> tuple[float, float]:
    """A linear combination of coefficients (weights w, default all 1) and its SE; None = a dropped column
    (fixed at 0)."""
    w = np.ones(len(idx)) if w is None else np.asarray(w, float)
    keep = [k for k, i in enumerate(idx) if i is not None]
    idx, w = [idx[k] for k in keep], w[keep]
    return float(w @ beta[idx]), float(np.sqrt(max(w @ cov[np.ix_(idx, idx)] @ w, 0)))


def _pooled(D: Design, exposure: np.ndarray, beta, cov, shared: str, dev: str, i: int, stride: int, H: int):
    """All heroes: the exposure-weighted mean of the per-hero effects (shared + deviation). The shared
    coefficient alone is not it: against the mean deviation it is pinned only by the L2 prior."""
    dcols = [D.col(dev, hi * stride + i) for hi in range(H)]
    w = exposure[i::stride][:H].astype(float)
    w = w / max(w.sum(), 1)
    return _lin(beta, cov, [D.col(shared, i)] + dcols, np.r_[w.sum(), w])


def effects(D: Design, meta: dict, beta: np.ndarray, cov: np.ndarray, X: sp.csr_matrix, sub: np.ndarray | None,
            outcome: str, names: dict, heroes: dict, min_exposed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """-> (item-level effects, target hero x item x counter effects, holder hero x item effects). Log rate
    ratios and their SEs. sub: the rows the model was fitted on (None = all; repeats count), for exposure
    counts."""
    cc_ids, K, P, pairs = list(meta["cix"]), meta["K"], meta["P"], meta["pairs"]
    pidx = {pr: i for i, pr in enumerate(pairs)}
    pick = (lambda M: M) if sub is None else (lambda M: M[sub])
    colsum = np.asarray(pick(X).sum(0)).ravel()
    exp_ah = np.asarray(pick(meta["AH"]).sum(0)).ravel()
    exp_ph = np.asarray(pick(meta["PH"]).sum(0)).ravel()
    exp_oh = np.asarray(pick(meta["OH"]).sum(0)).ravel()
    ex = lambda k, i: (int(exp_ah[i]) if k == "a_hero" else int(exp_ph[i]) if k == "a_counter_hero"
                       else int(exp_oh[i]) if k == "own_hero" else int(colsum[D.col(k, i)]))
    H = len(meta["heroes"])
    items = []
    for j, iid in enumerate(cc_ids):
        row = dict(outcome=outcome, cc_item_id=iid, counter_id=0)
        for k in ("a", "b", "lane", "own", "ally"):
            row[f"{k}_coef"], row[f"{k}_se"] = (_pooled(D, exp_ah, beta, cov, "a", "a_hero", j, K, H) if k == "a" else
                                                _pooled(D, exp_oh, beta, cov, "own", "own_hero", j, K, H) if k == "own"
                                                else _lin(beta, cov, [D.col(k, j)]))
            row[f"{k}_n"] = ex(k, j)
        items.append(row)
        for (jj, m), pi in pidx.items():
            if jj != iid:
                continue
            c, s = _pooled(D, exp_ph, beta, cov, "a_counter", "a_counter_hero", pi, P, H)
            c2, s2 = _lin(beta, cov, [D.col("b_counter", pi)])
            items.append(dict(outcome=outcome, cc_item_id=iid, counter_id=m, a_counter_n=ex("a_counter", pi),
                              b_counter_n=ex("b_counter", pi), a_counter_coef=c, a_counter_se=s,
                              b_counter_coef=c2, b_counter_se=s2))
    hero_rows = []
    for hi, h in enumerate(meta["heroes"]):
        for j, iid in enumerate(cc_ids):
            e = ex("a_hero", hi * K + j)
            if e < min_exposed:
                continue
            base = [D.col("a", j), D.col("a_hero", hi * K + j)]
            c, s = _lin(beta, cov, base)
            hero_rows.append(dict(outcome=outcome, hero_id=h, cc_item_id=iid, counter_id=0, exposed=e, coef=c, se=s))
            for (jj, m), pi in pidx.items():
                if jj != iid:
                    continue
                e2 = ex("a_counter_hero", hi * P + pi)
                if e2 < min_exposed:
                    continue
                c2, s2 = _lin(beta, cov, base + [D.col("a_counter", pi), D.col("a_counter_hero", hi * P + pi)])
                cb, sb = _lin(beta, cov, [D.col("a_counter", pi), D.col("a_counter_hero", hi * P + pi)])
                hero_rows.append(dict(outcome=outcome, hero_id=h, cc_item_id=iid, counter_id=m, exposed=e2,
                                      coef=c2, se=s2, counter_coef=cb, counter_se=sb))
    holder_rows = []
    for hi, h in enumerate(meta["heroes"]):
        for j, iid in enumerate(cc_ids):
            e = ex("own_hero", hi * K + j)
            if e >= min_exposed:
                c, s = _lin(beta, cov, [D.col("own", j), D.col("own_hero", hi * K + j)])
                holder_rows.append(dict(outcome=outcome, hero_id=h, cc_item_id=iid, exposed=e, coef=c, se=s))
    it, hr, ho = pd.DataFrame(items), pd.DataFrame(hero_rows), pd.DataFrame(holder_rows)
    for df in (it, hr, ho):
        df["cc_item"] = df.cc_item_id.map(names)
        if "counter_id" in df:
            df["counter"] = df.counter_id.map(names)
    hr["hero"], ho["hero"] = hr.hero_id.map(heroes), ho.hero_id.map(heroes)
    return it, hr, ho


def run(st: Store):
    s = st.s
    cfg = s["analysis"].get("cc", {})
    ch = cfg.get("channels", {})
    g = GameData(s)
    rules = ccmod.load_rules()
    items = ccmod.cc_items(g, rules)
    from .cc import counter_items
    gi = g.items.reset_index().set_index("key")
    ck = counter_items(rules)
    counters = pd.DataFrame({"key": ck, "item_id": [int(gi.loc[k, "item_id"]) for k in ck]})
    cc = items[items.delivery.isin(ccmod.ACTIVE_DELIVERY | {"on_hit", "on_ability", "on_melee"})].reset_index(drop=True)
    cc_ids, counter_ids = [int(i) for i in cc.item_id], [int(i) for i in counters.item_id]
    pairs = counter_pairs(rules, cc, counters)
    log.info("cc channels: %d CC items, %d counters, %d counter x item pairs", len(cc_ids), len(counter_ids), len(pairs))
    d = build_rows(st, float(ch.get("sample_fraction", 0.25)), ch.get("landmarks_s", [540, 900, 1200, 1500, 1800]),
                   cc_ids, counter_ids, int(ch.get("lane_until_s", 720)))
    rows = d["rows"]
    log.info("cc channels: %d rows (%d matches), %d deaths in windows", len(rows), rows.match_id.nunique(), len(d["deaths"]))
    D, meta = build_design(d, cc_ids, counter_ids, pairs, float(ch.get("lam_main", 1.0)), float(ch.get("lam_dev", 4.0)))
    X, lam = D.build()
    groups = rows.match_id.to_numpy()
    off = np.log(rows.win_min.to_numpy())
    names, heroes = g.items["name"], g.heroes["name"]
    min_exp = int(ch.get("min_exposed", 300))
    out_items, out_hero, out_holder = [], [], []
    y_d = np.zeros(len(rows))
    np.add.at(y_d, d["deaths"].r.to_numpy(), 1)
    for outcome, family, y, o in (("deaths", "poisson", y_d, off),
                                  ("damage", "poisson", rows.y_dmg.to_numpy() / 100.0, off),
                                  ("takedowns", "poisson", rows.y_td.to_numpy(), off)):
        beta, cov = fit(X, y, lam, groups, family, o)
        a, b, c = effects(D, meta, beta, cov, X, None, outcome, names, heroes, min_exp)
        out_items.append(a)
        out_hero.append(b)
        out_holder.append(c)
        log.info("cc channels %s: fitted (%d params)", outcome, X.shape[1])
    # time to kill: one row per death in a window, the window's features
    dd = d["deaths"].dropna()
    dd = dd[dd.ttk > 0].sort_values("r")
    sub = dd.r.to_numpy()
    beta, cov = fit(X[sub], np.log(dd.ttk.to_numpy()), lam, groups[sub], "gaussian")
    a, b, c = effects(D, meta, beta, cov, X, sub, "ttk", names, heroes, max(min_exp // 10, 30))
    out_items.append(a)
    out_hero.append(b)
    out_holder.append(c)
    it = pd.concat(out_items, ignore_index=True)
    hr = pd.concat(out_hero, ignore_index=True)
    ho = pd.concat(out_holder, ignore_index=True)
    base = (rows.assign(deaths_pm=y_d / rows.win_min, damage_pm=rows.y_dmg / rows.win_min, takedowns_pm=rows.y_td / rows.win_min)
            .groupby("hero_id")[["deaths_pm", "damage_pm", "takedowns_pm"]].mean())
    hr = hr.merge(base, left_on="hero_id", right_index=True, how="left")
    ho = ho.merge(base, left_on="hero_id", right_index=True, how="left")
    st.write("cc_channel_items", it)
    st.write("cc_channel_hero", hr)
    st.write("cc_channel_holder", ho)
    return it, hr, ho
