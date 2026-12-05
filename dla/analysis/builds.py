"""Build archetypes per hero, with suggested swaps (the Builds tab).

1. Each player's build = the distinct items bought in the first `horizon_min` minutes, minus components that
   were consumed into an upgrade (the upgrade itself counts).
2. Archetypes: per hero, the winning players of the focus bracket (the builds that work) are clustered by
   item-set overlap (k-means on L2-normalised item vectors = cosine), k = 2..k_max picked by silhouette with
   every archetype holding >= min_share of them (k = 1 when no split is clear). Every in-scope player of the
   hero (all brackets, wins and losses) is then assigned to the nearest archetype.
3. Per archetype: share of players, raw win rate and the state-adjusted effect = the mean over its players of
   their purchases' residual (won - P(win | state at purchase), minus the all-hero baseline of the same tier
   and tick: the items' own effects), relative to the hero's mean; SE over players. The core list: items held
   by >= core_share of its players, in order of their median buy minute, with the median souls at purchase.
   The published in-game builds its players had selected (hero_build_id) when the data has them, named from the
   deadlock-api builds endpoint (cached in work/build_names.json; lookup_build_names: false to skip).
4. Swaps: each core item gets a score for this hero = weighted z-scores of its hero-specific effect
   (hero_item_effects.effect_shrunk), its profile-predicted fit (item effect + hero_item_fit.fit_predicted) and
   its item-value ROI for this hero at the item's stage (dla/itemvalue.py). Alternatives: items of the same shop
   tier and slot type not already in the core list; components that build into a later core item are kept
   (swapping them breaks the upgrade). An alternative is suggested when it beats the core item by swap_margin
   (in SDs of the score) and its measured effect on this hero is better by at least min_evidence standard errors
   of the difference (the value model does not price escapes or utility, so fit and value only rank the swaps
   the match data supports). Each z-score is capped at +-2.

Needs the items stage (scored purchases, hero_item_effects) and fits (hero_item_fit).
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .. import itemvalue
from ..gamedata import GameData
from .common import Store

log = logging.getLogger("dla.analysis.builds")


def player_builds(st: Store, horizon_s: int) -> pd.DataFrame:
    """Long table: match_id, player_slot, hero_id, won, bracket, item_id (distinct, first buy before horizon_s)."""
    return st.q(f"""
        SELECT pu.match_id, pu.player_slot, pu.hero_id, any_value(pu.won) won, any_value(m.bracket) bracket,
               pu.item_id, min(pu.buy_t) t, median(pu.souls_at_buy) souls
        FROM purchases_s pu JOIN matches_s m USING (match_id)
        WHERE m.in_scope AND pu.buy_t <= {horizon_s} AND coalesce(pu.removed_how, '') <> 'upgraded'
        GROUP BY pu.match_id, pu.player_slot, pu.hero_id, pu.item_id
    """)


def player_effects(st: Store) -> pd.DataFrame:
    """Per player: mean over its purchases (tier >= 2) of y - pe minus the all-hero (tier, tick) baseline."""
    return st.q("""
        WITH base AS (SELECT tier, tick, avg(y - pe) b FROM scored WHERE in_scope GROUP BY ALL)
        SELECT s.match_id, s.player_slot, avg((s.y - s.pe) - base.b) r, count(*) n, avg(s.pe * (1 - s.pe)) v
        FROM scored s JOIN base USING (tier, tick)
        WHERE s.in_scope AND s.tier >= 2
        GROUP BY ALL
    """)


def cluster(X: np.ndarray, k_max: int, min_share: float, seed: int = 0) -> tuple[np.ndarray, int, float]:
    """Archetype centroids (unit vectors) for the rows of X (players x items, 0/1). -> (centroids, k, silhouette)."""
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    best = (Xn.mean(0, keepdims=True), 1, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Xn), min(len(Xn), 3000), replace=False)
    for k in range(2, k_max + 1):
        if len(Xn) < 20 * k:
            break
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(Xn)
        shares = np.bincount(km.labels_, minlength=k) / len(Xn)
        if shares.min() < min_share:
            continue
        sil = silhouette_score(Xn[idx], km.labels_[idx], metric="cosine")
        if sil > best[2] + 0.01:
            best = (km.cluster_centers_, k, float(sil))
    C = best[0] / np.maximum(np.linalg.norm(best[0], axis=1, keepdims=True), 1e-9)
    return C, best[1], best[2]


def hero_item_scores(st: Store, g: GameData, weights: dict, stage_by_tier: dict) -> pd.DataFrame:
    """Per (hero, item): hero-specific effect, predicted fit, item-value ROI at the item's stage, and the
    weighted z-score combination used to rank swaps."""
    he = pd.read_parquet(st.results / "hero_item_effects.parquet")
    he = he[he.scope == "All"][["hero_id", "item_id", "effect_shrunk", "hero_specific_sd", "item_effect", "n"]]
    fp = st.results / "hero_item_fit.parquet"
    if fp.exists():
        fit = pd.read_parquet(fp)
        fit = fit[fit.scope == "All"][["hero_id", "item_id", "fit_predicted"]]
        he = he.merge(fit, on=["hero_id", "item_id"], how="left")
    else:
        he["fit_predicted"] = np.nan
    inputs = itemvalue.build_inputs(st.s)
    eng = itemvalue.Engine(inputs)
    rows = []
    tiers = g.items.reset_index().set_index("item_id").tier
    for h in inputs["heroes"]:
        df = eng.run(hero_id=h["id"])[0]
        df["want"] = df.tier.map(lambda t: stage_by_tier.get(int(t), stage_by_tier.get(str(int(t)), "mid")))
        df = df[df.stage == df.want]
        rows.append(df.assign(hero_id=h["id"])[["hero_id", "item_id", "roi"]])
    roi = pd.concat(rows, ignore_index=True)
    x = he.merge(roi, on=["hero_id", "item_id"], how="outer")
    x["tier"] = x.item_id.map(tiers)
    x["fit_total"] = x.item_effect + x.fit_predicted.fillna(0)
    parts = {"hero_effect": "effect_shrunk", "fit": "fit_total", "value": "roi"}
    score = 0.0
    for name, col in parts.items():
        v = x[col]
        z = ((v - v.mean()) / (v.std() or 1)).clip(-2, 2)   # over all hero x item pairs; capped so no one part rules
        x[f"z_{name}"] = z
        score = score + float(weights.get(name, 0)) * z.fillna(0)
    x["score"] = score
    return x


BUILDS_API = "https://api.deadlock-api.com/v1/builds?build_id={}&only_latest=true"


def build_names(st: Store, ids: set[int], max_new: int = 400) -> dict[int, str]:
    """Names of published in-game builds by id from the deadlock-api builds endpoint, cached in
    work/build_names.json (only the ids are sent). Ids under 100 are not community builds (no entry). A failed
    lookup leaves the id unnamed; the run never fails on it."""
    import urllib.request
    cache_p = st.s.data_dir / "work" / "build_names.json"
    cache_p.parent.mkdir(exist_ok=True)
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    todo = [i for i in sorted(ids) if i >= 100 and str(i) not in cache][:max_new]
    fails = 0
    for i in todo:
        try:
            req = urllib.request.Request(BUILDS_API.format(i), headers={"User-Agent": "dla-analysis/0.1"})
            with urllib.request.urlopen(req, timeout=15) as r:
                d = json.loads(r.read().decode("utf-8"))
            cache[str(i)] = (d[0]["hero_build"].get("name") or "").strip() if d else ""
        except Exception as e:                    # network down / rate limited: skip, keep what we have
            fails += 1
            if fails >= 5:
                log.warning("build name lookups failing (%s); stopping", e)
                break
    cache_p.write_text(json.dumps(cache), encoding="utf-8")
    log.info("build names: %d looked up, %d cached, %d failures", len(todo), len(cache), fails)
    return {int(k): v for k, v in cache.items() if v}


def run(st: Store):
    s = st.s
    cfg = s["analysis"].get("builds", {})
    g = GameData(s)
    items = g.items.reset_index()[["item_id", "name", "tier", "slot", "cost", "component_ids"]]
    names, heroes = items.set_index("item_id").name, g.heroes["name"]
    horizon = int(cfg.get("horizon_min", 30)) * 60
    focus = cfg.get("bracket") or s["skill"].get("focus_bracket")
    k_max, min_share = int(cfg.get("k_max", 4)), float(cfg.get("min_share", 0.12))
    core_share, min_players = float(cfg.get("core_share", 0.4)), int(cfg.get("min_players", 400))
    pb = player_builds(st, horizon)
    pe = player_effects(st)
    has_build_id = "hero_build_id" in {r[0] for r in st.con.execute("DESCRIBE players").fetchall()}
    bid = (st.q("SELECT match_id, player_slot, hero_build_id FROM players_s WHERE hero_build_id > 0")
           if has_build_id else None)
    iv_stage = (s["item_value"].get("stage_by_tier") or {1: "early", 2: "early", 3: "mid", 4: "late"})
    sc = hero_item_scores(st, g, cfg.get("weights", {"hero_effect": 1.0, "fit": 0.5, "value": 0.5}), iv_stage)
    comp_of = {}                                   # component -> items it builds into
    for p, comps in zip(items.item_id, items.component_ids):
        for c in comps:
            comp_of.setdefault(int(c), set()).add(int(p))
    slot_of, tier_of = items.set_index("item_id").slot, items.set_index("item_id").tier
    arch_rows, item_rows, swap_rows = [], [], []
    for h, ph in pb.groupby("hero_id"):
        players = ph[["match_id", "player_slot", "won", "bracket"]].drop_duplicates(["match_id", "player_slot"])
        if len(players) < min_players:
            continue
        cols = sorted(ph.item_id.unique())
        cix = {c: i for i, c in enumerate(cols)}
        pk = players.set_index(["match_id", "player_slot"]).index
        pidx = {k: i for i, k in enumerate(pk)}
        X = np.zeros((len(players), len(cols)), np.float32)
        X[[pidx[(a, b)] for a, b in zip(ph.match_id, ph.player_slot)], ph.item_id.map(cix).to_numpy()] = 1
        disc = (players.won.to_numpy().astype(bool)) & ((players.bracket == focus).to_numpy() if focus else True)
        if disc.sum() < max(100, min_players // 4):
            disc = players.won.to_numpy().astype(bool)          # focus bracket too thin: all winners
        C, k, sil = cluster(X[disc], k_max, min_share)
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        lab = (Xn @ C.T).argmax(1)
        players = players.assign(arch=lab)
        pr = players.merge(pe, on=["match_id", "player_slot"], how="left")
        hero_mean = pr.r.mean()
        hs = sc[sc.hero_id == h].set_index("item_id")
        for a in range(k):
            m = lab == a
            pa = pr[pr.arch == a]
            prev = X[m].mean(0)
            core = [cols[j] for j in np.argsort(-prev) if prev[j] >= core_share]
            sub = ph.merge(players[m][["match_id", "player_slot"]], on=["match_id", "player_slot"])
            med = sub[sub.item_id.isin(core)].groupby("item_id").agg(t=("t", "median"), souls=("souls", "median"))
            core = sorted(core, key=lambda c: med.t.get(c, 1e9))
            # distinctive items: prevalence here vs in the hero's other archetypes
            other = X[~m].mean(0) if (~m).any() else np.zeros(len(cols))
            lift = sorted(range(len(cols)), key=lambda j: -(prev[j] - other[j]))
            tag = [names.get(cols[j], str(cols[j])) for j in lift[:3] if prev[j] >= core_share]
            r = pa.r.dropna()
            row = dict(hero_id=int(h), archetype=a, k=k, silhouette=sil, name=" · ".join(tag) or "Standard",
                       players=int(m.sum()), share=float(m.mean()), raw_win_rate=float(pa.won.mean()),
                       effect=float(r.mean() - hero_mean) if len(r) else np.nan,
                       effect_se=float(r.std() / np.sqrt(len(r))) if len(r) > 1 else np.nan,
                       winners_in_discovery=int((disc & m).sum()))
            if bid is not None:
                b = bid.merge(players[m][["match_id", "player_slot"]], on=["match_id", "player_slot"])
                top = b.hero_build_id.value_counts().head(3)
                row["build_ids"] = json.dumps([[int(i), round(float(c) / max(int(m.sum()), 1), 4)] for i, c in top.items()])
            arch_rows.append(row)
            core_set = set(core)
            for order, c in enumerate(core):
                cur = hs.loc[c] if c in hs.index else None
                keep = bool(comp_of.get(int(c), set()) & core_set)
                item_rows.append(dict(hero_id=int(h), archetype=a, order=order, item_id=int(c), prevalence=float(prev[cix[c]]),
                                      median_min=float(med.t.get(c, np.nan)) / 60, median_souls=float(med.souls.get(c, np.nan)),
                                      score=float(cur.score) if cur is not None else np.nan,
                                      hero_effect=float(cur.effect_shrunk) if cur is not None else np.nan,
                                      fit=float(cur.fit_total) if cur is not None else np.nan,
                                      roi=float(cur.roi) if cur is not None else np.nan, component_of_core=keep))
                if keep or cur is None or not np.isfinite(cur.score):
                    continue
                cand = hs[(hs.tier == tier_of.get(c)) & (~hs.index.isin(core_set))]
                cand = cand[cand.index.map(lambda i: slot_of.get(i) == slot_of.get(c))]
                cand = cand[cand.score > cur.score + float(cfg.get("swap_margin", 0.5))]
                # backed by the match data: the alternative's measured effect on this hero beats the current one's by
                # at least min_evidence SE of the difference (the value model cannot price escapes, so fit and ROI
                # only rank the swaps the data supports: no Warp Stone -> Fortitude on ROI alone)
                if np.isfinite(cur.effect_shrunk):
                    se = np.sqrt(cand.hero_specific_sd.fillna(1) ** 2 + (cur.hero_specific_sd if np.isfinite(cur.hero_specific_sd) else 1) ** 2)
                    cand = cand[(cand.effect_shrunk - cur.effect_shrunk) >= float(cfg.get("min_evidence", 0.5)) * se]
                else:
                    cand = cand.iloc[0:0]
                cand = cand.sort_values("score", ascending=False)
                for alt, ar in cand.head(3).iterrows():
                    swap_rows.append(dict(hero_id=int(h), archetype=a, item_id=int(c), alt_item_id=int(alt),
                                          delta=float(ar.score - cur.score),
                                          d_hero_effect=float(ar.effect_shrunk - cur.effect_shrunk) if np.isfinite(ar.effect_shrunk) and np.isfinite(cur.effect_shrunk) else np.nan,
                                          d_fit=float(ar.fit_total - cur.fit_total) if np.isfinite(ar.fit_total) and np.isfinite(cur.fit_total) else np.nan,
                                          d_roi=float(ar.roi - cur.roi) if np.isfinite(ar.roi) and np.isfinite(cur.roi) else np.nan))
        log.info("builds %-14s %d archetypes (silhouette %.2f) from %d winners; %d players", heroes.get(h, h), k, sil,
                 int(disc.sum()), len(players))
    ar = pd.DataFrame(arch_rows)
    ar["hero"] = ar.hero_id.map(heroes)
    if "build_ids" in ar and cfg.get("lookup_build_names", True):
        ids = {i for v in ar.build_ids.dropna() for i, _ in json.loads(v)}
        nm = build_names(st, ids)
        ar["build_ids"] = ar.build_ids.map(lambda v: None if not isinstance(v, str) else
                                           json.dumps([[i, f, nm.get(i)] for i, f in json.loads(v)]))
    it = pd.DataFrame(item_rows)
    it["item"], it["tier"] = it.item_id.map(names), it.item_id.map(tier_of)
    sw = pd.DataFrame(swap_rows)
    if not sw.empty:
        sw["item"], sw["alt_item"] = sw.item_id.map(names), sw.alt_item_id.map(names)
    st.write("hero_builds", ar)
    st.write("hero_build_items", it)
    st.write("hero_build_swaps", sw)
    return ar, it, sw
