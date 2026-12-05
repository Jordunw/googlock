"""Export data/results for the Deadlock Meta Analyzer page (a React page on the Next.js site).

    python -m dla.dashboard               # writes JSON into the site (settings.dashboard), then commit + push the site
    python -m dla.dashboard --out DIR     # writes the JSON files to DIR instead

The page itself lives in the site repo (src/app/deadlock-meta-analyzer); this module only writes its data:
columnar JSON tables, split per scope where a table has one, plus a copy of the item-value engine
(itemvalue.js), which the page runs live. See export() for the file layout.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .analysis.common import scopes
from .config import ROOT, load_settings
from .gamedata import GameData, slot_name

log = logging.getLogger("dla.dashboard")

IVJS = Path(__file__).with_name("itemvalue.js")       # browser item-value engine, copied into the site

# columns shipped per results table (keeps the file small)
COLS = {
    "hero_stats": ["scope", "hero_id", "hero", "games", "win_rate", "wr_lo", "wr_hi", "win_rate_shrunk", "pick_rate",
                   "ban_rate", "kills", "deaths", "assists", "souls_per_min", "wr_<25m", "wr_25-35m", "wr_35-45m",
                   "wr_45m+", "low_sample"],
    "hero_strength": ["scope", "hero_id", "hero", "strength_logit", "strength_se", "adj_win_rate", "adj_wr_lo",
                      "adj_wr_hi"],
    "hero_counters": ["scope", "hero_a", "hero_b", "name_a", "name_b", "n", "win_rate", "effect_shrunk",
                      "effect_shrunk_sd", "q_value", "low_sample"],
    "hero_synergy": ["scope", "hero_a", "hero_b", "name_a", "name_b", "n", "win_rate", "effect_shrunk",
                     "effect_shrunk_sd", "q_value", "low_sample"],
    "item_effects": ["scope", "item_id", "name", "slot", "tier", "cost", "activation", "n", "raw_win_rate",
                     "expected_win_rate", "effect", "effect_se", "effect_per_1k_souls", "q_value", "median_buy_min",
                     "sold_rate", "upgraded_rate", "heroes_n", "heroes_positive", "hero_mean_effect", "core_heroes",
                     "low_sample"],
    "hero_item_fit": ["scope", "hero_id", "hero", "item_id", "name", "tier", "n", "hero_specific", "effect_shrunk",
                      "buy_rate", "fit_predicted", "median_buy_min", "underused_proven", "underused_predicted",
                      "core", "low_sample"],
    "hero_profiles": None,  # all columns
    # item_counters: item_vs_hero_win + item_vs_hero_kill + item_vs_hero_output (see _item_counters)
    # item_impact: item_output + item_state_split (see _item_impact); item value: computed in the page (itemvalue.js)
}
OUT_METRICS = ["dmg_out", "bullet_out", "ability_out", "dmg_taken", "bullet_in", "ability_in", "mitigated", "healing",
               "self_heal", "ally_heal", "ally_barrier", "heal_prevented", "heal_lost", "kills", "deaths"]


def _item_impact(res: Path) -> pd.DataFrame | None:
    """Per (scope, item): output change after purchase (% of baseline) + win effect by game state."""
    po, ps = res / "item_output.parquet", res / "item_state_split.parquet"
    if not po.exists():
        return None
    o = pd.read_parquet(po)
    keep = ["scope", "item_id", "name", "slot", "tier", "n"]
    for m in OUT_METRICS:
        if f"{m}_pct" in o:
            o[f"{m}_pct_se"] = o[f"{m}_se"] / (o[m] / o[f"{m}_pct"]).abs()
            keep += [f"{m}_pct", f"{m}_pct_se"]
    o = o[keep]
    if ps.exists():
        s = pd.read_parquet(ps)
        w = s.pivot_table(index=["scope", "item_id"], columns="bucket",
                          values=["win_effect", "win_se", "win_n", "dmg_out_pct"], aggfunc="first")
        w.columns = [f"{v}_{b}" for v, b in w.columns]
        w = w.reset_index()
        if {"win_effect_ahead", "win_effect_behind"} <= set(w.columns):
            w["snowball"] = w.win_effect_ahead - w.win_effect_behind
            w["snowball_se"] = np.sqrt(w.win_se_ahead ** 2 + w.win_se_behind ** 2)
        o = o.merge(w, on=["scope", "item_id"], how="left")
    return o


def _item_value_inputs(res: Path) -> dict | None:
    """Inputs for the browser item-value engine (itemvalue.js computes everything live)."""
    p = res / "item_value_inputs.json"
    return json.loads(p.read_text()) if p.exists() else None


SHRED_KINDS = {"enemy_bullet_resist_down", "enemy_spirit_resist_down"}
DEBUFF_KINDS = SHRED_KINDS | {"slow", "stun_s", "silence_s", "disarm_s", "enemy_heal_down", "enemy_damage_down",
                              "enemy_spirit_damage_down", "enemy_fire_rate_down"}
BULLET_DEF = {"resist_bullet", "immune_bullet_s", "enemy_fire_rate_down", "reflect_bullet"}
SPIRIT_DEF = {"resist_spirit", "enemy_spirit_damage_down", "reflect_spirit"}


def _item_kinds(it: dict, rules: dict) -> set:
    """What an item card does, in item_rules.yaml kinds (property rules, remaps and added effects)."""
    props, ov = rules["props"], rules["items"].get(it["key"]) or {}
    remap, skip = ov.get("remap") or {}, set(ov.get("skip") or [])
    kinds = {e["kind"] for e in ov.get("add") or []}
    for b in it["blocks"]:
        for p in b["props"]:
            if p["k"] in skip:
                continue
            k = remap.get(p["k"]) or (props.get(p["k"]) or {}).get("kind")
            if k and k != "ignore" and p["v"]:
                kinds.add(k)
    return kinds


def _counterbuy_meta(s, iv_inputs: dict | None) -> dict:
    """Counterbuy planner defaults (settings.counterbuy) plus, per item id: team stacking (confirmed items
    and passive resist shred), refresh-only debuffs (actives) and the damage type it defends against."""
    cfg = dict(s.raw.get("counterbuy") or {})
    stacking, refresh, defense = {}, [], {}
    if iv_inputs:
        confirmed = cfg.get("team_stacking") or {}
        shred = float(cfg.get("shred_stacking_bonus", 0))
        for it in iv_inputs["items"]:
            kinds = _item_kinds(it, iv_inputs["rules"])
            iid = str(it["item_id"])
            active = str(it.get("activation") or "").lower() not in ("passive", "")
            if it["key"] in confirmed:
                stacking[iid] = float(confirmed[it["key"]])
            elif shred and kinds & SHRED_KINDS and not active:
                stacking[iid] = shred
            if active and kinds & DEBUFF_KINDS:
                refresh.append(iid)
            b, sp = bool(kinds & BULLET_DEF), bool(kinds & SPIRIT_DEF)
            if b or sp:
                defense[iid] = "both" if (b and sp) else "bullet" if b else "spirit"
        unknown = set(confirmed) - {it["key"] for it in iv_inputs["items"]}
        if unknown:
            log.warning("counterbuy.team_stacking: unknown item keys %s", sorted(unknown))
    cfg.update(team_stacking=stacking, refresh_only=refresh, defense=defense)
    return cfg


def _item_counters(res: Path) -> pd.DataFrame | None:
    """One row per (scope, item, enemy hero): win-delta signal + offensive / defensive kill share + time to
    kill (dttk: log change in how long holders take to die to the hero, ottk: to kill it) + enemy output."""
    pw, pk = res / "item_vs_hero_win.parquet", res / "item_vs_hero_kill.parquet"
    if not (pw.exists() and pk.exists()):
        return None
    keys = ["scope", "item_id", "enemy_hero"]
    w = pd.read_parquet(pw)[keys + ["item", "tier", "enemy", "n", "effect_with", "delta_shrunk", "delta_shrunk_sd",
                                    "q_value", "low_sample"]]
    w = w[w.n >= MIN_ROWS["item_vs_hero_win"][1]]
    k = pd.read_parquet(pk)
    k = k[k.holder_events >= MIN_ROWS["item_vs_hero_kill"][1]]
    for d, pre in (("offensive", "off"), ("defensive", "def")):
        # the page's *_lor keys hold the log of the hero- and lane-standardized kill-share rate ratio
        x = k[k.direction == d][keys + ["holder_events", "log_rr_shrunk", "log_rr_shrunk_sd", "q_value", "low_sample"]]
        x = x.rename(columns={"holder_events": f"{pre}_n", "log_rr_shrunk": f"{pre}_lor", "log_rr_shrunk_sd": f"{pre}_lor_sd",
                              "q_value": f"{pre}_q", "low_sample": f"{pre}_low"})
        w = w.merge(x, on=keys, how="left")
    pt = res / "item_vs_hero_ttk.parquet"
    if pt.exists():
        t = pd.read_parquet(pt)
        t = t[t.n >= MIN_ROWS["item_vs_hero_ttk"][1]]
        for d, pre in (("victim", "dttk"), ("killer", "ottk")):
            x = t[t.direction == d][keys + ["n", "delta_shrunk", "delta_shrunk_sd", "q_value", "low_sample"]]
            x = x.rename(columns={"n": f"{pre}_n", "delta_shrunk": pre, "delta_shrunk_sd": f"{pre}_sd",
                                  "q_value": f"{pre}_q", "low_sample": f"{pre}_low"})
            w = w.merge(x, on=keys, how="left")
    po = res / "item_vs_hero_output.parquet"
    if po.exists():
        o = pd.read_parquet(po)
        cols = {"n": "out_n", "e_dmg_out_pct": "e_dmg_pct", "e_healing_pct": "e_heal_pct",
                "dmg_taken_delta_pct": "taken_delta_pct"}
        if "e_dmg_out_se" in o:      # % SE from the absolute SE and the baseline implied by mean / pct
            o["e_dmg_pct_se"] = o.e_dmg_out_se / (o.e_dmg_out / o.e_dmg_out_pct).abs()
            cols["e_dmg_pct_se"] = "e_dmg_pct_se"
        o = o[keys + [c for c in cols if c in o]].rename(columns=cols)
        w = w.merge(o, on=keys, how="left")
    return w


CC_TABLES = {   # crowd-control tables (dla/analysis/cc.py), shipped whole; list columns joined for display
    "cc_items": None, "hero_cc_profile": None,
    "cc_provocation": ["item_id", "item", "enemy_hero", "enemy", "landmark_min", "base_rate", "buy_rate_facing", "coef", "se",
                       "odds_ratio", "extra_buyers", "n_facing"],
    "cc_counter_response": ["counter_id", "counter", "hero_id", "hero", "cc_item_id", "cc_item", "coef", "se", "coef_all_heroes",
                            "odds_ratio_per_holder", "base_hazard", "exposed"],
    "hero_counter_holdings": ["hero_id", "hero", "item_id", "item", "minute", "share", "players"],
}


def _cc_tables(res: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for name, cols in CC_TABLES.items():
        p = res / f"{name}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if cols:
            df = df[[c for c in cols if c in df.columns]]
        for c in df.columns:
            if df[c].map(lambda v: isinstance(v, (list, np.ndarray))).any():
                df[c] = df[c].map(lambda v: ", ".join(map(str, v)) if isinstance(v, (list, np.ndarray)) and len(v) else None)
        out[name] = df
    return out


CH_OUT = ("deaths", "damage", "takedowns", "ttk")


def _cc_channels(res: Path) -> dict[str, pd.DataFrame]:
    """CC channel effects (dla/analysis/cc_channels.py) pivoted for the CC tab: each outcome's effect as a
    fraction change (exp(coef) - 1) with its SE on the log scale (~ the fraction's SE for small effects).

    cc_channel_items     per CC item, all heroes: on a target facing >= 1 holder (a), the extra from a second
                         holder (b), a lane opponent holding it (lane), the holder itself (own), its teammates (ally)
    cc_channel_counters  per CC item x counter, all heroes: the change in the item's effect on a target holding the
                         counter (cut), the effect left (with), and a second holder's extra against it (second_with)
    cc_channel_hero      per hero x CC item x counter held (0 = none that answers it): the effect on that hero
    cc_channel_holder    per hero x CC item: holding it vs not, for that hero (payoff and self-risk)
    """
    out = {}
    p = res / "cc_channel_items.parquet"
    if p.exists():
        it = pd.read_parquet(p)
        base, cnt = it[it.counter_id == 0], it[it.counter_id != 0]
        w, wc = None, None
        for o in CH_OUT:
            x = base[base.outcome == o].set_index(["cc_item_id", "cc_item"])
            cols = {}
            for k in ("a", "b", "lane", "own", "ally"):
                cols[f"{o}_{k}"], cols[f"{o}_{k}_se"] = np.expm1(x[f"{k}_coef"]), x[f"{k}_se"]
                if o == "deaths":
                    cols[f"{k}_n"] = x[f"{k}_n"]
            f = pd.DataFrame(cols)
            w = f if w is None else w.join(f, how="outer")
            c = (cnt[cnt.outcome == o].drop(columns=["a_coef", "b_coef"], errors="ignore")
                 .merge(x[["a_coef", "b_coef"]].reset_index(), on=["cc_item_id", "cc_item"]))
            c = c.set_index(["cc_item_id", "cc_item", "counter_id", "counter"])
            f = pd.DataFrame({f"{o}_cut": np.expm1(c.a_counter_coef), f"{o}_cut_se": c.a_counter_se,
                              f"{o}_with": np.expm1(c.a_coef + c.a_counter_coef),
                              f"{o}_second_with": np.expm1(c.b_coef + c.b_counter_coef), f"{o}_second_cut_se": c.b_counter_se})
            if o == "deaths":
                f["n"], f["n_2"] = c.a_counter_n, c.b_counter_n
            wc = f if wc is None else wc.join(f, how="outer")
        out["cc_channel_items"] = w.reset_index()
        out["cc_channel_counters"] = wc.reset_index()
    p = res / "cc_channel_hero.parquet"
    if p.exists():
        h = pd.read_parquet(p)
        keys = ["hero_id", "cc_item_id", "cc_item", "counter_id"]
        w = None
        for o in CH_OUT:
            x = h[h.outcome == o].set_index(keys)
            f = pd.DataFrame({o: np.expm1(x.coef), f"{o}_se": x.se, f"{o}_n": x.exposed})
            if "counter_coef" in x:
                f[f"{o}_cut"], f[f"{o}_cut_se"] = np.expm1(x.counter_coef), x.counter_se
            w = f if w is None else w.join(f, how="outer")
        w = w.reset_index()
        names = h.drop_duplicates("counter_id").set_index("counter_id").counter
        w["counter"] = w.counter_id.map(names).where(w.counter_id != 0)
        out["cc_channel_hero"] = w
    p = res / "cc_channel_holder.parquet"
    if p.exists():
        h = pd.read_parquet(p)
        w = None
        for o in CH_OUT:
            x = h[h.outcome == o].set_index(["hero_id", "cc_item_id", "cc_item"])
            f = pd.DataFrame({o: np.expm1(x.coef), f"{o}_se": x.se, f"{o}_n": x.exposed})
            w = f if w is None else w.join(f, how="outer")
        out["cc_channel_holder"] = w.reset_index()
    return out


def _patch_diff(s, res: Path) -> tuple[dict, dict | None]:
    """Patch changes tab (dla/patchdiff.py): previous window vs this one, with the changelog lines in between.
    -> (data tables, meta) or ({}, None) when there is no older archive (never fails the dashboard)."""
    from . import patchdiff
    try:
        d = patchdiff.build(s, res)
    except Exception as e:                      # a malformed archive must not take the dashboard down
        log.warning("patch diff skipped: %s", e)
        return {}, None
    if d is None:
        return {}, None
    data = {}
    for k in ("heroes", "items"):
        df = d[k].copy()
        df["changes"] = df.changes.map(lambda v: json.dumps(v) if isinstance(v, list) else None)
        data[f"patch_{k}"] = df
    return data, dict(prev_date=d["prev_date"], cur_date=d["cur_date"], changelogs=d["changelogs"])


def _hero_item_extras(res: Path, fit: pd.DataFrame) -> pd.DataFrame:
    """Add core-item landmark effects and per-hero output changes to hero_item_fit rows."""
    keys = ["scope", "hero_id", "item_id"]
    pc = res / "hero_core_items.parquet"
    if pc.exists():
        c = pd.read_parquet(pc)
        if not c.empty:
            c = c[keys + ["on_time_effect", "on_time_se", "on_time_rate", "landmark_s", "q_value"]] \
                .rename(columns={"q_value": "on_time_q"})
            fit = fit.merge(c, on=keys, how="left")
    ph = res / "hero_item_output.parquet"
    if ph.exists():
        h = pd.read_parquet(ph)
        cols = {f"{m}_pct": f"out_{m}_pct" for m in ("dmg_out", "dmg_taken", "healing") if f"{m}_pct" in h}
        fit = fit.merge(h[keys + list(cols)].rename(columns=cols), on=keys, how="left")
    return fit


# Rows below these sample sizes carry no usable signal and are not shipped (rows between
# these and the analysis min_* thresholds are shipped flagged low_sample).
MIN_ROWS = {"hero_counters": ("n", 100), "hero_synergy": ("n", 100), "hero_item_fit": ("n", 30),
            "item_vs_hero_win": ("n", 100), "item_vs_hero_kill": ("holder_events", 30), "item_vs_hero_ttk": ("n", 30)}


def _sig(v: float, digits: int = 4) -> float:
    return float(f"{v:.{digits}g}")


def _columnar(df: pd.DataFrame) -> dict:
    out = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_float_dtype(s):
            out[c] = [None if not np.isfinite(v) else _sig(v) for v in s]
        elif pd.api.types.is_bool_dtype(s):
            out[c] = [int(v) for v in s]
        elif pd.api.types.is_integer_dtype(s):
            out[c] = [int(v) for v in s]
        else:
            vals = [None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in s]
            uniq = sorted({v for v in vals if v is not None})
            if len(uniq) < len(vals) / 4:      # dictionary-encode repetitive strings
                pos = {v: i for i, v in enumerate(uniq)}
                out[c] = dict(d=uniq, i=[-1 if v is None else pos[v] for v in vals])
            else:
                out[c] = vals
    return out


def _slug(scope: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", scope.lower()).strip("-")


def _json_safe(o):
    """NaN / inf -> None (JSON has no NaN; the page parses these files with JSON.parse)."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, np.generic):
        return _json_safe(o.item())
    return o


def collect(s) -> tuple[dict[str, pd.DataFrame], dict, dict | None]:
    """-> (tables to ship, page meta, item-value engine inputs)."""
    res = s.data_dir / "results"
    g = GameData(s)
    tables: dict[str, pd.DataFrame] = {}
    for name, cols in COLS.items():
        p = res / f"{name}.parquet"
        if not p.exists():
            log.warning("missing %s; tab will be empty", name)
            continue
        df = pd.read_parquet(p)
        if cols:
            df = df[[c for c in cols if c in df.columns]]
        if "slot" in df.columns:          # results written before the slot rename
            df["slot"] = df["slot"].map(slot_name)
        if name in MIN_ROWS:
            col, lo = MIN_ROWS[name]
            df = df[df[col] >= lo]
        if name == "hero_item_fit":
            df = _hero_item_extras(res, df)
        tables[name] = df
    ic = _item_counters(res)
    if ic is not None:
        tables["item_counters"] = ic
    ii = _item_impact(res)
    if ii is not None:
        tables["item_impact"] = ii
    pdata, pmeta = _patch_diff(s, res)
    for name in ("hero_builds", "hero_build_items", "hero_build_swaps",                   # Builds tab
                 "hero_ability_choices", "hero_ability_timing", "hero_ability_paths"):    # Ability builds tab
        p = res / f"{name}.parquet"
        if p.exists():
            pdata[name] = pd.read_parquet(p)
    tables.update({**_cc_tables(res), **_cc_channels(res), **pdata})
    iv_inputs = _item_value_inputs(res)

    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    clean = (s.data_dir / "clean").as_posix()
    win = con.execute(f"""
        SELECT strftime(min(start_time), '%Y-%m-%d %H:%M UTC'), strftime(max(start_time), '%Y-%m-%d %H:%M UTC'), count(*), count(*) FILTER (WHERE match_mode = 'Ranked'),
               count(*) FILTER (WHERE in_scope)
        FROM '{clean}/matches.parquet'""").fetchone()
    by_scope = {}
    for sc in scopes(s):
        w = sc.where.replace("m.", "")
        by_scope[sc.name] = con.execute(f"SELECT count(*) FROM '{clean}/matches.parquet' WHERE {w}").fetchone()[0]
    hs = tables.get("hero_stats")
    heroes = [] if hs is None else [dict(id=int(i), name=str(n)) for i, n in
                                    hs.drop_duplicates("hero_id").sort_values("hero")[["hero_id", "hero"]].itertuples(index=False)]
    now = dt.datetime.now(dt.timezone.utc)
    meta = dict(
        version=now.strftime("%Y%m%d%H%M%S"),
        generated=now.strftime("%Y-%m-%d %H:%M UTC"),
        patch_start=s.patch_start.strftime("%Y-%m-%d %H:%M UTC"),
        first_match=str(win[0])[:16], last_match=str(win[1])[:16], matches=win[2], ranked=win[3], in_scope=win[4],
        matches_by_scope=by_scope, scopes=[dict(name=sc.name, slug=_slug(sc.name)) for sc in scopes(s)],
        heroes=heroes, game_version=g.version.get("VersionDate", "?"),
        brackets=list(s["skill"]["brackets"]), focus_bracket=s["skill"].get("focus_bracket"),
        min_effect=s["analysis"]["fits"]["min_effect"],
        min_known_players=s["skill"]["min_known_players"],
        season_starts=[str(x) for x in s["skill"].get("season_starts") or []],
        core_buy_rate=s["analysis"]["items"].get("core_buy_rate", 0.5),
        counterbuy=_counterbuy_meta(s, iv_inputs),
        fight_s=((iv_inputs or {}).get("A") or {}).get("combat_s"),
        patch=pmeta,
    )
    return tables, meta, iv_inputs


def _write_json(path: Path, obj) -> int:
    txt = json.dumps(_json_safe(obj), separators=(",", ":"), allow_nan=False)
    path.write_text(txt, encoding="utf-8")
    return len(txt)


def export(tables: dict[str, pd.DataFrame], meta: dict, iv_inputs: dict | None, out: Path) -> int:
    """Write the page's data to `out` (a folder the site serves as static files):
      meta.json            window, scopes, heroes, counterbuy defaults, patch info, and the table index
      <table>.json         columnar rows (see _columnar) for tables without a scope column
      <table>.<scope>.json one file per scope (slug of the scope name, scope column dropped) for the others,
                           so the page only downloads the bracket it shows
      item_value.json      inputs of the browser item-value engine (Item value tab)
    Other .json files in `out` (tables no longer produced) are removed. -> total bytes written."""
    out.mkdir(parents=True, exist_ok=True)
    names = [sc["name"] for sc in meta["scopes"]]
    slug = {sc["name"]: sc["slug"] for sc in meta["scopes"]}
    written, index, size = set(), {}, 0

    def put(stem: str, obj):
        nonlocal size
        size += _write_json(out / f"{stem}.json", obj)
        written.add(f"{stem}.json")

    for name, df in tables.items():
        df = df.reset_index(drop=True)
        if "scope" in df.columns:
            extra = sorted(set(df.scope.dropna()) - set(names))
            if extra:
                log.warning("%s: rows for unknown scopes %s are not shipped", name, extra)
            for sc in names:
                put(f"{name}.{slug[sc]}", _columnar(df[df.scope == sc].drop(columns="scope")))
            index[name] = dict(split=True, rows=int(df.scope.isin(names).sum()))
        else:
            put(name, _columnar(df))
            index[name] = dict(split=False, rows=len(df))
    raw = []
    if iv_inputs is not None:
        put("item_value", iv_inputs)
        raw.append("item_value")
    put("meta", {**meta, "tables": index, "raw": raw})
    for p in out.glob("*.json"):
        if p.name not in written:
            p.unlink()
    return size


ENGINE_HEADER = ("// Generated by deadlock-analysis (python -m dla.dashboard) from dla/itemvalue.js.\n"
                 "// Edit it there: `python -m dla.itemvalue --check` keeps it in step with itemvalue.py.\n")


def build(settings_path=None, out: str | None = None) -> Path:
    s = load_settings(settings_path)
    cfg = s.raw.get("dashboard") or {}
    site = (ROOT / cfg["site_dir"]).resolve() if cfg.get("site_dir") and not out else None
    if out:
        data_dir = Path(out).resolve()
    elif site:
        data_dir = site / cfg.get("data_path", "public/data/deadlock-meta")
    else:
        data_dir = s.data_dir / "dashboard" / "data"
    if site and not site.exists():
        raise SystemExit(f"dashboard.site_dir {site} does not exist")
    tables, meta, iv_inputs = collect(s)
    size = export(tables, meta, iv_inputs, data_dir)
    log.info("dashboard data written to %s (%d tables, %.1f MB)", data_dir, len(tables), size / 1e6)
    if site and cfg.get("engine_path"):
        eng = site / cfg["engine_path"]
        eng.parent.mkdir(parents=True, exist_ok=True)
        with open(eng, "w", encoding="utf-8", newline="\n") as f:
            f.write(ENGINE_HEADER + IVJS.read_text(encoding="utf-8"))
        log.info("item-value engine copied to %s", eng)
    return data_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings")
    ap.add_argument("--out", help="write the data files here instead of the site (dashboard.site_dir)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(a.settings, a.out)


if __name__ == "__main__":
    main()
