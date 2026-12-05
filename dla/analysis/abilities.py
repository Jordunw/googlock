"""Ability builds: where each hero puts its ability points first, and what getting a T3 on time is worth.

Every ability takes four points: unlock, T1, T2, T3 (abilities.parquet has one row per point; the level is
the point's rank among the player's points in that ability). Decisions per player:
  unlock_1     the first ability unlocked (in the first seconds: the state is the pre-game draft/skill)
  t1_1         the first ability upgraded to T1
  t3_1, t3_2   the first and second non-ultimate ability taken to T3 (the max order; the third is forced)
Each decision is scored like a purchase (items.score_events): residual = won - P(win | state at that
second), compared with the same hero's other choices for that decision at the same stats tick. Effect =
the mean residual of choosing that ability minus that baseline: what taking it then is worth against what
the hero's other players took at that point.

hero_ability_timing   T3 of each ability (and of the ultimate) by the landmark tick at/after its median T3
                      minute vs not, among players whose match is still running: residual at the landmark
                      (the on-time value, like core items).
hero_ability_paths    how often each full max order (e.g. 2 > 1 > 3) occurs per hero, with its raw win rate.

Needs the items stage's state model (state_model_coefs) and hero_strength. Runs on
analysis.abilities.sample_fraction of the heavy sample's in-scope matches.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..gamedata import GameData
from .common import Store, bh_fdr, scopes, z_pvalue
from .items import _lin, _player_feats, _sign, build_state, score_events

log = logging.getLogger("dla.analysis.abilities")

DECISIONS = ("unlock_1", "t1_1", "t3_1", "t3_2")


def _sample(frac: float) -> str:
    return "TRUE" if frac >= 1 else f"(hash(match_id) % 10000) < {int(frac * 10000)}"


def ability_points(st: Store, frac: float):
    """abl: every ability point of in-scope sampled players with its level (1 = unlock ... 4 = T3)."""
    smp = _sample(frac).replace("match_id", "a.match_id")
    st.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE abl AS
        SELECT a.match_id, a.player_slot, a.hero_id, p.team, p.won, a.ability_id, a.ability_slot::INT slot, a.t,
               row_number() OVER (PARTITION BY a.match_id, a.player_slot, a.ability_id ORDER BY a.t) lvl
        FROM abilities a JOIN players_s p ON p.match_id = a.match_id AND p.player_slot = a.player_slot
        JOIN matches_s m ON m.match_id = a.match_id
        WHERE m.in_scope AND {smp} AND a.ability_slot BETWEEN 1 AND 4
    """)


def decisions(st: Store):
    """dec: one row per player and decision with the ability chosen and the second it was chosen."""
    parts = []
    for d, lvl, kmax in (("unlock_1", 1, 1), ("t1_1", 2, 1), ("t3", 4, 2)):
        name = f"'{d}'" if d != "t3" else "'t3_' || k"
        parts.append(f"""
            SELECT match_id, player_slot, hero_id, team, won, ability_id, slot, t, {name} decision
            FROM (SELECT *, row_number() OVER (PARTITION BY match_id, player_slot ORDER BY t, slot) k
                  FROM abl WHERE lvl = {lvl} AND slot < 4)
            WHERE k <= {kmax}""")
    st.con.execute(f"CREATE OR REPLACE TEMP TABLE dec AS {' UNION ALL '.join(parts)}")


def choice_effects(st: Store, sc, min_n: int) -> pd.DataFrame:
    w = sc.where.replace("m.", "")
    df = st.q(f"""
        WITH base AS (
          SELECT hero_id, decision, tick, avg(y - pe) b, count(*) nb FROM dec_s WHERE {w} GROUP BY ALL
        ), r AS (
          SELECT s.*, (s.y - s.pe) - base.b rr FROM dec_s s JOIN base USING (hero_id, decision, tick)
          WHERE {w.replace('in_scope', 's.in_scope')}
        )
        SELECT hero_id, decision, slot, ability_id, count(*) n, avg(y) raw_win_rate, avg(rr) effect,
               sqrt(sum(pe * (1 - pe))) / count(*) effect_se, median(t) / 60 median_min
        FROM r GROUP BY ALL
    """)
    if df.empty:
        return df
    tot = df.groupby(["hero_id", "decision"]).n.transform("sum")
    df["share"] = df.n / tot
    df["p_value"] = z_pvalue(df.effect, df.effect_se)
    df["q_value"] = bh_fdr(df.p_value)
    df["low_sample"] = df.n < min_n
    df["scope"] = sc.name
    return df


def timing(st: Store, coefs: pd.DataFrame, min_n: int) -> pd.DataFrame:
    """On-time value of each (hero, ability slot) T3 at the landmark tick at/after its median T3 time."""
    ticks = np.array(sorted(coefs.t))
    med = st.q("""SELECT hero_id, slot, median(t) med_t, mode(ability_id) ability_id, count(*) n
                  FROM abl WHERE lvl = 4 GROUP BY ALL""")
    med = med[med.n >= min_n]
    med["L"] = [int(ticks[min(np.searchsorted(ticks, max(t, 1)), len(ticks) - 1)]) for t in med.med_t]
    st.con.register("ab_keys", med[["hero_id", "slot", "L"]])
    st.con.register("coef_df", coefs)
    f = _player_feats("s", _sign("p.team"), "coalesce(ps.own_share, 0)", "coalesce(ps.own_kd, 0)")
    st.con.execute("""
        CREATE OR REPLACE TEMP TABLE ab_t3 AS SELECT match_id, player_slot, slot, min(t) t3 FROM abl WHERE lvl = 4 GROUP BY ALL
    """)
    st.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ab_x AS
        SELECT p.match_id, p.player_slot, p.hero_id, p.won::INT y, m.bracket::VARCHAR bracket,
               m.match_mode::VARCHAR match_mode, k.slot, k.L, 1 / (1 + exp(-({_lin(f)}))) pe
        FROM players_s p JOIN matches_s m USING (match_id)
        JOIN ab_keys k ON k.hero_id = p.hero_id
        JOIN state s ON s.match_id = p.match_id AND s.t = k.L
        LEFT JOIN pstate ps ON ps.match_id = p.match_id AND ps.player_slot = p.player_slot AND ps.t = s.t
        JOIN coef_df c ON c.t = s.t
        WHERE m.in_scope AND p.match_id IN (SELECT DISTINCT match_id FROM abl)
    """)
    agg = st.q("""
        SELECT x.bracket, x.match_mode, x.hero_id, x.slot, x.L, coalesce(b.t3 <= x.L, false) has,
               count(*) n, sum(x.y) sy, sum(x.pe) spe, sum(x.pe * (1 - x.pe)) v
        FROM ab_x x LEFT JOIN ab_t3 b ON b.match_id = x.match_id AND b.player_slot = x.player_slot AND b.slot = x.slot
        GROUP BY ALL
    """)
    st.con.execute("DROP TABLE ab_t3; DROP TABLE ab_x")
    st.con.unregister("coef_df")
    out = []
    for sc in scopes(st.s):
        a = agg
        if sc.bracket:
            a = a[a.bracket == sc.bracket]
        if sc.ranked_only:
            a = a[a.match_mode == "Ranked"]
        if a.empty:
            continue
        g = a.groupby(["hero_id", "slot", "L", "has"])[["n", "sy", "spe", "v"]].sum().reset_index()
        w = g.pivot_table(index=["hero_id", "slot", "L"], columns="has", values=["n", "sy", "spe", "v"], fill_value=0)
        w.columns = [f"{c}_{'has' if h else 'not'}" for c, h in w.columns]
        w = w.reset_index()
        for c in ["n", "sy", "spe", "v"]:
            for h in ["has", "not"]:
                if f"{c}_{h}" not in w:
                    w[f"{c}_{h}"] = 0
        n1, n0 = w.n_has.clip(lower=1), w.n_not.clip(lower=1)
        w["on_time_rate"] = w.n_has / (w.n_has + w.n_not)
        w["on_time_effect"] = (w.sy_has - w.spe_has) / n1 - (w.sy_not - w.spe_not) / n0
        w["on_time_se"] = np.sqrt(w.v_has / n1 ** 2 + w.v_not / n0 ** 2)
        w.loc[(w.n_has < 50) | (w.n_not < 50), ["on_time_effect", "on_time_se"]] = np.nan
        w["q_value"] = bh_fdr(z_pvalue(w.on_time_effect, w.on_time_se))
        w["scope"] = sc.name
        out.append(w.drop(columns=[c for c in w.columns if c.startswith(("sy_", "spe_", "v_"))]))
    df = pd.concat(out, ignore_index=True).rename(columns={"L": "landmark_s"})
    return df.merge(med[["hero_id", "slot", "med_t", "ability_id"]], on=["hero_id", "slot"], how="left")


def paths(st: Store) -> pd.DataFrame:
    """Full max order (the non-ultimate abilities in the order they reached T3) per player -> counts."""
    df = st.q("""
        WITH o AS (SELECT match_id, player_slot, hero_id, any_value(won) won,
                          string_agg(slot::VARCHAR, ' > ' ORDER BY t, slot) path, count(*) k
                   FROM abl WHERE lvl = 4 AND slot < 4 GROUP BY match_id, player_slot, hero_id)
        SELECT hero_id, path, k t3_count, count(*) n, avg(won::INT) raw_win_rate FROM o GROUP BY ALL
    """)
    df["share"] = df.n / df.groupby("hero_id").n.transform("sum")
    return df


def run(st: Store):
    s = st.s
    cfg = s["analysis"].get("abilities", {})
    icfg = s["analysis"]["items"]
    coefs = pd.read_parquet(st.results / "state_model_coefs.parquet")
    min_n = int(cfg.get("min_n", 200))
    g = GameData(s)
    names = g.abilities["name"]
    heroes = g.heroes["name"]
    build_state(st, icfg["max_tick_min"] * 60)
    ability_points(st, float(cfg.get("sample_fraction", 0.5)))
    decisions(st)
    n = st.con.execute("SELECT count(*) FROM dec").fetchall()[0][0]
    log.info("abilities: %d decision events", n)
    score_events(st, coefs, "dec", "dec_s", ["ability_id", "slot", "decision"], tcol="t")
    ch = pd.concat([choice_effects(st, sc, min_n) for sc in scopes(s)], ignore_index=True)
    ch["ability"], ch["hero"] = ch.ability_id.map(names), ch.hero_id.map(heroes)
    st.write("hero_ability_choices", ch)
    tm = timing(st, coefs, min_n)
    tm["ability"], tm["hero"] = tm.ability_id.map(names), tm.hero_id.map(heroes)
    st.write("hero_ability_timing", tm)
    pa = paths(st)
    pa["hero"] = pa.hero_id.map(heroes)
    st.write("hero_ability_paths", pa)
    for t in ("abl", "dec", "dec_s", "state", "pstate", "draft"):
        st.con.execute(f"DROP TABLE IF EXISTS {t}")
