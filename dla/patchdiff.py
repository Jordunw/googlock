"""Patch diff: hero and item results of the previous patch window next to the current one, with the changelog
lines in between, and whether each change moved the way the changelog suggests.

Windows are kept as archives: `<data_dir>/archive_<YYYY-MM-DD>/results` (python -m dla.archive). The diff uses
the most recent archive older than the current window and the deadlock-data changelogs dated after it, up to
the current patch.

Changelog lines (deadlock-data changelogs/wiki/<date>.txt): item sections (=== {{ItemIcon|X}} ===), hero
blocks ({{HeroChanges |hero=X ...}}, with the ability they belong to) and general notes that name a hero or an
item. Each line gets a direction: +1 buff / -1 nerf / 0 unknown, from "<stat> increased|reduced from a to b"
with the stat's polarity (cooldown, cost, cast time ... are better lower; everything else better higher);
fixes, tooltips and reworded mechanics are 0. A hero's or item's expected direction is the sign of the sum.
It is a heuristic: read the lines.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd

ICON = re.compile(r"\{\{(?:Hero|Item|Ability)Icon\|([^}|]+)\}\}")
LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]")
CHANGE = re.compile(r"\{\{Change\|[^}]*\}\}\s*")
NUM = r"([-+]?\d[\d.,]*)"
MOVE = re.compile(rf"^(.*?)\b(increased|reduced|decreased|lowered|raised)\b(?: by {NUM}[%s]?)?(?: from {NUM}[^\d+-]*?(?: to {NUM}))?", re.I)
LOWER_IS_BETTER = re.compile(r"cooldown|cost|cast (time|delay)|charge time|reload|spread|delay|windup|wind-up|lockout|"
                             r"penalty|self.?damage|recoil|time to|fade|channel time|backswing|downtime|cast point|"
                             r"bounty|respawn", re.I)
NEUTRAL = re.compile(r"^\s*(fixed|now shows|the tooltip|tooltip|updated (the )?(visual|vfx|sound|icon)|"
                     r"visual|added (a )?(new )?(sound|vfx))", re.I)


def clean(line: str) -> str:
    s = CHANGE.sub("", line)
    s = ICON.sub(r"\1", s)
    s = LINK.sub(r"\1", s)
    return s.strip().lstrip("*").strip()


def direction(text: str) -> int:
    """+1 buff, -1 nerf, 0 unknown, from the line text (see module doc)."""
    if NEUTRAL.search(text):
        return 0
    m = MOVE.search(text)
    if not m:
        return 0
    stat, verb = m.group(1), m.group(2).lower()
    up = verb in ("increased", "raised")
    a, b = m.group(4), m.group(5)
    if a and b:
        try:
            fa, fb = float(a.replace(",", "")), float(b.replace(",", ""))
            if fa != fb:
                up = fb > fa
        except ValueError:
            pass
    if not re.sub(r"\b(T[123]|tier ?[123])\b", "", stat or "", flags=re.I).strip(" :,-"):
        stat = text[m.start(2):]              # "T1 increased from -8s Cooldown to -9s": the stat follows
    better = -1 if LOWER_IS_BETTER.search(stat or "") else 1
    return better * (1 if up else -1)


def changelog_dates(root: Path) -> list[dt.date]:
    out = []
    for p in (root / "changelogs" / "wiki").glob("*.txt"):
        try:
            out.append(dt.date.fromisoformat(p.stem))
        except ValueError:
            pass
    return sorted(out)


def parse_changelog(text: str, date: str) -> list[dict]:
    """-> rows: kind (hero | item), name, ability (for hero lines), text, dir, date, general (from the notes)."""
    rows = []
    lines = text.splitlines()
    section, item, hero, ability = "notes", None, None, None
    for raw in lines:
        s = raw.strip()
        if s.startswith("== ") and s.endswith(" =="):
            section = clean(s.strip("= "))
            item = hero = ability = None
            continue
        m = re.match(r"^===\s*\{\{ItemIcon\|([^}|]+)\}\}\s*===", s)
        if m:
            item, hero = m.group(1), None
            continue
        if s.startswith("|hero="):
            hero, ability, item = s.split("=", 1)[1].strip(), None, None
            continue
        if s == "}}":
            hero = ability = None
            continue
        if not s.startswith("*"):
            continue
        depth = len(s) - len(s.lstrip("*"))
        body = s[depth:].strip()
        if hero:
            m = re.match(r"^\{\{AbilityIcon\|([^}|]+)\}\}\s*$", body)
            if depth == 1 and m:
                ability = m.group(1)
                continue
            t = clean(body)
            if t:
                rows.append(dict(kind="hero", name=hero, ability=ability if depth > 1 else None, text=t,
                                 dir=direction(t), date=date, general=False))
        elif item:
            t = clean(body)
            if t:
                rows.append(dict(kind="item", name=item, ability=None, text=t, dir=direction(t), date=date, general=False))
        elif section.lower() == "notes" or section.lower().startswith("general"):
            t = clean(body)
            for kind, rx in (("hero", r"\{\{HeroIcon\|([^}|]+)\}\}"), ("item", r"\{\{ItemIcon\|([^}|]+)\}\}")):
                for name in dict.fromkeys(re.findall(rx, body)):
                    rows.append(dict(kind=kind, name=name, ability=None, text=t, dir=0, date=date, general=True))
    return rows


def changes_between(root: Path, after: dt.date, upto: dt.date) -> pd.DataFrame:
    rows = []
    for d in changelog_dates(root):
        if after < d <= upto:
            p = root / "changelogs" / "wiki" / f"{d.isoformat()}.txt"
            rows += parse_changelog(p.read_text(encoding="utf-8"), d.isoformat())
    return pd.DataFrame(rows, columns=["kind", "name", "ability", "text", "dir", "date", "general"])


def archives(data_dir: Path) -> list[tuple[dt.date, Path]]:
    out = []
    for p in data_dir.glob("archive_*"):
        try:
            d = dt.date.fromisoformat(p.name.split("_", 1)[1][:10])
        except ValueError:
            continue
        if (p / "results").exists():
            out.append((d, p / "results"))
    return sorted(out)


def _all(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.scope == "All"] if "scope" in df else df


def hero_diff(prev: Path, cur: Path) -> pd.DataFrame:
    keep = ["hero_id", "hero", "games", "win_rate", "pick_rate"]
    a = _all(pd.read_parquet(prev / "hero_stats.parquet"))[keep]
    b = _all(pd.read_parquet(cur / "hero_stats.parquet"))[keep]
    x = b.merge(a, on=["hero_id"], how="outer", suffixes=("", "_prev"))
    x["hero"] = x.hero.fillna(x.hero_prev)
    x["wr_delta"] = x.win_rate - x.win_rate_prev
    x["wr_delta_se"] = np.sqrt(x.win_rate * (1 - x.win_rate) / x.games + x.win_rate_prev * (1 - x.win_rate_prev) / x.games_prev)
    x["pick_delta"] = x.pick_rate - x.pick_rate_prev
    sp, sc = prev / "hero_strength.parquet", cur / "hero_strength.parquet"
    if sp.exists() and sc.exists():
        s = _all(pd.read_parquet(sc))[["hero_id", "strength_logit", "strength_se", "adj_win_rate"]].merge(
            _all(pd.read_parquet(sp))[["hero_id", "strength_logit", "strength_se", "adj_win_rate"]], on="hero_id",
            how="outer", suffixes=("", "_prev"))
        s["strength_delta"] = s.strength_logit - s.strength_logit_prev
        s["strength_delta_se"] = np.sqrt(s.strength_se ** 2 + s.strength_se_prev ** 2)
        s["adj_wr_delta"] = s.adj_win_rate - s.adj_win_rate_prev
        x = x.merge(s[["hero_id", "adj_win_rate", "adj_win_rate_prev", "adj_wr_delta", "strength_delta",
                       "strength_delta_se"]], on="hero_id", how="left")
    return x.drop(columns=["hero_prev"])


def item_diff(prev: Path, cur: Path) -> pd.DataFrame:
    keep = ["item_id", "name", "tier", "n", "effect", "effect_se", "raw_win_rate"]
    a = _all(pd.read_parquet(prev / "item_effects.parquet"))
    b = _all(pd.read_parquet(cur / "item_effects.parquet"))
    x = b[keep].merge(a[[c for c in keep if c in a]], on="item_id", how="outer", suffixes=("", "_prev"))
    x["name"] = x.name.fillna(x.name_prev)
    x["tier"] = x.tier.fillna(x.tier_prev)
    x["effect_delta"] = x.effect - x.effect_prev
    x["effect_delta_se"] = np.sqrt(x.effect_se ** 2 + x.effect_se_prev ** 2)
    return x.drop(columns=["name_prev", "tier_prev"])


def _attach(df: pd.DataFrame, ch: pd.DataFrame, kind: str, key: str, delta: str, se: str) -> pd.DataFrame:
    c = ch[ch.kind == kind]
    lines = (c.assign(rec=lambda d: d.apply(lambda r: dict(text=r.text, dir=int(r.dir), ability=r.ability,
                                                                   date=r.date, general=bool(r.general)), axis=1))
             .groupby("name").rec.apply(list))
    net = c[~c.general].groupby("name").dir.sum()
    df["changes"] = df[key].map(lines)
    df["n_changes"] = df.changes.map(lambda v: len(v) if isinstance(v, list) else 0)
    df["expected"] = df[key].map(np.sign(net)).fillna(0).astype(int)
    z = df[delta] / df[se]
    moved = np.sign(df[delta]).where(z.abs() >= 1.0, 0)        # within noise = did not move
    df["moved"] = moved.fillna(0).astype(int)
    df["as_expected"] = np.where(df.expected == 0, np.nan, np.where(df.moved == 0, np.nan, (df.moved == df.expected).astype(float)))
    return df


def build(s, cur_results: Path) -> dict | None:
    """-> {prev_date, cur_date, heroes: DataFrame, items: DataFrame} or None when there is no older archive."""
    cur_date = s.patch_start.date() if hasattr(s.patch_start, "date") else dt.date.fromisoformat(str(s.patch_start)[:10])
    older = [(d, p) for d, p in archives(s.data_dir) if d < cur_date]
    if not older:
        return None
    prev_date, prev = older[-1]
    if not (prev / "hero_stats.parquet").exists() or not (prev / "item_effects.parquet").exists():
        return None
    ch = changes_between(s.deadlock_data, prev_date, cur_date)
    hd = hero_diff(prev, cur_results)
    hk = ("strength_delta", "strength_delta_se") if "strength_delta" in hd else ("wr_delta", "wr_delta_se")
    h = _attach(hd, ch, "hero", "hero", *hk)
    it = _attach(item_diff(prev, cur_results), ch, "item", "name", "effect_delta", "effect_delta_se")
    return dict(prev_date=prev_date.isoformat(), cur_date=cur_date.isoformat(), heroes=h, items=it,
                changelogs=sorted(ch.date.unique().tolist()))
