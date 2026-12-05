"""Settings loader. All paths are resolved relative to the project root."""
from __future__ import annotations

import datetime as dt
import functools
import json
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("dla.config")

DEADLOCK_APP_ID = 1422450
STEAM_NEWS_URL = ("https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/"
                  "?appid={app}&count=100&maxlength=1&enddate={end}")


@dataclass
class Settings:
    raw: dict[str, Any]

    def __getitem__(self, k):
        return self.raw[k]

    @property
    def deadlock_data(self) -> Path:
        return (ROOT / self.raw["paths"]["deadlock_data"]).resolve()

    @property
    def data_dir(self) -> Path:
        p = (ROOT / self.raw["paths"]["data_dir"]).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def patch_start(self) -> dt.datetime:
        v = self.raw["patch"]["patch_start"]
        if v == "auto":
            return auto_patch_start(self.deadlock_data, float(self.raw["patch"].get("auto_margin_min", 30)))
        return _parse_ts(v)

    @property
    def patch_end(self) -> dt.datetime | None:
        v = self.raw["patch"].get("patch_end")
        return _parse_ts(v) if v else None


def _parse_ts(v) -> dt.datetime:
    if isinstance(v, dt.datetime):
        return v if v.tzinfo else v.replace(tzinfo=dt.timezone.utc)
    return dt.datetime.fromisoformat(str(v).replace("Z", "+00:00")).astimezone(dt.timezone.utc)


@functools.lru_cache(maxsize=None)
def steam_post_time(gid: str, date: str) -> dt.datetime | None:
    """When the Steam news post with this id (a changelog's `source_id`) was published, or None if
    it cannot be looked up. `date` (YYYY-MM-DD, the changelog's date) bounds the search."""
    if not gid:
        return None
    end = int((_parse_ts(date + "T00:00:00Z") + dt.timedelta(days=3)).timestamp())
    req = urllib.request.Request(STEAM_NEWS_URL.format(app=DEADLOCK_APP_ID, end=end),
                                 headers={"User-Agent": "dla-analysis/0.1"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                items = json.load(r)["appnews"]["newsitems"]
            break
        except Exception as e:  # offline, DNS hiccup, API change, ...: retry, then the caller falls back
            log.warning("Steam news lookup failed (attempt %d/3): %r", attempt + 1, e)
    else:
        return None
    for n in items:
        if str(n.get("gid")) == gid:
            return dt.datetime.fromtimestamp(int(n["date"]), dt.timezone.utc)
    return None


def auto_patch_start(deadlock_data: Path, margin_min: float = 30) -> dt.datetime:
    """Start of the current balance window: when the latest non-hero-lab changelog was posted on
    Steam, plus `margin_min` minutes (Valve deploys the update when it posts the notes).

    Valve often posts after 00:00 UTC (late Pacific time), so the changelog's date alone would
    start the window before the patch. The changelog's source_id is its Steam news id, which
    gives the exact post time. If that lookup fails: the date + 1 day + 10 h, which is later
    than any Pacific-time post that day."""
    cfg = json.loads((deadlock_data / "changelogs" / "changelog_configs.json").read_text(encoding="utf-8"))
    entries = [v for v in cfg.values() if not v.get("is_hero_lab")]
    latest = max(v["date"] for v in entries)
    posts = [steam_post_time(str(v.get("source_id") or ""), latest) for v in entries if v["date"] == latest]
    if posts and all(posts):
        return max(posts) + dt.timedelta(minutes=margin_min)
    fallback = _parse_ts(latest + "T00:00:00Z") + dt.timedelta(days=1, hours=10)
    log.warning("no Steam post time for the %s changelog; patch_start = %s (date + 1 day + 10 h)",
                latest, fallback.isoformat())
    return fallback


def load_settings(path: str | Path | None = None) -> Settings:
    path = Path(path) if path else ROOT / "settings.yaml"
    return Settings(yaml.safe_load(path.read_text(encoding="utf-8")))
