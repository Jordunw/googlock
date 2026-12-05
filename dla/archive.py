"""Keep each patch window's results (and optionally its clean data) for the Patch changes tab.

    python -m dla.archive save [--with-clean]   # results/ -> <data_dir>/archive_<patch date>/results (+ window.json)
    python -m dla.archive reanalyze 2026-11-05  # rerun heroes + items on that archive's clean data with today's
                                                # settings, so the diff compares like with like
    python -m dla.archive list

An archive is named after the window's patch date (patch.patch_start). `save` overwrites the results of an
archive with the same date (the window grew); --with-clean also copies clean/ (~7 GB for a 5-day window), which
`reanalyze` needs.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import logging
import shutil

import duckdb

from .config import Settings, load_settings

log = logging.getLogger("dla.archive")


def archive_dir(s: Settings, date: dt.date | None = None):
    d = date or s.patch_start.date()
    return s.data_dir / f"archive_{d.isoformat()}"


def save(s: Settings, with_clean: bool = False):
    dst = archive_dir(s)
    (dst / "results").mkdir(parents=True, exist_ok=True)
    src = s.data_dir / "results"
    n = 0
    for p in src.iterdir():
        if p.is_file():
            shutil.copy2(p, dst / "results" / p.name)
            n += 1
    if with_clean:
        shutil.copytree(s.data_dir / "clean", dst / "clean", dirs_exist_ok=True)
    info = dict(patch_start=str(s.patch_start), saved_at=dt.datetime.now(dt.timezone.utc).isoformat(), files=n,
                with_clean=with_clean or (dst / "clean").exists())
    mp = s.data_dir / "clean" / "matches.parquet"
    if mp.exists():
        info.update(duckdb.sql(f"SELECT count(*) matches, min(start_time)::VARCHAR first, max(start_time)::VARCHAR last "
                               f"FROM '{mp.as_posix()}'").df().iloc[0].to_dict())
    (dst / "window.json").write_text(json.dumps(info, indent=1, default=str))
    log.info("archived %d result files to %s%s", n, dst, " (with clean data)" if with_clean else "")


def reanalyze(s: Settings, date: str, stages: list[str]):
    from .analysis import heroes, items
    from .analysis.common import Store
    dst = archive_dir(s, dt.date.fromisoformat(date))
    if not (dst / "clean" / "matches.parquet").exists():
        raise SystemExit(f"{dst} has no clean data to reanalyze")
    raw = copy.deepcopy(s.raw)
    raw["paths"]["data_dir"] = dst.as_posix()
    st = Store(Settings(raw))
    run = {"heroes": heroes.run, "items": items.run}
    for name in stages:
        log.info("reanalyzing %s: %s", dst.name, name)
        run[name](st)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["save", "reanalyze", "list"])
    ap.add_argument("date", nargs="?")
    ap.add_argument("--with-clean", action="store_true")
    ap.add_argument("--only", default="heroes,items", help="stages for reanalyze")
    ap.add_argument("--settings")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    s = load_settings(a.settings)
    if a.cmd == "save":
        save(s, a.with_clean)
    elif a.cmd == "reanalyze":
        if not a.date:
            raise SystemExit("reanalyze needs the archive's date (YYYY-MM-DD)")
        reanalyze(s, a.date, a.only.split(","))
    else:
        for p in sorted(s.data_dir.glob("archive_*")):
            w = p / "window.json"
            print(p.name, w.read_text() if w.exists() else "(no window.json)")


if __name__ == "__main__":
    main()
