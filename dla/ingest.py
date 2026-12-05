"""Incremental, resumable extraction of match data from the deadlock-api data dumps.

The `match_player` table is ~750 GB of parquet. We never download it whole: for every
remote file that can contain matches from the configured balance window we run a DuckDB
query over HTTP that only pulls the configured columns and rows (Ranked/Unranked, Normal
game mode, start_time inside the window) and write the result to a small local parquet.

Re-running is cheap: files already extracted (tracked in state.json by remote key) are
skipped. The dump is compacted hourly (delta -> residual -> base), so the same row can
appear in several remote files; `load.py` de-duplicates on (match_id, player_slot).

Each extracted file records the window it holds and its derived-column expressions, so a
change of window or columns only pulls what is missing:
  * window start moved earlier / end moved later: only the new time range is extracted from
    each file (all columns) and appended;
  * columns added, or a derived expression changed: only those columns are read, for the rows
    already held (joined on match_id, player_slot), which skips the heavy columns;
  * window narrowed, columns removed: applied to the local files, nothing is downloaded.
Changing the row filters (match_modes, game_modes, require_team_win) re-extracts everything.
`--dry-run` shows what a run would do.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import duckdb

from .config import Settings, _parse_ts, load_settings

log = logging.getLogger("dla.ingest")

FILTER_KEYS = ("match_modes", "game_modes", "require_team_win")
KEYS = ("match_id", "player_slot")      # one row per (match, player) inside a remote file
STATE_VERSION = 2


def _q(col: str) -> str:
    return '"' + col + '"'


def _alias(col: str) -> str:
    return col.replace(".", "_")


def _sha(x) -> str:
    return hashlib.sha1(json.dumps(x, sort_keys=True).encode()).hexdigest()


def _ts(v) -> dt.datetime | None:
    return _parse_ts(v) if v else None


def _iso(v: dt.datetime | None) -> str | None:
    return v.isoformat() if v else None


class Ingestor:
    def __init__(self, s: Settings):
        self.s = s
        self.cfg = s["ingest"]
        self.out_dir = s.data_dir / "raw" / self.cfg["table"]
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out_dir / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"files": {}}
        self._lock = threading.Lock()
        if self.state["files"] and self.state.get("version") != STATE_VERSION:
            self._migrate()

    # ---------------------------------------------------------------- spec
    def _want(self) -> tuple[list[str], dict[str, str], dict[str, str]]:
        """Configured plain columns (dump names), derived expressions, and their hashes."""
        cols = self.cfg["columns"]["match"] + self.cfg["columns"]["player"]
        exprs = dict(self.cfg.get("derived") or {})
        return cols, exprs, {n: _sha(e) for n, e in exprs.items()}

    def _filters_sig(self) -> str:
        """What decides which rows are extracted (besides the window)."""
        return _sha({k: self.cfg.get(k) for k in FILTER_KEYS} | {"table": self.cfg["table"]})

    def _migrate(self):
        """State written before incremental updates (one signature for everything): each file's
        columns are read from the local parquet itself; its derived columns are assumed to hold
        the current expressions and the row filters to be the current ones (true when the last
        run used these settings, as a full re-extract on any change guaranteed)."""
        _, _, der_sig = self._want()
        for key, v in list(self.state["files"].items()):
            p = self.out_dir / v["local"]
            if not p.exists():
                del self.state["files"][key]
                continue
            names = self._local_columns(p)
            v["derived"] = {n: h for n, h in der_sig.items() if n in names}
            v.setdefault("window_end", None)
        self.state.pop("signature", None)
        self.state["filters"] = self._filters_sig()
        self.state["version"] = STATE_VERSION
        log.warning("state.json read as version %d (%d files; saved on the next real run); derived columns "
                    "assumed current", STATE_VERSION, len(self.state["files"]))

    def _save(self):
        self.state_path.write_text(json.dumps(self.state, indent=1))

    @staticmethod
    def _local_columns(path: Path) -> list[str]:
        con = duckdb.connect()
        try:
            return [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path.as_posix()}')").fetchall()]
        finally:
            con.close()

    # ---------------------------------------------------------------- manifest
    def fetch_manifest(self) -> dict:
        req = urllib.request.Request(self.cfg["manifest_url"], headers={"User-Agent": "dla-analysis/0.1"})
        with urllib.request.urlopen(req, timeout=120) as r:
            m = json.load(r)
        (self.s.data_dir / "raw" / "manifest.json").write_text(json.dumps(m))
        return m

    def _con(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect()
        con.execute("INSTALL httpfs; LOAD httpfs; SET TimeZone='UTC';")
        con.execute(f"SET threads={int(self.cfg.get('duckdb_threads_per_file', 4))}")
        con.execute(f"SET memory_limit='{self.cfg.get('memory_limit_per_file', '5GB')}'")
        con.execute("SET preserve_insertion_order=false")
        tmp = self.s.data_dir / "duckdb_tmp" / f"ingest_{threading.get_ident()}"
        tmp.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory='{tmp.as_posix()}'")
        con.execute("SET http_retries=8; SET http_timeout=300000;")
        return con

    def _file_max_start(self, con, url: str) -> dt.datetime | None:
        r = con.execute(
            f"select max(stats_max) from parquet_metadata('{url}') where path_in_schema='start_time'"
        ).fetchone()[0]
        return dt.datetime.fromisoformat(r).astimezone(dt.timezone.utc) if r else None

    def first_partition(self, m: dict, start: dt.datetime) -> int:
        """Binary-search base partitions (match_id // 1e6 grows with time) for the first
        one whose data reaches `start`. Uses parquet footers only."""
        files = m["tables"][self.cfg["table"]]["files"]
        by_part: dict[int, list] = {}
        for f in files:
            if f["kind"] == "base":
                by_part.setdefault(f["partition"], []).append(f)
        parts = sorted(by_part)
        base = m["public_url"] + "/"
        con = self._con()

        def reaches(p):  # does partition p contain matches >= start?
            last = max(by_part[p], key=lambda f: f["key"])
            mx = self._file_max_start(con, base + last["key"])
            return mx is not None and mx >= start

        lo, hi = 0, len(parts) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if reaches(parts[mid]):
                hi = mid
            else:
                lo = mid + 1
        # Files inside a partition are not time-ordered by key, so step back one partition
        # as a margin; the start_time filter discards anything older.
        p0 = parts[max(lo - 1, 0)]
        log.info("first partition reaching %s: %s (using %s)", start.isoformat(), parts[lo], p0)
        return p0

    def select_files(self, m: dict, p0: int) -> list[dict]:
        out = []
        for f in m["tables"][self.cfg["table"]]["files"]:
            if f["kind"] == "base":
                if f["partition"] >= p0:
                    out.append(f)
            else:  # delta / residual: keep if any rows land in partitions >= p0
                rbp = f.get("rows_by_partition") or {}
                if not rbp or any(int(p) >= p0 for p in rbp):
                    out.append(f)
        return out

    # -------------------------------------------------------------- extraction
    def _select_sql(self, url: str, start: dt.datetime, end: dt.datetime | None,
                    cols: list[str] | None = None, derived: dict[str, str] | None = None, keys: bool = False) -> str:
        """Rows of one remote file inside [start, end) that pass the filters. cols / derived default
        to everything configured; keys=True adds match_id and player_slot (for joining)."""
        if cols is None:
            cols, derived, _ = self._want()
        sel = [f"{_q(k)} AS {k}" for k in KEYS] if keys else []
        sel += [f"{_q(c)} AS {_alias(c)}" for c in cols]
        sel += [f"({e}) AS {n}" for n, e in (derived or {}).items()]
        mm = ", ".join(f"'{x}'" for x in self.cfg["match_modes"])
        gm = ", ".join(f"'{x}'" for x in self.cfg["game_modes"])
        where = [
            f"start_time >= TIMESTAMPTZ '{start.isoformat()}'",
            f"match_mode IN ({mm})",
            f"game_mode IN ({gm})",
        ]
        if end:
            where.append(f"start_time < TIMESTAMPTZ '{end.isoformat()}'")
        if self.cfg.get("require_team_win", True):
            where.append("match_outcome = 'TeamWin'")
        return f"SELECT {', '.join(sel)} FROM read_parquet('{url}') WHERE " + " AND ".join(where)

    def _local_name(self, key: str) -> Path:
        return self.out_dir / (key.split(f"{self.cfg['table']}/", 1)[1].replace("/", "__"))

    def _record(self, f: dict, out: Path, n: int, start, end, **extra):
        _, _, der_sig = self._want()
        with self._lock:
            self.state["files"][f["key"]] = {
                "local": out.name, "rows": n, "kind": f["kind"], "built_at": f.get("built_at"),
                "window_start": _iso(start), "window_end": _iso(end), "derived": der_sig,
                "extracted_at": dt.datetime.now(dt.timezone.utc).isoformat(), **extra,
            }
            self._save()

    def extract(self, m: dict, f: dict, start, end, plan: dict | None = None) -> tuple[str, int, float, str]:
        """A remote file not extracted before: everything in the window."""
        url = m["public_url"] + "/" + f["key"]
        out = self._local_name(f["key"])
        tmp = out.with_suffix(".tmp")
        t = time.time()
        con = self._con()
        try:
            con.execute(
                f"COPY ({self._select_sql(url, start, end)}) TO '{tmp.as_posix()}' "
                "(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 200000)"
            )
            n = con.execute(f"select count(*) from read_parquet('{tmp.as_posix()}')").fetchone()[0]
        finally:
            con.close()
        tmp.replace(out)
        self._record(f, out, n, start, end)
        return f["key"], n, time.time() - t, "new"

    def plan(self, f: dict, start: dt.datetime, end: dt.datetime | None) -> dict | None:
        """What an already-extracted file is missing for the current window and columns (None =
        up to date); {"full": True} for a file never extracted (or whose local copy is gone)."""
        v = self.state["files"].get(f["key"])
        if v is None or not (self.out_dir / v["local"]).exists():
            return {"full": True}
        cols, _, der_sig = self._want()
        names = set(self._local_columns(self.out_dir / v["local"]))
        miss_cols = [c for c in cols if _alias(c) not in names]
        old_der = v.get("derived") or {}
        miss_der = [n for n, h in der_sig.items() if n not in names or old_der.get(n) != h]
        keep = {_alias(c) for c in cols} | set(der_sig)
        drop = sorted((names - keep) | (set(miss_der) & names))
        hs, he = _ts(v["window_start"]), _ts(v.get("window_end"))
        gaps = []
        if start < hs:
            gaps.append((start, min(hs, end) if end else hs))
        if he is not None and (end is None or end > he):
            gaps.append((max(he, start), end))
        gaps = [(a, b) for a, b in gaps if b is None or a < b]
        narrow = start > hs or (end is not None and (he is None or end < he))
        if not (miss_cols or miss_der or drop or gaps or narrow):
            return None
        # rows held locally that stay in the window: [max(start, hs), min(end, he))
        held_end = he if end is None else (end if he is None else min(end, he))
        held = (max(start, hs), held_end)
        return dict(full=False, miss_cols=miss_cols, miss_der=miss_der, drop=drop, gaps=gaps, narrow=narrow,
                    held=held, local=v["local"])

    def update(self, m: dict, f: dict, start, end, plan: dict) -> tuple[str, int, float, str]:
        """Bring an extracted file up to the current window and columns, downloading only what is missing."""
        url = m["public_url"] + "/" + f["key"]
        out = self.out_dir / plan["local"]
        tmp, supp = out.with_suffix(".upd.tmp"), out.with_suffix(".supp.tmp")
        gap_files = [out.with_suffix(f".gap{i}.tmp") for i in range(len(plan["gaps"]))]
        t = time.time()
        _, exprs, _ = self._want()
        done = []
        con = self._con()
        try:
            excl = f" EXCLUDE ({', '.join(_q(c) for c in plan['drop'])})" if plan["drop"] else ""
            win = f"L.start_time >= TIMESTAMPTZ '{start.isoformat()}'"
            if end:
                win += f" AND L.start_time < TIMESTAMPTZ '{end.isoformat()}'"
            body = f"SELECT L.*{excl} FROM read_parquet('{out.as_posix()}') L"
            fetch_cols = [c for c in plan["miss_cols"] if _alias(c) not in KEYS]
            if fetch_cols or plan["miss_der"]:
                hs, he = plan["held"]
                sql = self._select_sql(url, hs, he, cols=fetch_cols, derived={n: exprs[n] for n in plan["miss_der"]},
                                       keys=True)
                con.execute(f"COPY ({sql}) TO '{supp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
                n_supp = con.execute(f"select count(*) from read_parquet('{supp.as_posix()}')").fetchone()[0]
                n_held = con.execute(f"select count(*) from read_parquet('{out.as_posix()}') L WHERE {win}").fetchone()[0]
                if n_supp != n_held:
                    log.warning("%s: %d held rows but %d rows for the new columns (unmatched rows get NULLs)",
                                f["key"].rsplit("/", 1)[-1], n_held, n_supp)
                body = (f"SELECT L.*{excl}, S.* EXCLUDE (match_id, player_slot) FROM read_parquet('{out.as_posix()}') L "
                        f"LEFT JOIN read_parquet('{supp.as_posix()}') S "
                        f"ON L.match_id = S.match_id AND L.player_slot = S.player_slot")
                done.append(f"+{len(fetch_cols) + len(plan['miss_der'])} cols")
            body += f" WHERE {win}"
            n_gap = 0
            for (a, b), g in zip(plan["gaps"], gap_files):
                con.execute(f"COPY ({self._select_sql(url, a, b)}) TO '{g.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
                n_gap += con.execute(f"select count(*) from read_parquet('{g.as_posix()}')").fetchone()[0]
                body += f" UNION ALL BY NAME SELECT * FROM read_parquet('{g.as_posix()}')"
            if plan["gaps"]:
                done.append(f"+{n_gap} rows")
            if plan["drop"]:
                done.append(f"-{len(plan['drop'])} cols")
            if plan["narrow"]:
                done.append("narrowed")
            con.execute(f"COPY ({body}) TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 200000)")
            n = con.execute(f"select count(*) from read_parquet('{tmp.as_posix()}')").fetchone()[0]
        finally:
            con.close()
            supp.unlink(missing_ok=True)
            for g in gap_files:
                g.unlink(missing_ok=True)
        tmp.replace(out)
        self._record(f, out, n, start, end, updated=", ".join(done))
        return f["key"], n, time.time() - t, ", ".join(done)

    def run(self, prune: bool = True, limit: int | None = None, dry_run: bool = False):
        start, end = self.s.patch_start, self.s.patch_end
        log.info("window: %s -> %s", start, end or "now")
        m = self.fetch_manifest()
        fsig = self._filters_sig()
        if self.state["files"] and self.state.get("filters") != fsig:
            log.warning("row filters changed; re-extracting everything")
            if not dry_run:
                for v in self.state["files"].values():
                    (self.out_dir / v["local"]).unlink(missing_ok=True)
            self.state = {"files": {}}
        p0 = self.first_partition(m, start)
        todo_all = self.select_files(m, p0)
        work = [(f, p) for f in todo_all if (p := self.plan(f, start, end)) is not None]
        work.sort(key=lambda w: -w[0]["bytes"])  # big ones first for better packing
        if limit:
            work = work[:limit]
        new = [f for f, p in work if p["full"]]
        upd = [(f, p) for f, p in work if not p["full"]]
        log.info("%d candidate files: %d new (%.1f GB remote), %d to update, %d up to date",
                 len(todo_all), len(new), sum(f["bytes"] for f in new) / 1e9, len(upd), len(todo_all) - len(work))
        if upd:
            def count(pred):
                return sum(1 for _, p in upd if pred(p))
            log.info("updates: %d add columns %s, %d add time ranges, %d drop columns %s, %d narrowed",
                     count(lambda p: p["miss_cols"] or p["miss_der"]),
                     sorted({c for _, p in upd for c in p["miss_cols"] + p["miss_der"]}),
                     count(lambda p: p["gaps"]), count(lambda p: p["drop"]),
                     sorted({c for _, p in upd for c in p["drop"]}), count(lambda p: p["narrow"]))
            f0, p0_ = upd[0]
            log.info("e.g. %s: time ranges to add %s", f0["key"].rsplit("/", 1)[-1],
                     [(_iso(a), _iso(b)) for a, b in p0_["gaps"]])
        if dry_run:
            return []
        self.state["filters"] = fsig
        self.state["version"] = STATE_VERSION
        self.state["window_start"], self.state["window_end"] = _iso(start), _iso(end)
        self._save()
        errors = []
        with ThreadPoolExecutor(max_workers=int(self.cfg.get("threads", 4))) as ex:
            futs = {ex.submit(self.extract if p["full"] else self.update, m, f, start, end, p): f for f, p in work}
            for i, fu in enumerate(as_completed(futs), 1):
                f = futs[fu]
                try:
                    key, n, secs, what = fu.result()
                    log.info("[%d/%d] %s rows=%d %s %.0fs", i, len(work), key.rsplit("/", 1)[-1], n, what, secs)
                except Exception as e:  # keep going; failures are retried next run
                    errors.append((f["key"], repr(e)))
                    log.error("[%d/%d] FAILED %s: %s", i, len(work), f["key"], e)
        if prune and not errors and not limit:
            live = {f["key"] for f in todo_all}
            for key in [k for k in self.state["files"] if k not in live]:
                p = self.out_dir / self.state["files"][key]["local"]
                p.unlink(missing_ok=True)
                del self.state["files"][key]
                log.info("pruned stale %s", key)
            self._save()
        log.info("done; %d errors", len(errors))
        return errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings")
    ap.add_argument("--limit", type=int, help="only process N files (testing)")
    ap.add_argument("--no-prune", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="show what would be extracted / updated, change nothing")
    ap.add_argument("--threads", type=int, help="override ingest.threads (e.g. 1 to retry OOM'd files)")
    ap.add_argument("--memory", help="override ingest.memory_limit_per_file, e.g. 14GB")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ing = Ingestor(load_settings(a.settings))
    if a.threads:
        ing.cfg["threads"] = a.threads
    if a.memory:
        ing.cfg["memory_limit_per_file"] = a.memory
    errs = ing.run(prune=not a.no_prune, limit=a.limit, dry_run=a.dry_run)
    raise SystemExit(1 if errs else 0)


if __name__ == "__main__":
    main()
