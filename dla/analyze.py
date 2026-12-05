"""Run the analysis stages over data/clean and write data/results.

    python -m dla.analyze                 # all stages
    python -m dla.analyze --only heroes   # comma-separated subset: heroes,items,abilities,counters,output,fits,builds,cc,cc_channels,value
                                          # (+ output_enemy: just the per-enemy part of output)

Stage order matters: items needs hero_strength; counters and output reuse the purchase
scoring from items (same session); fits needs hero_item_effects. cc (CC profiles, provocation and counter
response) and cc_channels (what enemy CC does to deaths, damage and time to kill)
need no other stage. value (item value from game data) needs no match data.
"""
from __future__ import annotations

import argparse
import logging
import time

from . import itemvalue
from .analysis import abilities, builds, cc, cc_channels, counters, fits, heroes, items, output
from .analysis.common import Store
from .config import load_settings

STAGES = ["heroes", "items", "abilities", "counters", "output", "fits", "builds", "cc", "cc_channels", "value"]


def _cleanup(st: Store, log) -> None:
    """Drop the temp tables a stage left behind (the saved scores are a view, not a table): in one session the
    next stages otherwise run against the memory limit and spill (output took 20 min instead of 2 after counters)."""
    left = [r[0] for r in st.con.execute("SELECT table_name FROM duckdb_tables() WHERE temporary").fetchall()]
    for t in left:
        st.con.execute(f'DROP TABLE IF EXISTS "{t}"')
    mem = st.con.execute("SELECT sum(memory_usage_bytes) FROM duckdb_memory()").fetchall()[0][0] or 0
    log.info("cleanup: dropped %s; duckdb memory %.1f GB", left or "nothing", mem / 1e9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings")
    ap.add_argument("--only", help="comma-separated stages")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    log = logging.getLogger("dla.analyze")
    st = Store(load_settings(a.settings))
    todo = a.only.split(",") if a.only else STAGES
    scored = False
    for stage in STAGES[:5] + ["output_enemy"] + STAGES[5:]:
        if stage not in todo:
            continue
        t = time.time()
        log.info("=== %s ===", stage)
        if stage == "heroes":
            heroes.run(st)
        elif stage == "items":
            items.run(st)
            scored = True
        elif stage in ("counters", "output", "builds"):
            if not scored:   # both need the scored purchases (P(win) at purchase): reuse a fresh saved copy
                if not items.load_scored(st):
                    log.info("scoring purchases for %s", stage)
                    items.run(st)
                scored = True
            {"counters": counters, "output": output, "builds": builds}[stage].run(st)
        elif stage == "output_enemy":   # per-enemy part of output (already included in "output")
            output.run_enemy(st)
        elif stage == "abilities":     # needs the items stage's state model coefficients
            abilities.run(st)
        elif stage == "fits":
            fits.run(st)
        elif stage == "cc":
            cc.run(st)
        elif stage == "cc_channels":
            cc_channels.run(st)
        elif stage == "value":
            itemvalue.run(st.s)
        log.info("%s done in %.0fs", stage, time.time() - t)
        _cleanup(st, log)


if __name__ == "__main__":
    main()
