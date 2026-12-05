# Deadlock Meta Lab

Finds overtuned items, heroes, counters and hero-specific item fits at the current balance
patch, from deadlock-api match dumps + deadlock-data game files.

## Update / rebuild

```powershell
.\.venv\Scripts\python -m dla.ingest      # pull new matches for the patch window (incremental)
.\.venv\Scripts\python -m dla.load        # clean tables -> data/clean
.\.venv\Scripts\python -m dla.analyze     # models -> data/results   (--only heroes,items,abilities,counters,output,fits,builds,cc,cc_channels,value; output_enemy reruns just the per-enemy part)
.\.venv\Scripts\python -m dla.dashboard   # page data -> the site repo (settings.yaml: dashboard)
```

The dashboard is a React page in the personal site repo (`jordun.com`, Next.js on Vercel:
`src/app/deadlock-meta-analyzer`). `dla.dashboard` only exports its data: JSON tables into
`<site>/public/data/deadlock-meta` (tables with a scope column split per scope, so the page downloads only the
bracket it shows) and a copy of `dla/itemvalue.js` into the page's `_lib`. Commit and push the site to publish
(Vercel deploys on push); `npm run dev` in the site previews it at http://localhost:3000/deadlock-meta-analyzer.
`--out DIR` writes the JSON elsewhere. A new column only needs exporting; a new table also needs adding to the tab
that shows it (`TABS` in the page's `_components/Dashboard.tsx` lists the tables each tab loads).

The items stage saves the scored purchases (P(win) at each purchase) to `work/scored.parquet` with a fingerprint
(clean tables, match sample, items settings, draft strengths, scoring code); the items stage itself and `counters` /
`output` reuse it when nothing it depends on changed, instead of rescoring (~25 min).

After changing only skill settings (brackets, `min_known_players`, `scope_min_known_players`,
`unknown_skill_in_scope`), `python -m dla.load --matches-only` rebuilds the match table in about a minute
instead of the full ~40-minute load.

After a balance patch: `python -m dla.archive save --with-clean` (keeps this window's results and clean data for
the Patch changes tab), `git pull` deadlock-data, set `patch.patch_start` in `settings.yaml` (or `"auto"`:
the Steam post time of the newest changelog in deadlock-data + `patch.auto_margin_min`), and run all four steps.
`python -m dla.archive reanalyze <date>` reruns heroes + items of an archived window with today's settings, so the
diff compares like with like.

`ingest` only downloads what is missing: files it has not seen, a time range the window gained (start moved
earlier, end later), or columns / derived expressions that were added or changed (read for the rows already
held, without the heavy columns). A narrower window or removed columns are applied locally. Only a change of
the row filters (`match_modes`, `game_modes`, `require_team_win`) re-extracts everything.
`python -m dla.ingest --dry-run` shows the plan without changing anything.

## Layout

| Path | What |
|---|---|
| `settings.yaml` | every tunable: window, modes, columns, cleaning, rank brackets, model parameters |
| `config.yaml` | Steam credentials for deadbot only (not used by the pipeline; gitignored) |
| `dla/ingest.py` | projected/filtered remote reads of the ~750 GB `match_player` dump via DuckDB; incremental per file (window and columns) |
| `dla/gamedata.py` | deadlock-data loader; numeric ids = MurmurHash2(class name); validity rules |
| `dla/load.py` | dedupe, match validity, skill brackets (season-mapped badges), purchases, deaths |
| `dla/analysis/heroes.py` | hero stats, draft-model strength, hero counters & synergies |
| `dla/analysis/items.py` | game-state model (player level: team souls / kill lead, skill, draft, own souls share and K−D; deaths counted to the purchase second) and state-adjusted item / hero×item effects (match-clustered SEs) |
| `dla/analysis/counters.py` | item vs enemy hero: win-effect delta (against a B in the same state: souls share x K-D), kill-share rate ratio standardized by hero and lane (conditional choice model over the enemy team), time to kill between holders and B (difference-in-differences after matchup, hero x time and souls) |
| `dla/analysis/fits.py` | playstyle profiles and profile-predicted hero×item fit (closed-form leave-one-hero-out ridge), underused flags |
| `dla/analysis/abilities.py` | ability builds: first unlock / T1 / maxed-first choices scored like purchases (state at that second, vs the hero's other choices then), T3 on-time value, max orders |
| `dla/analysis/builds.py` | build archetypes per hero (winners of the focus bracket, clustered by item overlap), their state-adjusted effect and buying order, swap suggestions (hero effect + fit + item value, never against the measured effect), published builds used |
| `dla/patchdiff.py` + `dla/archive.py` | Patch changes tab: previous window's archived results vs this one, changelog lines in between with buff / nerf read from each line, "moved as expected" |
| `dla/analysis/cc.py` | crowd control: CC item and hero profiles, who makes enemies buy CC (provocation), how heroes answer it (counter response, at a fixed enemy line-up), counter holdings by minute |
| `dla/analysis/cc_channels.py` | what CC does in fights (deaths, damage dealt, takedowns, time to kill in the window after a stats tick): to a target facing a holder, with / without the counters that answer it, a second holder, a lane opponent; for the holder per hero (combos, self-risk); for its teammates (peel) |
| `dla/cc.py` + `dla/cc_rules.yaml` | CC mechanics: what each status stops, Dispel / Counterspell / status resist coverage (confirmed in game where marked), each item's CC read from the game data |
| `dla/analysis/output.py` | output change after a purchase (damage dealt/taken, healing, mitigation, deaths), win effect by game state at purchase, enemy output change per enemy hero; SEs inflated by match-clustered design effects |
| `dla/itemvalue.py` | item value from game data only: card properties -> effective HP / healing / damage / CC -> souls, ROI vs the shop's stat items |
| `dla/itemvalue.js` | the same engine for the browser: the Item value tab recomputes live (hero picker, editable assumptions); keep in step with itemvalue.py; `dla.dashboard` copies it into the site |
| `dla/ability_rules.yaml` | how hero abilities become spirit damage / CC / healing per fight for the item-value kit model: generic reading + per-ability rules where the data alone is wrong (Mina's ult, Vyper's Venom, ...) |
| `dla/item_rules.yaml` | what each item-card property means (generic) + per-item overrides for mechanics the card does not express |
| `dla/dashboard.py` | exports results for the dashboard page (JSON per table and scope + the item-value engine) into the site repo |

## Data notes

- Ranked + Unranked, Normal mode only (Street Brawl excluded; 9999-cost items are Street Brawl only).
- Unranked matches carry no badge; their skill comes from players' own ranked games in the window.
  Brackets need `skill.min_known_players` known ranks; the low-tier exclusion (`exclude_below_tier`) needs
  only `skill.scope_min_known_players` (1 known player agrees with all 12 in 96.9% of ranked matches).
  Matches with no known rank are out of scope unless `skill.unknown_skill_in_scope` (in the 11-05 window
  they were 53% of the pooled scope and skewed toward Initiate–Acolyte).
- Beta Season 2 soft-reset ranks. In the dump it starts at the 2026-11-05 20:07–20:25 UTC downtime
  (`rank_interval` 1→2, ranked bans 3→4); hero balance had already shifted at ~05:00 that day.
  Season 1 badges are quantile-mapped onto the current Season 2 scale.
- ~40% of matches have no `banned_hero_ids` (missing, not zero); ban rates use matches that have one.
- The data store lives at `paths.data_dir` (currently `E:/dla-data`, ~20 GB raw + scratch).
- Corrupted items (temporary, pre-window) and Street Brawl item enhancements (`PropertyUpgrades`) are ignored.
- In the dump, `flags=1` marks an item consumed as a component of an upgrade (its sell time equals
  the parent's buy time in 99% of cases); a sell time with `flags=0` is a real sale.
- Core items (bought by >= `analysis.items.core_buy_rate` of a hero's players) get a CORE badge and an
  on-time landmark effect instead of the win delta, which is ~0 for them by construction.
- Per-tick damage is split into bullet / ability from the engagement-distance custom stats (per-interval
  increments, `dmg_*_delta` columns). Crowd control applied is not recorded anywhere in the dump
  (`player_tracked_stats` / `match_tracked_stats` are empty maps, checked 2026-12-04).
- Support output: `stats.teammate_healing` / `stats.teammate_barriering` (cumulative per tick, in `players`), used
  by `output` as ally healing / ally barriers after a purchase (own healing counts self-healing too).
- `hero_build_id` (the published in-game build a player had selected, 0 = none) is in `players`; death positions
  (`death_details.death_pos` / `killer_pos`) go to `deaths` as victim_x/y/z, killer_x/y/z and kill_distance.
  Time to kill: `death_details.time_to_kill_s` (seconds from first damage to death), carried into
  `deaths.time_to_kill_s`. Pulled in from the 2026-11-30 window on; used by `counters` (item_vs_hero_ttk) and
  `cc_channels`.
- Counterbuy planner (dashboard tab): computed in the page from the item-counter, matchup and hero-item tables;
  defaults and the team-stacking item list are in `settings.yaml` (`counterbuy`), all adjustable on the tab.
- Item value (`python -m dla.itemvalue` or `--only value`) needs no match data; tune `settings.yaml`/`item_value`.
  It writes `item_value_inputs.json` (item cards, per-hero stats, rules, defaults), which the dashboard loads and
  `itemvalue.js` evaluates live. After changing either engine run `python -m dla.itemvalue --check` (needs node):
  it compares every number of the two. Each hero's kit (casts, spirit damage and its scaling, CC) is read from
  its abilities; the Item value tab lists it per ability, and `dla/ability_rules.yaml` corrects abilities the
  generic reading gets wrong. Rule/settings edits: rerun the value stage, then `dla.dashboard`.
  Damage amps stack diminishingly (all damage types since 2026-11-26): a kit's amps combine as 1 - prod(1 - level),
  and an item amp (`damage_amp`, e.g. Rebuttal) adds q x (1 - the kit's amp). Rebuttal's amp needs a parry rate that
  the data does not have: assumed up 15% of the time (`item_rules.yaml`, `factor`).
  Magazine size (`clip`) is priced from Extended Magazine's leftover value, which is ~0 (its weapon damage covers its
  cost), so clip and slide length (Fleetfoot, Burst Fire) add almost nothing yet.
