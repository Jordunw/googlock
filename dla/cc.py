"""Crowd-control profiles from game data and the CC rules (dla/cc_rules.yaml). No match data.

cc_items         one row per item that applies CC: delivery, cooldown, range, cast delay, each status's
                 duration / strength (read from the item data through the keys the rules name), what it
                 stops (abilities, movement abilities, items, primary fire, ...), whether it interrupts
                 channels, whether Dispel Magic / Divine Barrier remove it, which of its statuses status
                 resist shortens, how hard it is to Counterspell, and casts per minute. <status>_after:
                 the part of the duration a stronger status covers (Arctic Blast's slow under its freeze).
hero_cc_profile  one row per hero: what CC takes away from it. Movement / flying / channelled abilities and
                 the survival value of the movement ones, the damage per second of fight that disarm
                 (primary fire) and silence (cast abilities) deny at a game stage (item-value kit model),
                 its own debuffs that Dispel removes, and the CC its kit applies.

`validate` checks every key in the rules against the game data; `run` writes both tables to results.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml

from .config import Settings
from .gamedata import GameData
from .itemvalue import _num

log = logging.getLogger("dla.cc")

RULES = Path(__file__).with_name("cc_rules.yaml")
ACTIVE_DELIVERY = {"unit", "skillshot", "aoe_self", "aoe_target"}           # cast by the buyer
UNBLOCKABLE_DELIVERY = {"on_hit", "on_melee", "aura", "on_damaged"}         # no spell for Counterspell to parry


def load_rules() -> dict:
    return yaml.safe_load(RULES.read_text(encoding="utf-8"))


def _val(raw: dict, ref):
    """A rule value: a number, or the item-data property it names (numbers in strings like '25m' read)."""
    if ref is None or isinstance(ref, bool):
        return None
    if isinstance(ref, (int, float)):
        return float(ref)
    return _num(raw.get(ref))


def validate(g: GameData, rules: dict) -> list[str]:
    """Problems with the rules: unknown items / abilities / statuses, property keys missing from the data."""
    out = []
    valid = set(g.items[g.items.valid].key)
    statuses = set(rules["statuses"])

    def item(k, where):
        if k not in valid:
            out.append(f"{where}: {k} is not a buyable item")

    for k, it in rules["items"].items():
        item(k, "items")
        raw = g.raw_items.get(k, {})
        if it.get("delivery") not in ACTIVE_DELIVERY | UNBLOCKABLE_DELIVERY | {"on_ability", "on_ultimate"}:
            out.append(f"items.{k}: unknown delivery {it.get('delivery')}")
        for st_, e in (it.get("effects") or {}).items():
            if st_ not in statuses:
                out.append(f"items.{k}: unknown status {st_}")
            for f, ref in (e or {}).items():
                if isinstance(ref, str) and ref not in raw:
                    out.append(f"items.{k}.{st_}.{f}: {ref} is not in the item data")
        for f, ref in (it.get("self_cost") or {}).items():
            if isinstance(ref, str) and ref not in raw:
                out.append(f"items.{k}.self_cost.{f}: {ref} is not in the item data")
    item(rules["dispel"]["item"], "dispel.item")
    for k in rules["dispel"]["items"]:
        item(k, "dispel.items")
    for k in list(rules["dispel"]["abilities"]) + rules["disarm_stops_abilities"] + rules["disarm_spares_abilities"]:
        if k not in g.raw_abilities:
            out.append(f"ability {k} is not in the ability data")
    for k, v in rules["counters"].items():
        item(v.get("item", k), "counters")
        key = v.get("key")
        if key and key not in g.raw_items.get(v.get("item", k), {}):
            out.append(f"counters.{k}: {key} is not in the item data")
    for k in rules["movement_items"]:
        item(k, "movement_items")
    types = rules["status_resist"]["status_types"]
    for st_ in types:
        if st_ not in statuses:
            out.append(f"status_resist.status_types: unknown status {st_}")
    return out


def cc_items(g: GameData, rules: dict) -> pd.DataFrame:
    items = g.items[g.items.valid].reset_index().set_index("key")
    dispel, notes = set(rules["dispel"]["items"]), rules["dispel"].get("notes") or {}
    shortens, types = set(rules["status_resist"]["shortens"]), rules["status_resist"]["status_types"]
    cs = rules["counterspell"]
    move_items = set(rules["movement_items"])
    rows = []
    for key, it in rules["items"].items():
        raw, r = g.raw_items[key], items.loc[key]
        cd = _num(raw.get("AbilityCooldown"))
        delivery = it["delivery"]
        row = dict(item_id=int(r.item_id), key=key, name=r["name"], slot=r.slot, tier=int(r.tier), cost=float(r.cost),
                   activation=r.activation, delivery=delivery, instant=bool(it.get("instant", False)),
                   cooldown=cd, cast_range_m=_num(raw.get("AbilityCastRange")),
                   cast_delay=_num(raw.get("AbilityCastDelay")) or 0.0,
                   casts_per_min=(60 / cd) if cd and delivery in ACTIVE_DELIVERY else None)
        stops, interrupts, resisted, barrier = set(), False, [], False
        for status, e in (it.get("effects") or {}).items():
            e = e or {}
            # Divine Barrier removes every debuff but a landed stun (a delayed stun before it lands, like Dispel)
            barrier |= status != "stun" or e.get("delay") is not None
            for f in ("dur", "pct", "delay", "after", "airborne_bonus", "at_stacks", "immunity_after"):
                v = _val(raw, e.get(f))
                if v is not None:
                    row[f"{status}_{'s' if f == 'dur' else f}"] = abs(v) if f == "pct" else v
            if status not in row and f"{status}_s" not in row:
                row[status] = True                     # a status without a duration (grounded, buff purge)
            spec = rules["statuses"][status]
            stops |= set(spec.get("stops") or [])
            interrupts |= bool(spec.get("interrupts"))
            if types.get(status) in shortens and e.get("status_resist", True):
                resisted.append(status)
        row.update(stops=sorted(stops), interrupts=interrupts, dispellable=key in dispel, dispel_note=notes.get(key),
                   barrier_removable=barrier,
                   status_resist_shortens=sorted(resisted), movement_item=key in move_items,
                   counterspell_blockable=delivery not in UNBLOCKABLE_DELIVERY,
                   counterspell_ease=0.0 if delivery in UNBLOCKABLE_DELIVERY else
                   (cs["instant_cast_factor"] if it.get("instant") else 1.0),
                   self_risk=it.get("self_risk"), note=it.get("note"))
        for f, ref in (it.get("self_cost") or {}).items():
            row[f"self_cost_{f}"] = _val(raw, ref)
        rows.append(row)
    return pd.DataFrame(rows)


def hero_cc_profile(g: GameData, rules: dict, inputs: dict, stage: str = "mid") -> pd.DataFrame:
    """inputs: item_value inputs (itemvalue.build_inputs), whose kit model gives each ability's output."""
    from .itemvalue import Engine
    eng = Engine(inputs)
    T = eng.A["combat_s"]
    disp = rules["dispel"]["abilities"]
    stops_ab, spares = set(rules["disarm_stops_abilities"]), set(rules["disarm_spares_abilities"])
    rows = []
    for h in inputs["heroes"]:
        ref = eng.ref(stage, h)
        kit = {r["key"]: r for r in ref.kit_rows}
        bits = {k: set(g.raw_abilities.get(k, {}).get("BehaviourBits") or []) for k in kit}
        total = ref.wd + ref.sd + ref.md or 1.0
        # disarm: bullets, plus weapon damage of abilities riding on primary fire (gun buffs, on-hit weapon
        # terms), plus all damage of abilities that modify primary fire; not weapon abilities without it
        primary = ref.wd_gun
        silence = 0.0                                   # cast (non-passive) abilities' damage and healing
        for k, r in kit.items():
            if k in stops_ab:
                primary += r["wdmg_fight"] + r["dmg_fight"] + r["mdmg_fight"]
            elif k not in spares:
                primary += r["wdmg_fight"]
            if not r["passive"]:
                silence += r["wdmg_fight"] + r["dmg_fight"] + r["mdmg_fight"]
        move = [k for k in kit if "BehaviorMovement" in bits[k]]
        fly = [k for k in kit if "BehaviorFlying" in bits[k]]
        chan = [k for k in kit if "BehaviorChannelled" in bits[k] and k not in move]
        name = lambda ks: [kit[k]["name"] for k in ks]
        own = [v[1] for k, v in disp.items() if v[0] == h["name"]]
        rows.append(dict(
            hero_id=h["id"], hero=h["name"], stage=stage,
            movement_abilities=name(move), n_movement=len(move),
            movement_cd_min=min((kit[k]["cd"] for k in move if kit[k]["cd"]), default=None),
            movement_casts_per_min=sum(60 / (kit[k]["cd"] + eng.A["cast_delay"]) for k in move if kit[k]["cd"]),
            # survival value per fight (HP) where ability_rules.yaml prices the escape; 0 = not priced there
            movement_value_hp=sum(kit[k]["heal_fight"] for k in move),
            movement_priced=[kit[k]["name"] for k in move if kit[k]["heal_fight"] > 0],
            flying_abilities=name(fly), channel_abilities=name(chan),
            ult_channel=any(kit[k]["ult"] for k in chan),
            dmg_per_fight=total, primary_fire_share=primary / total, cast_ability_share=silence / total,
            disarm_denies_per_s=primary / T, silence_denies_per_s=silence / T,
            kit_cc_s_per_fight=sum(r["cc_cast"] * r["uses"] for r in kit.values()),
            dispellable_debuffs=own, n_dispellable_debuffs=len(own)))
    return pd.DataFrame(rows)


def run(s: Settings, results: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    from . import itemvalue
    g = GameData(s)
    rules = load_rules()
    problems = validate(g, rules)
    for p in problems:
        log.error("cc_rules.yaml: %s", p)
    if problems:
        raise ValueError(f"{len(problems)} problems in cc_rules.yaml")
    items = cc_items(g, rules)
    heroes = hero_cc_profile(g, rules, itemvalue.build_inputs(s))
    out = results or s.data_dir / "results"
    out.mkdir(exist_ok=True)
    items.to_parquet(out / "cc_items.parquet", index=False)
    heroes.to_parquet(out / "hero_cc_profile.parquet", index=False)
    log.info("wrote cc_items (%d) and hero_cc_profile (%d)", len(items), len(heroes))
    return items, heroes
