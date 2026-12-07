#!/usr/bin/env python3
"""Analyze an `injoker-serve --dump-obs` JSONL file.

Usage: python3 scripts/analyze_obs_dump.py ~/injoker_obs.jsonl [--every 1.0]

Prints:
  1. Facing convention check: Lua `facing_deg` vs the hero's real heading (from consecutive positions).
     The model was trained on replay facing (radians, CCW from +X). If they disagree, the live facing
     input is wrong and the model, which steers mostly by facing, will walk the wrong way.
  2. A compact timeline: time, position, facing, real heading, HP, nearest ally/enemy creep,
     nearest visible enemy hero, nearest enemy structure (* = it is attacking us), model phrase.
     --death prints every tick of the 25s before the first death.
"""

from __future__ import annotations

import argparse
import json
import math


def heading_deg(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dy, dx)) % 360.0


def ang_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def nearest(units: list[dict], x: float, y: float) -> float:
    best = math.inf
    for u in units or []:
        try:
            best = min(best, math.hypot(float(u["x"]) - x, float(u["y"]) - y))
        except (KeyError, TypeError, ValueError):
            continue
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--every", type=float, default=1.0, help="Timeline row spacing in game seconds")
    ap.add_argument("--from", dest="t_from", type=float, default=-1e9, help="Only print timeline from this game time")
    ap.add_argument("--to", dest="t_to", type=float, default=1e9, help="Only print timeline up to this game time")
    ap.add_argument("--death", action="store_true", help="Print every tick of the 25s before the first death")
    args = ap.parse_args()

    rows = []
    with open(args.dump, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        print("Empty dump")
        return
    print(f"{len(rows)} ticks, t={rows[0]['obs'].get('game_time_sec'):.1f}s .. {rows[-1]['obs'].get('game_time_sec'):.1f}s")

    # 1) Facing convention check over ticks where the hero actually moved.
    diffs, diffs_mirror = [], []
    for prev, cur in zip(rows, rows[1:]):
        pi, ci = prev["obs"].get("invoker") or {}, cur["obs"].get("invoker") or {}
        if not (pi.get("is_alive", True) and ci.get("is_alive", True)):
            continue
        dx = float(ci.get("x", 0)) - float(pi.get("x", 0))
        dy = float(ci.get("y", 0)) - float(pi.get("y", 0))
        if math.hypot(dx, dy) < 25.0 or "facing_deg" not in ci:
            continue
        h = heading_deg(dx, dy)
        f = float(ci["facing_deg"]) % 360.0
        diffs.append(ang_diff(h, f))
        diffs_mirror.append(ang_diff(h, (-f) % 360.0))
    if diffs:
        diffs.sort()
        med = diffs[len(diffs) // 2]
        med_m = sorted(diffs_mirror)[len(diffs_mirror) // 2]
        print(f"\n[FACING] moving ticks={len(diffs)}  median |heading - facing_deg| = {med:.1f} deg"
              f"  (if facing were mirrored: {med_m:.1f} deg)")
        if med <= 20.0:
            print("[FACING] OK: Lua facing matches the real heading (CCW from +X, same as training).")
        else:
            print("[FACING] MISMATCH: live facing does not match heading -> encoder feeds the model wrong facing.")
    else:
        print("\n[FACING] Not enough movement to check.")

    # 2) Timeline
    if args.death:
        death_t = next(
            (float(r["obs"]["game_time_sec"]) for r in rows
             if float(r["obs"].get("game_time_sec", -1e9)) > 0 and not (r["obs"].get("invoker") or {}).get("is_alive", True)),
            None,
        )
        if death_t is None:
            print("\n[DEATH] Hero did not die in this dump.")
        else:
            print(f"\n[DEATH] first death at t={death_t:.1f}s; showing every tick from {death_t - 25:.1f}s")
            args.t_from, args.t_to, args.every = death_t - 25.0, death_t + 1.0, 0.0
    print("\n   time      x      y  facing heading   HP   allyCr enemyCr  eHero  eTower@me  assist / phrase")
    last_t = -1e9
    prev = None
    for r in rows:
        o, res = r["obs"], r["result"]
        t = float(o.get("game_time_sec", 0.0))
        inv = o.get("invoker") or {}
        x, y = float(inv.get("x", 0)), float(inv.get("y", 0))
        head = ""
        if prev is not None:
            pinv = prev["obs"].get("invoker") or {}
            dx, dy = x - float(pinv.get("x", 0)), y - float(pinv.get("y", 0))
            if math.hypot(dx, dy) >= 25.0:
                head = f"{heading_deg(dx, dy):5.0f}"
        prev = r
        if t < args.t_from or t > args.t_to or t - last_t < args.every:
            continue
        last_t = t
        ac = nearest(o.get("ally_creeps"), x, y)
        ec = nearest(o.get("enemy_creeps"), x, y)
        vis_enemies = [e for e in (o.get("enemies") or []) if e.get("visible") and e.get("is_alive", True)]
        eh = nearest(vis_enemies, x, y)
        towers = [s for s in (o.get("enemy_structures") or []) if s.get("is_alive", True)]
        et = nearest(towers, x, y)
        my_uid = inv.get("uid")
        shot = any(s.get("target_uid") == my_uid for s in towers if my_uid is not None)
        tower_col = f"{et:6.0f}{'*' if shot else ' '}"
        phrase = res.get("assist") or " ".join(res.get("phrase") or [])
        print(
            f"{t:7.1f} {x:6.0f} {y:6.0f}  {float(inv.get('facing_deg', float('nan'))):5.0f}  {head:>6}"
            f"  {int(inv.get('hp', 0)):4d}  {ac:7.0f} {ec:7.0f} {eh:6.0f}  {tower_col:>9}  {phrase}"
        )


if __name__ == "__main__":
    main()
