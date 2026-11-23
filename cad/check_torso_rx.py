"""Torso checks on the built assembly (exact solids from cad/xl_duck_rx_layout.FCStd):

  1. interference: torso parts vs every servo, each other and the electronics (0 mm^3 allowed)
  2. assembly: the yaw servos slide into the spine from the front (spine alone)
  3. screw access: a straight 5 mm driver path from every screw head, against what is present at
     that assembly step (see STEPS, docs/torso.md)
  4. connectors: plug room at every yaw-servo connector
  5. thread material: every screw's pilot is surrounded by plastic of the part it threads into
     (a 1.1-2.4 mm ring over the engaged length must be >= 80 % filled)
  6. geometry hygiene: no edges < 0.3 mm or faces < 0.5 mm^2 (slivers from near-coincident cuts)

  ~/Downloads/FreeCAD_1.1.1-Linux-x86_64-py311.AppImage freecadcmd cad/check_torso_rx.py
Exit code 1 if anything fails.
"""
import builtins
import json
import os
import sys
from pathlib import Path

import FreeCAD as App
import Part

REPO = Path(__file__).resolve().parent.parent if "__file__" in dir() else Path.home() / "code" / "xl-duck"
V = App.Vector
L = json.loads((REPO / "cad" / "robot_layout_rx.json").read_text())
doc = App.openDocument(str(REPO / "cad" / "xl_duck_rx_layout.FCStd"))
S = {o.Name: o.Shape for o in doc.Objects if hasattr(o, "Shape") and o.Shape.Volume > 0}
TORSO = [n for n in S if n.startswith("bracket_torso")]          # torso frame + body shell
SHELL = [n for n in TORSO if n.startswith("bracket_torso_body")]
FRAME = [n for n in TORSO if n not in SHELL]
ELEC = [n for n in S if n.startswith("elec_")]
SERVOS = [n for n in S if n.startswith(("RX28_", "XL430_", "2XL430_"))]
YAW = ["RX28_left_hip_yaw", "RX28_right_hip_yaw"]
LEGS = [n for n in S if n.startswith(("bracket_left", "bracket_right", "RX28_left", "RX28_right")) and n not in YAW]
fails = []
REPORT = []


def print(*a, **k):  # noqa: A001  (freecadcmd drops buffered output on exit: flush + keep a report)
    REPORT.append(" ".join(str(x) for x in a))
    builtins.print(*a, flush=True)




def overlap(a, b):
    if not S[a].BoundBox.intersect(S[b].BoundBox):
        return 0.0
    return S[a].common(S[b]).Volume


(REPO / "cad" / "torso_checks.txt").unlink(missing_ok=True)   # a crash must never leave an old PASS behind
try:
    print("1. interference (mm^3)")
    pairs = [(t, o) for t in TORSO for o in SERVOS + ELEC] + [(a, b) for i, a in enumerate(TORSO) for b in TORSO[i + 1:]] + \
            [(e, s) for e in ELEC for s in SERVOS]
    for a, b in pairs:
        v = overlap(a, b)
        if v > 0.05:
            fails.append(f"interference {a} / {b}: {v:.1f} mm^3")
            print(f"   FAIL {a} / {b}: {v:.1f}")
    print(f"   {len(pairs)} pairs checked")

    print("2. yaw servos slide into the spine from the front")
    spine = S["bracket_torso_spine"]
    for n in YAW:
        for d in range(2, 62, 4):
            s = S[n].copy()
            s.translate(V(d, 0, 0))
            v = s.common(spine).Volume
            if v > 0.05:
                fails.append(f"{n} blocked {d} mm in front of its seat ({v:.1f} mm^3)")
                print(f"   FAIL {n} at +{d} mm: {v:.1f}")
                break
        else:
            print(f"   {n}: clear over 60 mm")

    # the neck arms go on the neck servo's horns first; the servo + arms then sit down on the deck
    print("   neck servo: arms screwed to its horns first, then down on the deck (3 screws per foot)")

    # assembly steps: what is in place when each screw group goes in
    BASE = ["bracket_torso_spine", *YAW]
    ARMS = ["bracket_torso_neck_arm_left", "bracket_torso_neck_arm_right"]
    STEPS = {
        "yaw servo -> spine": BASE,
        "deck + yaw servo -> spine": BASE + ["bracket_torso_deck"],
        "deck -> spine": BASE + ["bracket_torso_deck"],
        "neck arm -> deck, nut": BASE + ["bracket_torso_deck", "bracket_torso_deck_brace", *ARMS, "RX28_neck_pitch"],   # arms on the servo first
        "body -> deck": TORSO + SERVOS + ELEC + LEGS,          # the shell goes on last; screws from outside
        "body -> cradle": TORSO + SERVOS + ELEC + LEGS,
        "body_right -> body_left": TORSO + SERVOS + ELEC + LEGS,   # long screws along y, threading into the left boss
        "cradle -> spine, nut": BASE + ["bracket_torso_deck", "bracket_torso_cradle"],
        "cradle -> spine": BASE + ["bracket_torso_deck", "bracket_torso_cradle"],
        "carrier + deck + yaw servo -> spine": BASE + ["bracket_torso_deck", "bracket_torso_carrier"],
        "imu -> carrier": BASE + ["bracket_torso_deck", "bracket_torso_carrier", *ARMS, "RX28_neck_pitch", "elec_imu"],
        "hat -> carrier": BASE + ["bracket_torso_deck", "bracket_torso_carrier", *ARMS, "RX28_neck_pitch", "elec_imu", "elec_hat"],
        "brace -> spine": BASE + ["bracket_torso_deck", "bracket_torso_deck_brace"],
    }
    print("3. screw driver access (5 mm shaft, 60 mm, straight out of each head)")
    nbad = 0
    for sc in L["torso_screws"]:
        head, d = V(*sc["head"]), V(*sc["dir"])
        shaft = Part.makeCylinder(2.5, 60.0, head - d * 0.6, d * -1)
        hit = [n for n in STEPS[sc["joins"]] if S[n].BoundBox.intersect(shaft.BoundBox) and S[n].common(shaft).Volume > 0.5]
        if hit:
            nbad += 1
            fails.append(f"screw '{sc['name']}' blocked by {hit}")
            print(f"   FAIL {sc['name']}: {hit}")
    print(f"   {len(L['torso_screws']) - nbad}/{len(L['torso_screws'])} reachable")

    print("4. connectors (service: body shell off; plugs must fit with it on)")
    CONN_Y, CONN_Z = (15.7, 31.3), (-30.75, -22.75)
    assembled = FRAME + SERVOS + ELEC + LEGS
    for n in YAW:
        pl = doc.getObject(n).Placement
        for sx in (-1, 1):
            x0, x1 = sorted((sx * 12.9, sx * 24.0))   # connector face -> 11 mm of plug + cable bend
            b = Part.makeBox(x1 - x0, CONN_Y[1] - CONN_Y[0], CONN_Z[1] - CONN_Z[0] - 0.6, V(x0, CONN_Y[0], CONN_Z[0] + 0.3))
            b.Placement = pl
            hit = [m for m in assembled if m != n and S[m].BoundBox.intersect(b.BoundBox) and S[m].common(b).Volume > 0.5]
            side = "inner" if abs(pl.multVec(V(sx, 0, 0)).y) < abs(pl.Base.y) else "outer"
            if side == "inner":   # reached from above, down the gap between the servos, through the deck window
                x0, x1 = sorted((sx * 18.1, sx * abs(pl.Base.y)))
                b2 = Part.makeBox(x1 - x0, CONN_Y[1] - CONN_Y[0] - 1.0, 30.0, V(x0, CONN_Y[0] + 0.5, -30.75 - 30.0))
                b2.Placement = pl
                hit += [m for m in FRAME if m not in hit and S[m].BoundBox.intersect(b2.BoundBox) and S[m].common(b2).Volume > 0.5]
            if side == "outer":   # hand + cable: the whole groove height, 25 mm out from the case side
                x0, x1 = sorted((sx * 17.9, sx * 43.0))
                b2 = Part.makeBox(x1 - x0, CONN_Y[1] - CONN_Y[0] + 6, 30.0 - 0.6, V(x0, CONN_Y[0] - 3, -34.75 + 0.3))
                b2.Placement = pl
                hit += [m for m in FRAME if m not in hit and S[m].BoundBox.intersect(b2.BoundBox) and S[m].common(b2).Volume > 0.5]
            if side == "inner":   # (the outer connectors stay unplugged: the bus runs on the inner ones, under the shell)
                hit += [m for m in SHELL if S[m].BoundBox.intersect(b.BoundBox) and S[m].common(b).Volume > 0.5]   # plug in, shell on
            # the two inner plugs share the gap between the servos: they must not overlap each other
            print(f"   {n} {side} connector: {'blocked by ' + str(hit) if hit else 'plug room ok'}")
            if hit:
                fails.append(f"{n} {side} connector blocked by {hit}")

    print("5. thread material (ring r 1.1-2.4 over the engaged length, in the receiving part)")
    nthin = 0
    for sc in L["torso_screws"]:
        if "nut" in sc["joins"]:
            continue                                 # bolt + nut: no thread in the print
        head, d = V(*sc["head"]), V(*sc["dir"])
        target = "bracket_torso_" + sc["joins"].split("->")[-1].strip()
        eng = 4.5                                    # minimum engaged length checked (stock-length rounding)
        start = head + d * (sc["length"] - 6.0)      # where the 6 mm design engagement begins
        ring = Part.makeCylinder(2.4, eng, start, d).cut(Part.makeCylinder(1.1, eng, start, d))
        fill = S[target].common(ring).Volume / ring.Volume
        if fill < 0.8:
            nthin += 1
            fails.append(f"screw '{sc['name']}': only {fill:.0%} plastic round its thread in {target}")
            print(f"   FAIL {sc['name']}: {fill:.0%} in {target}")
    nself = sum("nut" not in sc["joins"] for sc in L["torso_screws"])
    print(f"   {nself - nthin}/{nself} self-tapping screws have >= 80 % material round the thread (the rest take nuts)")

    print("5b. nut room (bolted joints: the nut's envelope at the bolt's end must be clear)")
    import math
    for sc in L["torso_screws"]:
        if "nut" not in sc["joins"]:
            continue
        head, d = V(*sc["head"]), V(*sc["dir"])
        c = head + d * (sc["length"] - 1.0 - 2.0)          # nut: the last 2 mm of thread, 1 mm of bolt beyond
        r = 5.0 / math.sqrt(3)
        u = V(0, 1, 0) if abs(d.y) < 0.9 else V(1, 0, 0)
        w = d.cross(u).normalize(); u = w.cross(d).normalize()
        nut = Part.Face(Part.makePolygon([c + u * (r * math.cos(a)) + w * (r * math.sin(a)) for a in (k * math.pi / 3 for k in range(7))])).extrude(d * 2.0)
        hit = [m for m in TORSO + SERVOS if S[m].BoundBox.intersect(nut.BoundBox) and S[m].common(nut).Volume > 0.05]
        if hit:
            fails.append(f"nut for '{sc['name']}' collides with {hit}")
            print(f"   FAIL {sc['name']}: {hit}")
    print(f"   {sum('nut' in sc['joins'] for sc in L['torso_screws'])} nuts checked")

    print("6. geometry hygiene (near-coincident cuts leave slivers: bad prints, failed meshes)")
    for n in TORSO:
        tiny = [i + 1 for i, e in enumerate(S[n].Edges) if e.Length < 0.3]
        thin = [i + 1 for i, fc in enumerate(S[n].Faces) if fc.Area < 0.5]
        if tiny or thin:
            fails.append(f"{n}: {len(tiny)} edges < 0.3 mm (e.g. Edge{tiny[:3]}), {len(thin)} faces < 0.5 mm^2")
            print(f"   FAIL {n}: edges < 0.3 mm {tiny[:6]}, faces < 0.5 mm^2 {thin[:6]}")
    print(f"   {len(TORSO)} parts scanned")

    print(f"\n{'PASS' if not fails else f'{len(fails)} FAILURES'}")
    for f in fails:
        print(" -", f)
except Exception as e:  # noqa: BLE001
    import traceback
    fails.append(f"checker crashed: {e!r}")
    print(traceback.format_exc())
    print(f"\nCRASH: {e!r}")
(REPO / "cad" / "torso_checks.txt").write_text("\n".join(REPORT) + "\n")
os._exit(1 if fails else 0)
