"""Head checks: interference between every head part, the head-pitch and head-roll sweeps. exec'd by
cad/build_head_rx.py in its namespace (S, bearings, PARTS, sbox, solid parts, REPORT, tick) unless FAST=1:
skipping them takes a head rebuild from ~4.5 min to under a minute while iterating on geometry. Run the
full build before trusting clearances.
"""
solid = {k: S[k] for k in S}
solid.update({f"bearing_{n}": b for n, b in bearings.items()})
solid.update({q.name: q.solid for q in PARTS})
names_ = list(solid)
assert not [n for n in names_ if solid[n].isNull()], f"empty parts: {[n for n in names_ if solid[n].isNull()]}"
hits = []
for i, a in enumerate(names_):
    for b in names_[i + 1:]:
        if solid[a].BoundBox.intersect(solid[b].BoundBox):
            try:
                v = solid[a].common(solid[b]).Volume
            except ValueError:                                # OCC boolean failed: retry fuzzy (0.01 mm), else report
                try:
                    v = solid[a].common(solid[b], 0.01).Volume
                except ValueError:
                    hits.append((a, b, "boolean failed"))
                    continue
            if v > 0.05:
                hits.append((a, b, round(v, 1)))
REPORT.append(f"brackets: interference (mm^3): {hits or 'none'}")
for q in PARTS:
    REPORT.append(f"  {q.name}: {q.solid.Volume / 1000:.1f} cm3, valid {q.solid.isValid()}, solids {len(q.solid.Solids)}")
# head pitch: the neck side (column + coupler) turns against the head side (U, yaw stack) about the head-pitch axis
(_hr, _hc), (_ic, _ir) = FACE["horn"], FACE["idler"]


def case_shape(k):      # a servo's case: between the rims + raised centres, no discs (they turn with the other side);
    c = rp._prism(POLY, _ir, _hr).fuse(rp._prism(FACE["island"], _hr, _hc)).fuse(rp._prism(FACE["island"], _ic, _ir))
    c.Placement = pl(k)  # as it is (unlike its box), and far lighter in booleans than the STEP model
    return c


_hp = case_shape("head_pitch")                           # head-pitch servo (the U's plate + chamfers hug its swing)
NECK_SIDE = [sbox("neck_pitch"), _hp, solid["neck_coupler"]]
HEAD_SIDE = [solid["pitch_u"], sbox("head_yaw"), bearings["yaw"]]
HP_AX = V(nx, 0, hp_z)


def first_hit(sign, step=3.0, stop=120.0):
    a = 0.0
    while a < stop:
        a += step
        for n_ in NECK_SIDE:
            t = n_.copy()
            t.rotate(HP_AX, V(0, 1, 0), sign * a)
            for h_ in HEAD_SIDE:
                if t.BoundBox.intersect(h_.BoundBox) and t.common(h_).Volume > 0.5:
                    return a - step
    return stop


tick("interference checked")
REPORT.append(f"  head pitch free range (3 deg steps, servos + brackets so far): -{first_hit(-1):.0f} .. +{first_hit(1):.0f} deg")
YAW_SIDE = {"yaw servo": case_shape("head_yaw"), "roll servo": case_shape("head_roll"),   # (cases: their boxes over-reach)
             "yoke": solid["yoke"]}
ROLL_SIDE = {"head frame": solid["head_frame"], **{a_.name: a_.solid for a_ in FRAME_ARMS}, "mouth servo": sbox("mouth"), "jaw bearing": bearings["jaw"],
             "hood": solid["head_shell"], "face": solid["head_face"], "lip": solid["head_lip"], "jaw": solid["head_jaw"],
             "jaw hubs": solid["jaw_hub_left"].fuse(solid["jaw_hub_right"])}


def roll_hit(sign, coarse=3.0, stop=40.0):
    """First roll (1 deg steps) where the yaw link hits the roll link: 3 deg steps to the first hit, then back
    1 deg at a time (a third of the booleans)."""
    def hit(a_):
        for yn, y_ in YAW_SIDE.items():
            t = y_.copy()
            t.rotate(V(0, 0, roll_z), V(1, 0, 0), sign * a_)
            for rn, r_ in ROLL_SIDE.items():
                if t.BoundBox.intersect(r_.BoundBox) and t.common(r_).Volume > 0.5:
                    return f"{yn} <-> {rn}"
        return None
    a_ = 0.0
    while a_ < stop:
        a_ += coarse
        w = hit(a_)
        if w:
            for b_ in range(int(a_ - coarse) + 1, int(a_)):      # refine inside the step
                wb = hit(float(b_))
                if wb:
                    return b_ - 1.0, wb
            return a_ - 1.0, w
    return stop, "free"


(rm, wm), (rp_, wp) = roll_hit(-1), roll_hit(1)
REPORT.append(f"  head roll free range (servos + brackets): -{rm:.0f} ({wm}) .. +{rp_:.0f} ({wp}) deg")

# hood on: it lowers straight down over the head (frame + deck, mouth servo, yaw link) before the jaw, hubs and face
ON_FIRST = {"head frame": solid["head_frame"], **{a_.name: a_.solid for a_ in FRAME_ARMS}, "mouth servo": sbox("mouth"), "jaw bearing": bearings["jaw"], **YAW_SIDE,
            "yaw bearing": bearings["yaw"], "roll bearing": bearings["roll"]}
_hh = solid["head_shell"].BoundBox.ZLength
hood_hits = []
for dz in [1.0 + 3.0 * k for k in range(int(_hh / 3.0) + 1)]:
    t = solid["head_shell"].copy()
    t.translate(V(0, 0, dz))
    hood_hits += [(dz, n_) for n_, s_ in ON_FIRST.items() if t.BoundBox.intersect(s_.BoundBox) and t.common(s_).Volume > 0.5]
REPORT.append(f"  hood lowered on from above: {sorted({n_ for _, n_ in hood_hits}) or 'free'}"
              + (f" (first at {min(d for d, _ in hood_hits):.0f} mm up)" if hood_hits else ""))

# screws put in from the top (before the hood): a straight path for the driver (head's radius + 0.5, 60 mm up)
_blocked = []
for n_, head_, d_ in SCREWS:
    if "from the top" not in n_:
        continue
    ray = Part.makeCylinder(rp.M25_HEAD_R + 0.5, 60.0, head_ + V(0, 0, 0.5))
    for k_, s_ in solid.items():
        if k_.startswith(("head_shell", "head_face", "head_lip", "head_eye")) or not ray.BoundBox.intersect(s_.BoundBox):
            continue                                               # (the hood and face go on after)
        if ray.common(s_).Volume > 0.5:
            _blocked.append(f"{n_} (by {k_})")
            break
REPORT.append(f"  frame arm screws, driver path from the top: {_blocked or 'all clear'}")

tick("pitch sweep done")
