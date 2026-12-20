"""Procedural drum-kit renderer (Blender/Cycles via the bpy module).

Usage: python3 gen.py --out DIR --kits N --views V --seed S [--start K]

For each kit it builds a randomised core kit (kick, snare, hi-hat, 1-2 rack toms,
1-2 floor toms, ride, 1-2 crashes) in a randomised room, then renders V views with
different cameras, lights and stick poses. Per image it writes:
  img/<id>.jpg          colour render
  raw/<id>.exr          multilayer EXR with the object-index pass (instance masks)
  raw/<id>.json         instance table, stick keypoints, scene metadata
"""
import argparse, json, math, os, random, sys
import bpy
from mathutils import Vector, Matrix, Euler

IN = 0.0254  # metres per inch

# ---------------------------------------------------------------- materials
def mat(name, color, metallic=0.0, rough=0.5, noise=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if noise:  # wood grain / carpet-like variation
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = noise
        tex.inputs["Detail"].default_value = 8
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*[c * 0.55 for c in color], 1)
        ramp.color_ramp.elements[1].color = (*color, 1)
        nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m

def hsv(h, s, v):
    import colorsys
    return colorsys.hsv_to_rgb(h % 1, s, v)

def rand_shell(R):
    k = R.random()
    if k < 0.35:   # solid lacquer
        return mat("shell", hsv(R.random(), R.uniform(0.3, 0.95), R.uniform(0.15, 0.8)), 0, R.uniform(0.1, 0.35))
    if k < 0.55:   # sparkle / metallic wrap
        return mat("shell", hsv(R.random(), R.uniform(0.4, 0.9), R.uniform(0.3, 0.8)), 0.7, R.uniform(0.25, 0.45))
    if k < 0.8:    # natural wood
        return mat("shell", hsv(R.uniform(0.04, 0.1), R.uniform(0.5, 0.8), R.uniform(0.25, 0.65)), 0, 0.3, noise=R.uniform(3, 12))
    v = R.choice([0.02, 0.03, 0.85, 0.9])  # black / white
    return mat("shell", (v, v, v), 0, R.uniform(0.1, 0.3))

def rand_head(R):
    k = R.random()
    if k < 0.65: return mat("head", (0.85, 0.83, 0.77), 0, 0.7)         # coated white
    if k < 0.85: return mat("head", (0.55, 0.52, 0.45), 0, 0.25)        # clear-ish
    return mat("head", (0.04, 0.04, 0.04), 0, 0.4)                      # black

def rand_bronze(R):
    if R.random() < 0.2:  # dark / raw cymbals
        return mat("cym", (0.32, 0.22, 0.12), 1, R.uniform(0.45, 0.65))
    return mat("cym", (R.uniform(0.75, 0.9), R.uniform(0.55, 0.65), R.uniform(0.25, 0.35)), 1, R.uniform(0.18, 0.4))

# ---------------------------------------------------------------- primitives
def cyl(r, depth, loc, rot=(0, 0, 0), m=None, verts=48, r2=None):
    if r2 is None:
        bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=depth, location=loc, rotation=rot)
    else:
        bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r, radius2=r2, depth=depth, location=loc, rotation=rot)
    o = bpy.context.active_object
    if m: o.data.materials.append(m)
    bpy.ops.object.shade_smooth()
    return o

def frame(origin, normal_rot):
    """Return a matrix placing local z along the instrument axis."""
    return Matrix.Translation(Vector(origin)) @ Euler(normal_rot).to_matrix().to_4x4()

def local(M, x, y, z):
    return tuple(M @ Vector((x, y, z)))

class Kit:
    def __init__(self):
        self.parts = []      # (obj, instance_id)
        self.instances = {}  # id -> dict(category, name, centre, normal, radius)
        self.next_id = 1

    def new_instance(self, cat, name, centre, rot, radius):
        iid = self.next_id; self.next_id += 1
        normal = Euler(rot).to_matrix() @ Vector((0, 0, 1))
        self.instances[iid] = dict(category=cat, name=name, centre=list(centre), normal=list(normal), radius=radius, rot=list(rot))
        return iid

    def tag(self, obj, iid):
        obj.pass_index = iid
        self.parts.append((obj, iid))

def drum(kit, cat, name, centre, rot, r, depth, shell, head, chrome, R, top_head=True):
    iid = kit.new_instance(cat, name, centre, rot, r)
    M = frame(centre, rot)
    rotM = Euler(rot)
    kit.tag(cyl(r, depth, centre, rot, shell, 64), iid)
    for s in (+1, -1):  # heads and hoops
        c = local(M, 0, 0, s * (depth / 2 + 0.002))
        kit.tag(cyl(r * 0.995, 0.003, c, rot, head if (s > 0 or top_head) else head, 64), iid)
        c = local(M, 0, 0, s * (depth / 2 - 0.004))
        kit.tag(cyl(r + 0.006, 0.022, c, rot, chrome, 64), iid)
    nl = R.choice([6, 8, 10]) if r > 0.14 else 6
    for i in range(nl):  # lugs
        a = 2 * math.pi * i / nl
        c = local(M, (r + 0.012) * math.cos(a), (r + 0.012) * math.sin(a), 0)
        o = cyl(0.008, depth * 0.45, c, rot, chrome, 8)
        kit.tag(o, iid)
    return iid

def cymbal(kit, cat, name, centre, rot, r, bronze, R, bell=0.06):
    iid = kit.new_instance(cat, name, centre, rot, r)
    M = frame(centre, rot)
    kit.tag(cyl(r, 0.012 + r * 0.04, centre, rot, bronze, 72, r2=bell * 1.2), iid)
    kit.tag(cyl(bell, 0.025, local(M, 0, 0, 0.012 + r * 0.02), rot, bronze, 32, r2=bell * 0.45), iid)
    return iid

def stand(kit, top, chrome, base_r=0.28, R=None):
    """Vertical pole from floor to just under `top`, with a tripod."""
    x, y, z = top
    h = max(z - 0.03, 0.1)
    cyl(0.011, h, (x, y, h / 2), (0, 0, 0), chrome, 12)
    a0 = R.random() * 6.28
    for i in range(3):
        a = a0 + i * 2.094
        dx, dy = base_r * math.cos(a), base_r * math.sin(a)
        L = math.hypot(base_r, 0.25)
        ang = math.atan2(base_r, 0.25)
        cyl(0.008, L, (x + dx / 2, y + dy / 2, 0.125), (0, ang, a), chrome, 8)

# ---------------------------------------------------------------- scene
def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)

ROOM = {}  # wall bounds of the current room

def inside_room(target, loc, margin=0.25):
    """Pull `loc` towards `target` until it is inside the walls (cameras and
    lights placed outside the room otherwise see / light only a wall)."""
    T, L = Vector(target), Vector(loc)
    t = 1.0
    for ax, lo, hi in ((0, ROOM["xmin"], ROOM["xmax"]), (1, ROOM["ymin"], ROOM["ymax"])):
        lo, hi = lo + margin, hi - margin
        d = L[ax] - T[ax]
        if L[ax] > hi and d > 0: t = min(t, (hi - T[ax]) / d)
        if L[ax] < lo and d < 0: t = min(t, (lo - T[ax]) / d)
    t = max(t, 0.0)
    P = T + (L - T) * t
    P.z = L.z
    return P

def room(R):
    floor_c = R.choice([hsv(R.uniform(0.05, 0.1), 0.6, R.uniform(0.2, 0.55)),  # wood
                        hsv(R.random(), R.uniform(0, 0.3), R.uniform(0.05, 0.4)),  # carpet / concrete
                        (0.02, 0.02, 0.02)])                                       # black stage
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, 0))
    bpy.context.active_object.data.materials.append(mat("floor", floor_c, 0, R.uniform(0.3, 0.9), noise=R.uniform(2, 40)))
    if R.random() < 0.6:  # rug under kit
        bpy.ops.mesh.primitive_plane_add(size=1, location=(R.uniform(-.2, .2), R.uniform(0.2, 0.5), 0.003))
        o = bpy.context.active_object; o.scale = (R.uniform(1.6, 2.4), R.uniform(1.5, 2.2), 1)
        o.data.materials.append(mat("rug", hsv(R.random(), R.uniform(0.2, 0.8), R.uniform(0.1, 0.5)), 0, 0.9, noise=R.uniform(20, 80)))
    wall_c = hsv(R.random(), R.uniform(0, 0.5), R.uniform(0.05, 0.85))
    wm = mat("wall", wall_c, 0, 0.8, noise=R.choice([None, R.uniform(1, 6)]))
    D = R.uniform(2.0, 4.0)
    ROOM.update(xmin=-D, xmax=D, ymin=-D * 0.6, ymax=D * 1.2)
    for loc, rot in [((0, -D * 0.6, 2), (math.pi / 2, 0, 0)), ((0, D * 1.2, 2), (math.pi / 2, 0, 0)),
                     ((-D, 0, 2), (math.pi / 2, 0, math.pi / 2)), ((D, 0, 2), (math.pi / 2, 0, math.pi / 2))]:
        bpy.ops.mesh.primitive_plane_add(size=12, location=loc, rotation=rot)
        bpy.context.active_object.data.materials.append(wm)
    for _ in range(R.randint(0, 4)):  # distractors: amps, cases, boxes
        s = (R.uniform(.25, .7), R.uniform(.2, .5), R.uniform(.25, .9))
        ang = R.uniform(0, 6.28); d = R.uniform(1.1, 1.8)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(d * math.cos(ang), 0.4 + d * math.sin(ang), s[2] / 2), rotation=(0, 0, R.uniform(0, 3)))
        o = bpy.context.active_object; o.scale = s
        o.data.materials.append(mat("box", hsv(R.random(), R.uniform(0, .6), R.uniform(.02, .6)), 0, R.uniform(.3, .9)))

def build_kit(R, lefty):
    kit = Kit()
    sx = -1 if lefty else 1   # mirror x for left-handed layouts
    shell, head = rand_shell(R), rand_head(R)
    chrome = mat("chrome", (0.8, 0.8, 0.82), 1, 0.12) if R.random() < 0.8 else mat("blackhw", (0.03, 0.03, 0.03), 0.8, 0.3)
    J = lambda s=0.05: R.uniform(-s, s)

    # kick: axis along +y (towards audience)
    kr = R.choice([18, 20, 22, 22, 24]) * IN / 2; kd = R.uniform(14, 18) * IN
    ky = 0.45 + kd / 2 + J(0.03)
    fh = rand_head(R) if R.random() < 0.5 else mat("reso", hsv(R.random(), R.uniform(0, 1), R.uniform(0.02, 0.9)), 0, 0.5)
    kick = drum(kit, "kick_drum", "kick", (J(0.02), ky, kr + 0.03), (math.pi / 2, 0, 0), kr, kd, shell, head, chrome, R)
    kit.tag(cyl(kr * 0.8, 0.004, (0, ky + kd / 2 + 0.005, kr + 0.03), (math.pi / 2, 0, 0), fh, 48), kick)  # front logo head
    if R.random() < 0.5:  # port hole
        kit.tag(cyl(0.05, 0.006, (sx * kr * 0.45, ky + kd / 2 + 0.007, kr * 0.75), (math.pi / 2, 0, 0), mat("hole", (0.01, 0.01, 0.01), 0, 0.9), 32), kick)
    for s in (-1, 1):  # spurs
        cyl(0.008, 0.35, (s * (kr + 0.05), ky + 0.1, 0.12), (0.3, s * 0.6, 0), chrome, 8)
    kit.pedal = (0, ky - kd / 2 - 0.12, 0.02)

    # snare
    sr = R.choice([13, 14, 14, 14]) * IN / 2; sd = R.uniform(5, 7) * IN
    sz = R.uniform(0.6, 0.72)
    sc = (sx * (-0.3 + J(0.05)), 0.28 + J(0.05), sz)
    srot = (R.uniform(-0.15, 0.05), sx * R.uniform(-0.15, 0.12), 0)
    snare_shell = shell if R.random() < 0.5 else (mat("brass", (0.75, 0.6, 0.35), 1, 0.2) if R.random() < 0.5 else mat("steel", (0.8, 0.8, 0.8), 1, 0.15))
    drum(kit, "snare_drum", "snare", sc, srot, sr, sd, snare_shell, head, chrome, R)
    stand(kit, (sc[0], sc[1], sz - sd / 2), chrome, 0.22, R)

    # rack toms on kick mount
    ntom = R.choice([1, 2, 2, 2])
    sizes = sorted(R.sample([8, 10, 12, 13], ntom)) if ntom == 2 else [R.choice([12, 12, 13])]
    xs = [-0.12, 0.12] if ntom == 2 else [0.0]
    for i, (sz_, x) in enumerate(zip(sizes, xs)):
        r = sz_ * IN / 2; d = R.uniform(7, 10) * IN
        c = (sx * (x * (1 + J(0.3)) - 0.02), ky - 0.05 + J(0.04), 2 * kr + 0.03 + d / 2 + R.uniform(0.07, 0.15))
        rot = (R.uniform(0.25, 0.55), sx * (0.15 if x < 0 else -0.15) * R.uniform(0, 1.5), 0)
        drum(kit, "rack_tom", f"rack_tom_{i+1}", c, rot, r, d, shell, head, chrome, R)
        cyl(0.012, 0.12, (c[0] * 0.6, c[1] + 0.05, 2 * kr + 0.06), (0, 0, 0), chrome, 8)

    # floor toms
    nft = R.choice([1, 1, 1, 2])
    for i in range(nft):
        r = (R.choice([14, 16, 16]) if i == 0 else 16) * IN / 2; d = R.uniform(13, 16) * IN
        h = R.uniform(0.5, 0.62)
        c = (sx * (0.45 + 0.35 * i + J(0.06)), 0.32 + 0.2 * i + J(0.05), h - d / 2)
        drum(kit, "floor_tom", f"floor_tom_{i+1}", c, (R.uniform(-0.1, 0.05), sx * R.uniform(-0.12, 0.02), 0), r, d, shell, head, chrome, R)
        for k in range(3):
            a = 2.4 + k * 2.094
            cyl(0.008, h - d * 0.3, (c[0] + (r + 0.03) * math.cos(a), c[1] + (r + 0.03) * math.sin(a), (h - d * 0.3) / 2), (0, 0, 0), chrome, 8)

    bronze = rand_bronze(R)
    # hi-hat (top + bottom as one instance)
    hr = R.choice([13, 14, 14, 15]) * IN / 2
    hz = R.uniform(0.82, 1.0)
    hc = (sx * (-0.62 + J(0.06)), 0.32 + J(0.08), hz)
    open_gap = R.choice([0.004, 0.004, R.uniform(0.015, 0.05)])
    iid = kit.new_instance("hi_hat", "hi_hat", hc, (0, 0, 0), hr)
    kit.tag(cyl(hr, 0.012, hc, (0, 0, 0), bronze, 72, r2=0.05), iid)
    kit.tag(cyl(hr, 0.012, (hc[0], hc[1], hc[2] - open_gap), (math.pi, 0, 0), bronze, 72, r2=0.05), iid)
    kit.instances[iid]["open_gap_m"] = open_gap
    stand(kit, (hc[0], hc[1], hc[2] - open_gap - 0.01), chrome, 0.25, R)

    # ride
    rr = R.choice([20, 21, 22, 22]) * IN / 2
    rc = (sx * (0.65 + J(0.1)), 0.6 + J(0.1), R.uniform(0.95, 1.2))
    rrot = (R.uniform(-0.05, 0.25), sx * R.uniform(-0.35, -0.05), 0)
    cymbal(kit, "ride_cymbal", "ride", rc, rrot, rr, bronze, R, 0.07)
    stand(kit, (rc[0], rc[1], rc[2] - 0.02), chrome, 0.3, R)

    # crashes
    ncr = R.choice([1, 1, 2])
    for i in range(ncr):
        cr = R.choice([16, 17, 18, 19]) * IN / 2
        cc = (sx * ((-0.45 if i == 0 else 0.25) + J(0.1)), 0.72 + J(0.12), R.uniform(1.2, 1.5))
        crot = (R.uniform(0.05, 0.45), sx * (0.2 if i == 0 else -0.2) * R.uniform(0, 1.5), 0)
        cymbal(kit, "crash_cymbal", f"crash_{i+1}", cc, crot, cr, bronze, R, 0.05)
        stand(kit, (cc[0], cc[1], cc[2] - 0.02), chrome, 0.28, R)

    # throne
    tx, ty, tz = J(0.05), -0.15 + J(0.05), R.uniform(0.48, 0.58)
    cyl(0.18, 0.08, (tx, ty, tz), (0, 0, 0), mat("seat", (0.02, 0.02, 0.02), 0, 0.6), 32)
    cyl(0.02, 0.5, (0, -0.15, 0.25), (0, 0, 0), chrome, 12)

    # drummer skeleton anchors (body itself is built per view, see place_drummer)
    lean = R.uniform(0.03, 0.12)
    kit.hip = Vector((tx, ty, tz + 0.1))
    kit.neck = kit.hip + Vector((0, lean, R.uniform(0.5, 0.56)))
    sw = R.uniform(0.17, 0.21)
    kit.shoulder = {"left": kit.neck + Vector((-sw, -0.02, -0.03)), "right": kit.neck + Vector((sw, -0.02, -0.03))}
    kit.hip_joint = {"left": kit.hip + Vector((-0.1, 0.05, 0)), "right": kit.hip + Vector((0.1, 0.05, 0))}
    kit.hh_pedal = (hc[0] + sx * 0.08, hc[1] - 0.22, 0.03)
    kit.hh_side = "right" if hc[0] > 0 else "left"
    kit.arm = (R.uniform(0.28, 0.32), R.uniform(0.27, 0.31))   # upper arm, forearm-to-grip
    kit.leg = (R.uniform(0.42, 0.47), R.uniform(0.44, 0.49))   # thigh, shin
    # Separate pedal assemblies from drum and cymbal masks.
    rubber = mat("tread", (0.025, 0.025, 0.03), 0, 0.7)
    for cat, anchor in [("kick_pedal", (0, ky-kd/2, 0)), ("hi_hat_pedal", (hc[0], hc[1], 0))]:
        top = Vector(anchor) + Vector((0, -0.025, 0.07))
        heel = Vector(kit.pedal if cat == "kick_pedal" else kit.hh_pedal)
        heel.y -= 0.16 if cat == "kick_pedal" else 0.065
        heel.z = 0.018
        axis = top - heel
        mid = (heel + top) / 2
        rot = axis.to_track_quat("Y", "Z").to_euler()
        pid = kit.new_instance(cat, cat, mid, rot, 0.052)
        for width, length, z, material in [(0.105, axis.length, 0, chrome), (0.078, axis.length*.85, 0.009, rubber)]:
            bpy.ops.mesh.primitive_cube_add(size=1, location=mid+Vector((0,0,z)), rotation=rot)
            board = bpy.context.object
            board.dimensions = (width, length, 0.012)
            board.data.materials.append(material)
            kit.tag(board, pid)
        kit.tag(segment(top, Vector(anchor)+Vector((0,0,0.02)), 0.009, chrome), pid)
        if cat == "kick_pedal":
            pivot = top + Vector((0,-0.04,0.065))
            tip = Vector((0, ky-kd/2-0.095, kr+0.03))
            kit.tag(segment(top,pivot,0.018,chrome),pid)
            kit.tag(segment(pivot,tip,0.005,chrome),pid)
            kit.tag(ball(tip,0.026,head),pid)
    return kit

# ---------------------------------------------------------------- sticks
LEFT_TARGETS = ["snare_drum", "hi_hat", "crash_cymbal", "rack_tom"]
RIGHT_TARGETS = ["hi_hat", "ride_cymbal", "snare_drum", "rack_tom", "floor_tom", "crash_cymbal"]

def strike_point(inst, R):
    c, n = Vector(inst["centre"]), Vector(inst["normal"]).normalized()
    rot = Euler(inst["rot"]).to_matrix()
    r = inst["radius"]
    cat = inst["category"]
    if cat in ("crash_cymbal",): rad = R.uniform(0.75, 0.95) * r
    elif cat == "ride_cymbal": rad = R.choice([R.uniform(0.4, 0.75), 0.05]) * r
    elif cat == "hi_hat": rad = R.uniform(0.5, 0.95) * r
    else: rad = R.uniform(0, 0.55) * r
    a = R.uniform(0, 6.28)
    p = c + rot @ Vector((rad * math.cos(a), rad * math.sin(a), 0))
    # drum top head sits half a depth above centre along the normal
    if cat in ("snare_drum", "rack_tom", "floor_tom"):
        p = p + n * inst.get("half_depth", 0.0)
    return p + n * 0.01

def place_sticks(kit, R, lefty, wood):
    L = 0.406
    out = []
    by_cat = {}
    for iid, inst in kit.instances.items():
        by_cat.setdefault(inst["category"], []).append(iid)
    # Hand labels are the drummer's physical hands (drummer faces +y, so right = +x).
    # On a mirrored (left-handed) kit the lead hand - the one riding hi-hat/ride -
    # is the left hand, so the target lists swap instead of the hand positions.
    lead = "left" if lefty else "right"
    for hand in ("left", "right"):
        targets = RIGHT_TARGETS if hand == lead else LEFT_TARGETS
        side = (-1 if hand == "left" else 1)
        for _ in range(300):
            cat = R.choice([t for t in targets if t in by_cat])
            iid = R.choice(by_cat[cat])
            P = strike_point(kit.instances[iid], R)
            striking = R.random() < 0.55
            if not striking:   # stick raised in mid-stroke
                P = P + Vector((0, 0, R.uniform(0.08, 0.4))) + Vector((R.uniform(-.05, .05), R.uniform(-.08, .02), 0))
            H = Vector((side * R.uniform(0.12, 0.3), R.uniform(-0.05, 0.15), R.uniform(0.65, 0.95)))
            d = (H - P)
            if d.length < 0.15: continue
            butt = P + d.normalized() * L
            grip = butt + (P - butt).normalized() * GRIP
            reach = (grip - kit.shoulder[hand]).length
            if -0.35 < butt.y < 0.3 and 0.45 < butt.z < 1.35 and 0.25 < reach < sum(kit.arm) - 0.01:
                break
        tip = P
        axis = (tip - butt).normalized()
        mid = (tip + butt) / 2
        rot = axis.to_track_quat("Z", "Y").to_euler()
        sid = kit.new_instance("drumstick", f"stick_{hand}", tuple(mid), tuple(rot), 0.007)
        kit.tag(cyl(0.0072, L - 0.012, tuple(mid - axis * 0.006), tuple(rot), wood, 16, r2=0.0045), sid)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.006, location=tuple(tip - axis * 0.004), segments=12, ring_count=8)
        o = bpy.context.active_object; o.data.materials.append(wood); kit.tag(o, sid)
        kit.instances[sid].update(hand=hand, lead_hand=(hand == lead), tip=list(tip), butt=list(butt),
                                  grip=list(butt + axis * GRIP),
                                  striking=kit.instances[iid]["name"] if striking else None,
                                  aiming_at=kit.instances[iid]["name"])
        out.append(sid)
    return out

# ---------------------------------------------------------------- drummer
GRIP = 0.09  # fulcrum distance from the butt end of the stick

def ik_joint(a, c, l1, l2, pole):
    """Middle joint (elbow / knee) of a two-bone chain a->c, bent towards `pole`."""
    d = c - a
    L = min(max(d.length, 1e-3), l1 + l2 - 1e-4)
    u = d.normalized()
    cos_a = max(-1.0, min(1.0, (l1 * l1 + L * L - l2 * l2) / (2 * l1 * L)))
    p = pole - u * pole.dot(u)
    p = p.normalized() if p.length > 1e-6 else Vector((0, 0, -1))
    return a + u * (l1 * cos_a) + p * (l1 * math.sqrt(1 - cos_a * cos_a))

def segment(a, b, r, m, r2=None, verts=20):
    a, b = Vector(a), Vector(b)
    ax = b - a
    if ax.length < 1e-4: return None
    rot = ax.normalized().to_track_quat("Z", "Y").to_euler()
    return cyl(r, ax.length, tuple((a + b) / 2), tuple(rot), m, verts, r2=r2)

def ball(c, r, m):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=tuple(c), segments=20, ring_count=12)
    o = bpy.context.active_object; o.data.materials.append(m); bpy.ops.object.shade_smooth()
    return o

def place_drummer(kit, R, stick_ids, pov):
    """Mannequin drummer: torso, head (omitted for head-mounted POV), arms solved
    to the stick grips, legs solved to the kick and hi-hat pedals. One instance,
    category 'drummer', so it occludes the kit in the masks like a real player."""
    skin = mat("skin", hsv(R.uniform(0.03, 0.09), R.uniform(0.25, 0.6), R.uniform(0.12, 0.85)), 0, 0.55)
    top = mat("shirt", hsv(R.random(), R.uniform(0, 0.8), R.uniform(0.03, 0.85)), 0, R.uniform(0.6, 0.95))
    legs = mat("pants", hsv(R.choice([0.6, 0.62, R.random()]), R.uniform(0, 0.6), R.uniform(0.02, 0.5)), 0, 0.85)
    shoes = mat("shoes", (0.02, 0.02, 0.02), 0, 0.5)
    short_sleeves = R.random() < 0.55
    did = kit.new_instance("drummer", "drummer", tuple(kit.hip), (0, 0, 0), 0.35)
    T = lambda o: o is not None and kit.tag(o, did)

    # torso and head
    T(segment(kit.hip, kit.neck, R.uniform(0.15, 0.19), top, r2=R.uniform(0.17, 0.21)))
    T(ball(kit.hip, 0.16, legs))
    T(segment(kit.neck, kit.neck + Vector((0, 0.02, 0.09)), 0.05, skin))
    if not pov:
        T(ball(kit.neck + Vector((0, 0.03, 0.17)), R.uniform(0.095, 0.11), skin))
    sticks = {kit.instances[s]["hand"]: kit.instances[s] for s in stick_ids}
    l1, l2 = kit.arm
    for hand, sh in kit.shoulder.items():
        side = -1 if hand == "left" else 1
        if hand in sticks:
            grip = Vector(sticks[hand]["grip"])
        else:  # resting hand on the thigh
            grip = kit.hip_joint[hand] + Vector((0, 0.3, 0.12))
        elbow = ik_joint(sh, grip, l1, l2, Vector((side * 0.8, -0.4, -1)))
        T(ball(sh, 0.06, top))
        T(segment(sh, elbow, 0.05, top, r2=0.045))
        T(segment(elbow, grip, 0.04, skin if short_sleeves else top, r2=0.032))
        T(ball(grip, 0.042, skin))
    # legs: one foot on the kick pedal, the other on the hi-hat pedal
    t1, t2 = kit.leg
    for side_name, hj in kit.hip_joint.items():
        foot = Vector(kit.hh_pedal) if side_name == kit.hh_side else Vector(kit.pedal)
        foot = foot + Vector((0, 0, 0.06))
        knee = ik_joint(hj, foot, t1, t2, Vector((0, 1, 0.6)))
        T(segment(hj, knee, 0.075, legs, r2=0.06))
        T(segment(knee, foot, 0.055, legs, r2=0.045))
        T(segment(foot - Vector((0, 0.04, 0)), foot + Vector((0, 0.2, -0.03)), 0.045, shoes))
    return did

def remove_sticks(kit, sids):
    for o, iid in list(kit.parts):
        if iid in sids:
            bpy.data.objects.remove(o, do_unlink=True)
            kit.parts.remove((o, iid))
    for s in sids: kit.instances.pop(s)

# ---------------------------------------------------------------- camera / lights
CAM_PRESETS = [  # name, weight, azimuth range (deg, 90 = audience front), distance, height
    ("audience_front", 3, (70, 110), (2.2, 4.0), (0.9, 1.8)),
    ("three_quarter",  3, (20, 70), (1.8, 3.5), (0.9, 2.0)),
    ("three_quarter",  0, (110, 160), (1.8, 3.5), (0.9, 2.0)),
    ("side",           2, (-20, 20), (1.6, 3.0), (0.8, 1.6)),
    ("drummer_pov",    2, (-100, -80), (0.15, 0.4), (1.35, 1.65)),
    ("behind_high",    1, (-140, -40), (1.0, 2.0), (1.8, 2.6)),
    ("overhead",       1, (0, 360), (0.1, 0.5), (2.4, 3.0)),
    ("low_kick",       1, (75, 105), (1.0, 1.8), (0.25, 0.5)),
    ("pedals",         3, (215, 325), (1.05, 1.4), (0.14, 0.38)),
]

def set_camera(R, kit):
    w = [p[1] for p in CAM_PRESETS]
    name, _, az, dist, ht = R.choices(CAM_PRESETS, weights=w)[0]
    if name == "three_quarter" and R.random() < 0.5:
        az = (110, 160)
    if name == "side" and R.random() < 0.5:
        az = (160, 200)
    a = math.radians(R.uniform(*az)); d = R.uniform(*dist); h = R.uniform(*ht)
    target = Vector((R.uniform(-.15, .15), 0.45 + R.uniform(-.15, .15), R.uniform(0.6, 0.9)))
    loc = Vector((d * math.cos(a), 0.45 + d * math.sin(a) if name != "drummer_pov" else -0.15 - d, h))
    if name == "drummer_pov":  # head-mounted camera at the drummer's eyes
        eye = kit.neck + Vector((R.uniform(-0.03, 0.03), 0.1, R.uniform(0.15, 0.2)))
        loc = eye; target = Vector((R.uniform(-.1, .1), R.uniform(0.6, 0.9), R.uniform(0.4, 0.7)))
    if name == "pedals":
        target = (Vector(kit.pedal) + Vector(kit.hh_pedal)) / 2
        target.z = 0.14
        loc = Vector((target.x + d * math.cos(a), target.y + d * math.sin(a), h))
    loc = inside_room(target, loc)
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = R.uniform(16, 22) if name in ("drummer_pov", "overhead") else R.uniform(18, 45)
    if name == "pedals":
        cam_data.lens = R.uniform(20, 28)
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = loc
    q = (target - loc).to_track_quat("-Z", "Y")
    cam.rotation_euler = q.to_euler()
    cam.rotation_euler.rotate_axis("Z", math.radians(R.gauss(0, 3)))  # handheld roll
    bpy.context.scene.camera = cam
    return cam, name

def set_lights(R):
    lights = []
    world = bpy.data.worlds.new("w"); bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*hsv(R.random(), R.uniform(0, .3), 1), 1)
    bg.inputs["Strength"].default_value = R.uniform(0.05, 0.6)
    for i in range(R.randint(1, 3)):
        ld = bpy.data.lights.new(f"l{i}", R.choice(["AREA", "AREA", "SPOT", "POINT"]))
        temp = R.random()
        ld.color = hsv(R.choice([0.08, 0.6, R.random()]), R.uniform(0, 0.6) if temp < 0.7 else R.uniform(.6, 1), 1)
        ld.energy = R.uniform(150, 900)
        if ld.type == "AREA": ld.size = R.uniform(0.5, 2.5)
        if ld.type == "SPOT": ld.spot_size = R.uniform(0.6, 1.4); ld.energy *= 2
        o = bpy.data.objects.new(f"l{i}", ld); bpy.context.scene.collection.objects.link(o)
        a = R.uniform(0, 6.28); d = R.uniform(1.2, 3)
        o.location = inside_room((0, 0.45, 0.8), (d * math.cos(a), 0.45 + d * math.sin(a), R.uniform(1.8, 3.2)))
        o.rotation_euler = (Vector((0, 0.45, 0.8)) - o.location).to_track_quat("-Z", "Y").to_euler()
        lights.append(o)
    return lights

# ---------------------------------------------------------------- render
def setup_render(res=(640, 360), samples=20):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2; sc.cycles.glossy_bounces = 2; sc.cycles.transparent_max_bounces = 2
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.view_layers[0].use_pass_object_index = True
    sc.view_settings.view_transform = "AgX"

def project(cam, p):
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene
    co = world_to_camera_view(sc, cam, Vector(p))
    W, H = sc.render.resolution_x, sc.render.resolution_y
    return co.x * W, (1 - co.y) * H, co.z

def visible(cam, p, own_ids):
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    o = cam.matrix_world.translation
    d = Vector(p) - o
    hit, loc, nrm, idx, obj, _ = sc.ray_cast(dg, o, d.normalized(), distance=d.length - 0.012)
    return (not hit) or (obj.pass_index in own_ids)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--kits", type=int, default=1)
    ap.add_argument("--views", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--samples", type=int, default=20)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    os.makedirs(f"{a.out}/img", exist_ok=True); os.makedirs(f"{a.out}/raw", exist_ok=True)
    for k in range(a.start, a.start + a.kits):
        R = random.Random(a.seed * 100003 + k)
        clear(); setup_render(samples=a.samples)
        lefty = R.random() < 0.15
        room(R)
        kit = build_kit(R, lefty)
        # store half depths for strike points on drum heads
        for o, iid in kit.parts:
            pass
        for iid, inst in kit.instances.items():
            objs = [o for o, i in kit.parts if i == iid]
            inst["half_depth"] = objs[0].dimensions.z / 2 if inst["category"] in ("snare_drum", "rack_tom", "floor_tom") else 0
        wood = mat("stick", (R.uniform(.6, .85), R.uniform(.45, .62), R.uniform(.25, .4)), 0, 0.45) if R.random() < 0.85 else mat("stick", (0.03, 0.03, 0.03), 0, 0.4)
        for v in range(a.views):
            id_ = f"k{k:05d}_v{v}"
            if os.path.exists(f"{a.out}/raw/{id_}.json"): continue
            Rv = random.Random(a.seed * 100003 + k * 101 + v)
            with_drummer = Rv.random() < 0.9   # real footage nearly always has a player
            sids = place_sticks(kit, Rv, lefty, wood) if with_drummer else []
            cam, cname = set_camera(Rv, kit)
            if with_drummer:
                sids.append(place_drummer(kit, Rv, sids, pov=(cname == "drummer_pov")))
            lights = set_lights(Rv)
            sc = bpy.context.scene
            sc.render.image_settings.media_type = "IMAGE"
            sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 92
            bpy.ops.render.render()
            img = bpy.data.images["Render Result"]
            img.save_render(f"{a.out}/img/{id_}.jpg")
            sc.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
            sc.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
            sc.render.image_settings.color_depth = "16"
            img.save_render(f"{a.out}/raw/{id_}.exr")
            meta = dict(id=id_, kit=k, view=v, camera=cname, left_handed_layout=lefty, seed=a.seed,
                        cam_location=list(cam.location), room=dict(ROOM),
                        width=sc.render.resolution_x, height=sc.render.resolution_y, instances={})
            for iid, inst in kit.instances.items():
                rec = {kk: vv for kk, vv in inst.items() if kk not in ("rot", "half_depth")}
                if inst["category"] == "drumstick":
                    kps = []
                    for key in ("butt", "tip"):
                        x, y, z = project(cam, inst[key])
                        inside = z > 0 and 0 <= x < meta["width"] and 0 <= y < meta["height"]
                        vis = 0 if not inside else (2 if visible(cam, inst[key], {iid}) else 1)
                        kps += [round(x, 2), round(y, 2), vis]
                    rec["keypoints"] = kps
                meta["instances"][str(iid)] = rec
            json.dump(meta, open(f"{a.out}/raw/{id_}.json", "w"))
            # tidy per-view objects
            bpy.data.objects.remove(cam, do_unlink=True)
            for l in lights: bpy.data.objects.remove(l, do_unlink=True)
            if sids: remove_sticks(kit, sids)
            print("done", id_, cname, flush=True)

if __name__ == "__main__":
    main()
