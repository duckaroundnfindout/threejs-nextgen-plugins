"""
Midnight Meet set-dressing props -> apps/demo/public/props/props.glb

Run inside Blender (shared session safe: works only in Scene `props_work`, every datablock `prop_*`):

    import sys; sys.path.insert(0, '<repo>/tools/blender/props')
    import importlib, proplib, make_props; importlib.reload(proplib); importlib.reload(make_props)
    make_props.build_all()

All props are authored in three.js space (+Y up, metres). Unique pieces (canopy, shop) are authored in
world coordinates of the showcase scene; repeated props sit on the origin with their front facing +Z.
Material names (minus the `prop_` prefix) are the contract with apps/demo/src/showcase/props.ts:
Patina surface kinds (`concrete kerb brick plaster pavers tiles planks paintedMetal corrugated`),
hero kinds (`chrome brushed rubber glass trim`), plain paints, `emit_*` light sources and `face_*`
UV-mapped quads that receive canvas textures (vending fronts, price board, menus, pump heads).
"""
import math
import os
import random

from proplib import Builder, material, clear_props, export, tri_count

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'apps', 'demo', 'public', 'props', 'props.glb'))
PI = math.pi


def catmull(pts, n=6):
    """Catmull-Rom through pts, n samples per span."""
    out = []
    P = [pts[0]] + list(pts) + [pts[-1]]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * ((2 * p1[j]) + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2
                                    + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(3)))
    out.append(tuple(pts[-1]))
    return out


def materials():
    M = material
    # Patina surface kinds
    M('concrete', '#8a8a86', 0.85); M('kerb', '#a8a6a0', 0.8); M('brick', '#5a3a30', 0.9)
    M('plaster', '#cfcbc2', 0.9); M('pavers', '#77746e', 0.85); M('tiles', '#b9b6ae', 0.3)
    M('planks', '#8a6a48', 0.85); M('paintedMetal', '#e6e7e9', 0.4, 0.2); M('corrugated', '#7b8187', 0.5, 0.6)
    # hero kinds
    M('chrome', '#dcdcdc', 0.08, 1.0); M('brushed', '#a3a7ab', 0.3, 1.0); M('rubber', '#0c0c0d', 0.8)
    M('trim', '#121315', 0.5); M('glass', '#9fb4c4', 0.04)
    # plain paints / metals
    M('soffit', '#8e9297', 0.5, 0.2); M('roofDark', '#2a2b2e', 0.7, 0.3)
    M('brandRed', '#c0162a', 0.38, 0.25); M('signDark', '#1c1d21', 0.5, 0.5)
    M('galv', '#7b8086', 0.5, 0.85); M('darkMetal', '#1a1b1e', 0.45, 0.8)
    M('paintYellow', '#d9a514', 0.5); M('paintGreen', '#1f4a35', 0.55, 0.3); M('plasticGrey', '#3b3e42', 0.6)
    M('plasticGreen', '#235a32', 0.55); M('plasticBlue', '#1c58a8', 0.4)
    M('coneOrange', '#ff5410', 0.55); M('reflective', '#eeeeee', 0.25)
    M('woodPole', '#4a3b2c', 0.9); M('bark', '#2e241d', 0.95); M('foliage', '#2a4a26', 0.8); M('foliage2', '#3a5a2a', 0.8)
    M('insulator', '#c9d3cf', 0.2); M('cream', '#e6dcc4', 0.5, 0.1); M('gasBottle', '#cfd4d8', 0.4, 0.4)
    M('vendBody', '#b8121c', 0.35, 0.3); M('iceBody', '#eef1f4', 0.35, 0.1); M('nozzleGreen', '#1d9a4a', 0.4)
    M('nozzleBlack', '#151515', 0.4); M('nozzleYellow', '#e0b21a', 0.4); M('extinguisher', '#c4121c', 0.3, 0.1)
    # light sources (JS swaps these for tuned emissive materials)
    M('emit_downlight', '#000000', 0.5, 0, '#fff1dc', 8); M('emit_screen', '#000000', 0.2, 0, '#4fd0ff', 3)
    M('emit_price', '#000000', 0.2, 0, '#ff3b2a', 4); M('emit_lamp', '#000000', 0.5, 0, '#ffc27a', 12)
    M('emit_lightbar', '#000000', 0.5, 0, '#d8e6ff', 14); M('emit_cyan', '#000000', 0.5, 0, '#18e0ff', 8)
    M('emit_magenta', '#000000', 0.5, 0, '#ff2a9a', 8); M('emit_warm', '#000000', 0.5, 0, '#ffe2b0', 8)
    M('emit_exit', '#000000', 0.5, 0, '#30ff70', 4); M('emit_streetlamp', '#000000', 0.5, 0, '#ffd9a8', 12)
    # UV-mapped faces for canvas textures
    for f in ('face_vending', 'face_ice', 'face_menu', 'face_price', 'face_pumphead', 'face_poster'):
        M(f, '#ffffff', 0.4)


# ------------------------------------------------------------------------------- forecourt
def pump(b):
    """Twin-sided dispenser at the builder origin, faces +-Z, ~2.25 m tall."""
    b.box((1.02, 0.12, 0.62), (0, 0.06, 0), 'darkMetal', bevel=0.02)
    b.box((0.86, 1.62, 0.5), (0, 0.93, 0), 'paintedMetal', bevel=0.03, seg=2)
    for s in (-1, 1):
        b.box((0.07, 1.86, 0.54), (s * 0.45, 0.99, 0), 'brandRed', bevel=0.02)
    # head lightbox + cap
    b.box((0.98, 0.5, 0.42), (0, 2.08, 0), 'paintedMetal', bevel=0.03, seg=2)
    b.box((1.0, 0.08, 0.44), (0, 2.37, 0), 'brandRed', bevel=0.02)
    for s in (-1, 1):
        b.panel(0.86, 0.36, (0, 2.08, s * 0.212), 'face_pumphead', rot=(0, 0 if s > 0 else PI, 0))
        with b.at((0, 0, s * 0.25), rot=(0, 0 if s > 0 else PI, 0)):
            # screen + bezel, keypad, card slot, price LEDs
            b.box((0.5, 0.36, 0.04), (0.08, 1.48, 0.0), 'darkMetal', bevel=0.01)
            b.box((0.4, 0.26, 0.01), (0.08, 1.49, 0.022), 'emit_screen')
            b.box((0.2, 0.12, 0.03), (-0.27, 1.43, 0.0), 'brushed', bevel=0.005)
            for r in range(3):
                for c in range(3):
                    b.box((0.04, 0.025, 0.01), (-0.33 + c * 0.06, 1.39 + r * 0.035, 0.018), 'trim')
            b.box((0.12, 0.03, 0.03), (-0.27, 1.56, 0.0), 'trim')
            for r in range(2):
                b.box((0.3, 0.05, 0.012), (0.08, 1.72 + r * 0.07, 0.006), 'emit_price')
            # nozzle bay
            b.box((0.74, 0.52, 0.04), (0, 0.98, -0.01), 'trim')
            for k, (x, col) in enumerate(((-0.24, 'nozzleGreen'), (0.0, 'nozzleBlack'), (0.24, 'nozzleYellow'))):
                b.box((0.13, 0.16, 0.1), (x, 1.04, 0.04), 'trim', bevel=0.01)
                # nozzle: spout into the holster, handle hanging forward, trigger guard
                b.cyl(0.013, 0.2, (x, 1.1, 0.06), 'brushed', seg=8, rot=(0.5, 0, 0))
                b.box((0.05, 0.19, 0.06), (x, 1.02, 0.14), col, rot=(0.25, 0, 0), bevel=0.012)
                b.tube([(x, 0.93, 0.12), (x, 0.9, 0.2), (x, 1.0, 0.2)], 0.008, 'trim', seg=5, cap=False)
                # hose: from the side of the body, sagging down, back up to the nozzle butt
                sx = x * 1.6
                pts = catmull([(sx, 1.85, 0.0), (sx * 1.2 + 0.02, 1.6, 0.08), (sx * 1.15, 1.0, 0.3), (sx, 0.42 + 0.05 * k, 0.36),
                               (x, 0.62, 0.3), (x, 0.92, 0.17)], 5)
                b.tube(pts, 0.016, 'rubber', seg=6, cap=False)
            # lower door panel seams
            b.box((0.78, 0.012, 0.01), (0, 0.6, 0.005), 'trim')
            b.box((0.012, 0.42, 0.01), (0, 0.38, 0.005), 'trim')


def island(b):
    """Concrete pump island (long axis Z) with two pumps facing +-X, crash guards, bin, squeegee."""
    L, W = 5.2, 1.4
    pts = []
    for i in range(9):
        a = -PI / 2 + PI * i / 8
        pts.append((W / 2 * math.cos(a) + 0, (L / 2 - W / 2) + W / 2 * math.sin(a)))
    for i in range(9):
        a = PI / 2 + PI * i / 8
        pts.append((W / 2 * math.cos(a), -(L / 2 - W / 2) + W / 2 * math.sin(a)))
    with b.at((0, 0.11, 0), rot=(-PI / 2, 0, 0)):
        b.prism([(x, -z) for x, z in pts], 0.22, (0, 0, 0), 'concrete')
    with b.at((0, 0.005, 0), rot=(-PI / 2, 0, 0), scale=(1.04, 1.02, 1)):
        b.prism([(x, -z) for x, z in pts], 0.012, (0, 0, 0), 'paintYellow')
    for z in (-1.15, 1.15):
        with b.at((0, 0.22, z), rot=(0, PI / 2, 0)):
            pump(b)
    # crash guards: galvanised hoops at both ends, painted yellow
    for s in (-1, 1):
        z = s * 2.2
        b.tube(catmull([(-0.45, 0.22, z), (-0.42, 0.95, z), (0, 1.08, z + s * 0.02), (0.42, 0.95, z), (0.45, 0.22, z)], 5), 0.045, 'paintYellow', seg=10)
    # bin + squeegee bucket + towel dispenser post
    b.cyl(0.2, 0.75, (0, 0.22, 0), 'galv', seg=16, base=True)
    b.cyl(0.21, 0.06, (0, 0.97, 0), 'darkMetal', seg=16)
    b.cyl(0.14, 0.32, (0.3, 0.22, 0.25), 'plasticBlue', seg=12, r2=0.16, base=True)
    b.cyl(0.012, 0.6, (0.3, 0.75, 0.25), 'trim', seg=5, rot=(0.25, 0, 0))
    b.box((0.06, 1.2, 0.06), (-0.35, 0.82, 0), 'galv')
    b.box((0.3, 0.36, 0.2), (-0.35, 1.3, 0), 'paintedMetal', bevel=0.02)


def canopy(b):
    """Forecourt canopy in world space (centre x=0, z=-8), 18 x 10 m, soffit at 4.85 m."""
    cz, W, D = -8.0, 18.0, 10.0
    yb, yt = 4.85, 5.85
    b.box((W - 0.3, 0.06, D - 0.3), (0, yb + 0.03, cz), 'soffit')
    b.box((W - 0.2, 0.6, D - 0.2), (0, yb + 0.4, cz), 'roofDark')
    # fascia ring (white), brand stripe, neon channels
    for (w, d, x, z) in ((W, 0.16, 0, cz + D / 2), (W, 0.16, 0, cz - D / 2), (0.16, D, W / 2, cz), (0.16, D, -W / 2, cz)):
        b.box((w + 0.02, yt - yb + 0.1, d), (x, (yb + yt) / 2, z), 'paintedMetal', bevel=0.04, seg=2)
    for (w, d, x, z) in ((W + 0.06, 0.04, 0, cz + D / 2 + 0.09), (W + 0.06, 0.04, 0, cz - D / 2 - 0.09)):
        b.box((w, 0.26, d), (x, yb + 0.33, z), 'brandRed')
        b.box((w, 0.05, d + 0.02), (x, yb + 0.06, z), 'emit_cyan')
        b.box((w, 0.04, d + 0.02), (x, yt - 0.04, z), 'emit_magenta')
    for (w, d, x, z) in ((0.04, D + 0.06, W / 2 + 0.09, cz), (0.04, D + 0.06, -W / 2 - 0.09, cz)):
        b.box((w, 0.26, d), (x, yb + 0.33, z), 'brandRed')
        b.box((w + 0.02, 0.05, d), (x, yb + 0.06, z), 'emit_cyan')
    # soffit panel joints + recessed square downlights (5 x 3 grid)
    for i in range(1, 9):
        b.box((0.03, 0.01, D - 0.4), (-W / 2 + i * W / 9, yb - 0.005, cz), 'darkMetal')
    for x in (-6.4, -3.2, 0, 3.2, 6.4):
        for z in (-3.0, 0.0, 3.0):
            b.box((0.66, 0.05, 0.66), (x, yb - 0.02, cz + z), 'darkMetal', bevel=0.01)
            b.box((0.54, 0.02, 0.54), (x, yb - 0.04, cz + z), 'emit_downlight')
    # columns with cladding, brand band, plinths, downpipes, extinguishers
    for x in (-7.5, 7.5):
        for z in (-3.0, 3.0):
            b.box((0.95, 0.75, 0.95), (x, 0.375, cz + z), 'concrete', bevel=0.04)
            b.box((0.5, yb - 0.75, 0.5), (x, 0.75 + (yb - 0.75) / 2, cz + z), 'paintedMetal', bevel=0.06, seg=2)
            b.box((0.52, 0.5, 0.52), (x, 3.6, cz + z), 'brandRed', bevel=0.05, seg=2)
            sx = 1 if x > 0 else -1
            b.cyl(0.05, yb - 0.1, (x - sx * 0.31, 0.1, cz + z + 0.15), 'galv', seg=10, base=True)
            b.tube([(x - sx * 0.31, 0.12, cz + z + 0.15), (x - sx * 0.38, 0.05, cz + z + 0.15), (x - sx * 0.55, 0.04, cz + z + 0.15)], 0.05, 'galv', seg=10)
            b.box((0.22, 0.6, 0.18), (x, 1.5, cz + z + 0.34 * (1 if z > 0 else -1)), 'extinguisher', bevel=0.02)
    # gutters along the long edges (visible behind the fascia lip) + spouts
    for s in (-1, 1):
        b.box((W - 0.4, 0.18, 0.2), (0, yt - 0.25, cz + s * (D / 2 - 0.25)), 'galv')


def totem(b):
    """Price totem at origin, faces +-X (stands side-on to the road)."""
    for z in (-1.0, 1.0):
        b.box((0.3, 7.6, 0.3), (0, 3.8, z), 'paintedMetal', bevel=0.04)
    b.box((0.5, 0.35, 2.9), (0, 0.17, 0), 'concrete', bevel=0.03)
    b.box((0.55, 4.8, 2.7), (0, 5.4, 0), 'signDark', bevel=0.05, seg=2)
    b.box((0.58, 0.6, 2.74), (0, 8.05, 0), 'brandRed', bevel=0.05, seg=2)
    b.box((0.6, 0.06, 2.76), (0, 7.73, 0), 'emit_cyan')
    for s in (-1, 1):
        b.panel(2.4, 4.4, (s * 0.28, 5.4, 0), 'face_price', rot=(0, s * PI / 2, 0))


# ------------------------------------------------------------------------------- shop
def shop(b):
    """Convenience store shell in world space: front wall plane z = -15.65, 22 m wide."""
    SZ = -15.65
    b.box((22, 5.2, 0.25), (0, 2.6, -23.375), 'brick')
    for sx in (-10.875, 10.875):
        b.box((0.25, 5.2, 7.7), (sx, 2.6, -19.5), 'brick')
    b.box((22, 0.25, 8), (0, 5.075, -19.5), 'plaster')
    b.box((21.5, 0.1, 7.6), (0, 0.05, -19.5), 'tiles')
    b.box((22.8, 0.35, 8.8), (0, 5.38, -19.5), 'roofDark')
    # front: low brick plinth, piers, ACM signage band, parapet with coping
    b.box((6.4, 0.6, 0.3), (-7.8, 0.3, SZ), 'brick'); b.box((11.4, 0.6, 0.3), (5.3, 0.3, SZ), 'brick')
    for x0, x1 in ((-11, -9.6), (-5.4, -4.6), (-0.4, 0.4), (4.6, 5.4), (9.6, 11)):
        b.box((x1 - x0, 2.6, 0.3), ((x0 + x1) / 2, 1.9, SZ), 'brick')
    b.box((22.4, 2.05, 0.45), (0, 4.25, SZ + 0.05), 'signDark', bevel=0.04, seg=2)
    b.box((22.42, 0.14, 0.47), (0, 3.3, SZ + 0.05), 'brandRed')
    b.box((22.8, 0.12, 0.6), (0, 5.33, SZ), 'galv', bevel=0.02)
    # sign frames for OPEN 24H and RAMEN . COFFEE (JS puts neon in them)
    for cx, w in ((-7.5, 3.8), (6.2, 5.6)):
        b.box((w, 1.1, 0.08), (cx, 4.2, SZ + 0.31), 'darkMetal', bevel=0.02)
    # glazing: aluminium frames, glass, door with push bars and kick plates
    for x0, x1, door in ((-9.6, -5.4, False), (-4.6, -0.4, True), (0.4, 4.6, False), (5.4, 9.6, False)):
        cx, w = (x0 + x1) / 2, x1 - x0
        y0 = 0.05 if door else 0.6
        h = 3.2 - y0
        b.box((w, h, 0.012), (cx, y0 + h / 2, SZ + 0.02), 'glass')
        b.box((w, 0.08, 0.14), (cx, 3.16, SZ), 'brushed'); b.box((w, 0.08, 0.14), (cx, y0 + 0.04, SZ), 'brushed')
        for fx in (x0 + 0.04, cx, x1 - 0.04):
            b.box((0.08, h, 0.14), (fx, y0 + h / 2, SZ), 'brushed')
        if door:
            b.box((w, 0.08, 0.14), (cx, 2.35, SZ), 'brushed')
            for s in (-1, 1):
                b.box((w / 2 - 0.12, 0.25, 0.02), (cx + s * w / 4, 0.2, SZ + 0.07), 'brushed')
                b.cyl(0.018, 0.9, (cx + s * 0.18, 1.1, SZ + 0.14), 'chrome', seg=8)
                for yy in (0.7, 1.5):
                    b.box((0.02, 0.02, 0.08), (cx + s * 0.18, yy, SZ + 0.1), 'chrome')
            # awning over the door with brackets and a neon edge
            with b.at((cx, 3.62, SZ + 0.9), rot=(0.18, 0, 0)):
                b.box((w + 0.8, 0.1, 1.6), (0, 0, 0), 'darkMetal', bevel=0.02)
                b.box((w + 0.8, 0.05, 0.05), (0, -0.08, 0.78), 'emit_magenta')
            for s in (-1, 1):
                b.tube([(cx + s * (w / 2 + 0.3), 4.3, SZ + 0.25), (cx + s * (w / 2 + 0.3), 3.55, SZ + 1.6)], 0.02, 'darkMetal', seg=6)
        else:
            b.box((w + 0.2, 0.06, 0.42), (cx, 0.62, SZ + 0.05), 'kerb')
        # posters behind glass
        if not door:
            b.panel(0.9, 1.25, (x0 + 0.75, 1.55, SZ - 0.04), 'face_poster')
    # gooseneck lamps over the signage band
    for x in (-9.2, -3.4, 2.4, 8.8):
        b.tube(catmull([(x, 5.15, SZ + 0.28), (x, 5.55, SZ + 0.45), (x, 5.6, SZ + 0.85), (x, 5.45, SZ + 1.05)], 4), 0.022, 'darkMetal', seg=6)
        b.lathe([(0.02, 0.12), (0.1, 0.04), (0.2, -0.06), (0.2, -0.08)], (x, 5.35, SZ + 1.08), 'darkMetal', seg=14)
        b.cyl(0.17, 0.01, (x, 5.265, SZ + 1.08), 'emit_warm', seg=14)
    # wall lamps by the windows, downpipes, side door + exit sign, electrical box
    for x in (-10.3, -5.0, 5.0, 10.3):
        b.box((0.24, 0.12, 0.22), (x, 3.0, SZ + 0.28), 'darkMetal', bevel=0.02)
        b.box((0.2, 0.02, 0.18), (x, 2.94, SZ + 0.29), 'emit_warm')
    for x in (-10.95, 10.95):
        b.cyl(0.055, 5.3, (x, 0.0, SZ + 0.28), 'galv', seg=10, base=True)
        b.tube([(x, 5.25, SZ + 0.28), (x, 5.32, SZ + 0.1), (x, 5.32, SZ - 0.2)], 0.055, 'galv', seg=10)
    b.box((0.06, 2.2, 1.0), (11.03, 1.1, -21.0), 'darkMetal', bevel=0.01)
    b.box((0.04, 0.16, 0.4), (11.05, 2.45, -21.0), 'emit_exit')
    b.box((0.25, 0.9, 0.6), (11.12, 1.4, -18.5), 'galv', bevel=0.02)
    # rooftop: AC units with fan grills, ducting, roof sign truss
    for x, z in ((-6, -20), (3, -21), (7.5, -18.5)):
        b.box((1.8, 1.0, 1.3), (x, 6.06, z), 'galv', bevel=0.03)
        b.cyl(0.44, 0.04, (x, 6.58, z), 'darkMetal', seg=20)
        for k in range(4):
            b.box((0.86, 0.015, 0.03), (x, 6.61, z), 'galv', rot=(0, k * PI / 4, 0))
        b.tube([(x + 0.9, 5.8, z), (x + 1.4, 5.8, z), (x + 1.4, 5.6, z)], 0.07, 'galv', seg=8)
    b.box((9.6, 2.2, 0.3), (0, 6.6, -15.85), 'signDark', bevel=0.05, seg=2)
    b.box((9.64, 0.12, 0.34), (0, 5.55, -15.85), 'brandRed')
    for x in (-4, -1.3, 1.3, 4):
        b.box((0.1, 1.4, 0.1), (x, 6.2, -16.4), 'galv', rot=(0.6, 0, 0))
    # pavement slab in front
    b.box((25, 0.15, 1.7), (0.5, 0.075, -14.65), 'pavers')
    b.box((25, 0.16, 0.18), (0.5, 0.08, -13.79), 'kerb', bevel=0.03)


def vending(b):
    b.box((1.0, 1.82, 0.8), (0, 0.96, 0), 'vendBody', bevel=0.03, seg=2)
    b.box((1.02, 0.12, 0.82), (0, 1.92, 0), 'vendBody', bevel=0.03)
    b.panel(0.92, 1.76, (0, 1.0, 0.405), 'face_vending')
    b.box((0.6, 0.14, 0.06), (-0.1, 0.24, 0.41), 'trim', bevel=0.01)
    for x in (-0.42, 0.42):
        for z in (-0.32, 0.32):
            b.box((0.08, 0.06, 0.08), (x, 0.03, z), 'darkMetal')


def icebox(b):
    b.box((1.7, 1.0, 0.85), (0, 0.6, 0), 'iceBody', bevel=0.04, seg=2)
    b.box((1.74, 0.12, 0.89), (0, 1.15, 0), 'iceBody', bevel=0.04, seg=2)
    b.panel(1.4, 0.6, (0, 0.62, 0.428), 'face_ice')
    for x in (-0.5, 0.5):
        b.box((0.26, 0.04, 0.05), (x, 1.08, 0.46), 'chrome', bevel=0.01)
    b.box((1.6, 0.1, 0.8), (0, 0.05, 0), 'darkMetal')


def dumpster(b):
    prof = [(-0.62, 0.15), (0.62, 0.15), (0.72, 1.2), (-0.72, 1.12)]
    b.prism(prof, 1.9, (0, 0, 0), 'paintGreen', rot=(0, PI / 2, 0))
    with b.at((0, 0, 0), rot=(0, PI / 2, 0)):
        for z in (-0.47, 0.47):
            b.box((1.56, 0.05, 0.9), (0, 1.22, z), 'trim', rot=(0, 0, -0.06), bevel=0.01)
    for x in (-0.95, 0.95):
        b.box((0.06, 0.12, 1.5), (x * 1.02, 0.85, 0), 'paintGreen')
    for x in (-0.8, 0.8):
        for z in (-0.5, 0.5):
            b.cyl(0.07, 0.04, (x, 0.07, z), 'rubber', rot=(0, 0, PI / 2), seg=10)
            b.box((0.08, 0.06, 0.08), (x, 0.13, z), 'darkMetal')
    b.tube([(-0.95, 0.9, 0.55), (-0.95, 0.9, -0.55)], 0.025, 'galv', seg=6)


def wheelie_bin(b, mat='plasticGreen'):
    b.prism([(-0.27, 0.06), (0.27, 0.06), (0.31, 0.98), (-0.31, 0.98)], 0.66, (0, 0, 0), mat)
    b.box((0.66, 0.05, 0.78), (0, 1.0, -0.03), mat, bevel=0.015)
    b.box((0.6, 0.05, 0.06), (0, 0.95, -0.38), 'trim')
    for x in (-0.26, 0.26):
        b.cyl(0.1, 0.05, (x, 0.1, -0.33), 'rubber', rot=(0, 0, PI / 2), seg=12)


def bollard(b):
    b.cyl(0.09, 1.0, (0, 0, 0), 'paintYellow', seg=14, base=True)
    b.lathe([(0.09, 1.0), (0.07, 1.06), (0.0, 1.09)], (0, 0, 0), 'paintYellow', seg=14)
    b.cyl(0.092, 0.07, (0, 0.82, 0), 'reflective', seg=14)
    b.cyl(0.13, 0.03, (0, 0.0, 0), 'galv', seg=14, base=True)


def fence_post(b):
    b.cyl(0.035, 2.55, (0, 0, 0), 'galv', seg=10, base=True)
    b.lathe([(0.045, 2.55), (0.045, 2.6), (0.0, 2.63)], (0, 0, 0), 'galv', seg=10)
    for y in (0.25, 2.45):
        b.cyl(0.045, 0.04, (0, y, 0), 'galv', seg=10)


def kerb(b):
    """1 m kerb segment along X (scale X in JS)."""
    b.prism([(-0.075, 0), (0.075, 0), (0.075, 0.12), (0.04, 0.155), (-0.075, 0.155)], 1.0, (0, 0, 0), 'kerb', rot=(0, PI / 2, 0))


def streetlamp(b, double=False):
    b.box((0.6, 0.3, 0.6), (0, 0.15, 0), 'concrete', bevel=0.04)
    b.cyl(0.18, 0.04, (0, 0.3, 0), 'galv', seg=16, base=True)
    b.cyl(0.13, 0.9, (0, 0.3, 0), 'galv', seg=16, base=True)
    b.cyl(0.11, 7.6, (0, 1.2, 0), 'galv', seg=16, r2=0.065, base=True)
    for s in ((1, -1) if double else (1,)):
        arm = catmull([(0, 8.4, 0), (s * 0.3, 8.85, 0), (s * 1.0, 9.08, 0), (s * 1.75, 9.1, 0)], 5)
        b.tube(arm, 0.045, 'galv', seg=8)
        b.sphere(1.0, (s * 2.05, 9.08, 0), 'darkMetal', sub=2, scale=(0.48, 0.11, 0.22))
        b.box((0.62, 0.02, 0.28), (s * 2.08, 8.985, 0), 'emit_lamp', bevel=0.005)


def power_pole(b):
    b.cyl(0.15, 10.4, (0, 0, 0), 'woodPole', seg=10, r2=0.11, base=True)
    for y, w in ((9.7, 2.4), (8.9, 1.6)):
        b.box((w, 0.12, 0.1), (0, y, 0), 'woodPole')
        b.tube([(-w * 0.3, y - 0.05, 0.06), (0, y - 0.5, 0.06), (w * 0.3, y - 0.05, 0.06)], 0.012, 'galv', seg=4)
    for x in (-1.05, -0.35, 0.35, 1.05):
        b.lathe([(0.03, 0), (0.06, 0.04), (0.035, 0.08), (0.06, 0.12), (0.03, 0.16), (0.0, 0.18)], (x, 9.76, 0), 'insulator', seg=10)
    for x in (-0.6, 0.6):
        b.lathe([(0.03, 0), (0.05, 0.05), (0.03, 0.1), (0.0, 0.12)], (x, 8.96, 0), 'insulator', seg=8)
    b.cyl(0.3, 0.95, (0, 7.0, 0.42), 'plasticGrey', seg=16, base=True)
    b.cyl(0.32, 0.05, (0, 7.95, 0.42), 'plasticGrey', seg=16)
    b.box((0.12, 0.6, 0.2), (0, 7.5, 0.18), 'galv')
    for x in (-0.12, 0.12):
        b.lathe([(0.03, 0), (0.045, 0.06), (0.025, 0.12), (0.0, 0.14)], (x, 7.98, 0.42), 'insulator', seg=8)
    b.cyl(0.02, 6.6, (0, 0.4, 0.16), 'trim', seg=6, base=True)


def tyre(b, pos, rot):
    b.torus(0.3, 0.11, pos, 'rubber', seg=18, rseg=7, rot=rot)
    b.cyl(0.21, 0.16, pos, 'trim', seg=14, rot=(rot[0] + PI / 2, rot[1], rot[2]), caps=True)


def tyre_rack(b):
    L, H, D = 2.2, 1.7, 0.6
    for x in (-L / 2, L / 2):
        for z in (-D / 2, D / 2):
            b.box((0.05, H, 0.05), (x, H / 2, z), 'brandRed')
    for y in (0.08, 0.9):
        for z in (-D / 2, D / 2):
            b.box((L, 0.05, 0.05), (0, y, z), 'brandRed')
        for k in range(5):
            b.box((0.03, 0.03, D), (-L / 2 + 0.1 + k * (L - 0.2) / 4, y, 0), 'galv')
    for row, y in enumerate((0.42, 1.24)):
        for k in range(6):
            tyre(b, (-0.85 + k * 0.34, y, 0), (0, PI / 2 + (0.08 if (k + row) % 2 else -0.06), PI / 2))


def tyre_stack(b):
    for k in range(4):
        b.torus(0.3, 0.11, (0.01 * k, 0.11 + k * 0.22, 0.0), 'rubber', seg=18, rseg=7)


def pallet(b):
    for i in range(7):
        b.box((0.1, 0.022, 1.2), (-0.55 + i * (1.1 / 6), 0.133, 0), 'planks')
    for x in (-0.55, 0, 0.55):
        for z in (-0.55, 0, 0.55):
            b.box((0.1, 0.078, 0.14), (x, 0.083, z), 'planks')
        b.box((0.1, 0.022, 1.2), (x, 0.011, 0), 'planks')
    for z in (-0.55, 0, 0.55):
        b.box((1.2, 0.022, 0.12), (0, 0.033, z), 'planks')


def cone(b):
    b.box((0.38, 0.03, 0.38), (0, 0.015, 0), 'coneOrange', bevel=0.01)
    b.lathe([(0.16, 0.03), (0.035, 0.68), (0.0, 0.69)], (0, 0, 0), 'coneOrange', seg=16)
    b.lathe([(0.118, 0.27), (0.083, 0.42)], (0, 0.002, 0), 'reflective', seg=16, cap_top=False)
    b.lathe([(0.07, 0.5), (0.05, 0.59)], (0, 0.002, 0), 'reflective', seg=16, cap_top=False)


def jersey(b):
    prof = [(-0.3, 0), (0.3, 0), (0.3, 0.08), (0.16, 0.3), (0.1, 0.82), (-0.1, 0.82), (-0.16, 0.3), (-0.3, 0.08)]
    b.prism(prof, 3.5, (0, 0, 0), 'concrete', rot=(0, PI / 2, 0))
    for x in (-1.2, 1.2):
        b.box((0.3, 0.12, 0.62), (x, 0.06, 0), 'concrete')


def ped_barrier(b):
    """Steel crowd-control barrier, 2.2 m along X."""
    L, H = 2.2, 1.1
    b.tube([(-L / 2, 0.12, 0), (-L / 2, H, 0), (L / 2, H, 0), (L / 2, 0.12, 0)], 0.022, 'galv', seg=8)
    b.tube([(-L / 2, 0.22, 0), (L / 2, 0.22, 0)], 0.016, 'galv', seg=6, cap=False)
    for k in range(1, 14):
        x = -L / 2 + k * L / 14
        b.cyl(0.008, H - 0.22, (x, 0.22, 0), 'galv', seg=5, base=True)
    for x in (-L / 2 + 0.05, L / 2 - 0.05):
        b.box((0.06, 0.03, 0.62), (x, 0.03, 0), 'galv')
        b.tube([(x, 0.03, -0.28), (x, 0.14, 0), (x, 0.03, 0.28)], 0.014, 'galv', seg=5)


def food_cart(b):
    """Ramen trailer, length along X, serving hatch facing +Z."""
    L, H, D = 3.4, 2.1, 2.0
    y0 = 0.55
    b.box((L, H, D), (0, y0 + H / 2, 0), 'cream', bevel=0.12, seg=3)
    b.box((L + 0.02, 0.3, D + 0.02), (0, y0 + 0.35, 0), 'brandRed', bevel=0.05)
    b.box((L - 0.4, 0.08, D - 0.3), (0, y0 + H + 0.04, 0), 'galv')
    # hatch: dark interior, warm light strip, counter, awning flap
    b.box((2.4, 1.05, 0.06), (0.1, y0 + 1.35, D / 2 - 0.01), 'trim')
    b.box((2.3, 0.04, 0.04), (0.1, y0 + 1.85, D / 2 + 0.02), 'emit_warm')
    b.box((2.5, 0.05, 0.38), (0.1, y0 + 0.84, D / 2 + 0.17), 'brushed')
    with b.at((0.1, y0 + 1.95, D / 2 + 0.55), rot=(-0.45, 0, 0)):
        b.box((2.5, 0.05, 1.1), (0, 0, 0), 'brandRed', bevel=0.02)
    for x in (-1.1, 1.3):
        b.tube([(x, y0 + 0.9, D / 2 + 0.02), (x, y0 + 2.05, D / 2 + 1.05)], 0.015, 'galv', seg=5)
    b.panel(1.0, 0.7, (-1.15, y0 + 1.25, D / 2 + 0.065), 'face_menu')
    # chassis, wheels, mudguards, drawbar, jockey wheel, gas bottles
    b.box((L - 0.6, 0.12, 1.4), (0, 0.48, 0), 'darkMetal')
    for z in (-1, 1):
        b.cyl(0.32, 0.2, (0.2, 0.33, z * 0.88), 'rubber', seg=16, rot=(PI / 2, 0, 0))
        b.cyl(0.18, 0.22, (0.2, 0.33, z * 0.88), 'galv', seg=12, rot=(PI / 2, 0, 0))
    b.tube([(-L / 2, 0.5, -0.5), (-L / 2 - 1.1, 0.5, 0), (-L / 2, 0.5, 0.5)], 0.04, 'darkMetal', seg=6)
    b.cyl(0.05, 0.5, (-L / 2 - 0.9, 0.12, 0), 'galv', seg=8, base=True)
    b.cyl(0.08, 0.06, (-L / 2 - 0.9, 0.08, 0), 'rubber', seg=10, rot=(PI / 2, 0, 0))
    for z in (-0.25, 0.25):
        b.lathe([(0.15, 0), (0.16, 0.05), (0.16, 0.5), (0.1, 0.62), (0.03, 0.66), (0.0, 0.66)], (-L / 2 - 0.5, 0.52, z), 'gasBottle', seg=12)
    # roof vent + paper lanterns
    b.cyl(0.12, 0.35, (1.0, y0 + H, -0.3), 'galv', seg=10, base=True)
    for x in (-0.8, 0.1, 1.0):
        b.sphere(0.15, (x, y0 + 2.25, D / 2 + 0.95), 'emit_warm', sub=1, scale=(1, 1.3, 1))


def gas_cage(b):
    W, H, D = 1.3, 1.6, 0.65
    for x in (-W / 2, W / 2):
        for z in (-D / 2, D / 2):
            b.box((0.04, H, 0.04), (x, H / 2, z), 'galv')
    for y in (0.05, H / 2, H):
        b.box((W, 0.04, 0.04), (0, y, D / 2), 'galv'); b.box((W, 0.04, 0.04), (0, y, -D / 2), 'galv')
    for k in range(13):
        b.box((0.012, H, 0.012), (-W / 2 + k * W / 12, H / 2, D / 2), 'galv')
    b.box((W, 0.04, D), (0, H, 0), 'galv')
    for k in range(4):
        b.lathe([(0.15, 0), (0.16, 0.05), (0.16, 0.95), (0.1, 1.1), (0.03, 1.15), (0.0, 1.15)], (-0.45 + k * 0.3, 0.06, 0), 'gasBottle', seg=12)


def air_tower(b):
    b.box((0.4, 1.4, 0.3), (0, 0.7, 0), 'plasticBlue', bevel=0.04, seg=2)
    b.box((0.42, 0.3, 0.32), (0, 1.5, 0), 'paintedMetal', bevel=0.04)
    b.box((0.22, 0.12, 0.01), (0, 1.15, 0.155), 'emit_screen')
    b.torus(0.17, 0.015, (0, 0.8, 0.17), 'rubber', seg=16, rseg=5, rot=(PI / 2, 0, 0))
    b.torus(0.15, 0.015, (0, 0.78, 0.19), 'rubber', seg=16, rseg=5, rot=(PI / 2, 0, 0))
    b.box((0.6, 0.06, 0.5), (0, 0.03, 0), 'concrete')


def lightstand(b):
    """Meet light: tripod stand, mast, vertical LED tube."""
    for k in range(3):
        a = k * 2 * PI / 3
        b.tube([(0, 0.9, 0), (math.cos(a) * 0.55, 0.0, math.sin(a) * 0.55)], 0.015, 'darkMetal', seg=6)
    b.cyl(0.02, 2.0, (0, 0.0, 0), 'darkMetal', seg=8, base=True)
    b.cyl(0.035, 1.5, (0, 1.6, 0), 'emit_lightbar', seg=10, base=True)
    b.cyl(0.04, 0.05, (0, 1.58, 0), 'trim', seg=10, base=True)
    b.cyl(0.04, 0.05, (0, 3.1, 0), 'trim', seg=10, base=True)


def tree(b, seed=1, h=6.5):
    rnd = random.Random(seed)
    b.box((1.2, 0.04, 1.2), (0, 0.02, 0), 'galv')
    trunk = [(0, 0, 0), (0.05, h * 0.3, 0.02), (-0.04, h * 0.55, 0.05)]
    for i in range(len(trunk) - 1):
        r0 = 0.16 * (1 - i * 0.3)
        b.cyl(r0, math.dist(trunk[i], trunk[i + 1]), trunk[i], 'bark', seg=9, r2=r0 * 0.75, base=True)
    tops = []
    for k in range(5):
        a = k * 2 * PI / 5 + rnd.random() * 0.5
        y0 = h * (0.38 + 0.08 * k / 5)
        p0 = (0, y0, 0)
        p1 = (math.cos(a) * 0.9, y0 + 1.1 + rnd.random() * 0.6, math.sin(a) * 0.9)
        p2 = (math.cos(a) * 1.5, y0 + 2.0 + rnd.random() * 0.8, math.sin(a) * 1.5)
        b.tube(catmull([p0, p1, p2], 3), 0.06 - 0.008 * k, 'bark', seg=6)
        tops.append(p2)
    # crown: blobs scattered over an ellipsoid shell round the branch tips, so the silhouette is a
    # dense rounded canopy with a broken edge rather than balls on sticks
    cy, rx, ry = h * 0.72, 2.0, 1.7
    for k in range(34):
        u, v = rnd.random() * 2 * PI, math.acos(1 - 2 * rnd.random() * 0.92)
        d = 0.75 + 0.25 * rnd.random()
        c = (rx * d * math.sin(v) * math.cos(u), cy + ry * d * math.cos(v), rx * d * math.sin(v) * math.sin(u))
        r = 0.55 + rnd.random() * 0.45
        b.sphere(r, c, 'foliage' if rnd.random() < 0.6 else 'foliage2', sub=2, scale=(1, 0.75, 1), jitter=0.5, seed=rnd.randint(0, 9999))


def bench(b):
    for x in (-0.7, 0.7):
        b.box((0.06, 0.45, 0.5), (x, 0.225, 0), 'darkMetal')
    for k in range(4):
        b.box((1.8, 0.035, 0.1), (0, 0.46, -0.18 + k * 0.12), 'planks', bevel=0.005)


# ------------------------------------------------------------------------------- driver
PROPS = {
    'canopy': canopy, 'island': island, 'totem': totem, 'shop': shop, 'vending': vending, 'icebox': icebox,
    'dumpster': dumpster, 'bin': wheelie_bin, 'bollard': bollard, 'fencepost': fence_post, 'kerb': kerb, 'streetlamp': streetlamp,
    'streetlamp2': lambda b: streetlamp(b, True), 'powerpole': power_pole, 'tyrerack': tyre_rack,
    'tyrestack': tyre_stack, 'pallet': pallet, 'cone': cone, 'jersey': jersey, 'pedbarrier': ped_barrier,
    'foodcart': food_cart, 'gascage': gas_cage, 'airtower': air_tower, 'lightstand': lightstand,
    'tree_a': lambda b: tree(b, 3, 6.5), 'tree_b': lambda b: tree(b, 17, 7.8), 'bench': bench,
}


def build_all(out=OUT, draco=True):
    materials()
    clear_props()
    objs, tris = [], {}
    for name, fn in PROPS.items():
        b = Builder(name)
        fn(b)
        ob = b.finish()
        objs.append(ob)
        tris[name] = tri_count(ob)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    export(objs, out, draco=draco)
    return {'out': out, 'bytes': os.path.getsize(out), 'tris': tris, 'total': sum(tris.values())}
