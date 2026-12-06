"""Late-1960s American fastback muscle coupe (likeness of the long-hood / short-deck pony-car era):
flat bonnet with a raised power bulge, blunt grille face with round headlamps, sweeping fastback
roof onto a short ducktail deck, kamm tail with three-bar lamps, chrome bumpers.

L 4760  WB 2740  W 1900  H 1320 (mm). 245/60 R15 front, 255/60 R15 rear. Unbranded likeness.
"""
import numpy as np
from carlib.sdf import Spline, hinge, s5, smin, smax
from carlib.body import Body
from carlib import common as C

NAME = 'muscle'
AXF, AXR = 1.31, -1.43
TYRE_R_F, TYRE_R_R = 0.3375, 0.3435
ARCH_F = (0.3375, 0.372)
ARCH_R = (0.3435, 0.376)

# ------------------------------------------------------------------------------------------ top
bonnet = Spline([(2.46, 0.80), (2.39, 0.855), (2.25, 0.885), (1.70, 0.915), (1.10, 0.935), (0.78, 0.945)], 'linear')
WS_X0, WS_Z0, WS_SLOPE = 0.74, 0.945, 0.60
roof = Spline([(0.18, 1.295), (-0.10, 1.322), (-0.42, 1.318), (-0.70, 1.295)], 'linear')
RG_X0, RG_Z0, RG_SLOPE = -0.62, 1.31, 0.355
deck = Spline([(-1.45, 1.005), (-1.90, 0.995), (-2.25, 0.995), (-2.36, 1.010), (-2.44, 0.975)], 'linear')
crown = Spline([(2.4, 0.06), (1.6, 0.05), (0.9, 0.07), (0.3, 0.17), (-0.4, 0.18), (-1.2, 0.12), (-1.8, 0.05),
                (-2.4, 0.05)])


def zc(x):
    ws = WS_Z0 + (WS_X0 - x) * WS_SLOPE
    rg = RG_Z0 + (x - RG_X0) * RG_SLOPE
    z = smax(bonnet(x), ws, 0.04)
    z = smin(z, roof(x), 0.16)
    back = smax(rg, deck(x), 0.05)
    return smin(z, back, 0.10)


def ztop(x, ay):
    bulge = 0.032 * np.exp(-(ay / 0.30) ** 4) * s5(0.80, 1.05, x) * s5(2.25, 1.95, x)
    crest = 0.012 * np.exp(-((ay - 0.84) / 0.06) ** 2) * s5(0.6, 0.9, x) * s5(2.42, 2.25, x)
    return zc(x) - crown(x) * ay * ay - 0.03 * ay ** 4 + bulge + crest


# ----------------------------------------------------------------------------------------- side
W = Spline([(2.42, 0.86), (2.32, 0.925), (2.0, 0.940), (1.2, 0.942), (0.4, 0.938), (-0.4, 0.944), (-1.0, 0.95),
            (-1.6, 0.952), (-2.1, 0.946), (-2.40, 0.925)])
z_sh = Spline([(2.3, 0.82), (1.0, 0.845), (-1.0, 0.865), (-2.3, 0.88)])
z_belt = Spline([(0.74, 0.935), (0.0, 0.945), (-1.0, 0.96)])
g_gh = Spline([(1.2, 0.50), (0.6, 0.48), (0.0, 0.38), (-0.8, 0.40), (-1.4, 0.65)])
Z_SILL = 0.30


def flare(x, z):
    r = np.hypot(x - AXF, z - ARCH_F[0])
    f = 0.010 * (1 - s5(ARCH_F[1] + 0.004, ARCH_F[1] + 0.20, r))
    r2 = np.hypot(x - AXR, z - ARCH_R[0])
    f += 0.022 * (1 - s5(ARCH_R[1] + 0.004, ARCH_R[1] + 0.34, r2))
    return f


def Y(x, z):
    y = W(x) + flare(x, z)
    y -= 0.10 * (z - 0.64) ** 2
    y -= 0.50 * hinge(z - z_sh(x), 0.02)
    y -= g_gh(x) * hinge(z - z_belt(x), 0.03)
    y -= 0.22 * hinge(Z_SILL - z, 0.015)
    # body-side scallop running back into a fake quarter scoop ahead of the rear wheel
    y -= 0.016 * np.exp(-((z - 0.62) / 0.07) ** 2) * s5(0.50, 0.10, x) * s5(-1.05, -0.85, x)
    return y


# ---------------------------------------------------------------------------------- front/rear
xf0 = Spline([(0.18, 2.30), (0.26, 2.355), (0.40, 2.375), (0.62, 2.385), (0.76, 2.38), (0.84, 2.36)], 'linear')
xr0 = Spline([(0.20, -2.30), (0.30, -2.355), (0.50, -2.375), (0.80, -2.385), (0.95, -2.38), (1.01, -2.35)],
             'linear')


def Xf(ay, z):
    return xf0(z) - 0.10 * ay ** 2 - 0.14 * ay ** 4


def Xr(ay, z):
    return xr0(z) + 0.06 * ay ** 2 + 0.10 * ay ** 4


zb = Spline([(2.4, 0.20), (2.0, 0.16), (1.0, 0.15), (0.0, 0.15), (-1.5, 0.16), (-2.4, 0.22)])
r_top = Spline([(2.4, 0.04), (1.5, 0.04), (0.6, 0.05), (0.0, 0.07), (-1.0, 0.06), (-2.4, 0.04)])


def shell_field():
    return Body(Y, ztop, Xf, Xr, zb, 0.06, 0.06, r_top, 0.03, ())


BBOX = ((-2.45, -1.00, 0.13), (2.45, 1.00, 1.34))
FLOOR_Z = 0.24


# ------------------------------------------------------------------------------- panel layout
DOOR = [(0.70, 0.938), (0.76, 0.90), (0.78, 0.70), (0.775, 0.45), (0.755, 0.33), (0.72, 0.30), (0.0, 0.298),
        (-0.42, 0.30), (-0.46, 0.34), (-0.47, 0.60), (-0.47, 0.80), (-0.48, 0.955)]
HANDLE = (-0.30, 0.86)
FUEL = dict(cx=-2.36, cz=0.80, r=0.05)


def cutters(F):
    from carlib.build import arch_cutter
    from carlib.surf import ribbon_cutter, side_chart
    out = []
    for s in (1, -1):
        out.append(arch_cutter(F, AXF, ARCH_F[0], ARCH_F[1], sign=s))
        out.append(arch_cutter(F, AXR, ARCH_R[0], ARCH_R[1], sign=s))
        out.append(ribbon_cutter(F, side_chart(s), DOOR))
    return out


# ------------------------------------------------------------------------------------ glazing
DLO_FRAME = [(0.68, 0.945), (0.0, 0.952), (-0.70, 0.962), (-1.15, 0.972), (-1.08, 1.02), (-0.85, 1.12),
             (-0.55, 1.20), (-0.25, 1.228), (0.05, 1.215), (0.30, 1.14), (0.52, 1.03)]
WS_FRAME = [(0.735, 0.0), (0.73, 0.42), (0.71, 0.60), (0.66, 0.665), (0.45, 0.650), (0.28, 0.620), (0.16, 0.585),
            (0.12, 0.52), (0.11, 0.0)]
RG_FRAME = [(-0.78, 0.0), (-0.78, 0.40), (-0.84, 0.54), (-1.05, 0.57), (-1.35, 0.55), (-1.43, 0.46), (-1.44, 0.0)]


def build_glazing(F, coll):
    return C.std_glazing(F, coll, NAME, DLO_FRAME, [-0.48], WS_FRAME, RG_FRAME)


# ------------------------------------------------------------------------------------ front end
GRILLE = [(0.0, 0.50), (0.80, 0.50), (0.84, 0.53), (0.84, 0.76), (0.80, 0.79), (0.0, 0.79)]
LAMPS = [(0.66, 0.645, 0.082)]
VALANCE_IND = [(0.40, 0.30), (0.56, 0.30)]


def build_front(F, coll):
    from carlib import parts as P
    from carlib.surf import front_chart, top_chart, ribbon_cutter, raycast
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    fch = front_chart()
    gr = rounded_poly(C.sym(GRILLE, 0), 0.03, 6)
    cuts.append(P.opening_cutter(F, fch, gr, depth=0.10, chamfer=0.003))
    inner = rounded_poly(C.sym([(0.0, 0.53), (0.50, 0.53), (0.52, 0.55), (0.52, 0.74), (0.50, 0.76), (0.0, 0.76)], 0),
                         0.02, 5)
    V, Fc = P.slat_grille(F, fch, inner, pitch=0.026, bar=0.005, depth=0.06, thick=0.02, axis=0)
    objs.append(P.mesh('muscle_grille_bars', V, Fc, coll, 'CarTrim', smooth=False))
    V, Fc = P.hex_grille(F, fch, gr, cell=0.022, bar=0.003, depth=0.09, thick=0.006, margin=0.0)
    objs.append(P.mesh('muscle_grille_mesh', V, Fc, coll, 'CarTrim', angle=30))
    objs.append(C.outline_trim(F, fch, inner, coll, 'muscle_grille_ring', mat='CarChrome', grow=0.004, w=0.006,
                               h=0.004))
    for side in (1, -1):
        t = C.tag(side)
        for i, (y, z, r) in enumerate(LAMPS):
            objs += C.round_lamp(F, fch, (side * y, z), (1, 0.06 * side, 0), r, coll, f'muscle_hl{i}_{t}',
                                 depth=0.07)
        S, D, N = P.chart_curve(F, fch, [(side * y, z) for y, z in VALANCE_IND], depth=0.002, step=0.01)
        V, Fc = P.sweep(S, P.rect_profile(0.03, 0.008, 0.004), up=N)
        objs.append(C.solid(f'muscle_ind_{t}', V, Fc, coll, 'CarIndicator', angle=40))
    # chrome bumper blade across the nose, wrapping round to the wheel arches
    objs.append(C.bumper_bar(F, coll, 'muscle_fbumper', 0.43, 1.84,
                             [(-0.02, -0.055), (0.030, -0.050), (0.042, -0.02), (0.044, 0.02), (0.030, 0.050),
                              (-0.02, 0.055)], mat='CarChrome', standoff=-0.01))
    # bonnet shut line + power-bulge intake
    bl_ = [(0.80, 0.86), (1.4, 0.87), (2.0, 0.87), (2.30, 0.85), (2.39, 0.0)]
    bl_ = bl_ + [(x, -y) for x, y in reversed(bl_[:-1])]
    cuts.append(ribbon_cutter(F, top_chart(), bl_))
    scoop = rounded_poly(C.sym([(1.86, 0.0), (1.86, 0.17), (1.80, 0.20), (1.72, 0.0)]), 0.02, 4)
    sc = [tuple(p) for p in scoop]
    cuts.append(P.opening_cutter(F, top_chart(), np.array(sc), depth=0.03, chamfer=0.002))
    return cuts, objs


# ------------------------------------------------------------------------------------- rear end
TAIL = [(0.30, 0.78), (0.80, 0.78), (0.84, 0.81), (0.84, 0.90), (0.80, 0.93), (0.30, 0.93)]
PLATE_RECESS = [(-0.28, 0.58), (0.28, 0.58), (0.28, 0.74), (-0.28, 0.74)]


def build_rear(F, coll):
    from carlib import parts as P
    from carlib.surf import rear_chart, top_chart, ribbon_cutter
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    rch = rear_chart()
    # recessed black tail panel; three chrome-edged lamp cells per side
    panel = rounded_poly(C.sym([(0.0, 0.76), (0.86, 0.76), (0.88, 0.79), (0.88, 0.92), (0.86, 0.95), (0.0, 0.95)], 0),
                         0.02, 5)
    cuts.append(P.lamp_cutter(F, rch, panel, depth=0.025))
    objs.append(C.back_plate(F, rch, panel, 0.02, coll, 'muscle_tailpanel', mat='CarTrim'))
    for side in (1, -1):
        t = C.tag(side)
        for i, (y0, y1) in enumerate(((0.30, 0.47), (0.49, 0.66), (0.68, 0.84))):
            cell = rounded_poly([(side * y0, 0.79), (side * y1, 0.79), (side * y1, 0.92), (side * y0, 0.92)], 0.012, 3)
            V, T, N = P.patch(F, rch, cell, offset=0.016, h=0.03, normal_offset=False)
            objs.append(P.obj_from_tris(f'muscle_tl{i}_{t}', V, T, N, coll, 'CarTaillight'))
            objs.append(C.outline_trim(F, rch, cell, coll, f'muscle_tlrim{i}_{t}', mat='CarChrome', grow=0.003,
                                       w=0.005, h=0.006))
        objs += C.exhaust_tip(F, coll, f'muscle_exhaust_{t}', side * 0.62, 0.24, r=0.034, length=0.12)
    objs.append(C.bumper_bar(F, coll, 'muscle_rbumper', 0.50, -1.95,
                             [(-0.02, -0.05), (0.028, -0.045), (0.040, -0.015), (0.042, 0.02), (0.028, 0.045),
                              (-0.02, 0.05)], front=False, mat='CarChrome', standoff=-0.01))
    pr = rounded_poly(PLATE_RECESS, 0.02, 6)
    cuts.append(P.opening_cutter(F, rch, pr, depth=0.016, chamfer=0.003, wall='CarPaint'))
    # boot lid shut line on the deck
    bl_ = [(-1.50, 0.0), (-1.50, 0.70), (-1.58, 0.80), (-2.33, 0.80), (-2.37, 0.0)]
    cuts.append(ribbon_cutter(F, top_chart(), C.sym(bl_), closed=True))
    return cuts, objs


# ---------------------------------------------------------------------------------- extras
MIRROR = dict(c=(0.50, 0.985, 1.005), r=(0.05, 0.058, 0.042), e=2.4, mount=(0.56, 0.95), mount_y=0.88,
              back=0.465, arm=0.012)


def build_extras(F, coll):
    from carlib import parts as P
    from carlib.surf import side_chart, raycast
    cuts, objs = [], []
    for side in (1, -1):
        t = C.tag(side)
        objs += C.build_mirror(F, coll, 'muscle', MIRROR, side, housing='CarChrome')
        hx, hz = HANDLE
        c, o = C.pull_handle(F, coll, f'muscle_handle_{t}', hx, hz, side, mat='CarChrome', size=(0.07, 0.012, 0.010))
        cuts.append(c)
        objs.append(o)
        # bright drip rail along the roof edge and a chrome sill strip
        S, D, N = P.chart_curve(F, side_chart(side), [(0.40, 1.10), (0.10, 1.236), (-0.25, 1.246), (-0.60, 1.21),
                                                      (-0.95, 1.10), (-1.18, 0.99)], depth=-0.004, step=0.02)
        V, Fc = P.sweep(S, P.rect_profile(0.006, 0.006, 0.002), up=N)
        objs.append(C.solid(f'muscle_drip_{t}', V, Fc, coll, 'CarChrome', angle=40))
        sk, path = C.sill_skirt(F, coll, f'muscle_sill_{t}', side, 0.74, -1.02, 0.30,
                                prof=[(-0.006, -0.012), (0.006, -0.012), (0.008, 0.012), (-0.006, 0.012)],
                                mat='CarChrome')
        objs.append(sk)
        objs.append(C.underglow(coll, f'muscle_underglow_{t}', side, 0.72, -1.00, 0.80, 0.170))
        # fake quarter scoop ahead of the rear wheel
        S, D, N = P.chart_curve(F, side_chart(side), [(-0.80, 0.60), (-0.96, 0.62)], depth=0.0, step=0.01)
        V, Fc = P.sweep(S, [(-0.035, -0.02), (0.035, -0.02), (0.02, 0.02), (-0.02, 0.02)], up=N)
        objs.append(C.solid(f'muscle_scoop_{t}', V, Fc, coll, 'CarTrim', angle=40))
    objs += C.plate(F, coll, 'muscle', 'front', 0.31, 0.010)
    objs += C.plate(F, coll, 'muscle', 'rear', 0.66, 0.014)
    objs.append(C.underbody(coll, 'muscle_underbody', [(2.20, 0.60), (1.70, 0.60), (1.70, 0.52), (0.92, 0.52),
                                                        (0.92, 0.80), (-1.02, 0.80), (-1.02, 0.52), (-1.86, 0.52),
                                                        (-1.86, 0.62), (-2.25, 0.60)], 0.17))
    return cuts, objs


# ------------------------------------------------------------------------------------ assembly
WHEEL_Y_F = 0.805
WHEEL_Y_R = 0.805
WHEEL_Y = WHEEL_Y_F
PAINT = (0.025, 0.12, 0.05)
MAT_TUNE = {
    'CarRim': dict(base=(0.80, 0.80, 0.82), metallic=1.0, rough=0.12),
    'CarCaliper': dict(base=(0.08, 0.08, 0.085)),
}
BUILDERS = (build_glazing, build_front, build_rear, build_extras)
CABIN = dict(x0=0.72, x1=-1.48, floor=0.25, seats=[(-0.50, 0.36, 0.46, 'seat'), (-0.50, -0.36, 0.46, 'seat'),
                                                   (-1.22, 0.0, 0.44, 'bench')],
             dash=(0.25, 0.92), drive=1, head=(0.08, -0.72, 0.55), shelf=(-1.40, 0.97), dash_hw=0.76)


def wheel_spec():
    """245/60 R15 front: slotted five-spoke mag."""
    from carlib.wheels import WheelSpec
    return WheelSpec(rim_in=15, width_mm=245, aspect=60, rim_w_in=7.0, style='five', spokes=5, dish=0.030,
                     disc_r=0.135, spoke_w=0.030, twist=0.0, cap_r=0.035, lip=0.022, face_ring=0.018)


def wheel_spec_rear():
    from carlib.wheels import WheelSpec
    return WheelSpec(rim_in=15, width_mm=255, aspect=60, rim_w_in=8.0, style='five', spokes=5, dish=0.036,
                     disc_r=0.135, spoke_w=0.030, twist=0.0, cap_r=0.035, lip=0.024, face_ring=0.018)


def build(export=True, h=0.0125):
    return C.build_car(__import__(__name__), export=export, h=h)
