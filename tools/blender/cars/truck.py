"""Full-size crew-cab pickup (likeness of the current American half-ton school): tall flat bonnet, big
slatted grille between stacked lamps, upright cab with a vertical back light, open load bed with a
lined tub, squared wheel arches with black flares, running boards, step bumper.

L 5320  WB 3260  W 2010  H 1860 (mm). 275/65 R18 all round. Unbranded likeness.
"""
import numpy as np
from carlib.sdf import Spline, hinge, s5, smin, smax
from carlib.body import Body
from carlib import common as C
from carlib.surf import Chart

NAME = 'truck'
AXF, AXR = 1.70, -1.56
TYRE_R = 0.4074
ARCH_TOP, ARCH_HW, ARCH_SH = 0.905, 0.545, 0.66
BED_X0, BED_X1, BED_Y = -0.86, -2.56, 0.80


def arch_outline(cx, grow=0.0):
    return C.squared_arch(cx, ARCH_TOP + grow, ARCH_HW + grow, ARCH_SH + grow * 0.5, corner=0.07, inset_top=0.34)


ARCH_F = arch_outline(AXF)
ARCH_R = arch_outline(AXR)

# ------------------------------------------------------------------------------------------ top
bonnet = Spline([(2.72, 0.98), (2.64, 1.13), (2.50, 1.185), (2.0, 1.21), (1.30, 1.235), (1.00, 1.245)], 'linear')
WS_X0, WS_Z0, WS_SLOPE = 0.96, 1.245, 0.88
roof = Spline([(0.34, 1.80), (0.05, 1.84), (-0.40, 1.848), (-0.66, 1.835), (-2.80, 1.835)], 'linear')
crown = Spline([(2.6, 0.03), (1.2, 0.04), (0.6, 0.08), (0.2, 0.11), (-0.70, 0.11), (-2.6, 0.11)])
BED_TOP, BED_FLOOR, CAB_BACK = 1.225, 0.70, -0.795


def zc(x):
    # the shell is van-shaped (roof carried to the tail); the space over the bed sides and the bed tub
    # are boolean cuts, because the mesher cannot follow a deep concave step between cab and bed
    ws = WS_Z0 + (WS_X0 - x) * WS_SLOPE
    z = smax(bonnet(x), ws, 0.03)
    return smin(z, roof(x), 0.09)


def ztop(x, ay):
    # raised centre section of the bonnet with shallow side valleys
    ridge = 0.022 * (1 - s5(0.40, 0.48, ay)) * s5(1.0, 1.3, x) * s5(2.66, 2.40, x)
    return zc(x) - crown(x) * ay * ay - 0.02 * ay ** 4 + ridge


# ----------------------------------------------------------------------------------------- side
W = Spline([(2.68, 0.90), (2.58, 0.975), (2.30, 0.995), (0.0, 1.0), (-2.40, 1.0), (-2.68, 0.99)])
z_belt = Spline([(0.96, 1.245), (0.0, 1.255), (-0.74, 1.26)])
g_gh = Spline([(1.0, 0.30), (0.4, 0.24), (-0.4, 0.20), (-0.74, 0.20)])
z_sh = Spline([(2.6, 1.17), (1.0, 1.20), (-0.8, 1.20), (-2.6, 1.18)])
Z_SILL = 0.50


def Y(x, z):
    y = W(x)
    y -= 0.05 * (z - 0.95) ** 2
    y -= 0.40 * hinge(z - z_sh(x), 0.012)
    y -= g_gh(x) * hinge(z - z_belt(x), 0.02) * s5(-0.82, -0.74, x)
    y -= 0.20 * hinge(Z_SILL - z, 0.012)
    # body-side character line pressed in below the belt
    y -= 0.008 * np.exp(-((z - 1.02) / 0.025) ** 2)
    return y


# ---------------------------------------------------------------------------------- front/rear
xf0 = Spline([(0.42, 2.58), (0.52, 2.645), (0.70, 2.665), (1.00, 2.665), (1.12, 2.645), (1.20, 2.59)], 'linear')
xr0 = Spline([(0.46, -2.60), (0.56, -2.655), (1.0, -2.665), (1.20, -2.66)], 'linear')


def Xf(ay, z):
    return xf0(z) - 0.06 * ay ** 2 - 0.10 * ay ** 4


def Xr(ay, z):
    return xr0(z) + 0.02 * ay ** 2 + 0.03 * ay ** 4


zb = Spline([(2.68, 0.48), (2.3, 0.43), (1.5, 0.42), (-2.0, 0.45), (-2.68, 0.52)])
r_top = Spline([(2.6, 0.06), (1.0, 0.05), (0.3, 0.05), (-0.6, 0.05), (-0.85, 0.025), (-2.6, 0.03)])


def shell_field():
    return Body(Y, ztop, Xf, Xr, zb, 0.07, 0.04, r_top, 0.03, ())


BBOX = ((-2.70, -1.06, 0.40), (2.70, 1.06, 1.87))
FLOOR_Z = 0.47


# ------------------------------------------------------------------------------- panel layout
DOOR_F = [(0.90, 1.255), (0.96, 1.20), (0.985, 0.90), (0.98, 0.60), (0.97, 0.50), (0.93, 0.47), (0.0, 0.47),
          (-0.04, 0.50), (-0.05, 0.80), (-0.05, 1.30)]
DOOR_R = [(-0.10, 1.30), (-0.10, 0.80), (-0.10, 0.50), (-0.14, 0.47), (-0.62, 0.47), (-0.66, 0.52), (-0.70, 0.70),
          (-0.70, 1.26)]
HANDLES = [(0.18, 1.08), (-0.56, 1.08)]
FUEL = dict(cx=-1.06, cz=1.04, hw=0.075, hh=0.075, r=0.02)


def _box(a, b, mat):
    """Axis-aligned box cutter (V, faces, mats, names); mat 0 = CarTrim, 1 = CarPaint."""
    (x0, y0, z0), (x1, y1, z1) = a, b
    x0, x1 = min(x0, x1), max(x0, x1)
    V = np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    Fc = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    Fc = C._orient_outward(V, Fc)
    return V, Fc, [mat] * len(Fc), ('CarTrim', 'CarPaint')


def cutters(F):
    from carlib.surf import ribbon_cutter, side_chart, top_chart, prism_cutter
    out = []
    for s in (1, -1):
        out.append(C.outline_arch_cutter(F, ARCH_F, sign=s))
        out.append(C.outline_arch_cutter(F, ARCH_R, sign=s))
        out.append(ribbon_cutter(F, side_chart(s), DOOR_F))
        out.append(ribbon_cutter(F, side_chart(s), DOOR_R))
        # bed side / cab gap
        out.append(ribbon_cutter(F, side_chart(s), [(-0.80, 1.30), (-0.80, 0.80), (-0.80, 0.45)], width=0.006))
    f = FUEL
    out.append(C.flap(F, f['cx'], f['cz'], f['hw'], f['hh'], f['r'], 1))
    # the load bed: clear the space above the bed sides (painted cut faces), then sink the lined tub
    out.append(_box((CAB_BACK, -1.3, BED_TOP), (-3.0, 1.3, 2.2), 1))
    out.append(_box((BED_X0, -BED_Y, BED_FLOOR), (BED_X1, BED_Y, 2.2), 0))
    return out


# ------------------------------------------------------------------------------------ glazing
DLO_FRAME = [(0.92, 1.262), (0.0, 1.268), (-0.70, 1.275), (-0.70, 1.70), (-0.40, 1.735), (0.0, 1.735),
             (0.30, 1.72), (0.52, 1.56), (0.74, 1.40)]
WS_FRAME = [(0.96, 0.0), (0.955, 0.50), (0.94, 0.70), (0.90, 0.80), (0.60, 0.79), (0.40, 0.765), (0.33, 0.70),
            (0.32, 0.0)]
BACKLIGHT = [(0.0, 1.38), (0.60, 1.38), (0.64, 1.42), (0.62, 1.70), (0.0, 1.71)]


def cut_field(F):
    """The shell field with the space over the bed removed (what the booleans leave), for parts
    that have to find the cab back or the bed rails."""
    def f(P_):
        P_ = np.atleast_2d(P_)
        return np.maximum(F(P_), np.minimum(CAB_BACK - P_[:, 0], P_[:, 2] - BED_TOP))
    return f


def build_glazing(F, coll):
    from carlib.parts import glazing
    cuts, objs = C.std_glazing(F, coll, NAME, DLO_FRAME, [-0.075], WS_FRAME)
    back_chart = Chart((-1.6, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))
    bk = C.sym(BACKLIGHT, 0)
    c, o = glazing('truck_backlight', cut_field(F), back_chart, bk, [C.inset(bk, 0.016)], coll, frame_depth=0.006)
    return cuts + [c], objs + o


# ------------------------------------------------------------------------------------ front end
GRILLE = [(0.0, 0.62), (0.64, 0.62), (0.70, 0.66), (0.70, 1.08), (0.64, 1.12), (0.0, 1.12)]
HEADLIGHT = [(0.70, 0.93), (0.95, 0.93), (1.00, 0.97), (1.00, 1.14), (0.95, 1.165), (0.72, 1.165), (0.70, 1.14)]


def build_front(F, coll):
    from carlib import parts as P
    from carlib.surf import WrapChart, front_chart, top_chart, ribbon_cutter
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    fch = front_chart()
    gr = rounded_poly(C.sym(GRILLE, 0), 0.04, 6)
    cuts.append(P.opening_cutter(F, fch, gr, depth=0.10, chamfer=0.004))
    V, Fc = P.slat_grille(F, fch, gr, pitch=0.085, bar=0.030, depth=0.03, thick=0.03, axis=0)
    objs.append(P.mesh('truck_grille_bars', V, Fc, coll, 'CarChrome', smooth=False))
    V, Fc = P.hex_grille(F, fch, gr, cell=0.04, bar=0.005, depth=0.09, thick=0.008, margin=0.0)
    objs.append(P.mesh('truck_grille_mesh', V, Fc, coll, 'CarTrim', angle=30))
    objs.append(C.outline_trim(F, fch, gr, coll, 'truck_grille_ring', mat='CarChrome', grow=0.012, w=0.03, h=0.01))
    hch = WrapChart(F, 1.05, 2.0, front=True)
    for side in (1, -1):
        hc = hch if side > 0 else hch.mirrored()
        t = C.tag(side)
        hl = rounded_poly(np.array(HEADLIGHT), 0.02, 5)
        cuts.append(P.lamp_cutter(F, hc, hl, depth=0.07))
        objs.append(C.back_plate(F, hc, hl, 0.055, coll, f'truck_hlback_{t}'))
        for i, u in enumerate((0.80, 0.91)):
            S, D, N = P.chart_curve(F, hc, [(u, 1.06)], depth=0.045)
            for V, Fc, m in P.projector(S[0], np.array([1.0, 0.1 * side, 0]) / np.hypot(1, 0.1), r=0.036,
                                        length=0.04):
                objs.append(P.mesh(f'truck_hlunit{i}_{t}', V, Fc, coll, m))
        # C-clamp DLR around the lamp and an amber bar under it
        S, D, N = P.chart_curve(F, hc, [(0.715, 1.13), (0.715, 0.975), (0.98, 0.975)], depth=0.02, step=0.008)
        V, Fc = P.sweep(S, P.rect_profile(0.012, 0.006, 0.002), up=N)
        objs.append(C.solid(f'truck_drl_{t}', V, Fc, coll, 'CarDRL', angle=40))
        S, D, N = P.chart_curve(F, hc, [(0.74, 1.125), (0.97, 1.125)], depth=0.02, step=0.01)
        V, Fc = P.sweep(S, P.rect_profile(0.010, 0.006, 0.002), up=N)
        objs.append(C.solid(f'truck_ind_{t}', V, Fc, coll, 'CarIndicator', angle=40))
        objs += C.round_lamp(F, fch, (side * 0.78, 0.50), (1, 0.05 * side, 0), 0.04, coll, f'truck_fog_{t}',
                             lens='CarDRL', bezel='CarTrim', depth=0.04)
    # heavy bumper with a skid plate, and the bonnet shut line
    objs.append(C.bumper_bar(F, coll, 'truck_fbumper', 0.54, 2.12,
                             [(-0.03, -0.12), (0.05, -0.12), (0.07, -0.09), (0.07, 0.09), (0.05, 0.12), (-0.03, 0.12)],
                             mat='CarTrim', standoff=-0.02))
    Vb = np.array([(x, y, z) for x in (2.30, 2.62) for y in (-0.55, 0.55) for z in (0.40, 0.44)])
    Fb = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    objs.append(C.solid('truck_skid', Vb, C._orient_outward(Vb, Fb), coll, 'CarChrome', angle=30))
    bl_ = [(0.98, 0.96), (1.6, 0.97), (2.4, 0.97), (2.60, 0.95), (2.64, 0.0)]
    cuts.append(ribbon_cutter(F, top_chart(), bl_ + [(x, -y) for x, y in reversed(bl_[:-1])]))
    return cuts, objs


# ------------------------------------------------------------------------------------- rear end
TAIL = [(0.88, 0.80), (0.985, 0.80), (0.99, 0.84), (0.99, 1.17), (0.985, 1.20), (0.88, 1.20)]


def build_rear(F, coll):
    from carlib import parts as P
    from carlib.surf import rear_chart, ribbon_cutter
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    rch = rear_chart()
    for side in (1, -1):
        t = C.tag(side)
        tl = rounded_poly([(side * y, z) for y, z in TAIL], 0.015, 4)
        cuts.append(P.lamp_cutter(F, rch, tl, depth=0.05))
        objs.append(C.back_plate(F, rch, tl, 0.04, coll, f'truck_tlback_{t}'))
        for i, (z0, z1, m) in enumerate(((1.07, 1.17, 'CarTaillight'), (0.97, 1.05, 'CarIndicator'),
                                        (0.83, 0.95, 'CarTaillight'))):
            cell = rounded_poly([(side * 0.895, z0), (side * 0.975, z0), (side * 0.975, z1), (side * 0.895, z1)],
                                0.01, 3)
            V, T, N = P.patch(F, rch, cell, offset=0.02, h=0.03, normal_offset=False)
            objs.append(P.obj_from_tris(f'truck_tl{i}_{t}', V, T, N, coll, m))
        objs += C.exhaust_tip(F, coll, f'truck_exhaust_{t}', side * 0.62, 0.46, r=0.040, length=0.14, x_out=-2.50) \
            if side < 0 else []
    # tailgate shut lines
    tg = [(-0.86, 1.23), (-0.86, 0.74), (0.86, 0.74), (0.86, 1.23)]
    cuts.append(ribbon_cutter(F, rch, tg))
    # step bumper with a plate pocket
    objs.append(C.bumper_bar(F, coll, 'truck_rbumper', 0.60, -2.30,
                             [(-0.03, -0.10), (0.06, -0.10), (0.08, -0.07), (0.08, 0.08), (0.06, 0.10), (-0.03, 0.10)],
                             front=False, mat='CarChrome', standoff=-0.02))
    return cuts, objs


# ---------------------------------------------------------------------------------- extras
MIRROR = dict(c=(0.70, 1.10, 1.33), r=(0.07, 0.13, 0.11), e=4.0, mount=(0.80, 1.28), mount_y=0.96, back=0.645,
              arm=0.02)


def build_extras(F, coll):
    from carlib import parts as P
    from carlib.surf import side_chart, top_chart
    cuts, objs = [], []
    for side in (1, -1):
        t = C.tag(side)
        objs += C.build_mirror(F, coll, 'truck', MIRROR, side, housing='CarTrim')
        for i, (hx, hz) in enumerate(HANDLES):
            c, o = C.pull_handle(F, coll, f'truck_handle{i}_{t}', hx, hz, side, mat='CarTrim',
                                 size=(0.09, 0.016, 0.012))
            cuts.append(c)
            objs.append(o)
        objs.append(C.arch_cladding(F, coll, f'truck_flare_f_{t}', ARCH_F, side, width=0.06, proud=0.018, z_min=0.44))
        objs.append(C.arch_cladding(F, coll, f'truck_flare_r_{t}', ARCH_R, side, width=0.06, proud=0.018, z_min=0.44))
        # running board between the arches
        xs = np.linspace(AXF - ARCH_HW - 0.05, AXR + ARCH_HW + 0.05, 30)
        path = np.stack([xs, np.full_like(xs, side * 0.97), np.full_like(xs, 0.44)], 1)
        V, Fc = P.sweep(path, [(-0.09 * side, -0.02), (0.09 * side, -0.02), (0.10 * side, 0.015),
                               (-0.09 * side, 0.02)][::side], up=(0, 0, 1))
        objs.append(C.solid(f'truck_step_{t}', V, Fc, coll, 'CarTrim', angle=40))
        # bed-rail cap
        S, D, N = P.chart_curve(cut_field(F), top_chart(), [(BED_X0 - 0.02, side * 0.90), (BED_X1 + 0.02, side * 0.90)],
                                depth=-0.004, step=0.05)
        V, Fc = P.sweep(S, P.rect_profile(0.17, 0.012, 0.004), up=(0, 0, 1))
        objs.append(C.solid(f'truck_railcap_{t}', V, Fc, coll, 'CarTrim', angle=40))
        objs.append(C.underglow(coll, f'truck_underglow_{t}', side, 1.10, -1.00, 0.85, 0.40))
    objs += C.plate(F, coll, 'truck', 'rear', 0.90, 0.010)
    # frame rails and fuel tank visible under the body
    for s in (1, -1):
        Vb = np.array([(x, s * y, z) for x in (2.3, -2.4) for y in (0.42, 0.52) for z in (0.36, 0.46)])
        Fb = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
        objs.append(C.solid(f'truck_rail_{C.tag(s)}', Vb, C._orient_outward(Vb, Fb), coll, 'CarTrim', angle=30))
    objs.append(C.underbody(coll, 'truck_underbody', [(2.4, 0.70), (-2.5, 0.70)], 0.40))
    return cuts, objs


# ------------------------------------------------------------------------------------ assembly
WHEEL_Y = 0.845
PAINT = (0.42, 0.44, 0.46)
MAT_TUNE = {
    'CarRim': dict(base=(0.05, 0.05, 0.055), metallic=0.6, rough=0.4),
    'CarCaliper': dict(base=(0.06, 0.06, 0.065)),
}
BUILDERS = (build_glazing, build_front, build_rear, build_extras)
BUDGET1 = {'shell': 12800}     # big slatted grille: give LOD1 the room to keep it
CABIN = dict(x0=0.95, x1=-0.76, floor=0.58, seats=[(0.06, 0.38, 0.98, 'seat'), (0.06, -0.38, 0.98, 'seat'),
                                                   (-0.62, 0.0, 0.96, 'bench')],
             dash=(0.66, 1.31), drive=1, head=(0.30, -0.70, 0.70), dash_hw=0.82)
WIPERS = dict(pivots=((0.46, 0.66), (-0.20, 0.62)), park=0.06)


def wheel_spec():
    """275/65 R18 all-terrain on a six-spoke alloy."""
    from carlib.wheels import WheelSpec
    return WheelSpec(rim_in=18, width_mm=275, aspect=65, rim_w_in=8.5, style='twin5', spokes=6, dish=0.04,
                     disc_r=0.170, spoke_w=0.030, twist=0.0, cap_r=0.045, lip=0.02, face_ring=0.02, pcd=0.139,
                     lugs=6)


def build(export=True, h=0.0125):
    return C.build_car(__import__(__name__), export=export, h=h)
