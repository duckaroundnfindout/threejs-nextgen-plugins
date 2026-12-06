"""Low mid-engine supercar (likeness of the modern V8/V10 wedge-and-haunch school): short low nose,
cab-forward bubble canopy, deep side intakes ahead of tall rear haunches, louvred engine cover,
thin full-width tail light over a big diffuser.

L 4560  WB 2670  W 2000  H 1135 (mm). 245/35 R20 front, 305/30 R21 rear. Unbranded likeness.
"""
import numpy as np
from carlib.sdf import Spline, hinge, s5, smin, smax
from carlib.body import Body
from carlib import common as C

NAME = 'super'
XF, XR = 2.28, -2.29
AXF, AXR = 1.40, -1.27
TYRE_R_F, TYRE_R_R = 0.3398, 0.3582
ARCH_F = (0.340, 0.374)          # (centre z, radius)
ARCH_R = (0.358, 0.392)

# ------------------------------------------------------------------------------------------ top
bonnet = Spline([(2.42, 0.40), (2.29, 0.49), (2.14, 0.585), (1.90, 0.665), (1.55, 0.735), (1.20, 0.79),
                 (0.95, 0.825)], 'linear')
WS_X0, WS_Z0, WS_SLOPE = 1.00, 0.818, 0.47
roof = Spline([(0.42, 1.09), (0.15, 1.125), (-0.20, 1.135), (-0.50, 1.12), (-0.75, 1.09)], 'linear')
RG_X0, RG_Z0, RG_SLOPE = -0.66, 1.105, 0.165
deck = Spline([(-1.70, 0.925), (-2.05, 0.935), (-2.24, 0.952), (-2.36, 0.93)], 'linear')
crown = Spline([(2.3, 0.10), (1.6, 0.10), (1.0, 0.13), (0.4, 0.26), (-0.2, 0.31), (-0.8, 0.25), (-1.4, 0.13),
                (-2.3, 0.08)])


def zc(x):
    ws = WS_Z0 + (WS_X0 - x) * WS_SLOPE
    rg = RG_Z0 + (x - RG_X0) * RG_SLOPE
    z = smax(bonnet(x), ws, 0.05)
    z = smin(z, roof(x), 0.20)
    back = smax(rg, deck(x), 0.06)
    return smin(z, back, 0.14)


def ztop(x, ay):
    ffend = 0.080 * np.exp(-((ay - 0.80) / 0.17) ** 2) * s5(0.75, 1.15, x) * s5(2.28, 1.80, x)
    rhaunch = 0.105 * np.exp(-((ay - 0.80) / 0.20) ** 2) * s5(-0.45, -0.95, x) * s5(-2.32, -1.85, x)
    return zc(x) - crown(x) * ay * ay - 0.04 * ay ** 4 + ffend + rhaunch


# ----------------------------------------------------------------------------------------- side
W = Spline([(2.30, 0.80), (2.16, 0.925), (1.90, 0.982), (1.40, 0.993), (0.90, 0.972), (0.40, 0.950), (-0.20, 0.952),
            (-0.70, 0.985), (-1.30, 1.002), (-1.90, 0.990), (-2.16, 0.950), (-2.32, 0.86)])
z_sh = Spline([(2.2, 0.58), (1.4, 0.68), (0.6, 0.77), (-0.4, 0.83), (-1.3, 0.87), (-2.3, 0.85)])
z_belt = Spline([(1.0, 0.835), (0.0, 0.862), (-0.8, 0.915)])
g_gh = Spline([(1.4, 0.95), (0.8, 0.80), (0.2, 0.62), (-0.5, 0.62), (-1.0, 0.80), (-1.6, 0.95)])
Z_SILL = 0.235


def flare(x, z):
    r = np.hypot(x - AXF, z - ARCH_F[0])
    f = 0.020 * (1 - s5(ARCH_F[1] + 0.004, ARCH_F[1] + 0.30, r))
    r2 = np.hypot(x - AXR, z - ARCH_R[0])
    f += 0.034 * (1 - s5(ARCH_R[1] + 0.004, ARCH_R[1] + 0.40, r2))
    return f


def Y(x, z):
    y = W(x) + flare(x, z)
    y -= 0.12 * (z - 0.50) ** 2
    y -= 0.55 * hinge(z - z_sh(x), 0.03)
    y -= g_gh(x) * hinge(z - z_belt(x), 0.04)
    y -= 0.25 * hinge(Z_SILL - z, 0.012)
    # deep side-intake scoop ahead of the rear wheel, fading out into the door
    y -= 0.095 * np.exp(-((z - 0.56) / 0.14) ** 2) * s5(-0.18, -0.55, x) * s5(-1.02, -0.80, x)
    return y


# ---------------------------------------------------------------------------------- front/rear
xf0 = Spline([(0.10, 2.18), (0.18, 2.25), (0.28, 2.283), (0.38, 2.29), (0.46, 2.27), (0.54, 2.20), (0.62, 2.04)],
             'linear')
xr0 = Spline([(0.14, -2.20), (0.25, -2.27), (0.45, -2.29), (0.70, -2.292), (0.88, -2.30), (0.97, -2.26)], 'linear')


def Xf(ay, z):
    return xf0(z) - 0.20 * ay ** 2 - 0.36 * ay ** 4


def Xr(ay, z):
    return xr0(z) + 0.10 * ay ** 2 + 0.24 * ay ** 4


zb = Spline([(2.3, 0.16), (2.0, 0.12), (1.5, 0.115), (0.0, 0.115), (-1.6, 0.12), (-2.3, 0.17)])
r_top = Spline([(2.3, 0.08), (1.6, 0.07), (1.0, 0.06), (0.4, 0.05), (-0.6, 0.06), (-1.6, 0.06), (-2.3, 0.05)])


def shell_field():
    return Body(Y, ztop, Xf, Xr, zb, 0.12, 0.09, r_top, 0.03, ())


BBOX = ((-2.37, -1.07, 0.10), (2.37, 1.07, 1.16))
FLOOR_Z = 0.19


# ------------------------------------------------------------------------------- panel layout
DOOR = [(0.86, 0.845), (0.95, 0.78), (0.985, 0.62), (0.985, 0.42), (0.955, 0.29), (0.90, 0.25), (0.0, 0.245),
        (-0.20, 0.255), (-0.27, 0.33), (-0.30, 0.55), (-0.33, 0.75), (-0.42, 0.905)]
HANDLE = (-0.10, 0.80)


def cutters(F):
    from carlib.build import arch_cutter
    from carlib.surf import ribbon_cutter, side_chart
    out = []
    for s in (1, -1):
        out.append(arch_cutter(F, AXF, ARCH_F[0], ARCH_F[1], sign=s))
        out.append(arch_cutter(F, AXR, ARCH_R[0], ARCH_R[1], sign=s))
        out.append(ribbon_cutter(F, side_chart(s), DOOR))
        out.append(C.flush_handle(F, HANDLE[0], HANDLE[1], s, w=0.16, h=0.028))
    return out


# ------------------------------------------------------------------------------------ glazing
DLO_FRAME = [(0.92, 0.848), (0.40, 0.862), (0.0, 0.874), (-0.40, 0.893), (-0.68, 0.915), (-0.74, 0.935),
             (-0.62, 0.985), (-0.40, 1.035), (-0.12, 1.068), (0.12, 1.066), (0.35, 1.035), (0.60, 0.965),
             (0.82, 0.892)]
WS_FRAME = [(1.005, 0.0), (1.00, 0.40), (0.98, 0.58), (0.93, 0.665), (0.72, 0.640), (0.52, 0.600), (0.40, 0.565),
            (0.355, 0.49), (0.345, 0.0)]
RG_FRAME = [(-0.70, 0.0), (-0.70, 0.36), (-0.74, 0.44), (-0.86, 0.46), (-0.90, 0.38), (-0.90, 0.0)]


def build_glazing(F, coll):
    cuts, objs = C.std_glazing(F, coll, NAME, DLO_FRAME, [], WS_FRAME, RG_FRAME)
    return cuts, objs


# ------------------------------------------------------------------------------------ front end
HEADLIGHT = [(0.50, 0.452), (0.62, 0.442), (0.80, 0.448), (0.93, 0.468), (0.97, 0.492), (0.92, 0.505),
             (0.78, 0.494), (0.62, 0.483), (0.52, 0.476)]
INTAKE = [(0.50, 0.185), (0.86, 0.195), (0.96, 0.24), (0.98, 0.36), (0.88, 0.40), (0.62, 0.38), (0.50, 0.32)]
MOUTH = [(0.0, 0.20), (0.36, 0.20), (0.40, 0.24), (0.38, 0.33), (0.0, 0.335)]
BONNET_LINE = [(1.0, 0.36), (1.25, 0.40), (1.65, 0.42), (1.95, 0.38), (2.12, 0.28), (2.20, 0.0)]


def build_front(F, coll):
    from carlib import parts as P
    from carlib.surf import WrapChart, front_chart, top_chart, ribbon_cutter, raycast
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    fch = front_chart()
    mo = rounded_poly(C.sym(MOUTH, 0), 0.025, 6)
    cuts.append(P.opening_cutter(F, fch, mo, depth=0.09, chamfer=0.003))
    V, Fc = P.hex_grille(F, fch, mo, cell=0.030, bar=0.004, depth=0.05, thick=0.008, margin=0.0)
    objs.append(P.mesh('super_mouth_mesh', V, Fc, coll, 'CarTrim', angle=30))
    hch = WrapChart(F, 0.47, 1.3, front=True)
    ich = WrapChart(F, 0.29, 1.3, front=True)
    for side in (1, -1):
        hc = hch if side > 0 else hch.mirrored()
        ic = ich if side > 0 else ich.mirrored()
        t = C.tag(side)
        hl = rounded_poly(np.array(HEADLIGHT), 0.010, 5)
        cuts.append(P.lamp_cutter(F, hc, hl, depth=0.05))
        objs.append(C.back_plate(F, hc, hl, 0.04, coll, f'super_hlback_{t}'))
        for i, u in enumerate((0.64, 0.76)):
            S, D, N = P.chart_curve(F, hc, [(u, 0.466)], depth=0.026)
            ax = np.array([1.0, 0.45 * side, 0.12])
            for V, Fc, m in P.projector(S[0], ax / np.linalg.norm(ax), r=0.017, length=0.025):
                objs.append(P.mesh(f'super_hlunit{i}_{t}', V, Fc, coll, m))
        S, D, N = P.chart_curve(F, hc, [(0.53, 0.474), (0.66, 0.482), (0.80, 0.488), (0.90, 0.494)], depth=0.012,
                                step=0.006)
        V, Fc = P.sweep(S, P.rect_profile(0.004, 0.008, 0.002), up=N)
        objs.append(C.solid(f'super_drl_{t}', V, Fc, coll, 'CarDRL'))
        S, D, N = P.chart_curve(F, hc, [(0.86, 0.457), (0.93, 0.472)], depth=0.012, step=0.006)
        V, Fc = P.sweep(S, P.rect_profile(0.004, 0.008, 0.002), up=N)
        objs.append(C.solid(f'super_hlind_{t}', V, Fc, coll, 'CarIndicator'))
        it = rounded_poly(np.array(INTAKE), 0.025, 5)
        cuts.append(P.opening_cutter(F, ic, it, depth=0.10, chamfer=0.003))
        V, Fc = P.slat_grille(F, ic, it, pitch=0.032, bar=0.005, depth=0.03, thick=0.03, axis=0)
        if len(V):
            objs.append(P.mesh(f'super_intakevanes_{t}', V, Fc, coll, 'CarTrim', smooth=False))
        V, Fc = P.hex_grille(F, ic, it, cell=0.026, bar=0.004, depth=0.07, thick=0.008, margin=0.0)
        objs.append(P.mesh(f'super_intakemesh_{t}', V, Fc, coll, 'CarTrim', angle=30))
    bl_ = BONNET_LINE + [(x, -y) for x, y in reversed(BONNET_LINE[:-1])]
    cuts.append(ribbon_cutter(F, top_chart(), bl_))
    # carbon splitter blade wrapping to the front wheels
    objs.append(C.bumper_bar(F, coll, 'super_splitter', 0.16, 1.82,
                             [(-0.03, -0.04), (0.045, -0.04), (0.05, -0.032), (0.012, 0.012), (-0.03, 0.012)],
                             mat='CarTrim'))
    return cuts, objs


# ------------------------------------------------------------------------------------- rear end
TAIL_Z = 0.835
DIFFUSER = [(0.0, 0.13), (0.78, 0.13), (0.86, 0.20), (0.84, 0.34), (0.0, 0.34)]
GRILLE_R = [(0.0, 0.48), (0.86, 0.48), (0.90, 0.53), (0.88, 0.74), (0.0, 0.74)]
PLATE_RECESS = [(-0.29, 0.38), (0.29, 0.38), (0.29, 0.53), (-0.29, 0.53)]


def build_rear(F, coll):
    from carlib import parts as P
    from carlib.surf import rear_chart, top_chart
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    rch = rear_chart()
    # open rear mesh between the lamps (engine bay vent) and a deep diffuser below
    gr = rounded_poly(C.sym(GRILLE_R, 0), 0.03, 6)
    cuts.append(P.opening_cutter(F, rch, gr, depth=0.08, chamfer=0.003))
    V, Fc = P.hex_grille(F, rch, gr, cell=0.032, bar=0.005, depth=0.05, thick=0.008, margin=0.0)
    objs.append(P.mesh('super_rmesh', V, Fc, coll, 'CarTrim', angle=30))
    di = rounded_poly(C.sym(DIFFUSER, 0), 0.03, 6)
    cuts.append(P.opening_cutter(F, rch, di, depth=0.16, chamfer=0.003))
    xs = np.linspace(-0.66, 0.66, 7)
    fins = C.fins([(-2.04, 0.20), (-2.25, 0.20), (-2.25, 0.32), (-2.04, 0.31)], xs)
    objs.append(P.mesh('super_diffuser_fins', fins[0], fins[1], coll, 'CarTrim', smooth=False))
    # full-width tail light: thin bar + C-shaped corner lamps
    S, D, N = P.chart_curve(F, rch, [(-0.80, TAIL_Z), (0.80, TAIL_Z)], depth=0.004, step=0.01)
    V, Fc = P.sweep(S, P.rect_profile(0.014, 0.010, 0.003), up=N)
    objs.append(C.solid('super_tailbar', V, Fc, coll, 'CarTaillight', angle=40))
    for side in (1, -1):
        t = C.tag(side)
        cl = [(side * y, z) for y, z in [(0.70, 0.80), (0.86, 0.79), (0.92, 0.75), (0.93, 0.70), (0.86, 0.69),
                                         (0.80, 0.73), (0.70, 0.75)]]
        cl = rounded_poly(np.array(cl), 0.008, 4)
        cuts.append(P.lamp_cutter(F, rch, cl, depth=0.04))
        objs.append(C.back_plate(F, rch, cl, 0.03, coll, f'super_tlback_{t}', mat='CarTaillight'))
        objs += C.exhaust_tip(F, coll, f'super_exhaust_{t}', side * 0.09, 0.40, r=0.042, length=0.10)
    pr = rounded_poly(PLATE_RECESS, 0.02, 6)
    cuts.append(P.opening_cutter(F, rch, pr, depth=0.014, chamfer=0.003, wall='CarPaint'))
    # louvred engine cover
    lv = rounded_poly([(-1.05, 0.0), (-1.05, 0.40), (-1.75, 0.40), (-1.75, 0.0)], 0.04, 6)
    lv = C.sym([(-1.05, 0.0), (-1.05, 0.38), (-1.20, 0.42), (-1.70, 0.42), (-1.80, 0.38), (-1.80, 0.0)])
    lv = rounded_poly(np.array(lv), 0.03, 5)
    cuts.append(P.opening_cutter(F, top_chart(), lv, depth=0.05, chamfer=0.002))
    V, Fc = P.slat_grille(F, top_chart(), lv, pitch=0.045, bar=0.012, depth=0.01, thick=0.03, axis=0)
    if len(V):
        objs.append(P.mesh('super_louvres', V, Fc, coll, 'CarTrim', smooth=False))
    return cuts, objs


# ---------------------------------------------------------------------------------- extras
MIRROR = dict(c=(0.66, 1.035, 0.93), r=(0.055, 0.10, 0.045), e=3.0, mount=(0.80, 0.86), mount_y=0.86,
              back=0.61, arm=0.014)
SIDE_INTAKE = [(-0.42, 0.44), (-0.80, 0.44), (-0.86, 0.52), (-0.84, 0.70), (-0.62, 0.72), (-0.46, 0.62)]


def build_extras(F, coll):
    from carlib import parts as P
    from carlib.surf import side_chart
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    for side in (1, -1):
        t = C.tag(side)
        objs += C.build_mirror(F, coll, 'super', MIRROR, side)
        si = rounded_poly(np.array(SIDE_INTAKE), 0.03, 5)
        cuts.append(P.opening_cutter(F, side_chart(side), si, depth=0.08, chamfer=0.003))
        V, Fc = P.slat_grille(F, side_chart(side), si, pitch=0.035, bar=0.006, depth=0.035, thick=0.03, axis=0)
        if len(V):
            objs.append(P.mesh(f'super_sidevanes_{t}', V, Fc, coll, 'CarTrim', smooth=False))
        sk, path = C.sill_skirt(F, coll, f'super_skirt_{t}', side, 0.98, -0.85, 0.215)
        objs.append(sk)
        objs.append(C.underglow(coll, f'super_underglow_{t}', side, 0.90, -0.80, 0.86, 0.130))
    objs += C.plate(F, coll, 'super', 'front', 0.27, 0.010, w=0.40, h=0.10)
    objs += C.plate(F, coll, 'super', 'rear', 0.455, 0.012)
    objs.append(C.underbody(coll, 'super_underbody', [(2.10, 0.70), (1.76, 0.70), (1.76, 0.55), (1.02, 0.55),
                                                       (1.02, 0.86), (-0.86, 0.86), (-0.86, 0.55), (-1.68, 0.55),
                                                       (-1.68, 0.75), (-2.15, 0.70)], 0.14))
    return cuts, objs


# ------------------------------------------------------------------------------------ assembly
WHEEL_Y_F = 0.862
WHEEL_Y_R = 0.848
WHEEL_Y = WHEEL_Y_F
PAINT = (0.85, 0.62, 0.02)
MAT_TUNE = {
    'CarRim': dict(base=(0.10, 0.10, 0.11), metallic=1.0, rough=0.28),
    'CarCaliper': dict(base=(0.02, 0.18, 0.75)),
}
BUILDERS = (build_glazing, build_front, build_rear, build_extras)
CABIN = dict(x0=0.96, x1=-0.74, floor=0.20, seats=[(-0.22, 0.36, 0.31, 'bucket'), (-0.22, -0.36, 0.31, 'bucket')],
             dash=(0.47, 0.79), drive=1, head=(0.30, -0.55, 0.45), dash_hw=0.78)
WIPERS = dict(pivots=((0.30, 0.62),), park=0.05)


def wheel_spec():
    """245/35 R20 front: forged ten-spoke."""
    from carlib.wheels import WheelSpec
    return WheelSpec(rim_in=20, width_mm=245, aspect=35, rim_w_in=8.5, style='twin5', spokes=5, dish=0.020,
                     disc_r=0.190, spoke_w=0.020, twist=0.25, cap_r=0.030, face_ring=0.012)


def wheel_spec_rear():
    """305/30 R21 rear."""
    from carlib.wheels import WheelSpec
    return WheelSpec(rim_in=21, width_mm=305, aspect=30, rim_w_in=11.0, style='twin5', spokes=5, dish=0.030,
                     disc_r=0.190, spoke_w=0.020, twist=0.25, cap_r=0.030, face_ring=0.012)


def build(export=True, h=0.0125):
    return C.build_car(__import__(__name__), export=export, h=h)
