"""High-performance electric crossover-hatch (proportions of a 2020s Korean retro-futurist EV in its
hot performance trim): origami surfacing, diagonal Z door crease, clamshell bonnet, parametric-pixel
lamps in black bands, squared flared arches with black cladding, roof wing with a triangular
third brake light, diffuser and an orange-red lower accent stripe.

L 4715  WB 3000  W 1940  H 1585 (mm). 275/35 R21 tyres. Unbranded design likeness.
"""
import numpy as np
from carlib.sdf import Spline, hinge, s5, smin, smax, sd_polygon
from carlib.body import Body
from carlib import common as C

NAME = 'ev'
L, XF, XR = 4.715, 2.3575, -2.3575
AXF, AXR = 1.50, -1.50
TYRE_R = 0.3630
WHEEL_Y = 0.828
ARCH_TOP, ARCH_HW, ARCH_SH = 0.795, 0.478, 0.585


def arch_outline(cx, grow=0.0):
    return C.squared_arch(cx, ARCH_TOP + grow, ARCH_HW + grow, ARCH_SH + grow * 0.5, corner=0.07, inset_top=0.30)


ARCH_F, ARCH_R = arch_outline(AXF), arch_outline(AXR)

# ------------------------------------------------------------------------------------------ top
bonnet = Spline([(2.45, 0.80), (2.36, 0.848), (2.28, 0.872), (2.12, 0.895), (1.8, 0.930), (1.45, 0.962),
                 (1.15, 0.988), (0.8, 1.005)], 'linear')
WS_X0, WS_Z0, WS_SLOPE = 1.08, 1.0, 0.57
roof = Spline([(0.5, 1.555), (0.1, 1.575), (-0.5, 1.583), (-1.3, 1.583), (-1.8, 1.575), (-2.1, 1.56),
               (-2.4, 1.54)], 'linear')
crown = Spline([(2.4, 0.075), (1.5, 0.08), (0.8, 0.07), (0.0, 0.07), (-1.0, 0.075), (-2.4, 0.08)])


def zc(x):
    ws = WS_Z0 + (WS_X0 - x) * WS_SLOPE
    z = smax(bonnet(x), ws, 0.03)           # cowl
    z = smin(z, roof(x), 0.14)              # header
    return z


def ztop(x, ay):
    return zc(x) - crown(x) * ay * ay - 0.02 * ay ** 4


# ----------------------------------------------------------------------------------------- side
W = Spline([(2.45, 0.83), (2.25, 0.88), (2.0, 0.905), (1.6, 0.915), (0.0, 0.915), (-1.6, 0.915), (-2.0, 0.905),
            (-2.25, 0.89), (-2.45, 0.86)])
z_sh = Spline([(2.4, 0.86), (1.6, 0.94), (1.0, 0.985), (0.0, 0.998), (-1.5, 1.02), (-2.4, 1.035)])
z_belt = Spline([(1.0, 1.035), (0.0, 1.05), (-1.5, 1.075), (-2.4, 1.09)])
g_gh = Spline([(2.0, 0.16), (1.2, 0.10), (0.8, 0.065), (0.3, 0.05), (-0.8, 0.05), (-1.5, 0.06), (-2.0, 0.10),
               (-2.4, 0.14)])
Z_SILL = 0.30
# diagonal "Z" crease: rises from the front door bottom to the top of the rear arch
ZC_X0, ZC_Z0, ZC_K = 0.98, 0.40, 0.205


def flare(x, z):
    f = 0.0
    for poly in (ARCH_F, ARCH_R):
        d = sd_polygon(x, z, poly)
        f = f + 0.040 * (1 - s5(0.02, 0.24, d))
    return f


def zcrease(x, z):
    d = ((z - ZC_Z0) - ZC_K * (ZC_X0 - x)) / np.sqrt(1 + ZC_K * ZC_K)
    fade = s5(1.18, 0.92, x) * s5(-1.22, -0.98, x)
    return fade * (0.45 * hinge(d, 0.0025) - 0.45 * hinge(d - 0.032, 0.02))


def Y(x, z):
    y = W(x) + flare(x, z)
    y -= 0.06 * (z - 0.62) ** 2                                   # gentle barrel
    y -= zcrease(x, z)
    y -= 0.20 * hinge(z - z_sh(x), 0.006)                          # shelf under the glass
    y -= g_gh(x) * s5(z_belt(x) - 0.02, z_belt(x) + 0.30, z)       # tumblehome
    y -= 0.22 * hinge(Z_SILL - z, 0.01)                            # rocker tuck
    return y


# ---------------------------------------------------------------------------------- front/rear
xf0 = Spline([(0.10, 2.24), (0.18, 2.29), (0.28, 2.335), (0.40, 2.354), (0.55, 2.3575), (0.68, 2.352),
              (0.78, 2.338), (0.86, 2.305), (0.95, 2.19)], 'linear')
xr0 = Spline([(0.12, -2.25), (0.20, -2.305), (0.30, -2.343), (0.45, -2.3575), (0.70, -2.355), (0.90, -2.345),
              (1.00, -2.335), (1.40, -2.30)], 'linear')


def Xf(ay, z):
    return xf0(z) - 0.07 * ay ** 2 - 0.32 * ay ** 4


def Xr(ay, z):
    # crisp break at the light band: tailgate glass above leans forward
    return xr0(z) + 0.42 * hinge(z - 1.005, 0.005) + 0.06 * ay ** 2 + 0.20 * ay ** 4


zb = Spline([(2.45, 0.20), (2.1, 0.175), (1.5, 0.17), (0.0, 0.175), (-1.6, 0.18), (-2.45, 0.215)])
r_top = Spline([(2.45, 0.05), (2.0, 0.05), (1.4, 0.045), (1.0, 0.04), (0.4, 0.05), (0.0, 0.06), (-1.6, 0.06),
                (-2.45, 0.045)])


def shell_field():
    return Body(Y, ztop, Xf, Xr, zb, 0.05, 0.05, r_top, 0.03, ())


BBOX = ((-2.45, -1.02, 0.14), (2.45, 1.02, 1.62))
FLOOR_Z = 0.25


# ------------------------------------------------------------------------------- panel layout
# side elevation (x, z), left side; mirrored for the right
DOOR_FRONT = [(0.835, 1.04), (0.912, 0.975), (0.935, 0.90), (0.942, 0.60), (0.938, 0.40), (0.928, 0.30),
              (0.90, 0.284), (0.0, 0.278), (-1.0, 0.285), (-1.03, 0.30)]
B_PILLAR = [(-0.258, 1.10), (-0.261, 0.80), (-0.264, 0.50), (-0.268, 0.25)]
CLAMSHELL = [('y', 0.0, 0.818), ('y', 0.5, 0.818), ('y', 0.80, 0.817), ('y', 0.86, 0.82), ('x', 2.06, 0.838),
             ('x', 1.8, 0.858), ('x', 1.4, 0.884), ('x', 1.1, 0.905), ('x', 0.98, 0.925), ('x', 0.925, 0.968)]
CHARGE = dict(cx=-1.93, cz=0.935, hw=0.075, hh=0.065, r=0.022)
HANDLES = [(0.13, 0.962), (-0.86, 0.985)]


def rear_door_line():
    pts = [(-1.165, 1.10), (-1.172, 0.98)]
    g = arch_outline(AXR, 0.068)
    front = g[(g[:, 0] > -1.17) & (g[:, 1] > 0.27)]
    front = front[np.argsort(-front[:, 1])]
    pts += [tuple(p) for p in front if p[1] < 0.97]
    pts.append((pts[-1][0] - 0.004, 0.25))
    return pts


def cutters(F):
    from carlib.surf import ribbon_cutter, side_chart, WrapChart
    out = []
    cw = WrapChart(F, 0.82, 1.3, front=True)
    for s in (1, -1):
        out.append(C.outline_arch_cutter(F, ARCH_F, sign=s))
        out.append(C.outline_arch_cutter(F, ARCH_R, sign=s))
        ch = side_chart(s)
        out.append(ribbon_cutter(F, ch, DOOR_FRONT))
        out.append(ribbon_cutter(F, ch, B_PILLAR))
        out.append(ribbon_cutter(F, ch, rear_door_line()))
        cc = cw if s > 0 else cw.mirrored()
        out.append(ribbon_cutter(F, cc, cw.uv(CLAMSHELL), extend=(0.004, 0.0)))
        for hx, hz in HANDLES:
            out.append(C.flush_handle(F, hx, hz, s))
    c = CHARGE
    out.append(C.flap(F, c['cx'], c['cz'], c['hw'], c['hh'], c['r'], -1))
    return out


# ------------------------------------------------------------------------------------ glazing
DLO_FRAME = [(0.79, 1.048), (0.70, 1.11), (0.50, 1.228), (0.30, 1.343), (0.10, 1.433), (-0.10, 1.486), (-0.30, 1.50),
             (-1.0, 1.502), (-1.55, 1.498), (-1.75, 1.468), (-1.90, 1.38), (-1.97, 1.25), (-1.98, 1.13), (-1.93, 1.095),
             (-1.5, 1.080), (-0.5, 1.063), (0.5, 1.050)]
DLO_PANES = [
    [(0.755, 1.062), (-0.205, 1.075), (-0.205, 1.482), (-0.10, 1.472), (0.10, 1.42), (0.30, 1.332), (0.50, 1.217),
     (0.68, 1.112)],
    [(-0.315, 1.076), (-1.22, 1.087), (-1.22, 1.487), (-0.315, 1.487)],
    [(-1.32, 1.089), (-1.895, 1.106), (-1.952, 1.14), (-1.948, 1.245), (-1.88, 1.37), (-1.74, 1.452), (-1.55, 1.483),
     (-1.32, 1.487)],
]
WS_FRAME = [(1.065, 0.0), (1.055, 0.50), (1.025, 0.68), (0.965, 0.755), (0.70, 0.725), (0.40, 0.668), (0.15, 0.628),
            (0.06, 0.56), (0.035, 0.3), (0.03, 0.0)]
WS_GLASS = [(1.05, 0.0), (1.04, 0.50), (1.012, 0.665), (0.957, 0.735), (0.70, 0.705), (0.40, 0.648), (0.165, 0.608),
            (0.08, 0.545), (0.055, 0.3), (0.05, 0.0)]
RG_FRAME = [(0.0, 1.058), (0.60, 1.058), (0.665, 1.09), (0.625, 1.38), (0.565, 1.468), (0.0, 1.488)]
RG_GLASS = [(0.0, 1.073), (0.585, 1.073), (0.643, 1.10), (0.605, 1.372), (0.548, 1.452), (0.0, 1.472)]


def build_glazing(F, coll):
    from carlib.parts import glazing
    from carlib.surf import side_chart, top_chart, rear_chart
    cuts, objs = [], []
    for s in (1, -1):
        c, o = glazing(f'ev_dlo_{C.tag(s)}', F, side_chart(s), DLO_FRAME, DLO_PANES, coll)
        cuts.append(c)
        objs += o
    c, o = glazing('ev_ws', F, top_chart(), C.sym(WS_FRAME), [C.sym(WS_GLASS)], coll, frame_depth=0.006)
    cuts.append(c)
    objs += o
    c, o = glazing('ev_rg', F, rear_chart(), C.sym(RG_FRAME, 0), [C.sym(RG_GLASS, 0)], coll, frame_depth=0.006)
    cuts.append(c)
    objs += o
    return cuts, objs


# ------------------------------------------------------------------------------------ front end
LAMP_Y0, LAMP_Y1, LAMP_Z0, LAMP_Z1 = 0.545, 0.858, 0.703, 0.797
CENTER_BAND = (0.50, 0.752, 0.790)
BUMPER_SPLIT = [('y', 0.0, 0.672), ('y', 0.6, 0.672), ('y', 0.86, 0.676), ('x', 2.06, 0.69), ('x', 2.0, 0.70)]
INTAKE = [(0.0, 0.212), (0.56, 0.212), (0.645, 0.27), (0.605, 0.462), (0.52, 0.482), (0.0, 0.482)]
AIR_CURTAIN = [('y', 0.715, 0.295), ('y', 0.80, 0.295), ('y', 0.835, 0.335), ('y', 0.835, 0.555), ('y', 0.80, 0.59),
               ('y', 0.715, 0.56)]


def _lamp_cluster(F, ch, chw, coll, name, y0, y1, z0, z1, rows, cols, mats, pitch_z, size, ind_col=None):
    """Grid of pixel cubes in a WrapChart lamp. mats[row] per row; optional amber column."""
    from carlib import parts as P
    objs = []
    s0, s1 = float(chw.s_of_y(y0)), float(chw.s_of_y(y1))
    ss = np.linspace(s0, s1, cols)
    zs = np.linspace(z0, z1, rows)
    by_mat = {}
    for r, z in enumerate(zs):
        for c, s in enumerate(ss):
            m = 'CarIndicator' if (ind_col is not None and c == ind_col) else mats[r]
            by_mat.setdefault(m, []).append((s, z))
    for m, uv in by_mat.items():
        V, Fc = C.pixel_grid(F, ch, uv, size, depth=0.016, recess=0.007)
        objs.append(P.mesh(f'{name}_{m[3:].lower()}', V, Fc, coll, m, smooth=False))
    return objs


def build_front(F, coll):
    from carlib import parts as P
    from carlib.surf import WrapChart, front_chart, ribbon_cutter
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    fch = front_chart()
    # centre black band (between the lamps)
    yb, zb0, zb1 = CENTER_BAND
    band = rounded_poly([(-yb, zb0), (yb, zb0), (yb, zb1), (-yb, zb1)], 0.012, 5)
    cuts.append(P.lamp_cutter(F, fch, band, depth=0.03))
    objs.append(C.back_plate(F, fch, band, 0.018, coll, 'ev_band_front'))
    # lower intake with a square mesh, outer air curtains
    it = rounded_poly(C.sym(INTAKE, 0), 0.03, 6)
    cuts.append(P.opening_cutter(F, fch, it, depth=0.09, chamfer=0.0025))
    V, Fc = P.slat_grille(F, fch, it, pitch=0.034, bar=0.0055, depth=0.030, thick=0.016, axis=0)
    objs.append(P.mesh('ev_intake_h', V, Fc, coll, 'CarTrim', smooth=False))
    V, Fc = P.slat_grille(F, fch, it, pitch=0.034, bar=0.0055, depth=0.034, thick=0.016, axis=1)
    objs.append(P.mesh('ev_intake_v', V, Fc, coll, 'CarTrim', smooth=False))
    hch = WrapChart(F, 0.75, 1.3, front=True)
    ich = WrapChart(F, 0.42, 1.3, front=True)
    bch = WrapChart(F, 0.68, 1.3, front=True)
    for side in (1, -1):
        bc = bch if side > 0 else bch.mirrored()
        cuts.append(ribbon_cutter(F, bc, bch.uv(BUMPER_SPLIT), extend=(0.004, 0.0)))
        hc = hch if side > 0 else hch.mirrored()
        ic = ich if side > 0 else ich.mirrored()
        t = C.tag(side)
        lamp = rounded_poly(hch.uv([('y', LAMP_Y0, LAMP_Z0), ('y', LAMP_Y1, LAMP_Z0), ('y', LAMP_Y1, LAMP_Z1),
                                    ('y', LAMP_Y0, LAMP_Z1)]), 0.014, 5)
        cuts.append(P.lamp_cutter(F, hc, lamp, depth=0.05))
        objs.append(C.back_plate(F, hc, lamp, 0.03, coll, f'ev_hlback_{t}'))
        objs += _lamp_cluster(F, hc, hch, coll, f'ev_hl_{t}', 0.562, 0.842, 0.722, 0.778, 3, 10,
                              ['CarDRL', 'CarHeadlight', 'CarDRL'], 0.028, 0.0205, ind_col=0)
        # air curtain with vertical vanes
        ac = rounded_poly(ich.uv(AIR_CURTAIN), 0.01, 4)
        cuts.append(P.opening_cutter(F, ic, ac, depth=0.06, chamfer=0.002))
        V, Fc = P.slat_grille(F, ic, ac, pitch=0.022, bar=0.004, depth=0.012, thick=0.02, axis=1)
        if len(V):
            objs.append(P.mesh(f'ev_curtain_{t}', V, Fc, coll, 'CarTrim', smooth=False))
    return cuts, objs


# ------------------------------------------------------------------------------------- rear end
TAIL_BAND = (0.842, 0.928, 1.040)
TAILGATE_LOW = [(0.80, 0.912), (0.80, 0.70), (0.765, 0.648), (0.70, 0.64), (0.0, 0.64)]
TAILGATE_UP = [(0.70, 1.43), (0.75, 1.25), (0.81, 1.10), (0.83, 1.052)]
PLATE_RECESS = [(-0.31, 0.39), (0.31, 0.39), (0.31, 0.60), (-0.31, 0.60)]
DIFFUSER = [(-0.80, 0.17), (0.80, 0.17), (0.835, 0.25), (0.79, 0.355), (-0.79, 0.355), (-0.835, 0.25)]


def build_rear(F, coll):
    from carlib import parts as P
    from carlib.surf import WrapChart, rear_chart, ribbon_cutter, raycast
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    rch = rear_chart()
    yb, z0, z1 = TAIL_BAND
    band = rounded_poly([(-yb, z0), (yb, z0), (yb, z1), (-yb, z1)], [0.03, 0.03, 0.02, 0.02], 6)
    cuts.append(P.lamp_cutter(F, rch, band, depth=0.04))
    objs.append(C.back_plate(F, rch, band, 0.026, coll, 'ev_band_rear'))
    tch = WrapChart(F, 0.98, -1.3, front=False)
    for side in (1, -1):
        tc = tch if side > 0 else tch.mirrored()
        t = C.tag(side)
        objs += _lamp_cluster(F, tc, tch, coll, f'ev_tl_{t}', 0.535, 0.815, 0.950, 1.018, 3, 10,
                              ['CarTaillight', 'CarTaillight', 'CarTaillight'], 0.034, 0.022, ind_col=None)
        # amber + reverse pixels at the inner end of each cluster
        V, Fc = C.pixel_grid(F, tc, [(float(tch.s_of_y(0.50)), z) for z in (0.950, 0.984, 1.018)], 0.022, 0.016, 0.007)
        objs.append(P.mesh(f'ev_tlind_{t}', V, Fc, coll, 'CarIndicator', smooth=False))
        # tailgate shut lines (above and below the light band)
        cuts.append(ribbon_cutter(F, rch, C.mirror_y(TAILGATE_UP, side)))
        # red reflector strips at the bumper corners
        rf = WrapChart(F, 0.40, -1.3, front=False)
        rfc = rf if side > 0 else rf.mirrored()
        S, D, N = P.chart_curve(F, rfc, rf.uv([('y', 0.80, 0.33), ('y', 0.80, 0.47)]), depth=0.002, step=0.01)
        V, Fc = P.sweep(S, P.rect_profile(0.016, 0.006, 0.002), up=N)
        objs.append(C.solid(f'ev_reflector_{t}', V, Fc, coll, 'CarTaillight', angle=40))
    low = TAILGATE_LOW + [(-y, z) for y, z in reversed(TAILGATE_LOW[:-1])]
    cuts.append(ribbon_cutter(F, rch, low))
    pr = rounded_poly(PLATE_RECESS, 0.03, 6)
    cuts.append(P.opening_cutter(F, rch, pr, depth=0.016, chamfer=0.003, wall='CarPaint'))
    # diffuser: opening, seven fins, accent lip, triangular rear fog lamp
    df = rounded_poly(DIFFUSER, 0.03, 5)
    cuts.append(P.opening_cutter(F, rch, df, depth=0.12, chamfer=0.002))
    S, _, _ = raycast(F, rch, np.array([[0.0, 0.30]]))
    x0 = S[0, 0] + 0.11
    prof = [(x0 - 0.125, 0.175), (x0 + 0.01, 0.175), (x0 + 0.01, 0.26), (x0 - 0.115, 0.345)]
    V, Fc = C.fins(prof, [-0.60, -0.40, -0.20, 0.20, 0.40, 0.60], 0.006)
    objs.append(P.mesh('ev_diffuser_fins', V, Fc, coll, 'CarTrim', smooth=False))
    ys = np.linspace(-0.80, 0.80, 60)
    path = np.stack([np.full_like(ys, x0 - 0.125), ys, np.full_like(ys, 0.178)], 1)
    V, Fc = P.sweep(path, [(-0.006, -0.006), (0.004, -0.006), (0.006, 0.006), (-0.006, 0.006)][::-1], up=(1, 0, 0))
    objs.append(C.solid('ev_diffuser_accent', V, Fc, coll, 'CarPaintAccent', smooth=False))
    ramp = [(x0 + 0.25, -0.80, 0.181), (x0 + 0.25, 0.80, 0.181), (x0 - 0.10, 0.80, 0.335), (x0 - 0.10, -0.80, 0.335)]
    objs.append(P.mesh('ev_diffuser_ramp', np.array(ramp), [[3, 2, 1, 0]], coll, 'CarTrim', smooth=False))
    tri = [(0.0, 0.262), (0.045, 0.335), (-0.045, 0.335)]
    xt = x0 - 0.10
    Vt = np.array([(xt, y, z) for y, z in tri] + [(xt + 0.03, y, z) for y, z in tri])
    Ft = [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]]
    objs.append(C.solid('ev_fog', Vt, Ft, coll, 'CarTaillight', smooth=False))
    return cuts, objs


# ---------------------------------------------------------------------------------- extras
MIRROR = dict(c=(0.60, 1.03, 1.118), r=(0.062, 0.118, 0.058), e=4.0, mount=(0.70, 1.0), mount_y=0.86, back=0.548)


def build_extras(F, coll):
    from carlib import parts as P
    from carlib.surf import WrapChart, raycast, rear_chart
    from carlib.sdf import catmull, sd_polygon, sd3_extrude
    cuts, objs = [], []
    for side in (1, -1):
        t = C.tag(side)
        objs += C.build_mirror(F, coll, 'ev', MIRROR, side)
        objs.append(C.arch_cladding(F, coll, f'ev_clad_f_{t}', ARCH_F, side, width=0.05, proud=0.014, z_min=0.21))
        objs.append(C.arch_cladding(F, coll, f'ev_clad_r_{t}', ARCH_R, side, width=0.05, proud=0.014, z_min=0.21))
        sk, path = C.sill_skirt(F, coll, f'ev_skirt_{t}', side, 0.99, -0.99, 0.245,
                                prof=[(-0.02, -0.05), (0.012, -0.05), (0.016, 0.0), (0.006, 0.02), (-0.02, 0.022)])
        objs.append(sk)
        # accent blade under the skirt
        blade = path + np.array([0, side * 0.006, -0.054])
        V, Fc = P.sweep(blade[2:-2], [(-0.02 * side, -0.004), (0.012 * side, -0.004), (0.012 * side, 0.004),
                                      (-0.02 * side, 0.004)], up=(0, 0, 1))
        objs.append(C.solid(f'ev_skirt_accent_{t}', V, Fc, coll, 'CarPaintAccent', angle=40))
        objs.append(C.underglow(coll, f'ev_underglow_{t}', side, 0.90, -0.90, 0.80, 0.168))
    # front accent splitter lip
    wch = WrapChart(F, 0.22, 1.3, front=True)
    s_end = float(wch.s_of_x(1.99))
    ss = np.linspace(0, s_end, 90)
    S, _, _ = raycast(F, wch, np.stack([ss, np.full_like(ss, 0.22)], 1))
    Sm = S[::-1].copy()
    Sm[:, 1] *= -1
    path = np.vstack([Sm[:-1], S])
    V, Fc = P.sweep(path, [(-0.03, -0.05), (0.03, -0.05), (0.034, -0.042), (0.026, -0.036), (-0.03, -0.034)],
                    up=(0, 0, 1))
    objs.append(C.solid('ev_splitter', V, Fc, coll, 'CarPaintAccent', angle=40))
    V, Fc = P.sweep(path, [(-0.035, -0.034), (0.006, -0.034), (0.006, -0.02), (-0.035, -0.012)], up=(0, 0, 1))
    objs.append(C.solid('ev_splitter_black', V, Fc, coll, 'CarTrim', angle=40))
    # roof wing (two elements) + triangular high-mounted stop lamp
    sec = catmull([(-1.86, 1.572), (-2.02, 1.606), (-2.22, 1.606), (-2.36, 1.578), (-2.365, 1.560), (-2.34, 1.552),
                   (-2.18, 1.56), (-2.02, 1.556)], 6, closed=True)
    sec2 = catmull([(-2.19, 1.512), (-2.30, 1.534), (-2.40, 1.531), (-2.415, 1.506), (-2.30, 1.498)], 4, closed=True)

    def wingf(Pw):
        x, y, z = Pw[:, 0], Pw[:, 1], Pw[:, 2]
        zz = z + crown(x) * y * y + 0.02 * y ** 4
        r1, r2, r3 = 0.006, 0.005, 0.004             # rounded extrusions (no razor edges for the mesher)
        d1 = sd3_extrude(sd_polygon(x, zz, sec) + r1, y, 0.66 - r1) - r1
        d2 = sd3_extrude(sd_polygon(x, zz, sec2) + r2, y, 0.58 - r2) - r2
        ep = sd3_extrude(sd_polygon(x, zz, [(-2.20, 1.50), (-2.40, 1.505), (-2.37, 1.575), (-2.22, 1.58)]) + r3,
                         np.abs(y) - 0.58, 0.008 - r3) - r3
        return smin(smin(d1, d2, 0.004), ep, 0.006)
    objs.append(P.implicit_part('ev_wing', wingf, ((-2.45, -0.70, 1.45), (-1.80, 0.70, 1.64)), 0.0045, coll,
                                'CarPaint', h0=0.018))
    tri = [(0.0, 1.546), (0.05, 1.578), (-0.05, 1.578)]
    xt = -2.376
    Vt = np.array([(xt, y, z) for y, z in tri] + [(xt + 0.03, y, z) for y, z in tri])
    Ft = [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]]
    objs.append(C.solid('ev_brakelight', Vt, Ft, coll, 'CarTaillight', smooth=False))
    # shark-fin antenna
    fin = catmull([(-1.40, 1.58), (-1.55, 1.635), (-1.62, 1.64), (-1.64, 1.58)], 6, closed=True)

    def aff(Pw):
        x, y, z = Pw[:, 0], Pw[:, 1], Pw[:, 2]
        hw = 0.032 * np.clip((x + 1.66) / 0.08, 0.3, 1.0)
        return sd3_extrude(sd_polygon(x, z, fin), y, hw) - 0.004
    objs.append(P.implicit_part('ev_antenna', aff, ((-1.68, -0.06, 1.55), (-1.36, 0.06, 1.66)), 0.004, coll,
                                'CarTrim', h0=0.016))
    objs += C.plate(F, coll, 'ev', 'front', 0.592, 0.006)
    objs += C.plate(F, coll, 'ev', 'rear', 0.495, 0.012)
    objs.append(C.underbody(coll, 'ev_underbody', [(2.22, 0.60), (1.98, 0.60), (1.98, 0.55), (1.02, 0.55),
                                                   (1.02, 0.84), (-1.02, 0.84), (-1.02, 0.55), (-1.98, 0.55),
                                                   (-1.98, 0.62), (-2.25, 0.60)], 0.18))
    return cuts, objs


# ------------------------------------------------------------------------------------ assembly
PAINT = (0.075, 0.20, 0.42)
MAT_TUNE = {
    'CarPaint': dict(metallic=0.55, rough=0.34, coat=0.6, coat_rough=0.18),
    'CarPaintAccent': dict(base=(0.95, 0.12, 0.02), metallic=0.2, rough=0.3),
    'CarRim': dict(base=(0.10, 0.10, 0.11), metallic=1.0, rough=0.32),
    'CarCaliper': dict(base=(0.80, 0.04, 0.02)),
}
BUILDERS = (build_glazing, build_front, build_rear, build_extras)

# high-floor (battery) five-seat cabin with an open load area behind the rear bench
CABIN = dict(x0=1.04, x1=-1.98, floor=0.38, seats=[(-0.12, 0.38, 0.72, 'seat'), (-0.12, -0.38, 0.72, 'seat'),
                                                   (-1.05, 0.0, 0.74, 'bench')],
             dash=(0.52, 1.07), drive=1, head=(0.0, -1.70, 0.60), dash_hw=0.80)


def wheel_spec():
    from carlib.wheels import WheelSpec
    return WheelSpec(rim_in=21, width_mm=275, aspect=35, rim_w_in=9.5, style='blade10', spokes=10, dish=0.034,
                     disc_r=0.195, spoke_w=0.0105, twist=0.45, cap_r=0.034, lip=0.014)


def build(export=True, h=0.0125):
    return C.build_car(__import__(__name__), export=export, h=h)
