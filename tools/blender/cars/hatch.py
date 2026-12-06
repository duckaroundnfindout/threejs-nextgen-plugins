"""C-segment 5-door hot hatch (proportions of a 2019 European sporty-trim hot hatch).

L 4340  WB 2650  W 1795  H 1450 (mm). Front overhang 895, rear 795. 225/40 R18 tyres.
All profiles authored from the owner's side/front/top/rear reference views.
"""
import numpy as np
from carlib.sdf import Spline, Pchip, hinge, s5, smin, smax, bump, gauss
from carlib.body import Body, Well
from carlib import common as C

NAME = 'hatch'
L, XF, XR = 4.34, 2.17, -2.17
AXF, AXR = 1.275, -1.375
TYRE_R = 0.3185
TRACK_F, TRACK_R = 1.555, 1.563          # wheel centre-to-centre
ARCH_R = 0.358
ARCH_CZ = TYRE_R + 0.008                 # ~47 mm tyre-to-arch gap

# ------------------------------------------------------------------------------------------ top
bonnet = Spline([(2.30, 0.722), (2.10, 0.776), (2.00, 0.804), (1.85, 0.842), (1.65, 0.886),
                 (1.45, 0.925), (1.25, 0.953), (1.05, 0.974), (0.8, 0.99)], 'linear')
WS_X0, WS_Z0, WS_SLOPE = 0.97, 1.0, 0.545
roof = Spline([(0.6, 1.418), (0.2, 1.440), (-0.3, 1.452), (-0.8, 1.450), (-1.2, 1.440),
               (-1.5, 1.418), (-1.8, 1.38)], 'linear')
RG_X0, RG_Z0, RG_SLOPE = -1.66, 1.352, 0.86
crown = Spline([(2.2, 0.075), (1.2, 0.08), (0.6, 0.07), (0.0, 0.08), (-0.5, 0.085), (-1.5, 0.08), (-2.2, 0.085)])


def zc(x):
    ws = WS_Z0 + (WS_X0 - x) * WS_SLOPE
    rg = RG_Z0 + (x - RG_X0) * RG_SLOPE
    z = smax(bonnet(x), ws, 0.035)          # concave cowl
    z = smin(z, roof(x), 0.16)              # windscreen header
    z = smin(z, rg, 0.12)                   # roof -> rear glass
    return z


# two bonnet creases running from the grille's upper corners back to the A-pillar bases
yc_bonnet = Spline([(0.9, 0.66), (1.2, 0.60), (1.6, 0.52), (2.0, 0.44), (2.3, 0.40)])


def ztop(x, ay):
    z = zc(x) - crown(x) * ay * ay - 0.03 * ay ** 4
    return z - 0.07 * hinge(ay - yc_bonnet(x), 0.004) * s5(0.92, 1.12, x)


# ----------------------------------------------------------------------------------------- side
W = Spline([(2.3, 0.80), (2.0, 0.82), (1.75, 0.845), (1.5, 0.862), (1.2, 0.868), (0.0, 0.870),
            (-1.2, 0.870), (-1.55, 0.862), (-1.8, 0.845), (-2.05, 0.82), (-2.3, 0.80)])
z_sh = Spline([(2.3, 0.77), (2.0, 0.785), (1.62, 0.808), (0.8, 0.848), (-0.135, 0.886),
               (-1.0, 0.925), (-1.69, 0.985), (-2.3, 1.02)])
z_belt = Spline([(1.4, 0.985), (1.0, 0.99), (0.0, 1.012), (-1.0, 1.035), (-1.5, 1.03), (-2.0, 1.02)])
gw = Spline([(1.4, 0.32), (0.5, 0.30), (-0.8, 0.22), (-1.3, 0.12), (-2.2, 0.10)])
z_lc = Spline([(1.6, 0.33), (0.8, 0.372), (0.0, 0.44), (-0.88, 0.505), (-1.6, 0.56)])
g_gh = Spline([(2.0, 0.14), (1.3, 0.085), (1.0, 0.058), (0.6, 0.022), (0.2, 0.004), (-0.4, 0.0),
               (-0.9, 0.006), (-1.2, 0.025), (-1.5, 0.06), (-1.8, 0.10), (-2.1, 0.13)])
Z_SILL = 0.285


def flare(x, z):
    # wheel-arch lips: the flare starts right at the arch edge so the lip reads crisply
    r = np.hypot(x - AXF, (z - ARCH_CZ) * 1.1)
    f = 0.030 * (1 - s5(ARCH_R + 0.004, ARCH_R + 0.24, r))
    r2 = np.hypot(x - AXR, (z - ARCH_CZ) * 1.1)
    f += 0.024 * (1 - s5(ARCH_R + 0.004, ARCH_R + 0.28, r2))
    return f


def Y(x, z):
    y = W(x) + flare(x, z)
    y -= 0.05 * (z - 0.66) ** 2                                   # taut door section
    y -= 0.40 * hinge(z - z_sh(x), 0.0035)                         # crisp shoulder crease
    y += 0.006 * np.exp(-((z - z_sh(x)) / 0.045) ** 2)            # light-catching edge at the crease
    y -= g_gh(x) * s5(z_belt(x) - 0.03, z_belt(x) - 0.03 + gw(x), z)      # glasshouse plan taper
    # lower door crease + inset scoop down to the sill (fades out ahead of the front door)
    fade = s5(1.15, 0.75, x) * s5(-1.75, -1.35, x)
    y -= fade * (0.16 * hinge(z_lc(x) - z, 0.004) - 0.16 * hinge(Z_SILL - z, 0.012))
    return y


# ---------------------------------------------------------------------------------- front/rear
xf0 = Spline([(0.10, 2.06), (0.18, 2.115), (0.28, 2.155), (0.42, 2.169), (0.56, 2.17), (0.64, 2.163),
              (0.72, 2.138), (0.78, 2.105), (0.84, 2.04), (0.90, 1.95)], 'linear')
xr0 = Spline([(0.12, -2.06), (0.20, -2.115), (0.30, -2.152), (0.45, -2.168), (0.62, -2.172), (0.80, -2.170)],
             'linear')


def Xf(ay, z):
    # plan curvature grows with height: the lamp/fender corner sweeps back into a wedge
    return xf0(z) - 0.10 * ay ** 2 - (0.38 + 0.55 * s5(0.42, 0.86, z)) * ay ** 4


def Xr(ay, z):
    # bumper-top crease at z ~ 0.80: tailgate above leans forward
    return xr0(z) + 0.42 * hinge(z - 0.80, 0.006) + 0.6 * hinge(z - 0.98, 0.03) + 0.21 * ay ** 2 + 0.26 * ay ** 4


zb = Spline([(2.3, 0.19), (2.0, 0.172), (1.6, 0.175), (0.0, 0.18), (-1.7, 0.188), (-2.3, 0.195)])
r_top = Spline([(2.3, 0.032), (2.0, 0.035), (1.6, 0.04), (1.1, 0.04), (0.7, 0.035), (0.3, 0.04), (0.0, 0.06),
                (-1.0, 0.07), (-1.6, 0.065), (-2.3, 0.06)])


def body_field():
    wells = [Well(AXF, ARCH_CZ, ARCH_R, 0.52, fillet=0.010), Well(AXR, ARCH_CZ, ARCH_R - 0.003, 0.52, fillet=0.010)]
    return Body(Y, ztop, Xf, Xr, zb, 0.045, 0.07, r_top, 0.03, wells)


BBOX = ((-2.25, -0.95, 0.15), (2.25, 0.95, 1.5))


FLOOR_Z = 0.24


def shell_field():
    return Body(Y, ztop, Xf, Xr, zb, 0.045, 0.07, r_top, 0.03, ())


# ------------------------------------------------------------------------------- panel layout
# side elevation (x, z) - left side; mirrored for the right side
DOOR_FRONT = [(1.00, 1.06), (0.93, 0.99), (0.872, 0.90), (0.858, 0.75), (0.856, 0.50), (0.862, 0.34),
              (0.875, 0.29), (0.90, 0.277), (0.0, 0.272), (-0.9, 0.277), (-0.93, 0.29)]
B_PILLAR = [(-0.262, 1.08), (-0.268, 0.80), (-0.275, 0.50), (-0.28, 0.23)]
FUEL = dict(cx=-1.47, cz=0.905, hw=0.085, hh=0.062, r=0.02)


def rear_door_line():
    # rear door rear edge: from the C-pillar down, then concentric with the rear arch to the sill
    pts = [(-1.18, 1.12), (-1.215, 1.0), (-1.235, 0.86), (-1.22, 0.78)]
    R = ARCH_R + 0.045
    for a in np.linspace(np.radians(62), np.radians(178), 14):
        pts.append((AXR + R * np.cos(a), ARCH_CZ + R * np.sin(a)))
    pts.append((AXR + R * np.cos(np.radians(178)) + 0.01, 0.23))
    return pts


def cutters(F):
    from carlib.build import arch_cutter
    from carlib.surf import ribbon_cutter, prism_cutter, side_chart
    from carlib.sdf import rounded_poly
    out = []
    for s in (1, -1):
        out.append(arch_cutter(F, AXF, ARCH_CZ, ARCH_R, sign=s))
        out.append(arch_cutter(F, AXR, ARCH_CZ, ARCH_R - 0.003, sign=s))
        ch = side_chart(s)
        out.append(ribbon_cutter(F, ch, DOOR_FRONT))
        out.append(ribbon_cutter(F, ch, B_PILLAR))
        out.append(ribbon_cutter(F, ch, rear_door_line()))
    f = FUEL
    poly = rounded_poly([(f['cx'] - f['hw'], f['cz'] - f['hh']), (f['cx'] + f['hw'], f['cz'] - f['hh']),
                         (f['cx'] + f['hw'], f['cz'] + f['hh']), (f['cx'] - f['hw'], f['cz'] + f['hh'])], f['r'])
    out.append(ribbon_cutter(F, side_chart(1), poly, closed=True))
    return out


# ------------------------------------------------------------------------------------ glazing
DLO_FRAME = [(0.835, 0.984), (0.6, 0.992), (-0.25, 1.011), (-1.05, 1.034), (-1.20, 1.044), (-1.32, 1.068),
             (-1.408, 1.096), (-1.395, 1.13), (-1.33, 1.21), (-1.26, 1.30), (-1.19, 1.350), (-0.85, 1.366),
             (-0.25, 1.371), (0.0, 1.358), (0.1, 1.342), (0.2, 1.313), (0.3, 1.275), (0.4, 1.232), (0.5, 1.18),
             (0.6, 1.122), (0.7, 1.06)]
DLO_PANES = [
    [(0.795, 1.000), (-0.198, 1.022), (-0.203, 1.353), (-0.05, 1.348), (0.08, 1.333), (0.2, 1.300),
     (0.3, 1.262), (0.4, 1.218), (0.5, 1.166), (0.6, 1.107), (0.7, 1.046)],
    [(-0.318, 1.025), (-1.045, 1.046), (-1.05, 1.346), (-0.85, 1.353), (-0.318, 1.357)],
    [(-1.10, 1.05), (-1.20, 1.058), (-1.315, 1.083), (-1.375, 1.104), (-1.32, 1.18), (-1.255, 1.27), (-1.19, 1.318),
     (-1.10, 1.333)],
]
WS_FRAME = [(0.975, 0.0), (0.965, 0.40), (0.935, 0.62), (0.88, 0.700), (0.70, 0.680), (0.50, 0.650),
            (0.30, 0.618), (0.16, 0.585), (0.13, 0.3), (0.125, 0.0)]
WS_GLASS = [(0.962, 0.0), (0.952, 0.40), (0.922, 0.605), (0.872, 0.680), (0.70, 0.661), (0.50, 0.632),
            (0.30, 0.600), (0.175, 0.568), (0.147, 0.3), (0.142, 0.0)]
RG_FRAME = [(0.0, 1.025), (0.45, 1.032), (0.60, 1.045), (0.625, 1.08), (0.605, 1.20), (0.56, 1.29), (0.50, 1.335),
            (0.0, 1.34)]
RG_GLASS = [(0.0, 1.04), (0.44, 1.047), (0.585, 1.058), (0.605, 1.085), (0.587, 1.195), (0.545, 1.28),
            (0.49, 1.32), (0.0, 1.325)]


def sym(poly, axis=1):
    """Close a half outline that starts and ends on the centre line (coord `axis` == 0) into a
    full outline mirrored about y = 0."""
    p = [tuple(q) for q in poly]
    back = []
    for q in reversed(p):
        if abs(q[axis]) > 1e-9:
            r = list(q)
            r[axis] = -r[axis]
            back.append(tuple(r))
    return p + back


def build_glazing(F, coll):
    from carlib.parts import glazing
    from carlib.surf import side_chart, top_chart, rear_chart
    cuts, objs = [], []
    for s in (1, -1):
        c, o = glazing(f'hatch_dlo_{"L" if s > 0 else "R"}', F, side_chart(s), DLO_FRAME, DLO_PANES, coll)
        cuts.append(c)
        objs += o
    c, o = glazing('hatch_ws', F, top_chart(), sym(WS_FRAME), [sym(WS_GLASS)], coll, frame_depth=0.006)
    cuts.append(c)
    objs += o
    c, o = glazing('hatch_rg', F, rear_chart(), sym(RG_FRAME, 0), [sym(RG_GLASS, 0)], coll, frame_depth=0.006)
    cuts.append(c)
    objs += o
    return cuts, objs


# ------------------------------------------------------------------------------------ front end
# headlight / intakes are authored directly in WrapChart (s, z): s = arc length round the nose
HEADLIGHT = [(0.47, 0.702), (0.60, 0.733), (0.75, 0.765), (0.90, 0.795), (1.02, 0.812), (1.10, 0.825),
             (1.06, 0.808), (0.95, 0.765), (0.85, 0.708), (0.75, 0.663), (0.62, 0.650), (0.52, 0.658), (0.47, 0.680)]
HL_PROJ = [((0.615, 0.692), 0.025), ((0.738, 0.709), 0.025)]
HL_DRL = [(0.50, 0.669), (0.62, 0.661), (0.75, 0.673), (0.85, 0.713), (0.95, 0.768), (1.05, 0.806)]
HL_IND = [(0.82, 0.774), (0.95, 0.797), (1.05, 0.812)]
HL_BLADE = [(0.56, 0.716), (0.75, 0.750), (0.90, 0.779), (1.03, 0.801)]
GRILLE = [(-0.44, 0.665), (0.44, 0.665), (0.49, 0.585), (0.36, 0.365), (0.33, 0.355), (-0.33, 0.355), (-0.36, 0.365),
          (-0.49, 0.585)]
LOWER_SLOT = [(-0.50, 0.325), (0.50, 0.325), (0.56, 0.30), (0.52, 0.256), (-0.52, 0.256), (-0.56, 0.30)]
SIDE_INTAKE = [(0.58, 0.455), (0.72, 0.470), (0.86, 0.486), (0.905, 0.462), (0.885, 0.36), (0.80, 0.322), (0.60, 0.326),
               (0.575, 0.345)]
SIDE_FIN = [(0.60, 0.447), (0.72, 0.461), (0.85, 0.476)]
BONNET_LINE = [(0.95, 0.70), (1.2, 0.725), (1.45, 0.745), (1.65, 0.745), (1.82, 0.70), (1.95, 0.60), (2.03, 0.48),
               (2.065, 0.32), (2.075, 0.15), (2.078, 0.0)]
BUMPER_SPLIT_F = [(1.60, 0.80), (1.58, 0.72), (1.555, 0.65), (1.53, 0.60)]


def _rp(poly, r=0.02):
    from carlib.sdf import rounded_poly
    return rounded_poly(poly, r, 6)


outline_trim = C.outline_trim


def build_front(F, coll):
    from carlib import parts as P
    from carlib.surf import WrapChart, front_chart, top_chart, side_chart, ribbon_cutter, raycast
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    fch = front_chart()
    # cascading grille: hex opening, dark mesh, thin satin surround ------------------------------
    g = _rp(GRILLE, 0.015)
    cuts.append(P.opening_cutter(F, fch, g, depth=0.08, chamfer=0.0025))
    V, Fc = P.hex_grille(F, fch, g, cell=0.042, bar=0.0055, depth=0.026, thick=0.012, margin=0.004)
    objs.append(P.mesh('hatch_grille', V, Fc, coll, 'CarTrim', angle=30))
    objs.append(outline_trim(F, fch, g, coll, 'hatch_grille_surround'))
    # wide low central intake with bars
    ls = _rp(LOWER_SLOT, 0.015)
    cuts.append(P.opening_cutter(F, fch, ls, depth=0.06, chamfer=0.0015))
    V, Fc = P.slat_grille(F, fch, ls, pitch=0.018, bar=0.004, depth=0.014, thick=0.02, axis=0)
    objs.append(P.mesh('hatch_lowslot', V, Fc, coll, 'CarTrim'))
    hch = WrapChart(F, 0.74, 1.3, front=True)
    ich = WrapChart(F, 0.42, 1.3, front=True)
    for side in (1, -1):
        hc = hch if side > 0 else hch.mirrored()
        ic = ich if side > 0 else ich.mirrored()
        tag = C.tag(side)
        # swept headlight: dark housing, two projectors, chrome blade, DRL light guide, indicator
        hl = rounded_poly(np.array(HEADLIGHT), 0.010, 5)
        cuts.append(P.lamp_cutter(F, hc, hl, depth=0.055))
        for uv, r in HL_PROJ:
            S, D, N = P.chart_curve(F, hc, [uv], depth=0.03)
            ax = (1, 0.10 * side, 0)
            for V, Fc, m in P.projector(S[0], ax, r=r, length=0.03):
                objs.append(P.mesh(f'hatch_proj_{tag}', V, Fc, coll, m))
            Vb, Fb = P.lathe([(r * 1.36, 0.0), (r * 1.9, -0.012), (r * 2.1, -0.016)], 40, 'x')
            Vb = Vb @ P._rot_x_to(ax).T + S[0]
            objs.append(P.mesh(f'hatch_projbezel_{tag}', Vb, Fb, coll, 'CarTrim'))
        for nm, pts, d, prof, mat in (('hlblade', HL_BLADE, 0.024, P.rect_profile(0.004, 0.014, 0.0015), 'CarChrome'),
                                      ('drl', HL_DRL, 0.012, P.rect_profile(0.006, 0.010, 0.002), 'CarDRL'),
                                      ('ind', HL_IND, 0.014, P.rect_profile(0.005, 0.008, 0.002), 'CarIndicator')):
            S, D, N = P.chart_curve(F, hc, pts, depth=d, step=0.006)
            V, Fc = P.sweep(S, prof, up=N)
            objs.append(C.solid(f'hatch_{nm}_{tag}', V, Fc, coll, mat))
        V, T, Nn = P.patch(F, hc, hl, offset=0.044, h=0.01, normal_offset=False)
        objs.append(P.obj_from_tris(f'hatch_hlback_{tag}', V, T, Nn, coll, 'CarLampHousing'))
        objs.append(outline_trim(F, hc, hl, coll, f'hatch_hllens_{tag}', mat='CarChrome', grow=-0.004, w=0.004,
                                 h=0.0015))
        # outer intake with an LED 'wing' fin across its top and horizontal vanes
        si = rounded_poly(np.array(SIDE_INTAKE), 0.012, 5)
        cuts.append(P.opening_cutter(F, ic, si, depth=0.06, chamfer=0.002))
        V, Fc = P.slat_grille(F, ic, si, pitch=0.026, bar=0.005, depth=0.016, thick=0.02, axis=0)
        if len(V):
            objs.append(P.mesh(f'hatch_sidevanes_{tag}', V, Fc, coll, 'CarTrim'))
        S, D, N = P.chart_curve(F, ic, SIDE_FIN, depth=0.006, step=0.004)
        V, Fc = P.sweep(S, P.rect_profile(0.008, 0.012, 0.003), up=N)
        objs.append(C.solid(f'hatch_wingfin_{tag}', V, Fc, coll, 'CarDRL'))
        cuts.append(ribbon_cutter(F, side_chart(side), BUMPER_SPLIT_F, extend=(0.0, 0.03)))
    bl_ = BONNET_LINE + [(x, -y) for x, y in reversed(BONNET_LINE[:-1])]
    cuts.append(ribbon_cutter(F, top_chart(), bl_))
    # black lower valance + bright splitter blade wrapping to the front wheels
    wch = WrapChart(F, 0.215, 1.3, front=True)
    s_end = float(wch.s_of_x(1.62))
    ss = np.linspace(0, s_end, 90)
    S, _, _ = raycast(F, wch, np.stack([ss, np.full_like(ss, 0.215)], 1))
    Sm = S[::-1].copy()
    Sm[:, 1] *= -1
    path = np.vstack([Sm[:-1], S])
    V, Fc = P.sweep(path, [(-0.03, -0.038), (0.008, -0.038), (0.010, 0.0), (0.004, 0.012), (-0.03, 0.012)],
                    up=(0, 0, 1))
    objs.append(C.solid('hatch_valance', V, Fc, coll, 'CarTrim', angle=40))
    V, Fc = P.sweep(path, [(-0.02, -0.045), (0.026, -0.045), (0.03, -0.041), (0.026, -0.037), (-0.02, -0.037)],
                    up=(0, 0, 1))
    objs.append(C.solid('hatch_splitter', V, Fc, coll, 'CarChrome', angle=40))
    return cuts, objs


# ------------------------------------------------------------------------------------- rear end
TAIL = [('y', 0.28, 0.950), ('y', 0.40, 0.963), ('y', 0.52, 0.980), ('y', 0.62, 0.997), ('y', 0.72, 1.006),
        ('x', -1.90, 1.003), ('x', -1.845, 0.982), ('x', -1.855, 0.93), ('x', -1.915, 0.872), ('y', 0.70, 0.852),
        ('y', 0.55, 0.878), ('y', 0.42, 0.905), ('y', 0.32, 0.930)]
TAILGATE_LINE = [(0.618, 1.06), (0.575, 1.012), (0.552, 0.94), (0.550, 0.84), (0.535, 0.775), (0.48, 0.762), (0.0, 0.76)]
BUMPER_SPLIT_R = [(-1.865, 0.86), (-1.82, 0.76), (-1.75, 0.67), (-1.68, 0.60)]
PLATE_RECESS = [(-0.33, 0.42), (0.33, 0.42), (0.36, 0.61), (-0.36, 0.61)]
REAR_INSERT = [(0.47, 0.425), (0.66, 0.418), (0.79, 0.43), (0.805, 0.53), (0.70, 0.515), (0.56, 0.47)]
DIFFUSER = [(-0.70, 0.16), (0.70, 0.16), (0.74, 0.29), (0.70, 0.37), (-0.70, 0.37), (-0.74, 0.29)]
EXHAUSTS = [(-0.395, 0.272), (-0.495, 0.272)]
REFLECTOR = [(0.585, 0.488), (0.68, 0.503), (0.77, 0.515)]


def build_rear(F, coll):
    from carlib import parts as P
    from carlib.surf import WrapChart, rear_chart, side_chart, ribbon_cutter
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    rch = rear_chart()
    tch = WrapChart(F, 0.93, -1.3, front=False)
    for side in (1, -1):
        tc = tch if side > 0 else tch.mirrored()
        tag = 'L' if side > 0 else 'R'
        tl = rounded_poly(tch.uv(TAIL), 0.012, 5)
        cuts.append(P.lamp_cutter(F, tc, tl, depth=0.045))
        bars = [
            [('y', 0.31, 0.946), ('y', 0.40, 0.952), ('y', 0.50, 0.966), ('y', 0.62, 0.984), ('y', 0.71, 0.994),
             ('x', -1.895, 0.990), ('x', -1.858, 0.972)],
            [('y', 0.36, 0.929), ('y', 0.46, 0.906), ('y', 0.58, 0.885), ('y', 0.69, 0.868), ('x', -1.915, 0.884),
             ('x', -1.875, 0.925)],
        ]
        for i, b in enumerate(bars):
            S, D, N = P.chart_curve(F, tc, tch.uv(b), depth=0.010, step=0.005)
            V, Fc = P.sweep(S, P.rect_profile(0.007, 0.011, 0.0025), up=N)
            objs.append(P.mesh(f'hatch_tlbar{i}_{tag}', V, Fc, coll, 'CarTaillight'))
        # glowing inner panel on the outer (body-side) part of the lamp
        inner = rounded_poly(tch.uv([('y', 0.60, 0.93), ('y', 0.70, 0.95), ('x', -1.895, 0.955), ('x', -1.90, 0.90),
                                     ('y', 0.70, 0.885), ('y', 0.60, 0.90)]), 0.008, 4)
        V, T, Nn = P.patch(F, tc, inner, offset=0.03, h=0.01, normal_offset=False)
        objs.append(P.obj_from_tris(f'hatch_tlpanel_{tag}', V, T, Nn, coll, 'CarTaillight'))
        # amber indicator + reverse strip (inner part)
        S, D, N = P.chart_curve(F, tc, tch.uv([('y', 0.43, 0.928), ('y', 0.53, 0.938), ('y', 0.60, 0.95)]), depth=0.02,
                                step=0.005)
        V, Fc = P.sweep(S, P.rect_profile(0.012, 0.010, 0.003), up=N)
        objs.append(P.mesh(f'hatch_tlind_{tag}', V, Fc, coll, 'CarIndicator'))
        # bumper split + black lower insert with fins
        cuts.append(ribbon_cutter(F, side_chart(side), BUMPER_SPLIT_R, extend=(0.0, 0.03)))
        ins = rounded_poly([(side * y, z) for y, z in REAR_INSERT], 0.015, 4)
        cuts.append(P.opening_cutter(F, rch, ins, depth=0.03, chamfer=0.0015))
        V, Fc = P.slat_grille(F, rch, ins, pitch=0.022, bar=0.004, depth=0.008, thick=0.018, axis=1)
        if len(V):
            objs.append(P.mesh(f'hatch_rinsert_{tag}', V, Fc, coll, 'CarTrim'))
    # tailgate shut line
    tg = TAILGATE_LINE + [(-y, z) for y, z in reversed(TAILGATE_LINE[:-1])]
    cuts.append(ribbon_cutter(F, rch, tg))
    # number-plate recess (pressed, painted walls)
    pr = rounded_poly(PLATE_RECESS, 0.03, 6)
    cuts.append(P.opening_cutter(F, rch, pr, depth=0.016, chamfer=0.003, wall='CarPaint'))
    # diffuser opening + fins + exhaust tips
    df = rounded_poly(DIFFUSER, 0.03, 5)
    cuts.append(P.opening_cutter(F, rch, df, depth=0.10, chamfer=0.002))
    fins = []
    for y in (-0.27, -0.09, 0.09, 0.27):
        S, _, _ = P.raycast(F, rch, np.array([[y, 0.29]]))
        x0 = S[0, 0] + 0.10
        prof = [(x0 - 0.092, 0.20), (x0 + 0.01, 0.20), (x0 + 0.01, 0.25), (x0 - 0.092, 0.35)]
        V = []
        for dy in (-0.003, 0.003):
            V += [(px, y + dy, pz) for px, pz in prof]
        Fc = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
        fins.append((np.array(V), Fc))
    V, Fc = P.merge_meshes(fins)
    objs.append(P.mesh('hatch_diffuser_fins', V, Fc, coll, 'CarTrim', smooth=False))
    for y, z in EXHAUSTS:
        S, _, _ = P.raycast(F, rch, np.array([[y, z + 0.06]]))
        x_out = S[0, 0] - 0.012
        prof = [(0.026, -0.10), (0.031, -0.10), (0.034, -0.01), (0.036, 0.0), (0.033, 0.004), (0.029, 0.0),
                (0.027, -0.03)]
        V, Fc = P.lathe([(r, -h) for r, h in prof], 40, 'x')
        V[:, 0] += x_out
        V[:, 1] += y
        V[:, 2] += z
        objs.append(P.mesh('hatch_exhaust', V, Fc, coll, 'CarChrome'))
        Vd, Fd = P.lathe([(0.0, 0.05), (0.027, 0.05)], 24, 'x')
        Vd[:, 0] += x_out
        Vd[:, 1] += y
        Vd[:, 2] += z
        objs.append(P.mesh('hatch_exhaust_in', Vd, Fd, coll, 'CarTrim', smooth=False))
    # red reflectors low in the bumper, above the black side inserts
    for side in (1, -1):
        S, D, N = P.chart_curve(F, rch, [(side * y, z) for y, z in REFLECTOR], depth=0.001, step=0.01)
        V, Fc = P.sweep(S, P.rect_profile(0.012, 0.006, 0.002), up=N)
        objs.append(C.solid(f'hatch_reflector_{C.tag(side)}', V, Fc, coll, 'CarTaillight'))
    # black lower valance outboard of the diffuser
    vch = WrapChart(F, 0.20, -1.3, front=False)
    ss = np.linspace(float(vch.s_of_y(0.70)), float(vch.s_of_x(-1.76)), 50)
    from carlib.surf import raycast
    for side in (1, -1):
        vc = vch if side > 0 else vch.mirrored()
        S, _, _ = raycast(F, vc, np.stack([ss, np.full_like(ss, 0.20)], 1))
        prof = [(-0.03, -0.035), (0.012, -0.035), (0.014, 0.0), (0.006, 0.03), (-0.03, 0.03)]
        V, Fc = P.sweep(S, [(a * side, b) for a, b in prof], up=(0, 0, 1))
        objs.append(C.solid(f'hatch_rvalance_{C.tag(side)}', V, Fc, coll, 'CarTrim', angle=40))
    return cuts, objs


# ---------------------------------------------------------------------------------- extras
HANDLES = [(-0.135, 0.866), (-1.045, 0.902)]
MIRROR = dict(c=(0.585, 0.935, 1.062), r=(0.07, 0.112, 0.060), mount=(0.70, 1.0), back=0.535)


def mirror_field(side=1):
    from carlib.sdf import sd3_superellipsoid, sd3_capsule, sd3_round_box, smin, smax
    m = MIRROR
    c = np.array(m['c']) * [1, side, 1]

    def f(P):
        h = sd3_superellipsoid(P, c, m['r'], 3.0)
        a = np.array([m['mount'][0] - 0.01, side * 0.78, m['mount'][1] + 0.01])
        b = np.array([c[0] + 0.03, side * 0.86, c[2] - 0.025])
        st = sd3_capsule(P, a, b, 0.022)
        d = smin(h, st, 0.025)
        d = smax(d, m['back'] - P[:, 0], 0.004)                         # flat mirror face
        rec = sd3_round_box(P, (m['back'] - 0.004, c[1], c[2]), (0.010, m['r'][1] - 0.012, m['r'][2] - 0.012), 0.025)
        return smax(d, -rec, 0.003)
    return f


def build_extras(F, coll):
    from carlib import parts as P
    from carlib.surf import WrapChart, side_chart, front_chart, rear_chart, raycast
    from carlib.sdf import rounded_poly, sd3_round_box, sd3_extrude, sd_polygon, catmull, smax
    from carlib.mesher import mesh_implicit
    cuts, objs = [], []
    for side in (1, -1):
        tag = 'L' if side > 0 else 'R'
        sc = side_chart(side)
        # mirror housing (body colour) + mirror glass + indicator repeater
        mf = mirror_field(side)
        c = np.array(MIRROR['c']) * [1, side, 1]
        bb = (c - [0.16, 0.20, 0.10], c + [0.16, 0.20, 0.10])
        o = P.implicit_part(f'hatch_mirror_{tag}', mf, bb, 0.005, coll, 'CarPaint', h0=0.02)
        objs.append(o)
        r = MIRROR['r']
        gl = rounded_poly([(-r[1] + 0.016, -r[2] + 0.016), (r[1] - 0.016, -r[2] + 0.016), (r[1] - 0.016, r[2] - 0.016),
                           (-r[1] + 0.016, r[2] - 0.016)], 0.022, 6)
        V = np.array([(MIRROR['back'] - 0.0075, c[1] + u, c[2] + v) for u, v in gl])
        from mathutils.geometry import tessellate_polygon
        from mathutils import Vector
        tris = tessellate_polygon([[Vector((u, v, 0)) for u, v in gl]])
        objs.append(P.mesh(f'hatch_mirrorglass_{tag}', V, [list(t) for t in tris], coll, 'CarChrome', smooth=False))
        rep = np.array([(c[0] + 0.045 * np.cos(a), c[1] + side * (0.02 + 0.09 * np.sin(a)), c[2] - 0.045)
                        for a in np.linspace(-0.2, 1.1, 14)])
        V, Fc = P.sweep(rep, P.circle_profile(0.0045, 8))
        objs.append(P.mesh(f'hatch_repeater_{tag}', V, Fc, coll, 'CarIndicator'))
        # door handles (body colour) over a dark finger recess
        for i, (hx, hz) in enumerate(HANDLES):
            rec = rounded_poly([(hx - 0.095, hz - 0.026), (hx + 0.095, hz - 0.026), (hx + 0.095, hz + 0.022),
                                (hx - 0.095, hz + 0.022)], 0.02, 6)
            cuts.append(P.opening_cutter(F, sc, rec, depth=0.010, chamfer=0.0015))
            S, _, _ = raycast(F, sc, np.array([[hx, hz]]))
            S = S[0]
            from carlib.sdf import normals
            N = normals(F, S[None])[0]
            T = np.array([1.0, 0, 0])
            T -= N * np.dot(N, T)
            T /= np.linalg.norm(T)
            B = np.cross(N, T)
            Rm = np.stack([T, B, N], 1)            # local -> world
            ctr = S + N * 0.004

            def hf(Pw, ctr=ctr, Rm=Rm):
                L = (Pw - ctr) @ Rm
                return sd3_round_box(L, (0, 0, 0.004), (0.085, 0.016, 0.012), 0.010)
            bb = (ctr - 0.12, ctr + 0.12)
            objs.append(P.implicit_part(f'hatch_handle{i}_{tag}', hf, bb, 0.004, coll, 'CarPaint', h0=0.016))
        # black side skirt along the sill + underglow strip
        xs = np.linspace(0.88, -0.97, 60)
        S, _, ok = raycast(F, sc, np.stack([xs, np.full_like(xs, 0.228)], 1))
        path = S + np.array([0, side * 0.004, 0])
        V, Fc = P.sweep(path, [(-0.016 * side, -0.035), (0.010 * side, -0.035), (0.012 * side, 0.012), (-0.016 * side, 0.016)][::side],
                        up=(0, 0, 1))
        objs.append(P.mesh(f'hatch_skirt_{tag}', V, Fc, coll, 'CarTrim', angle=40))
        ug = np.stack([xs, np.full_like(xs, side * 0.74), np.full_like(xs, 0.172)], 1)
        V, Fc = P.sweep(ug[3:-3], P.rect_profile(0.014, 0.006))
        objs.append(P.mesh(f'hatch_underglow_{tag}', V, Fc, coll, 'CarUnderglow', smooth=False))
    # roof spoiler with third brake light
    sec = catmull([(-1.355, 1.428), (-1.48, 1.452), (-1.64, 1.448), (-1.772, 1.408), (-1.778, 1.385), (-1.765, 1.372),
                   (-1.64, 1.375), (-1.48, 1.405)], 6, closed=True)

    def spf(Pw):
        x, y, z = Pw[:, 0], Pw[:, 1], Pw[:, 2]
        zz = z + crown(x) * y * y + 0.03 * y ** 4
        d2 = sd_polygon(x, zz, sec) + 0.002
        return sd3_extrude(d2, y, 0.565 - 0.08 * np.clip((-1.45 - x) / 0.3, 0, 1)) - 0.002
    objs.append(P.implicit_part('hatch_spoiler', spf, ((-1.82, -0.62, 1.30), (-1.30, 0.62, 1.48)), 0.006, coll,
                                'CarPaint', h0=0.024))
    hb = np.array([(-1.7735, y, 1.387) for y in np.linspace(-0.16, 0.16, 20)])
    V, Fc = P.sweep(hb, P.rect_profile(0.006, 0.010, 0.002))
    objs.append(P.mesh('hatch_brakelight', V, Fc, coll, 'CarTaillight'))
    # small shark-fin antenna
    fin = catmull([(-1.07, 1.452), (-1.19, 1.492), (-1.235, 1.498), (-1.255, 1.452)], 8, closed=True)

    def aff(Pw):
        x, y, z = Pw[:, 0], Pw[:, 1], Pw[:, 2]
        hw = 0.026 * np.clip((x + 1.27) / 0.10, 0.25, 1.0) * (1 - 0.55 * np.clip((z - 1.45) / 0.05, 0, 1))
        return sd3_extrude(sd_polygon(x, z, fin), y, hw) - 0.003
    objs.append(P.implicit_part('hatch_antenna', aff, ((-1.29, -0.05, 1.42), (-1.04, 0.05, 1.51)), 0.003, coll,
                                'CarTrim', h0=0.012))
    objs += C.plate(F, coll, 'hatch', 'front', 0.425, 0.004)
    objs += C.plate(F, coll, 'hatch', 'rear', 0.512, 0.012)
    # bright window-line trim round each side DLO
    from carlib.surf import side_chart as _sc
    for side in (1, -1):
        objs.append(outline_trim(F, _sc(side), DLO_FRAME, coll, f'hatch_dlotrim_{C.tag(side)}', mat='CarChrome',
                                 grow=0.004, w=0.007, h=0.0018))
    # underbody pan (closes the open floor)
    zf = 0.19
    pan = [(2.02, 0.62), (1.74, 0.62), (1.74, 0.50), (0.84, 0.50), (0.84, 0.80), (-0.94, 0.80), (-0.94, 0.50),
           (-1.82, 0.50), (-1.82, 0.66), (-1.95, 0.60)]
    poly = pan + [(x, -y) for x, y in reversed(pan)]
    from mathutils.geometry import tessellate_polygon
    from mathutils import Vector
    tris = tessellate_polygon([[Vector((x, y, 0)) for x, y in poly]])
    V = np.array([(x, y, zf) for x, y in poly])
    objs.append(P.mesh('hatch_underbody', V, [list(t)[::-1] for t in tris], coll, 'CarTrim', smooth=False))
    return cuts, objs


# ------------------------------------------------------------------------------------ assembly
WHEEL_Y = 0.785
PAINT = (0.62, 0.02, 0.035)
MAT_TUNE = {'CarRim': dict(base=(0.78, 0.79, 0.81), metallic=0.9, rough=0.24)}       # machined face
BUILDERS = (build_glazing, build_front, build_rear, build_extras)

# five-seat cabin: buckets, a rear bench and a parcel shelf over the boot
CABIN = dict(x0=0.94, x1=-1.80, floor=0.30, seats=[(-0.28, 0.37, 0.56, 'seat'), (-0.28, -0.37, 0.56, 'seat'),
                                                   (-1.12, 0.0, 0.58, 'bench')],
             dash=(0.42, 0.99), drive=1, head=(0.10, -1.40, 0.56), shelf=(-1.48, 1.03), dash_hw=0.74)


def wheel_spec():
    """225/40 R18 (640 mm), twin five-spoke."""
    from carlib.wheels import WheelSpec
    return WheelSpec(rim_in=18, width_mm=225, aspect=40, rim_w_in=7.5, style='twin5', spokes=5, dish=0.026,
                     disc_r=0.165, spoke_w=0.024, twist=0.3, caliper='CarCaliper', face_ring=0.013)


def build(export=True, h=0.0125):
    return C.build_car(__import__(__name__), export=export, h=h)
