"""1990s Japanese grand-touring sports coupe (likeness of the twin-turbo straight-six era): long low
rounded nose, bubble cabin, fastback glass onto a short deck, full-width dark tail panel with
twin round lamps per side and a tall hoop wing.

L 4520  WB 2550  W 1810  H 1275 (mm). 235/40 R18 front, 265/35 R18 rear. Unbranded likeness.
"""
import numpy as np
from carlib.sdf import Spline, hinge, s5, smin, smax
from carlib.body import Body
from carlib import common as C

NAME = 'jdm'
L, XF, XR = 4.52, 2.26, -2.26
AXF, AXR = 1.30, -1.25
TYRE_R_F, TYRE_R_R = 0.3226, 0.3213
ARCH_R = 0.355
ARCH_CZ = 0.330

# ------------------------------------------------------------------------------------------ top
bonnet = Spline([(2.40, 0.56), (2.24, 0.665), (2.05, 0.725), (1.75, 0.785), (1.35, 0.845), (0.95, 0.893),
                 (0.65, 0.915)], 'linear')
WS_X0, WS_Z0, WS_SLOPE = 0.70, 0.905, 0.50
roof = Spline([(0.3, 1.205), (0.0, 1.258), (-0.35, 1.275), (-0.7, 1.266), (-1.0, 1.235)], 'linear')
RG_X0, RG_Z0, RG_SLOPE = -0.92, 1.24, 0.41
deck = Spline([(-1.5, 0.99), (-1.9, 0.982), (-2.15, 0.965), (-2.35, 0.92)], 'linear')
crown = Spline([(2.3, 0.16), (1.6, 0.13), (0.8, 0.10), (0.0, 0.13), (-0.8, 0.14), (-1.6, 0.09), (-2.3, 0.10)])


def zc(x):
    ws = WS_Z0 + (WS_X0 - x) * WS_SLOPE
    rg = RG_Z0 + (x - RG_X0) * RG_SLOPE
    z = smax(bonnet(x), ws, 0.05)
    z = smin(z, roof(x), 0.22)
    back = smax(rg, deck(x), 0.06)
    return smin(z, back, 0.16)


def ztop(x, ay):
    fender = 0.048 * np.exp(-((ay - 0.70) / 0.15) ** 2) * s5(0.62, 1.0, x) * s5(2.32, 1.95, x)
    return zc(x) - crown(x) * ay * ay - 0.05 * ay ** 4 + fender


# ----------------------------------------------------------------------------------------- side
W = Spline([(2.35, 0.70), (2.15, 0.825), (1.9, 0.878), (1.5, 0.893), (1.0, 0.878), (0.3, 0.866), (-0.4, 0.872),
            (-1.0, 0.878), (-1.5, 0.878), (-1.9, 0.862), (-2.15, 0.815), (-2.35, 0.71)])
z_sh = Spline([(2.2, 0.66), (1.5, 0.74), (0.6, 0.80), (-0.4, 0.83), (-1.4, 0.86), (-2.3, 0.86)])
z_belt = Spline([(0.8, 0.90), (0.0, 0.925), (-0.9, 0.955), (-1.5, 0.975)])
g_gh = Spline([(1.4, 0.60), (0.8, 0.36), (0.3, 0.22), (-0.6, 0.22), (-1.1, 0.30), (-1.7, 0.60)])   # glass lean (dy/dz)
Z_SILL = 0.27


def flare(x, z):
    r = np.hypot(x - AXF, (z - ARCH_CZ) * 1.05)
    f = 0.018 * (1 - s5(ARCH_R + 0.004, ARCH_R + 0.30, r))
    r2 = np.hypot(x - AXR, (z - ARCH_CZ) * 1.0)
    f += 0.030 * (1 - s5(ARCH_R + 0.004, ARCH_R + 0.42, r2))       # muscular rear haunch
    return f


def Y(x, z):
    y = W(x) + flare(x, z)
    y -= 0.15 * (z - 0.55) ** 2                                   # rounded 90s section
    y -= 0.40 * hinge(z - z_sh(x), 0.035)                          # soft shoulder roll
    y -= g_gh(x) * hinge(z - z_belt(x), 0.04)                      # glass tumblehome
    y -= 0.20 * hinge(Z_SILL - z, 0.012)
    # lower-door scoop that deepens towards the rear haunch
    y -= 0.018 * np.exp(-((z - 0.45) / 0.08) ** 2) * s5(0.80, 0.40, x) * s5(-0.95, -0.72, x) * (0.6 + 0.4 * s5(0.4, -0.7, x))
    return y


# ---------------------------------------------------------------------------------- front/rear
xf0 = Spline([(0.10, 2.13), (0.18, 2.20), (0.28, 2.245), (0.40, 2.262), (0.50, 2.258), (0.58, 2.235),
              (0.64, 2.19), (0.70, 2.10)], 'linear')
xr0 = Spline([(0.12, -2.12), (0.22, -2.20), (0.36, -2.25), (0.55, -2.262), (0.75, -2.258), (0.88, -2.235),
              (0.96, -2.17)], 'linear')


def Xf(ay, z):
    return xf0(z) - 0.25 * ay ** 2 - 0.48 * ay ** 4


def Xr(ay, z):
    return xr0(z) + 0.16 * ay ** 2 + 0.38 * ay ** 4


zb = Spline([(2.35, 0.17), (2.0, 0.15), (1.5, 0.15), (0.0, 0.155), (-1.6, 0.16), (-2.35, 0.19)])
r_top = Spline([(2.3, 0.10), (1.6, 0.09), (1.0, 0.08), (0.6, 0.05), (0.0, 0.07), (-1.0, 0.08), (-1.7, 0.10),
                (-2.3, 0.10)])


def shell_field():
    return Body(Y, ztop, Xf, Xr, zb, 0.13, 0.12, r_top, 0.03, ())


BBOX = ((-2.36, -0.96, 0.12), (2.36, 0.96, 1.30))
FLOOR_Z = 0.22


# ------------------------------------------------------------------------------- panel layout
# side elevation (x, z), left side; mirrored for the right
DOOR = [(0.555, 0.905), (0.69, 0.868), (0.765, 0.80), (0.785, 0.62), (0.782, 0.42), (0.765, 0.30), (0.735, 0.262),
        (0.0, 0.258), (-0.80, 0.262), (-0.838, 0.30), (-0.852, 0.50), (-0.858, 0.75), (-0.862, 0.93)]
FUEL = dict(cx=-1.62, cz=0.795, hw=0.062, hh=0.058, r=0.05)
HANDLE = (-0.70, 0.858)


def cutters(F):
    from carlib.build import arch_cutter
    from carlib.surf import ribbon_cutter, side_chart
    out = []
    for s in (1, -1):
        out.append(arch_cutter(F, AXF, ARCH_CZ, ARCH_R, sign=s))
        out.append(arch_cutter(F, AXR, ARCH_CZ, ARCH_R + 0.005, sign=s))
        out.append(ribbon_cutter(F, side_chart(s), DOOR))
    f = FUEL
    out.append(C.flap(F, f['cx'], f['cz'], f['hw'], f['hh'], f['r'], 1))
    return out


# ------------------------------------------------------------------------------------ glazing
DLO_FRAME = [(0.56, 0.908), (0.0, 0.916), (-0.6, 0.930), (-1.0, 0.940), (-1.25, 0.946), (-1.43, 0.953), (-1.37, 0.976),
             (-1.22, 1.014), (-1.05, 1.062), (-0.85, 1.110), (-0.6, 1.143), (-0.35, 1.154), (-0.1, 1.140), (0.05, 1.108),
             (0.2, 1.046), (0.32, 0.990), (0.44, 0.942)]
DLO_PANES = [
    [(0.50, 0.921), (-0.80, 0.938), (-0.80, 1.120), (-0.6, 1.130), (-0.35, 1.140), (-0.1, 1.126), (0.05, 1.095),
     (0.2, 1.034), (0.32, 0.980), (0.42, 0.942)],
    [(-0.86, 0.940), (-1.25, 0.958), (-1.36, 0.964), (-1.31, 0.982), (-1.20, 1.012), (-1.04, 1.055), (-0.86, 1.100)],
]
# windscreen / rear glass in the top chart (x, y), half outline from the centre line
WS_FRAME = [(0.72, 0.0), (0.715, 0.40), (0.695, 0.56), (0.645, 0.635), (0.45, 0.665), (0.30, 0.648), (0.15, 0.615),
            (0.04, 0.575), (-0.005, 0.50), (-0.02, 0.0)]
WS_GLASS = [(0.705, 0.0), (0.70, 0.40), (0.682, 0.548), (0.636, 0.618), (0.45, 0.648), (0.30, 0.632), (0.15, 0.600),
            (0.05, 0.560), (0.01, 0.49), (-0.005, 0.0)]
RG_FRAME = [(-0.86, 0.0), (-0.865, 0.44), (-0.90, 0.53), (-1.05, 0.575), (-1.25, 0.59), (-1.42, 0.565), (-1.50, 0.48),
            (-1.525, 0.0)]
RG_GLASS = [(-0.875, 0.0), (-0.88, 0.43), (-0.912, 0.515), (-1.05, 0.558), (-1.25, 0.573), (-1.41, 0.548),
            (-1.485, 0.47), (-1.51, 0.0)]


def build_glazing(F, coll):
    from carlib.parts import glazing
    from carlib.surf import side_chart, top_chart
    cuts, objs = [], []
    for s in (1, -1):
        c, o = glazing(f'jdm_dlo_{C.tag(s)}', F, side_chart(s), DLO_FRAME, DLO_PANES, coll)
        cuts.append(c)
        objs += o
    c, o = glazing('jdm_ws', F, top_chart(), C.sym(WS_FRAME), [C.sym(WS_GLASS)], coll, frame_depth=0.006)
    cuts.append(c)
    objs += o
    c, o = glazing('jdm_rg', F, top_chart(), C.sym(RG_FRAME), [C.sym(RG_GLASS)], coll, frame_depth=0.006)
    cuts.append(c)
    objs += o
    return cuts, objs


# ------------------------------------------------------------------------------------ front end
# headlights / corner ducts authored in WrapChart (s, z); mouth / plate in the front chart (y, z)
HEADLIGHT = [(0.44, 0.565), (0.50, 0.540), (0.62, 0.527), (0.78, 0.527), (0.92, 0.537), (1.03, 0.556), (1.08, 0.585),
             (1.05, 0.613), (0.95, 0.627), (0.80, 0.626), (0.64, 0.614), (0.52, 0.600), (0.455, 0.586)]
HL_LAMPS = [((0.565, 0.566), 0.024), ((0.725, 0.574), 0.031), ((0.895, 0.580), 0.031)]
HL_IND = [(0.60, 0.536), (0.75, 0.535), (0.90, 0.543), (1.00, 0.558)]
MOUTH = [(0.0, 0.205), (0.40, 0.205), (0.49, 0.235), (0.53, 0.32), (0.50, 0.40), (0.40, 0.435), (0.0, 0.445)]
DUCT = [(0.66, 0.300), (0.80, 0.300), (0.90, 0.318), (0.93, 0.36), (0.90, 0.42), (0.80, 0.435), (0.68, 0.428),
        (0.63, 0.38)]
FOG = ((0.79, 0.367), 0.034)
BONNET_LINE = [(0.74, 0.62), (1.0, 0.645), (1.4, 0.648), (1.7, 0.625), (1.92, 0.555), (2.06, 0.43), (2.13, 0.25),
               (2.16, 0.0)]
BUMPER_SPLIT = [(1.62, 0.70), (1.60, 0.62), (1.585, 0.54), (1.57, 0.47)]


def build_front(F, coll):
    from carlib import parts as P
    from carlib.surf import WrapChart, front_chart, top_chart, side_chart, ribbon_cutter, raycast
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    fch = front_chart()
    # wide central mouth with horizontal bars and a dark mesh behind
    mo = rounded_poly(C.sym(MOUTH, 0), 0.03, 6)
    cuts.append(P.opening_cutter(F, fch, mo, depth=0.10, chamfer=0.003))
    V, Fc = P.slat_grille(F, fch, mo, pitch=0.040, bar=0.006, depth=0.022, thick=0.02, axis=0)
    objs.append(P.mesh('jdm_mouth_bars', V, Fc, coll, 'CarTrim', smooth=False))
    V, Fc = P.hex_grille(F, fch, mo, cell=0.026, bar=0.004, depth=0.06, thick=0.008, margin=0.0)
    objs.append(P.mesh('jdm_mouth_mesh', V, Fc, coll, 'CarTrim', angle=30))
    hch = WrapChart(F, 0.58, 1.3, front=True)
    dch = WrapChart(F, 0.37, 1.3, front=True)
    for side in (1, -1):
        hc = hch if side > 0 else hch.mirrored()
        dc = dch if side > 0 else dch.mirrored()
        t = C.tag(side)
        # headlight: dark chrome housing, three round reflector/projector units, amber strip
        hl = rounded_poly(np.array(HEADLIGHT), 0.012, 5)
        cuts.append(P.lamp_cutter(F, hc, hl, depth=0.06))
        objs.append(C.back_plate(F, hc, hl, 0.05, coll, f'jdm_hlback_{t}'))
        for i, (uv, r) in enumerate(HL_LAMPS):
            S, D, N = P.chart_curve(F, hc, [uv], depth=0.034)
            ax = np.array([-D[0][0], -D[0][1], 0.0])
            ax /= np.linalg.norm(ax)
            for V, Fc, m in P.projector(S[0], ax, r=r, length=0.03):
                objs.append(P.mesh(f'jdm_hlunit{i}_{t}', V, Fc, coll, m))
            Vb, Fb = P.lathe([(r * 1.10, 0.004), (r * 1.45, -0.010), (r * 1.7, -0.016)], 40, 'x')
            Vb = Vb @ P._rot_x_to(ax).T + S[0]
            objs.append(P.mesh(f'jdm_hlbezel{i}_{t}', Vb, Fb, coll, 'CarChrome'))
        S, D, N = P.chart_curve(F, hc, HL_IND, depth=0.016, step=0.006)
        V, Fc = P.sweep(S, P.rect_profile(0.005, 0.010, 0.002), up=N)
        objs.append(C.solid(f'jdm_hlind_{t}', V, Fc, coll, 'CarIndicator'))
        objs.append(C.outline_trim(F, hc, hl, coll, f'jdm_hllens_{t}', mat='CarChrome', grow=-0.004, w=0.004,
                                   h=0.0015))
        # corner duct with a round lamp and vanes
        du = rounded_poly(np.array(DUCT), 0.02, 5)
        cuts.append(P.opening_cutter(F, dc, du, depth=0.07, chamfer=0.002))
        V, Fc = P.slat_grille(F, dc, du, pitch=0.022, bar=0.004, depth=0.03, thick=0.02, axis=0)
        if len(V):
            objs.append(P.mesh(f'jdm_ductvanes_{t}', V, Fc, coll, 'CarTrim', smooth=False))
        (fu, fz), fr = FOG
        S, D, N = P.chart_curve(F, dc, [(fu, fz)], depth=0.012)
        ax = np.array([1.0, 0.35 * side, 0])
        ax /= np.linalg.norm(ax)
        for V, Fc, m in P.projector(S[0], ax, r=fr, length=0.03, lens_mat='CarDRL'):
            objs.append(P.mesh(f'jdm_fog_{t}', V, Fc, coll, m))
        cuts.append(ribbon_cutter(F, side_chart(side), BUMPER_SPLIT, extend=(0.0, 0.03)))
        # amber side marker in the bumper flank
        S, D, N = P.chart_curve(F, side_chart(side), [(1.80, 0.45), (1.93, 0.45)], depth=0.002, step=0.01)
        V, Fc = P.sweep(S, P.rect_profile(0.022, 0.006, 0.003), up=N)
        objs.append(C.solid(f'jdm_marker_{t}', V, Fc, coll, 'CarIndicator', angle=40))
    bl_ = BONNET_LINE + [(x, -y) for x, y in reversed(BONNET_LINE[:-1])]
    cuts.append(ribbon_cutter(F, top_chart(), bl_))
    # black chin spoiler wrapping to the front wheels
    wch = WrapChart(F, 0.20, 1.3, front=True)
    s_end = float(wch.s_of_x(1.70))
    ss = np.linspace(0, s_end, 90)
    S, _, _ = raycast(F, wch, np.stack([ss, np.full_like(ss, 0.20)], 1))
    Sm = S[::-1].copy()
    Sm[:, 1] *= -1
    path = np.vstack([Sm[:-1], S])
    V, Fc = P.sweep(path, [(-0.03, -0.050), (0.030, -0.050), (0.034, -0.044), (0.010, 0.010), (-0.03, 0.010)],
                    up=(0, 0, 1))
    objs.append(C.solid('jdm_lip', V, Fc, coll, 'CarTrim', angle=40))
    return cuts, objs


# ------------------------------------------------------------------------------------- rear end
TAIL = [(0.33, 0.690), (0.60, 0.688), (0.86, 0.692), (0.97, 0.705), (1.02, 0.735), (1.02, 0.800), (0.97, 0.838),
        (0.86, 0.852), (0.60, 0.856), (0.33, 0.853), (0.31, 0.835), (0.31, 0.708)]
TAIL_LAMPS = [(0.50, 0.772, 0.068), (0.76, 0.772, 0.068)]
GARNISH = [(-0.285, 0.70), (0.285, 0.70), (0.285, 0.845), (-0.285, 0.845)]
HATCH_LINE = [(0.0, 0.672), (0.60, 0.672), (0.62, 0.70), (0.66, 0.870), (0.62, 0.92)]
PLATE_RECESS = [(-0.30, 0.395), (0.30, 0.395), (0.31, 0.56), (-0.31, 0.56)]
EXHAUST = (-0.50, 0.255)
REFLECTOR = [(0.62, 0.40), (0.76, 0.40)]


def _ring(center, ax, r_in, r_out, depth, n=48):
    from carlib import parts as P
    V, Fc = P.lathe([(r_in, 0.0), (r_out, 0.0), (r_out, -depth), (r_in, -depth), (r_in, 0.0)], n, 'x')
    Fc = list(Fc)
    return V @ P._rot_x_to(ax).T + center, Fc


def build_rear(F, coll):
    from carlib import parts as P
    from carlib.surf import WrapChart, rear_chart, top_chart, ribbon_cutter, raycast
    from carlib.sdf import rounded_poly
    cuts, objs = [], []
    rch = rear_chart()
    tch = WrapChart(F, 0.77, -1.3, front=False)
    # dark full-width tail garnish between the lamps
    ga = rounded_poly(GARNISH, 0.02, 5)
    cuts.append(P.lamp_cutter(F, rch, ga, depth=0.03))
    objs.append(C.back_plate(F, rch, ga, 0.02, coll, 'jdm_garnish', mat='CarTrim'))
    S, D, N = P.chart_curve(F, rch, [(-0.27, 0.772), (0.27, 0.772)], depth=0.016, step=0.01)
    V, Fc = P.sweep(S, P.rect_profile(0.008, 0.006, 0.002), up=N)
    objs.append(C.solid('jdm_garnish_line', V, Fc, coll, 'CarTaillight', angle=40))
    for side in (1, -1):
        tc = tch if side > 0 else tch.mirrored()
        t = C.tag(side)
        tl = rounded_poly(np.array(TAIL), 0.02, 5)
        cuts.append(P.lamp_cutter(F, tc, tl, depth=0.05))
        objs.append(C.back_plate(F, tc, tl, 0.04, coll, f'jdm_tlback_{t}'))
        objs.append(C.outline_trim(F, tc, tl, coll, f'jdm_tllens_{t}', mat='CarTrim', grow=-0.004, w=0.005, h=0.002))
        for i, (su, sz, r) in enumerate(TAIL_LAMPS):
            S, D, N = P.chart_curve(F, tc, [(su, sz)], depth=0.012)
            ax = np.array([-1.0, 0.12 * side * (1 + 2 * i), 0])
            ax /= np.linalg.norm(ax)
            c = S[0]
            # outer glowing ring, dark gap, inner disc (indicator on the outer lamp, reverse ring inner)
            V, Fc = _ring(c, ax, r * 0.70, r, 0.010)
            objs.append(C.solid(f'jdm_tlring{i}_{t}', V, Fc, coll, 'CarTaillight', angle=30))
            V, Fc = _ring(c - ax * 0.006, ax, r * 0.62, r * 0.70, 0.006)
            objs.append(C.solid(f'jdm_tlgap{i}_{t}', V, Fc, coll, 'CarChrome', angle=30))
            inner = 'CarIndicator' if i == 1 else 'CarChrome'
            Vd, Fd = P.lathe([(0.0, 0.0), (r * 0.62, 0.0), (r * 0.62, -0.006)], 40, 'x')
            Vd = Vd @ P._rot_x_to(ax).T + c - ax * 0.010
            objs.append(P.mesh(f'jdm_tlcore{i}_{t}', Vd, Fd, coll, inner, smooth=False))
            Vd, Fd = P.lathe([(0.0, 0.002), (r * 0.30, 0.002), (r * 0.30, -0.004)], 32, 'x')
            Vd = Vd @ P._rot_x_to(ax).T + c - ax * 0.006
            objs.append(P.mesh(f'jdm_tldot{i}_{t}', Vd, Fd, coll, 'CarTaillight', smooth=False))
        S, D, N = P.chart_curve(F, rch, [(side * y, z) for y, z in REFLECTOR], depth=0.001, step=0.01)
        V, Fc = P.sweep(S, P.rect_profile(0.014, 0.006, 0.002), up=N)
        objs.append(C.solid(f'jdm_reflector_{t}', V, Fc, coll, 'CarTaillight', angle=40))
    hl = HATCH_LINE + [(-y, z) for y, z in reversed(HATCH_LINE[:-1])]
    cuts.append(ribbon_cutter(F, rch, hl))
    for side in (1, -1):
        cuts.append(ribbon_cutter(F, top_chart(), [(-1.60, side * 0.62), (-1.85, side * 0.66), (-2.05, side * 0.66),
                                                     (-2.16, side * 0.645)], extend=(0.02, 0.03)))
    pr = rounded_poly(PLATE_RECESS, 0.03, 6)
    cuts.append(P.opening_cutter(F, rch, pr, depth=0.018, chamfer=0.003, wall='CarPaint'))
    # single large oval tail pipe (right) + black lower valance
    y, z = EXHAUST
    objs += C.exhaust_tip(F, coll, 'jdm_exhaust', y, z, r=0.050, length=0.12, oval=0.78)
    vch = WrapChart(F, 0.215, -1.3, front=False)
    s_end = float(vch.s_of_x(-1.70))
    ss = np.linspace(0, s_end, 70)
    S, _, _ = raycast(F, vch, np.stack([ss, np.full_like(ss, 0.215)], 1))
    Sm = S[::-1].copy()
    Sm[:, 1] *= -1
    path = np.vstack([Sm[:-1], S])
    V, Fc = P.sweep(path, [(-0.03, -0.035), (0.012, -0.035), (0.014, 0.0), (0.006, 0.022), (-0.03, 0.022)],
                    up=(0, 0, 1))
    objs.append(C.solid('jdm_rvalance', V, Fc, coll, 'CarTrim', angle=40))
    return cuts, objs


# ---------------------------------------------------------------------------------- extras
MIRROR = dict(c=(0.49, 0.945, 0.985), r=(0.060, 0.095, 0.048), e=3.0, mount=(0.56, 0.925), mount_y=0.80, back=0.44,
              arm=0.016)
WING_SEC = [(-1.965, 1.118), (-2.02, 1.132), (-2.12, 1.136), (-2.215, 1.128), (-2.238, 1.116), (-2.22, 1.108),
            (-2.10, 1.110), (-2.00, 1.108)]
WING_Y = 0.70


def build_extras(F, coll):
    from carlib import parts as P
    from carlib.sdf import catmull, sd_polygon, sd3_extrude
    cuts, objs = [], []
    for side in (1, -1):
        t = C.tag(side)
        objs += C.build_mirror(F, coll, 'jdm', MIRROR, side)
        hx, hz = HANDLE
        c, o = C.pull_handle(F, coll, f'jdm_handle_{t}', hx, hz, side, size=(0.075, 0.014, 0.010))
        cuts.append(c)
        objs.append(o)
        sk, path = C.sill_skirt(F, coll, f'jdm_skirt_{t}', side, 0.86, -0.82, 0.235)
        objs.append(sk)
        objs.append(C.underglow(coll, f'jdm_underglow_{t}', side, 0.80, -0.78, 0.72, 0.160))
    # tall hoop wing: airfoil blade on two swept uprights rising from the deck corners
    sec = catmull(WING_SEC, 6, closed=True)
    up = catmull([(-1.93, 0.90), (-2.04, 0.98), (-2.10, 1.08), (-2.12, 1.12), (-2.20, 1.12), (-2.205, 1.06),
                  (-2.19, 0.96), (-2.16, 0.90)], 6, closed=True)

    def wingf(Pw):
        x, y, z = Pw[:, 0], Pw[:, 1], Pw[:, 2]
        ay = np.abs(y)
        r1 = 0.005
        blade = sd3_extrude(sd_polygon(x, z, sec) + r1, y, WING_Y + 0.02 - r1) - r1
        yc = WING_Y - 0.03 * np.clip((1.12 - z) / 0.2, 0, 1)            # uprights lean in towards the deck
        post = sd3_extrude(sd_polygon(x, z, up) + 0.004, ay - yc, 0.013 - 0.004) - 0.004
        return smin(blade, post, 0.03)
    objs.append(P.implicit_part('jdm_wing', wingf, ((-2.30, -0.80, 0.86), (-1.90, 0.80, 1.16)), 0.004, coll,
                                'CarPaint', h0=0.016))
    hb = np.array([(-2.2385, y, 1.116) for y in np.linspace(-0.22, 0.22, 24)])
    V, Fc = P.sweep(hb, P.rect_profile(0.006, 0.006, 0.002))
    objs.append(P.mesh('jdm_brakelight', V, Fc, coll, 'CarTaillight'))
    objs += C.plate(F, coll, 'jdm', 'front', 0.33, 0.012)
    objs += C.plate(F, coll, 'jdm', 'rear', 0.477, 0.012)
    objs.append(C.underbody(coll, 'jdm_underbody', [(2.05, 0.60), (1.78, 0.60), (1.78, 0.50), (0.82, 0.50),
                                                    (0.82, 0.80), (-0.80, 0.80), (-0.80, 0.50), (-1.70, 0.50),
                                                    (-1.70, 0.62), (-2.05, 0.60)], 0.175))
    return cuts, objs


# ------------------------------------------------------------------------------------ assembly
WHEEL_Y_F = 0.772
WHEEL_Y_R = 0.762
WHEEL_Y = WHEEL_Y_F
PAINT = (0.92, 0.22, 0.012)
MAT_TUNE = {
    'CarRim': dict(base=(0.86, 0.86, 0.88), metallic=1.0, rough=0.12),
    'CarCaliper': dict(base=(0.85, 0.62, 0.05)),
}
BUILDERS = (build_glazing, build_front, build_rear, build_extras)
# 2+2 cabin: low buckets, a small rear bench under the fastback glass
CABIN = dict(x0=0.62, x1=-1.52, floor=0.26, seats=[(-0.42, 0.37, 0.43, 'bucket'), (-0.42, -0.37, 0.43, 'bucket'),
                                                   (-1.20, 0.0, 0.40, 'bench')],
             dash=(0.20, 0.87), drive=1, head=(-0.04, -0.84, 0.52), shelf=(-1.36, 0.95), dash_hw=0.74)


def wheel_spec():
    """235/40 R18 front: deep-dish classic five-spoke."""
    from carlib.wheels import WheelSpec
    return WheelSpec(rim_in=18, width_mm=235, aspect=40, rim_w_in=8.5, style='five', spokes=5, dish=0.032,
                     disc_r=0.165, spoke_w=0.028, twist=0.0, cap_r=0.032, lip=0.020, face_ring=0.016)


def wheel_spec_rear():
    """265/35 R18 rear: deeper dish."""
    from carlib.wheels import WheelSpec
    return WheelSpec(rim_in=18, width_mm=265, aspect=35, rim_w_in=9.5, style='five', spokes=5, dish=0.046,
                     disc_r=0.165, spoke_w=0.028, twist=0.0, cap_r=0.032, lip=0.024, face_ring=0.016)


def build(export=True, h=0.0125):
    return C.build_car(__import__(__name__), export=export, h=h)
