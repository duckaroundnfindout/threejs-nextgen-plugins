"""Generic implicit car-body field built from authored profile curves.

A body is described by a `BodySpec` dict of 1D/2D profile functions (all in metres, +X front,
+Y left, +Z up). The field is the round-intersection of five half-spaces:

  side   |y| <= Y(x, z)        section / plan shape incl. creases, flares, tumblehome
  top     z  <= Ztop(x, y)     centre-line top profile with transverse crown
  front   x  <= Xf(y, z)       nose profile + plan curvature
  rear    x  >= Xr(y, z)       tail profile + plan curvature
  bottom  z  >= Zb(x)

each normalised by its gradient so the blend radii are real metres. Wheel wells are cut with a
small fillet so the arch lips are crisp but not razor sharp.
"""
import numpy as np
from .sdf import rint, smax, hinge, s5, sd_box


def _d1(fn, a, b, h=1e-4):
    return (fn(a + h, b) - fn(a - h, b)) / (2 * h), (fn(a, b + h) - fn(a, b - h)) / (2 * h)


class Body:
    def __init__(self, Y, Ztop, Xf, Xr, Zb, r_side_front, r_side_rear, r_top, r_bot, wells=(), extra=None):
        self.Y, self.Ztop, self.Xf, self.Xr, self.Zb = Y, Ztop, Xf, Xr, Zb
        self.r_sf, self.r_sr, self.r_top, self.r_bot = r_side_front, r_side_rear, r_top, r_bot
        self.wells = wells
        self.extra = extra

    def parts(self, P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        ay = np.abs(y)
        Y = self.Y(x, z)
        Yx, Yz = _d1(self.Y, x, z)
        d_side = (ay - Y) / np.sqrt(1 + Yx * Yx + Yz * Yz)
        Zt = self.Ztop(x, ay)
        Zx, Zy = _d1(self.Ztop, x, ay)
        d_top = (z - Zt) / np.sqrt(1 + Zx * Zx + Zy * Zy)
        Xf = self.Xf(ay, z)
        Fy, Fz = _d1(self.Xf, ay, z)
        d_front = (x - Xf) / np.sqrt(1 + Fy * Fy + Fz * Fz)
        Xr = self.Xr(ay, z)
        Ry, Rz = _d1(self.Xr, ay, z)
        d_rear = (Xr - x) / np.sqrt(1 + Ry * Ry + Rz * Rz)
        Zb = self.Zb(x)
        d_bot = Zb - z
        return d_side, d_top, d_front, d_rear, d_bot

    def shell(self, P):
        x = P[:, 0]
        d_side, d_top, d_front, d_rear, d_bot = self.parts(P)
        f = rint(d_side, d_front, self.r_sf(x) if callable(self.r_sf) else self.r_sf)
        f = rint(f, d_rear, self.r_sr(x) if callable(self.r_sr) else self.r_sr)
        f = rint(f, d_top, self.r_top(x))
        f = rint(f, d_bot, self.r_bot)
        if self.extra is not None:
            f = self.extra(P, f)
        return f

    def __call__(self, P):
        P = np.atleast_2d(P)
        f = self.shell(P)
        for w in self.wells:
            f = smax(f, -w(P), w.fillet)
        return f


class Well:
    """Wheel-well cutter: rounded arch profile in (x, z), extruded outboard of |y| >= y_in."""

    def __init__(self, cx, cz, r, y_in, fillet=0.008, shape='round', half_w=None, top=None, corner=0.08):
        self.cx, self.cz, self.r, self.y_in, self.fillet = cx, cz, r, y_in, fillet
        self.shape, self.half_w, self.top, self.corner = shape, half_w, top, corner

    def profile(self, x, z):
        if self.shape == 'round':
            return np.hypot(x - self.cx, z - self.cz) - self.r
        # squared arch (EV / modern SUV): rounded box whose bottom is far below ground
        hw = self.half_w
        top = self.top
        cz = (top - 2.0) / 2
        return sd_box(x, z, self.cx, cz + 0.0, hw, (top - cz), self.corner)

    def __call__(self, P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        d2 = self.profile(x, z)
        dy = self.y_in - np.abs(y)
        return np.maximum(d2, dy)
