//! Small vector / bounding-volume helpers used by the builder.

pub type V3 = [f32; 3];
pub type D3 = [f64; 3];

#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
pub fn dist(a: V3, b: V3) -> f32 {
    len(sub(a, b))
}
#[inline]
pub fn normalize(a: V3) -> V3 {
    let l = len(a);
    if l > 0.0 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

#[inline]
pub fn d(a: V3) -> D3 {
    [a[0] as f64, a[1] as f64, a[2] as f64]
}
#[inline]
pub fn dsub(a: D3, b: D3) -> D3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn ddot(a: D3, b: D3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn dcross(a: D3, b: D3) -> D3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn dadd_scaled(a: D3, b: D3, s: f64) -> D3 {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

/// Squared distance from point `p` to triangle (a, b, c) (Ericson, RTCD 5.1.5).
pub fn point_tri_dist2(p: D3, a: D3, b: D3, c: D3) -> f64 {
    let ab = dsub(b, a);
    let ac = dsub(c, a);
    let ap = dsub(p, a);
    let d1 = ddot(ab, ap);
    let d2 = ddot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ddot(ap, ap);
    }
    let bp = dsub(p, b);
    let d3 = ddot(ab, bp);
    let d4 = ddot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ddot(bp, bp);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = dadd_scaled(a, ab, v);
        let e = dsub(p, q);
        return ddot(e, e);
    }
    let cp = dsub(p, c);
    let d5 = ddot(ab, cp);
    let d6 = ddot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ddot(cp, cp);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = dadd_scaled(a, ac, w);
        let e = dsub(p, q);
        return ddot(e, e);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = dadd_scaled(b, dsub(c, b), w);
        let e = dsub(p, q);
        return ddot(e, e);
    }
    let denom = va + vb + vc;
    if denom.abs() < 1e-300 {
        // degenerate triangle: fall back to closest vertex
        let e0 = ddot(ap, ap);
        let e1 = ddot(bp, bp);
        let e2 = ddot(cp, cp);
        return e0.min(e1).min(e2);
    }
    let v = vb / denom;
    let w = vc / denom;
    let q = dadd_scaled(dadd_scaled(a, ab, v), ac, w);
    let e = dsub(p, q);
    ddot(e, e)
}

/// Bounding sphere of a point set: bbox centre + max distance (cheap, decent, deterministic).
pub fn sphere_of_points<I: Iterator<Item = V3> + Clone>(pts: I) -> [f32; 4] {
    let mut mn = [f32::MAX; 3];
    let mut mx = [f32::MIN; 3];
    let mut any = false;
    for p in pts.clone() {
        any = true;
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    if !any {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let c = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5];
    let mut r2 = 0.0f32;
    for p in pts {
        let e = sub(p, c);
        r2 = r2.max(dot(e, e));
    }
    [c[0], c[1], c[2], r2.sqrt()]
}

/// Sphere enclosing a set of spheres (centre = bbox centre of the spheres' boxes), computed in f64
/// and inflated by a relative + absolute margin so that containment survives f32 rounding at
/// runtime (`margin_abs` should be ~1e-6 of the asset size).
pub fn sphere_of_spheres(spheres: &[[f32; 4]], margin_abs: f32) -> [f32; 4] {
    let mut mn = [f64::MAX; 3];
    let mut mx = [f64::MIN; 3];
    for s in spheres {
        for k in 0..3 {
            mn[k] = mn[k].min(s[k] as f64 - s[3] as f64);
            mx[k] = mx[k].max(s[k] as f64 + s[3] as f64);
        }
    }
    let c = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5];
    let cf = [c[0] as f32, c[1] as f32, c[2] as f32];
    let cd = [cf[0] as f64, cf[1] as f64, cf[2] as f64];
    let mut r = 0.0f64;
    for s in spheres {
        let e = [s[0] as f64 - cd[0], s[1] as f64 - cd[1], s[2] as f64 - cd[2]];
        r = r.max(ddot(e, e).sqrt() + s[3] as f64);
    }
    let r = r * (1.0 + 1e-4) + margin_abs as f64;
    [cf[0], cf[1], cf[2], r as f32]
}

/// Normal cone in the meshoptimizer "sphere" form: a cluster is entirely back-facing iff
/// `dot(center - cam, axis) >= cutoff * |center - cam| + radius`. cutoff = 1 disables culling.
pub fn normal_cone(normals: &[V3]) -> [f32; 4] {
    let mut a = [0.0f32; 3];
    let mut n_ok = 0;
    for n in normals {
        if n[0] != 0.0 || n[1] != 0.0 || n[2] != 0.0 {
            a[0] += n[0];
            a[1] += n[1];
            a[2] += n[2];
            n_ok += 1;
        }
    }
    let axis = normalize(a);
    if n_ok == 0 || len(axis) == 0.0 {
        return [0.0, 0.0, 1.0, 1.0];
    }
    let mut mindp = 1.0f32;
    for n in normals {
        if n[0] != 0.0 || n[1] != 0.0 || n[2] != 0.0 {
            mindp = mindp.min(dot(*n, axis));
        }
    }
    if mindp <= 0.1 {
        return [axis[0], axis[1], axis[2], 1.0];
    }
    // tiny safety margin on the cutoff so float noise can never cull a grazing triangle
    let cutoff = ((1.0 - mindp * mindp).max(0.0).sqrt() + 1e-3).min(1.0);
    [axis[0], axis[1], axis[2], cutoff]
}
