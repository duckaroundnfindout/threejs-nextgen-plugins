//! Static navigation data: simple colliders (circles / oriented boxes) bucketed into a coarse
//! grid, and Dijkstra flow fields towards shared goals that route agents around them.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Debug)]
pub struct Obstacle {
    /// 0 = circle (hx = radius), 1 = oriented box (half extents hx, hz; rotation by angle about +Y)
    pub kind: u8,
    pub x: f32,
    pub z: f32,
    pub hx: f32,
    pub hz: f32,
    pub cos: f32,
    pub sin: f32,
}

impl Obstacle {
    pub fn circle(x: f32, z: f32, r: f32) -> Obstacle {
        Obstacle {
            kind: 0,
            x,
            z,
            hx: r,
            hz: r,
            cos: 1.0,
            sin: 0.0,
        }
    }
    pub fn boxed(x: f32, z: f32, hx: f32, hz: f32, angle: f32) -> Obstacle {
        Obstacle {
            kind: 1,
            x,
            z,
            hx,
            hz,
            cos: angle.cos(),
            sin: angle.sin(),
        }
    }
    /// Signed distance from (px,pz) to the obstacle surface + outward unit normal.
    #[inline]
    pub fn sdf(&self, px: f32, pz: f32) -> (f32, f32, f32) {
        let dx = px - self.x;
        let dz = pz - self.z;
        if self.kind == 0 {
            let d = (dx * dx + dz * dz).sqrt();
            if d < 1e-6 {
                return (-self.hx, 1.0, 0.0);
            }
            return (d - self.hx, dx / d, dz / d);
        }
        // rotate into box space (rotation about +Y by angle: x' = c x - s z ... we use the inverse)
        let lx = self.cos * dx - self.sin * dz;
        let lz = self.sin * dx + self.cos * dz;
        let qx = lx.abs() - self.hx;
        let qz = lz.abs() - self.hz;
        let (d, nlx, nlz);
        if qx > 0.0 || qz > 0.0 {
            let ox = qx.max(0.0);
            let oz = qz.max(0.0);
            let len = (ox * ox + oz * oz).sqrt().max(1e-6);
            d = len;
            nlx = ox / len * lx.signum();
            nlz = oz / len * lz.signum();
        } else if qx > qz {
            d = qx;
            nlx = lx.signum();
            nlz = 0.0;
        } else {
            d = qz;
            nlx = 0.0;
            nlz = lz.signum();
        }
        // back to world
        let nx = self.cos * nlx + self.sin * nlz;
        let nz = -self.sin * nlx + self.cos * nlz;
        (d, nx, nz)
    }
    fn aabb(&self) -> (f32, f32, f32, f32) {
        if self.kind == 0 {
            return (
                self.x - self.hx,
                self.z - self.hx,
                self.x + self.hx,
                self.z + self.hx,
            );
        }
        let ex = (self.cos * self.hx).abs() + (self.sin * self.hz).abs();
        let ez = (self.sin * self.hx).abs() + (self.cos * self.hz).abs();
        (self.x - ex, self.z - ez, self.x + ex, self.z + ez)
    }
}

pub const OBST_CELL: f32 = 4.0;
pub const OBST_MARGIN: f32 = 2.5;

pub struct FlowField {
    pub goal_x: f32,
    pub goal_z: f32,
    pub radius: f32,
    /// Integrated path cost in metres (f32::INFINITY = unreachable).
    pub dist: Vec<f32>,
    /// Unit direction towards the goal per cell (x, z interleaved).
    pub dir: Vec<f32>,
}

pub struct Nav {
    pub min_x: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_z: f32,
    pub obstacles: Vec<Obstacle>,
    // obstacle buckets
    ob_nx: usize,
    ob_nz: usize,
    ob_start: Vec<u32>,
    ob_items: Vec<u16>,
    // flow-field grid
    pub cell: f32,
    pub nx: usize,
    pub nz: usize,
    pub blocked: Vec<u8>,
    pub fields: Vec<FlowField>,
    pub inflate: f32,
}

impl Nav {
    pub fn new(min_x: f32, min_z: f32, max_x: f32, max_z: f32, flow_cell: f32) -> Nav {
        let cell = flow_cell.max(0.5);
        let nx = (((max_x - min_x) / cell).ceil() as usize).clamp(1, 2048);
        let nz = (((max_z - min_z) / cell).ceil() as usize).clamp(1, 2048);
        let ob_nx = (((max_x - min_x) / OBST_CELL).ceil() as usize).clamp(1, 1024);
        let ob_nz = (((max_z - min_z) / OBST_CELL).ceil() as usize).clamp(1, 1024);
        Nav {
            min_x,
            min_z,
            max_x,
            max_z,
            obstacles: Vec::new(),
            ob_nx,
            ob_nz,
            ob_start: vec![0; ob_nx * ob_nz + 1],
            ob_items: Vec::new(),
            cell,
            nx,
            nz,
            blocked: vec![0; nx * nz],
            fields: Vec::new(),
            inflate: 0.45,
        }
    }

    pub fn rebuild_buckets(&mut self) {
        let (nx, nz) = (self.ob_nx, self.ob_nz);
        let mut lists: Vec<Vec<u16>> = vec![Vec::new(); nx * nz];
        for (k, o) in self.obstacles.iter().enumerate() {
            let (x0, z0, x1, z1) = o.aabb();
            let cx0 = (((x0 - OBST_MARGIN - self.min_x) / OBST_CELL).floor() as i32)
                .clamp(0, nx as i32 - 1) as usize;
            let cz0 = (((z0 - OBST_MARGIN - self.min_z) / OBST_CELL).floor() as i32)
                .clamp(0, nz as i32 - 1) as usize;
            let cx1 = (((x1 + OBST_MARGIN - self.min_x) / OBST_CELL).floor() as i32)
                .clamp(0, nx as i32 - 1) as usize;
            let cz1 = (((z1 + OBST_MARGIN - self.min_z) / OBST_CELL).floor() as i32)
                .clamp(0, nz as i32 - 1) as usize;
            for cz in cz0..=cz1 {
                for cx in cx0..=cx1 {
                    lists[cz * nx + cx].push(k as u16);
                }
            }
        }
        self.ob_items.clear();
        for (c, l) in lists.iter().enumerate() {
            self.ob_start[c] = self.ob_items.len() as u32;
            self.ob_items.extend_from_slice(l);
        }
        self.ob_start[nx * nz] = self.ob_items.len() as u32;
    }

    /// Obstacles whose (margin-expanded) bounds touch the bucket containing (x,z).
    #[inline]
    pub fn obstacles_near(&self, x: f32, z: f32) -> &[u16] {
        let cx = (((x - self.min_x) / OBST_CELL) as i32).clamp(0, self.ob_nx as i32 - 1) as usize;
        let cz = (((z - self.min_z) / OBST_CELL) as i32).clamp(0, self.ob_nz as i32 - 1) as usize;
        let c = cz * self.ob_nx + cx;
        &self.ob_items[self.ob_start[c] as usize..self.ob_start[c + 1] as usize]
    }

    /// Minimum signed distance to any obstacle near (x,z) (large if none).
    pub fn sdf(&self, x: f32, z: f32) -> f32 {
        let mut best = 1e9f32;
        for &k in self.obstacles_near(x, z) {
            best = best.min(self.obstacles[k as usize].sdf(x, z).0);
        }
        best
    }

    pub fn rebuild_blocked(&mut self) {
        for cz in 0..self.nz {
            for cx in 0..self.nx {
                let x = self.min_x + (cx as f32 + 0.5) * self.cell;
                let z = self.min_z + (cz as f32 + 0.5) * self.cell;
                // conservative: blocked if the cell centre is within inflate of a collider
                self.blocked[cz * self.nx + cx] = (self.sdf(x, z) < self.inflate) as u8;
            }
        }
    }

    pub fn add_field(&mut self, gx: f32, gz: f32, radius: f32) -> usize {
        let mut f = FlowField {
            goal_x: gx,
            goal_z: gz,
            radius,
            dist: vec![f32::INFINITY; self.nx * self.nz],
            dir: vec![0.0; self.nx * self.nz * 2],
        };
        self.compute_field(&mut f);
        self.fields.push(f);
        self.fields.len() - 1
    }

    pub fn recompute_fields(&mut self) {
        let mut fields = std::mem::take(&mut self.fields);
        for f in fields.iter_mut() {
            self.compute_field(f);
        }
        self.fields = fields;
    }

    fn compute_field(&self, f: &mut FlowField) {
        let (nx, nz) = (self.nx, self.nz);
        let cell = self.cell;
        for d in f.dist.iter_mut() {
            *d = f32::INFINITY;
        }
        // integer Dijkstra (1000 = one cell) to keep the heap cheap
        let mut cost = vec![u32::MAX; nx * nz];
        let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
        let r = f.radius.max(cell * 0.75);
        let (gx0, gz0) = (
            ((f.goal_x - r - self.min_x) / cell).floor() as i32,
            ((f.goal_z - r - self.min_z) / cell).floor() as i32,
        );
        let (gx1, gz1) = (
            ((f.goal_x + r - self.min_x) / cell).floor() as i32,
            ((f.goal_z + r - self.min_z) / cell).floor() as i32,
        );
        for cz in gz0.max(0)..=gz1.min(nz as i32 - 1) {
            for cx in gx0.max(0)..=gx1.min(nx as i32 - 1) {
                let x = self.min_x + (cx as f32 + 0.5) * cell - f.goal_x;
                let z = self.min_z + (cz as f32 + 0.5) * cell - f.goal_z;
                if x * x + z * z <= r * r {
                    let c = cz as usize * nx + cx as usize;
                    cost[c] = 0;
                    heap.push(Reverse((0, c as u32)));
                }
            }
        }
        if heap.is_empty() {
            // goal outside the grid / tiny: seed the nearest cell
            let cx = (((f.goal_x - self.min_x) / cell) as i32).clamp(0, nx as i32 - 1) as usize;
            let cz = (((f.goal_z - self.min_z) / cell) as i32).clamp(0, nz as i32 - 1) as usize;
            let c = cz * nx + cx;
            cost[c] = 0;
            heap.push(Reverse((0, c as u32)));
        }
        const N8: [(i32, i32, u32); 8] = [
            (1, 0, 1000),
            (-1, 0, 1000),
            (0, 1, 1000),
            (0, -1, 1000),
            (1, 1, 1414),
            (1, -1, 1414),
            (-1, 1, 1414),
            (-1, -1, 1414),
        ];
        while let Some(Reverse((c0, ci))) = heap.pop() {
            let ci = ci as usize;
            if c0 > cost[ci] {
                continue;
            }
            let (cx, cz) = ((ci % nx) as i32, (ci / nx) as i32);
            for &(dx, dz, w) in N8.iter() {
                let (x, z) = (cx + dx, cz + dz);
                if x < 0 || z < 0 || x >= nx as i32 || z >= nz as i32 {
                    continue;
                }
                let ni = z as usize * nx + x as usize;
                if self.blocked[ni] != 0 {
                    continue;
                }
                if dx != 0 && dz != 0 {
                    // no corner cutting
                    if self.blocked[cz as usize * nx + x as usize] != 0
                        || self.blocked[z as usize * nx + cx as usize] != 0
                    {
                        continue;
                    }
                }
                let nc = c0 + w;
                if nc < cost[ni] {
                    cost[ni] = nc;
                    heap.push(Reverse((nc, ni as u32)));
                }
            }
        }
        for i in 0..nx * nz {
            if cost[i] != u32::MAX {
                f.dist[i] = cost[i] as f32 * 0.001 * cell;
            }
        }
        // direction: central-difference gradient where all neighbours are reachable, else the
        // steepest-descent neighbour. Blocked/unreachable cells point to the best neighbour too
        // (pushes agents that were shoved into an obstacle's inflated margin back out).
        for cz in 0..nz {
            for cx in 0..nx {
                let i = cz * nx + cx;
                let here = f.dist[i];
                let mut best = here;
                let mut bdx = 0.0f32;
                let mut bdz = 0.0f32;
                for &(dx, dz, w) in N8.iter() {
                    let (x, z) = (cx as i32 + dx, cz as i32 + dz);
                    if x < 0 || z < 0 || x >= nx as i32 || z >= nz as i32 {
                        continue;
                    }
                    let d = f.dist[z as usize * nx + x as usize];
                    if d < best {
                        best = d;
                        let len = w as f32 * 0.001;
                        bdx = dx as f32 / len;
                        bdz = dz as f32 / len;
                    }
                }
                let mut gx = bdx;
                let mut gz = bdz;
                if here.is_finite() && here > 0.0 {
                    // smoother gradient when the 4-neighbourhood is fully reachable
                    let l = if cx > 0 { f.dist[i - 1] } else { f32::INFINITY };
                    let r = if cx + 1 < nx {
                        f.dist[i + 1]
                    } else {
                        f32::INFINITY
                    };
                    let d = if cz > 0 {
                        f.dist[i - nx]
                    } else {
                        f32::INFINITY
                    };
                    let u = if cz + 1 < nz {
                        f.dist[i + nx]
                    } else {
                        f32::INFINITY
                    };
                    if l.is_finite() && r.is_finite() && d.is_finite() && u.is_finite() {
                        let ggx = -(r - l);
                        let ggz = -(u - d);
                        let len = (ggx * ggx + ggz * ggz).sqrt();
                        if len > 1e-4 {
                            gx = ggx / len;
                            gz = ggz / len;
                        }
                    }
                }
                let len = (gx * gx + gz * gz).sqrt();
                if len > 1e-6 {
                    f.dir[i * 2] = gx / len;
                    f.dir[i * 2 + 1] = gz / len;
                } else {
                    f.dir[i * 2] = 0.0;
                    f.dir[i * 2 + 1] = 0.0;
                }
            }
        }
    }

    /// Bilinear sample of a flow field: (dir x, dir z, remaining distance).
    pub fn sample(&self, field: usize, x: f32, z: f32) -> (f32, f32, f32) {
        let f = &self.fields[field];
        let fx = ((x - self.min_x) / self.cell - 0.5).clamp(0.0, (self.nx - 1) as f32);
        let fz = ((z - self.min_z) / self.cell - 0.5).clamp(0.0, (self.nz - 1) as f32);
        let x0 = (fx as usize).min(self.nx - 1);
        let z0 = (fz as usize).min(self.nz - 1);
        let x1 = (x0 + 1).min(self.nx - 1);
        let z1 = (z0 + 1).min(self.nz - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let w = [
            (1.0 - tx) * (1.0 - tz),
            tx * (1.0 - tz),
            (1.0 - tx) * tz,
            tx * tz,
        ];
        let c = [
            z0 * self.nx + x0,
            z0 * self.nx + x1,
            z1 * self.nx + x0,
            z1 * self.nx + x1,
        ];
        let mut dx = 0.0;
        let mut dz = 0.0;
        let mut dist = 0.0;
        let mut wd = 0.0;
        for k in 0..4 {
            dx += f.dir[c[k] * 2] * w[k];
            dz += f.dir[c[k] * 2 + 1] * w[k];
            let d = f.dist[c[k]];
            if d.is_finite() {
                dist += d * w[k];
                wd += w[k];
            }
        }
        let len = (dx * dx + dz * dz).sqrt();
        let dist = if wd > 0.0 { dist / wd } else { f32::INFINITY };
        if len > 1e-5 {
            (dx / len, dz / len, dist)
        } else {
            (0.0, 0.0, dist)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_sdf() {
        let b = Obstacle::boxed(0.0, 0.0, 2.0, 1.0, 0.0);
        let (d, nx, _) = b.sdf(3.0, 0.0);
        assert!((d - 1.0).abs() < 1e-5 && (nx - 1.0).abs() < 1e-5);
        let (d, _, nz) = b.sdf(0.0, 0.5);
        assert!((d + 0.5).abs() < 1e-5 && (nz - 1.0).abs() < 1e-5);
        // rotated 90 degrees: long axis now along z
        let b = Obstacle::boxed(0.0, 0.0, 2.0, 1.0, std::f32::consts::FRAC_PI_2);
        assert!(b.sdf(0.0, 2.5).0 > 0.0 && b.sdf(0.0, 1.5).0 < 0.0);
        assert!(b.sdf(1.5, 0.0).0 > 0.0);
    }

    #[test]
    fn flow_field_routes_around_wall() {
        let mut nav = Nav::new(-20.0, -20.0, 20.0, 20.0, 1.0);
        // wall between start (-10, 0) and goal (10, 0), gap at z > 12
        nav.obstacles
            .push(Obstacle::boxed(0.0, -4.0, 0.5, 16.0, 0.0));
        nav.rebuild_buckets();
        nav.rebuild_blocked();
        let f = nav.add_field(10.0, 0.0, 1.0);
        // walk the field from the start; must reach the goal without entering the wall
        let (mut x, mut z) = (-10.0f32, 0.0f32);
        let mut reached = false;
        for _ in 0..2000 {
            let (dx, dz, d) = nav.sample(f, x, z);
            if d < 1.5 {
                reached = true;
                break;
            }
            x += dx * 0.1;
            z += dz * 0.1;
            assert!(nav.sdf(x, z) > -0.05, "walked into wall at {x},{z}");
        }
        assert!(reached, "did not reach goal, ended at {x},{z}");
    }
}
