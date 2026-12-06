//! Uniform spatial hash grid over a bounded 2D (XZ) domain, rebuilt every tick with a
//! counting sort. Neighbour queries read *sorted copies* of the agent state so the inner
//! loops walk linear memory instead of chasing indices.

pub struct Grid {
    pub min_x: f32,
    pub min_z: f32,
    pub cell: f32,
    pub inv_cell: f32,
    pub nx: usize,
    pub nz: usize,
    /// `cell_start[c]..cell_start[c+1]` is the range of sorted entries in cell `c`.
    pub cell_start: Vec<u32>,
    /// Sorted entry -> agent slot.
    pub sorted: Vec<u32>,
    /// Agent slot -> cell.
    pub cell_of: Vec<u32>,
    // sorted copies (same order as `sorted`)
    pub sx: Vec<f32>,
    pub sz: Vec<f32>,
    pub svx: Vec<f32>,
    pub svz: Vec<f32>,
    pub sr: Vec<f32>,
    /// Agent slot -> sorted entry.
    pub sorted_of: Vec<u32>,
}

impl Grid {
    pub fn new(min_x: f32, min_z: f32, max_x: f32, max_z: f32, cell: f32) -> Grid {
        let cell = cell.max(0.25);
        let nx = (((max_x - min_x) / cell).ceil() as usize).clamp(1, 4096);
        let nz = (((max_z - min_z) / cell).ceil() as usize).clamp(1, 4096);
        Grid {
            min_x,
            min_z,
            cell,
            inv_cell: 1.0 / cell,
            nx,
            nz,
            cell_start: vec![0; nx * nz + 1],
            sorted: Vec::new(),
            cell_of: Vec::new(),
            sx: Vec::new(),
            sz: Vec::new(),
            svx: Vec::new(),
            svz: Vec::new(),
            sr: Vec::new(),
            sorted_of: Vec::new(),
        }
    }

    #[inline]
    pub fn cell_xz(&self, x: f32, z: f32) -> (usize, usize) {
        let cx = ((x - self.min_x) * self.inv_cell) as i32;
        let cz = ((z - self.min_z) * self.inv_cell) as i32;
        (
            cx.clamp(0, self.nx as i32 - 1) as usize,
            cz.clamp(0, self.nz as i32 - 1) as usize,
        )
    }

    /// Counting-sort `n` agents into cells.
    pub fn build(&mut self, x: &[f32], z: &[f32], vx: &[f32], vz: &[f32], r: &[f32], n: usize) {
        let ncells = self.nx * self.nz;
        // sorted copies are padded by 4 so 4-lane loads never run off the end
        if self.sorted.len() < n + 4 {
            let m = n + 4;
            self.sorted.resize(m, 0);
            self.cell_of.resize(m, 0);
            self.sorted_of.resize(m, 0);
            self.sx.resize(m, 1e9);
            self.sz.resize(m, 1e9);
            self.svx.resize(m, 0.0);
            self.svz.resize(m, 0.0);
            self.sr.resize(m, 0.0);
        }
        let starts = &mut self.cell_start;
        for s in starts.iter_mut() {
            *s = 0;
        }
        for i in 0..n {
            let (cx, cz) = {
                let cx = ((x[i] - self.min_x) * self.inv_cell) as i32;
                let cz = ((z[i] - self.min_z) * self.inv_cell) as i32;
                (
                    cx.clamp(0, self.nx as i32 - 1) as usize,
                    cz.clamp(0, self.nz as i32 - 1) as usize,
                )
            };
            let c = cz * self.nx + cx;
            self.cell_of[i] = c as u32;
            starts[c + 1] += 1;
        }
        for c in 0..ncells {
            starts[c + 1] += starts[c];
        }
        // scatter (use cell_start as a moving cursor, then shift back)
        for i in 0..n {
            let c = self.cell_of[i] as usize;
            let dst = starts[c] as usize;
            starts[c] += 1;
            self.sorted[dst] = i as u32;
            self.sorted_of[i] = dst as u32;
            self.sx[dst] = x[i];
            self.sz[dst] = z[i];
            self.svx[dst] = vx[i];
            self.svz[dst] = vz[i];
            self.sr[dst] = r[i];
        }
        for c in (1..=ncells).rev() {
            starts[c] = starts[c - 1];
        }
        starts[0] = 0;
    }

    /// Refresh the sorted position copies after agents moved (cells are kept; agents only move
    /// a fraction of a cell per tick so the neighbourhood stays valid).
    pub fn refresh_positions(&mut self, x: &[f32], z: &[f32], n: usize) {
        for k in 0..n {
            let i = self.sorted[k] as usize;
            self.sx[k] = x[i];
            self.sz[k] = z[i];
        }
    }

    /// Range of cells (inclusive) around (x,z) covering `radius`.
    #[inline]
    pub fn range(&self, x: f32, z: f32, radius: f32) -> (usize, usize, usize, usize) {
        let (x0, z0) = self.cell_xz(x - radius, z - radius);
        let (x1, z1) = self.cell_xz(x + radius, z + radius);
        (x0, z0, x1, z1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counting_sort_groups_by_cell() {
        let mut g = Grid::new(0.0, 0.0, 10.0, 10.0, 1.0);
        let x = [0.5, 5.5, 0.6, 9.9, 5.4];
        let z = [0.5, 5.5, 0.4, 9.9, 5.6];
        let zeros = [0.0; 5];
        g.build(&x, &z, &zeros, &zeros, &zeros, 5);
        let c0 = 0;
        let r0 = g.cell_start[c0] as usize..g.cell_start[c0 + 1] as usize;
        let mut ids: Vec<u32> = r0.map(|k| g.sorted[k]).collect();
        ids.sort();
        assert_eq!(ids, vec![0, 2]);
        let c55 = 5 * 10 + 5;
        let r = g.cell_start[c55] as usize..g.cell_start[c55 + 1] as usize;
        assert_eq!(r.len(), 2);
        assert_eq!(g.cell_start[100], 5);
        for k in 0..5 {
            let i = g.sorted[k] as usize;
            assert_eq!(g.sx[k], x[i]);
        }
    }
}
