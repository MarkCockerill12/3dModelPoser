//! Delta mush (Mancewicz et al., "Delta Mush: smoothing deformations while preserving detail",
//! 2014). The skinned mesh is smoothed, then the rest-pose surface detail (offsets from the
//! smoothed rest mesh, stored in local frames) is added back. Rigidly moving regions come out
//! exactly as skinned; regions where skinning folds or pinches the skin (top of a raised
//! shoulder, armpit, inside of a bent knee) are relaxed into a clean surface.
use crate::skinning::DeformedMesh;
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;

/// Smoothing passes and step.
const ITER: usize = 14;
const STEP: f32 = 0.5;
/// Neighbour reference: an active vertex (index into the compact arrays) or a fixed one
/// (welded id with this bit set; it is never smoothed).
const FIXED: u32 = 1 << 31;

/// Precomputed connectivity for one mesh (vertices welded by position). Only skin near
/// blended weights is relaxed ("active"); everything else keeps plain skinning.
#[derive(Clone, Debug, Default)]
pub struct MushData {
    /// Vertex -> welded id.
    canon: Vec<u32>,
    /// Welded id -> one representative vertex.
    rep: Vec<u32>,
    /// Welded id -> compact active index (u32::MAX = inactive).
    slot: Vec<u32>,
    /// Compact active index -> welded id.
    act: Vec<u32>,
    /// CSR neighbour lists per active vertex (compact index, or welded id | FIXED).
    start: Vec<u32>,
    nbr: Vec<u32>,
    /// Triangles touching active vertices (same encoding as `nbr`).
    tris: Vec<[u32; 3]>,
    /// Smoothed rest positions and frames of the unmorphed mesh (compact).
    rest_s: Vec<Vec3>,
    rest_f: Vec<Mat3>,
}

impl MushData {
    pub fn new(positions: &[Vec3], indices: &[u32], weights: &[[f32; 4]]) -> Self {
        let mut map: HashMap<[u32; 3], u32> = HashMap::new();
        let mut rep = vec![];
        let canon: Vec<u32> = positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let k = [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
                *map.entry(k).or_insert_with(|| {
                    rep.push(i as u32);
                    (rep.len() - 1) as u32
                })
            })
            .collect();
        let n = rep.len();
        let mut wtris = Vec::with_capacity(indices.len() / 3);
        let mut adj: Vec<Vec<u32>> = vec![vec![]; n];
        for t in indices.chunks_exact(3) {
            let c = [canon[t[0] as usize], canon[t[1] as usize], canon[t[2] as usize]];
            if c[0] == c[1] || c[1] == c[2] || c[0] == c[2] {
                continue;
            }
            wtris.push(c);
            for (a, b) in [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])] {
                adj[a as usize].push(b);
                adj[b as usize].push(a);
            }
        }
        for a in &mut adj {
            a.sort_unstable();
            a.dedup();
        }
        // Blended skin plus a few rings around it.
        let mut active = vec![weights.len() != positions.len(); n];
        if weights.len() == positions.len() {
            for (i, w) in weights.iter().enumerate() {
                if w.iter().copied().fold(0.0f32, f32::max) < 0.995 {
                    active[canon[i] as usize] = true;
                }
            }
            for _ in 0..3 {
                let prev = active.clone();
                for v in 0..n {
                    if !prev[v] && adj[v].iter().any(|u| prev[*u as usize]) {
                        active[v] = true;
                    }
                }
            }
        }
        let act: Vec<u32> = (0..n as u32).filter(|v| active[*v as usize]).collect();
        let mut slot = vec![u32::MAX; n];
        for (k, v) in act.iter().enumerate() {
            slot[*v as usize] = k as u32;
        }
        let enc = |v: u32| if slot[v as usize] != u32::MAX { slot[v as usize] } else { v | FIXED };
        let mut start = Vec::with_capacity(act.len() + 1);
        let mut nbr = vec![];
        for v in &act {
            start.push(nbr.len() as u32);
            nbr.extend(adj[*v as usize].iter().map(|u| enc(*u)));
        }
        start.push(nbr.len() as u32);
        let tris = wtris.iter().filter(|t| t.iter().any(|v| active[*v as usize])).map(|t| [enc(t[0]), enc(t[1]), enc(t[2])]).collect();
        let mut md = MushData { canon, rep, slot, act, start, nbr, tris, rest_s: vec![], rest_f: vec![] };
        md.rest_s = md.smooth(positions);
        md.rest_f = md.frames(&md.rest_s, positions);
        md
    }

    #[inline]
    fn get(&self, s: &[Vec3], src: &[Vec3], r: u32) -> Vec3 {
        if r & FIXED != 0 { src[self.rep[(r & !FIXED) as usize] as usize] } else { s[r as usize] }
    }

    /// Smoothed positions of the active vertices (fixed neighbours stay where `src` has them).
    fn smooth(&self, src: &[Vec3]) -> Vec<Vec3> {
        let mut a: Vec<Vec3> = self.act.iter().map(|c| src[self.rep[*c as usize] as usize]).collect();
        let mut b = a.clone();
        for _ in 0..ITER {
            b.par_iter_mut().enumerate().with_min_len(1024).for_each(|(v, out)| {
                let (s, e) = (self.start[v] as usize, self.start[v + 1] as usize);
                if s == e {
                    *out = a[v];
                    return;
                }
                let mut avg = Vec3::ZERO;
                for r in &self.nbr[s..e] {
                    avg += self.get(&a, src, *r);
                }
                avg /= (e - s) as f32;
                *out = a[v] + (avg - a[v]) * STEP;
            });
            std::mem::swap(&mut a, &mut b);
        }
        a
    }

    /// Orthonormal frame per active vertex of the smoothed surface: normal + first-edge tangent.
    fn frames(&self, s: &[Vec3], src: &[Vec3]) -> Vec<Mat3> {
        let mut nrm = vec![Vec3::ZERO; s.len()];
        for t in &self.tris {
            let (a, b, c) = (self.get(s, src, t[0]), self.get(s, src, t[1]), self.get(s, src, t[2]));
            let f = (b - a).cross(c - a);
            for r in t {
                if r & FIXED == 0 {
                    nrm[*r as usize] += f;
                }
            }
        }
        (0..s.len())
            .into_par_iter()
            .with_min_len(1024)
            .map(|v| {
                let n = nrm[v].normalize_or(Vec3::Y);
                let (a, e) = (self.start[v] as usize, self.start[v + 1] as usize);
                let e0 = if a < e { self.get(s, src, self.nbr[a]) - s[v] } else { n.any_orthonormal_vector() };
                let t = (e0 - n * e0.dot(n)).normalize_or(n.any_orthonormal_vector());
                Mat3::from_cols(t, n.cross(t), n)
            })
            .collect()
    }

    /// Relax `out` (skinned from `rest`) while keeping rest detail. `morphed` = true when `rest`
    /// differs from the positions the data was built from (morphs applied); otherwise the cached
    /// rest smoothing is used.
    pub fn apply(&self, rest: &[Vec3], rest_normals: &[Vec3], morphed: bool, out: &mut DeformedMesh) {
        if rest.len() != self.canon.len() || out.positions.len() != rest.len() || self.act.is_empty() {
            return;
        }
        let (rs, rf): (Cow<[Vec3]>, Cow<[Mat3]>) = if morphed {
            let rs = self.smooth(rest);
            let rf = self.frames(&rs, rest);
            (Cow::Owned(rs), Cow::Owned(rf))
        } else {
            (Cow::Borrowed(&self.rest_s), Cow::Borrowed(&self.rest_f))
        };
        let ps = self.smooth(&out.positions);
        let pf = self.frames(&ps, &out.positions);
        // Rest frame -> posed frame (orthonormal, so the inverse is the transpose).
        let m: Vec<Mat3> = pf.iter().zip(rf.iter()).map(|(p, r)| *p * r.transpose()).collect();
        let (canon, slot) = (&self.canon, &self.slot);
        out.positions.par_iter_mut().zip(out.normals.par_iter_mut()).enumerate().with_min_len(2048).for_each(|(i, (p, n))| {
            let k = slot[canon[i] as usize];
            if k == u32::MAX {
                return;
            }
            let k = k as usize;
            *p = ps[k] + m[k] * (rest[i] - rs[k]);
            if let Some(rn) = rest_normals.get(i) {
                *n = (m[k] * *rn).normalize_or(*n);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat4, Quat};

    #[test]
    fn rigid_motion_is_exact() {
        let m = crate::makehuman::build(&crate::makehuman::HumanParams::default());
        let body = &m.meshes[0];
        let md = MushData::new(&body.positions, &body.indices, &body.weights);
        let xf = Mat4::from_rotation_translation(Quat::from_rotation_y(0.7) * Quat::from_rotation_x(0.3), Vec3::new(0.2, 0.1, -0.3));
        let mut out = DeformedMesh {
            positions: body.positions.iter().map(|p| xf.transform_point3(*p)).collect(),
            normals: body.normals.iter().map(|n| xf.transform_vector3(*n)).collect(),
        };
        let want = out.positions.clone();
        let t = std::time::Instant::now();
        md.apply(&body.positions, &body.normals, false, &mut out);
        println!("mush: {} verts ({} active), {} ms", body.positions.len(), md.act.len(), t.elapsed().as_secs_f32() * 1000.0);
        let err = out.positions.iter().zip(&want).map(|(a, b)| (*a - *b).length()).fold(0.0, f32::max);
        assert!(err < 1e-4, "max error {err}");
    }
}
