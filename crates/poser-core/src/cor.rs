//! Optimised centres of rotation for skinning (Le & Hodgins, "Real-time Skeletal Skinning with
//! Optimized Centers of Rotation", SIGGRAPH 2016). Each vertex gets a rest-pose point that rotates
//! rigidly with it: the area-weighted mean of the surface whose skin weights resemble its own.
//! Skinning then rotates the vertex about that point with the blended joint rotation and moves
//! the point linearly, which avoids both the dual-quaternion bulge at strongly bent joints
//! (raised shoulders) and the linear-blend collapse.
use crate::model::Mesh;
use glam::Vec3;
use rayon::prelude::*;
use std::collections::HashMap;

/// Weight similarity kernel width.
const SIGMA: f32 = 0.1;
/// Influences below this are ignored when looking for similar surface.
const EPS: f32 = 1e-3;

fn sparse(j: &[u16; 4], w: &[f32; 4]) -> Vec<(u16, f32)> {
    let mut v: Vec<(u16, f32)> = Vec::with_capacity(4);
    for k in 0..4 {
        if w[k] > 0.0 {
            match v.iter_mut().find(|e| e.0 == j[k]) {
                Some(e) => e.1 += w[k],
                None => v.push((j[k], w[k])),
            }
        }
    }
    let s: f32 = v.iter().map(|e| e.1).sum();
    if s > 0.0 {
        v.iter_mut().for_each(|e| e.1 /= s);
    }
    v
}

/// Per-vertex centre of rotation in rest space, or NaN where the vertex follows a single bone
/// (no blending, nothing to fix).
pub fn compute(mesh: &Mesh) -> Vec<Vec3> {
    let n = mesh.positions.len();
    if !mesh.is_skinned() || n == 0 {
        return vec![];
    }
    let vw: Vec<Vec<(u16, f32)>> = mesh.joints.iter().zip(&mesh.weights).map(|(j, w)| sparse(j, w)).collect();
    // Triangle weights = mean of its corners; area and centroid.
    struct Tri {
        w: Vec<(u16, f32)>,
        area: f32,
        centroid: Vec3,
    }
    let tris: Vec<Tri> = mesh
        .indices
        .chunks_exact(3)
        .map(|t| {
            let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let mut w: Vec<(u16, f32)> = vec![];
            for &i in &[a, b, c] {
                for &(bj, x) in &vw[i] {
                    match w.iter_mut().find(|e| e.0 == bj) {
                        Some(e) => e.1 += x / 3.0,
                        None => w.push((bj, x / 3.0)),
                    }
                }
            }
            let (pa, pb, pc) = (mesh.positions[a], mesh.positions[b], mesh.positions[c]);
            Tri { w, area: 0.5 * (pb - pa).cross(pc - pa).length(), centroid: (pa + pb + pc) / 3.0 }
        })
        .collect();
    // Bone pair -> (triangle weight of each bone, area, centroid).
    let mut pairs: HashMap<(u16, u16), Vec<(f32, f32, f32, Vec3)>> = HashMap::new();
    for t in &tris {
        if t.area <= 0.0 {
            continue;
        }
        for x in 0..t.w.len() {
            for y in x + 1..t.w.len() {
                let (mut a, mut b) = (t.w[x], t.w[y]);
                if a.1 < EPS || b.1 < EPS {
                    continue;
                }
                if a.0 > b.0 {
                    std::mem::swap(&mut a, &mut b);
                }
                pairs.entry((a.0, b.0)).or_default().push((a.1, b.1, t.area, t.centroid));
            }
        }
    }
    let inv_s2 = 1.0 / (SIGMA * SIGMA);
    vw.par_iter()
        .map(|w| {
            let mut acc = Vec3::ZERO;
            let mut tot = 0.0f32;
            for x in 0..w.len() {
                for y in x + 1..w.len() {
                    let (mut a, mut b) = (w[x], w[y]);
                    if a.1 < EPS || b.1 < EPS {
                        continue;
                    }
                    if a.0 > b.0 {
                        std::mem::swap(&mut a, &mut b);
                    }
                    let Some(list) = pairs.get(&(a.0, b.0)) else { continue };
                    let ab = a.1 * b.1;
                    for &(ta, tb, area, c) in list {
                        let d = a.1 * tb - b.1 * ta;
                        let s = ab * ta * tb * (-d * d * inv_s2).exp() * area;
                        acc += c * s;
                        tot += s;
                    }
                }
            }
            if tot > 1e-12 { acc / tot } else { Vec3::NAN }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn makehuman_cor_inside_body() {
        let m = crate::makehuman::build(&crate::makehuman::HumanParams::default());
        let body = &m.meshes[0];
        let t = std::time::Instant::now();
        let c = super::compute(body);
        let ms = t.elapsed().as_millis();
        let valid = c.iter().filter(|p| p.is_finite()).count();
        println!("cor: {} verts, {valid} blended, {ms} ms", c.len());
        assert_eq!(c.len(), body.positions.len());
        assert!(valid > body.positions.len() / 4);
        // Centres sit near their vertex (inside the limb), never across the body.
        let far = c.iter().zip(&body.positions).filter(|(c, p)| c.is_finite() && (**c - **p).length() > 0.25).count();
        assert!(far < valid / 100, "{far} centres far from their vertex");
    }
}
