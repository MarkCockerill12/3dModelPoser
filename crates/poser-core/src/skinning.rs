//! CPU morph + linear blend skinning. Results feed both the renderer and picking.
use crate::model::Mesh;
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
use std::sync::atomic::{AtomicBool, Ordering};

/// Dual-quaternion skinning (volume preserving) on/off.
pub static DUAL_QUATERNION: AtomicBool = AtomicBool::new(true);
/// Delta-mush relaxation of skinned meshes (removes folds at strongly bent joints) on/off.
pub static DELTA_MUSH: AtomicBool = AtomicBool::new(true);

/// Rigid joint as a dual quaternion (real, dual). None when the matrix has scale.
fn to_dq(m: &Mat4) -> Option<(Quat, Quat)> {
    let (s, r, t) = m.to_scale_rotation_translation();
    if (s - Vec3::ONE).abs().max_element() > 1e-3 {
        return None;
    }
    let d = Quat::from_xyzw(t.x, t.y, t.z, 0.0) * r * 0.5;
    Some((r, d))
}
use rayon::prelude::*;

/// Deformed vertex data for one mesh.
#[derive(Clone, Debug, Default)]
pub struct DeformedMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
}

/// Morph weights for a mesh, matched by its morph target order.
pub fn apply_morphs(mesh: &Mesh, weights: &[f32], pos: &mut [Vec3], nrm: &mut [Vec3]) {
    for (t, w) in mesh.morphs.iter().zip(weights) {
        if w.abs() < 1e-5 {
            continue;
        }
        for (k, &i) in t.indices.iter().enumerate() {
            let i = i as usize;
            if i < pos.len() {
                pos[i] += t.position_deltas[k] * *w;
                if let Some(d) = t.normal_deltas.get(k) {
                    nrm[i] += *d * *w;
                }
            }
        }
    }
}

/// Skin `mesh` with `skin` matrices (or a rigid matrix) into `out`.
pub fn deform(mesh: &Mesh, morph_weights: &[f32], skin: &[Mat4], rigid: Mat4, out: &mut DeformedMesh) {
    deform_cor(mesh, morph_weights, skin, rigid, &[], out);
}

/// [`deform`] with optional per-vertex centres of rotation (see [`crate::cor`]); vertices with a
/// centre are rotated about it with the blended joint rotation (no dual-quaternion bulge).
pub fn deform_cor(mesh: &Mesh, morph_weights: &[f32], skin: &[Mat4], rigid: Mat4, cor: &[Vec3], out: &mut DeformedMesh) {
    let n = mesh.positions.len();
    out.positions.clear();
    out.positions.extend_from_slice(&mesh.positions);
    out.normals.clear();
    out.normals.extend_from_slice(&mesh.normals);
    if out.normals.len() != n {
        out.normals.resize(n, Vec3::Y);
    }
    if morph_weights.iter().any(|w| w.abs() > 1e-5) {
        apply_morphs(mesh, morph_weights, &mut out.positions, &mut out.normals);
    }
    if mesh.is_skinned() && !skin.is_empty() {
        let nmats: Vec<Mat3> = skin.iter().map(|m| Mat3::from_mat4(*m).inverse().transpose()).collect();
        let dqs: Vec<Option<(Quat, Quat)>> = if DUAL_QUATERNION.load(Ordering::Relaxed) && !mesh.linear_blend { skin.iter().map(to_dq).collect() } else { vec![None; skin.len()] };
        let cor = if cor.len() == n && DUAL_QUATERNION.load(Ordering::Relaxed) && !mesh.linear_blend { cor } else { &[] };
        let rest = &mesh.positions;
        let joints = &mesh.joints;
        let weights = &mesh.weights;
        let nj = skin.len();
        out.positions
            .par_iter_mut()
            .zip(out.normals.par_iter_mut())
            .enumerate()
            .with_min_len(1024)
            .for_each(|(i, (p, nr))| {
                let j = joints[i];
                let w = weights[i];
                // Dual quaternion blend when every influence is rigid.
                let all_rigid = (0..4).all(|k| w[k] <= 0.0 || dqs.get(j[k] as usize).is_some_and(|d| d.is_some()));
                if all_rigid {
                    let mut real = Vec4::ZERO;
                    let mut dual = Vec4::ZERO;
                    let mut pivot: Option<Quat> = None;
                    for k in 0..4 {
                        if w[k] <= 0.0 {
                            continue;
                        }
                        let (r, d) = dqs[j[k] as usize].unwrap();
                        let s = match pivot {
                            Some(p0) if p0.dot(r) < 0.0 => -w[k],
                            None => {
                                pivot = Some(r);
                                w[k]
                            }
                            _ => w[k],
                        };
                        real += Vec4::from(r) * s;
                        dual += Vec4::from(d) * s;
                    }
                    let len = real.length();
                    // Centre of rotation: rotate about it, move it by linear blending.
                    if let Some(c) = cor.get(i).copied().filter(|c| c.is_finite()) {
                        if len > 1e-8 {
                            // Follow morphs with the centre (it was found on the unmorphed mesh).
                            let c = c + (*p - rest[i]);
                            let r = Quat::from_vec4(real / len);
                            let mut cc = Vec3::ZERO;
                            for k in 0..4 {
                                if w[k] > 0.0 {
                                    cc += skin[j[k] as usize].transform_point3(c) * w[k];
                                }
                            }
                            *p = r * (*p - c) + cc;
                            *nr = (r * *nr).normalize_or(Vec3::Y);
                            return;
                        }
                    }
                    if len > 1e-8 {
                        let r = Quat::from_vec4(real / len);
                        let d = Quat::from_vec4(dual / len);
                        let t = (d * 2.0) * r.conjugate();
                        *p = r * *p + Vec3::new(t.x, t.y, t.z);
                        *nr = (r * *nr).normalize_or(Vec3::Y);
                        return;
                    }
                }
                let mut acc = Vec3::ZERO;
                let mut accn = Vec3::ZERO;
                for k in 0..4 {
                    let wk = w[k];
                    if wk <= 0.0 {
                        continue;
                    }
                    let ji = j[k] as usize;
                    if ji >= nj {
                        continue;
                    }
                    acc += skin[ji].transform_point3(*p) * wk;
                    accn += (nmats[ji] * *nr) * wk;
                }
                *p = acc;
                *nr = accn.normalize_or(Vec3::Y);
            });
    } else {
        let nm = Mat3::from_mat4(rigid).inverse().transpose();
        out.positions.par_iter_mut().with_min_len(4096).for_each(|p| *p = rigid.transform_point3(*p));
        out.normals.par_iter_mut().with_min_len(4096).for_each(|n| *n = (nm * *n).normalize_or(Vec3::Y));
    }
}

/// Twist helper bones (e.g. MakeHuman `upperarm02`, `lowerarm02`) that should share the twist
/// of their main limb bone: (main bone, helper, fraction of the twist the main bone keeps).
pub fn twist_split_pairs(skel: &crate::skeleton::Skeleton, hm: &crate::humanoid::HumanoidMap) -> Vec<(usize, usize, f32)> {
    use crate::humanoid::HumanBone as H;
    let mut out = vec![];
    if !hm.is_valid() {
        return out;
    }
    for (main, next, keep) in [
        (H::LeftUpperArm, H::LeftLowerArm, 0.5),
        (H::RightUpperArm, H::RightLowerArm, 0.5),
        (H::LeftLowerArm, H::LeftHand, 0.2),
        (H::RightLowerArm, H::RightHand, 0.2),
        (H::LeftUpperLeg, H::LeftLowerLeg, 0.5),
        (H::RightUpperLeg, H::RightLowerLeg, 0.5),
        (H::LeftLowerLeg, H::LeftFoot, 0.4),
        (H::RightLowerLeg, H::RightFoot, 0.4),
    ] {
        let (Some(m), Some(n)) = (hm.get(main), hm.get(next)) else { continue };
        // A single unmapped bone between the main bone and the next joint, lying on the main
        // bone's axis, is a twist helper.
        let Some(h) = skel.bones[n].parent.filter(|p| *p != m && skel.bones[*p].parent == Some(m) && hm.human_of(*p).is_none()) else { continue };
        let t = skel.bones[h].rest.translation;
        let axis = skel.bones[m].axis;
        if t.length() < 1e-6 || t.normalize().dot(axis) < 0.98 {
            continue;
        }
        out.push((m, h, keep));
    }
    out
}

/// Move part of each main limb bone's twist (about its own axis) onto its twist helper. Every
/// other bone keeps exactly the same world transform, so this only changes how skin deforms.
pub fn apply_twist_split(skel: &crate::skeleton::Skeleton, pairs: &[(usize, usize, f32)], locals: &[crate::transform::Transform]) -> Vec<crate::transform::Transform> {
    let mut out = locals.to_vec();
    for &(m, h, keep) in pairs {
        let axis = skel.bones[m].axis;
        let delta = (skel.bones[m].rest.rotation.inverse() * out[m].rotation).normalize();
        let delta = if delta.w < 0.0 { -delta } else { delta };
        let v = Vec3::new(delta.x, delta.y, delta.z);
        let twist = 2.0 * v.dot(axis).atan2(delta.w);
        let x = twist * (1.0 - keep);
        if x.abs() < 1e-5 {
            continue;
        }
        let r = Quat::from_axis_angle(axis, x);
        out[m].rotation = (out[m].rotation * r.inverse()).normalize();
        out[h].rotation = (r * out[h].rotation).normalize();
        out[h].translation = r * out[h].translation;
    }
    out
}

/// Share of the upper arm's swing that the shoulder-blade helper's skin follows.
pub const SHOULDER_CAP_SHARE: f32 = 0.5;
/// Shoulder cap on/off (debug A/B).
pub static SHOULDER_CAP: AtomicBool = AtomicBool::new(true);

/// Shoulder cap: skin held by the shoulder-blade helper between collarbone and upper arm (e.g.
/// MakeHuman `shoulder01`, the top of the shoulder) follows part of the upper arm's swing,
/// turning about the shoulder joint. The skin round the joint then never has to blend across
/// the arm's full angle (the cause of the ballooned / collapsed shoulder with arms overhead).
/// Design Doll gets the same effect from a collarbone bone that owns the shoulder cap. Only
/// skinning matrices change; bones stay where the pose puts them.
pub fn shoulder_cap(skel: &crate::skeleton::Skeleton, hm: &crate::humanoid::HumanoidMap, world: &[Mat4], skin: &mut [Mat4]) {
    use crate::humanoid::HumanBone as H;
    if !hm.is_valid() || world.len() != skel.len() || skin.len() != skel.len() || !SHOULDER_CAP.load(Ordering::Relaxed) {
        return;
    }
    for (sh, ua) in [(H::LeftShoulder, H::LeftUpperArm), (H::RightShoulder, H::RightUpperArm)] {
        let (Some(sb), Some(ub)) = (hm.get(sh), hm.get(ua)) else { continue };
        let Some(bb) = skel.bones[ub].parent.filter(|p| *p != sb && hm.human_of(*p).is_none()) else { continue };
        let rot = |m: &Mat4| Quat::from_mat3(&Mat3::from_mat4(*m).mul_scalar(1.0)).normalize();
        let (rb, ru) = (rot(&world[bb]), rot(&world[ub]));
        let axis = skel.bones[ub].axis;
        // Arm direction if it had simply followed the blade, and where it actually points.
        let u0 = (rb * skel.bones[ub].rest.rotation) * axis;
        let u1 = ru * axis;
        if u0.length_squared() < 1e-8 || u1.length_squared() < 1e-8 {
            continue;
        }
        let swing = Quat::from_rotation_arc(u0.normalize(), u1.normalize());
        let h = Quat::IDENTITY.slerp(swing, SHOULDER_CAP_SHARE);
        let j = world[ub].w_axis.truncate();
        let m = Mat4::from_translation(j) * Mat4::from_quat(h) * Mat4::from_translation(-j);
        skin[bb] = m * skin[bb];
    }
}

#[cfg(test)]
mod twist_tests {
    use super::*;

    #[test]
    fn shoulder_cap_only_moves_blade_skin_about_the_joint() {
        use crate::humanoid::HumanBone as H;
        let m = crate::makehuman::build(&crate::makehuman::HumanParams::default());
        let (sk, hm) = (&m.skeleton, &m.humanoid);
        let mut locals = sk.rest_locals();
        let rest = sk.evaluate(&locals, None);
        let mut skin = rest.skin.clone();
        shoulder_cap(sk, hm, &rest.world, &mut skin);
        assert!(skin.iter().zip(&rest.skin).all(|(a, b)| a.abs_diff_eq(*b, 1e-5)), "rest pose must be untouched");
        let ua = hm.get(H::LeftUpperArm).unwrap();
        let blade = sk.bones[ua].parent.unwrap();
        locals[ua].rotation = locals[ua].rotation * Quat::from_rotation_z(1.4);
        let posed = sk.evaluate(&locals, None);
        let mut skin = posed.skin.clone();
        shoulder_cap(sk, hm, &posed.world, &mut skin);
        for i in 0..skin.len() {
            if i != blade {
                assert!(skin[i].abs_diff_eq(posed.skin[i], 1e-5), "bone {i} changed");
            }
        }
        assert!(!skin[blade].abs_diff_eq(posed.skin[blade], 1e-3), "blade skin should follow the arm");
        // The shoulder joint (in rest space) stays where the pose puts it.
        let j_rest = rest.world[ua].w_axis.truncate();
        let j = posed.world[ua].w_axis.truncate();
        assert!((skin[blade].transform_point3(j_rest) - j).length() < 1e-4);
    }

    #[test]
    fn twist_split_keeps_joints_in_place() {
        let m = crate::makehuman::build(&crate::makehuman::HumanParams::default());
        let pairs = twist_split_pairs(&m.skeleton, &m.humanoid);
        assert!(pairs.len() >= 4, "found {} twist helpers", pairs.len());
        let mut locals = m.skeleton.rest_locals();
        for &(b, _, _) in &pairs {
            let ax = m.skeleton.bones[b].axis;
            locals[b].rotation = locals[b].rotation * Quat::from_rotation_x(0.4) * Quat::from_axis_angle(ax, 1.1);
        }
        let split = apply_twist_split(&m.skeleton, &pairs, &locals);
        let a = m.skeleton.evaluate(&locals, None).world;
        let b = m.skeleton.evaluate(&split, None).world;
        let helpers: Vec<usize> = pairs.iter().flat_map(|p| [p.0, p.1]).collect();
        for i in 0..a.len() {
            if helpers.contains(&i) {
                // Position never changes; only the twist about the bone axis does.
                assert!((a[i].w_axis - b[i].w_axis).length() < 1e-4, "bone {i} moved");
                continue;
            }
            assert!(a[i].abs_diff_eq(b[i], 1e-4), "bone {i} ({}) changed", m.skeleton.bones[i].name);
        }
    }
}
