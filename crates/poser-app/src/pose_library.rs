//! Extended pose library (drawing-reference poses beyond the basics in `presets.rs`).
//! Same conventions: character faces +Z, its left is +X, up is +Y. Limb helpers take segment
//! directions in the parent's frame (the body frame when the spine is straight); the right side
//! is given in world axes too (-X = the figure's right). Every pose must stay inside the default
//! joint limits (test `presets_within_joint_limits`).
use crate::presets::{PB, hand_presets, leg, rx, ry, rz};
use poser_core::glam::{Quat, Vec3};
use poser_core::humanoid::{HumanBone as H, Side};
use poser_core::pose::HumanPose;

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Hand shape by preset name (falls back to relaxed).
fn hand(name: &str) -> HumanPose {
    let all = hand_presets();
    all.iter().find(|h| h.name == name).cloned().unwrap_or_else(|| all[0].clone())
}

impl PB {
    fn hands(self, l: &str, r: &str) -> Self {
        self.hand(Side::Left, &hand(l)).hand(Side::Right, &hand(r))
    }
    /// Feet slightly apart, legs straight.
    fn stand(self) -> Self {
        self.sym(H::LeftUpperLeg, leg(v(0.05, -1.0, 0.0), 0.0))
    }
    fn arms_relaxed(self) -> Self {
        self.arms(v(0.16, -1.0, 0.02), v(0.12, -0.98, 0.15))
    }
    /// Seated on a chair-height surface.
    fn chair(self) -> Self {
        self.hips(v(0.0, -0.46, -0.08), rx(-4.0)).legs(v(0.12, -0.08, 1.0), v(0.04, -1.0, 0.05))
    }
    fn fight_legs(self) -> Self {
        self.lleg(v(0.2, -0.95, 0.25), v(0.1, -0.97, -0.2)).rleg(v(-0.12, -0.95, -0.25), v(-0.05, -0.92, -0.38))
    }
    fn hand_on_hip_l(self) -> Self {
        self.larm(v(0.63, -0.73, -0.23), v(-0.72, -0.69, 0.17))
    }
    fn hand_on_hip_r(self) -> Self {
        self.rarm(v(-0.63, -0.73, -0.23), v(0.72, -0.69, 0.17))
    }
}

pub fn more_poses() -> Vec<HumanPose> {
    vec![
        // ---- Standing ---------------------------------------------------------------------
        PB::new("Arms crossed", "Standing")
            .stand()
            .larm(v(0.3, -0.9, 0.3), v(-0.85, 0.2, 0.45))
            .rarm(v(-0.3, -0.88, 0.36), v(0.85, 0.08, 0.5))
            .set(H::Head, rx(-4.0))
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("Hands on hips", "Standing")
            .sym(H::LeftUpperLeg, leg(v(0.1, -1.0, 0.0), 0.0))
            .hand_on_hip_l()
            .hand_on_hip_r()
            .hands("Flat", "Flat")
            .done(),
        PB::new("Hands in pockets", "Standing")
            .hips(v(0.0, 0.0, 0.0), rz(-3.0))
            .stand()
            .arms(v(0.22, -0.97, -0.05), v(-0.15, -0.92, 0.36))
            .set(H::Head, rz(4.0))
            .hands("Grip", "Grip")
            .done(),
        PB::new("Hands behind back", "Standing")
            .stand()
            .arms(v(0.15, -0.9, -0.4), v(-0.75, -0.1, -0.6))
            .set(H::Chest, rx(-4.0))
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("Casual lean", "Standing")
            .hips(v(-0.03, -0.01, 0.0), rz(-6.0) * ry(8.0))
            .set(H::Spine, rz(4.0))
            .set(H::Chest, rz(4.0))
            .set(H::Head, rz(-6.0) * ry(-10.0))
            .lleg(v(0.14, -1.0, 0.12), v(0.06, -0.97, -0.1))
            .rleg(v(-0.02, -1.0, -0.02), v(-0.02, -1.0, 0.0))
            .hand_on_hip_l()
            .rarm(v(-0.16, -1.0, 0.02), v(-0.12, -0.98, 0.15))
            .hands("Flat", "Relaxed")
            .done(),
        PB::new("Looking over shoulder", "Standing")
            .stand()
            .set(H::Spine, ry(12.0))
            .set(H::Chest, ry(14.0))
            .set(H::Neck, ry(40.0))
            .set(H::Head, ry(40.0) * rx(-5.0))
            .arms_relaxed()
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("At attention", "Standing")
            .sym(H::LeftUpperLeg, leg(v(0.01, -1.0, 0.0), 0.0))
            .arms(v(0.08, -1.0, 0.02), v(0.06, -1.0, 0.05))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Power stance", "Standing")
            .sym(H::LeftUpperLeg, leg(v(0.22, -0.97, 0.02), 0.0))
            .sym(H::LeftFoot, ry(-8.0))
            .hand_on_hip_l()
            .hand_on_hip_r()
            .set(H::Head, rx(-8.0))
            .hands("Fist", "Fist")
            .done(),
        // ---- Gestures ---------------------------------------------------------------------
        PB::new("Thinking", "Gesture")
            .stand()
            .larm(v(-0.12, -0.65, 0.75), v(-0.37, 0.85, -0.37))
            .rarm(v(-0.2, -0.95, 0.2), v(0.85, 0.1, 0.5))
            .set(H::Head, rx(12.0) * rz(-6.0))
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("Saluting", "Gesture")
            .sym(H::LeftUpperLeg, leg(v(0.01, -1.0, 0.0), 0.0))
            .larm(v(0.08, -1.0, 0.02), v(0.06, -1.0, 0.05))
            .rarm(v(-0.98, 0.1, 0.18), v(0.9, 0.4, 0.12))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Pointing", "Gesture")
            .stand()
            .rarm(v(-0.15, 0.1, 0.98), v(-0.12, 0.1, 0.99))
            .larm(v(0.16, -1.0, 0.02), v(0.12, -0.98, 0.15))
            .set(H::Chest, ry(-8.0))
            .hands("Relaxed", "Point")
            .done(),
        PB::new("Phone call", "Gesture")
            .stand()
            .larm(v(0.28, -0.6, 0.75), v(-0.42, 0.85, -0.3))
            .rarm(v(-0.16, -1.0, 0.02), v(-0.12, -0.98, 0.15))
            .set(H::Head, rz(-8.0))
            .hands("Grip", "Relaxed")
            .done(),
        PB::new("Victory", "Gesture")
            .sym(H::LeftUpperLeg, leg(v(0.12, -1.0, 0.0), 0.0))
            .arms(v(0.5, 0.85, 0.1), v(0.42, 0.9, 0.1))
            .set(H::Head, rx(-15.0))
            .hands("Fist", "Fist")
            .done(),
        PB::new("Stretching", "Gesture")
            .stand()
            .arms(v(0.12, 0.99, 0.05), v(-0.3, 0.95, 0.05))
            .set(H::Chest, rx(-6.0))
            .set(H::Head, rx(-10.0))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Hand on heart", "Gesture")
            .stand()
            .rarm(v(-0.22, -0.9, 0.36), v(0.93, 0.37, 0.0))
            .larm(v(0.16, -1.0, 0.02), v(0.12, -0.98, 0.15))
            .set(H::Head, rx(6.0))
            .hands("Relaxed", "Flat")
            .done(),
        PB::new("Facepalm", "Gesture")
            .stand()
            .rarm(v(0.12, -0.52, 0.85), v(0.37, 0.83, -0.45))
            .larm(v(0.16, -1.0, 0.02), v(0.12, -0.98, 0.15))
            .set(H::Neck, rx(12.0))
            .set(H::Head, rx(15.0))
            .hands("Relaxed", "Flat")
            .done(),
        PB::new("Clapping", "Gesture")
            .stand()
            .arms(v(0.25, -0.75, 0.6), v(-0.75, 0.25, 0.6))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Shrug", "Gesture")
            .stand()
            .arms(v(0.3, -0.92, 0.15), v(0.55, 0.0, 0.83))
            .set(H::Head, rz(8.0))
            .hands("Spread", "Spread")
            .done(),
        PB::new("Cheering", "Gesture")
            .sym(H::LeftUpperLeg, leg(v(0.1, -1.0, 0.0), 0.0))
            .rarm(v(-0.2, 0.98, 0.0), v(-0.15, 0.98, 0.1))
            .larm(v(0.2, -0.9, 0.3), v(0.1, 0.3, 0.95))
            .set(H::Head, rx(-12.0))
            .hands("Fist", "Fist")
            .done(),
        PB::new("Calling out", "Gesture")
            .stand()
            .arms(v(0.1, -0.75, 0.64), v(-0.5, 0.85, -0.15))
            .set(H::Chest, rx(-5.0))
            .set(H::Head, rx(-8.0))
            .hands("Cupped", "Cupped")
            .done(),
        PB::new("Selfie", "Gesture")
            .stand()
            .larm(v(0.4, 0.45, 0.8), v(0.35, 0.5, 0.8))
            .rarm(v(-0.5, -0.6, 0.62), v(0.55, 0.83, 0.1))
            .set(H::Head, rz(-8.0) * rx(-5.0))
            .hands("Grip", "Peace")
            .done(),
        // ---- Sitting ----------------------------------------------------------------------
        PB::new("Sitting, legs crossed", "Sitting")
            .hips(v(0.0, -0.46, -0.08), rx(-4.0))
            .rleg(v(-0.12, -0.08, 1.0), v(-0.04, -1.0, 0.05))
            .lleg(v(-0.2, 0.1, 0.97), v(0.02, -0.9, 0.42))
            .left_foot_point()
            .arms(v(0.18, -0.92, 0.3), v(0.02, -0.35, 0.94))
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("Sitting, elbows on knees", "Sitting")
            .hips(v(0.0, -0.46, -0.08), rx(10.0))
            .legs(v(0.15, -0.08, 1.0), v(0.06, -1.0, 0.05))
            .set(H::Spine, rx(20.0))
            .set(H::Chest, rx(12.0))
            .set(H::Neck, rx(-20.0))
            .set(H::Head, rx(-15.0))
            .arms(v(0.1, -0.75, 0.66), v(-0.45, 0.35, 0.82))
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("Typing at a desk", "Sitting")
            .chair()
            .set(H::Spine, rx(8.0))
            .set(H::Head, rx(15.0))
            .arms(v(0.15, -0.9, 0.4), v(0.0, -0.15, 0.99))
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("Sitting on the floor", "Sitting")
            .hips(v(0.0, -0.85, 0.0), Quat::IDENTITY)
            .legs(v(0.08, -0.05, 1.0), v(0.06, -0.1, 1.0))
            .set(H::Spine, rx(5.0))
            .arms(v(0.2, -0.85, -0.45), v(0.05, -0.95, -0.3))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Hugging knees", "Sitting")
            .hips(v(0.0, -0.8, -0.05), rx(-10.0))
            .set(H::Spine, rx(18.0))
            .set(H::Chest, rx(10.0))
            .set(H::Head, rx(10.0))
            .legs(v(0.1, 0.55, 0.83), v(0.03, -0.97, 0.1))
            .arms(v(0.2, -0.55, 0.81), v(-0.65, -0.35, 0.67))
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("Lounging", "Sitting")
            .hips(v(0.0, -0.8, 0.0), rx(-20.0))
            .lleg(v(0.08, 0.45, 0.89), v(0.02, -0.95, 0.3))
            .rleg(v(-0.08, -0.34, 0.94), v(-0.05, -0.4, 0.92))
            .arms(v(0.25, -0.75, -0.6), v(0.1, -0.85, -0.5))
            .set(H::Head, rx(10.0))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Seiza (kneeling on heels)", "Sitting")
            .hips(v(0.0, -0.62, 0.0), Quat::IDENTITY)
            .legs(v(0.05, -0.35, 0.94), v(0.0, -0.2, -0.98))
            .sym(H::LeftFoot, rx(50.0))
            .arms(v(0.15, -0.95, 0.25), v(0.0, -0.4, 0.92))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Praying", "Sitting")
            .hips(v(0.0, -0.47, 0.0), Quat::IDENTITY)
            .legs(v(0.06, -1.0, 0.04), v(0.02, -0.08, -1.0))
            .sym(H::LeftFoot, rx(45.0))
            .arms(v(0.25, -0.85, 0.45), v(-0.6, 0.55, 0.58))
            .set(H::Neck, rx(15.0))
            .set(H::Head, rx(18.0))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Proposal (one knee)", "Sitting")
            .hips(v(0.0, -0.45, 0.0), Quat::IDENTITY)
            .lleg(v(0.1, -0.12, 1.0), v(0.04, -1.0, 0.02))
            .rleg(v(-0.06, -1.0, -0.12), v(-0.02, -0.06, -1.0))
            .right(H::LeftFoot, rx(45.0))
            .rarm(v(-0.12, -0.3, 0.95), v(-0.05, 0.05, 1.0))
            .larm(v(0.25, -0.75, 0.6), v(0.1, -0.5, 0.86))
            .set(H::Head, rx(-10.0))
            .hands("Relaxed", "Cupped")
            .done(),
        // ---- Lying ------------------------------------------------------------------------
        PB::new("Lying on side", "Lying")
            .hips(v(0.0, -0.85, 0.0), rz(90.0))
            .lleg(v(0.05, -0.7, 0.71), v(0.02, -0.95, -0.3))
            .rleg(v(-0.05, -0.85, 0.5), v(-0.02, -0.95, -0.25))
            .rarm(v(-0.1, 0.99, 0.05), v(-0.05, 0.99, 0.1))
            .larm(v(0.15, -0.55, 0.82), v(0.1, -0.95, 0.3))
            .set(H::Head, rz(10.0))
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("Lying on front", "Lying")
            .hips(v(0.0, -0.9, 0.0), rx(90.0))
            .sym(H::LeftUpperLeg, leg(v(0.06, -1.0, 0.0), 0.0))
            .sym(H::LeftFoot, rx(40.0))
            .arms(v(0.85, 0.35, 0.4), v(-0.7, 0.25, 0.67))
            .set(H::Neck, rx(-30.0))
            .set(H::Head, rx(-25.0))
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("Lying, hands behind head", "Lying")
            .hips(v(0.0, -0.86, -0.6), rx(-90.0))
            .arms(v(0.85, 0.45, 0.25), v(-0.55, 0.8, -0.2))
            .lleg(v(0.05, -0.55, 0.83), v(0.0, -0.88, -0.47))
            .rleg(v(-0.05, -1.0, 0.0), v(-0.03, -1.0, 0.0))
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("Sleeping (curled)", "Lying")
            .hips(v(0.0, -0.85, 0.0), rz(90.0))
            .set(H::Spine, rx(15.0))
            .set(H::Head, rx(20.0))
            .legs(v(0.05, -0.2, 0.98), v(0.02, -0.95, -0.2))
            .arms(v(0.1, -0.3, 0.95), v(-0.1, 0.4, 0.9))
            .hands("Relaxed", "Relaxed")
            .done(),
        // ---- Motion -----------------------------------------------------------------------
        PB::new("Leap", "Motion")
            .hips(v(0.0, 0.0, 0.0), rx(20.0))
            .set(H::Chest, rx(-10.0))
            .lleg(v(0.05, -0.15, 0.99), v(0.03, -0.1, 0.99))
            .rleg(v(-0.05, -0.82, -0.57), v(-0.02, 0.2, -0.98))
            .sym(H::LeftFoot, rx(40.0))
            .larm(v(0.85, 0.35, 0.4), v(0.8, 0.4, 0.45))
            .rarm(v(-0.85, 0.3, -0.42), v(-0.8, 0.35, -0.45))
            .hands("Flat", "Flat")
            .lift(0.4)
            .done(),
        PB::new("Falling backwards", "Motion")
            .hips(v(0.0, 0.0, 0.0), rx(-30.0))
            .legs(v(0.1, -0.5, 0.86), v(0.05, -0.95, 0.3))
            .arms(v(0.6, 0.7, 0.3), v(0.45, 0.8, 0.4))
            .set(H::Head, rx(20.0))
            .hands("Spread", "Spread")
            .lift(0.3)
            .done(),
        PB::new("Sneaking", "Motion")
            .hips(v(0.0, -0.1, 0.0), rx(15.0))
            .set(H::Spine, rx(10.0))
            .set(H::Head, rx(-15.0))
            .lleg(v(0.08, -0.92, 0.38), v(0.03, -0.95, -0.2))
            .rleg(v(-0.05, -0.95, -0.15), v(-0.02, -0.85, -0.5))
            .sym(H::LeftFoot, rx(30.0))
            .arms(v(0.3, -0.7, 0.35), v(0.1, 0.6, 0.79))
            .hands("Claw", "Claw")
            .done(),
        PB::new("Walking, hands in pockets", "Motion")
            .hips(v(0.0, -0.03, 0.0), ry(-5.0))
            .set(H::Chest, ry(6.0))
            .set(H::LeftUpperLeg, leg(v(0.03, -0.94, 0.33), 0.0))
            .set(H::LeftLowerLeg, crate::presets::knee(12.0))
            .set(H::LeftFoot, rx(-12.0))
            .right(H::LeftUpperLeg, leg(v(0.03, -0.96, -0.28), 0.0))
            .right(H::LeftLowerLeg, crate::presets::knee(28.0))
            .right(H::LeftFoot, rx(18.0))
            .arms(v(0.22, -0.97, -0.05), v(-0.15, -0.92, 0.36))
            .hands("Grip", "Grip")
            .done(),
        // ---- Action -----------------------------------------------------------------------
        PB::new("Punch", "Action")
            .hips(v(0.0, -0.08, 0.0), ry(-20.0))
            .set(H::Chest, ry(-10.0))
            .fight_legs()
            .larm(v(0.0, 0.05, 1.0), v(0.0, 0.05, 1.0))
            .rarm(v(-0.3, -0.75, 0.6), v(0.15, 0.85, 0.5))
            .hands("Fist", "Fist")
            .done(),
        PB::new("Front kick", "Action")
            .set(H::Spine, rx(-6.0))
            .lleg(v(0.06, 0.3, 0.95), v(0.05, 0.3, 0.95))
            .rleg(v(-0.05, -1.0, 0.0), v(-0.02, -1.0, 0.05))
            .set(H::LeftFoot, rx(-20.0))
            .arms(v(0.3, -0.75, 0.6), v(-0.1, 0.85, 0.5))
            .hands("Fist", "Fist")
            .done(),
        PB::new("Side kick", "Action")
            .hips(v(0.0, 0.0, 0.0), rz(25.0))
            .set(H::Spine, rz(-8.0))
            .set(H::Chest, rz(-8.0))
            .lleg(v(0.92, -0.35, 0.1), v(0.92, -0.35, 0.1))
            .rleg(v(-0.25, -0.97, 0.0), v(-0.2, -0.98, 0.05))
            .arms(v(0.3, -0.75, 0.6), v(-0.1, 0.85, 0.5))
            .hands("Fist", "Fist")
            .done(),
        PB::new("Boxing guard", "Action")
            .hips(v(0.0, -0.06, 0.0), ry(-25.0))
            .fight_legs()
            .arms(v(0.3, -0.8, 0.5), v(-0.2, 0.85, 0.45))
            .set(H::Head, rx(10.0) * ry(20.0))
            .hands("Fist", "Fist")
            .done(),
        PB::new("Blocking", "Action")
            .fight_legs()
            .arms(v(0.25, -0.3, 0.92), v(-0.15, 0.98, 0.1))
            .set(H::Head, rx(10.0))
            .hands("Fist", "Fist")
            .done(),
        PB::new("Sword ready", "Action")
            .hips(v(0.0, -0.06, 0.0), ry(-15.0))
            .fight_legs()
            .larm(v(0.12, -0.8, 0.58), v(-0.45, -0.1, 0.89))
            .rarm(v(-0.25, -0.8, 0.55), v(0.35, -0.05, 0.94))
            .hands("Grip", "Grip")
            .done(),
        PB::new("Sword overhead strike", "Action")
            .set(H::Spine, rx(-8.0))
            .fight_legs()
            .larm(v(0.2, 0.95, 0.2), v(-0.4, 0.85, 0.35))
            .rarm(v(-0.3, 0.93, 0.2), v(0.3, 0.9, 0.3))
            .hands("Grip", "Grip")
            .done(),
        PB::new("Throwing", "Action")
            .hips(v(0.0, 0.0, 0.0), ry(-25.0))
            .set(H::Chest, ry(-15.0))
            .lleg(v(0.1, -0.95, 0.3), v(0.05, -0.97, 0.1))
            .rleg(v(-0.1, -0.95, -0.25), v(-0.05, -0.9, -0.4))
            .rarm(v(-0.9, 0.3, -0.15), v(0.1, 0.95, -0.1))
            .larm(v(0.4, 0.15, 0.9), v(0.4, 0.15, 0.9))
            .hands("Flat", "Grip")
            .done(),
        PB::new("Archery", "Action")
            .sym(H::LeftUpperLeg, leg(v(0.15, -1.0, 0.0), 0.0))
            .larm(v(1.0, 0.05, 0.05), v(1.0, 0.05, 0.05))
            .rarm(v(-0.9, 0.05, -0.3), v(0.6, 0.05, 0.8))
            .set(H::Neck, ry(30.0))
            .set(H::Head, ry(40.0))
            .hands("Fist", "Grip")
            .done(),
        PB::new("Aiming (two hands)", "Action")
            .fight_legs()
            .larm(v(-0.35, 0.0, 0.94), v(-0.3, 0.0, 0.95))
            .rarm(v(0.35, 0.0, 0.94), v(0.3, 0.0, 0.95))
            .set(H::Head, rx(5.0))
            .hands("Grip", "Point")
            .done(),
        PB::new("Flying", "Action")
            .hips(v(0.0, 0.0, 0.0), rx(90.0))
            .rarm(v(-0.12, 0.99, 0.05), v(-0.1, 0.99, 0.05))
            .larm(v(0.15, -0.99, 0.05), v(0.12, -0.99, 0.05))
            .lleg(v(0.04, -1.0, 0.0), v(0.03, -0.98, -0.2))
            .rleg(v(-0.04, -1.0, 0.0), v(-0.03, -1.0, 0.0))
            .sym(H::LeftFoot, rx(40.0))
            .set(H::Neck, rx(-25.0))
            .set(H::Head, rx(-30.0))
            .hands("Flat", "Fist")
            .lift(0.6)
            .done(),
        // ---- Sports & dance ---------------------------------------------------------------
        PB::new("Arabesque", "Sports & dance")
            .hips(v(0.0, 0.0, 0.0), rx(40.0))
            .set(H::Spine, rx(-10.0))
            .set(H::Chest, rx(-10.0))
            .set(H::Head, rx(-25.0))
            .rleg(v(-0.03, -0.77, 0.64), v(-0.03, -0.77, 0.64))
            .lleg(v(0.05, -0.82, -0.57), v(0.03, -0.75, -0.66))
            .set(H::LeftFoot, rx(45.0))
            .larm(v(0.15, 0.5, 0.85), v(0.12, 0.55, 0.83))
            .rarm(v(-0.95, 0.1, -0.2), v(-0.95, 0.15, -0.2))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Yoga tree", "Sports & dance")
            .rleg(v(-0.03, -1.0, 0.0), v(-0.02, -1.0, 0.02))
            .lleg(v(0.75, -0.55, 0.35), v(-0.6, -0.8, 0.05))
            .arms(v(0.25, -0.85, 0.45), v(-0.6, 0.55, 0.58))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Yoga warrior", "Sports & dance")
            .lleg(v(0.75, -0.65, 0.1), v(0.1, -0.99, 0.05))
            .rleg(v(-0.5, -0.87, 0.0), v(-0.5, -0.87, 0.0))
            .arms(v(1.0, 0.02, 0.0), v(1.0, 0.02, 0.0))
            .set(H::Neck, ry(35.0))
            .set(H::Head, ry(35.0))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Plank", "Sports & dance")
            .hips(v(0.0, -0.6, 0.0), rx(85.0))
            .arms(v(0.15, 0.05, 0.99), v(0.1, 0.0, 1.0))
            .sym(H::LeftUpperLeg, leg(v(0.05, -1.0, 0.0), 0.0))
            .sym(H::LeftFoot, rx(-30.0))
            .set(H::Head, rx(-10.0))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Basketball shot", "Sports & dance")
            .legs(v(0.08, -0.97, 0.2), v(0.05, -0.96, -0.25))
            .rarm(v(-0.2, 0.85, 0.45), v(0.0, 0.95, 0.3))
            .larm(v(0.45, 0.55, 0.7), v(-0.6, 0.6, 0.5))
            .set(H::Head, rx(-15.0))
            .hands("Cupped", "Spread")
            .lift(0.12)
            .done(),
        PB::new("Disco", "Sports & dance")
            .hips(v(0.0, 0.0, 0.0), rz(-6.0) * ry(10.0))
            .lleg(v(0.12, -0.95, 0.1), v(0.08, -0.97, 0.2))
            .rleg(v(-0.05, -1.0, 0.0), v(-0.03, -1.0, 0.0))
            .rarm(v(-0.6, 0.75, 0.2), v(-0.55, 0.8, 0.2))
            .hand_on_hip_l()
            .set(H::Head, rz(-8.0) * rx(-10.0))
            .hands("Flat", "Point")
            .done(),
        PB::new("Dance spin", "Sports & dance")
            .rleg(v(-0.04, -1.0, 0.0), v(-0.02, -1.0, 0.02))
            .lleg(v(0.08, -0.9, -0.4), v(0.02, -0.3, -0.95))
            .set(H::LeftFoot, rx(40.0))
            .arms(v(0.95, 0.25, 0.1), v(0.9, 0.35, 0.2))
            .set(H::Head, rx(-10.0))
            .hands("Flat", "Flat")
            .done(),
        // ---- Everyday ---------------------------------------------------------------------
        PB::new("Carrying a box", "Everyday")
            .stand()
            .set(H::Spine, rx(-5.0))
            .arms(v(0.25, -0.75, 0.6), v(-0.05, 0.05, 1.0))
            .hands("Flat", "Flat")
            .done(),
        PB::new("Reading a book", "Everyday")
            .stand()
            .arms(v(0.25, -0.85, 0.45), v(-0.35, 0.35, 0.87))
            .set(H::Neck, rx(12.0))
            .set(H::Head, rx(15.0))
            .hands("Cupped", "Cupped")
            .done(),
        PB::new("Drinking", "Everyday")
            .stand()
            .rarm(v(-0.14, -0.75, 0.64), v(0.5, 0.85, -0.2))
            .larm(v(0.16, -1.0, 0.02), v(0.12, -0.98, 0.15))
            .set(H::Head, rx(-10.0))
            .hands("Relaxed", "Grip")
            .done(),
        PB::new("Checking watch", "Everyday")
            .stand()
            .larm(v(0.15, -0.85, 0.5), v(-0.75, 0.25, 0.6))
            .rarm(v(-0.16, -1.0, 0.02), v(-0.12, -0.98, 0.15))
            .set(H::Neck, rx(15.0))
            .set(H::Head, rx(15.0) * ry(10.0))
            .hands("Relaxed", "Relaxed")
            .done(),
        PB::new("Leaning on a wall", "Everyday")
            .hips(v(0.0, 0.0, 0.0), rz(8.0))
            .lleg(v(-0.12, -0.99, 0.05), v(-0.08, -0.99, 0.0))
            .rleg(v(-0.05, -1.0, 0.0), v(-0.03, -1.0, 0.0))
            .rarm(v(-0.95, 0.25, 0.0), v(-0.95, 0.3, 0.0))
            .larm(v(0.16, -1.0, 0.02), v(0.12, -0.98, 0.15))
            .hands("Relaxed", "Flat")
            .done(),
    ]
}

impl PB {
    /// Crossed-over leg's foot points a little.
    fn left_foot_point(self) -> Self {
        self.set(H::LeftFoot, rx(20.0))
    }
}
