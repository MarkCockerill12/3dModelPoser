//! Blender-like dark theme.
use egui::{Color32, CornerRadius, Stroke, Visuals};

pub const ACCENT: Color32 = Color32::from_rgb(71, 114, 179); // Blender selection blue
pub const ACTIVE: Color32 = Color32::from_rgb(255, 160, 40); // active bone orange
pub const AXIS_X: Color32 = Color32::from_rgb(237, 57, 82);
pub const AXIS_Y: Color32 = Color32::from_rgb(130, 204, 26);
pub const AXIS_Z: Color32 = Color32::from_rgb(47, 132, 227);
pub const PIN: Color32 = Color32::from_rgb(230, 60, 60);

pub fn apply(ctx: &egui::Context) {
    let mut v = Visuals::dark();
    let bg = Color32::from_rgb(48, 48, 48);
    let panel = Color32::from_rgb(40, 40, 40);
    v.panel_fill = panel;
    v.window_fill = Color32::from_rgb(36, 36, 36);
    v.extreme_bg_color = Color32::from_rgb(29, 29, 29);
    v.faint_bg_color = Color32::from_rgb(44, 44, 44);
    v.selection.bg_fill = ACCENT;
    v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    v.hyperlink_color = ACCENT;
    let r = CornerRadius::same(4);
    v.widgets.noninteractive.bg_fill = panel;
    v.widgets.noninteractive.corner_radius = r;
    v.widgets.inactive.bg_fill = Color32::from_rgb(84, 84, 84);
    v.widgets.inactive.weak_bg_fill = Color32::from_rgb(70, 70, 70);
    v.widgets.inactive.corner_radius = r;
    v.widgets.hovered.bg_fill = Color32::from_rgb(100, 100, 100);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(90, 90, 90);
    v.widgets.hovered.corner_radius = r;
    v.widgets.active.bg_fill = ACCENT;
    v.widgets.active.weak_bg_fill = ACCENT;
    v.widgets.active.corner_radius = r;
    v.widgets.open.bg_fill = bg;
    v.window_corner_radius = CornerRadius::same(6);
    ctx.set_visuals(v);
    ctx.global_style_mut(|s| {
        s.wrap_mode = Some(egui::TextWrapMode::Truncate);
        s.spacing.item_spacing = egui::vec2(6.0, 4.0);
        s.spacing.slider_width = 150.0;
        s.spacing.interact_size.y = 20.0;
    });
}

/// Simple generated window icon (mannequin silhouette on blue).
pub fn app_icon() -> egui::IconData {
    let img = image::load_from_memory(include_bytes!("../assets/icon.png")).map(|i| i.to_rgba8());
    match img {
        Ok(i) => egui::IconData { width: i.width(), height: i.height(), rgba: i.into_raw() },
        Err(_) => egui::IconData::default(),
    }
}
