//! Small shared pieces of the visual language: the mark, status dots,
//! section labels, icon buttons, chips — ported from the Opaline shell.

use crate::theme::tokens;
use cpui::{Color, ColorStop, GradientShape, IconName, Rect, Ui};

/// The opal mark: a rounded gem with the three-stop gradient and a soft
/// highlight. Drawn, not shipped as an image.
pub fn logo(ui: &mut Ui<'_>, size: f32) {
    let tk = tokens(ui);
    ui.canvas(size, size).paint(move |p| {
        let r = Rect::new(0.0, 0.0, size, size);
        let stops = [
            ColorStop::new(tk.opal[0], 0.0),
            ColorStop::new(tk.opal[1], 0.55),
            ColorStop::new(tk.opal[2], 1.0),
        ];
        p.fill_gradient(r, size * 0.3, GradientShape::Linear(135.0), &stops);
        let shine = [
            ColorStop::new(Color::hex(0xffffff).alpha(0.38), 0.0),
            ColorStop::new(Color::hex(0xffffff).alpha(0.0), 1.0),
        ];
        let inner = Rect::new(size * 0.18, size * 0.14, size * 0.64, size * 0.42);
        p.fill_gradient(inner, size * 0.2, GradientShape::Linear(180.0), &shine);
    });
}

/// Engine status → glyph color. Running shows accent, the rest are honest.
pub fn status_dot(ui: &mut Ui<'_>, state: &str) {
    let tk = tokens(ui);
    let color = match state {
        "ready" => tk.success,
        "loading" => tk.warning,
        "error" => tk.danger,
        _ => tk.faint,
    };
    ui.row().w(8).h(8).rounded(999).bg(color).children(|_| {});
}

/// A small uppercase group label — the quiet structure of lists.
pub fn section_label(ui: &mut Ui<'_>, text: &str) {
    let tk = tokens(ui);
    ui.row().w_fill().px(10).pt(14).pb(4).items_center().children(|ui| {
        ui.text(text.to_uppercase())
            .text_size(11)
            .font_semibold()
            .letter_spacing(0.6)
            .text_color(tk.faint);
    });
}

/// A ghost icon button with a tooltip; `label` is also its accessible name.
pub fn icon_button(ui: &mut Ui<'_>, icon: IconName, label: &str) -> bool {
    ui.button(label).icon(icon).icon_only().ghost().small().tooltip(label).clicked()
}

/// A rounded tag: muted fill, optional colored text.
pub fn chip(ui: &mut Ui<'_>, text: &str, color: Option<Color>) {
    let t = ui.theme();
    let tk = tokens(ui);
    let fg = color.unwrap_or(t.muted_foreground);
    let bg = color.map(|c| c.alpha(0.13)).unwrap_or(tk.hover);
    ui.row().px(8).py(2).rounded(999).bg(bg).items_center().children(|ui| {
        ui.text(text).text_size(12).font_medium().text_color(fg);
    });
}

/// A chip with an icon in front.
pub fn icon_chip(ui: &mut Ui<'_>, icon: IconName, text: &str, color: Option<Color>) {
    let t = ui.theme();
    let tk = tokens(ui);
    let fg = color.unwrap_or(t.muted_foreground);
    let bg = color.map(|c| c.alpha(0.13)).unwrap_or(tk.hover);
    ui.row().px(8).py(2).gap(5).rounded(999).bg(bg).items_center().children(|ui| {
        ui.icon(icon).size(13).text_color(fg);
        ui.text(text).text_size(12).font_medium().text_color(fg);
    });
}

/// Download progress bar: a quiet track, the opal gradient filling it.
pub fn progress_bar(ui: &mut Ui<'_>, fraction: f32) {
    let tk = tokens(ui);
    let frac = fraction.clamp(0.0, 1.0);
    ui.row().w_fill().h(5).rounded(3).bg(tk.code).border(1, tk.code_border).children(|ui| {
        if frac > 0.0 {
            ui.row().h_fill().w(cpui::Sizing::Percent(frac)).rounded(3).bg(tk.accent).children(|_| {});
        }
    });
}
