//! The Opaline design system, ported for the TensorHive shell.
//!
//! One set of tokens for both appearances: a sidebar a step darker than
//! the canvas, content on the canvas itself, cards only where something is
//! actionable, one accent used sparingly, status carried by small colored
//! glyphs. 14px UI text — the density of a tool used all day.

use cpui::{Color, Theme};

/// The opal accent: violet with enough luminance to read on both planes.
const OPAL_DARK: u32 = 0x8b7cf6;
const OPAL_LIGHT: u32 = 0x6d5ae6;

pub fn dark() -> Theme {
    Theme {
        background: Color::hex(0x111114),
        foreground: Color::hex(0xececf1),
        surface: Color::hex(0x18181d),
        muted: Color::hex(0x202027),
        muted_foreground: Color::hex(0x8f8f9c),
        border: Color::hex(0x26262e),
        border_strong: Color::hex(0x363641),
        accent: Color::hex(OPAL_DARK),
        accent_hover: Color::hex(0x9d90f8),
        accent_active: Color::hex(0x7a69ee),
        accent_foreground: Color::hex(0xffffff),
        secondary: Color::hex(0x24242c),
        secondary_foreground: Color::hex(0xececf1),
        danger: Color::hex(0xef5160),
        danger_hover: Color::hex(0xf26a77),
        danger_active: Color::hex(0xdc3b4b),
        danger_foreground: Color::hex(0xffffff),
        success: Color::hex(0x3ecf8e),
        success_foreground: Color::hex(0x04251a),
        warning: Color::hex(0xf5a524),
        warning_foreground: Color::hex(0x2b1a02),
        ring: Color::hex(OPAL_DARK).alpha(0.45),
        shadow: Color::hex(0x000000).alpha(0.45),
        scrim: Color::hex(0x000000).alpha(0.55),
        tooltip: Color::hex(0x2a2a33),
        tooltip_foreground: Color::hex(0xececf1),
        selection: Color::hex(OPAL_DARK).alpha(0.35),
        ..sizes(Theme::dark())
    }
}

pub fn light() -> Theme {
    Theme {
        background: Color::hex(0xffffff),
        foreground: Color::hex(0x17171c),
        surface: Color::hex(0xffffff),
        muted: Color::hex(0xf2f2f5),
        muted_foreground: Color::hex(0x6b6b78),
        border: Color::hex(0xe7e7ec),
        border_strong: Color::hex(0xd3d3db),
        accent: Color::hex(OPAL_LIGHT),
        accent_hover: Color::hex(0x7e6df0),
        accent_active: Color::hex(0x5a46d6),
        accent_foreground: Color::hex(0xffffff),
        secondary: Color::hex(0xf0f0f4),
        secondary_foreground: Color::hex(0x17171c),
        danger: Color::hex(0xdc2f42),
        danger_hover: Color::hex(0xe4485a),
        danger_active: Color::hex(0xc22436),
        danger_foreground: Color::hex(0xffffff),
        success: Color::hex(0x17a06a),
        success_foreground: Color::hex(0xffffff),
        warning: Color::hex(0xd48806),
        warning_foreground: Color::hex(0xffffff),
        ring: Color::hex(OPAL_LIGHT).alpha(0.35),
        shadow: Color::hex(0x1b1b2a).alpha(0.10),
        scrim: Color::hex(0x101018).alpha(0.35),
        tooltip: Color::hex(0x17171c),
        tooltip_foreground: Color::hex(0xffffff),
        selection: Color::hex(OPAL_LIGHT).alpha(0.22),
        ..sizes(Theme::light())
    }
}

/// Shared metrics: 14px text, 8px rhythm, soft radii.
fn sizes(base: Theme) -> Theme {
    let t = base.with_font_size(14.0).with_radius(8.0);
    Theme {
        control_height_sm: 26.0,
        control_height: 32.0,
        control_height_lg: 40.0,
        row_height: 30.0,
        ..t
    }
}

/// Workbench tokens beyond cpui's roles.
#[derive(Debug, Clone, Copy)]
pub struct Tokens {
    pub dark: bool,
    /// The sidebar plane — a step off the canvas.
    pub sidebar: Color,
    /// Row hover and selection fills in lists.
    pub hover: Color,
    pub selected: Color,
    /// Code blocks, terminal, tool output.
    pub code: Color,
    pub code_border: Color,
    /// Third text level: timestamps, hints.
    pub faint: Color,
    pub accent: Color,
    pub accent_soft: Color,
    pub success: Color,
    pub warning: Color,
    pub danger: Color,
    pub info: Color,
    /// The opal gradient of the mark: violet → cyan → rose.
    pub opal: [Color; 3],
    /// The user's own message surface.
    pub bubble: Color,
}

pub fn tokens_for(t: &Theme) -> Tokens {
    let dark = t.is_dark();
    if dark {
        Tokens {
            dark,
            sidebar: Color::hex(0x0c0c0f),
            hover: Color::hex(0xffffff).alpha(0.045),
            selected: Color::hex(0xffffff).alpha(0.08),
            code: Color::hex(0x0b0b0e),
            code_border: Color::hex(0x23232b),
            faint: Color::hex(0x62626e),
            accent: t.accent,
            accent_soft: t.accent.alpha(0.14),
            success: t.success,
            warning: t.warning,
            danger: t.danger,
            info: Color::hex(0x5eb1ff),
            opal: [Color::hex(0x8b7cf6), Color::hex(0x4fd1e8), Color::hex(0xf08bd0)],
            bubble: Color::hex(0x23232b),
        }
    } else {
        Tokens {
            dark,
            sidebar: Color::hex(0xf7f7f9),
            hover: Color::hex(0x000000).alpha(0.04),
            selected: Color::hex(0x000000).alpha(0.065),
            code: Color::hex(0xf6f6f9),
            code_border: Color::hex(0xe6e6ec),
            faint: Color::hex(0x9a9aa6),
            accent: t.accent,
            accent_soft: t.accent.alpha(0.10),
            success: t.success,
            warning: t.warning,
            danger: t.danger,
            info: Color::hex(0x1f7ae0),
            opal: [Color::hex(0x6d5ae6), Color::hex(0x19a7c4), Color::hex(0xd9579f)],
            bubble: Color::hex(0xf1f1f5),
        }
    }
}

pub fn tokens(ui: &cpui::Ui<'_>) -> Tokens {
    tokens_for(&ui.theme())
}

/// Layout constants.
pub const SIDEBAR_W: f32 = 264.0;
pub const SIDEBAR_RAIL_W: f32 = 56.0;
pub const CONTENT_MAX_W: f32 = 760.0;
/// Below this window width the sidebar folds to a rail.
pub const AUTO_RAIL_MAX: f32 = 900.0;
