//! The HUD's visual language: palette, typefaces, icons and shared widgets.
//!
//! The look is an engraved atlas: ink panels, vellum text and brass accents.
//! Every screen draws from here, so a change of color or control shape lands
//! everywhere at once.

use eframe::egui::{self, Align2, Color32, FontFamily, FontId, Pos2, Rect, Response, RichText, Sense, Stroke, Ui, Vec2};
pub use egui_phosphor::fill as icon;
use natural_frontiers::settings::Settings;

// ---- Palette ----------------------------------------------------------------

/// Straight-alpha color usable in `const` items.
pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    Color32::from_rgba_premultiplied(
        ((r as u16 * a as u16 + 127) / 255) as u8,
        ((g as u16 * a as u16 + 127) / 255) as u8,
        ((b as u16 * a as u16 + 127) / 255) as u8,
        a,
    )
}

/// Dark text on brass and other bright fills.
pub const INK: Color32 = Color32::from_rgb(20, 18, 14);
pub const PANEL_BG: Color32 = Color32::from_rgb(13, 17, 24);
pub const BAR_BG: Color32 = rgba(13, 17, 24, 250);
/// Floating HUD cards over the map.
pub const CARD_BG: Color32 = rgba(14, 19, 27, 244);
pub const CARD_BG_SOFT: Color32 = rgba(14, 19, 27, 228);
/// Modal windows are fully opaque: nothing may bleed through a table of numbers.
pub const MODAL_BG: Color32 = Color32::from_rgb(15, 20, 28);
/// Recessed areas inside a card (tables, wells).
pub const WELL_BG: Color32 = Color32::from_rgb(11, 15, 21);
/// Raised controls (buttons, pills).
pub const PILL_BG: Color32 = rgba(37, 45, 58, 215);
pub const PILL_HOVER: Color32 = rgba(54, 64, 81, 240);
pub const TRACK_BG: Color32 = rgba(255, 244, 220, 26);

pub const BRASS: Color32 = Color32::from_rgb(214, 180, 110);
pub const BRASS_BRIGHT: Color32 = Color32::from_rgb(244, 215, 136);
pub const BRASS_DIM: Color32 = rgba(196, 164, 102, 105);
/// Fill behind a selected tab, toggle or option.
pub const BRASS_WASH: Color32 = rgba(196, 158, 82, 78);
/// Warm hairline for card edges and dividers.
pub const EDGE_DIM: Color32 = rgba(222, 208, 178, 38);

pub const TEXT_DIM: Color32 = Color32::from_rgb(156, 166, 181);
pub const TEXT_BODY: Color32 = Color32::from_rgb(222, 226, 233);
pub const TEXT_HEAD: Color32 = Color32::from_rgb(245, 235, 211);
pub const GOLD: Color32 = Color32::from_rgb(245, 214, 120);
pub const GOOD: Color32 = Color32::from_rgb(122, 214, 150);
pub const WARN: Color32 = Color32::from_rgb(246, 192, 88);
pub const BAD: Color32 = Color32::from_rgb(243, 117, 101);
pub const RESEARCH: Color32 = Color32::from_rgb(150, 208, 244);
pub const SEA: Color32 = Color32::from_rgb(128, 194, 240);
pub const CHASE: Color32 = Color32::from_rgb(255, 168, 108);
pub const MERGE: Color32 = Color32::from_rgb(138, 224, 218);

pub fn with_alpha(c: Color32, a: u8) -> Color32 {
    rgba(c.r(), c.g(), c.b(), a)
}

/// White or ink, whichever reads better on `bg` (realm colors run from navy to yellow).
pub fn text_on(bg: Color32) -> Color32 {
    let lum = 0.299 * bg.r() as f32 + 0.587 * bg.g() as f32 + 0.114 * bg.b() as f32;
    if lum > 158.0 {
        INK
    } else {
        Color32::WHITE
    }
}

// ---- Typefaces --------------------------------------------------------------

const BOLD: &str = "nf-bold";
const DISPLAY: &str = "nf-display";
const ICONS: &str = "nf-icons";
const CODE: &str = "nf-code";

/// Alegreya Sans sits small on its em; this brings its x-height up to par so
/// nominal sizes stay comparable with ordinary interface faces.
const TEXT_TWEAK: f32 = 1.14;
/// Its capitals ride high in the line box; nudge them down to look centered.
const TEXT_DROP: f32 = 0.075;
/// Drop that centers a Phosphor icon on the lowercase letters beside it.
const ICON_DROP: f32 = 0.14;

fn family(name: &'static str) -> FontFamily {
    FontFamily::Name(name.into())
}

pub fn font(size: f32) -> FontId {
    FontId::proportional(size)
}

pub fn font_bold(size: f32) -> FontId {
    FontId::new(size, family(BOLD))
}

/// Marcellus: titles, realm names and place names on the globe.
pub fn font_display(size: f32) -> FontId {
    FontId::new(size, family(DISPLAY))
}

pub fn font_icon(size: f32) -> FontId {
    FontId::new(size, family(ICONS))
}

/// A true monospace face, for the debug inspector's aligned columns.
pub fn font_code(size: f32) -> FontId {
    FontId::new(size, family(CODE))
}

/// `RichText` weights that egui's color-only `strong()` cannot express.
pub trait RichTextExt {
    fn bold(self) -> RichText;
}

impl RichTextExt for RichText {
    fn bold(self) -> RichText {
        self.family(family(BOLD))
    }
}

fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let mut add = |name: &str, bytes: &'static [u8], scale: f32, y: f32| {
        let data = egui::FontData::from_static(bytes).tweak(egui::FontTweak { scale, y_offset_factor: y, ..Default::default() });
        fonts.font_data.insert(name.to_owned(), data);
    };
    add("alegreya", include_bytes!("../assets/fonts/AlegreyaSans-Medium.ttf"), TEXT_TWEAK, TEXT_DROP);
    add("alegreya-bold", include_bytes!("../assets/fonts/AlegreyaSans-Bold.ttf"), TEXT_TWEAK, TEXT_DROP);
    add("marcellus", include_bytes!("../assets/fonts/Marcellus-Regular.ttf"), 1.0, 0.0);
    fonts.font_data.insert("phosphor".into(), egui_phosphor::Variant::Fill.font_data());
    // Icons set inside a line of text sit lower than icons drawn on their own.
    let inline = egui_phosphor::Variant::Fill.font_data().tweak(egui::FontTweak { y_offset_factor: ICON_DROP, ..Default::default() });
    fonts.font_data.insert("phosphor-inline".into(), inline);

    // egui's bundled faces stay behind ours as the fallback for symbols and
    // scripts we do not ship (chat can contain anything).
    let bundled = fonts.families[&FontFamily::Proportional].clone();
    let code = fonts.families[&FontFamily::Monospace].clone();
    let chain = |first: &[&str]| -> Vec<String> { first.iter().map(|s| s.to_string()).chain(bundled.iter().cloned()).collect() };
    let text = chain(&["alegreya", "phosphor-inline"]);
    fonts.families.insert(FontFamily::Proportional, text.clone());
    // Our text figures are tabular already, so numbers keep the text face.
    fonts.families.insert(FontFamily::Monospace, text);
    fonts.families.insert(family(BOLD), chain(&["alegreya-bold", "phosphor-inline"]));
    fonts.families.insert(family(DISPLAY), chain(&["marcellus", "alegreya", "phosphor-inline"]));
    fonts.families.insert(family(ICONS), chain(&["phosphor"]));
    fonts.families.insert(family(CODE), code);
    ctx.set_fonts(fonts);
}

// ---- egui style -------------------------------------------------------------

/// One-time setup: fonts plus the first style pass.
pub fn install(ctx: &egui::Context, settings: &Settings) {
    install_fonts(ctx);
    apply(ctx, settings);
}

/// Rebuild the egui style (call again whenever the font or UI scale changes).
pub fn apply(ctx: &egui::Context, settings: &Settings) {
    let mut style = (*ctx.style()).clone();
    // Start from dark visuals explicitly: eframe follows the system appearance,
    // and on a light desktop the fields we leave alone (disabled fade, slider
    // rails, text-edit wells) would otherwise come out white.
    style.visuals = egui::Visuals::dark();
    let v = &mut style.visuals;
    v.panel_fill = PANEL_BG;
    v.window_fill = MODAL_BG;
    v.window_rounding = egui::Rounding::same(8.0);
    v.window_stroke = Stroke::new(1.0_f32, BRASS_DIM);
    v.window_shadow = shadow(28.0, 190);
    v.popup_shadow = shadow(18.0, 150);
    v.menu_rounding = egui::Rounding::same(7.0);
    v.override_text_color = Some(TEXT_BODY);
    v.extreme_bg_color = WELL_BG;
    v.faint_bg_color = rgba(255, 244, 220, 9);
    v.hyperlink_color = BRASS_BRIGHT;
    v.slider_trailing_fill = true;
    v.striped = false;

    let r = egui::Rounding::same(5.0);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = CARD_BG;
    // Disabled controls fade toward this.
    w.noninteractive.weak_bg_fill = Color32::from_rgb(16, 20, 28);
    w.noninteractive.bg_stroke = Stroke::new(1.0_f32, EDGE_DIM);
    w.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_BODY);
    w.noninteractive.rounding = r;

    w.inactive.bg_fill = rgba(64, 74, 92, 235);
    w.inactive.weak_bg_fill = PILL_BG;
    w.inactive.bg_stroke = Stroke::new(1.0_f32, EDGE_DIM);
    w.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_BODY);
    w.inactive.rounding = r;

    w.hovered.bg_fill = rgba(82, 94, 115, 245);
    w.hovered.weak_bg_fill = PILL_HOVER;
    w.hovered.bg_stroke = Stroke::new(1.0_f32, BRASS_DIM);
    w.hovered.fg_stroke = Stroke::new(1.2_f32, Color32::WHITE);
    w.hovered.rounding = r;
    w.hovered.expansion = 0.0;

    w.active.bg_fill = rgba(150, 122, 66, 245);
    w.active.weak_bg_fill = rgba(92, 78, 48, 245);
    w.active.bg_stroke = Stroke::new(1.0_f32, BRASS);
    w.active.fg_stroke = Stroke::new(1.2_f32, TEXT_HEAD);
    w.active.rounding = r;
    w.active.expansion = 0.0;

    w.open.weak_bg_fill = BRASS_WASH;
    w.open.bg_stroke = Stroke::new(1.0_f32, BRASS_DIM);
    w.open.fg_stroke = Stroke::new(1.0_f32, TEXT_HEAD);
    w.open.rounding = r;

    v.selection.bg_fill = rgba(176, 142, 74, 150);
    v.selection.stroke = Stroke::new(1.0_f32, BRASS_BRIGHT);

    let ts = settings.text_styles();
    style.text_styles.insert(egui::TextStyle::Small, font(ts.small));
    style.text_styles.insert(egui::TextStyle::Body, font(ts.body));
    style.text_styles.insert(egui::TextStyle::Button, font(ts.button));
    style.text_styles.insert(egui::TextStyle::Heading, font_display(ts.heading));
    style.text_styles.insert(egui::TextStyle::Monospace, FontId::monospace(ts.monospace));

    let pad = (1.0 + (settings.ui_font_scale - 1.0) * 0.4).clamp(0.9, 1.3);
    style.spacing.item_spacing = egui::vec2(6.0, 4.5) * pad;
    style.spacing.button_padding = egui::vec2(8.0, 3.5) * pad;
    style.spacing.menu_margin = egui::Margin::same(9.0);
    style.spacing.scroll =
        egui::style::ScrollStyle { bar_width: 7.0, floating_width: 3.0, handle_min_length: 24.0, ..egui::style::ScrollStyle::floating() };
    style.interaction.tooltip_delay = 0.25;
    ctx.set_style(style);
    ctx.options_mut(|o| o.zoom_with_keyboard = false);
    ctx.set_zoom_factor(settings.ui_scale);
}

fn shadow(blur: f32, alpha: u8) -> egui::epaint::Shadow {
    egui::epaint::Shadow { offset: egui::vec2(0.0, blur * 0.28), blur, spread: 0.0, color: Color32::from_black_alpha(alpha) }
}

/// Current text scale relative to the default body size, for hand-drawn widgets.
pub fn scale_of(ui: &Ui) -> f32 {
    let body = ui.style().text_styles.get(&egui::TextStyle::Body).map_or(12.5, |f| f.size);
    (body / natural_frontiers::settings::TextStyleSizes::scaled(1.0).body).clamp(0.8, 1.8)
}

// ---- Frames -----------------------------------------------------------------

pub fn card_frame(bg: Color32, border: Color32, margin: egui::Margin) -> egui::Frame {
    egui::Frame::none().fill(bg).stroke(Stroke::new(1.0_f32, border)).rounding(egui::Rounding::same(8.0)).shadow(shadow(16.0, 130)).inner_margin(margin)
}

/// Flat inset group inside a card or modal (no shadow).
pub fn well_frame(margin: egui::Margin) -> egui::Frame {
    egui::Frame::none().fill(WELL_BG).stroke(Stroke::new(1.0_f32, EDGE_DIM)).rounding(egui::Rounding::same(6.0)).inner_margin(margin)
}

pub fn modal_frame() -> egui::Frame {
    egui::Frame::none()
        .fill(MODAL_BG)
        .stroke(Stroke::new(1.0_f32, BRASS_DIM))
        .rounding(egui::Rounding::same(10.0))
        .shadow(shadow(40.0, 210))
        .inner_margin(egui::Margin::same(16.0))
}

/// Centered modal without egui's title bar; open the body with [`modal_header`].
pub fn modal(id: &str) -> egui::Window<'static> {
    egui::Window::new(id.to_owned())
        .id(egui::Id::new(id.to_owned()))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .order(egui::Order::Foreground)
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .frame(modal_frame())
}

// ---- Text helpers -----------------------------------------------------------

/// Small brass section label, letterspaced like an engraved plate caption.
pub fn eyebrow(text: impl Into<String>) -> RichText {
    RichText::new(text).small().bold().color(BRASS).extra_letter_spacing(0.7)
}

/// `icon  text` as one label-ready string (the icon face backs every text family).
pub fn iconed(glyph: &str, text: impl std::fmt::Display) -> String {
    format!("{glyph}  {text}")
}

/// Shorten to `n` characters, marking the cut with an ellipsis.
pub fn ellipsize(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        return s.to_string();
    }
    let mut out: String = s.chars().take(n.saturating_sub(1)).collect();
    out.truncate(out.trim_end().len());
    out.push('…');
    out
}

/// Shorten `s` with an ellipsis until it fits `max_w` pixels in `font`.
pub fn fit_text(ui: &Ui, s: &str, font: FontId, max_w: f32) -> String {
    let wide = |t: &str| ui.painter().layout_no_wrap(t.to_owned(), font.clone(), TEXT_BODY).size().x;
    let mut n = s.chars().count();
    let mut out = s.to_string();
    while n > 1 && wide(&out) > max_w {
        n -= 1;
        out = ellipsize(s, n);
    }
    out
}

/// `12345` as `12,345`.
pub fn group_digits(v: f64) -> String {
    let neg = v < -0.5;
    let digits = format!("{:.0}", v.abs());
    let mut out = String::with_capacity(digits.len() + 4);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if neg {
        format!("−{out}")
    } else {
        out
    }
}

/// Map label with a dark halo so it reads over snow, desert and open sea alike.
pub fn halo_text(p: &egui::Painter, pos: Pos2, text: &str, font: FontId, color: Color32, halo: u8) -> Rect {
    let dark = p.layout_no_wrap(text.to_owned(), font.clone(), Color32::from_black_alpha(halo));
    for d in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (0.8, 1.2)] {
        p.galley(pos + egui::vec2(d.0, d.1), dark.clone(), Color32::BLACK);
    }
    let g = p.layout_no_wrap(text.to_owned(), font, color);
    let rect = Rect::from_min_size(pos, g.size());
    p.galley(pos, g, color);
    rect
}

// ---- Widgets ----------------------------------------------------------------

/// Two-line readout for the top bar: icon, bold value, quiet caption.
pub struct Stat<'a> {
    pub glyph: &'a str,
    pub tint: Color32,
    pub value: &'a str,
    pub value_col: Color32,
    pub sub: &'a str,
    pub sub_col: Color32,
}

impl Stat<'_> {
    pub fn width(&self, ui: &Ui) -> f32 {
        let s = scale_of(ui);
        let p = ui.painter();
        let v = p.layout_no_wrap(self.value.to_owned(), font_bold(13.5 * s), self.value_col).size().x;
        let c = p.layout_no_wrap(self.sub.to_owned(), font(9.6 * s), self.sub_col).size().x;
        17.0 * s + 19.0 + v.max(c)
    }

    /// Whether the cell fits in what is left of the row.
    pub fn fits(&self, ui: &Ui) -> bool {
        self.width(ui) <= ui.available_width()
    }

    pub fn show(self, ui: &mut Ui, on: bool) -> Response {
        let s = scale_of(ui);
        let p = ui.painter();
        let v = p.layout_no_wrap(self.value.to_owned(), font_bold(13.5 * s), self.value_col);
        let c = p.layout_no_wrap(self.sub.to_owned(), font(9.6 * s), self.sub_col);
        let ic = 17.0 * s;
        let w = self.width(ui);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, ui.available_height()), Sense::click());
        if ui.is_rect_visible(rect) {
            let p = ui.painter();
            paint_bar_hover(p, rect, resp.hovered(), on);
            p.text(Pos2::new(rect.left() + 6.0 + ic * 0.5, rect.center().y), Align2::CENTER_CENTER, self.glyph, font_icon(ic), self.tint);
            let x = rect.left() + 6.0 + ic + 7.0;
            let h = v.size().y + c.size().y - 3.0;
            let top = rect.center().y - h * 0.5;
            let vy = v.size().y;
            p.galley(Pos2::new(x, top), v, self.value_col);
            p.galley(Pos2::new(x, top + vy - 3.0), c, self.sub_col);
        }
        resp
    }
}

fn paint_bar_hover(p: &egui::Painter, rect: Rect, hot: bool, on: bool) {
    let r = rect.shrink2(egui::vec2(0.0, 1.0));
    if on {
        p.rect(r, 6.0, BRASS_WASH, Stroke::new(1.0_f32, BRASS_DIM));
    } else if hot {
        p.rect_filled(r, 6.0, rgba(255, 244, 220, 16));
    }
}

/// Top-bar destination: icon over a small caption, with an optional count badge.
pub fn nav_button(ui: &mut Ui, glyph: &str, label: &str, on: bool, badge: Option<(usize, Color32)>, tip: &str) -> bool {
    let s = scale_of(ui);
    let col = if on { TEXT_HEAD } else { TEXT_DIM };
    let g = ui.painter().layout_no_wrap(label.to_owned(), font(9.8 * s), col);
    let bare = label.is_empty();
    let w = if bare { 27.0 * s } else { (g.size().x + 12.0).max(38.0 * s) };
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, ui.available_height()), Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let hot = resp.hovered();
        paint_bar_hover(p, rect, hot, on);
        let ic = 16.5 * s;
        let h = if bare { ic } else { ic + g.size().y - 1.0 };
        let top = rect.center().y - h * 0.5;
        let icol = if on {
            BRASS_BRIGHT
        } else if hot {
            TEXT_HEAD
        } else {
            rgba(206, 198, 180, 255)
        };
        let ic_c = Pos2::new(rect.center().x, top + ic * 0.5);
        p.text(ic_c, Align2::CENTER_CENTER, glyph, font_icon(ic), icol);
        p.galley(Pos2::new(rect.center().x - g.size().x * 0.5, top + ic - 1.0), g, col);
        if let Some((n, bcol)) = badge.filter(|b| b.0 > 0) {
            let t = p.layout_no_wrap(n.to_string(), font_bold(8.6 * s), INK);
            let r = Rect::from_center_size(ic_c + egui::vec2(ic * 0.62, -ic * 0.26), egui::vec2((t.size().x + 7.0).max(13.0 * s), 12.5 * s));
            p.rect(r, r.height() * 0.5, bcol, Stroke::new(1.5_f32, PANEL_BG));
            p.galley(r.center() - t.size() * 0.5, t, INK);
        }
    }
    resp.on_hover_text(tip).clicked()
}

/// Small map-layer switch: brass while on, dim while off.
pub fn layer_toggle(ui: &mut Ui, glyph: &str, label: &str, on: bool, tip: &str) -> bool {
    let s = scale_of(ui);
    let col = if on { TEXT_BODY } else { with_alpha(TEXT_DIM, 150) };
    let g = ui.painter().layout_no_wrap(label.to_owned(), font(9.0 * s), col);
    let bare = label.is_empty();
    let size = if bare { Vec2::splat(27.0 * s) } else { egui::vec2((g.size().x + 10.0).max(34.0 * s), 33.0 * s) };
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if resp.hovered() {
            p.rect_filled(rect, 5.0, rgba(255, 244, 220, 16));
        }
        let ic = 15.0 * s;
        let h = if bare { ic } else { ic + g.size().y - 1.0 };
        let top = rect.center().y - h * 0.5;
        let icol = if on { BRASS_BRIGHT } else { with_alpha(TEXT_DIM, 130) };
        p.text(Pos2::new(rect.center().x, top + ic * 0.5), Align2::CENTER_CENTER, glyph, font_icon(ic), icol);
        p.galley(Pos2::new(rect.center().x - g.size().x * 0.5, top + ic - 1.0), g, col);
    }
    resp.on_hover_text(format!("{tip}\n{}", if on { "Shown. Click to hide" } else { "Hidden. Click to show" })).clicked()
}

/// One tool on the command dock: icon, name, price and hotkey.
pub struct DockTile<'a> {
    pub glyph: &'a str,
    pub name: &'a str,
    pub sub: &'a str,
    pub key: &'a str,
    pub on: bool,
    pub unlocked: bool,
    pub affordable: bool,
    pub accent: Color32,
}

impl DockTile<'_> {
    pub fn show(self, ui: &mut Ui) -> Response {
        let s = scale_of(ui);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(66.0, 57.0) * s, Sense::click());
        if !ui.is_rect_visible(rect) {
            return resp;
        }
        let p = ui.painter();
        let hot = resp.hovered() && self.unlocked;
        let (fill, edge) = if self.on {
            (with_alpha(self.accent, 52), Stroke::new(1.4_f32, self.accent))
        } else if hot {
            (PILL_HOVER, Stroke::new(1.0_f32, BRASS_DIM))
        } else {
            (rgba(255, 244, 220, 8), Stroke::new(1.0_f32, Color32::TRANSPARENT))
        };
        p.rect(rect, 6.0, fill, edge);
        let ready = self.unlocked && self.affordable;
        let (icol, ncol) = match (self.on, ready) {
            (true, _) => (self.accent, TEXT_HEAD),
            (false, true) => (if hot { self.accent } else { rgba(212, 204, 186, 255) }, TEXT_BODY),
            (false, false) => (with_alpha(TEXT_DIM, 120), TEXT_DIM),
        };
        let cx = rect.center().x;
        p.text(Pos2::new(cx, rect.top() + 15.5 * s), Align2::CENTER_CENTER, self.glyph, font_icon(20.0 * s), icol);
        p.text(Pos2::new(cx, rect.top() + 34.0 * s), Align2::CENTER_CENTER, self.name, font_bold(12.0 * s), ncol);
        let scol = if !self.unlocked {
            WARN
        } else if !self.affordable {
            BAD
        } else {
            TEXT_DIM
        };
        p.text(Pos2::new(cx, rect.top() + 47.0 * s), Align2::CENTER_CENTER, self.sub, font(9.8 * s), scol);
        paint_keycap(p, Pos2::new(rect.right() - 10.0 * s, rect.top() + 9.5 * s), self.key, 8.4 * s, self.on);
        resp
    }
}

/// Joined row of options in a recessed track; returns the clicked index.
/// `live` false keeps the current choice outlined but unlit (speed while paused).
pub fn segmented(ui: &mut Ui, id: &str, labels: &[String], on: Option<usize>, live: bool) -> Option<usize> {
    segments(ui, id, labels, on, live, false)
}

/// [`segmented`] stretched over the full width in equal parts.
pub fn segmented_wide(ui: &mut Ui, id: &str, labels: &[String], on: Option<usize>) -> Option<usize> {
    segments(ui, id, labels, on, true, true)
}

fn segments(ui: &mut Ui, id: &str, labels: &[String], on: Option<usize>, live: bool, fill: bool) -> Option<usize> {
    let s = scale_of(ui);
    let h = 25.0 * s;
    let galleys: Vec<_> = labels
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let (f, c) = if on == Some(i) { (font_bold(11.0 * s), if live { TEXT_HEAD } else { TEXT_BODY }) } else { (font(11.0 * s), TEXT_DIM) };
            ui.painter().layout_no_wrap(l.clone(), f, c)
        })
        .collect();
    let widths: Vec<f32> = if fill {
        vec![(ui.available_width() - 4.0) / labels.len().max(1) as f32; labels.len()]
    } else {
        galleys.iter().map(|g| (g.size().x + 11.0 * s).max(25.0 * s)).collect()
    };
    let (rect, _) = ui.allocate_exact_size(egui::vec2(widths.iter().sum::<f32>() + 4.0, h), Sense::hover());
    ui.painter().rect(rect, 6.0, WELL_BG, Stroke::new(1.0_f32, EDGE_DIM));
    let mut x = rect.left() + 2.0;
    let mut picked = None;
    for (i, (g, w)) in galleys.into_iter().zip(widths).enumerate() {
        let r = Rect::from_min_size(Pos2::new(x, rect.top() + 2.0), egui::vec2(w, h - 4.0));
        x += w;
        let resp = ui.interact(r, ui.id().with((id, i)), Sense::click());
        if on == Some(i) {
            ui.painter().rect(r, 4.5, if live { BRASS_WASH } else { Color32::TRANSPARENT }, Stroke::new(1.0_f32, BRASS_DIM));
        } else if resp.hovered() {
            ui.painter().rect_filled(r, 4.5, rgba(255, 244, 220, 16));
        }
        ui.painter().galley(r.center() - g.size() * 0.5, g, TEXT_DIM);
        if resp.clicked() {
            picked = Some(i);
        }
    }
    picked
}

/// Thin vertical divider between top-bar groups.
pub fn bar_divider(ui: &mut Ui) {
    let h = ui.available_height();
    let (r, _) = ui.allocate_exact_size(egui::vec2(5.0, h), Sense::hover());
    ui.painter().line_segment([r.center() - egui::vec2(0.0, h * 0.3), r.center() + egui::vec2(0.0, h * 0.3)], Stroke::new(1.0_f32, EDGE_DIM));
}

/// Full-width menu entry: icon, label and an optional trailing hint (hotkey, caret).
pub fn menu_row(ui: &mut Ui, glyph: &str, label: &str, trailing: &str, col: Color32) -> Response {
    let s = scale_of(ui);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 24.0 * s), Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if resp.hovered() {
            p.rect_filled(rect, 5.0, BRASS_WASH);
        }
        let cy = rect.center().y;
        p.text(
            Pos2::new(rect.left() + 13.0 * s, cy),
            Align2::CENTER_CENTER,
            glyph,
            font_icon(13.0 * s),
            if resp.hovered() { BRASS_BRIGHT } else { BRASS },
        );
        p.text(Pos2::new(rect.left() + 27.0 * s, cy), Align2::LEFT_CENTER, label, font(12.0 * s), if resp.hovered() { TEXT_HEAD } else { col });
        p.text(Pos2::new(rect.right() - 7.0, cy), Align2::RIGHT_CENTER, trailing, font_bold(9.6 * s), TEXT_DIM);
    }
    resp
}

/// `label ........ value` line for breakdown tooltips.
pub fn tip_row(ui: &mut Ui, label: &str, value: &str, col: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).small().color(TEXT_DIM));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(value).small().bold().color(col));
        });
    });
}

/// One row of mixed controls sharing a center line (a plain `horizontal` centers
/// each widget on the row height so far, so short labels ride up).
pub fn toolbar<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    let size = egui::vec2(ui.available_width(), 28.0 * scale_of(ui));
    ui.allocate_ui_with_layout(size, egui::Layout::left_to_right(egui::Align::Center), add).inner
}

/// Placeholder inside a text field (egui would paint it like typed text).
pub fn placeholder(text: &str) -> RichText {
    RichText::new(text).color(with_alpha(TEXT_DIM, 170))
}

/// Solid brass call to action.
pub fn primary_button(text: impl Into<String>) -> egui::Button<'static> {
    egui::Button::new(RichText::new(text).bold().color(INK)).fill(BRASS).stroke(Stroke::new(1.0_f32, BRASS_BRIGHT))
}

/// Button tinted by meaning (war, peace, money) without shouting.
pub fn tinted_button(text: impl Into<String>, tint: Color32) -> egui::Button<'static> {
    egui::Button::new(RichText::new(text).small().bold().color(tint)).fill(with_alpha(tint, 26)).stroke(Stroke::new(1.0_f32, with_alpha(tint, 90)))
}

/// One option in a group: brass when chosen, quiet otherwise.
pub fn option_button(text: impl Into<String>, on: bool) -> egui::Button<'static> {
    let t = RichText::new(text).small().color(if on { TEXT_HEAD } else { TEXT_DIM });
    egui::Button::new(if on { t.bold() } else { t })
        .fill(if on { BRASS_WASH } else { PILL_BG })
        .stroke(Stroke::new(1.0_f32, if on { BRASS } else { EDGE_DIM }))
}

/// Borderless square icon button.
pub fn icon_button(ui: &mut Ui, glyph: &str, tip: &str) -> Response {
    let s = scale_of(ui);
    let side = 20.0 * s;
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(side), Sense::click());
    if ui.is_rect_visible(rect) {
        let hot = resp.hovered();
        if hot {
            ui.painter().rect_filled(rect, 4.0, PILL_HOVER);
        }
        let col = if hot { TEXT_HEAD } else { TEXT_DIM };
        // The fill set boxes its cross and minus; plain strokes sit quieter in a header.
        let (c, r) = (rect.center(), 4.6 * s);
        let line = Stroke::new(1.7 * s, col);
        if glyph == icon::X {
            ui.painter().line_segment([c + egui::vec2(-r, -r), c + egui::vec2(r, r)], line);
            ui.painter().line_segment([c + egui::vec2(-r, r), c + egui::vec2(r, -r)], line);
        } else if glyph == icon::MINUS {
            ui.painter().line_segment([c - egui::vec2(r, 0.0), c + egui::vec2(r, 0.0)], line);
        } else {
            ui.painter().text(c, Align2::CENTER_CENTER, glyph, font_icon(13.0 * s), col);
        }
    }
    resp.on_hover_text(tip)
}

/// Slim progress bar on a dark track.
pub fn meter(ui: &mut Ui, frac: f32, height: f32, fill: Color32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), height), Sense::hover());
    paint_meter(ui.painter(), rect, frac, fill);
    resp
}

pub fn paint_meter(p: &egui::Painter, rect: Rect, frac: f32, fill: Color32) {
    let r = rect.height() * 0.5;
    p.rect_filled(rect, r, TRACK_BG);
    let w = rect.width() * frac.clamp(0.0, 1.0);
    if w > 0.5 {
        p.rect_filled(Rect::from_min_size(rect.min, egui::vec2(w.max(rect.height().min(rect.width())), rect.height())), r, fill);
    }
}

/// Compact command: icon, label and hotkey. Disabled ones stay legible and keep
/// their tooltip, so the reason can be read.
pub fn action_button(ui: &mut Ui, enabled: bool, glyph: &str, label: &str, key: &str, col: Color32) -> Response {
    let s = scale_of(ui);
    let col = if enabled { col } else { with_alpha(TEXT_DIM, 130) };
    let g = ui.painter().layout_no_wrap(label.to_owned(), font_bold(11.0 * s), col);
    let kw = if key.is_empty() { 0.0 } else { 17.0 * s };
    let size = egui::vec2(8.0 + 14.0 * s + 4.0 + g.size().x + kw + 8.0, 23.0 * s);
    let (rect, resp) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let hot = enabled && resp.hovered();
        let fill = if hot {
            PILL_HOVER
        } else if enabled {
            PILL_BG
        } else {
            rgba(255, 244, 220, 6)
        };
        p.rect(rect, 5.0, fill, Stroke::new(1.0_f32, if hot { with_alpha(col, 150) } else { EDGE_DIM }));
        let cy = rect.center().y;
        p.text(Pos2::new(rect.left() + 8.0 + 7.0 * s, cy), Align2::CENTER_CENTER, glyph, font_icon(12.0 * s), col);
        p.galley(Pos2::new(rect.left() + 12.0 + 14.0 * s, cy - g.size().y * 0.5), g, col);
        if !key.is_empty() {
            paint_keycap(p, Pos2::new(rect.right() - 6.0 - 7.0 * s, cy), key, 8.4 * s, false);
        }
    }
    resp
}

/// Two-step command for acts that are hard to take back: the first click arms
/// it for a few seconds and changes the label, the second one confirms.
pub fn confirm_button(ui: &mut Ui, id: egui::Id, enabled: bool, glyph: &str, label: &str, ask: &str, col: Color32) -> (Response, bool) {
    const ARMED_SECS: f64 = 4.0;
    let now = ui.input(|i| i.time);
    let armed = enabled && ui.data(|d| d.get_temp::<f64>(id)).is_some_and(|t| now - t < ARMED_SECS);
    let resp = action_button(ui, enabled, if armed { icon::WARNING } else { glyph }, if armed { ask } else { label }, "", col);
    if armed {
        ui.painter().rect_stroke(resp.rect, 5.0, Stroke::new(1.5_f32, col));
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
    }
    let clicked = enabled && resp.clicked();
    if clicked && armed {
        ui.data_mut(|d| d.remove::<f64>(id));
    } else if clicked {
        ui.data_mut(|d| d.insert_temp(id, now));
    }
    (resp, clicked && armed)
}

/// Grid of captioned figures: `(caption, value, value color, tooltip)`.
pub fn stat_grid(ui: &mut Ui, cols: usize, cells: &[(&str, String, Color32, String)]) {
    let s = scale_of(ui);
    let gap = 4.0;
    let w = (ui.available_width() - gap * (cols as f32 - 1.0)) / cols as f32;
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(gap, gap);
        for row in cells.chunks(cols) {
            ui.horizontal(|ui| {
                for (cap, value, col, tip) in row {
                    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 33.0 * s), Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(rect, 5.0, rgba(255, 244, 220, 9));
                    p.text(rect.left_top() + egui::vec2(7.0, 9.5 * s), Align2::LEFT_CENTER, cap, font(9.0 * s), TEXT_DIM);
                    let v = fit_text(ui, value, font_bold(12.5 * s), w - 10.0);
                    ui.painter().text(rect.left_top() + egui::vec2(7.0, 22.5 * s), Align2::LEFT_CENTER, v, font_bold(12.5 * s), *col);
                    if !tip.is_empty() {
                        resp.on_hover_text(tip);
                    }
                }
            });
        }
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TileState {
    Ready,
    Blocked,
    Built,
}

/// Something to build: icon, name and price. Built ones glow, blocked ones recede.
pub fn building_tile(ui: &mut Ui, width: f32, glyph: &str, name: &str, sub: &str, state: TileState) -> Response {
    let s = scale_of(ui);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, 33.0 * s), Sense::click());
    if !ui.is_rect_visible(rect) {
        return resp;
    }
    let hot = resp.hovered() && state != TileState::Blocked;
    let (fill, edge, icol, ncol, scol) = match state {
        TileState::Built => (rgba(122, 214, 150, 22), with_alpha(GOOD, 70), GOOD, TEXT_HEAD, GOOD),
        TileState::Ready if hot => (PILL_HOVER, BRASS_DIM, BRASS_BRIGHT, TEXT_HEAD, TEXT_BODY),
        TileState::Ready => (PILL_BG, EDGE_DIM, BRASS, TEXT_BODY, TEXT_DIM),
        TileState::Blocked => {
            (rgba(255, 244, 220, 5), rgba(222, 208, 178, 18), with_alpha(TEXT_DIM, 110), with_alpha(TEXT_DIM, 170), with_alpha(TEXT_DIM, 130))
        }
    };
    ui.painter().rect(rect, 5.0, fill, Stroke::new(1.0_f32, edge));
    let ic = 16.0 * s;
    ui.painter().text(Pos2::new(rect.left() + 7.0 + ic * 0.5, rect.center().y), Align2::CENTER_CENTER, glyph, font_icon(ic), icol);
    let x = rect.left() + 13.0 + ic;
    let room = rect.right() - x - 5.0;
    let name = fit_text(ui, name, font_bold(11.0 * s), room);
    let sub = fit_text(ui, sub, font(9.4 * s), room);
    ui.painter().text(Pos2::new(x, rect.top() + 11.0 * s), Align2::LEFT_CENTER, name, font_bold(11.0 * s), ncol);
    ui.painter().text(Pos2::new(x, rect.top() + 23.0 * s), Align2::LEFT_CENTER, sub, font(9.4 * s), scol);
    resp
}

/// Filled and empty squares: used and free building slots.
pub fn slot_pips(ui: &mut Ui, used: usize, total: usize) -> Response {
    let s = scale_of(ui);
    let side = 8.0 * s;
    let n = total.max(used);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(n as f32 * (side + 3.0), 12.0 * s), Sense::hover());
    for i in 0..n {
        let r = Rect::from_center_size(Pos2::new(rect.left() + side * 0.5 + i as f32 * (side + 3.0), rect.center().y), Vec2::splat(side));
        let col = if used >= total { WARN } else { BRASS };
        if i < used {
            ui.painter().rect_filled(r, 2.0, col);
        } else {
            ui.painter().rect_stroke(r.shrink(0.5), 2.0, Stroke::new(1.0_f32, BRASS_DIM));
        }
    }
    resp
}

/// Label + right-aligned value over a slim bar.
pub fn labelled_meter(ui: &mut Ui, label: &str, value: &str, frac: f32, fill: Color32) -> Response {
    let resp = ui
        .vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.horizontal(|ui| {
                ui.label(RichText::new(label).small().color(TEXT_DIM));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(value).small().bold().color(TEXT_HEAD));
                });
            });
            meter(ui, frac, 5.0, fill);
        })
        .response;
    ui.add_space(1.0);
    resp
}

/// Small raised key-cap, e.g. the hotkey on a dock button.
pub fn paint_keycap(p: &egui::Painter, center: Pos2, key: &str, size: f32, on: bool) {
    let g = p.layout_no_wrap(key.to_owned(), font_bold(size), if on { INK } else { TEXT_DIM });
    let r = Rect::from_center_size(center, egui::vec2((g.size().x + 6.0).max(size + 4.0), size + 3.5));
    p.rect(r, 3.0, if on { BRASS_BRIGHT } else { rgba(255, 244, 220, 20) }, Stroke::new(1.0_f32, if on { BRASS } else { EDGE_DIM }));
    p.galley(r.center() - g.size() * 0.5, g, TEXT_DIM);
}

pub fn keycap(ui: &mut Ui, key: &str) {
    let size = 9.5 * scale_of(ui);
    let g = ui.painter().layout_no_wrap(key.to_owned(), font_bold(size), TEXT_DIM);
    let (r, _) = ui.allocate_exact_size(egui::vec2((g.size().x + 8.0).max(size + 6.0), size + 6.0), Sense::hover());
    paint_keycap(ui.painter(), r.center(), key, size, false);
}

/// Icon + short word in a tinted pill: unit states, war / peace, sieges.
pub fn chip(ui: &mut Ui, text: &str, col: Color32) -> Response {
    let s = scale_of(ui);
    let g = ui.painter().layout_no_wrap(text.to_owned(), font_bold(9.6 * s), col);
    let (rect, resp) = ui.allocate_exact_size(g.size() + egui::vec2(10.0, 3.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect_filled(rect, rect.height() * 0.5, with_alpha(col, 30));
        ui.painter().galley(rect.center() - g.size() * 0.5, g, col);
    }
    resp
}

/// Realm color swatch: a small heater shield.
pub fn paint_crest(p: &egui::Painter, c: Pos2, r: f32, col: Color32, rim: Color32) {
    let pts = [(-0.82, -0.92), (0.82, -0.92), (0.82, 0.1), (0.46, 0.66), (0.0, 1.0), (-0.46, 0.66), (-0.82, 0.1)];
    let shape = pts.iter().map(|&(x, y)| c + egui::vec2(x, y) * r).collect();
    p.add(egui::Shape::convex_polygon(shape, col, Stroke::new((r * 0.16).max(1.0), rim)));
}

pub fn crest(ui: &mut Ui, r: f32, col: Color32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(r * 1.9, r * 2.1), Sense::hover());
    paint_crest(ui.painter(), rect.center(), r, col, with_alpha(TEXT_HEAD, 190));
    resp
}

/// Collapsible group header (`caret icon Label  count`). Returns true when clicked.
pub fn group_header(ui: &mut Ui, open: bool, glyph: &str, label: &str, count: &str, col: Color32) -> bool {
    let s = scale_of(ui);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 21.0 * s), Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if resp.hovered() {
            p.rect_filled(rect, 4.0, rgba(255, 244, 220, 12));
        }
        let cy = rect.center().y;
        let caret = if open { icon::CARET_DOWN } else { icon::CARET_RIGHT };
        p.text(Pos2::new(rect.left() + 5.0 * s, cy), Align2::CENTER_CENTER, caret, font_icon(8.5 * s), TEXT_DIM);
        p.text(Pos2::new(rect.left() + 19.0 * s, cy), Align2::CENTER_CENTER, glyph, font_icon(12.0 * s), BRASS);
        p.text(Pos2::new(rect.left() + 30.0 * s, cy), Align2::LEFT_CENTER, label, font_bold(11.5 * s), col);
        p.text(Pos2::new(rect.right() - 3.0, cy), Align2::RIGHT_CENTER, count, font_bold(10.5 * s), TEXT_DIM);
    }
    resp.clicked()
}

pub fn paint_row_bg(p: &egui::Painter, rect: Rect, hot: bool, on: bool) {
    if on {
        p.rect(rect, 4.0, BRASS_WASH, Stroke::new(1.0_f32, BRASS_DIM));
    } else if hot {
        p.rect_filled(rect, 4.0, rgba(255, 244, 220, 14));
    }
}

/// Outliner line: icon, name, state in words, headline figure and an optional
/// strength bar along the foot.
pub struct ListRow<'a> {
    pub glyph: &'a str,
    pub tint: Color32,
    pub name: &'a str,
    pub status: &'a str,
    pub status_col: Color32,
    pub value: &'a str,
    pub bar: Option<(f32, Color32)>,
    pub selected: bool,
}

impl Default for ListRow<'_> {
    fn default() -> Self {
        Self { glyph: "", tint: TEXT_DIM, name: "", status: "", status_col: TEXT_DIM, value: "", bar: None, selected: false }
    }
}

impl ListRow<'_> {
    pub fn show(self, ui: &mut Ui) -> Response {
        let s = scale_of(ui);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 24.0 * s), Sense::click());
        if !ui.is_rect_visible(rect) {
            return resp;
        }
        let p = ui.painter();
        paint_row_bg(p, rect, resp.hovered(), self.selected);
        let cy = rect.center().y;
        let col = if self.selected { TEXT_HEAD } else { TEXT_BODY };
        p.text(Pos2::new(rect.left() + 19.0 * s, cy), Align2::CENTER_CENTER, self.glyph, font_icon(11.0 * s), self.tint);
        let mut right = rect.right() - 6.0;
        if !self.value.is_empty() {
            p.text(Pos2::new(right, cy), Align2::RIGHT_CENTER, self.value, font_bold(11.5 * s), TEXT_HEAD);
            right -= 38.0 * s;
        }
        let st = p.text(Pos2::new(right, cy), Align2::RIGHT_CENTER, self.status, font(10.0 * s), self.status_col);
        let x = rect.left() + 30.0 * s;
        let name = fit_text(ui, self.name, font(11.5 * s), (st.left() - 6.0 - x).max(30.0));
        ui.painter().text(Pos2::new(x, cy), Align2::LEFT_CENTER, name, font(11.5 * s), col);
        if let Some((frac, fill)) = self.bar {
            let r = Rect::from_min_max(Pos2::new(x, rect.bottom() - 2.5), Pos2::new(rect.right() - 6.0, rect.bottom() - 1.0));
            paint_meter(ui.painter(), r, frac, with_alpha(fill, 170));
        }
        resp
    }
}

/// Title row for a modal: icon, display title, hotkey, close button and rule.
/// Returns true when the close button is clicked.
pub fn modal_header(ui: &mut Ui, glyph: &str, title: &str, key: Option<&str>) -> bool {
    let s = scale_of(ui);
    let mut close = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new(glyph).font(font_icon(18.0 * s)).color(BRASS));
        ui.label(RichText::new(title).font(font_display(19.0 * s)).color(TEXT_HEAD));
        if let Some(k) = key {
            keycap(ui, k);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            close = icon_button(ui, icon::X, "Close (Esc)").clicked();
        });
    });
    ui.add_space(5.0);
    rule(ui);
    ui.add_space(6.0);
    close
}

/// Brass hairline that fades out at the right, like a chart's title rule.
pub fn rule(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), Sense::hover());
    let mut mesh = egui::Mesh::default();
    let (a, b) = (BRASS_DIM, Color32::TRANSPARENT);
    for (pos, col) in [(rect.left_top(), a), (rect.right_top(), b), (rect.right_bottom(), b), (rect.left_bottom(), a)] {
        mesh.colored_vertex(pos, col);
    }
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    ui.painter().add(egui::Shape::mesh(mesh));
}

/// Underlined tab strip entry.
pub fn tab(ui: &mut Ui, glyph: &str, label: &str, on: bool) -> bool {
    let s = scale_of(ui);
    let col = if on { TEXT_HEAD } else { TEXT_DIM };
    let g = ui.painter().layout_no_wrap(label.to_owned(), if on { font_bold(12.5 * s) } else { font(12.5 * s) }, col);
    let ic = 14.0 * s;
    let size = egui::vec2(ic + 6.0 + g.size().x + 18.0 * s, g.size().y + 12.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let hot = resp.hovered();
        let p = ui.painter();
        if on || hot {
            let r = egui::Rounding { nw: 5.0, ne: 5.0, sw: 0.0, se: 0.0 };
            p.rect_filled(rect, r, if on { rgba(214, 180, 110, 26) } else { rgba(255, 244, 220, 10) });
        }
        let x = rect.left() + 9.0 * s;
        p.text(Pos2::new(x + ic * 0.5, rect.center().y), Align2::CENTER_CENTER, glyph, font_icon(ic * 0.95), if on { BRASS } else { TEXT_DIM });
        p.galley(Pos2::new(x + ic + 6.0, rect.center().y - g.size().y * 0.5), g, col);
        if on {
            p.rect_filled(Rect::from_min_max(Pos2::new(rect.left(), rect.bottom() - 2.0), rect.max), 0.0, BRASS);
        }
    }
    resp.clicked()
}

// ---- Tables -------------------------------------------------------------------

/// Split a row into columns by relative width.
pub fn columns(rect: Rect, weights: &[f32]) -> Vec<Rect> {
    let total: f32 = weights.iter().sum();
    let mut x = rect.left();
    weights
        .iter()
        .map(|w| {
            let next = x + rect.width() * w / total;
            let r = Rect::from_min_max(Pos2::new(x + 4.0, rect.top()), Pos2::new(next - 4.0, rect.bottom()));
            x = next;
            r
        })
        .collect()
}

pub fn cell_text(ui: &Ui, r: Rect, text: &str, f: FontId, col: Color32, right: bool) {
    let text = fit_text(ui, text, f.clone(), r.width());
    let (pos, align) = if right { (r.right_center(), Align2::RIGHT_CENTER) } else { (r.left_center(), Align2::LEFT_CENTER) };
    ui.painter().text(pos, align, text, f, col);
}

/// Column captions: `(caption, right-aligned, tooltip)`.
pub fn table_head(ui: &mut Ui, weights: &[f32], heads: &[(&str, bool, &str)]) {
    let s = scale_of(ui);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 18.0 * s), Sense::hover());
    for (r, (cap, right, tip)) in columns(rect, weights).into_iter().zip(heads) {
        cell_text(ui, r, cap, font_bold(9.6 * s), BRASS, *right);
        if !tip.is_empty() {
            ui.interact(r, ui.id().with(("head", *cap)), Sense::hover()).on_hover_text(*tip);
        }
    }
    ui.painter().hline(rect.x_range(), rect.bottom(), Stroke::new(1.0_f32, EDGE_DIM));
}

pub fn table_row(ui: &mut Ui, h: f32, idx: usize) -> Rect {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), h), Sense::hover());
    let hot = resp.contains_pointer();
    if hot || idx % 2 == 1 {
        ui.painter().rect_filled(rect, 4.0, rgba(255, 244, 220, if hot { 13 } else { 6 }));
    }
    rect
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digits_are_grouped_in_thousands() {
        assert_eq!(group_digits(0.0), "0");
        assert_eq!(group_digits(999.4), "999");
        assert_eq!(group_digits(1000.0), "1,000");
        assert_eq!(group_digits(1234567.0), "1,234,567");
        assert_eq!(group_digits(-4200.0), "−4,200");
    }

    #[test]
    fn long_names_are_marked_when_cut() {
        assert_eq!(ellipsize("Paris", 8), "Paris");
        assert_eq!(ellipsize("Armée du Rhin", 13), "Armée du Rhin");
        assert_eq!(ellipsize("Armée du Rhin et Moselle", 10), "Armée du…");
    }

    #[test]
    fn badge_text_contrasts_with_realm_color() {
        assert_eq!(text_on(Color32::from_rgb(250, 200, 40)), INK);
        assert_eq!(text_on(Color32::from_rgb(40, 90, 220)), Color32::WHITE);
    }

    /// Clicks the button at `t` seconds and reports whether the act went through.
    fn press(ctx: &egui::Context, t: f64) -> bool {
        let mut acted = false;
        let mut at = Pos2::ZERO;
        for (step, down) in [None, Some(true), Some(false)].into_iter().enumerate() {
            let mut events = vec![egui::Event::PointerMoved(at)];
            if let Some(pressed) = down {
                events.push(egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() });
            }
            let screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::splat(400.0)));
            let input = egui::RawInput { events, screen_rect, time: Some(t + step as f64 * 0.05), ..Default::default() };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let (resp, go) = confirm_button(ui, egui::Id::new("war"), true, icon::SWORD, "Declare war", "Sure?", BAD);
                    at = resp.rect.left_center() + egui::vec2(12.0, 0.0);
                    acted |= go;
                });
            });
        }
        acted
    }

    #[test]
    fn grave_acts_need_a_second_click_soon_after_the_first() {
        let ctx = egui::Context::default();
        install_fonts(&ctx);
        assert!(!press(&ctx, 1.0), "the first click only arms");
        assert!(press(&ctx, 2.0), "the second one acts");
        assert!(!press(&ctx, 3.0), "and disarms again");
        assert!(!press(&ctx, 20.0), "a late click starts over");
        assert!(press(&ctx, 21.0));
    }
}
