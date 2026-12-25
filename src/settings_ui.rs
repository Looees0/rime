//! The Settings window: a floating, draggable glass window styled after macOS
//! System Settings. It lives on the main thread and exists only while open, and
//! it repaints only when something on it changes.

use std::cell::{Cell, RefCell};
use std::mem::{size_of, zeroed};
use std::ptr::null_mut;

use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use crate::config::{self, Config, CORNERS, FRAME_RATES, LIGHTS, MIN_OPACITY, SNOWFALL};
use crate::glass::{self, Backdrop};
use crate::popover::{label_mask, ui_font};
use crate::renderer::{glass_art, hairline, ink_mask, Canvas, Frame, Painter, Rgb, Shape};
use crate::{desktop, run_command, updater, Surface, ID_CLEAR_SNOW};

/// windows-sys files this one under the common controls.
const WM_MOUSELEAVE: u32 = 0x02A3;

const WHITE: Rgb = [255, 255, 255];
const BLACK: Rgb = [0, 0, 0];
/// Accent blue, from the top of a control to its bottom.
const ACCENT: (Rgb, Rgb) = ([30, 136, 255], [10, 132, 255]);

// Logical sizes.
const WIDTH: i32 = 350;
/// Least distance to the top and bottom of the screen.
const MARGIN: i32 = 16;
const PAD: i32 = 12;
/// Distance of text and controls from the edges of their card.
const INSET: i32 = 12;
const TITLE_H: i32 = 34;
/// Space between the title bar and the first section.
const TITLE_GAP: i32 = 8;
const CLOSE: i32 = 24;
const HEADER_H: i32 = 16;
/// Space between a section header and its card.
const HEADER_GAP: i32 = 6;
const ROW_H: i32 = 34;
const GAP: i32 = 8;
const BOTTOM: i32 = 12;
const TOGGLE: (i32, i32) = (38, 21);
const BUTTON: (i32, i32) = (76, 22);
/// Width of one segment of a segmented control, for three and for two.
const SEGMENT_W: (i32, i32) = (66, 70);
const SEGMENT_H: i32 = 24;
const SLIDER: (i32, i32) = (150, 22);
const READOUT_W: i32 = 40;
const KNOB_R: f32 = 7.5;

#[derive(Clone, Copy, PartialEq)]
enum Flag {
    Winter,
    Aurora,
    Frost,
    CursorWind,
    DayNight,
    Stars,
    Shoveler,
    Unlimited,
    Startup,
    AutoUpdate,
}

#[derive(Clone, Copy, PartialEq)]
enum Choice {
    Corner,
    Lights,
    Snowfall,
    FrameRate,
}

impl Choice {
    fn names(self) -> Vec<&'static str> {
        match self {
            Choice::Corner => CORNERS.iter().map(|c| c.1).collect(),
            Choice::Lights => LIGHTS.iter().map(|c| c.1).collect(),
            Choice::Snowfall => SNOWFALL.iter().map(|c| c.1).collect(),
            Choice::FrameRate => vec!["30 FPS", "60 FPS"],
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Control {
    Close,
    Toggle(Flag),
    Segment(Choice, usize),
    Opacity,
    ClearSnow,
}

/// Winter Mode leaves the scene choices visible but faded and dead, and so
/// does the shoveler with the unlimited snow height.
fn disabled(control: Control, config: &Config) -> bool {
    match control {
        Control::Segment(Choice::Corner | Choice::Lights, _) => config.winter_mode,
        Control::Toggle(Flag::Unlimited) => config.shoveler,
        _ => false,
    }
}

#[derive(Clone, Copy)]
enum Row {
    Toggle(Flag),
    Segment(Choice),
    Opacity,
}

const SECTIONS: [(&str, &[(&str, Row)]); 3] = [
    (
        "Appearance",
        &[
            ("Winter Mode", Row::Toggle(Flag::Winter)),
            ("Corner Scene", Row::Segment(Choice::Corner)),
            ("Lights", Row::Segment(Choice::Lights)),
            ("Snowfall", Row::Segment(Choice::Snowfall)),
            ("Opacity", Row::Opacity),
        ],
    ),
    (
        "Atmosphere & Effects",
        &[
            ("Aurora", Row::Toggle(Flag::Aurora)),
            ("Frosted Corners", Row::Toggle(Flag::Frost)),
            ("Cursor Wind", Row::Toggle(Flag::CursorWind)),
            ("Day / Night Glow", Row::Toggle(Flag::DayNight)),
            ("Shooting Stars", Row::Toggle(Flag::Stars)),
            ("Snow Shoveler", Row::Toggle(Flag::Shoveler)),
            ("Unlimited Snow Height", Row::Toggle(Flag::Unlimited)),
        ],
    ),
    (
        "System",
        &[
            ("Frame Rate", Row::Segment(Choice::FrameRate)),
            ("Launch at Startup", Row::Toggle(Flag::Startup)),
            ("Auto-Update", Row::Toggle(Flag::AutoUpdate)),
        ],
    ),
];

/// A piece of static text, rendered once.
struct Label {
    mask: Vec<u8>,
    /// Heavier rendering, shown while a segment is selected.
    selected: Option<Vec<u8>>,
    at: Frame,
    alpha: u8,
    /// Set for the captions of a segmented control.
    segment: Option<Control>,
    /// The control whose disabled state fades this text.
    owner: Option<Control>,
}

struct Art {
    surface: Surface,
    /// Glass, group boxes and dividers.
    base: Vec<u32>,
    labels: Vec<Label>,
    /// Hit areas, which are also where the controls are drawn.
    controls: Vec<(Control, Frame)>,
    /// The part of the window that drags it.
    title: Frame,
    s: f32,
    /// Scale as a DPI value, for fonts.
    dpi: u32,
    /// Where the opacity percentage goes, and its last rendering.
    readout: Frame,
    percent: (u32, Vec<u8>),
}

#[derive(Default)]
struct State {
    /// Null while the window is closed.
    hwnd: Cell<HWND>,
    art: RefCell<Option<Art>>,
    backdrop: Cell<Backdrop>,
    /// The button under the mouse; other controls do not react to hovering.
    hover: Cell<Option<Control>>,
    /// Opacity when the current slider drag began.
    dragging: Cell<Option<u32>>,
    pressed: Cell<Option<Control>>,
    /// What the registry said when last asked.
    startup: Cell<bool>,
}

thread_local! {
    static STATE: State = State::default();
}

/// Opens the window, or brings it forward if it is already open.
pub unsafe fn open() {
    STATE.with(|s| {
        let current = s.hwnd.get();
        if !current.is_null() {
            s.startup.set(config::launches_at_startup());
            glass::request_paint(current);
            SetForegroundWindow(current);
            return;
        }
        let (hwnd, backdrop) = glass::create("RimeSettings", Some(settings_proc));
        if hwnd.is_null() {
            return;
        }
        let area = desktop::primary_area();
        let Some(art) = build(area.dpi, area.h, backdrop) else {
            DestroyWindow(hwnd);
            return;
        };
        let (w, h) = (art.surface.w, art.surface.h);
        SetWindowTextW(hwnd, crate::wide("rime Settings").as_ptr());
        for (kind, metric) in [(ICON_SMALL, SM_CXSMICON), (ICON_BIG, SM_CXICON)] {
            SendMessageW(hwnd, WM_SETICON, kind as WPARAM, crate::app_icon(metric) as LPARAM);
        }
        *s.art.borrow_mut() = Some(art);
        s.hwnd.set(hwnd);
        s.backdrop.set(backdrop);
        s.hover.set(None);
        s.pressed.set(None);
        s.startup.set(config::launches_at_startup());
        // Centred, a little above the middle.
        let x = area.x + (area.w - w) / 2;
        let y = area.y + ((area.h - h) * 2 / 7).max(0);
        SetWindowPos(hwnd, HWND_TOPMOST, x, y, w, h, SWP_NOACTIVATE);
        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);
        SetForegroundWindow(hwnd);
        SetFocus(hwnd);
    });
}

/// Closes the window and frees everything it used.
pub unsafe fn destroy() {
    STATE.with(|s| {
        s.end_drag();
        let hwnd = s.hwnd.replace(null_mut());
        if !hwnd.is_null() {
            // `WM_SETICON` hands back the icon it replaces.
            for kind in [ICON_SMALL, ICON_BIG] {
                DestroyIcon(SendMessageW(hwnd, WM_SETICON, kind as WPARAM, 0) as HICON);
            }
            DestroyWindow(hwnd);
            s.art.borrow_mut().take();
        }
    });
}

/// Lays the window out and renders everything that never changes. It shrinks
/// if needed to fit `room` pixels of screen height, so it never has to scroll.
unsafe fn build(dpi: u32, room: i32, backdrop: Backdrop) -> Option<Art> {
    // The compositor rounds corners by the real scale, not the shrunk one.
    let radius = backdrop.radius(dpi);
    let height: i32 = TITLE_H
        + TITLE_GAP
        + SECTIONS.iter().map(|(_, rows)| HEADER_H + HEADER_GAP + ROW_H * rows.len() as i32).sum::<i32>()
        + GAP * (SECTIONS.len() as i32 - 1)
        + BOTTOM;
    let s = (dpi as f32 / 96.0).min(room as f32 / (height + 2 * MARGIN) as f32);
    let dpi = (s * 96.0) as u32;
    let px = |v: i32| (v as f32 * s).round() as i32;

    let size = (px(WIDTH), px(height));
    let surface = Surface::new(size.0, size.1)?;
    let mut base = glass_art(size, radius, s, backdrop.acrylic);
    let mut boxes = Painter::new(size.0, size.1);

    let title_font = ui_font(13, FW_SEMIBOLD, dpi);
    let header_font = ui_font(12, FW_SEMIBOLD, dpi);
    let row_font = ui_font(13, FW_NORMAL, dpi);
    let segment_font = ui_font(12, FW_NORMAL, dpi);
    let button_font = ui_font(11, FW_NORMAL, dpi);
    let selected_font = ui_font(12, FW_SEMIBOLD, dpi);

    let mut labels = Vec::new();
    let mut label = |text: &str, font: HFONT, at: Frame, align: u32, alpha: u8, segment: Option<Control>, owner| {
        let mask = label_mask(text, font, at.w, at.h, align);
        let selected = segment.map(|_| label_mask(text, selected_font, at.w, at.h, align));
        labels.push(Label { mask, selected, at, alpha, segment, owner });
    };
    let title = Frame { x: 0, y: 0, w: size.0, h: px(TITLE_H) };
    let close_inset = (title.h - px(CLOSE)) / 2;
    let close = Frame { x: size.0 - px(CLOSE) - px(8), y: close_inset, w: px(CLOSE), h: px(CLOSE) };
    let mut controls = vec![(Control::Close, close)];
    label("Overlay Settings", title_font, title, DT_CENTER, 235, None, None);

    let group = Frame { x: px(PAD), y: 0, w: size.0 - 2 * px(PAD), h: 0 };
    let left = group.x + px(INSET);
    let right = group.x + group.w - px(INSET);
    let line = hairline(s);
    let rule = |x: i32, y: i32, w: i32| Shape { x: x as f32, y: y as f32, w: w as f32, h: line, r: 0.0 };
    // Stops short of the rim on both sides.
    boxes.fill(rule(line as i32, title.h, size.0 - 2 * line as i32), WHITE, 20);
    let mut readout = Frame { x: 0, y: 0, w: px(READOUT_W), h: px(ROW_H) };
    // Logical offset from the top of the window.
    let mut y = TITLE_H + TITLE_GAP;
    for (name, rows) in SECTIONS {
        let header = Frame { x: left, y: px(y), w: right - left, h: px(HEADER_H) };
        label(name, header_font, header, DT_LEFT, 178, None, None);
        y += HEADER_H + HEADER_GAP;
        let top = px(y);
        let card = Frame { y: top, h: px(y + ROW_H * rows.len() as i32) - top, ..group }.shape(9.0 * s);
        boxes.fill(card, WHITE, 14);
        boxes.rim(card, line, WHITE, 28, 10);

        for (i, &(text, row)) in rows.iter().enumerate() {
            let row_top = px(y);
            if i > 0 {
                boxes.fill(rule(left, row_top, right - left), WHITE, 18);
            }
            // A control of this size against the right edge `end` of the row.
            let place = |end: i32, w: i32, h: i32| Frame { x: end - w, y: row_top + (px(ROW_H) - h) / 2, w, h };
            let mut owner = None;
            match row {
                Row::Toggle(flag) => {
                    owner = Some(Control::Toggle(flag));
                    let toggle = place(right, px(TOGGLE.0), px(TOGGLE.1));
                    controls.push((Control::Toggle(flag), toggle));
                    if flag == Flag::Shoveler {
                        let button = place(toggle.x - px(12), px(BUTTON.0), px(BUTTON.1));
                        controls.push((Control::ClearSnow, button));
                        label("Clear Snow", button_font, button, DT_CENTER, 225, None, None);
                    }
                }
                Row::Opacity => {
                    readout = Frame { x: right - px(READOUT_W), y: row_top, ..readout };
                    let slider = place(readout.x - px(6), px(SLIDER.0), px(SLIDER.1));
                    controls.push((Control::Opacity, slider));
                }
                Row::Segment(choice) => {
                    let names = choice.names();
                    let n = names.len() as i32;
                    let each = if n == 2 { SEGMENT_W.1 } else { SEGMENT_W.0 };
                    let whole = place(right, px(each * n), px(SEGMENT_H));
                    owner = Some(Control::Segment(choice, 0));
                    for (i, name) in names.into_iter().enumerate() {
                        let from = whole.x + whole.w * i as i32 / n;
                        let to = whole.x + whole.w * (i as i32 + 1) / n;
                        let at = Frame { x: from, w: to - from, ..whole };
                        let id = Control::Segment(choice, i);
                        controls.push((id, at));
                        label(name, segment_font, at, DT_CENTER, 255, Some(id), Some(id));
                    }
                }
            }
            let text_at = Frame { x: left, y: row_top, w: px(150), h: px(ROW_H) };
            label(text, row_font, text_at, DT_LEFT, 230, None, owner);
            y += ROW_H;
        }
        y += GAP;
    }

    for font in [title_font, header_font, row_font, segment_font, button_font, selected_font] {
        DeleteObject(font);
    }
    boxes.onto(&mut Canvas { px: &mut base, w: size.0, h: size.1 });
    Some(Art { surface, base, labels, controls, title, s, dpi, readout, percent: (0, Vec::new()) })
}

/// Whether the control shows as on (toggles) or selected (segments).
fn is_on(control: Control, config: &Config, startup: bool) -> bool {
    match control {
        Control::Close | Control::Opacity | Control::ClearSnow => false,
        Control::Toggle(flag) => match flag {
            Flag::Winter => config.winter_mode,
            Flag::Aurora => config.aurora,
            Flag::Frost => config.frost,
            Flag::CursorWind => config.cursor_wind,
            Flag::DayNight => config.day_night_glow,
            Flag::Stars => config.shooting_stars,
            Flag::Shoveler => config.shoveler,
            Flag::Unlimited => config.unlimited_snow_height,
            Flag::Startup => startup,
            Flag::AutoUpdate => config.auto_update,
        },
        Control::Segment(choice, i) => match choice {
            Choice::Corner => config.corner == CORNERS[i].0,
            Choice::Lights => config.lights == LIGHTS[i].0,
            Choice::Snowfall => config.snowfall == SNOWFALL[i].0,
            Choice::FrameRate => config.fps == FRAME_RATES[i],
        },
    }
}

impl Art {
    unsafe fn draw(&mut self, hover: Option<Control>, startup: bool) {
        let config = config::current();
        let s = self.s;
        let fade = |control: Option<Control>, a: u8| {
            if control.is_some_and(|c| disabled(c, &config)) {
                (a as u32 * 35 / 100) as u8
            } else {
                a
            }
        };
        let mut canvas = self.surface.canvas();
        canvas.px.copy_from_slice(&self.base);

        let mut layer = Painter::new(canvas.w, canvas.h);
        let line = hairline(s);
        for &(id, f) in &self.controls {
            let pill = f.shape(f.h as f32 / 2.0);
            let Shape { x, y, w, h, .. } = pill;
            let on = is_on(id, &config, startup);
            let lit = hover == Some(id);
            let dim = |a| fade(Some(id), a);
            match id {
                Control::Close => {
                    let (cx, cy, r) = (x + w / 2.0, y + h / 2.0, 3.6 * s);
                    let (body, top, bottom, ink) = if lit { (36, 71, 26, 255) } else { (14, 26, 10, 170) };
                    layer.fill(pill, WHITE, body);
                    layer.rim(pill, line, WHITE, top, bottom);
                    layer.line((cx - r, cy - r), (cx + r, cy + r), WHITE, ink, 1.3 * s);
                    layer.line((cx - r, cy + r), (cx + r, cy - r), WHITE, ink, 1.3 * s);
                }
                Control::ClearSnow => {
                    let (body, top, bottom) = if lit { (48, 82, 31) } else { (23, 43, 15) };
                    if lit {
                        layer.fill(pill.inset(-1.5 * s), WHITE, 12);
                    }
                    layer.fill(pill, WHITE, body);
                    layer.rim(pill, line, WHITE, top, bottom);
                }
                Control::Segment(choice, i) => {
                    // The first segment lays the well for all of them.
                    if i == 0 {
                        let well = Shape { w: w * choice.names().len() as f32, r: 7.0 * s, ..pill };
                        layer.fill(well, BLACK, dim(66));
                        // Recessed: the light catches its lower lip.
                        layer.rim(well, line, WHITE, dim(13), dim(26));
                    }
                    if on {
                        let active = Shape { r: 7.0 * s, ..pill }.inset(2.0 * s);
                        // The shadow stays outside, so it cannot dull the glass.
                        layer.rim(active.inset(-line), line, BLACK, 0, dim(90));
                        layer.fill(active, WHITE, dim(48));
                        layer.rim(active, line, WHITE, dim(71), dim(15));
                    }
                }
                Control::Toggle(_) => {
                    if on {
                        layer.shade(pill, (ACCENT.0, dim(255)), (ACCENT.1, dim(255)));
                        let sheen = Shape { h: h * 0.5, ..pill }.inset(line);
                        layer.shade(sheen, (WHITE, dim(46)), (WHITE, 0));
                        layer.rim(pill, line, WHITE, dim(64), dim(13));
                    } else {
                        layer.fill(pill, WHITE, dim(33));
                        layer.rim(pill, line, WHITE, dim(20), dim(36));
                    }
                    let cx = if on { x + w - h / 2.0 } else { x + h / 2.0 };
                    layer.knob(cx, y + h / 2.0, h / 2.0 - 2.5 * s, s, dim);
                }
                Control::Opacity => {
                    let (r, cy, h) = (KNOB_R * s, y + h / 2.0, 4.0 * s);
                    let t = (config.opacity - MIN_OPACITY) as f32 / (100 - MIN_OPACITY) as f32;
                    let cx = x + r + t * (w - 2.0 * r);
                    let track = Shape { x, y: cy - h / 2.0, w, h, r: h / 2.0 };
                    layer.fill(track, BLACK, 77);
                    layer.rim(track, line, WHITE, 15, 38);
                    let filled = Shape { w: cx - x, ..track };
                    for (grow, a) in [(3.0, 18), (2.0, 26), (1.0, 40)] {
                        layer.fill(filled.inset(-grow * s), ACCENT.0, a);
                    }
                    layer.shade(filled, (ACCENT.0, 255), (ACCENT.1, 255));
                    layer.knob(cx, cy, r, s, dim);
                    // A thin dark ring lifts the knob off the bright track.
                    let ring = Shape { x: cx - r, y: cy - r, w: 2.0 * r, h: 2.0 * r, r };
                    layer.rim(ring.inset(-0.5 * s), 0.5 * s, BLACK, 26, 51);
                }
            }
        }
        layer.onto(&mut canvas);

        for l in &self.labels {
            let (mask, alpha) = match (l.segment, &l.selected) {
                (Some(id), Some(heavy)) if is_on(id, &config, startup) => (heavy, l.alpha),
                (Some(_), _) => (&l.mask, 180),
                _ => (&l.mask, l.alpha),
            };
            ink_mask(&mut canvas, mask, l.at.w, l.at.x, l.at.y, WHITE, fade(l.owner, alpha));
        }

        let at = self.readout;
        if self.percent.0 != config.opacity {
            let font = ui_font(12, FW_NORMAL, self.dpi);
            let text = format!("{}%", config.opacity);
            self.percent = (config.opacity, label_mask(&text, font, at.w, at.h, DT_RIGHT));
            DeleteObject(font);
        }
        ink_mask(&mut canvas, &self.percent.1, at.w, at.x, at.y, WHITE, 215);
    }

    /// The enabled control under a point in window coordinates.
    fn control_at(&self, x: i32, y: i32) -> Option<Control> {
        let config = config::current();
        self.controls
            .iter()
            .find(|(id, f)| f.contains(x, y) && !disabled(*id, &config))
            .map(|&(id, _)| id)
    }

    /// The opacity that puts the slider knob under window coordinate `x`.
    fn opacity_at(&self, x: i32) -> Option<u32> {
        let &(_, f) = self.controls.iter().find(|(id, _)| *id == Control::Opacity)?;
        let r = KNOB_R * self.s;
        let t = ((x as f32 - f.x as f32 - r) / (f.w as f32 - 2.0 * r)).clamp(0.0, 1.0);
        Some(MIN_OPACITY + (t * (100 - MIN_OPACITY) as f32).round() as u32)
    }
}

impl State {
    /// Answers `WM_PAINT`, which only arrives after something changed.
    unsafe fn paint(&self, hwnd: HWND) {
        if let Some(art) = self.art.borrow_mut().as_mut() {
            art.draw(self.hover.get(), self.startup.get());
            glass::present(hwnd, &art.surface);
        }
    }

    fn control_at(&self, lp: LPARAM) -> Option<Control> {
        let (x, y) = (lp as i16 as i32, (lp >> 16) as i16 as i32);
        self.art.borrow().as_ref().and_then(|art| art.control_at(x, y))
    }

    /// The title bar, apart from the close button, drags the window.
    unsafe fn hit_test(&self, hwnd: HWND, lp: LPARAM) -> u32 {
        let mut r: RECT = zeroed();
        GetWindowRect(hwnd, &mut r);
        let x = lp as i16 as i32 - r.left;
        let y = (lp >> 16) as i16 as i32 - r.top;
        match self.art.borrow().as_ref() {
            Some(art) => {
                if art.title.contains(x, y) && art.control_at(x, y).is_none() {
                    HTCAPTION
                } else {
                    HTCLIENT
                }
            }
            None => HTCLIENT,
        }
    }

    unsafe fn set_hover(&self, hwnd: HWND, control: Option<Control>) {
        let button = control.filter(|c| matches!(c, Control::Close | Control::ClearSnow));
        if self.hover.replace(button) != button {
            glass::request_paint(hwnd);
        }
    }

    unsafe fn activate(&self, hwnd: HWND, control: Control) {
        match control {
            Control::Close => return destroy(),
            Control::ClearSnow => return run_command(ID_CLEAR_SNOW),
            // The slider acts while it is dragged.
            Control::Opacity => return,
            Control::Toggle(flag) => match flag {
                Flag::Winter => config::update(|c| c.winter_mode = !c.winter_mode),
                Flag::Aurora => config::update(|c| c.aurora = !c.aurora),
                Flag::Frost => config::update(|c| c.frost = !c.frost),
                Flag::CursorWind => config::update(|c| c.cursor_wind = !c.cursor_wind),
                Flag::DayNight => config::update(|c| c.day_night_glow = !c.day_night_glow),
                Flag::Stars => config::update(|c| c.shooting_stars = !c.shooting_stars),
                Flag::Shoveler => config::update(|c| c.shoveler = !c.shoveler),
                Flag::Unlimited => config::update(|c| c.unlimited_snow_height = !c.unlimited_snow_height),
                Flag::Startup => {
                    config::set_launch_at_startup(!self.startup.get());
                    self.startup.set(config::launches_at_startup());
                }
                Flag::AutoUpdate => {
                    config::update(|c| c.auto_update = !c.auto_update);
                    updater::wake();
                }
            },
            Control::Segment(choice, i) => match choice {
                Choice::Corner => config::update(|c| c.corner = CORNERS[i].0),
                Choice::Lights => config::update(|c| c.lights = LIGHTS[i].0),
                Choice::Snowfall => config::update(|c| c.snowfall = SNOWFALL[i].0),
                Choice::FrameRate => config::update(|c| c.fps = FRAME_RATES[i]),
            },
        }
        glass::request_paint(hwnd);
    }

    unsafe fn drag_to(&self, hwnd: HWND, lp: LPARAM) {
        let value = self.art.borrow().as_ref().and_then(|art| art.opacity_at(lp as i16 as i32));
        if let Some(value) = value.filter(|&v| v != config::current().opacity) {
            config::preview(|c| c.opacity = value);
            glass::request_paint(hwnd);
        }
    }

    /// Writes the dragged value once the drag is over.
    fn end_drag(&self) {
        if self.dragging.take().is_some_and(|start| start != config::current().opacity) {
            config::save();
        }
    }

    /// Moved to a monitor with another scale: lay everything out again.
    unsafe fn rescale(&self, hwnd: HWND, dpi: u32, suggested: RECT) {
        let Some(art) = build(dpi, desktop::primary_area().h, self.backdrop.get()) else { return };
        let (w, h) = (art.surface.w, art.surface.h);
        *self.art.borrow_mut() = Some(art);
        SetWindowPos(hwnd, HWND_TOPMOST, suggested.left, suggested.top, w, h, SWP_NOACTIVATE);
        glass::request_paint(hwnd);
    }
}

unsafe extern "system" fn settings_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    STATE.with(|s| {
        // Messages sent during creation and destruction need no handling.
        if s.hwnd.get() != hwnd {
            return glass::default_proc(hwnd, msg, wp, lp);
        }
        match msg {
            WM_PAINT => s.paint(hwnd),
            WM_NCHITTEST => return s.hit_test(hwnd, lp) as LRESULT,
            WM_KEYDOWN if wp as u16 == VK_ESCAPE => destroy(),
            WM_CLOSE => destroy(),
            WM_DPICHANGED => s.rescale(hwnd, wp as u32 & 0xFFFF, *(lp as *const RECT)),
            WM_MOUSEMOVE => {
                let mut track = TRACKMOUSEEVENT {
                    cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
                    dwFlags: TME_LEAVE,
                    hwndTrack: hwnd,
                    dwHoverTime: 0,
                };
                TrackMouseEvent(&mut track);
                s.set_hover(hwnd, s.control_at(lp));
                if s.dragging.get().is_some() {
                    s.drag_to(hwnd, lp);
                }
            }
            WM_MOUSELEAVE => s.set_hover(hwnd, None),
            WM_LBUTTONDOWN => match s.control_at(lp) {
                // Jumps to the click, then follows the mouse.
                Some(Control::Opacity) => {
                    s.dragging.set(Some(config::current().opacity));
                    SetCapture(hwnd);
                    s.drag_to(hwnd, lp);
                }
                control => s.pressed.set(control),
            },
            WM_CAPTURECHANGED => s.end_drag(),
            // A click counts when it ends on the control it started on.
            WM_LBUTTONUP => {
                if s.dragging.get().is_some() {
                    ReleaseCapture(); // ends the drag
                }
                if let Some(control) = s.pressed.take() {
                    if s.control_at(lp) == Some(control) {
                        s.activate(hwnd, control);
                    }
                }
            }
            _ => return glass::default_proc(hwnd, msg, wp, lp),
        }
        0
    })
}
