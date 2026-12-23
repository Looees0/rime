//! The popover under the quick menu pill: a glass window drawn by
//! `renderer.rs`. It exists only while open, lives on the main thread and is
//! dismissed by losing activation, so it needs no mouse hooks.

use std::cell::{Cell, RefCell};
use std::mem::{size_of, zeroed};
use std::ptr::null_mut;
use std::sync::atomic::Ordering::Relaxed;

use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use crate::renderer::{MenuArt, MenuLayout, MENU_ROWS};
use crate::{config, glass, quick_menu, run_command, wide, Surface};
use crate::{ID_CLEAR_SNOW, ID_EXIT, ID_PAUSE, ID_SANTA, ID_SETTINGS, ID_SHOVELER, PAUSED};

/// Posted by `close`: removes the popover once the current message is done,
/// because a window must not be destroyed in the middle of losing activation.
const WM_FINISH: u32 = WM_APP;
/// windows-sys files this one under the common controls.
const WM_MOUSELEAVE: u32 = 0x02A3;
const COMMANDS: [usize; MENU_ROWS] = [ID_SANTA, ID_SHOVELER, ID_CLEAR_SNOW, ID_PAUSE, ID_SETTINGS, ID_EXIT];

struct Art {
    surface: Surface,
    menu: MenuArt,
    /// Coverage mask of each label.
    labels: [Vec<u8>; MENU_ROWS],
    paused: bool,
    /// Rows that are dimmed and dead: Winter Mode hides Santa, and the
    /// shoveler can be switched off.
    dimmed: [bool; MENU_ROWS],
}

#[derive(Default)]
struct State {
    /// Null while there is no popover.
    hwnd: Cell<HWND>,
    art: RefCell<Option<Art>>,
    hover: Cell<Option<usize>>,
    closing: Cell<bool>,
    /// Exit was chosen; quit once the popover is gone.
    quit: Cell<bool>,
}

thread_local! {
    static STATE: State = State::default();
}

/// True while the popover is up and not yet on its way out.
pub fn is_open() -> bool {
    STATE.with(|s| !s.hwnd.get().is_null() && !s.closing.get())
}

/// Shows the popover centred on `centre`, starting at `top`.
/// Main thread only.
pub unsafe fn open(centre: i32, top: i32, dpi: u32) {
    if STATE.with(|s| s.quit.get()) {
        return; // Exit was already chosen
    }
    destroy(); // one may still be on its way out
    let layout = MenuLayout::new(dpi as f32 / 96.0);
    let (w, h) = layout.size;
    let paused = PAUSED.load(Relaxed);
    let config = config::current();
    let dimmed = COMMANDS.map(|id| (id == ID_SANTA && config.winter_mode) || (id == ID_SHOVELER && !config.shoveler));
    let names = ["Trigger Santa", "Send Shoveler", "Clear Snow", if paused { "Resume" } else { "Pause" }, "Settings...", "Exit"];
    let font = ui_font(13, FW_NORMAL, dpi);
    let labels = names.map(|name| label_mask(name, font, layout.label_w, layout.rows[0].h, DT_LEFT));
    DeleteObject(font);

    let Some(surface) = Surface::new(w, h) else {
        quick_menu::menu_closed();
        return;
    };
    let (hwnd, backdrop) = glass::create("RimePopover", Some(popover_proc));
    if hwnd.is_null() {
        quick_menu::menu_closed();
        return;
    }
    STATE.with(|s| {
        let menu = MenuArt::new(layout, backdrop.radius(dpi), backdrop.acrylic);
        *s.art.borrow_mut() = Some(Art { surface, menu, labels, paused, dimmed });
        s.hwnd.set(hwnd);
        s.hover.set(None);
        s.closing.set(false);
        SetWindowPos(hwnd, HWND_TOPMOST, centre - w / 2, top, w, h, SWP_NOACTIVATE);
        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);
        // Losing the foreground again is what closes the popover.
        SetForegroundWindow(hwnd);
        SetFocus(hwnd);
    });
}

/// Dismisses the popover.
pub unsafe fn close() {
    STATE.with(|s| {
        let hwnd = s.hwnd.get();
        if hwnd.is_null() || s.closing.replace(true) {
            return;
        }
        quick_menu::menu_dismissed();
        PostMessageW(hwnd, WM_FINISH, 0, 0);
    });
}

/// Removes the popover at once.
pub unsafe fn destroy() {
    STATE.with(|s| {
        let hwnd = s.hwnd.replace(null_mut());
        if !hwnd.is_null() {
            // Destroying deactivates the window, which must not close it again.
            s.closing.set(true);
            DestroyWindow(hwnd);
            s.art.borrow_mut().take();
        }
    });
}

/// Text is rasterised this many times larger than shown, then averaged down.
const SUPERSAMPLE: i32 = 2;

/// `Segoe UI Variable` where Windows has it, `Segoe UI` otherwise. `size` is in
/// logical pixels. The font is `SUPERSAMPLE` times that, for `label_mask` only.
pub unsafe fn ui_font(size: i32, weight: u32, dpi: u32) -> HFONT {
    let height = -((size * dpi as i32 + 48) / 96) * SUPERSAMPLE;
    let create = |face: &str| {
        CreateFontW(
            height,
            0,
            0,
            0,
            weight as i32,
            0,
            0,
            0,
            DEFAULT_CHARSET as u32,
            OUT_TT_PRECIS as u32,
            CLIP_DEFAULT_PRECIS as u32,
            // Grey anti-aliasing: ClearType fringes cannot become alpha.
            ANTIALIASED_QUALITY as u32,
            DEFAULT_PITCH as u32,
            wide(face).as_ptr(),
        )
    };
    // Heavier weights have faces of their own. Asking the regular face for them
    // can make GDI embolden it by smearing, which clogs small letters.
    let wanted: &[&str] = if weight >= FW_SEMIBOLD {
        &["Segoe UI Variable Text Semibold", "Segoe UI Semibold"]
    } else {
        &["Segoe UI Variable Text"]
    };
    for &name in wanted {
        let font = create(name);
        // The font mapper silently substitutes missing faces, so ask what it chose.
        let dc = CreateCompatibleDC(null_mut());
        let old = SelectObject(dc, font);
        let mut face = [0u16; 64];
        GetTextFaceW(dc, face.len() as i32, face.as_mut_ptr());
        SelectObject(dc, old);
        DeleteDC(dc);
        if String::from_utf16_lossy(&face).trim_end_matches('\0') == name {
            return font;
        }
        DeleteObject(font);
    }
    create("Segoe UI")
}

/// The glyph coverage of one line of text, `w` by `h`, centred vertically.
/// `align` is `DT_LEFT`, `DT_CENTER` or `DT_RIGHT`; `font` comes from `ui_font`.
pub unsafe fn label_mask(text: &str, font: HFONT, w: i32, h: i32, align: u32) -> Vec<u8> {
    let (big_w, big_h) = (w * SUPERSAMPLE, h * SUPERSAMPLE);
    // White text on black: brightness is coverage.
    let Some(mut surface) = Surface::new(big_w, big_h) else {
        return Vec::new();
    };
    let old = SelectObject(surface.dc, font);
    SetBkMode(surface.dc, TRANSPARENT as i32);
    SetTextColor(surface.dc, 0x00FF_FFFF);

    let text = wide(text);
    let len = text.len() as i32 - 1; // without the terminator
    let mut extent: SIZE = zeroed();
    GetTextExtentPoint32W(surface.dc, text.as_ptr(), len, &mut extent);
    let mut metrics: TEXTMETRICW = zeroed();
    GetTextMetricsW(surface.dc, &mut metrics);
    let x = match align {
        DT_CENTER => (big_w - extent.cx) / 2,
        DT_RIGHT => big_w - extent.cx,
        _ => 0,
    };
    // The origin and the baseline go on whole output pixels, so that stems and
    // baselines are not split between two of them.
    let snap = |v: i32| v - v.rem_euclid(SUPERSAMPLE);
    let y = snap((big_h - metrics.tmHeight) / 2 + metrics.tmAscent) - metrics.tmAscent;
    TextOutW(surface.dc, snap(x), y, text.as_ptr(), len);
    GdiFlush();
    SelectObject(surface.dc, old);

    let px = surface.canvas().px;
    let (n, stride) = (SUPERSAMPLE as usize, big_w as usize);
    (0..(w * h) as usize)
        .map(|i| {
            let corner = i / w as usize * n * stride + i % w as usize * n;
            let sum: u32 = (0..n * n).map(|k| (px[corner + k / n * stride + k % n] >> 8) & 0xFF).sum();
            let a = sum / (n * n) as u32;
            // A light gamma lift, or thin white strokes look worn on dark glass.
            (a + a * (255 - a) / 1020) as u8
        })
        .collect()
}

impl State {
    /// Answers `WM_PAINT`.
    unsafe fn paint(&self, hwnd: HWND) {
        if let Some(art) = self.art.borrow_mut().as_mut() {
            art.menu.draw(&mut art.surface.canvas(), self.hover.get(), art.paused, art.dimmed, &art.labels);
            glass::present(hwnd, &art.surface);
        }
    }

    unsafe fn finish(&self) {
        destroy();
        if self.quit.get() {
            PostQuitMessage(0);
        } else {
            quick_menu::menu_closed();
        }
    }

    unsafe fn set_hover(&self, hwnd: HWND, row: Option<usize>) {
        if self.hover.replace(row) != row {
            glass::request_paint(hwnd);
        }
    }

    /// The enabled row under a mouse message.
    fn locate(&self, lp: LPARAM) -> Option<usize> {
        let (x, y) = (lp as i16 as i32, (lp >> 16) as i16 as i32);
        let art = self.art.borrow();
        let art = art.as_ref()?;
        art.menu.layout.row_at(x, y).filter(|&row| !art.dimmed[row])
    }

    unsafe fn choose(&self, row: usize) {
        let command = COMMANDS[row];
        if command == ID_EXIT {
            self.quit.set(true);
            close();
        } else {
            // Start closing first: the settings window takes the focus.
            close();
            run_command(command);
        }
    }
}

unsafe extern "system" fn popover_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    STATE.with(|s| {
        // Messages sent during creation and destruction need no handling.
        if s.hwnd.get() != hwnd {
            return glass::default_proc(hwnd, msg, wp, lp);
        }
        match msg {
            WM_PAINT => s.paint(hwnd),
            WM_FINISH => s.finish(),
            WM_CLOSE => close(),
            WM_ACTIVATE if wp as u32 & 0xFFFF == WA_INACTIVE => close(),
            WM_KEYDOWN if wp as u16 == VK_ESCAPE => close(),
            WM_MOUSEMOVE if !s.closing.get() => {
                let mut track = TRACKMOUSEEVENT {
                    cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
                    dwFlags: TME_LEAVE,
                    hwndTrack: hwnd,
                    dwHoverTime: 0,
                };
                TrackMouseEvent(&mut track);
                s.set_hover(hwnd, s.locate(lp));
            }
            WM_MOUSELEAVE if !s.closing.get() => s.set_hover(hwnd, None),
            WM_LBUTTONUP if !s.closing.get() => {
                if let Some(row) = s.locate(lp) {
                    s.choose(row);
                }
            }
            _ => return glass::default_proc(hwnd, msg, wp, lp),
        }
        0
    })
}
