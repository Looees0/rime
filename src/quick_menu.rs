//! The quick menu handle: a tiny clickable window at the top centre of the
//! desktop that opens the popover. It lives on the main thread, so it never
//! stalls a frame, and only runs when a message arrives. The fade timer exists
//! just while fading.

use std::cell::{Cell, RefCell};
use std::mem::{size_of, zeroed};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};

use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Graphics::Gdi::EqualRect;
use windows_sys::Win32::System::SystemInformation::GetTickCount;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use crate::desktop::{self, Area};
use crate::renderer::Handle;
use crate::{popover, Surface};

/// Logical size of the hitbox, somewhat larger than the pill it shows.
const SIZE: (i32, i32) = (84, 24);
const FADE_TIMER: usize = 1;
const FADE_TICK_MS: u32 = 15;
/// Opacity change per tick; a full fade takes about 150 ms.
const FADE_STEP: i32 = 26;
/// windows-sys files this one under the common controls.
const WM_MOUSELEAVE: u32 = 0x02A3;

/// The hitbox, for the render thread's position check.
static HITBOX: AtomicIsize = AtomicIsize::new(0);

#[derive(Default)]
struct State {
    art: RefCell<Option<(Surface, Handle)>>,
    hover: Cell<bool>,
    pressed: Cell<bool>,
    menu_open: Cell<bool>,
    menu_closed_at: Cell<u32>,
    /// Current opacity of the pill, 0..=255.
    shade: Cell<i32>,
}

thread_local! {
    static STATE: State = State::default();
}

fn bounds(area: Area) -> RECT {
    let px = |logical: i32| (logical * area.dpi as i32 + 95) / 96;
    let (w, h) = (px(SIZE.0), px(SIZE.1));
    let left = area.x + (area.w - w) / 2;
    RECT { left, top: area.y, right: left + w, bottom: area.y + h }
}

unsafe fn fits(hwnd: HWND, want: RECT) -> bool {
    let mut r: RECT = zeroed();
    GetWindowRect(hwnd, &mut r) != 0 && EqualRect(&r, &want) != 0
}

/// True while the hitbox exists, has the right bounds and sits on `base`.
/// Callable from any thread.
pub unsafe fn in_place(area: Area, base: HWND) -> bool {
    let hwnd = HITBOX.load(Relaxed) as HWND;
    fits(hwnd, bounds(area)) && desktop::sits_on(hwnd, base)
}

/// (Re)creates, resizes and restacks the hitbox as needed. Main thread only.
pub unsafe fn anchor(base: HWND) {
    let area = desktop::primary_area();
    let r = bounds(area);
    let (w, h) = (r.right - r.left, r.bottom - r.top);

    let mut hwnd = HITBOX.load(Relaxed) as HWND;
    let created = IsWindow(hwnd) == 0;
    if created {
        // Missing at first, and again after an Explorer restart.
        hwnd = desktop::create_pinned("XmasOverlayHandle", Some(handle_proc), 0);
        HITBOX.store(hwnd as isize, Relaxed);
        if hwnd.is_null() {
            return;
        }
    }
    STATE.with(|s| {
        if created {
            s.hover.set(false);
            s.pressed.set(false);
            s.shade.set(0);
        }
        if !fits(hwnd, r) {
            let scale = area.dpi as f32 / 96.0;
            *s.art.borrow_mut() = Surface::new(w, h).map(|surface| (surface, Handle::new(w, h, scale)));
            SetWindowPos(hwnd, HWND_BOTTOM, r.left, r.top, w, h, SWP_NOACTIVATE | SWP_NOOWNERZORDER);
            s.paint(hwnd);
        }
    });
    if created {
        ShowWindow(hwnd, SW_SHOWNOACTIVATE);
    }
    desktop::settle(hwnd, base);
}

/// The popover has gone. Main thread only.
pub unsafe fn menu_closed() {
    let hwnd = HITBOX.load(Relaxed) as HWND;
    STATE.with(|s| {
        s.menu_open.set(false);
        // The popover covered the pill, so find out again where the mouse is.
        if IsWindow(hwnd) != 0 {
            s.enter(hwnd);
        }
    });
}

/// The popover started closing; a press older than this caused it.
pub fn menu_dismissed() {
    STATE.with(|s| s.menu_closed_at.set(unsafe { GetTickCount() }));
}

pub unsafe fn destroy() {
    popover::destroy();
    DestroyWindow(HITBOX.swap(0, Relaxed) as HWND);
}

impl State {
    unsafe fn paint(&self, hwnd: HWND) {
        if let Some((surface, handle)) = self.art.borrow_mut().as_mut() {
            handle.draw(&mut surface.canvas(), self.shade.get() as u32);
            surface.present(hwnd);
        }
    }

    /// The pill stays lit under the mouse and for as long as its menu is open.
    fn target(&self) -> i32 {
        if self.hover.get() || self.menu_open.get() {
            255
        } else {
            0
        }
    }

    /// Starts the fade timer if the pill is not at its target opacity.
    unsafe fn fade(&self, hwnd: HWND) {
        if self.shade.get() != self.target() {
            SetTimer(hwnd, FADE_TIMER, FADE_TICK_MS, None);
        }
    }

    unsafe fn fade_step(&self, hwnd: HWND) {
        let (shade, target) = (self.shade.get(), self.target());
        let shade = shade + (target - shade).clamp(-FADE_STEP, FADE_STEP);
        self.shade.set(shade);
        if shade == target {
            KillTimer(hwnd, FADE_TIMER);
        }
        self.paint(hwnd);
    }

    /// Lights the pill until `WM_MOUSELEAVE`, which Windows also sends at once
    /// if the mouse is already elsewhere.
    unsafe fn enter(&self, hwnd: HWND) {
        self.hover.set(true);
        let mut track = TRACKMOUSEEVENT {
            cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
            dwFlags: TME_LEAVE,
            hwndTrack: hwnd,
            dwHoverTime: 0,
        };
        TrackMouseEvent(&mut track);
        self.fade(hwnd);
    }

    unsafe fn open_menu(&self, hwnd: HWND) {
        let mut r: RECT = zeroed();
        GetWindowRect(hwnd, &mut r);
        self.menu_open.set(true);
        self.fade(hwnd);
        // The hitbox ends 6 px below the pill, where the popover starts.
        popover::open((r.left + r.right) / 2, r.bottom, desktop::primary_area().dpi);
    }
}

unsafe extern "system" fn handle_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    STATE.with(|s| {
        match msg {
            WM_MOUSEMOVE if !s.hover.get() => s.enter(hwnd),
            WM_MOUSELEAVE => {
                s.hover.set(false);
                s.pressed.set(false);
                s.fade(hwnd);
            }
            WM_TIMER if wp == FADE_TIMER => s.fade_step(hwnd),
            WM_LBUTTONDOWN => {
                if popover::is_open() {
                    popover::close();
                    s.pressed.set(false);
                } else {
                    // A click that already dismissed the popover must not
                    // open it again.
                    let since_press = s.menu_closed_at.get().wrapping_sub(GetMessageTime() as u32);
                    s.pressed.set(since_press > 1000);
                }
            }
            WM_LBUTTONUP => {
                if s.pressed.replace(false) {
                    s.open_menu(hwnd);
                }
            }
            WM_MOUSEACTIVATE => return MA_NOACTIVATE as LRESULT,
            WM_SETCURSOR => {
                SetCursor(LoadCursorW(null_mut(), IDC_HAND));
                return 1;
            }
            _ => return desktop::pinned_proc(hwnd, msg, wp, lp),
        }
        0
    })
}
