//! Everything that ties the overlay to the desktop: finding the wallpaper
//! layer, creating the window on it and telling when the desktop is covered.

use std::cell::Cell;
use std::mem::{size_of, zeroed};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows_sys::core::{w, PCWSTR};
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Graphics::Dwm::*;
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::UI::Accessibility::*;
use windows_sys::Win32::UI::HiDpi::*;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use crate::create_window;

/// Undocumented Progman message: split the wallpaper off into a `WorkerW`.
const WM_SPAWN_WORKER: u32 = 0x052C;

thread_local! {
    /// Z-order slot this thread's pinned window is locked to.
    static PINNED_AFTER: Cell<HWND> = const { Cell::new(HWND_BOTTOM) };
}
/// Set by the WinEvent hook: the window layout may have changed.
pub static LAYOUT_CHANGED: AtomicBool = AtomicBool::new(true);

// ---------------------------------------------------------------- geometry

#[derive(Clone, Copy, PartialEq)]
pub struct Area {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub dpi: u32,
}

/// Work area (screen minus taskbar) and DPI of the primary monitor.
pub unsafe fn primary_area() -> Area {
    let mut r: RECT = zeroed();
    SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut r as *mut RECT).cast(), 0);
    let monitor = MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY);
    let (mut dpi, mut dpi_y) = (96, 96);
    GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &mut dpi, &mut dpi_y);
    Area {
        x: r.left,
        y: r.top,
        w: (r.right - r.left).max(1),
        h: (r.bottom - r.top).max(1),
        dpi,
    }
}

// ---------------------------------------------------------------- anchoring

pub struct Overlay {
    pub hwnd: HWND,
    /// The wallpaper `WorkerW` hosting the window, or null when it is an
    /// un-parented window pinned directly above the desktop.
    host: HWND,
}

unsafe fn find_child(parent: HWND, after: HWND, class: PCWSTR) -> HWND {
    FindWindowExW(parent, after, class, null())
}

unsafe fn has_icons(hwnd: HWND) -> bool {
    !find_child(hwnd, null_mut(), w!("SHELLDLL_DefView")).is_null()
}

/// The top-level window that owns the desktop icons: `Progman`, or on classic
/// layouts with a split wallpaper a top-level `WorkerW`.
unsafe fn icon_host() -> HWND {
    let progman = FindWindowW(w!("Progman"), null());
    if !progman.is_null() && has_icons(progman) {
        return progman;
    }
    let mut worker = null_mut();
    loop {
        worker = find_child(null_mut(), worker, w!("WorkerW"));
        if worker.is_null() {
            return progman;
        }
        if has_icons(worker) {
            return worker;
        }
    }
}

/// The wallpaper `WorkerW` if it can host a layered window, else null.
unsafe fn wallpaper_worker() -> HWND {
    let progman = FindWindowW(w!("Progman"), null());
    if progman.is_null() {
        return null_mut();
    }
    let mut result = 0;
    SendMessageTimeoutW(progman, WM_SPAWN_WORKER, 0xD, 1, SMTO_ABORTIFHUNG, 1000, &mut result);

    // Windows 11 24H2 and later: `WorkerW` is a child of a `Progman` that has
    // no redirection surface. Windows accepts UpdateLayeredWindow on children
    // there but never shows them (verified on build 26300).
    if !find_child(progman, null_mut(), w!("WorkerW")).is_null() {
        return null_mut();
    }
    // Classic layout: the top-level sibling right after the icon host.
    let icons = icon_host();
    if icons == progman {
        null_mut()
    } else {
        find_child(null_mut(), icons, w!("WorkerW"))
    }
}

/// Creates a layered window that is owned by the desktop and pinned directly
/// above it, below every app. Null while there is no desktop.
pub unsafe fn create_pinned(class: &str, proc: WNDPROC, ex_style: u32) -> HWND {
    if GetShellWindow().is_null() {
        return null_mut();
    }
    let ex = ex_style | WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
    create_window(class, proc, ex, WS_POPUP, icon_host())
}

/// True when `hwnd` is directly above `base`. Hidden helper windows in between
/// do not matter.
pub unsafe fn sits_on(hwnd: HWND, base: HWND) -> bool {
    let mut above = GetWindow(base, GW_HWNDPREV);
    while !above.is_null() && above != hwnd && IsWindowVisible(above) == 0 {
        above = GetWindow(above, GW_HWNDPREV);
    }
    above == hwnd
}

/// Moves a pinned window of the calling thread directly above `base`.
pub unsafe fn settle(hwnd: HWND, base: HWND) {
    if base.is_null() || sits_on(hwnd, base) {
        return;
    }
    let slot = GetWindow(base, GW_HWNDPREV);
    PINNED_AFTER.set(slot);
    // The desktop owns several pinned windows; move only this one.
    let flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER;
    SetWindowPos(hwnd, slot, 0, 0, 0, 0, flags);
    PINNED_AFTER.set(HWND_BOTTOM);
}

/// The window the quick menu handle has to sit on: the overlay, or the desktop
/// itself while there is no pinned overlay.
pub unsafe fn handle_base(overlay: Option<&Overlay>) -> HWND {
    match overlay {
        Some(overlay) if overlay.host.is_null() => overlay.hwnd,
        _ => icon_host(),
    }
}

impl Overlay {
    /// Creates the window on the desktop layer, or returns `None` while there
    /// is no desktop (Explorer is restarting).
    pub unsafe fn create(area: Area) -> Option<Overlay> {
        if GetShellWindow().is_null() {
            return None;
        }
        let ex = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE;
        let mut host = wallpaper_worker();
        let mut hwnd = null_mut();
        if !host.is_null() {
            hwnd = create_window("XmasOverlay", Some(hosted_proc), ex, WS_CHILD, host);
        }
        if hwnd.is_null() {
            host = null_mut();
            hwnd = create_pinned("XmasOverlayPinned", Some(pinned_proc), WS_EX_TRANSPARENT);
        }
        if hwnd.is_null() {
            return None;
        }
        let overlay = Overlay { hwnd, host };
        overlay.place(area);
        Some(overlay)
    }

    pub unsafe fn alive(&self) -> bool {
        IsWindow(self.hwnd) != 0
    }

    /// Positions the window over the work area.
    pub unsafe fn place(&self, area: Area) {
        let mut at = POINT { x: area.x, y: area.y };
        if !self.host.is_null() {
            ScreenToClient(self.host, &mut at);
        }
        SetWindowPos(self.hwnd, HWND_BOTTOM, at.x, at.y, area.w, area.h, SWP_NOACTIVATE);
    }

    /// Win+D raises the desktop above every window, a pinned overlay included.
    /// Follow it to the slot directly above the desktop, and back down again.
    pub unsafe fn follow_desktop(&self) {
        if self.host.is_null() {
            settle(self.hwnd, icon_host());
        }
    }

    pub unsafe fn destroy(self) {
        ShowWindow(self.hwnd, SW_HIDE);
        DestroyWindow(self.hwnd);
        if !self.host.is_null() {
            let flags = RDW_INVALIDATE | RDW_ERASE | RDW_ALLCHILDREN;
            RedrawWindow(self.host, null(), null_mut(), flags);
        }
    }
}

unsafe extern "system" fn hosted_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    DefWindowProcW(hwnd, msg, wp, lp)
}

/// Refuses every Z-order change except the ones `settle` makes.
pub unsafe extern "system" fn pinned_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if msg == WM_WINDOWPOSCHANGING {
        let pos = &mut *(lp as *mut WINDOWPOS);
        pos.hwndInsertAfter = PINNED_AFTER.get();
        pos.flags &= !SWP_NOZORDER;
        return 0;
    }
    DefWindowProcW(hwnd, msg, wp, lp)
}

// ---------------------------------------------------------------- smart pause

struct Search {
    area: Area,
    found: HWND,
}

/// An app window (maximized or fullscreen) that hides the whole overlay, or
/// null.
pub unsafe fn covering_window(area: Area) -> HWND {
    let mut search = Search { area, found: null_mut() };
    EnumWindows(Some(check_window), &mut search as *mut Search as LPARAM);
    search.found
}

unsafe extern "system" fn check_window(hwnd: HWND, lp: LPARAM) -> BOOL {
    let search = &mut *(lp as *mut Search);
    if !covers(hwnd, search.area) {
        return 1;
    }
    search.found = hwnd;
    0
}

/// True when `hwnd` is an app window that hides all of `a`.
pub unsafe fn covers(hwnd: HWND, a: Area) -> bool {
    let mut r: RECT = zeroed();
    IsWindowVisible(hwnd) != 0
        && IsIconic(hwnd) == 0
        && GetWindowRect(hwnd, &mut r) != 0
        && r.left <= a.x
        && r.top <= a.y
        && r.right >= a.x + a.w
        && r.bottom >= a.y + a.h
        && !see_through(hwnd)
        && !is_shell(hwnd)
}

/// Cloaked windows (other virtual desktops, suspended apps) and screen-sized
/// click-through or per-pixel-alpha overlays do not hide the desktop.
unsafe fn see_through(hwnd: HWND) -> bool {
    let mut cloaked = 0u32;
    let out = (&mut cloaked as *mut u32).cast();
    DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED as u32, out, size_of::<u32>() as u32);
    let ex = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
    if cloaked != 0 || ex & WS_EX_TRANSPARENT != 0 {
        return true;
    }
    if ex & WS_EX_LAYERED == 0 {
        return false;
    }
    let (mut key, mut alpha, mut flags) = (0, 255, 0);
    let plain = GetLayeredWindowAttributes(hwnd, &mut key, &mut alpha, &mut flags) != 0;
    !plain || flags & LWA_COLORKEY != 0 || (flags & LWA_ALPHA != 0 && alpha < 255)
}

unsafe fn is_shell(hwnd: HWND) -> bool {
    let mut name = [0u16; 64];
    let len = GetClassNameW(hwnd, name.as_mut_ptr(), name.len() as i32).max(0) as usize;
    let name = String::from_utf16_lossy(&name[..len]);
    // Desktop, Start/search, Alt-Tab and Task View are full-size but not apps.
    ["Progman", "WorkerW", "Windows.UI.Core.CoreWindow"].contains(&name.as_str())
        || name.starts_with("XamlExplorerHostIslandWindow")
}

/// Wakes the render thread as soon as a window is activated, minimized,
/// restored or closed. Must be called on a thread that pumps messages.
pub unsafe fn watch_layout() -> [HWINEVENTHOOK; 2] {
    let hook = |from, to| {
        let flags = WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS;
        SetWinEventHook(from, to, null_mut(), Some(layout_event), 0, 0, flags)
    };
    [
        hook(EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND),
        hook(EVENT_SYSTEM_MOVESIZEEND, EVENT_SYSTEM_MINIMIZEEND),
    ]
}

unsafe extern "system" fn layout_event(_: HWINEVENTHOOK, _: u32, _: HWND, _: i32, _: i32, _: u32, _: u32) {
    LAYOUT_CHANGED.store(true, Relaxed);
}
