//! Windows of real glass: borderless popups whose translucent pixels show the
//! compositor's hardware Acrylic blur. The rounded corners and the shadow come
//! from the compositor as well, so nothing here costs any CPU while idle.
//!
//! The system backdrop does not work with layered windows, so these paint
//! through `WM_PAINT` instead of `UpdateLayeredWindow`.

use std::mem::{size_of, zeroed};
use std::ptr::null_mut;

use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Graphics::Dwm::*;
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::UI::Controls::MARGINS;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use crate::{create_window, Surface};

/// Logical radius of the corners Windows 11 cuts.
const CORNER: f32 = 8.0;

/// What the compositor agreed to do for a window.
#[derive(Clone, Copy, Default)]
pub struct Backdrop {
    /// Blurs what is behind the window; without it the surface must be nearly
    /// opaque to stay readable.
    pub acrylic: bool,
    rounded: bool,
}

impl Backdrop {
    /// Radius of the window corners in device pixels.
    pub fn radius(&self, dpi: u32) -> f32 {
        if self.rounded {
            CORNER * dpi as f32 / 96.0
        } else {
            0.0
        }
    }
}

/// False when this version of Windows does not know the attribute.
unsafe fn set(hwnd: HWND, attribute: DWMWINDOWATTRIBUTE, value: u32) -> bool {
    let data = (&value as *const u32).cast();
    DwmSetWindowAttribute(hwnd, attribute as u32, data, size_of::<u32>() as u32) >= 0
}

/// Creates a hidden, zero-sized glass window; null on failure.
pub unsafe fn create(class: &str, proc: WNDPROC) -> (HWND, Backdrop) {
    let ex = WS_EX_TOOLWINDOW | WS_EX_TOPMOST;
    let hwnd = create_window(class, proc, ex, WS_POPUP, null_mut());
    if hwnd.is_null() {
        return (hwnd, Backdrop::default());
    }
    // Popups have no frame of their own, so ask for one to extend.
    set(hwnd, DWMWA_NCRENDERING_POLICY, DWMNCRP_ENABLED as u32);
    let everywhere = MARGINS { cxLeftWidth: -1, cxRightWidth: -1, cyTopHeight: -1, cyBottomHeight: -1 };
    let extended = DwmExtendFrameIntoClientArea(hwnd, &everywhere) >= 0;
    set(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, 1);
    let rounded = set(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND as u32);
    // The system's own outline would cover the specular rim.
    set(hwnd, DWMWA_BORDER_COLOR, DWMWA_COLOR_NONE);
    let acrylic = set(hwnd, DWMWA_SYSTEMBACKDROP_TYPE, DWMSBT_TRANSIENTWINDOW as u32);
    (hwnd, Backdrop { acrylic: acrylic && extended, rounded })
}

/// Asks for one `WM_PAINT`; several requests in a row share it.
pub unsafe fn request_paint(hwnd: HWND) {
    InvalidateRect(hwnd, null_mut(), 0);
}

/// Answers `WM_PAINT`. A plain copy keeps the alpha channel, which is what the
/// compositor blends over the blur.
pub unsafe fn present(hwnd: HWND, surface: &Surface) {
    let mut paint: PAINTSTRUCT = zeroed();
    let dc = BeginPaint(hwnd, &mut paint);
    if !dc.is_null() {
        BitBlt(dc, 0, 0, surface.w, surface.h, surface.dc, 0, 0, SRCCOPY);
        // The copy must be done before the pixels are next written to.
        GdiFlush();
    }
    EndPaint(hwnd, &paint);
}

/// Default handling for the messages of a glass window.
pub unsafe fn default_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    match msg {
        WM_ERASEBKGND => 1,
        // Acrylic turns into a flat colour on inactive windows, so the frame
        // always counts as active. -1: there is no caption to redraw.
        WM_NCACTIVATE => DefWindowProcW(hwnd, msg, 1, -1),
        WM_SETCURSOR => {
            SetCursor(LoadCursorW(null_mut(), IDC_ARROW));
            1
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}
