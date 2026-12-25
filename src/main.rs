//! Christmas desktop overlay: window, tray icon and frame loop.
//! The scene is drawn by `renderer.rs`, `snowdrift.rs` and `shoveler.rs`.
#![windows_subsystem = "windows"]

mod config;
mod desktop;
mod glass;
mod popover;
mod quick_menu;
mod renderer;
mod settings_ui;
mod shoveler;
mod snowdrift;
mod updater;

use std::mem::{size_of, zeroed};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::thread;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::SystemInformation::GetLocalTime;
use windows_sys::Win32::System::Threading::*;
use windows_sys::Win32::UI::Accessibility::UnhookWinEvent;
use windows_sys::Win32::UI::HiDpi::*;
use windows_sys::Win32::UI::Shell::*;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use desktop::{Area, Overlay, LAYOUT_CHANGED};
use renderer::{Canvas, Scene};

/// How often to re-check the desktop when no window event arrives.
const CHECK_MS: u32 = 250;
const CHECK: Duration = Duration::from_millis(CHECK_MS as u64);
/// Uneventful checks before a paused overlay stops checking altogether; the
/// desktop can take a moment to settle after a change.
const QUIET_CHECKS: u32 = 8;
const WM_TRAY: u32 = WM_APP + 1;
/// The render thread found the quick menu handle out of place; `wParam` is the
/// window it has to sit on.
const WM_ANCHOR: u32 = WM_APP + 2;
const ID_PAUSE: usize = 1;
const ID_SANTA: usize = 2;
const ID_EXIT: usize = 3;
const ID_SETTINGS: usize = 4;
const ID_SHOVELER: usize = 5;
const ID_CLEAR_SNOW: usize = 6;

// The tray (main thread) talks to the render thread through these flags.
static PAUSED: AtomicBool = AtomicBool::new(false);
static SANTA: AtomicBool = AtomicBool::new(false);
static SHOVELER: AtomicBool = AtomicBool::new(false);
static CLEAR_SNOW: AtomicBool = AtomicBool::new(false);
static QUIT: AtomicBool = AtomicBool::new(false);
/// An update is installed: start the new exe once this one has shut down.
static RESTART: AtomicBool = AtomicBool::new(false);
static TASKBAR_CREATED: AtomicU32 = AtomicU32::new(0);
/// Set once the render thread can receive messages.
static RENDER_THREAD: AtomicU32 = AtomicU32::new(0);

/// Interrupts the sleep of the render thread, so it reads the flags above and
/// looks at the desktop again.
unsafe fn wake_renderer() {
    LAYOUT_CHANGED.store(true, Relaxed);
    let thread = RENDER_THREAD.load(Relaxed);
    if thread != 0 {
        PostThreadMessageW(thread, WM_NULL, 0, 0);
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn main() {
    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let Some(instance) = claim_instance() else { return };
        config::load();
        // Passed on by an update, so that a paused overlay stays paused.
        PAUSED.store(std::env::args().any(|arg| arg == "--paused"), Relaxed);
        TASKBAR_CREATED.store(RegisterWindowMessageW(wide("TaskbarCreated").as_ptr()), Relaxed);

        let tray = create_window("RimeTray", Some(tray_proc), 0, 0, null_mut());
        if tray.is_null() {
            return;
        }
        add_tray_icon(tray);

        let tray_id = tray as isize; // pointers cannot cross threads
        let render = thread::spawn(move || render_loop(tray_id as HWND));
        updater::start(tray);

        let mut msg: MSG = zeroed();
        while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        QUIT.store(true, Relaxed);
        wake_renderer();
        settings_ui::destroy();
        quick_menu::destroy();
        let _ = render.join();
        Shell_NotifyIconW(NIM_DELETE, &tray_data(tray));
        CloseHandle(instance);
        if RESTART.load(Relaxed) {
            updater::relaunch(PAUSED.load(Relaxed));
        }
    }
}

/// Holds the mutex that keeps a second copy from running. An instance that is
/// restarting or exiting gets a few seconds to let go of it.
unsafe fn claim_instance() -> Option<HANDLE> {
    let name = wide("Local\\rime-single-instance");
    for _ in 0..30 {
        let mutex = CreateMutexW(null(), 0, name.as_ptr());
        if !mutex.is_null() {
            if GetLastError() != ERROR_ALREADY_EXISTS {
                return Some(mutex);
            }
            CloseHandle(mutex);
        }
        thread::sleep(Duration::from_millis(100));
    }
    None
}

/// Creates a zero-sized hidden window; registering a class twice is harmless.
unsafe fn create_window(class: &str, proc: WNDPROC, ex_style: u32, style: u32, parent: HWND) -> HWND {
    let class = wide(class);
    let instance = GetModuleHandleW(null());
    let mut wc: WNDCLASSW = zeroed();
    wc.lpfnWndProc = proc;
    wc.hInstance = instance;
    wc.lpszClassName = class.as_ptr();
    RegisterClassW(&wc);
    CreateWindowExW(
        ex_style,
        class.as_ptr(),
        class.as_ptr(),
        style,
        0,
        0,
        0,
        0,
        parent,
        null_mut(),
        instance,
        null(),
    )
}

// ---------------------------------------------------------------- tray icon

unsafe fn tray_data(hwnd: HWND) -> NOTIFYICONDATAW {
    let mut data: NOTIFYICONDATAW = zeroed();
    data.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
    data.hWnd = hwnd;
    data.uID = 1;
    data
}

unsafe fn add_tray_icon(hwnd: HWND) {
    let mut data = tray_data(hwnd);
    data.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
    data.uCallbackMessage = WM_TRAY;
    data.hIcon = app_icon(SM_CXSMICON);
    for (dst, src) in data.szTip.iter_mut().zip(wide("rime")) {
        *dst = src;
    }
    Shell_NotifyIconW(NIM_ADD, &data);
    DestroyIcon(data.hIcon); // the shell keeps its own copy
}

/// The exe's own icon (resource 1, see `build.rs`) at the size of a system
/// metric such as `SM_CXSMICON`. The caller destroys it.
unsafe fn app_icon(metric: SYSTEM_METRICS_INDEX) -> HICON {
    let size = GetSystemMetrics(metric);
    let instance = GetModuleHandleW(null());
    // An integer resource id travels in place of the name pointer.
    LoadImageW(instance, 1 as *const u16, IMAGE_ICON, size, size, LR_DEFAULTCOLOR)
}

/// The native menu of the tray icon.
unsafe fn show_menu(hwnd: HWND, at: POINT) {
    let menu = CreatePopupMenu();
    let pause = if PAUSED.load(Relaxed) { "Resume" } else { "Pause" };
    // Winter Mode hides Santa.
    let santa = if config::current().winter_mode { MF_GRAYED } else { MF_STRING };
    AppendMenuW(menu, santa, ID_SANTA, wide("Trigger Santa").as_ptr());
    let shoveler = if config::current().shoveler { MF_STRING } else { MF_GRAYED };
    AppendMenuW(menu, shoveler, ID_SHOVELER, wide("Send Shoveler").as_ptr());
    AppendMenuW(menu, MF_STRING, ID_PAUSE, wide(pause).as_ptr());
    AppendMenuW(menu, MF_STRING, ID_SETTINGS, wide("Settings...").as_ptr());
    AppendMenuW(menu, MF_SEPARATOR, 0, null());
    AppendMenuW(menu, MF_STRING, ID_EXIT, wide("Exit").as_ptr());

    SetForegroundWindow(hwnd); // so the menu closes when clicking elsewhere
    let flags = TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_LEFTALIGN;
    let choice = TrackPopupMenuEx(menu, flags, at.x, at.y, hwnd, null()) as usize;
    PostMessageW(hwnd, WM_NULL, 0, 0);
    DestroyMenu(menu);
    run_command(choice);
}

/// Carries out a choice from the tray menu or the popover. Main thread only.
unsafe fn run_command(choice: usize) {
    match choice {
        ID_PAUSE => {
            PAUSED.fetch_xor(true, Relaxed);
        }
        ID_SANTA => {
            PAUSED.store(false, Relaxed);
            SANTA.store(true, Relaxed);
        }
        ID_SHOVELER => {
            PAUSED.store(false, Relaxed);
            SHOVELER.store(true, Relaxed);
        }
        ID_CLEAR_SNOW => {
            PAUSED.store(false, Relaxed);
            CLEAR_SNOW.store(true, Relaxed);
        }
        ID_SETTINGS => return settings_ui::open(),
        ID_EXIT => return PostQuitMessage(0),
        _ => return,
    }
    wake_renderer();
}

unsafe extern "system" fn tray_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if msg == WM_TRAY {
        if lp as u32 == WM_RBUTTONUP {
            let mut at = POINT { x: 0, y: 0 };
            GetCursorPos(&mut at);
            show_menu(hwnd, at);
        }
        0
    } else if msg == WM_ANCHOR {
        quick_menu::anchor(wp as HWND);
        0
    } else if msg == updater::WM_UPDATE_CHECKED {
        config::save();
        0
    } else if msg == updater::WM_UPDATE_READY {
        RESTART.store(true, Relaxed);
        EndMenu(); // the tray menu, if open, would hold up the exit
        PostQuitMessage(0);
        0
    } else if msg == TASKBAR_CREATED.load(Relaxed) {
        add_tray_icon(hwnd); // Explorer restarted
        wake_renderer();
        0
    } else {
        // The screen, its scale or the taskbar may have changed.
        if msg == WM_DISPLAYCHANGE || msg == WM_SETTINGCHANGE {
            wake_renderer();
        }
        DefWindowProcW(hwnd, msg, wp, lp)
    }
}

// ---------------------------------------------------------------- overlay

/// A top-down 32bpp DIB (premultiplied BGRA) selected into a memory DC.
struct Surface {
    dc: HDC,
    bitmap: HBITMAP,
    old: HGDIOBJ,
    bits: *mut u32,
    w: i32,
    h: i32,
}

impl Surface {
    unsafe fn new(w: i32, h: i32) -> Option<Surface> {
        let mut info: BITMAPINFO = zeroed();
        info.bmiHeader.biSize = size_of::<BITMAPINFOHEADER>() as u32;
        info.bmiHeader.biWidth = w;
        info.bmiHeader.biHeight = -h;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        info.bmiHeader.biCompression = BI_RGB;

        let dc = CreateCompatibleDC(null_mut());
        let mut bits = null_mut();
        let bitmap = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
        if bitmap.is_null() {
            DeleteDC(dc);
            return None;
        }
        let old = SelectObject(dc, bitmap);
        Some(Surface { dc, bitmap, old, bits: bits.cast(), w, h })
    }

    fn canvas(&mut self) -> Canvas<'_> {
        // SAFETY: the DIB owns exactly w*h pixels and lives as long as `self`.
        let px = unsafe { std::slice::from_raw_parts_mut(self.bits, (self.w * self.h) as usize) };
        Canvas { px, w: self.w, h: self.h }
    }

    /// Hands the frame to the compositor; false when the window rejects it.
    unsafe fn present(&self, hwnd: HWND) -> bool {
        self.present_faded(hwnd, 255)
    }

    /// Like `present`, with the whole window scaled to `alpha`.
    unsafe fn present_faded(&self, hwnd: HWND, alpha: u8) -> bool {
        let size = SIZE { cx: self.w, cy: self.h };
        let source = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: alpha,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        // No position: it is parent-relative and `Overlay::place` owns it.
        UpdateLayeredWindow(hwnd, null_mut(), null(), &size, self.dc, &source, 0, &blend, ULW_ALPHA) != 0
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.dc, self.old);
            DeleteObject(self.bitmap);
            DeleteDC(self.dc);
        }
    }
}

fn scene_for(area: Area) -> Scene {
    Scene::new(area.w, area.h, area.dpi as f32 / 96.0, config::current())
}

/// The cursor in overlay coordinates.
unsafe fn cursor_in(area: Area) -> Option<(f32, f32)> {
    let mut at = POINT { x: 0, y: 0 };
    (GetCursorPos(&mut at) != 0).then(|| ((at.x - area.x) as f32, (at.y - area.y) as f32))
}

fn local_hour() -> f32 {
    // SAFETY: GetLocalTime only fills the struct it is given.
    let now = unsafe {
        let mut now: SYSTEMTIME = zeroed();
        GetLocalTime(&mut now);
        now
    };
    now.wHour as f32 + now.wMinute as f32 / 60.0
}

/// Dispatches queued messages. The overlay is a child of an Explorer window,
/// so its thread must keep answering messages or the desktop would stall.
unsafe fn pump() {
    let mut msg: MSG = zeroed();
    while PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) != 0 {
        DispatchMessageW(&msg);
    }
}

fn render_loop(tray: HWND) {
    unsafe {
        // High resolution timer: plain Sleep would round 33 ms up to ~47 ms.
        let timer = CreateWaitableTimerExW(null(), null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        let hooks = desktop::watch_layout();

        let mut msg: MSG = zeroed();
        PeekMessageW(&mut msg, null_mut(), 0, 0, PM_NOREMOVE); // creates the queue
        RENDER_THREAD.store(GetCurrentThreadId(), Relaxed);

        let mut area = desktop::primary_area();
        let mut scene = scene_for(area);
        // Exists only while frames are drawn.
        let mut surface: Option<Surface> = None;
        let mut overlay: Option<Overlay> = None;

        let mut visible = false;
        // The window that hides the desktop, or null.
        let mut cover: HWND = null_mut();
        // Checks in a row that found everything in place.
        let mut quiet = 0u32;
        let mut last = Instant::now();
        // Seconds the animation has yet to catch up with the clock.
        let mut behind = 0.0f32;
        let mut next = last;
        let mut next_check = last;

        loop {
            pump();
            // Read after `pump`, which may have taken the wake-up for it.
            if QUIT.load(Relaxed) {
                break;
            }
            let paused = PAUSED.load(Relaxed);
            let now = Instant::now();
            let changed = LAYOUT_CHANGED.swap(false, Relaxed);
            if !paused && !changed && now >= next_check && !cover.is_null() && desktop::covers(cover, area) {
                // Nobody can see the desktop, so the rest can wait.
                next_check = now + CHECK;
            } else if changed || now >= next_check {
                next_check = now + CHECK;
                // Explorer restarts and wallpaper changes can take the host
                // window, and the overlay with it, away.
                if !overlay.as_ref().is_some_and(|o| o.alive()) {
                    overlay = Overlay::create(area);
                    visible = false;
                }
                let new_area = desktop::primary_area();
                if new_area != area {
                    area = new_area;
                    let mut rebuilt = scene_for(area);
                    rebuilt.adopt_snow(&scene);
                    scene = rebuilt;
                    surface = None;
                    if let Some(overlay) = &overlay {
                        overlay.place(area);
                    }
                }
                cover = desktop::covering_window(area);
                if let Some(overlay) = &overlay {
                    overlay.follow_desktop();
                }
                let base = desktop::handle_base(overlay.as_ref());
                let settled = quick_menu::in_place(area, base);
                if !settled {
                    PostMessageW(tray, WM_ANCHOR, base as WPARAM, 0);
                }
                quiet = if changed || !settled || overlay.is_none() { 0 } else { quiet.saturating_add(1) };
            }

            let Some(target) = &overlay else {
                idle(CHECK_MS);
                continue;
            };
            if paused && visible {
                ShowWindow(target.hwnd, SW_HIDE);
                visible = false;
            }
            if paused || !cover.is_null() {
                // The last frame stays up behind the covering window; the
                // system has its own copy, so ours can go.
                if surface.take().is_some() {
                    scene.forget_frame();
                }
                scene.forget_cursor();
                // While paused every change that matters sends a message. A
                // window can stop covering the desktop without one.
                idle(if paused && quiet >= QUIET_CHECKS { INFINITE } else { CHECK_MS });
                last = Instant::now();
                next = last;
                behind = 0.0;
                continue;
            }
            if surface.is_none() {
                surface = Surface::new(area.w, area.h);
                scene.forget_frame();
            }
            let Some(frame) = surface.as_mut() else {
                idle(CHECK_MS);
                continue;
            };

            let config = config::current();
            behind += (now - last).as_secs_f32().min(0.1);
            last = now;
            let dt = even_step(behind, 1.0 / config.fps as f32);
            behind -= dt;
            scene.apply(config);
            if SANTA.swap(false, Relaxed) {
                scene.trigger_santa();
            }
            if SHOVELER.swap(false, Relaxed) {
                scene.send_shoveler();
            }
            if CLEAR_SNOW.swap(false, Relaxed) {
                scene.clear_snow();
            }
            let cursor = if config.cursor_wind { cursor_in(area) } else { None };
            scene.update(dt, cursor, local_hour());
            scene.draw(&mut frame.canvas());
            frame.present_faded(target.hwnd, ((config.opacity * 255 + 50) / 100) as u8);
            if !visible {
                ShowWindow(target.hwnd, SW_SHOWNOACTIVATE);
                visible = true;
            }

            // Pace to the chosen rate against an absolute schedule. Animation
            // runs on `dt`, so it moves at the same speed at any rate.
            let interval = Duration::from_micros(1_000_000 / config.fps as u64);
            next += interval;
            let now = Instant::now();
            if next < now {
                next = now + interval;
            }
            let due = -(((next - now).as_nanos() / 100) as i64); // negative = relative
            if timer.is_null() || SetWaitableTimer(timer, &due, 0, None, null(), 0) == 0 {
                thread::sleep(next - now);
                continue;
            }
            // Window events interrupt the wait so the overlay reacts at once.
            while MsgWaitForMultipleObjects(1, &timer, 0, INFINITE, QS_ALLINPUT) == WAIT_OBJECT_0 + 1 {
                pump();
                if LAYOUT_CHANGED.load(Relaxed) {
                    if let Some(overlay) = &overlay {
                        overlay.follow_desktop();
                    }
                }
            }
        }

        for hook in hooks {
            UnhookWinEvent(hook);
        }
        if !timer.is_null() {
            CloseHandle(timer);
        }
        if let Some(overlay) = overlay {
            overlay.destroy();
        }
    }
}

/// Time to advance the animation by. Timer jitter is spread over several frames,
/// so steps stay even; what is left out stays in `behind`, which keeps the speed
/// exact. A real hitch, or a rate that cannot be reached, is followed at once.
fn even_step(behind: f32, interval: f32) -> f32 {
    let off = behind - interval;
    if off.abs() > interval * 0.5 {
        behind
    } else {
        interval + off * 0.1
    }
}

/// Sleeps until a message (such as a window event) arrives, at most `ms`.
unsafe fn idle(ms: u32) {
    MsgWaitForMultipleObjects(0, null(), 0, ms, QS_ALLINPUT);
}
