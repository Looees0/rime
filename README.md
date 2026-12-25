# rime

A lightweight, native Windows 11 desktop winter & Christmas overlay written in Rust (`windows-sys` + `tiny-skia`). Zero Electron, zero WebView, and zero external image assets.

https://github.com/user-attachments/assets/6e354b53-4a21-48b8-bce5-3d66b079ceda

<img width="1920" height="1032" alt="RvRvpnGui_TThUeNQPwA" src="https://github.com/user-attachments/assets/2252d45b-bc54-4187-8c14-0db67e532072" />

## Highlights

- **Ultra-lightweight:** ~0.5% CPU on desktop (even at 60 FPS), ~0.00% CPU when paused or covered by a maximized/fullscreen window, minimal RAM footprint.
- **Windows 11 24H2+ Desktop Anchoring:** Stays strictly beneath normal/maximized apps, taskbar, and Start menu without `Win+D` flicker — even on newer builds where classic `WorkerW` hosting breaks.
- **100% Click-Through:** Never blocks desktop icons, browser tabs, or games (`WS_EX_TRANSPARENT`, zero global mouse/keyboard hooks).
- **Liquid Glass UI:** Native Windows 11 DWM Acrylic backdrop blur (`DWMWA_SYSTEMBACKDROP_TYPE`) with specular glass controls in both the top-center quick menu and Settings window.
- **Procedural 2D Visuals:**
  - Crisp 3-layer crystalline snowfall with SSE2 sub-pixel motion and 64-step rotation.
  - Accumulating 1D snowdrift with a tiny animated snow shoveler (or optional *Unlimited Snow Height* mode).
  - Top fairy lights (`Color` / `Warm` / `Off`), corner Christmas scene (`Left` / `Right` / `Off`), and periodic Santa sleigh flyby.
  - **Winter Mode** (snow & atmosphere only), subtle **Aurora**, **Frosted Corners**, **Cursor Wind**, **Day/Night Glow**, and **Shooting Stars**.
  - **30 / 60 FPS** toggle, hardware-composited **Opacity** slider, and optional **Launch at Startup**.

## Controls

The controls stay hidden out of the way during normal use:

- **Quick Menu (top-center):** Move your cursor to the very top-center edge of the desktop to reveal the floating Liquid Glass quick menu pill.
- **System Tray:** Right-click the `rime` icon in the Windows system tray to access controls or open the full **Overlay Settings** window.

## Download & Run

1. Download `rime.exe` from the [Releases](../../releases/latest) page.
2. Place it in a permanent folder and double-click to run.
3. Hover the very top-center edge of your desktop to reveal the quick menu pill (or right-click the system tray icon).

> **Windows SmartScreen Note:** Because the binary is not code-signed with a paid certificate, Windows may show *"Windows protected your PC"* on first launch. Click **More info → Run anyway**, or build directly from source below.

## Updates

From version 1.2.0, `rime` checks this repository's latest [GitHub release](../../releases/latest) once a day. When there is a newer version, it downloads `rime.exe`, verifies it and restarts into it. To turn this off, open **Settings** and switch off **Auto-Update**. Versions before 1.2.0 need one manual download.

## Build from Source

Requires [Rust](https://rustup.rs/) on Windows:

```powershell
git clone [https://github.com/Looees0/rime.git](https://github.com/Looees0/rime.git)
cd rime
cargo build --release
```
