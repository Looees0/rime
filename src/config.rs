//! User settings: a tiny `key=value` file, plus the "Launch at Startup" entry
//! in the registry. The live values sit in one atomic, so the render thread
//! picks up a change on its next frame without any locking.

use std::path::PathBuf;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use windows_sys::Win32::System::Registry::*;

use crate::wide;

const FILE: &str = "rime.cfg";
/// Names used before the app was renamed, still honoured once.
const OLD_FILE: &str = "xmas-overlay.cfg";
const OLD_RUN_VALUE: &str = "XmasOverlay";
const RUN_KEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";
const RUN_VALUE: &str = "Rime";

#[derive(Clone, Copy, PartialEq)]
pub enum Lights {
    Color,
    Warm,
    Off,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Snowfall {
    Light,
    Normal,
    Blizzard,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Corner {
    Left,
    Right,
    Off,
}

pub const CORNERS: [(Corner, &str); 3] = [(Corner::Left, "Left"), (Corner::Right, "Right"), (Corner::Off, "Off")];
/// Frame rates, the default first.
pub const FRAME_RATES: [u32; 2] = [30, 60];
/// Lowest overlay opacity, in percent.
pub const MIN_OPACITY: u32 = 30;
pub const LIGHTS: [(Lights, &str); 3] = [(Lights::Color, "Color"), (Lights::Warm, "Warm"), (Lights::Off, "Off")];
pub const SNOWFALL: [(Snowfall, &str); 3] =
    [(Snowfall::Light, "Light"), (Snowfall::Normal, "Normal"), (Snowfall::Blizzard, "Blizzard")];

#[derive(Clone, Copy, PartialEq)]
pub struct Config {
    pub winter_mode: bool,
    pub lights: Lights,
    pub snowfall: Snowfall,
    pub cursor_wind: bool,
    pub day_night_glow: bool,
    pub shooting_stars: bool,
    pub shoveler: bool,
    /// Lets the bank grow to the top of the screen while the shoveler is off.
    pub unlimited_snow_height: bool,
    pub corner: Corner,
    /// Percent, `MIN_OPACITY..=100`.
    pub opacity: u32,
    pub aurora: bool,
    pub frost: bool,
    pub fps: u32,
    pub auto_update: bool,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            winter_mode: false,
            lights: Lights::Color,
            snowfall: Snowfall::Normal,
            cursor_wind: true,
            day_night_glow: true,
            shooting_stars: true,
            shoveler: true,
            unlimited_snow_height: false,
            corner: Corner::Right,
            opacity: 100,
            aurora: false,
            frost: false,
            fps: FRAME_RATES[0],
            auto_update: true,
        }
    }
}

impl Config {
    /// Unknown keys and unreadable values keep their defaults.
    fn parse(text: &str) -> Config {
        let mut c = Config::default();
        for (key, value) in text.lines().filter_map(|line| line.split_once('=')) {
            let value = value.trim().to_ascii_lowercase();
            let flag = |old: bool| value.parse().unwrap_or(old);
            match key.trim() {
                "winter_mode" => c.winter_mode = flag(c.winter_mode),
                "cursor_wind" => c.cursor_wind = flag(c.cursor_wind),
                "day_night_glow" => c.day_night_glow = flag(c.day_night_glow),
                "shooting_stars" => c.shooting_stars = flag(c.shooting_stars),
                "snow_shoveler" => c.shoveler = flag(c.shoveler),
                "unlimited_snow_height" => c.unlimited_snow_height = flag(c.unlimited_snow_height),
                "aurora" => c.aurora = flag(c.aurora),
                "frost" => c.frost = flag(c.frost),
                "auto_update" => c.auto_update = flag(c.auto_update),
                "opacity" => c.opacity = value.parse().map_or(c.opacity, |v: u32| v.clamp(MIN_OPACITY, 100)),
                "frame_rate" => c.fps = value.parse().ok().filter(|v| FRAME_RATES.contains(v)).unwrap_or(c.fps),
                "corner_scene" => {
                    if let Some(&(v, _)) = CORNERS.iter().find(|(_, n)| n.eq_ignore_ascii_case(&value)) {
                        c.corner = v;
                    }
                }
                "lights" => {
                    if let Some(&(v, _)) = LIGHTS.iter().find(|(_, n)| n.eq_ignore_ascii_case(&value)) {
                        c.lights = v;
                    }
                }
                "snowfall" => {
                    if let Some(&(v, _)) = SNOWFALL.iter().find(|(_, n)| n.eq_ignore_ascii_case(&value)) {
                        c.snowfall = v;
                    }
                }
                _ => {}
            }
        }
        c
    }

    fn serialize(&self) -> String {
        let lower = str::to_ascii_lowercase;
        [
            ("winter_mode", self.winter_mode.to_string()),
            ("corner_scene", lower(CORNERS[self.corner as usize].1)),
            ("lights", lower(LIGHTS[self.lights as usize].1)),
            ("snowfall", lower(SNOWFALL[self.snowfall as usize].1)),
            ("opacity", self.opacity.to_string()),
            ("aurora", self.aurora.to_string()),
            ("frost", self.frost.to_string()),
            ("cursor_wind", self.cursor_wind.to_string()),
            ("day_night_glow", self.day_night_glow.to_string()),
            ("shooting_stars", self.shooting_stars.to_string()),
            ("snow_shoveler", self.shoveler.to_string()),
            ("unlimited_snow_height", self.unlimited_snow_height.to_string()),
            ("frame_rate", self.fps.to_string()),
            ("auto_update", self.auto_update.to_string()),
            ("last_update_check", last_update_check().to_string()),
        ]
        .map(|(key, value)| format!("{key}={value}\r\n"))
        .concat()
    }

    fn pack(&self) -> u32 {
        self.winter_mode as u32
            | (self.cursor_wind as u32) << 1
            | (self.day_night_glow as u32) << 2
            | (self.shooting_stars as u32) << 3
            | (self.lights as u32) << 4
            | (self.snowfall as u32) << 6
            | (self.corner as u32) << 8
            | (self.aurora as u32) << 10
            | (self.frost as u32) << 11
            | ((self.fps == FRAME_RATES[1]) as u32) << 12
            | self.opacity << 13
            | (self.shoveler as u32) << 20
            | (self.unlimited_snow_height as u32) << 21
            | (self.auto_update as u32) << 22
    }

    fn unpack(bits: u32) -> Config {
        Config {
            winter_mode: bits & 1 != 0,
            cursor_wind: bits & 2 != 0,
            day_night_glow: bits & 4 != 0,
            shooting_stars: bits & 8 != 0,
            lights: LIGHTS[(bits >> 4 & 3) as usize].0,
            snowfall: SNOWFALL[(bits >> 6 & 3) as usize].0,
            corner: CORNERS[(bits >> 8 & 3) as usize].0,
            aurora: bits & (1 << 10) != 0,
            frost: bits & (1 << 11) != 0,
            fps: FRAME_RATES[(bits >> 12 & 1) as usize],
            opacity: bits >> 13 & 127,
            shoveler: bits & (1 << 20) != 0,
            unlimited_snow_height: bits & (1 << 21) != 0,
            auto_update: bits & (1 << 22) != 0,
        }
    }
}

static CURRENT: AtomicU32 = AtomicU32::new(0);
/// Unix time of the last answered update check. Kept in the same file as the
/// settings, but too big to pack with them.
static LAST_UPDATE_CHECK: AtomicU64 = AtomicU64::new(0);

pub fn last_update_check() -> u64 {
    LAST_UPDATE_CHECK.load(Relaxed)
}

/// Does not write the file; the main thread does that, see `save`.
pub fn set_last_update_check(at: u64) {
    LAST_UPDATE_CHECK.store(at, Relaxed);
}

/// Next to the exe, then the fallback for read-only install folders.
fn paths(file: &'static str) -> impl Iterator<Item = PathBuf> {
    let beside = std::env::current_exe().ok().map(|exe| exe.with_file_name(file));
    let roaming = std::env::var_os("APPDATA").map(|dir| PathBuf::from(dir).join(file));
    beside.into_iter().chain(roaming)
}

/// Reads the settings; call once before anything uses `current`.
pub fn load() {
    // The most recently written file wins: a stale read-only copy beside the
    // exe must not shadow newer settings in `%APPDATA%`.
    let newest = |file| {
        paths(file)
            .filter_map(|path| Some((path.metadata().ok()?.modified().ok()?, path)))
            .max_by_key(|&(written, _)| written)
    };
    // Settings saved under the old name count until there is a new file.
    let newest = newest(FILE).or_else(|| newest(OLD_FILE));
    let text = newest.and_then(|(_, path)| std::fs::read_to_string(path).ok());
    let text = text.unwrap_or_default();
    let checked = text.lines().find_map(|line| line.strip_prefix("last_update_check="));
    set_last_update_check(checked.and_then(|at| at.trim().parse().ok()).unwrap_or(0));
    let config = Config::parse(&text);
    CURRENT.store(config.pack(), Relaxed);
    migrate_startup_entry();
}

/// Moves an autostart entry made under the old name over to this exe.
fn migrate_startup_entry() {
    let (key, old) = (wide(RUN_KEY), wide(OLD_RUN_VALUE));
    // Deleting succeeds only if the old entry was there.
    // SAFETY: both strings are nul-terminated and outlive the call.
    if unsafe { RegDeleteKeyValueW(HKEY_CURRENT_USER, key.as_ptr(), old.as_ptr()) } == 0 {
        set_launch_at_startup(true);
    }
}

pub fn current() -> Config {
    Config::unpack(CURRENT.load(Relaxed))
}

/// Applies a change and saves it at once. Main thread only.
pub fn update(change: impl FnOnce(&mut Config)) {
    let before = current();
    preview(change);
    if current() != before {
        save();
    }
}

/// Applies a change without writing it, for a slider still being dragged.
pub fn preview(change: impl FnOnce(&mut Config)) {
    let mut config = current();
    change(&mut config);
    CURRENT.store(config.pack(), Relaxed);
}

pub fn save() {
    let text = current().serialize();
    // Stops at the first location that accepts the file.
    paths(FILE).any(|path| std::fs::write(path, &text).is_ok());
}

// ---------------------------------------------------------------- startup

/// True when the Run key holds an entry for the overlay.
pub fn launches_at_startup() -> bool {
    unsafe {
        let (key, value) = (wide(RUN_KEY), wide(RUN_VALUE));
        let status = RegGetValueW(
            HKEY_CURRENT_USER,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_ANY,
            null_mut(),
            null_mut(),
            null_mut(),
        );
        status == 0
    }
}

/// Adds or removes the Run entry, pointing at this exe.
pub fn set_launch_at_startup(on: bool) {
    let (key, value) = (wide(RUN_KEY), wide(RUN_VALUE));
    unsafe {
        if !on {
            RegDeleteKeyValueW(HKEY_CURRENT_USER, key.as_ptr(), value.as_ptr());
        } else if let Ok(exe) = std::env::current_exe() {
            let command = wide(&format!("\"{}\"", exe.display()));
            let bytes = (command.len() * 2) as u32;
            let data = command.as_ptr().cast();
            RegSetKeyValueW(HKEY_CURRENT_USER, key.as_ptr(), value.as_ptr(), REG_SZ, data, bytes);
        }
    }
}
