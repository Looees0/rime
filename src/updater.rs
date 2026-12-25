//! Self-update from the latest GitHub release, over WinHTTP. Everything runs on
//! one low-priority thread that sleeps between daily checks, and every failure
//! is silent: the next check simply tries again.
//!
//! Replacing a running exe: Windows lets it be renamed, so it moves aside to
//! `*.old`, the download takes its name and the main thread restarts into it.

use std::ffi::{c_void, OsString};
use std::fs;
use std::mem::{size_of, zeroed};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;
use std::thread::{self, Thread};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use windows_sys::Win32::Foundation::{CloseHandle, HWND};
use windows_sys::Win32::Networking::WinHttp::*;
use windows_sys::Win32::Security::Cryptography::{BCryptHash, BCRYPT_SHA256_ALG_HANDLE};
use windows_sys::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_REPLACE_EXISTING};
use windows_sys::Win32::System::Threading::*;
use windows_sys::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_APP};

use crate::{config, wide};

/// Posted to the tray window: `last_update_check` changed and needs saving.
pub const WM_UPDATE_CHECKED: u32 = WM_APP + 3;
/// Posted to the tray window: a new exe is in place, so restart into it.
pub const WM_UPDATE_READY: u32 = WM_APP + 4;

const API: &str = "https://api.github.com/repos/Looees0/rime/releases/latest";
const AGENT: &str = concat!("rime/", env!("CARGO_PKG_VERSION"));
const ASSET: &str = "rime.exe";

const DAY: u64 = 86_400;
const HOUR: u64 = 3_600;
const STARTUP_DELAY: Duration = Duration::from_secs(15);
const MAX_JSON: usize = 1 << 20;
const MIN_EXE: usize = 100 << 10;
const MAX_EXE: usize = 20 << 20;
const MAX_REDIRECTS: usize = 5;
/// Longest a single transfer may take, however slowly data trickles in.
const MAX_TRANSFER: Duration = Duration::from_secs(300);

static THREAD: OnceLock<Thread> = OnceLock::new();

// ---------------------------------------------------------------- schedule

/// Starts the updater thread. `tray` receives the messages above.
pub fn start(tray: HWND) {
    let tray = tray as isize; // pointers cannot cross threads
    let handle = thread::spawn(move || run(tray as HWND));
    let _ = THREAD.set(handle.thread().clone());
}

/// Makes the thread look at the settings again.
pub fn wake() {
    if let Some(thread) = THREAD.get() {
        thread.unpark();
    }
}

fn run(tray: HWND) {
    // SAFETY: lowers the priority of the calling thread only.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
    let Ok(exe) = std::env::current_exe() else { return };
    let started = Instant::now();
    remove_leftovers(&exe);
    while let Some(left) = STARTUP_DELAY.checked_sub(started.elapsed()) {
        thread::park_timeout(left);
    }

    // The last attempt, successful or not, so that failures wait a day too.
    let mut tried = 0;
    loop {
        if !config::current().auto_update {
            thread::park(); // until the setting is switched on
            continue;
        }
        let now = unix_time();
        let wait = until_due(now, [config::last_update_check(), tried]);
        if wait > 0 {
            // Sleeping does not count time spent suspended, so look at the
            // clock now and then.
            thread::park_timeout(Duration::from_secs(wait.min(HOUR)));
            continue;
        }
        tried = now;
        // SAFETY: WinHTTP and file calls on data owned by this thread.
        if unsafe { check(&exe, tray) } {
            return;
        }
    }
}

/// Seconds until a day has passed since the latest of `checks`. Times in the
/// future, left behind by a clock that was set back, do not count.
fn until_due(now: u64, checks: [u64; 2]) -> u64 {
    let latest = checks.into_iter().filter(|&at| at <= now).max().unwrap_or(0);
    DAY.saturating_sub(now - latest)
}

fn unix_time() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// One check, and the update if there is one. True once a new exe is in place.
unsafe fn check(exe: &Path, tray: HWND) -> bool {
    let Some(body) = fetch(API, MAX_JSON) else { return false };
    config::set_last_update_check(unix_time());
    PostMessageW(tray, WM_UPDATE_CHECKED, 0, 0);

    let release = std::str::from_utf8(&body).ok().and_then(parse_release);
    let current = parse_version(env!("CARGO_PKG_VERSION"));
    let Some(release) = release.filter(|r| Some(r.version) > current) else { return false };

    // Created first: a read-only folder should not cost a download a day.
    let new = sibling(exe, ".new");
    if fs::File::create(&new).is_err() {
        return false;
    }
    let installed = fetch(&release.url, MAX_EXE).is_some_and(|bytes| install(exe, &bytes, &release));
    if !installed {
        let _ = fs::remove_file(&new);
        return false;
    }
    PostMessageW(tray, WM_UPDATE_READY, 0, 0);
    true
}

// ---------------------------------------------------------------- files

/// `rime.exe` -> `rime.exe.old` and the like.
fn sibling(exe: &Path, suffix: &str) -> PathBuf {
    let mut path = OsString::from(exe);
    path.push(suffix);
    path.into()
}

/// Deletes what an earlier update left. The process that was replaced may still
/// be on its way out, so a few retries.
fn remove_leftovers(exe: &Path) {
    let mut left = vec![sibling(exe, ".old"), sibling(exe, ".new")];
    for _ in 0..6 {
        left.retain(|path| fs::remove_file(path).is_err() && path.exists());
        if left.is_empty() {
            break;
        }
        thread::sleep(Duration::from_millis(500));
    }
}

/// Writes the download next to the exe, checks what reached the disk and swaps
/// the two. The running exe stays in place if anything fails.
fn install(exe: &Path, bytes: &[u8], release: &Release) -> bool {
    let (new, old) = (sibling(exe, ".new"), sibling(exe, ".old"));
    let written = verify(bytes, release)
        && fs::write(&new, bytes).is_ok()
        && fs::read(&new).is_ok_and(|disk| verify(&disk, release));
    if !written || !rename(exe, &old) {
        return false;
    }
    if rename(&new, exe) {
        return true;
    }
    rename(&old, exe); // put the running exe back
    false
}

fn rename(from: &Path, to: &Path) -> bool {
    let nul = |path: &Path| path.as_os_str().encode_wide().chain(Some(0)).collect::<Vec<u16>>();
    let (from, to) = (nul(from), nul(to));
    // SAFETY: both paths are nul-terminated and outlive the call.
    unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_REPLACE_EXISTING) != 0 }
}

/// A plausible program, matching what GitHub said about it.
fn verify(bytes: &[u8], release: &Release) -> bool {
    (MIN_EXE..=MAX_EXE).contains(&bytes.len())
        && bytes.starts_with(b"MZ")
        && release.size.map_or(true, |size| size == bytes.len() as u64)
        && release.sha256.as_ref().map_or(true, |want| sha256(bytes).is_some_and(|got| got.eq_ignore_ascii_case(want)))
}

/// The digest in hex.
fn sha256(bytes: &[u8]) -> Option<String> {
    let mut hash = [0u8; 32];
    let len = u32::try_from(bytes.len()).ok()?;
    // SAFETY: the pseudo-handle needs no setup, and both buffers have the
    // lengths passed with them.
    let status = unsafe {
        BCryptHash(BCRYPT_SHA256_ALG_HANDLE, null(), 0, bytes.as_ptr(), len, hash.as_mut_ptr(), hash.len() as u32)
    };
    (status == 0).then(|| hash.iter().map(|b| format!("{b:02x}")).collect())
}

/// Starts the exe that now has this one's name. Call after shutting down.
pub fn relaunch(paused: bool) {
    let Ok(exe) = std::env::current_exe() else { return };
    let path: Vec<u16> = exe.as_os_str().encode_wide().chain(Some(0)).collect();
    let flag = if paused { " --paused" } else { "" };
    let mut command = wide(&format!("\"{}\"{flag}", exe.display()));
    // SAFETY: the strings are nul-terminated and the structs outlive the call.
    unsafe {
        let mut startup: STARTUPINFOW = zeroed();
        startup.cb = size_of::<STARTUPINFOW>() as u32;
        let mut process: PROCESS_INFORMATION = zeroed();
        let started = CreateProcessW(
            path.as_ptr(),
            command.as_mut_ptr(),
            null(),
            null(),
            0,
            0,
            null(),
            null(),
            &startup,
            &mut process,
        );
        if started != 0 {
            CloseHandle(process.hThread);
            CloseHandle(process.hProcess);
        }
    }
}

// ---------------------------------------------------------------- HTTPS

/// Closes a WinHTTP handle when dropped.
struct Internet(*mut c_void);

impl Internet {
    fn new(handle: *mut c_void) -> Option<Internet> {
        (!handle.is_null()).then(|| Internet(handle))
    }
}

impl Drop for Internet {
    fn drop(&mut self) {
        // SAFETY: the handle is valid and closed only here.
        unsafe { WinHttpCloseHandle(self.0) };
    }
}

/// Splits an HTTPS URL on a GitHub host into host and path; `None` for any
/// other URL.
fn trusted_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("https://")?;
    if !url.bytes().all(|b| b.is_ascii_graphic() && b != b'\\') {
        return None;
    }
    let (host, path) = rest.split_at(rest.find('/')?);
    // No user names, ports or anything else that could disguise the host.
    let plain = host.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-');
    let github = ["api.github.com", "github.com"].iter().any(|h| host.eq_ignore_ascii_case(h))
        || host.to_ascii_lowercase().ends_with(".githubusercontent.com");
    (plain && github).then_some((host, path))
}

/// The body of a successful GET of at most `limit` bytes. Redirects are
/// followed by hand, so that every hop is held to `trusted_url`.
unsafe fn fetch(url: &str, limit: usize) -> Option<Vec<u8>> {
    let session = Internet::new(WinHttpOpen(
        wide(AGENT).as_ptr(),
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        null(),
        null(),
        0,
    ))?;
    WinHttpSetTimeouts(session.0, 15_000, 15_000, 15_000, 30_000);

    let mut url = url.to_string();
    for _ in 0..=MAX_REDIRECTS {
        let (host, path) = trusted_url(&url)?;
        let connection = Internet::new(WinHttpConnect(session.0, wide(host).as_ptr(), 443, 0))?;
        let request = Internet::new(WinHttpOpenRequest(
            connection.0,
            wide("GET").as_ptr(),
            wide(path).as_ptr(),
            null(),
            null(),
            null(),
            WINHTTP_FLAG_SECURE,
        ))?;
        let never = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
        let size = size_of::<u32>() as u32;
        if WinHttpSetOption(request.0, WINHTTP_OPTION_REDIRECT_POLICY, (&never as *const u32).cast(), size) == 0
            || WinHttpSendRequest(request.0, null(), 0, null(), 0, 0, 0) == 0
            || WinHttpReceiveResponse(request.0, null_mut()) == 0
        {
            return None;
        }

        let mut status = 0u32;
        let mut len = size;
        let level = WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER;
        if WinHttpQueryHeaders(request.0, level, null(), (&mut status as *mut u32).cast(), &mut len, null_mut()) == 0 {
            return None;
        }
        match status {
            200 => return read_body(&request, limit),
            301 | 302 | 303 | 307 | 308 => {
                let mut location = vec![0u16; 4096];
                let mut len = (location.len() * 2) as u32; // in bytes
                let buffer = location.as_mut_ptr().cast();
                if WinHttpQueryHeaders(request.0, WINHTTP_QUERY_LOCATION, null(), buffer, &mut len, null_mut()) == 0 {
                    return None;
                }
                let next = String::from_utf16(&location[..len as usize / 2]).ok()?;
                // A path alone stays on the same host.
                url = if next.starts_with('/') && !next.starts_with("//") {
                    format!("https://{host}{next}")
                } else {
                    next
                };
            }
            _ => return None, // rate limited, missing and the like
        }
    }
    None
}

unsafe fn read_body(request: &Internet, limit: usize) -> Option<Vec<u8>> {
    let started = Instant::now();
    let mut body = Vec::new();
    let mut chunk = vec![0u8; 64 << 10];
    loop {
        let mut read = 0;
        if WinHttpReadData(request.0, chunk.as_mut_ptr().cast(), chunk.len() as u32, &mut read) == 0 {
            return None;
        }
        if read == 0 {
            return Some(body);
        }
        body.extend_from_slice(&chunk[..read as usize]);
        if body.len() > limit || started.elapsed() > MAX_TRANSFER {
            return None;
        }
    }
}

// ---------------------------------------------------------------- release

#[derive(Debug, PartialEq)]
struct Release {
    version: (u32, u32, u32),
    url: String,
    size: Option<u64>,
    /// Hex digest of the asset.
    sha256: Option<String>,
}

/// `major.minor.patch`, with or without a leading `v`; nothing else.
fn parse_version(text: &str) -> Option<(u32, u32, u32)> {
    let text = text.strip_prefix('v').unwrap_or(text);
    let mut parts = text.split('.').map(|part| {
        let digits = !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
        digits.then(|| part.parse::<u32>().ok()).flatten()
    });
    let version = (parts.next()??, parts.next()??, parts.next()??);
    parts.next().is_none().then_some(version)
}

/// Reads GitHub's description of a release. `None` for drafts, prereleases,
/// odd version tags and releases without a trustworthy `rime.exe`.
fn parse_release(json: &str) -> Option<Release> {
    let root = Json::parse(json)?;
    if [root.get("draft"), root.get("prerelease")].iter().any(|flag| *flag != Some(&Json::Bool(false))) {
        return None;
    }
    let version = parse_version(root.get("tag_name")?.text()?)?;
    let Json::Array(assets) = root.get("assets")? else { return None };
    let asset = assets.iter().find(|a| a.get("name").and_then(Json::text) == Some(ASSET))?;
    let url = asset.get("browser_download_url")?.text()?;
    trusted_url(url)?;
    Some(Release {
        version,
        url: url.to_string(),
        size: match asset.get("size") {
            Some(Json::Number(size)) => size.parse().ok(),
            _ => None,
        },
        sha256: asset.get("digest").and_then(Json::text).and_then(|d| d.strip_prefix("sha256:")).map(String::from),
    })
}

/// Just enough JSON. Release notes are free text that may quote any key, so the
/// document is parsed properly rather than searched.
#[derive(PartialEq)]
enum Json {
    Null,
    Bool(bool),
    /// As written.
    Number(String),
    Text(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

/// Deeper nesting than this is refused rather than recursed into.
const MAX_DEPTH: u32 = 32;

impl Json {
    fn parse(text: &str) -> Option<Json> {
        let mut parser = Parser { text, at: 0 };
        let value = parser.value(0)?;
        parser.peek().is_none().then_some(value)
    }

    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn text(&self) -> Option<&str> {
        match self {
            Json::Text(text) => Some(text),
            _ => None,
        }
    }
}

struct Parser<'a> {
    text: &'a str,
    /// Byte offset, always on a character boundary.
    at: usize,
}

impl Parser<'_> {
    /// The next byte that is not white space.
    fn peek(&mut self) -> Option<u8> {
        let rest = &self.text.as_bytes()[self.at..];
        self.at += rest.iter().take_while(|b| b.is_ascii_whitespace()).count();
        self.text.as_bytes().get(self.at).copied()
    }

    fn eat(&mut self, byte: u8) -> bool {
        let found = self.peek() == Some(byte);
        self.at += found as usize;
        found
    }

    fn value(&mut self, depth: u32) -> Option<Json> {
        if depth > MAX_DEPTH {
            return None;
        }
        match self.peek()? {
            b'"' => self.string().map(Json::Text),
            b'[' => {
                self.at += 1;
                let mut items = Vec::new();
                while !self.eat(b']') {
                    if !items.is_empty() && !self.eat(b',') {
                        return None;
                    }
                    items.push(self.value(depth + 1)?);
                }
                Some(Json::Array(items))
            }
            b'{' => {
                self.at += 1;
                let mut members = Vec::new();
                while !self.eat(b'}') {
                    if !members.is_empty() && !self.eat(b',') {
                        return None;
                    }
                    if self.peek()? != b'"' {
                        return None;
                    }
                    let key = self.string()?;
                    if !self.eat(b':') {
                        return None;
                    }
                    members.push((key, self.value(depth + 1)?));
                }
                Some(Json::Object(members))
            }
            _ => self.word(),
        }
    }

    /// `true`, `false`, `null` or a number.
    fn word(&mut self) -> Option<Json> {
        let rest = &self.text[self.at..];
        let end = rest.find(|c: char| !c.is_ascii_alphanumeric() && !"+-.".contains(c)).unwrap_or(rest.len());
        let word = &rest[..end];
        self.at += end;
        match word {
            "true" => Some(Json::Bool(true)),
            "false" => Some(Json::Bool(false)),
            "null" => Some(Json::Null),
            _ => word.parse::<f64>().is_ok().then(|| Json::Number(word.to_string())),
        }
    }

    /// A string starting at the opening quote.
    fn string(&mut self) -> Option<String> {
        self.at += 1;
        let mut out = String::new();
        loop {
            let rest = &self.text[self.at..];
            let end = rest.find(['"', '\\'])?;
            out.push_str(&rest[..end]);
            self.at += end + 1;
            if rest.as_bytes()[end] == b'"' {
                return Some(out);
            }
            let escape = *self.text.as_bytes().get(self.at)?;
            self.at += 1;
            out.push(match escape {
                b'"' | b'\\' | b'/' => escape as char,
                b'b' => '\u{8}',
                b'f' => '\u{c}',
                b'n' => '\n',
                b'r' => '\r',
                b't' => '\t',
                b'u' => self.unicode()?,
                _ => return None,
            });
        }
    }

    /// The code after `\u`, joining surrogate pairs.
    fn unicode(&mut self) -> Option<char> {
        let first = self.hex()?;
        if !(0xD800..0xDC00).contains(&first) {
            // A lone low surrogate is not a character.
            return Some(char::from_u32(first).unwrap_or(char::REPLACEMENT_CHARACTER));
        }
        if !self.text[self.at..].starts_with("\\u") {
            return Some(char::REPLACEMENT_CHARACTER);
        }
        self.at += 2;
        let second = self.hex()?.checked_sub(0xDC00).filter(|&low| low < 0x400)?;
        char::from_u32(0x10000 + ((first - 0xD800) << 10) + second)
    }

    fn hex(&mut self) -> Option<u32> {
        let digits = self.text.get(self.at..self.at + 4)?;
        self.at += 4;
        digits.bytes().all(|b| b.is_ascii_hexdigit()).then(|| u32::from_str_radix(digits, 16).ok()).flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const URL: &str = "https://github.com/Looees0/rime/releases/download/v1.3.0/rime.exe";

    /// A trimmed API response. The notes try to pass for real fields.
    fn response(tag: &str, asset: &str, url: &str) -> String {
        format!(
            r#"{{"tag_name":"{tag}","draft":false,"prerelease":false,"author":{{"id":1,"site_admin":false}},
                "body":"Notes with \"tag_name\": \"v9.9.9\" \u2744 \ud83c\udf84\r\n",
                "assets":[{{"name":"notes.txt","browser_download_url":"https://github.com/x","size":1}},
                          {{"name":"{asset}","label":null,"size":939520,"digest":"sha256:abc123",
                            "browser_download_url":"{url}"}}]}}"#
        )
    }

    fn newer_than(json: &str, current: &str) -> bool {
        parse_release(json).is_some_and(|r| Some(r.version) > parse_version(current))
    }

    #[test]
    fn versions() {
        assert_eq!(parse_version("v1.2.3"), Some((1, 2, 3)));
        assert_eq!(parse_version("10.0.12"), Some((10, 0, 12)));
        for bad in ["", "v", "1.2", "1.2.3.4", "1.2.x", "1.2.3-beta", "1..3", "+1.2.3", "vv1.2.3", " 1.2.3"] {
            assert_eq!(parse_version(bad), None, "{bad:?}");
        }
        // Numbers, not text.
        assert!(parse_version("1.10.0") > parse_version("1.9.9"));
        assert!(parse_version("2.0.0") > parse_version("1.99.99"));
        assert!(parse_version(env!("CARGO_PKG_VERSION")).is_some());
    }

    #[test]
    fn release_fields() {
        let release = parse_release(&response("v1.3.0", "rime.exe", URL)).unwrap();
        let expected = Release { version: (1, 3, 0), url: URL.into(), size: Some(939520), sha256: Some("abc123".into()) };
        assert_eq!(release, expected);
    }

    #[test]
    fn escaped_slashes() {
        let escaped = URL.replace('/', "\\/");
        assert_eq!(parse_release(&response("v1.3.0", "rime.exe", &escaped)).unwrap().url, URL);
    }

    #[test]
    fn only_newer_versions() {
        let json = response("v1.3.0", "rime.exe", URL);
        assert!(newer_than(&json, "1.2.9"));
        assert!(!newer_than(&json, "1.3.0"));
        assert!(!newer_than(&json, "1.4.0"));
    }

    #[test]
    fn unusable_releases() {
        assert_eq!(parse_release(&response("v1.3.0", "other.exe", URL)), None);
        assert_eq!(parse_release(&response("nightly", "rime.exe", URL)), None);
        assert_eq!(parse_release(&response("v1.3.0", "rime.exe", "https://example.com/rime.exe")), None);
        let json = response("v1.3.0", "rime.exe", URL);
        for flag in ["draft", "prerelease"] {
            let flagged = json.replace(&format!("\"{flag}\":false"), &format!("\"{flag}\":true"));
            assert_eq!(parse_release(&flagged), None);
        }
        assert_eq!(parse_release(&json[..json.len() / 2]), None);
        assert_eq!(parse_release(r#"{"message":"API rate limit exceeded"}"#), None);
        assert_eq!(parse_release(&"[".repeat(100_000)), None);
    }

    #[test]
    fn trusted_hosts() {
        assert_eq!(trusted_url(API).map(|u| u.0), Some("api.github.com"));
        assert!(trusted_url("https://release-assets.githubusercontent.com/a?sig=b%2Fc").is_some());
        for bad in [
            "http://github.com/a",
            "https://github.com.evil.com/a",
            "https://evilgithubusercontent.com/a",
            "https://evil.com/github.com",
            "https://github.com@evil.com/a",
            "https://evil.com\\@github.com/a",
            "https://github.com:8080/a",
            "https://github.com",
        ] {
            assert_eq!(trusted_url(bad), None, "{bad}");
        }
    }

    #[test]
    fn schedule() {
        assert_eq!(until_due(1_000_000, [0, 0]), 0);
        assert_eq!(until_due(1_000_000, [999_000, 0]), DAY - 1000);
        assert_eq!(until_due(1_000_000, [0, 999_000]), DAY - 1000);
        assert_eq!(until_due(1_000_000, [1_000_000 - DAY, 0]), 0);
        // A check recorded by a clock that ran ahead does not block updates.
        assert_eq!(until_due(1_000_000, [2_000_000, 0]), 0);
        assert_eq!(until_due(1_000_000, [2_000_000, 1_000_000]), DAY);
    }

    #[test]
    fn swaps_only_a_verified_download() {
        let dir = std::env::temp_dir().join(format!("rime-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let exe = dir.join(ASSET);
        fs::write(&exe, b"old").unwrap();

        let mut bytes = vec![0; MIN_EXE];
        bytes[..2].copy_from_slice(b"MZ");
        let mut release = Release { version: (1, 0, 0), url: URL.into(), size: None, sha256: Some("00".repeat(32)) };
        assert!(!install(&exe, &bytes, &release), "wrong digest");
        assert_eq!(fs::read(&exe).unwrap(), b"old");

        assert_eq!(sha256(b"abc").unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        release.sha256 = sha256(&bytes);
        release.size = Some(bytes.len() as u64);
        assert!(!verify(&bytes[..MIN_EXE - 1], &release));
        assert!(install(&exe, &bytes, &release));
        assert_eq!(fs::read(&exe).unwrap(), bytes);
        assert_eq!(fs::read(sibling(&exe, ".old")).unwrap(), b"old");

        remove_leftovers(&exe);
        assert!(!sibling(&exe, ".old").exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
