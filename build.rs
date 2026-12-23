//! Embeds the icon, version info and application manifest in the exe. Writes the
//! COFF resource object directly, so no resource compiler (`rc.exe`, `windres`)
//! or extra crate is needed with either the MSVC or the GNU toolchain.

use std::{env, fs, path::PathBuf};

const ICON: &str = "assets/rime.ico";
const LANG_EN_US: u32 = 0x409;
const RT_ICON: u16 = 3;
const RT_GROUP_ICON: u16 = 14;
const RT_VERSION: u16 = 16;
const RT_MANIFEST: u16 = 24;

/// Windows only allows layered *child* windows (which the desktop anchoring
/// needs) in programs whose manifest declares support for Windows 8 or later.
const MANIFEST: &str = concat!(
    "<assembly xmlns='urn:schemas-microsoft-com:asm.v1' manifestVersion='1.0'>",
    "<compatibility xmlns='urn:schemas-microsoft-com:compatibility.v1'><application>",
    "<supportedOS Id='{4a2f28e3-53b9-4441-ba9c-d69d4a4a6e38}'/>",
    "<supportedOS Id='{1f676c76-80e1-4239-95bb-83d0f6d0da78}'/>",
    "<supportedOS Id='{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}'/>",
    "</application></compatibility>",
    "<application xmlns='urn:schemas-microsoft-com:asm.v3'><windowsSettings>",
    "<dpiAware xmlns='http://schemas.microsoft.com/SMI/2005/WindowsSettings'>true/pm</dpiAware>",
    "<dpiAwareness xmlns='http://schemas.microsoft.com/SMI/2016/WindowsSettings'>PerMonitorV2</dpiAwareness>",
    "</windowsSettings></application>",
    "</assembly>",
);

struct Resource {
    kind: u16,
    id: u16,
    data: Vec<u8>,
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={ICON}");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    // Machine type and its "address relative to the image base" relocation.
    let (machine, relocation) = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86_64") => (0x8664, 3),
        Ok("aarch64") => (0xAA64, 2),
        Ok("x86") => (0x014C, 7),
        other => panic!("unsupported target architecture: {other:?}"),
    };

    // Sorted by type, then id, as the resource directory requires.
    let mut resources = icons(&fs::read(ICON).expect(ICON));
    resources.push(Resource { kind: RT_VERSION, id: 1, data: version_info() });
    resources.push(Resource { kind: RT_MANIFEST, id: 1, data: MANIFEST.into() });

    let object = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("resources.o");
    fs::write(&object, coff(&resources, machine, relocation)).unwrap();
    println!("cargo:rustc-link-arg-bins={}", object.display());
}

fn u16_at(data: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([data[at], data[at + 1]])
}

fn u32_at(data: &[u8], at: usize) -> u32 {
    u32::from(u16_at(data, at)) | u32::from(u16_at(data, at + 2)) << 16
}

fn put16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn align(out: &mut Vec<u8>, to: usize) {
    out.resize(out.len().next_multiple_of(to), 0);
}

/// Splits an `.ico` file into its images and the group that lists them.
fn icons(ico: &[u8]) -> Vec<Resource> {
    let count = u16_at(ico, 4);
    let mut group = ico[..6].to_vec();
    let mut resources = Vec::new();
    for (entry, id) in ico[6..].chunks_exact(16).zip(1..=count) {
        let (size, offset) = (u32_at(entry, 8) as usize, u32_at(entry, 12) as usize);
        resources.push(Resource { kind: RT_ICON, id, data: ico[offset..offset + size].to_vec() });
        // The same entry, with the file offset replaced by the resource id.
        group.extend_from_slice(&entry[..12]);
        put16(&mut group, id);
    }
    resources.push(Resource { kind: RT_GROUP_ICON, id: 1, data: group });
    resources
}

/// One node of a `VS_VERSIONINFO` tree.
fn block(key: &str, text: bool, value: &[u8], children: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0; 2];
    put16(&mut out, (if text { value.len() / 2 } else { value.len() }) as u16);
    put16(&mut out, text as u16);
    out.extend(utf16(key));
    align(&mut out, 4);
    out.extend_from_slice(value);
    for child in children {
        align(&mut out, 4);
        out.extend_from_slice(child);
    }
    let length = (out.len() as u16).to_le_bytes();
    out[..2].copy_from_slice(&length);
    out
}

/// Nul-terminated UTF-16.
fn utf16(text: &str) -> Vec<u8> {
    text.encode_utf16().chain(Some(0)).flat_map(u16::to_le_bytes).collect()
}

fn version_info() -> Vec<u8> {
    let version = env::var("CARGO_PKG_VERSION").unwrap();
    let part = |name: &str| env::var(name).unwrap().parse::<u32>().unwrap();
    let high = part("CARGO_PKG_VERSION_MAJOR") << 16 | part("CARGO_PKG_VERSION_MINOR");
    let low = part("CARGO_PKG_VERSION_PATCH") << 16;

    // VS_FIXEDFILEINFO: signature, structure version, file and product version,
    // flag mask, flags, VOS_NT_WINDOWS32, VFT_APP, subtype, date.
    let mut fixed = Vec::new();
    for value in [0xFEEF_04BD, 0x1_0000, high, low, high, low, 0x3F, 0, 0x4_0004, 1, 0, 0, 0] {
        put32(&mut fixed, value);
    }
    let strings = [
        ("FileDescription", "Lightweight native Windows 11 desktop winter overlay"),
        ("FileVersion", &version),
        ("InternalName", "rime"),
        ("OriginalFilename", "rime.exe"),
        ("ProductName", "rime"),
        ("ProductVersion", &version),
    ]
    .map(|(key, value)| block(key, true, &utf16(value), &[]));

    // US English, Unicode.
    let table = block("040904b0", true, &[], &strings);
    let translation = block("Translation", false, &[0x09, 0x04, 0xB0, 0x04], &[]);
    let children = [
        block("StringFileInfo", true, &[], &[table]),
        block("VarFileInfo", true, &[], &[translation]),
    ];
    block("VS_VERSION_INFO", false, &fixed, &children)
}

/// A COFF object holding `.rsrc$01` (the type, name and language directories)
/// and `.rsrc$02` (the data). The linker turns the pair into `.rsrc`.
fn coff(resources: &[Resource], machine: u16, relocation: u16) -> Vec<u8> {
    let mut kinds: Vec<(u16, Vec<usize>)> = Vec::new();
    for (index, resource) in resources.iter().enumerate() {
        match kinds.last_mut() {
            Some((kind, members)) if *kind == resource.kind => members.push(index),
            _ => kinds.push((resource.kind, vec![index])),
        }
    }

    const DIRECTORY: usize = 16;
    const ENTRY: usize = 8;
    const SUBDIRECTORY: u32 = 0x8000_0000;
    let count = resources.len();
    // Layout: root, one directory per type, one per resource, data entries.
    let names = DIRECTORY + ENTRY * kinds.len();
    let languages = names + DIRECTORY * kinds.len() + ENTRY * count;
    let entries = languages + (DIRECTORY + ENTRY) * count;

    fn directory(out: &mut Vec<u8>, ids: usize) {
        out.extend_from_slice(&[0; 14]);
        put16(out, ids as u16);
    }
    let mut tree = Vec::new();
    directory(&mut tree, kinds.len());
    let mut at = names;
    for (kind, members) in &kinds {
        put32(&mut tree, u32::from(*kind));
        put32(&mut tree, at as u32 | SUBDIRECTORY);
        at += DIRECTORY + ENTRY * members.len();
    }
    for (_, members) in &kinds {
        directory(&mut tree, members.len());
        for &index in members {
            put32(&mut tree, u32::from(resources[index].id));
            put32(&mut tree, (languages + (DIRECTORY + ENTRY) * index) as u32 | SUBDIRECTORY);
        }
    }
    for index in 0..count {
        directory(&mut tree, 1);
        put32(&mut tree, LANG_EN_US);
        put32(&mut tree, (entries + DIRECTORY * index) as u32);
    }

    let mut data = Vec::new();
    let mut relocations = Vec::new();
    for resource in resources {
        // Offset of the data in `.rsrc$02`, made image-relative by the linker.
        put32(&mut relocations, tree.len() as u32);
        put32(&mut relocations, 0); // symbol 0
        put16(&mut relocations, relocation);
        put32(&mut tree, data.len() as u32);
        put32(&mut tree, resource.data.len() as u32);
        put32(&mut tree, 0);
        put32(&mut tree, 0);
        data.extend_from_slice(&resource.data);
        align(&mut data, 8);
    }

    let tree_at = 20 + 2 * 40;
    let relocations_at = tree_at + tree.len();
    let data_at = relocations_at + relocations.len();
    let symbols_at = data_at + data.len();

    let mut out = Vec::new();
    put16(&mut out, machine);
    put16(&mut out, 2); // sections
    put32(&mut out, 0); // timestamp
    put32(&mut out, symbols_at as u32);
    put32(&mut out, 1); // symbols
    put32(&mut out, 0); // no optional header, no flags

    // Readable initialised data, aligned to 4 and 8 bytes.
    let sections = [
        (b".rsrc$01", tree.len(), tree_at, relocations_at, count, 0x4030_0040),
        (b".rsrc$02", data.len(), data_at, 0, 0, 0x4040_0040),
    ];
    for (name, size, offset, relocs_at, relocs, flags) in sections {
        out.extend_from_slice(name);
        put32(&mut out, 0); // virtual size
        put32(&mut out, 0); // virtual address
        put32(&mut out, size as u32);
        put32(&mut out, offset as u32);
        put32(&mut out, relocs_at as u32);
        put32(&mut out, 0); // line numbers
        put16(&mut out, relocs as u16);
        put16(&mut out, 0);
        put32(&mut out, flags);
    }
    out.extend(tree);
    out.extend(relocations);
    out.extend(data);

    // A static symbol for `.rsrc$02`, then an empty string table.
    out.extend_from_slice(b".rsrc$02");
    put32(&mut out, 0);
    put16(&mut out, 2);
    put16(&mut out, 0);
    out.extend_from_slice(&[3, 0]);
    put32(&mut out, 4);
    out
}
