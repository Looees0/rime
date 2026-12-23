//! Application manifest, embedded without a resource compiler. Windows only
//! allows layered *child* windows (which the desktop anchoring needs) in
//! programs whose manifest declares support for Windows 8 or later.

macro_rules! manifest {
    ($($line:literal)*) => {
        std::arch::global_asm!(
            ".section .rsrc$01,\"dr\"",
            // Type directory: RT_MANIFEST (24).
            ".p2align 2",
            ".long 0, 0, 0",
            ".short 0, 1",
            ".long 24, 0x80000018",
            // Name directory: id 1.
            ".long 0, 0, 0",
            ".short 0, 1",
            ".long 1, 0x80000030",
            // Language directory: en-US.
            ".long 0, 0, 0",
            ".short 0, 1",
            ".long 0x409, 0x48",
            // Data entry.
            ".rva xmas_manifest",
            ".long xmas_manifest_end - xmas_manifest, 0, 0",
            ".section .rsrc$02,\"dr\"",
            ".p2align 3",
            "xmas_manifest:",
            $(concat!(".ascii \"", $line, "\""),)*
            "xmas_manifest_end:",
            ".p2align 3",
            ".text",
        );
    };
}

manifest! {
    "<assembly xmlns='urn:schemas-microsoft-com:asm.v1' manifestVersion='1.0'>"
    "<compatibility xmlns='urn:schemas-microsoft-com:compatibility.v1'><application>"
    "<supportedOS Id='{{4a2f28e3-53b9-4441-ba9c-d69d4a4a6e38}}'/>"
    "<supportedOS Id='{{1f676c76-80e1-4239-95bb-83d0f6d0da78}}'/>"
    "<supportedOS Id='{{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}}'/>"
    "</application></compatibility>"
    "<application xmlns='urn:schemas-microsoft-com:asm.v3'><windowsSettings>"
    "<dpiAware xmlns='http://schemas.microsoft.com/SMI/2005/WindowsSettings'>true/pm</dpiAware>"
    "<dpiAwareness xmlns='http://schemas.microsoft.com/SMI/2016/WindowsSettings'>PerMonitorV2</dpiAwareness>"
    "</windowsSettings></application>"
    "</assembly>"
}
