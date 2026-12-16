# gpui_platform_windows

The Windows backend for [GPUI](https://gpui.rs) manages Win32 windows,
input, the clipboard and native dialogs. It uses DirectWrite for text and
[gpui_renderer_d3d11](https://crates.io/crates/gpui_renderer_d3d11) for drawing.

Applications normally use [gpui_platform](https://crates.io/crates/gpui_platform),
which enables Direct3D 11 and the Windows application manifest.

[Getting started](https://gpui.rs/get-started) · [API reference](https://docs.rs/gpui_platform_windows)
