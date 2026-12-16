# gpui_platform_apple

The macOS and iOS backends for [GPUI](https://gpui.rs) share this crate's
text rendering, task dispatch and system services, including Keychain access
and display timing. Metal rendering lives in
[gpui_renderer_metal](https://crates.io/crates/gpui_renderer_metal).

Applications normally use [gpui_platform](https://crates.io/crates/gpui_platform),
which selects the appropriate Apple backend for the target.

[API reference](https://docs.rs/gpui_platform_apple)
