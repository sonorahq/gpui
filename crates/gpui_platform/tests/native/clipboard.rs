//! Never save and restore the user's clipboard: even reading it can have side effects.
//! Use a fresh AppKit pasteboard or a dedicated desktop created by CI.

use crate::test;
use gpui::{AsyncApp, ClipboardItem, Image, ImageFormat};
use libtest_mimic::Completion;

// An owner reading its own selection can get GPUI's cached item. Have an
// independent client request the actual bytes from the display server.
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
#[test]
async fn another_client_can_paste_text_copied_on_key_down(cx: &mut AsyncApp) -> Completion {
    use async_process::Command;

    if !crate::runner::isolated_display(cx) {
        return Completion::ignored_with("requires the isolated Xvfb or Sway session");
    }
    const TEXT: &str = "GPUI\n世界 🦀";
    // Wayland selection ownership requires a serial from an actual input event.
    crate::input::on_native_press(cx, |cx| {
        cx.write_to_clipboard(ClipboardItem::new_string(TEXT.into()));
    })
    .await;
    let output = if cx.update(|cx| cx.compositor_name() == "Wayland") {
        Command::new("wl-paste").arg("--no-newline").output().await
    } else {
        Command::new("xclip")
            .args(["-selection", "clipboard", "-out", "-target", "UTF8_STRING"])
            .output()
            .await
    }
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, TEXT.as_bytes());
    Completion::Completed
}

cfg_select! {
    target_os = "macos" => {
        use gpui_platform_macos::TestPasteboard as Clipboard;

        fn isolated(_: &AsyncApp, check: impl FnOnce(&Clipboard)) -> Completion {
            let clipboard = Clipboard::unique();
            assert_eq!(clipboard.read(), None);
            check(&clipboard);
            Completion::Completed
        }
    }
    _ => {
        struct Clipboard<'a>(&'a AsyncApp);

        impl Clipboard<'_> {
            fn write(&self, item: ClipboardItem) {
                self.0.update(|cx| cx.write_to_clipboard(item));
            }

            fn read(&self) -> Option<ClipboardItem> {
                self.0.update(|cx| cx.read_from_clipboard())
            }
        }

        fn isolated(cx: &AsyncApp, check: impl FnOnce(&Clipboard<'_>)) -> Completion {
            cfg_select! {
                target_os = "windows" => {
                    if std::env::var("GPUI_TEST_RUNNER").as_deref() != Ok("github-hosted")
                        || std::env::var("GITHUB_ACTIONS").as_deref() != Ok("true")
                    {
                        return Completion::ignored_with("requires a disposable GitHub-hosted desktop");
                    }
                }
                _ => {
                    if !crate::runner::isolated_display(cx) || cx.update(|cx| cx.compositor_name()) != "X11" {
                        return Completion::ignored_with("requires the isolated Xvfb session");
                    }
                }
            }
            check(&Clipboard(cx));
            Completion::Completed
        }
    }
}

#[test]
fn text_and_metadata_are_replaced_together(cx: &mut AsyncApp) -> Completion {
    isolated(cx, |clipboard| {
        let text = "héllo\n世界 🦀";
        for item in [
            ClipboardItem::new_string_with_json_metadata(text.into(), vec![3, 4]),
            // Same text, so a stale metadata hash would still match.
            ClipboardItem::new_string(text.into()),
            ClipboardItem::new_string(String::new()),
            ClipboardItem::new_string("replacement".into()),
        ] {
            clipboard.write(item.clone());
            assert_eq!(clipboard.read(), Some(item));
        }
    })
}

#[test]
fn image_and_text_replace_each_other(cx: &mut AsyncApp) -> Completion {
    isolated(cx, |clipboard| {
        let image = Image::from_bytes(
            ImageFormat::PNG,
            include_bytes!("../../../gpui/examples/image/app-icon.png").to_vec(),
        );
        clipboard.write(ClipboardItem::new_string("before".into()));
        clipboard.write(ClipboardItem::new_image(&image));
        let result = clipboard.read().expect("missing clipboard image");
        let [gpui::ClipboardEntry::Image(actual)] = result.entries() else {
            panic!("expected only an image");
        };
        assert_eq!(actual.format, image.format);
        // Win32 global allocations can contain padding after the payload.
        assert!(actual.bytes().starts_with(image.bytes()));
        let after = ClipboardItem::new_string("after".into());
        clipboard.write(after.clone());
        assert_eq!(clipboard.read(), Some(after));
    })
}

// Win32 currently reads file drops but does not publish them.
#[cfg(not(target_os = "windows"))]
#[test]
fn paths_keep_order_and_text_representation(cx: &mut AsyncApp) -> Completion {
    isolated(cx, |clipboard| {
        let paths = ["/one file.txt", "/資料/two.txt"];
        let item = ClipboardItem {
            entries: vec![
                gpui::ClipboardEntry::ExternalPaths(gpui::ExternalPaths(
                    paths.iter().map(std::path::PathBuf::from).collect(),
                )),
                paths.join("\n").into(),
            ],
        };
        clipboard.write(item.clone());
        assert_eq!(clipboard.read(), Some(item));
    })
}

#[cfg(target_os = "windows")]
#[test]
fn win32_normalizes_nuls_and_native_line_endings(cx: &mut AsyncApp) -> Completion {
    isolated(cx, |clipboard| {
        for (text, native, expected) in [
            ("before\0after", "before after", "before after"),
            ("a\nb\nc", "a\r\nb\r\nc", "a\nb\nc"),
            ("a\r\nb\nc\rd", "a\r\nb\r\nc\rd", "a\nb\nc\rd"),
        ] {
            let item =
                |value: &str| ClipboardItem::new_string_with_json_metadata(value.into(), vec![5]);
            clipboard.write(item(text));
            assert_eq!(
                gpui_platform_windows::read_raw_clipboard_text().as_deref(),
                Some(native)
            );
            assert_eq!(clipboard.read(), Some(item(expected)));
        }
    })
}
