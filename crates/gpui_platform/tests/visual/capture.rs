use std::time::Duration;

use gpui::{
    AnyWindowHandle, AppContext as _, BgraImage, Context, InteractiveElement as _, IntoElement,
    Modifiers, ParentElement as _, Render, Rgba, StatefulInteractiveElement as _, Styled as _,
    VisualTestAppContext, Window, black, div, point, px, rgb, size,
};

const DELAY: Duration = Duration::from_secs(3600);
const RED: u32 = 0xff0000;
const GREEN: u32 = 0x00ff00;
const BLUE: u32 = 0x0000ff;

/// Turns green when clicked, and blue `DELAY` later.
struct Swatch {
    color: Rgba,
}

impl Render for Swatch {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("swatch")
            .size_full()
            .bg(self.color)
            .text_color(black())
            .text_size(px(40.))
            .child("MMMM")
            .on_click(cx.listener(|this, _, _, cx| {
                this.color = rgb(GREEN);
                cx.notify();
                cx.spawn(async move |this, cx| {
                    cx.background_executor().timer(DELAY).await;
                    this.update(cx, |this, cx| {
                        this.color = rgb(BLUE);
                        cx.notify();
                    })
                    .ok();
                })
                .detach();
            }))
    }
}

pub(crate) fn captures_follow_input_and_virtual_time() {
    let mut cx = VisualTestAppContext::new(gpui_platform::visual_test_platform());
    cx.read(crate::desktop::check_compositor);
    let window: AnyWindowHandle = cx
        .open_offscreen_window(size(px(320.), px(240.)), |_, cx| {
            cx.new(|_| Swatch { color: rgb(RED) })
        })
        .expect("open a native window")
        .into();

    let image = capture(&mut cx, window);
    let expected = cx
        .update_window(window, |_, window, _| {
            window
                .viewport_size()
                .to_device_pixels(window.scale_factor())
        })
        .expect("read the window size");
    assert_eq!(image.size(), expected);
    assert_eq!(corner(&image), RED);
    assert!(
        pixels(&image).any(|pixel| pixel == 0),
        "the platform's text system draws no text"
    );

    cx.simulate_click(window, point(px(100.), px(100.)), Modifiers::none());
    assert_eq!(corner(&capture(&mut cx, window)), GREEN);

    cx.advance_clock(DELAY);
    assert_eq!(corner(&capture(&mut cx, window)), BLUE);
}

fn capture(cx: &mut VisualTestAppContext, window: AnyWindowHandle) -> BgraImage {
    cx.capture_screenshot(window)
        .expect("capture a native window")
}

/// The bottom right pixel, away from the text and in the last row and column read back.
fn corner(image: &BgraImage) -> u32 {
    pixels(image).last().expect("the image has pixels")
}

fn pixels(image: &BgraImage) -> impl Iterator<Item = u32> {
    image
        .as_bytes()
        .chunks_exact(4)
        .map(|bgra| u32::from_be_bytes([0, bgra[2], bgra[1], bgra[0]]))
}
