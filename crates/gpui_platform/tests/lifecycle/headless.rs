//! Windows of an app started with [`gpui_platform::headless`].

use std::borrow::Cow;

use futures::{
    StreamExt,
    channel::{mpsc, oneshot},
};
use gpui::{
    AppContext, AsyncApp, Bounds, Context, IntoElement, Pixels, QuitMode, Render, Size, Styled,
    TextRun, Window, WindowBounds, WindowOptions, black, div, font, point, px, size,
};

const IBM_PLEX: &[u8] =
    include_bytes!("../../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf");

/// Reports the viewport size of every render.
struct HeadlessView {
    renders: mpsc::UnboundedSender<Size<Pixels>>,
}

impl Render for HeadlessView {
    fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.renders.unbounded_send(window.viewport_size()).ok();
        div().size_full()
    }
}

pub(crate) fn run_child(completed: &'static str) {
    gpui_platform::headless()
        .with_quit_mode(QuitMode::Explicit)
        .run(move |cx| {
            cx.spawn(async move |cx| {
                exercise(cx).await;
                cx.update(|cx| {
                    cx.on_app_quit(move |cx| {
                        assert_eq!(cx.windows().len(), 1);
                        let executor = cx.background_executor().clone();
                        async move {
                            // Shutdown must wait for the observer, not only call it.
                            executor.spawn(async {}).await;
                            println!("{completed}");
                        }
                    })
                    .detach();
                    cx.quit();
                });
            })
            .detach();
        });
}

async fn exercise(cx: &mut AsyncApp) {
    let initial = Bounds::new(point(px(10.), px(20.)), size(px(300.), px(200.)));
    let (renders, mut rendered) = mpsc::unbounded();
    let window = cx
        .open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(initial)),
                ..Default::default()
            },
            |_, cx| cx.new(|_| HeadlessView { renders }),
        )
        .await
        .expect("headless apps open windows");
    assert_eq!(rendered.next().await, Some(initial.size));

    // Callbacks scheduled from a frame need a frame of their own.
    let (send, second_frame) = oneshot::channel();
    window
        .update(cx, |_, window, _| {
            window.on_next_frame(move |window, _| {
                window.on_next_frame(move |_, _| {
                    send.send(()).ok();
                });
            });
        })
        .unwrap();
    second_frame.await.unwrap();

    // Only an invalidation makes the window render again.
    while rendered.try_recv().is_ok() {}
    window.update(cx, |_, _, cx| cx.notify()).unwrap();
    assert_eq!(rendered.next().await, Some(initial.size));

    let resized = size(px(500.), px(400.));
    window
        .update(cx, |_, window, _| window.resize(resized))
        .unwrap();
    assert_eq!(rendered.next().await, Some(resized));

    let moved = Bounds::new(point(px(50.), px(60.)), size(px(640.), px(480.)));
    window
        .update(cx, |_, window, _| window.set_bounds(moved, None))
        .unwrap();
    assert_eq!(rendered.next().await, Some(moved.size));

    window
        .update(cx, |_, window, cx| {
            assert_eq!(window.bounds(), moved);

            // The no-op text system gives every character the same width.
            cx.text_system()
                .add_fonts(vec![Cow::Borrowed(IBM_PLEX)])
                .unwrap();
            let width = |text: &'static str| {
                let run = TextRun {
                    len: text.len(),
                    font: font("IBM Plex Sans"),
                    color: black(),
                    background_color: None,
                    underline: None,
                    strikethrough: None,
                };
                window
                    .text_system()
                    .shape_line(text.into(), px(16.), &[run], None)
                    .width
            };
            assert!(width("iiii") < width("WWWW"));
        })
        .unwrap();
}
