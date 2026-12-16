# gpui_platform

`gpui_platform` selects the backend for your target so you can run a
[GPUI](https://gpui.rs) application without writing platform-specific startup code.
Use `gpui` for views and windows and `gpui_platform` to create the application.
Upgrade the two crates together.

## Open a desktop window

After [setting up your toolchain](https://gpui.rs/docs/installation/), run this in a new Rust project:

```sh
cargo add gpui gpui_platform --features gpui_platform/font-kit,gpui_platform/wayland,gpui_platform/x11
```

`font-kit` enables text rendering on macOS. `wayland` and `x11` enable the
corresponding display protocols on Linux and FreeBSD. You can leave all three
enabled on Windows.

Put this in `src/main.rs` and run `cargo run`:

```rust,no_run
use gpui::{AppContext, Context, IntoElement, ParentElement, QuitMode, Render, TaskExt, Window, div};

struct Greeting;

impl Render for Greeting {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().child("Hello, GPUI!")
    }
}

fn main() {
    gpui_platform::application()
        .with_quit_mode(QuitMode::LastWindowClosed)
        .run(|cx| {
            cx.open_window(Default::default(), |_, cx| cx.new(|_| Greeting))
                .detach_and_log_err(cx);
            cx.activate(true);
        });
}
```

See the [quick start](https://gpui.rs/docs/) to make the view interactive,
or the [API reference](https://docs.rs/gpui_platform) for headless and browser startup.
