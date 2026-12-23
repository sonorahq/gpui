use crate::{
    Action, AnyWindowHandle, AppContext, KeyUpEvent, Keystroke, Modifiers, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, OperatingSystem, Pixels, PlatformInput, Point,
};

#[track_caller]
pub(super) fn dispatch_action(
    cx: &mut impl AppContext,
    window: AnyWindowHandle,
    action: impl Action,
) {
    cx.update_window(window, |_, window, cx| {
        window.draw_if_dirty(cx);
        window.dispatch_action(action.boxed_clone(), cx);
    })
    .expect("failed to dispatch action to test window");
}

/// Presses and releases a key. Effects of the press are flushed before the release.
#[track_caller]
pub(super) fn dispatch_keystroke(
    cx: &mut impl AppContext,
    window: AnyWindowHandle,
    keystroke: Keystroke,
) {
    cx.update_window(window, |_, window, cx| {
        window.dispatch_keystroke(keystroke.clone(), cx)
    })
    .expect("failed to dispatch keystroke to test window");
    // The press may have closed the window, leaving nothing to receive the release.
    cx.update_window(window, |_, window, cx| {
        window.dispatch_event(PlatformInput::KeyUp(KeyUpEvent { keystroke }), cx)
    })
    .ok();
}

#[track_caller]
pub(super) fn parse_keystroke(source: &str, os: OperatingSystem) -> Keystroke {
    match Keystroke::parse_with_os(source, os) {
        Ok(keystroke) => keystroke,
        Err(error) => panic!("invalid test keystroke {source:?}: {error}"),
    }
}

pub(super) fn text(input: &str) -> impl Iterator<Item = Keystroke> {
    input.chars().map(|character| {
        let key = character.to_string();
        Keystroke {
            modifiers: Modifiers::default(),
            key_char: Some(key.clone()),
            key,
        }
    })
}

pub(super) fn mouse_move(
    position: Point<Pixels>,
    pressed_button: Option<MouseButton>,
    modifiers: Modifiers,
) -> MouseMoveEvent {
    MouseMoveEvent {
        position,
        pressed_button,
        modifiers,
    }
}

pub(super) fn mouse_down(
    position: Point<Pixels>,
    button: MouseButton,
    modifiers: Modifiers,
) -> MouseDownEvent {
    MouseDownEvent {
        position,
        button,
        modifiers,
        click_count: 1,
        first_mouse: false,
    }
}

pub(super) fn mouse_up(
    position: Point<Pixels>,
    button: MouseButton,
    modifiers: Modifiers,
) -> MouseUpEvent {
    MouseUpEvent {
        position,
        button,
        modifiers,
        click_count: 1,
    }
}
