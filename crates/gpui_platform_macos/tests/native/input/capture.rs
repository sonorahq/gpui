use super::{driver, input_window, test};
use futures::{StreamExt, channel::mpsc};
use gpui::{
    AsyncApp, HitboxBehavior, HitboxId, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    Window, canvas, point, prelude::*, px,
};

use std::{cell::Cell, rc::Rc};

struct DragTarget {
    // A redraw can give the hitbox a new ID. Check the original capture.
    pressed: Rc<Cell<Option<HitboxId>>>,
    events: mpsc::UnboundedSender<DragEvent>,
}

enum DragEvent {
    Moved(bool),
    Released(bool),
}

impl Render for DragTarget {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let pressed = self.pressed.clone();
        let events = self.events.clone();
        canvas(
            |bounds, window, _| window.insert_hitbox(bounds, HitboxBehavior::Normal),
            move |bounds, hitbox, window, _| {
                let down = pressed.clone();
                window.on_mouse_event(move |event: &MouseDownEvent, phase, window, _| {
                    if phase.bubble()
                        && event.button == MouseButton::Left
                        && hitbox.is_hovered(window)
                    {
                        down.set(Some(hitbox.id));
                        window.capture_pointer(hitbox.id);
                    }
                });
                let hovered =
                    move |window: &Window| pressed.get().is_some_and(|id| id.is_hovered(window));
                let during_drag = hovered.clone();
                let moves = events.clone();
                window.on_mouse_event(move |event: &MouseMoveEvent, phase, window, _| {
                    if phase.bubble()
                        && event.pressed_button == Some(MouseButton::Left)
                        && !bounds.contains(&event.position)
                    {
                        let _ = moves.unbounded_send(DragEvent::Moved(during_drag(window)));
                    }
                });
                window.on_mouse_event(move |event: &MouseUpEvent, phase, window, _| {
                    if phase.bubble() && event.button == MouseButton::Left {
                        let _ = events.unbounded_send(DragEvent::Released(
                            !bounds.contains(&event.position) && hovered(window),
                        ));
                    }
                });
            },
        )
        .size(px(96.))
    }
}

#[test]
async fn pointer_capture_lasts_until_release_outside_the_hitbox(cx: &mut AsyncApp) {
    let (events, mut received) = mpsc::unbounded();
    let handle = input_window(cx, move |_| DragTarget {
        pressed: Rc::default(),
        events,
    })
    .await;
    driver::drag(
        handle,
        point(px(48.), px(48.)),
        point(px(160.), px(120.)),
        cx,
    )
    .await;
    let mut moved = false;
    loop {
        match received.next().await.unwrap() {
            DragEvent::Moved(hovered) => {
                assert!(hovered, "lost capture while dragging outside the hitbox");
                moved = true;
            }
            DragEvent::Released(hovered) => {
                assert!(
                    moved && hovered,
                    "expected a captured move and release outside the hitbox"
                );
                break;
            }
        }
    }
    assert!(
        handle
            .update(cx, |_, window, _| window.captured_hitbox().is_none())
            .unwrap()
    );
}
