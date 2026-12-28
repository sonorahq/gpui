//! Whether the pointer is over the window, so nothing hovers where it was last seen.

use super::*;

impl Window {
    /// Notes that an event places a pointer in the window again. A scroll or a pinch does not
    /// count, since either can arrive after the pointer has left.
    pub(super) fn note_pointer_return(&mut self, event: &PlatformInput) {
        let returns = match event {
            PlatformInput::MouseMove(_)
            | PlatformInput::MouseDown(_)
            | PlatformInput::MouseUp(_)
            | PlatformInput::Touch(_)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_)
            | PlatformInput::FileDrop(
                FileDropEvent::Entered { .. }
                | FileDropEvent::Pending { .. }
                | FileDropEvent::Submit { .. },
            ) => true,
            PlatformInput::MouseExited(_)
            | PlatformInput::MousePressure(_)
            | PlatformInput::Scroll(_)
            | PlatformInput::Pinch(_)
            | PlatformInput::KeyDown(_)
            | PlatformInput::KeyUp(_)
            | PlatformInput::ModifiersChanged(_)
            | PlatformInput::FileDrop(FileDropEvent::Exited | FileDropEvent::Ended) => false,
        };
        if returns {
            self.pointer_left = false;
        }
    }

    /// Ends every hover once the pointer, or a file dragged with it, has left the window. Call it
    /// after the event is dispatched, since exit listeners ask what the pointer was over.
    pub(super) fn note_pointer_exit(&mut self, event: &PlatformInput) {
        let exits = matches!(
            event,
            PlatformInput::MouseExited(_) | PlatformInput::FileDrop(FileDropEvent::Exited)
        );
        if exits && !self.pointer_left {
            self.pointer_left = true;
            self.mouse_hit_test = self.hit_test_pointer();
            self.refresh();
        }
    }

    /// What lies under the pointer in the frame drawn last. After the pointer has left the window
    /// nothing there is hovered, while a scroll still coasting reaches what it was over.
    pub(super) fn hit_test_pointer(&self) -> HitTest {
        let mut hit_test = self.rendered_frame.hit_test(self.mouse_position);
        if self.pointer_left {
            hit_test.hover_hitbox_count = 0;
        }
        hit_test
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        Context, InteractiveElement as _, IntoElement, MouseExitEvent, ParentElement as _, Render,
        StatefulInteractiveElement as _, Styled as _, TestAppContext, Window, div, point, px,
    };
    use std::{cell::RefCell, rc::Rc};

    /// One row that draws again whenever its hover changes, as a highlighted row does.
    struct Row {
        hovers: Rc<RefCell<Vec<bool>>>,
        exits: Rc<RefCell<usize>>,
    }

    impl Render for Row {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let exits = self.exits.clone();
            div().size_full().child(
                div()
                    .id("row")
                    .size(px(20.))
                    .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                        this.hovers.borrow_mut().push(*hovered);
                        cx.notify();
                    }))
                    .on_mouse_exit(move |_, _, _| *exits.borrow_mut() += 1),
            )
        }
    }

    #[gpui::test]
    fn a_hover_stays_off_once_the_pointer_has_left_the_window(cx: &mut TestAppContext) {
        let hovers = Rc::new(RefCell::new(Vec::new()));
        let exits = Rc::new(RefCell::new(0));
        let (row, mut cx) = cx.add_window_view({
            let (hovers, exits) = (hovers.clone(), exits.clone());
            move |_, _| Row { hovers, exits }
        });
        let inside = point(px(10.), px(10.));

        cx.simulate_mouse_move(inside, None, Default::default());
        assert_eq!(*hovers.borrow(), [true]);

        cx.simulate_event(MouseExitEvent {
            position: inside,
            ..Default::default()
        });
        for _ in 0..3 {
            row.update(&mut cx, |_, cx| cx.notify());
            cx.update(|window, cx| window.draw(cx).clear(cx));
            cx.run_until_parked();
        }
        assert_eq!(*hovers.borrow(), [true, false]);
        assert_eq!(*exits.borrow(), 1);

        cx.simulate_mouse_move(inside, None, Default::default());
        assert_eq!(*hovers.borrow(), [true, false, true]);
    }
}
