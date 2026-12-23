//! A zoom on top of the display's own scale factor. The window works in zoomed logical pixels,
//! and what crosses to and from the platform is converted here.

use super::*;
use crate::ScrollDelta;

/// The smallest zoom a window takes, so a bad value can never shrink its content to nothing.
const MIN_ZOOM: f32 = 0.25;

#[derive(Clone, Copy)]
pub(super) struct Zoom {
    /// How many times larger than the display's own scale the window draws its content.
    pub(super) factor: f32,
    /// The zoom asked for while drawing, which the next frame applies. Only the last request
    /// counts, so a later one overrides an earlier one still waiting.
    pending: Option<f32>,
}

impl Default for Zoom {
    fn default() -> Self {
        Self {
            factor: 1.,
            pending: None,
        }
    }
}

impl Window {
    /// How many times larger than the display's own scale the window draws its content.
    pub fn zoom(&self) -> f32 {
        self.zoom.factor
    }

    /// Draws the window's content `zoom` times larger than the display's own scale, the way a
    /// larger display scale would. Icons, borders, images and every size in pixels grow with
    /// the text, and the viewport shrinks to match. Set while drawing, it takes effect on the
    /// next frame, where the last value set wins. A zoom that is not finite is ignored.
    pub fn set_zoom(&mut self, zoom: f32, cx: &mut App) {
        if !zoom.is_finite() {
            return;
        }
        let zoom = zoom.max(MIN_ZOOM);
        if !self.invalidator.not_drawing() {
            if self.zoom.pending.is_none() && self.zoom.factor == zoom {
                return;
            }
            if self.zoom.pending.replace(zoom).is_none() {
                self.on_next_frame(|window, cx| {
                    if let Some(zoom) = window.zoom.pending.take() {
                        window.set_zoom(zoom, cx);
                    }
                });
            }
            return;
        }
        self.zoom.pending = None;
        if self.zoom.factor == zoom {
            return;
        }
        self.zoom.factor = zoom;
        if let Some(inset) = self.client_inset {
            self.platform_window.set_client_inset(inset * zoom);
        }
        self.bounds_changed(cx);
    }

    /// Where window-local `bounds` lie in the platform's coordinates, which the zoom scales.
    pub(crate) fn zoomed_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<Pixels> {
        let zoom = self.zoom.factor;
        Bounds::new(bounds.origin * zoom, bounds.size.map(|side| side * zoom))
    }

    /// Takes an event from the platform's coordinates into the window's, dividing every
    /// position and pixel distance by the zoom.
    pub(super) fn unzoomed_input(&self, event: PlatformInput) -> PlatformInput {
        if self.zoom.factor == 1. {
            return event;
        }
        let zoom = self.zoom.factor;
        let at = |point: Point<Pixels>| point / zoom;
        match event {
            PlatformInput::MouseDown(mut event) => {
                event.position = at(event.position);
                PlatformInput::MouseDown(event)
            }
            PlatformInput::MouseUp(mut event) => {
                event.position = at(event.position);
                PlatformInput::MouseUp(event)
            }
            PlatformInput::MousePressure(mut event) => {
                event.position = at(event.position);
                PlatformInput::MousePressure(event)
            }
            PlatformInput::MouseMove(mut event) => {
                event.position = at(event.position);
                PlatformInput::MouseMove(event)
            }
            PlatformInput::MouseExited(mut event) => {
                event.position = at(event.position);
                PlatformInput::MouseExited(event)
            }
            PlatformInput::Scroll(mut event) => {
                event.position = at(event.position);
                if let ScrollDelta::Pixels(delta) = event.delta {
                    event.delta = ScrollDelta::Pixels(at(delta));
                }
                PlatformInput::Scroll(event)
            }
            PlatformInput::Pinch(mut event) => {
                event.position = at(event.position);
                PlatformInput::Pinch(event)
            }
            PlatformInput::LongPress(mut event) => {
                event.start_position = at(event.start_position);
                event.position = at(event.position);
                PlatformInput::LongPress(event)
            }
            PlatformInput::TouchDrag(mut event) => {
                event.start_position = at(event.start_position);
                event.position = at(event.position);
                PlatformInput::TouchDrag(event)
            }
            PlatformInput::BackGesture(mut event) => {
                event.start_position = at(event.start_position);
                PlatformInput::BackGesture(event)
            }
            PlatformInput::Touch(mut event) => {
                event.position = at(event.position);
                event.predicted_position = event.predicted_position.map(at);
                PlatformInput::Touch(event)
            }
            PlatformInput::FileDrop(event) => PlatformInput::FileDrop(match event {
                FileDropEvent::Entered { position, paths } => FileDropEvent::Entered {
                    position: at(position),
                    paths,
                },
                FileDropEvent::Pending { position } => FileDropEvent::Pending {
                    position: at(position),
                },
                FileDropEvent::Submit { position } => FileDropEvent::Submit {
                    position: at(position),
                },
                other => other,
            }),
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AnyWindowHandle, Context, IntoElement, Render, TestAppContext, div, px, view::EmptyView,
    };
    use std::{cell::Cell, rc::Rc};

    #[test]
    fn test_zoom_scales_drawing_and_maps_input_back() {
        let mut cx = TestAppContext::single();
        let window = cx.add_window(|_, _| EmptyView);
        let handle: AnyWindowHandle = window.into();
        let window_state = |cx: &mut TestAppContext| {
            cx.update_window(handle, |_, window, _| {
                (
                    window.scale_factor(),
                    window.bounds(),
                    window.viewport_size(),
                    window.mouse_position(),
                )
            })
            .unwrap()
        };

        let (scale_factor, bounds, viewport, _) = window_state(&mut cx);
        cx.update_window(handle, |_, window, cx| window.set_zoom(2., cx))
            .unwrap();
        let zoomed = window_state(&mut cx);
        assert_eq!(zoomed.0, scale_factor * 2.);
        assert_eq!(zoomed.1, bounds);
        assert_eq!(zoomed.2, size(viewport.width / 2., viewport.height / 2.));

        crate::VisualTestContext::from_window(handle, &cx).simulate_mouse_move(
            point(px(100.), px(60.)),
            None,
            Default::default(),
        );
        assert_eq!(window_state(&mut cx).3, point(px(50.), px(30.)));

        crate::VisualTestContext::from_window(handle, &cx)
            .simulate_resize(size(px(800.), px(600.)));
        let resized = window_state(&mut cx);
        assert_eq!(resized.0, scale_factor * 2.);
        assert_eq!(resized.2, size(px(400.), px(300.)));
    }

    /// Sets the window's zoom from `zoom` on every render, as an app that keeps it in step with a
    /// setting does.
    struct ZoomsOnRender {
        zoom: Rc<Cell<f32>>,
    }

    impl Render for ZoomsOnRender {
        fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            window.set_zoom(self.zoom.get(), cx);
            div()
        }
    }

    #[test]
    fn test_zoom_set_while_drawing_waits_for_next_frame_and_never_loops() {
        let mut cx = TestAppContext::single();
        let zoom = Rc::new(Cell::new(1.));
        let window = cx.add_window({
            let zoom = zoom.clone();
            |_, _| ZoomsOnRender { zoom }
        });
        let handle: AnyWindowHandle = window.into();
        let draw = |cx: &mut TestAppContext| {
            cx.update_window(handle, |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
                (window.zoom(), window.next_frame_callbacks.borrow().len())
            })
            .unwrap()
        };
        let next_frame = |cx: &mut TestAppContext| {
            cx.update_window(handle, |_, window, cx| {
                for callback in window.next_frame_callbacks.take() {
                    callback(window, cx);
                }
                window.zoom()
            })
            .unwrap()
        };

        assert_eq!(
            draw(&mut cx),
            (1., 0),
            "an unchanged zoom asks for no frame"
        );

        zoom.set(2.);
        assert_eq!(draw(&mut cx), (1., 1), "a change waits for the next frame");
        zoom.set(3.);
        assert_eq!(
            draw(&mut cx),
            (1., 1),
            "a second change reuses the waiting frame"
        );
        assert_eq!(next_frame(&mut cx), 3., "the last value set wins");
        assert_eq!(
            draw(&mut cx),
            (3., 0),
            "the applied zoom asks for no more frames"
        );

        zoom.set(1.);
        assert_eq!(draw(&mut cx), (3., 1));
        cx.update_window(handle, |_, window, cx| window.set_zoom(f32::NAN, cx))
            .unwrap();
        cx.update_window(handle, |_, window, cx| window.set_zoom(3., cx))
            .unwrap();
        assert_eq!(
            next_frame(&mut cx),
            3.,
            "a set outside drawing cancels the waiting one"
        );
    }
}
