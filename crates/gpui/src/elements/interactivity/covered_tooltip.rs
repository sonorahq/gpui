//! Rules for tooltips over elements something else covers, and a tooltip a custom element owns.

use super::tooltip::{ActiveTooltip, register_tooltip_mouse_handlers, set_tooltip_on_window};
use crate::{AnyView, App, Bounds, Hitbox, Pixels, TooltipId, Window};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::Duration,
};

/// Drops a shown tooltip once something covers its element under a resting pointer. The checks
/// tooltips make during prepaint see only bounds, so it would stay up otherwise. Call it during
/// paint, when hover is known. A hoverable tooltip stays, since the pointer may be on its way to
/// it.
pub(super) fn drop_covered_tooltip(
    active_tooltip: &Rc<RefCell<Option<ActiveTooltip>>>,
    hitbox: &Hitbox,
    window: &mut Window,
    cx: &mut App,
) {
    let covered = hitbox.bounds.contains(&window.mouse_position()) && !hitbox.is_hovered(window);
    let stale = matches!(
        active_tooltip.borrow().as_ref(),
        Some(ActiveTooltip::Visible {
            is_hoverable: false,
            ..
        })
    );
    if covered && stale {
        active_tooltip.borrow_mut().take();
        window.defer(cx, |window, _| window.refresh());
    }
}

/// Whether something in the frame drawn last covers `hitbox` where the pointer rests on it.
/// A hitbox missing from that frame counts as uncovered, since nothing tells what lies over it.
pub(in crate::elements) fn is_covered(hitbox: &Hitbox, window: &Window) -> bool {
    window
        .drawn_hitbox_bounds(hitbox.id)
        .is_some_and(|drawn| drawn.contains(&window.mouse_position()))
        && !hitbox.id.is_hovered_ignoring_last_input(window)
}

/// The tooltip of a custom element, kept in its element state across frames. It follows the
/// same show delay and hide rules as a div's `tooltip`, for an element that only learns at
/// prepaint whether it wants a tooltip, such as text that turned out cut short. An element that
/// stops wanting its tooltip drops this handle, for example by leaving the element state that
/// holds it unvisited, and starts from a new one when it wants a tooltip again.
#[derive(Clone, Default)]
pub struct ElementTooltip {
    active: Rc<RefCell<Option<ActiveTooltip>>>,
    long_press: Rc<Cell<bool>>,
    /// The hitbox of the frame drawn last. A show timer started by a listener of an earlier
    /// frame reads it, since that frame's hitbox is gone once the element draws again.
    hitbox: Rc<RefCell<Option<Hitbox>>>,
}

impl ElementTooltip {
    /// Records this frame's `hitbox` and puts the tooltip on the window while it shows. Call it
    /// during prepaint, after inserting the hitbox, and hand the returned id to [`Self::paint`].
    pub fn prepaint(&self, hitbox: &Hitbox, window: &mut Window) -> Option<TooltipId> {
        self.hitbox.replace(Some(hitbox.clone()));
        set_tooltip_on_window(&self.active, window)
    }

    /// Shows the view `build` returns once the pointer has rested on `hitbox` for `delay`, or
    /// for the default delay when it is `None`. `build` gets the bounds of the hitbox drawn last
    /// as they stand when the tooltip shows, which differ from the painted ones in a moved cached
    /// view. Call it during paint in every frame that called [`Self::prepaint`].
    pub fn paint(
        &self,
        tooltip_id: Option<TooltipId>,
        hitbox: &Hitbox,
        delay: Option<Duration>,
        build: impl Fn(Bounds<Pixels>, &mut Window, &mut App) -> AnyView + 'static,
        window: &mut Window,
        cx: &mut App,
    ) {
        drop_covered_tooltip(&self.active, hitbox, window, cx);

        let painted = self.hitbox.clone();
        let build_tooltip = Rc::new({
            let painted = painted.clone();
            let fallback = hitbox.bounds;
            move |window: &mut Window, cx: &mut App| {
                if painted
                    .borrow()
                    .as_ref()
                    .is_some_and(|hitbox| is_covered(hitbox, window))
                {
                    return None;
                }
                let bounds = painted
                    .borrow()
                    .as_ref()
                    .map_or(fallback, |hitbox| window.hitbox_bounds(hitbox));
                Some((build(bounds, window, cx), false))
            }
        });
        let check_is_hovered_during_prepaint = Rc::new({
            let painted = painted.clone();
            move |window: &Window| {
                !window.last_input_was_keyboard()
                    && painted.borrow().as_ref().is_some_and(|hitbox| {
                        window
                            .hitbox_bounds(hitbox)
                            .contains(&window.mouse_position())
                    })
            }
        });
        let check_is_hovered = Rc::new(move |window: &Window| {
            painted
                .borrow()
                .as_ref()
                .is_some_and(|hitbox| hitbox.is_hovered(window))
        });
        register_tooltip_mouse_handlers(
            &self.active,
            tooltip_id,
            build_tooltip,
            check_is_hovered,
            check_is_hovered_during_prepaint,
            self.long_press.clone(),
            delay,
            window,
        );
    }
}

#[cfg(test)]
mod tests {
    use crate::{Context, IntoElement, Render, TestAppContext, Window, div, point, prelude::*, px};
    use std::{cell::Cell, rc::Rc, time::Duration};

    struct Tooltip;

    impl Render for Tooltip {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
        }
    }

    struct Owner {
        /// Lays an element over the whole window that takes the pointer from the target.
        covered: bool,
        /// How many tooltip views the target built, including ones dropped before a frame.
        built: Rc<Cell<usize>>,
    }

    impl Render for Owner {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let built = self.built.clone();
            div()
                .size_full()
                .child(div().id("target").size(px(50.)).tooltip(move |_, cx| {
                    built.set(built.get() + 1);
                    cx.new(|_| Tooltip).into()
                }))
                .when(self.covered, |parent| {
                    parent.child(div().absolute().inset_0().occlude())
                })
        }
    }

    /// How many tooltips a hovered target builds once its delay runs out, with something laid
    /// over it in the meantime when `covered`.
    fn built(covered: bool, cx: &mut TestAppContext) -> usize {
        let built = Rc::new(Cell::new(0));
        let window = cx.add_window({
            let built = built.clone();
            |_, _| Owner {
                covered: false,
                built,
            }
        });
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_mouse_move(point(px(10.), px(10.)), cx);
            window.draw(cx).clear(cx);
        })
        .unwrap();
        window
            .update(cx, |owner, _, _| owner.covered = covered)
            .unwrap();
        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
        cx.executor().advance_clock(Duration::from_secs(2));
        cx.run_until_parked();
        built.get()
    }

    #[crate::test]
    fn pending_tooltip_does_not_show_once_something_covers_its_target(cx: &mut TestAppContext) {
        assert_eq!(built(false, cx), 1);
        assert_eq!(built(true, cx), 0);
    }
}
