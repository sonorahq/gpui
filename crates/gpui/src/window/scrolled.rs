//! Telling a view that draws again because it scrolled from one that something changed in.

use super::*;

/// What the views draw again for in the frame being drawn.
#[derive(Default)]
pub(super) struct Asked {
    /// The views notified for more than a scroll since the last frame.
    views: FxHashSet<EntityId>,
    /// Whether the view being drawn has more to draw than what scrolled in it.
    drawing: bool,
    /// Whether something the last frame read but that is no view was notified, which any view may
    /// draw from.
    models: bool,
}

impl Asked {
    /// Takes the views notified since the last frame. `models` is whether any entity that is no
    /// view was.
    pub(super) fn take(&mut self, invalidator: &WindowInvalidator, models: bool) {
        self.views.clear();
        mem::swap(
            &mut self.views,
            &mut invalidator.inner.borrow_mut().asked_views,
        );
        self.models = models;
    }

    /// Starts drawing the root, with everything to draw again in a frame that is `refreshing`.
    pub(super) fn begin_draw(&mut self, refreshing: bool) {
        self.drawing = refreshing;
    }

    /// Has `view` count as notified for this frame.
    pub(super) fn add(&mut self, view: EntityId) {
        self.views.insert(view);
    }
}

impl Window {
    /// Has `view` draw again as [`App::notify`] does, because what it shows scrolled and nothing
    /// else about it changed. See [`Self::only_scrolled`].
    pub fn notify_scrolled(&self, view: EntityId, cx: &mut App) {
        let invalidator = &self.invalidator.inner;
        let asked = invalidator.borrow().asked_views.contains(&view);
        cx.notify(view);
        if !asked {
            invalidator.borrow_mut().asked_views.remove(&view);
        }
    }

    /// Whether the view being drawn draws again only because it scrolled, because an animation in
    /// it settles or because something nested in it changed, so whatever it drew last that does
    /// not follow the scroll still holds. A view
    /// can hand it to [`ViewElement::stale`](crate::ViewElement::stale) for a cached view it
    /// feeds each time it draws.
    ///
    /// It never answers so in a frame that a notified model asked for, whether or not the view
    /// reads it. A view that replays through that frame has to observe the model itself, since
    /// nothing tells it in a later one.
    pub fn only_scrolled(&self) -> bool {
        !self.asked.drawing && !self.asked.models
    }

    /// Runs `f`, which draws `view`, with [`Self::only_scrolled`] answering for it. `changed` is
    /// whether the view stands or looks different from the last time around it.
    pub(crate) fn drawing_asked<R>(
        &mut self,
        view: EntityId,
        changed: bool,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let asked = changed || self.asked.views.contains(&view);
        let was = mem::replace(&mut self.asked.drawing, asked);
        let result = f(self);
        self.asked.drawing = was;
        result
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        self as gpui, AppContext as _, Bounds, Context, Entity, InteractiveElement as _,
        IntoElement, MouseButton, MouseDownEvent, ParentElement as _, Pixels, Point, Render,
        ScrollHandle, StatefulInteractiveElement as _, StyleRefinement, Styled as _,
        TestAppContext, Window, canvas, div, point, px,
    };
    use std::{cell::Cell, rc::Rc};

    /// The name a [`Pane`] pins over its list, counting its renders.
    struct Name(usize);

    impl Render for Name {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.0 += 1;
            div().size_full()
        }
    }

    /// The content of a [`Pane`], which keeps where in it the last press landed.
    struct Content {
        pressed: Rc<Cell<Option<Point<Pixels>>>>,
        renders: usize,
    }

    impl Render for Content {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            let pressed = self.pressed.clone();
            div()
                .id("content")
                .size_full()
                .block_mouse_except_scroll()
                .child(
                    canvas(
                        |_, _, _| {},
                        move |bounds: Bounds<Pixels>, (), window, _| {
                            window.on_mouse_event(move |event: &MouseDownEvent, _, _, _| {
                                pressed.set(Some(event.position - bounds.origin));
                            });
                        },
                    )
                    .size_full(),
                )
        }
    }

    /// A scrolled list under a name that only has to be drawn again when the pane changes.
    struct Pane {
        name: Entity<Name>,
        content: Entity<Content>,
        scroll: ScrollHandle,
    }

    impl Render for Pane {
        fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let name = StyleRefinement::default().w_full().h(px(20.));
            let content = StyleRefinement::default().w_full().h(px(900.)).flex_none();
            div()
                .size_full()
                .child(
                    self.name
                        .clone()
                        .cached(name)
                        .stale(!window.only_scrolled()),
                )
                .child(
                    div()
                        .id("list")
                        .h(px(100.))
                        .w_full()
                        .flex()
                        .flex_col()
                        .overflow_y_scroll()
                        .track_scroll(&self.scroll)
                        .child(self.content.clone().cached(content).movable()),
                )
        }
    }

    fn pane(_: &mut Window, cx: &mut Context<Pane>) -> Pane {
        Pane {
            name: cx.new(|_| Name(0)),
            content: cx.new(|_| Content {
                pressed: Rc::default(),
                renders: 0,
            }),
            scroll: ScrollHandle::new(),
        }
    }

    /// The point the pointer rests at, over the list.
    const POINTER: Point<Pixels> = point(px(40.), px(60.));

    #[gpui::test]
    fn a_view_only_scrolled_until_it_is_notified_too(cx: &mut TestAppContext) {
        let (pane, ref mut cx) = cx.add_window_view(pane);
        let name = pane.read_with(cx, |pane, _| pane.name.clone());
        let step = point(px(0.), px(-6.));
        cx.simulate_scroll(POINTER, step);
        cx.run_until_parked_with_frame();
        let mut drawn = name.read_with(cx, |name, _| name.0);
        let mut again = |cx: &mut gpui::VisualTestContext| {
            cx.run_until_parked_with_frame();
            let now = name.read_with(cx, |name, _| name.0);
            now - std::mem::replace(&mut drawn, now)
        };

        cx.simulate_scroll(POINTER, step);
        assert_eq!(again(cx), 0, "after a scroll");
        pane.update(cx, |_, cx| cx.notify());
        assert_eq!(again(cx), 1, "after a notify");
        cx.simulate_scroll(POINTER, step);
        pane.update(cx, |_, cx| cx.notify());
        assert_eq!(again(cx), 1, "after a scroll and a notify");
        pane.update_in(cx, |_, window, cx| {
            cx.notify();
            window.notify_scrolled(cx.entity_id(), cx);
        });
        assert_eq!(again(cx), 1, "after a notify and a scroll");
        for settles_first in [true, false] {
            pane.update_in(cx, |_, window, cx| {
                let view = cx.entity_id();
                if settles_first {
                    window.draw_again(view);
                }
                window.notify_scrolled(view, cx);
                window.draw_again(view);
            });
            assert_eq!(again(cx), 0, "settling first: {settles_first}");
        }
        cx.update(|window, _| window.refresh());
        assert_eq!(again(cx), 1, "after a refresh");
        assert_eq!(
            pane.read_with(cx, |pane, _| pane.scroll.offset().y),
            px(-18.)
        );
    }

    #[gpui::test]
    fn a_press_in_the_middle_of_a_scroll_lands_where_the_content_stands(cx: &mut TestAppContext) {
        let (pane, ref mut cx) = cx.add_window_view(pane);
        let content = pane.read_with(cx, |pane, _| pane.content.clone());
        let step = point(px(0.), px(-6.));
        cx.simulate_scroll(POINTER, step);
        cx.run_until_parked_with_frame();
        let renders = content.read_with(cx, |content, _| content.renders);
        for _ in 0..3 {
            cx.simulate_scroll(POINTER, step);
            cx.run_until_parked_with_frame();
        }
        assert_eq!(
            content.read_with(cx, |content, _| content.renders),
            renders,
            "the content replays while the scroll is under way"
        );

        cx.simulate_mouse_down(POINTER, MouseButton::Left, Default::default());
        let scrolled = pane.read_with(cx, |pane, _| pane.scroll.offset().y);
        let pressed = content.read_with(cx, |content, _| content.pressed.get());
        let origin = point(px(0.), px(20.) + scrolled);
        assert_eq!(scrolled, px(-24.));
        assert_eq!(pressed, Some(POINTER - origin));
    }

    /// Shows a number it is fed.
    struct Fed(usize, Rc<Cell<usize>>);

    impl Render for Fed {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.1.set(self.0);
            div().size_full()
        }
    }

    /// Reads a model it does not observe and feeds what it reads to a cached view.
    struct Feeder {
        source: Entity<usize>,
        fed: Entity<Fed>,
        renders: usize,
    }

    impl Render for Feeder {
        fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            let number = *self.source.read(cx);
            self.fed.update(cx, |fed, _| fed.0 = number);
            div().size_full().child(
                self.fed
                    .clone()
                    .cached(StyleRefinement::default().w_full().h(px(20.)))
                    .stale(!window.only_scrolled()),
            )
        }
    }

    #[gpui::test]
    fn a_notified_model_is_no_scroll(cx: &mut TestAppContext) {
        let shown = Rc::new(Cell::new(0));
        let (feeder, ref mut cx) = cx.add_window_view(|_, cx| Feeder {
            source: cx.new(|_| 1),
            fed: cx.new(|_| Fed(0, shown.clone())),
            renders: 0,
        });
        cx.run_until_parked_with_frame();
        assert_eq!(shown.get(), 1);
        let (source, before) =
            feeder.read_with(cx, |feeder, _| (feeder.source.clone(), feeder.renders));
        source.update(cx, |source, cx| {
            *source = 2;
            cx.notify();
        });
        cx.run_until_parked_with_frame();
        let renders = feeder.read_with(cx, |feeder, _| feeder.renders) - before;
        assert_eq!(
            (renders, shown.get()),
            (1, 2),
            "renders of the feeder, number shown"
        );
    }

    /// A row list that keeps where in it the last release landed.
    struct Dropped(Rc<Cell<Option<Point<Pixels>>>>);

    impl Render for Dropped {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let released = self.0.clone();
            div()
                .id("dropped")
                .size_full()
                .block_mouse_except_scroll()
                .child(
                    canvas(
                        |_, _, _| {},
                        move |bounds: Bounds<Pixels>, (), window, _| {
                            window.on_mouse_event(move |event: &crate::MouseUpEvent, _, _, _| {
                                released.set(Some(event.position - bounds.origin));
                            });
                        },
                    )
                    .size_full(),
                )
        }
    }

    struct DropPane {
        content: Entity<Dropped>,
        scroll: ScrollHandle,
    }

    impl Render for DropPane {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let content = StyleRefinement::default().w_full().h(px(900.)).flex_none();
            div()
                .id("list")
                .h(px(100.))
                .w_full()
                .flex()
                .flex_col()
                .overflow_y_scroll()
                .track_scroll(&self.scroll)
                .child(self.content.clone().cached(content).movable())
        }
    }

    #[gpui::test]
    fn a_release_in_the_middle_of_a_scroll_lands_where_the_row_is(cx: &mut TestAppContext) {
        let released = Rc::new(Cell::new(None));
        let (pane, ref mut cx) = cx.add_window_view(|_, cx| DropPane {
            content: cx.new(|_| Dropped(released.clone())),
            scroll: ScrollHandle::new(),
        });
        let step = point(px(0.), px(-6.));
        for _ in 0..4 {
            cx.simulate_scroll(POINTER, step);
            cx.run_until_parked_with_frame();
        }
        cx.simulate_mouse_up(POINTER, MouseButton::Left, Default::default());
        let scrolled = pane.read_with(cx, |pane, _| pane.scroll.offset().y);
        assert_eq!(released.get(), Some(POINTER - point(px(0.), scrolled)));
    }
}
