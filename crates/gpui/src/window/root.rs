//! Replaying the root view of a window while only islands in it changed.

use super::{island::Islands, *};
use crate::{StyleRefinement, key_dispatch::DispatchTree};

/// Whether the root view of a window may be replayed.
#[derive(Default)]
pub(super) struct RootReplay {
    /// The last answer to [`Window::replay_root`], `None` in a window that never gave one. Such a
    /// window draws its root uncached.
    allowed: Option<bool>,
}

impl RootReplay {
    /// Whether the root has to render the next frame, from the entities `notified` since the last
    /// one. It replays when each of them draws alone inside it.
    pub(super) fn has_to_render(
        &self,
        notified: &FxHashSet<EntityId>,
        tree: &DispatchTree,
        islands: &Islands,
    ) -> bool {
        self.allowed != Some(true)
            || notified.is_empty()
            || !notified.iter().all(|&entity| {
                let nodes = tree.view_nodes(entity);
                !nodes.is_empty() && nodes.iter().all(|&node| islands.hold(node, tree))
            })
    }
}

impl Window {
    /// Says whether the root view may replay what it drew on a frame where all that was notified
    /// are islands and views nested in them. See [`ViewElement::island`](crate::ViewElement::island).
    /// The answer holds from the next frame on, until another one is given.
    ///
    /// Any other notify still renders the root, of an entity that is no view too, so the root may
    /// read entities it does not observe. Whatever in the root has to run with every frame has to
    /// answer `false` for as long as it does.
    pub fn replay_root(&mut self, allowed: bool) {
        self.root_replay.allowed = Some(allowed);
    }

    /// The element that draws the root view this frame.
    pub(super) fn root_element(&self) -> AnyElement {
        let root = self.root.clone().expect("a window that draws has a root");
        match self.root_replay.allowed {
            Some(_) => root
                .cached(StyleRefinement::default().size_full())
                .into_any_element(),
            None => root.into_any_element(),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        self as gpui, AppContext as _, Context, Entity, IntoElement, ParentElement as _, Render,
        StyleRefinement, Styled as _, TestAppContext, Window, div,
    };

    struct Page(usize);

    impl Render for Page {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.0 += 1;
            div().size_full()
        }
    }

    /// A number the root shows without observing it.
    struct Count(usize);

    struct Root {
        page: Entity<Page>,
        count: Entity<Count>,
        shown: Vec<usize>,
    }

    impl Render for Root {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            self.shown.push(self.count.read(cx).0);
            let whole = StyleRefinement::default().size_full();
            div()
                .size_full()
                .child(self.page.clone().cached(whole).island())
        }
    }

    #[gpui::test]
    fn a_root_replays_only_while_nothing_but_islands_changed(cx: &mut TestAppContext) {
        let (root, ref mut cx) = cx.add_window_view(|window, cx| {
            window.replay_root(true);
            Root {
                page: cx.new(|_| Page(0)),
                count: cx.new(|_| Count(0)),
                shown: Vec::new(),
            }
        });
        let (page, count) = root.read_with(cx, |root, _| (root.page.clone(), root.count.clone()));
        cx.run_until_parked_with_frame();
        let mut last = (0, 0);
        let mut drawn = |cx: &mut gpui::VisualTestContext| {
            cx.run_until_parked_with_frame();
            let now = (
                root.read_with(cx, |root, _| root.shown.len()),
                page.read_with(cx, |page, _| page.0),
            );
            let was = std::mem::replace(&mut last, now);
            (now.0 - was.0, now.1 - was.1)
        };
        drawn(cx);

        page.update(cx, |_, cx| cx.notify());
        assert_eq!(drawn(cx), (0, 1), "an island");
        count.update(cx, |count, cx| {
            count.0 += 1;
            cx.notify();
        });
        assert_eq!(drawn(cx), (1, 0), "an entity the root read");
        assert_eq!(
            root.read_with(cx, |root, _| root.shown.last().copied()),
            Some(1)
        );
        root.update(cx, |_, cx| cx.notify());
        page.update(cx, |_, cx| cx.notify());
        assert_eq!(drawn(cx), (1, 1), "the root and an island");
        cx.update(|window, _| window.refresh());
        assert_eq!(drawn(cx), (1, 1), "a refresh");
        cx.update(|window, _| window.replay_root(false));
        page.update(cx, |_, cx| cx.notify());
        assert_eq!(
            drawn(cx),
            (1, 1),
            "an island while the root asks for every frame"
        );
    }
}
