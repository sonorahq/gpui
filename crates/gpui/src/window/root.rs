//! Replaying the root view of a window while only islands in it changed.

use super::{island::Islands, *};
use crate::{StyleRefinement, key_dispatch::DispatchTree};

/// Whether the root view of a window may be replayed.
#[derive(Default)]
pub(super) struct RootReplay {
    /// Whether the window opted in with [`Window::replay_root`]. Any other draws its root uncached.
    replays: bool,
    /// Whether something in the last frame asked for the root to render the next one.
    claimed: bool,
}

impl RootReplay {
    /// Whether the window opted in, and so expects its root to be drawn in parts.
    pub(super) fn replays(&self) -> bool {
        self.replays
    }

    /// Whether the root has to render the next frame, from the entities `notified` since the last
    /// one. It replays when each of them draws alone inside it. Uses up the claim, so ask once for
    /// each frame.
    pub(super) fn has_to_render(
        &mut self,
        notified: &FxHashSet<EntityId>,
        tree: &DispatchTree,
        islands: &Islands,
    ) -> bool {
        let claimed = mem::take(&mut self.claimed);
        !self.replays
            || claimed
            || notified.is_empty()
            || !notified.iter().all(|&entity| {
                let nodes = tree.view_nodes(entity);
                !nodes.is_empty() && nodes.iter().all(|&node| islands.hold(node, tree))
            })
    }
}

impl Window {
    /// Has the root view replay what it drew on every frame where all that was notified are
    /// islands and views nested in them. See [`ViewElement::island`](crate::ViewElement::island).
    /// Call it once, when the window is made.
    ///
    /// Any other notify still renders the root, of an entity that is no view too, so the root may
    /// read entities it does not observe. Whatever in the root has to run with the next frame
    /// calls [`Self::keep_root_drawing`].
    pub fn replay_root(&mut self) {
        self.root_replay.replays = true;
    }

    /// Has the root view render the next frame, whatever changes in it. The claim lasts for that
    /// one frame, so what needs the root for longer makes it again each time it draws. A view that
    /// is replayed itself makes no claim. It asks for no frame of its own.
    pub fn keep_root_drawing(&mut self) {
        self.root_replay.claimed = true;
    }

    /// The element that draws the root view this frame.
    pub(super) fn root_element(&self) -> AnyElement {
        let root = self.root.clone().expect("a window that draws has a root");
        match self.root_replay.replays {
            true => root
                .cached(StyleRefinement::default().size_full())
                .into_any_element(),
            false => root.into_any_element(),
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
            window.replay_root();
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
        cx.update(|window, _| {
            window.keep_root_drawing();
            window.keep_root_drawing();
        });
        page.update(cx, |_, cx| cx.notify());
        assert_eq!(drawn(cx), (1, 1), "an island under a claim on the root");
        page.update(cx, |_, cx| cx.notify());
        assert_eq!(drawn(cx), (0, 1), "an island once the claim is used up");
        cx.update(|window, _| {
            window.keep_root_drawing();
            window.refresh();
        });
        assert_eq!(drawn(cx), (1, 1), "a refresh under a claim");
        page.update(cx, |_, cx| cx.notify());
        assert_eq!(drawn(cx), (0, 1), "an island after it");
    }
}
