//! Putting the scene of a frame together from the records painted for it. A frame keeps the scene
//! of the last one while what it drew anew, an island or a whole record at the top of the scene,
//! fits the slot of what stood there.

use std::sync::LazyLock;

use super::{frame_records::FrameRecordId, *};

/// How far around its bounds an island may come to paint before the scene has to be put together
/// anew. It has to cover what grows while it animates, such as the glow and the sweep around the
/// words of a song, which reach further than the island did as it first drew alone.
const ISLAND_ROOM: Pixels = px(96.);

/// Whether frames may keep the scene. `GPUI_KEEP_SCENE=0` puts it together anew every time, to find
/// out whether a wrong picture comes from keeping it.
static KEEPS_SCENE: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("GPUI_KEEP_SCENE").is_none_or(|value| value != "0"));

/// What the scene was put together from.
#[derive(Default)]
pub(super) struct Composing {
    /// The records at the top of the scene, in paint order.
    roots: Vec<FrameRecordId>,
    /// How many of `roots` this frame has painted into the last frame's scene, while that still
    /// stands. `None` once the scene is being put together anew.
    standing: Option<usize>,
    /// Whether something was painted at the top of the scene that no record holds.
    loose: bool,
    /// The islands drawn alone since the last root was painted, as their old and new records.
    redrawn: Vec<(FrameRecordId, FrameRecordId)>,
}

impl Window {
    /// Whether the window keeps its scene. Only one whose root replays can, so any other is spared
    /// the slots.
    fn keeps_scene(&self) -> bool {
        *KEEPS_SCENE && self.root_replay.replays()
    }

    /// Whether the frame paints something no record holds: what stands over the root, as `overlaid`
    /// says, or an overlay of gpui's own.
    fn paints_loose(&self, overlaid: bool) -> bool {
        #[allow(unused_mut)]
        let mut loose = overlaid;
        #[cfg(any(feature = "inspector", debug_assertions))]
        {
            loose |= self.inspector.is_some();
        }
        #[cfg(feature = "profiler")]
        {
            loose |= self.debug_frame_overlay.mode() != DebugFrameOverlayMode::Hidden;
        }
        loose
    }

    /// Starts the scene of a frame. `overlaid` says that a prompt, a tooltip or something dragged
    /// is painted over the root.
    pub(super) fn begin_scene(&mut self, overlaid: bool) {
        self.composing.redrawn.clear();
        let loose = self.paints_loose(overlaid);
        let was_loose = mem::replace(&mut self.composing.loose, loose);
        let (overscan, coarse) = self.scene_backdrops();
        let keeps = self.keeps_scene();
        let scene = &mut self.rendered_frame.scene;
        let stands = keeps
            && !loose
            && !was_loose
            && !self.refreshing
            && !self.composing.roots.is_empty()
            && scene.can_stand()
            && (scene.overscan, scene.coarse_backdrops) == (overscan, coarse);
        match stands {
            true => self.composing.standing = Some(0),
            false => self.clear_scene(),
        }
    }

    fn clear_scene(&mut self) {
        self.composing.standing = None;
        self.composing.roots.clear();
        self.rendered_frame.scene.clear();
        self.set_scene_backdrops();
    }

    /// Adds the record `id`, just painted at the top of the scene. `reused` says that nothing in
    /// it was drawn again but the islands noted with [`Self::note_redrawn`].
    pub(super) fn compose(&mut self, id: FrameRecordId, reused: bool) {
        let redrawn = mem::take(&mut self.composing.redrawn);
        if let Some(next) = self.composing.standing {
            let stands = self.composing.roots.get(next).is_some_and(|&root| {
                let Frame { records, scene, .. } = &mut self.rendered_frame;
                match reused && root == id {
                    true => redrawn
                        .iter()
                        .all(|&(old, new)| records.repaint_slot(old, new, scene)),
                    // Whatever is painted in this place goes where the last frame's went.
                    false => records.repaint_slot(root, id, scene),
                }
            });
            if stands {
                self.composing.roots[next] = id;
                self.composing.standing = Some(next + 1);
                return;
            }
            self.rebuild_scene(next);
        }
        let keeps = self.keeps_scene();
        let Frame { records, scene, .. } = &mut self.rendered_frame;
        match keeps {
            true => {
                self.composing.roots.push(id);
                records.flatten_root(id, scene);
            }
            false => records.flatten_record(id, scene),
        }
    }

    /// Puts the scene together anew from the first `count` roots of the last one.
    fn rebuild_scene(&mut self, count: usize) {
        let mut roots = mem::take(&mut self.composing.roots);
        roots.truncate(count);
        self.clear_scene();
        for &root in &roots {
            let Frame { records, scene, .. } = &mut self.rendered_frame;
            records.flatten_root(root, scene);
        }
        self.composing.roots = roots;
    }

    /// Notes that the island at `bounds` was drawn alone, into `new` in place of `old`.
    pub(super) fn note_redrawn(
        &mut self,
        old: FrameRecordId,
        new: FrameRecordId,
        bounds: Bounds<Pixels>,
    ) {
        if !self.keeps_scene() {
            return;
        }
        let room = bounds.dilate(ISLAND_ROOM).scale(self.scale_factor());
        self.rendered_frame.records.give_room(new, room);
        self.composing.redrawn.push((old, new));
    }

    /// Finishes the scene once everything in the frame has painted.
    pub(super) fn finish_scene(&mut self) {
        match self.composing.standing.take() {
            Some(count) if count == self.composing.roots.len() => {
                #[cfg(test)]
                self.assert_scene_stands();
            }
            Some(count) => {
                self.rebuild_scene(count);
                self.rendered_frame.scene.finish();
            }
            None => self.rendered_frame.scene.finish(),
        }
    }

    /// Asserts that the scene kept from the last frame draws what one put together anew would.
    #[cfg(test)]
    fn assert_scene_stands(&self) {
        let mut whole = Scene::default();
        for &root in &self.composing.roots {
            self.rendered_frame.records.flatten_record(root, &mut whole);
        }
        whole.finish();
        self.rendered_frame.scene.assert_draws_like(&whole);
    }

    /// Forgets what the scene was put together from, for a frame that is put together otherwise.
    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn forget_scene(&mut self) {
        self.composing = Composing::default();
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        self as gpui, Context, IntoElement, Render, Styled as _, TestAppContext, Window, div,
    };

    struct Page;

    impl Render for Page {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().bg(gpui::black())
        }
    }

    /// The slots a kept scene needs cost instructions on every frame, so a window that never
    /// keeps one must not get them.
    #[gpui::test]
    fn only_a_window_whose_root_replays_keeps_its_scene(cx: &mut TestAppContext) {
        for replays in [false, true] {
            let (_, ref mut cx) = cx.add_window_view(|window, _| {
                if replays {
                    window.replay_root();
                }
                Page
            });
            cx.run_until_parked_with_frame();
            cx.update(|window, _| {
                assert_eq!(!window.composing.roots.is_empty(), replays);
            });
        }
    }
}
