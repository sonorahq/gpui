use crate::taffy::{Place, Unrounded};
use crate::text_system::LineLayoutIndex;
use crate::window::a11y::A11yRecording;
use crate::window::frame_records::FrameRecordId;
use crate::window::movable::Movement;
use crate::{
    AnyElement, AnyView, App, AvailableSpace, Bounds, ContentMask, EntityId, GlobalElementId,
    LayoutId, Pixels, Size, TextStyle, Window,
};
use gpui_util::collections::FxHashSet;
use std::{ops::Range, rc::Rc};

struct ViewRecording {
    record: FrameRecordId,
    prepaint_layouts: (u64, Range<LineLayoutIndex>),
    paint_layouts: (u64, Range<LineLayoutIndex>),
    cache_key: ViewCacheKey,
    /// Reads from both phases, restored during prepaint replay so the window stays subscribed.
    accessed_entities: FxHashSet<EntityId>,
    /// `None` when it was recorded without a screen reader, which one coming on needs a render for.
    a11y: Option<A11yRecording>,
}

struct ViewCacheKey {
    bounds: Bounds<Pixels>,
    content_mask: ContentMask<Pixels>,
    text_style: TextStyle,
    rem_size: Pixels,
    /// Stored as bits so that a NaN opacity still matches itself.
    opacity_bits: u32,
    /// Where the view sat in its parent's layout before rounding, which moves the edges inside it
    /// without always moving its bounds.
    unrounded: Option<Unrounded>,
}

impl ViewCacheKey {
    /// Whether a view recorded under this key looks the same under `other`, leaving aside that
    /// it may have moved and what is around it may clip it elsewhere.
    fn draws_alike(&self, other: &Self) -> bool {
        self.bounds.size == other.bounds.size
            && self.text_style == other.text_style
            && self.rem_size == other.rem_size
            && self.opacity_bits == other.opacity_bits
            && match (&self.unrounded, &other.unrounded) {
                (Some(was), Some(now)) => was.lands_alike(now),
                (None, None) => true,
                _ => false,
            }
    }
}

/// What a cached view asks of its replay, see the methods of
/// [`ViewElement`](crate::ViewElement) by the same names.
#[derive(Clone, Default)]
pub(crate) struct CachedViewOptions {
    pub(crate) movable: bool,
    pub(crate) stale: bool,
    /// The view itself, for one that draws alone when notified.
    pub(crate) island: Option<AnyView>,
    pub(crate) stand: Stand,
}

/// What a cached view's subtree is laid out in place of.
#[derive(Clone, Default)]
pub(crate) enum Stand {
    /// Nothing: it is laid out as a root of its own.
    #[default]
    Alone,
    /// The node the view took in its parent's layout this frame.
    Node(LayoutId),
    /// The place that node had on an earlier frame, whose layout this frame reuses.
    Place(Rc<Place>),
}

impl Window {
    #[inline(never)]
    pub(crate) fn prepaint_view(
        &mut self,
        entity_id: EntityId,
        global_id: Option<&GlobalElementId>,
        bounds: Bounds<Pixels>,
        element: &mut Option<AnyElement>,
        options: CachedViewOptions,
        cx: &mut App,
        render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
    ) -> Option<AnyElement> {
        self.set_view_id(entity_id);
        self.with_rendered_view(entity_id, |window| {
            if let Some(mut element) = element.take() {
                window.note_notified(entity_id, bounds);
                element.prepaint(window, cx);
                return Some(element);
            }

            window.with_element_state_mut::<ViewRecording, _>(global_id.unwrap(), |slot, window| {
                let cache_key = ViewCacheKey {
                    bounds,
                    content_mask: window.content_mask(),
                    text_style: window.text_style(),
                    rem_size: window.rem_size(),
                    opacity_bits: window.element_opacity().to_bits(),
                    unrounded: match &options.stand {
                        Stand::Alone => None,
                        Stand::Node(layout_id) => window.layout_unrounded(*layout_id),
                        Stand::Place(place) => Some(place.unrounded()),
                    },
                };

                if let Some(recording) = slot.as_mut()
                    && window.rendered_frame.records.is_reusable(recording.record)
                    && recording.cache_key.draws_alike(&cache_key)
                    && window.outer_groups_match(recording.record)
                    && !options.stale
                    && !window.dirty_views.contains(&entity_id)
                    && !window.refreshing
                    && (recording.a11y.is_some() || !window.is_a11y_active())
                    && let Some(movement) =
                        window.replay_movement(recording, &cache_key, options.movable)
                    && let Some(islands) = window.dirty_islands(recording.record)
                {
                    window.note_view_cache(true);
                    if let Some(movement) = movement {
                        window.apply_movement(recording.record, movement);
                    }
                    // What it drew is still placed as it was rendered, which is what the next move
                    // has to be measured from.
                    let unrounded = recording.cache_key.unrounded.take();
                    recording.cache_key = ViewCacheKey {
                        unrounded,
                        ..cache_key
                    };
                    let focus_left = window.prepaint_islands(&islands, cx);
                    if window.a11y.is_active()
                        && let Some(a11y) = &recording.a11y
                    {
                        let shift = window.rendered_frame.records.shift(recording.record);
                        window.a11y.replay_prepaint(a11y, shift, window.focus);
                    }
                    let focused = window.rendered_frame.focus;
                    window.reuse_prepaint_record(recording.record);
                    if focus_left.is_some()
                        && focused.is_none()
                        && window.rendered_frame.focus == focus_left
                    {
                        window.rendered_frame.focus = None;
                    }
                    cx.replay_accessed_entities(&recording.accessed_entities);
                    window.replay_island_accesses(recording.record, cx);
                    window.note_island(global_id.unwrap(), recording.record, bounds, &options);
                    return None;
                }

                let changed = window.refreshing
                    || options.stale
                    || slot.as_ref().is_none_or(|recording| {
                        let was = &recording.cache_key;
                        was.bounds != cache_key.bounds
                            || was.content_mask != cache_key.content_mask
                            || !was.draws_alike(&cache_key)
                    });
                window.note_view_cache(false);
                window.note_notified(entity_id, bounds);
                window.note_repaint(entity_id, bounds);
                let layout_start = window.text_system.layout_index();
                let a11y_mark = window.a11y.mark();
                let (record, (element, accessed_entities)) = window.record_prepaint(|window| {
                    let placed = Some((entity_id, bounds));
                    window.with_movable(options.movable, placed, |window| {
                        window.drawing_asked(entity_id, changed, |window| {
                            cx.detect_accessed_entities(|cx| {
                                let mut element = render(window, cx);
                                window.prepaint_cached_root(
                                    &mut element,
                                    bounds,
                                    &options.stand,
                                    cx,
                                );
                                element
                            })
                        })
                    })
                });
                let prepaint_layouts = (
                    window.rendered_frame.records.generation(),
                    layout_start..window.text_system.layout_index(),
                );

                if let Some(was) = slot.as_ref() {
                    window
                        .rendered_frame
                        .records
                        .expect_like(record, was.record);
                }
                window.note_island(global_id.unwrap(), record, bounds, &options);
                *slot = Some(ViewRecording {
                    a11y: window.a11y.record_prepaint(a11y_mark),
                    record,
                    prepaint_layouts,
                    paint_layouts: (0, LineLayoutIndex::default()..LineLayoutIndex::default()),
                    cache_key,
                    accessed_entities,
                });
                Some(element)
            })
        })
    }

    #[inline(never)]
    pub(crate) fn paint_view(
        &mut self,
        entity_id: EntityId,
        cached: bool,
        movable: bool,
        global_id: Option<&GlobalElementId>,
        element: &mut Option<AnyElement>,
        cx: &mut App,
    ) {
        self.with_rendered_view(entity_id, |window| {
            if window.is_inspector_picking(cx) || !cached {
                element.as_mut().unwrap().paint(window, cx);
                return;
            }

            window.note_island_paint(global_id.unwrap());
            window.with_element_state_mut::<ViewRecording, _>(
                global_id.unwrap(),
                |recording, window| {
                    let recording = recording.as_mut().unwrap();
                    let opacity_bits = window.element_opacity().to_bits();

                    // Hover and drag-over styles use the current frame's hit test, which isn't
                    // known until prepaint finishes. Keep the opacity that actually produced the
                    // output and schedule a correction if replay used a different opacity.
                    if let Some(element) = element {
                        let layout_start = window.text_system.layout_index();
                        let a11y_mark = window.a11y.mark();
                        let accessed_entities = window.record_paint(recording.record, |window| {
                            window.with_movable(movable, None, |window| {
                                let ((), accessed_entities) =
                                    cx.detect_accessed_entities(|cx| element.paint(window, cx));
                                accessed_entities
                            })
                        });
                        window.a11y.record_paint(a11y_mark, &mut recording.a11y);
                        recording.accessed_entities.extend(accessed_entities);
                        recording.paint_layouts = (
                            window.rendered_frame.records.generation(),
                            layout_start..window.text_system.layout_index(),
                        );
                        recording.cache_key.opacity_bits = opacity_bits;
                    } else {
                        window.paint_islands(recording.record, cx);
                        if window.a11y.is_active()
                            && let Some(a11y) = &recording.a11y
                        {
                            window.a11y.replay_paint(a11y, window.focus);
                        }
                        window.reuse_paint_record(
                            recording.record,
                            &mut recording.prepaint_layouts,
                            &mut recording.paint_layouts,
                        );
                        window.rebind_reused_outer_groups(recording.record, cx);
                        if recording.cache_key.opacity_bits != opacity_bits {
                            window.request_animation_frame();
                        }
                    }
                },
            );
        });
    }

    /// Whether and how `recording` can be replayed for a view that draws alike under `key`:
    /// `Some(None)` where it stands, `Some(Some(_))` moved, and `None` when it has to render.
    fn replay_movement(
        &mut self,
        recording: &ViewRecording,
        key: &ViewCacheKey,
        movable: bool,
    ) -> Option<Option<Movement>> {
        let was = &recording.cache_key;
        if movable {
            return self.movement(recording.record, key.bounds.origin).map(Some);
        }
        let stands = was.bounds == key.bounds
            && was.content_mask == key.content_mask
            && !self.rendered_frame.records.is_moved(recording.record);
        if !stands {
            return None;
        }
        if self.movable_clip.is_none() {
            return Some(None);
        }
        self.hovers_alike_in_place(recording.record)
            .then_some(Some(Movement::NONE))
    }

    /// Lays out and prepaints what a cached view rendered. Laid out in place of the view's own
    /// node, the subtree rounds every edge where it would round drawn inline. Its layout then
    /// already holds the node's place, so it is offset only as far as the parent was.
    fn prepaint_cached_root(
        &mut self,
        element: &mut AnyElement,
        bounds: Bounds<Pixels>,
        stand: &Stand,
        cx: &mut App,
    ) {
        let space = Size::<AvailableSpace>::from(bounds.size);
        let origin = match stand {
            Stand::Alone => bounds.origin,
            Stand::Node(layout_id) => {
                let root = element.request_layout(self, cx);
                self.stand_in(root, *layout_id);
                self.element_offset()
            }
            Stand::Place(place) => {
                let root = element.request_layout(self, cx);
                self.stand_in_place(root, place);
                self.element_offset()
            }
        };
        element.layout_as_root(space, self, cx);
        element.prepaint_at(origin, self, cx);
    }
}
