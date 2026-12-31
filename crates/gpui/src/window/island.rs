//! Islands: cached views that draw alone when they are notified. The cached views around a dirty
//! island are not dirtied by it. The frame reuses what they recorded, and the island is drawn
//! again into the place its own record had among theirs. See
//! [`ViewElement::island`](crate::ViewElement::island).

use super::{
    frame_records::{Cursor, FrameRecordId},
    replay::{CachedViewOptions, Stand},
    *,
};
use crate::{key_dispatch::DispatchTree, view::render_view};

/// The islands the window holds, and what is under way with them.
#[derive(Default)]
pub(super) struct Islands {
    drawn: FxHashMap<GlobalElementId, Island>,
    /// The islands prepainted alone this frame, until they are painted.
    pending: Vec<Pending>,
    /// How many elements are being drawn that no island inside can be drawn alone under.
    blocked: usize,
}

/// What drawing an island alone needs from the last frame that drew it in place.
struct Island {
    view: AnyView,
    record: FrameRecordId,
    bounds: Bounds<Pixels>,
    /// Whether what it draws can be replayed moved, which takes recording it for that.
    movable: bool,
    stand: Stand,
    prepaint: Rc<DrawContext>,
    /// `None` until the island has painted.
    paint: Option<Rc<DrawContext>>,
    /// The entities the island read when it was last drawn alone, which the views around it do
    /// not know of.
    accessed_entities: FxHashSet<EntityId>,
}

struct Pending {
    id: GlobalElementId,
    /// The record the island had before.
    old: FrameRecordId,
    element: AnyElement,
}

/// The state of the window an island was drawn in, which the views around it set up on their way
/// down.
struct DrawContext {
    dispatch_node: Option<DispatchNodeId>,
    element_id_stack: ElementIdStack,
    text_style_stack: Vec<TextStyleRefinement>,
    rem_size: Pixels,
    /// Only read in prepaint.
    element_offset: Point<Pixels>,
    content_mask: ContentMask<Pixels>,
    snapped: bool,
    element_opacity: f32,
    image_cache_stack: Vec<AnyImageCache>,
    past_edges: effects::PastEdges,
}

/// The state of the window a [`DrawContext`] replaced, put back once the island is drawn.
struct Saved {
    cursor: Cursor,
    dispatch_node: Option<DispatchNodeId>,
    element_id_stack: ElementIdStack,
    text_style_stack: Vec<TextStyleRefinement>,
    rem_size_override_stack: SmallVec<[Pixels; 8]>,
    element_offset_stack: Vec<Point<Pixels>>,
    content_mask_stack: Vec<ContentMask<Pixels>>,
    group_hover: SmallVec<[(SharedString, u32, bool); 2]>,
    snapped: bool,
    element_opacity: f32,
    image_cache_stack: Vec<AnyImageCache>,
    past_edges: effects::PastEdges,
}

impl DrawContext {
    fn capture(window: &Window) -> Self {
        Self {
            dispatch_node: window.rendered_frame.dispatch_tree.active_node_id(),
            element_id_stack: window.element_id_stack.clone(),
            text_style_stack: window.text_style_stack.clone(),
            rem_size: window.rem_size(),
            element_offset: match window.invalidator.phase() {
                DrawPhase::Prepaint => window.element_offset(),
                _ => Point::default(),
            },
            content_mask: window.content_mask(),
            snapped: window.snapping.snapped,
            element_opacity: window.element_opacity,
            image_cache_stack: window.image_cache_stack.clone(),
            past_edges: window.backdrops.past_edges(),
        }
    }

    /// Puts the window in this state, drawing into `record`.
    fn enter(&self, record: FrameRecordId, window: &mut Window) -> Saved {
        let dispatch_node = window.rendered_frame.dispatch_tree.active_node_id();
        window.set_active_dispatch_node(self.dispatch_node);
        Saved {
            cursor: window.rendered_frame.records.enter(record),
            dispatch_node,
            element_id_stack: mem::replace(
                &mut window.element_id_stack,
                self.element_id_stack.clone(),
            ),
            text_style_stack: mem::replace(
                &mut window.text_style_stack,
                self.text_style_stack.clone(),
            ),
            rem_size_override_stack: mem::replace(
                &mut window.rem_size_override_stack,
                SmallVec::from_iter([self.rem_size]),
            ),
            element_offset_stack: mem::replace(
                &mut window.element_offset_stack,
                vec![self.element_offset],
            ),
            content_mask_stack: mem::replace(
                &mut window.content_mask_stack,
                vec![self.content_mask],
            ),
            group_hover: mem::take(&mut window.prepaint_group_hover),
            snapped: mem::replace(&mut window.snapping.snapped, self.snapped),
            element_opacity: mem::replace(&mut window.element_opacity, self.element_opacity),
            image_cache_stack: mem::replace(
                &mut window.image_cache_stack,
                self.image_cache_stack.clone(),
            ),
            past_edges: window.backdrops.replace_past_edges(self.past_edges),
        }
    }
}

impl Saved {
    fn restore(self, window: &mut Window) {
        window.rendered_frame.records.leave(self.cursor);
        window.set_active_dispatch_node(self.dispatch_node);
        window.element_id_stack = self.element_id_stack;
        window.text_style_stack = self.text_style_stack;
        window.rem_size_override_stack = self.rem_size_override_stack;
        window.element_offset_stack = self.element_offset_stack;
        window.content_mask_stack = self.content_mask_stack;
        window.prepaint_group_hover = self.group_hover;
        window.snapping.snapped = self.snapped;
        window.element_opacity = self.element_opacity;
        window.image_cache_stack = self.image_cache_stack;
        window.backdrops.replace_past_edges(self.past_edges);
    }
}

impl Islands {
    /// Whether a notify of the view drawn at `node` stops there, since it can be drawn without the
    /// views around it. The same view may stand elsewhere in the window as no island.
    pub(super) fn stand_at(&self, node: DispatchNodeId) -> bool {
        self.drawn
            .values()
            .any(|island| island.prepaint.dispatch_node == Some(node))
    }

    /// Whether the view drawn at `node` is an island or nested in one.
    pub(super) fn hold(&self, node: DispatchNodeId, tree: &DispatchTree) -> bool {
        tree.ancestors(node).any(|node| self.stand_at(node))
    }

    /// Forgets the islands the frame left out and what it prepainted without painting.
    pub(super) fn finish_frame(&mut self, records: &FrameRecords) {
        self.pending.clear();
        self.drawn
            .retain(|_, island| records.get(island.record).is_some());
    }
}

impl Window {
    /// Draws what `f` draws without islands of its own, since what holds it is not drawn again
    /// on its own when the views around it are reused.
    pub(super) fn without_islands<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.islands.blocked += 1;
        let result = f(self);
        self.islands.blocked -= 1;
        result
    }

    /// Notes the cached view `id`, prepainted into `record` in place, as an island when its
    /// `options` make it one.
    pub(super) fn note_island(
        &mut self,
        id: &GlobalElementId,
        record: FrameRecordId,
        bounds: Bounds<Pixels>,
        options: &CachedViewOptions,
    ) {
        let place = match &options.stand {
            _ if self.islands.blocked > 0 || self.movable_clip.is_some() => None,
            Stand::Node(node) => self
                .layout_engine
                .as_ref()
                .and_then(|engine| engine.place(*node))
                .map(Rc::new),
            Stand::Place(place) => Some(place.clone()),
            Stand::Alone => None,
        };
        let (Some(view), Some(place)) = (&options.island, place) else {
            if !self.islands.drawn.is_empty() {
                self.islands.drawn.remove(id);
            }
            return;
        };
        let island = Island {
            view: view.clone(),
            record,
            bounds,
            movable: options.movable,
            stand: Stand::Place(place),
            prepaint: Rc::new(DrawContext::capture(self)),
            paint: None,
            accessed_entities: FxHashSet::default(),
        };
        self.islands.drawn.insert(id.clone(), island);
    }

    /// Notes the state of the window the island `id` is about to paint in, if it is one.
    pub(super) fn note_island_paint(&mut self, id: &GlobalElementId) {
        if !self.islands.drawn.contains_key(id) {
            return;
        }
        let context = Rc::new(DrawContext::capture(self));
        if let Some(island) = self.islands.drawn.get_mut(id) {
            island.paint = Some(context);
        }
    }

    /// The dirty islands to draw when `record` is reused, or `None` when one of them can only be
    /// drawn with the views around it. An island inside another dirty one is left to that one.
    pub(super) fn dirty_islands(
        &self,
        record: FrameRecordId,
    ) -> Option<SmallVec<[GlobalElementId; 2]>> {
        let mut dirty = SmallVec::<[(&GlobalElementId, &Island); 2]>::new();
        for (id, island) in &self.islands.drawn {
            if !self.dirty_views.contains(&island.view.entity_id())
                || !self.rendered_frame.records.is_inside(island.record, record)
            {
                continue;
            }
            // The masks an island was drawn in reach past the window's edges as far as it drew
            // past them then, which only a render around it can carry out anew.
            let past_edges = self.backdrops.overscan();
            let paint = island.paint.as_ref()?;
            // The accessibility tree is built in drawing order, which an island drawn alone
            // has no place in.
            if self.is_a11y_active()
                || !self.rendered_frame.records.can_splice(island.record)
                || paint.past_edges.overscan() != past_edges
                || island.prepaint.past_edges.overscan() != past_edges
            {
                return None;
            }
            dirty.push((id, island));
        }
        let outermost = dirty.iter().filter(|(_, island)| {
            !dirty.iter().any(|(_, around)| {
                self.rendered_frame
                    .records
                    .is_inside(island.record, around.record)
            })
        });
        Some(outermost.map(|(id, _)| (*id).clone()).collect())
    }

    /// Renders and prepaints `islands` where they stand among records the frame is about to
    /// reuse. Answers the focus that left one of them, which the reuse cannot tell.
    pub(super) fn prepaint_islands(
        &mut self,
        islands: &[GlobalElementId],
        cx: &mut App,
    ) -> Option<FocusId> {
        let mut focus_left = None;
        for id in islands {
            let Some(island) = self.islands.drawn.get(id) else {
                continue;
            };
            let (view, old, bounds, context, paint) = (
                island.view.clone(),
                island.record,
                island.bounds,
                island.prepaint.clone(),
                island.paint.clone(),
            );
            let Some(parent) = self.rendered_frame.records.parent(old) else {
                continue;
            };
            let options = CachedViewOptions {
                stand: island.stand.clone(),
                island: Some(view.clone()),
                movable: island.movable,
                ..CachedViewOptions::default()
            };
            let had_focus = self.focus.filter(|&focus| {
                let frame = &self.rendered_frame;
                frame
                    .records
                    .first_dispatch_node(old)
                    .is_some_and(|node| frame.dispatch_tree.focus_is_within(focus, node))
            });
            // The reuse around the island finds its deferred draws along with the others.
            let deferred = self.rendered_frame.active_deferred_draws.len();
            let saved = context.enter(parent, self);
            let (element, accessed_entities) = cx.detect_accessed_entities(|cx| {
                self.prepaint_view(
                    view.entity_id(),
                    Some(id),
                    bounds,
                    &mut None,
                    options,
                    cx,
                    &mut |window, cx| render_view(view.clone(), window, cx),
                )
            });
            self.rendered_frame.records.splice_prepaint(old);
            saved.restore(self);
            self.rendered_frame.active_deferred_draws.truncate(deferred);
            if self.rendered_frame.focus.is_none() {
                focus_left = focus_left.or(had_focus);
            }
            if let Some(island) = self.islands.drawn.get_mut(id) {
                island.paint = paint;
                island.accessed_entities = accessed_entities;
            }
            if let Some(element) = element {
                self.islands.pending.push(Pending {
                    id: id.clone(),
                    old,
                    element,
                });
            }
        }
        focus_left
    }

    /// Paints the islands [`Self::prepaint_islands`] prepainted inside `record`. Call it before
    /// the paint of `record` is reused.
    pub(super) fn paint_islands(&mut self, record: FrameRecordId, cx: &mut App) {
        if self.islands.pending.is_empty() {
            return;
        }
        let pending = mem::take(&mut self.islands.pending);
        for pending in pending {
            let Pending { id, old, element } = pending;
            let Some(island) = self.islands.drawn.get(&id) else {
                continue;
            };
            let new = island.record;
            if !self.rendered_frame.records.is_inside(new, record) {
                self.islands.pending.push(Pending { id, old, element });
                continue;
            }
            let (view, bounds) = (island.view.entity_id(), island.bounds);
            let movable = island.movable;
            let (Some(context), Some(parent)) = (
                island.paint.clone(),
                self.rendered_frame.records.parent(new),
            ) else {
                continue;
            };
            let saved = context.enter(parent, self);
            let ((), accessed_entities) = cx.detect_accessed_entities(|cx| {
                self.paint_view(view, true, movable, Some(&id), &mut Some(element), cx)
            });
            self.rendered_frame.records.splice_paint(old);
            saved.restore(self);
            self.note_redrawn(old, new, bounds);
            if let Some(island) = self.islands.drawn.get_mut(&id) {
                island.accessed_entities.extend(accessed_entities);
            }
            // Only the views around the island know the group it looked up.
            if self.rendered_frame.records.reads_outer_groups(new) {
                self.islands.drawn.remove(&id);
                self.on_next_frame(|window, _| window.refresh());
            }
        }
    }

    /// Has the island `view` render this frame, as if it had been notified before the frame
    /// began, and answers whether it will. Call it while drawing, from the view that decides
    /// what the island draws, before the cached views around the island are prepainted. It
    /// answers false, and does nothing, for a view the last frame did not draw as an island
    /// wherever it drew it, and the cached views around it then have to render. See
    /// [`ViewElement::island`](crate::ViewElement::island).
    pub fn redraw_island_now(&mut self, view: EntityId) -> bool {
        let nodes = self.rendered_frame.dispatch_tree.view_nodes(view);
        let contained = !nodes.is_empty() && nodes.iter().all(|&node| self.islands.stand_at(node));
        if contained {
            self.dirty_views.insert(view);
            self.asked.add(view);
        }
        contained
    }

    /// Subscribes the window to what the islands inside the reused `record` read when they were
    /// last drawn alone.
    pub(super) fn replay_island_accesses(&self, record: FrameRecordId, cx: &mut App) {
        for island in self.islands.drawn.values() {
            if !island.accessed_entities.is_empty()
                && self.rendered_frame.records.is_inside(island.record, record)
            {
                cx.replay_accessed_entities(&island.accessed_entities);
            }
        }
    }

    fn set_active_dispatch_node(&mut self, node: Option<DispatchNodeId>) {
        let tree = &mut self.rendered_frame.dispatch_tree;
        match node {
            Some(node) => tree.set_active_node(node),
            None => {
                while tree.active_node_id().is_some() {
                    tree.pop_node();
                }
            }
        }
    }
}
