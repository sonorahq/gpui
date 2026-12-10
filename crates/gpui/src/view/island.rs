//! Islands: cached views that draw alone when they are notified. The cached views around a dirty
//! island are not dirtied by it. They replay what they drew last frame in runs, and the island
//! is rendered again in the hole its own output left between them. See
//! [`ViewElement::island`](super::ViewElement::island).

use std::{mem, ops::Range, rc::Rc};

use gpui_util::collections::FxHashSet;
use smallvec::SmallVec;

use super::{AnyView, ViewElementState, render_view};
use crate::{
    AnyImageCache, App, AvailableSpace, ContentMask, DevicePixels, EntityId, GlobalElementId,
    PaintIndex, Pixels, Point, PrepaintStateIndex, Size, TextStyleRefinement, Window,
    key_dispatch::SplicedReuse,
    taffy::{Place, ScopeRun},
    window::ElementIdStack,
};

/// What drawing an island alone needs from the last frame that drew it in place, or carried it
/// through a replay of the views around it.
#[derive(Clone)]
pub(crate) struct IslandRecord {
    view: AnyView,
    global_id: GlobalElementId,
    /// The cached views around the island, outermost first, with their global ids.
    chain: Rc<[(EntityId, GlobalElementId)]>,
    /// The state of the window the island prepainted in.
    prepaint: DrawContext,
    /// Where the island stood in the layout of the views around it.
    place: Place,
    /// The state of the window the island painted in, `None` until it has painted.
    paint: Option<DrawContext>,
}

/// The state of the window an element was drawn in, which the views around it set up on their
/// way down and a replay of them does not.
#[derive(Clone)]
struct DrawContext {
    element_id_stack: ElementIdStack,
    text_style_stack: Vec<TextStyleRefinement>,
    rem_size: Pixels,
    /// Only read in prepaint.
    element_offset: Point<Pixels>,
    content_mask: Option<ContentMask<Pixels>>,
    pixel_snapping: bool,
    element_opacity: f32,
    overscan_suppressed: usize,
    image_cache_stack: Vec<AnyImageCache>,
    /// How far past its edges the window drew, which the masks of elements reaching an edge
    /// were carried out to.
    overscan: Size<DevicePixels>,
}

/// The state of the window a [`DrawContext`] replaced, put back once the island is drawn.
struct Saved {
    element_id_stack: ElementIdStack,
    text_style_stack: Vec<TextStyleRefinement>,
    rem_size_override_stack: SmallVec<[Pixels; 8]>,
    element_offset_stack: Vec<Point<Pixels>>,
    content_mask_stack: Vec<ContentMask<Pixels>>,
    pixel_snapping: bool,
    element_opacity: f32,
    overscan_suppressed: usize,
    image_cache_stack: Vec<AnyImageCache>,
}

/// How a cached view that holds dirty islands replays: the views inside it to draw or replay
/// around in turn, in the order it drew them, and last frame's output between them replayed.
pub(crate) struct Splice {
    holes: Vec<Hole>,
}

/// A view inside a replaying view that is not replayed with the rest.
struct Hole {
    entity: EntityId,
    global_id: GlobalElementId,
    /// What the view recorded last frame, which the replay leaves out.
    prepaint: Range<PrepaintStateIndex>,
    paint: Range<PaintIndex>,
    kind: HoleKind,
}

enum HoleKind {
    /// A dirty island, rendered again.
    Island,
    /// A cached view holding dirty islands of its own, replayed around them.
    Around(Splice),
}

impl DrawContext {
    /// The state of the window now. Its element offset is only read in `prepaint`.
    fn capture(window: &Window, prepaint: bool) -> Self {
        Self {
            element_id_stack: window.element_id_stack.clone(),
            text_style_stack: window.text_style_stack.clone(),
            rem_size: window.rem_size(),
            element_offset: match prepaint {
                true => window.element_offset(),
                false => Point::default(),
            },
            content_mask: window.content_mask_stack.last().copied(),
            pixel_snapping: window.pixel_snapping,
            element_opacity: window.element_opacity,
            overscan_suppressed: window.overscan_suppressed,
            image_cache_stack: window.image_cache_stack.clone(),
            overscan: window.backdrop_overscan,
        }
    }

    /// Puts the window in this state, answering what to put back.
    fn enter(&self, window: &mut Window) -> Saved {
        let mut rem = SmallVec::new();
        rem.push(self.rem_size);
        Saved {
            element_id_stack: mem::replace(
                &mut window.element_id_stack,
                self.element_id_stack.clone(),
            ),
            text_style_stack: mem::replace(
                &mut window.text_style_stack,
                self.text_style_stack.clone(),
            ),
            rem_size_override_stack: mem::replace(&mut window.rem_size_override_stack, rem),
            element_offset_stack: mem::replace(
                &mut window.element_offset_stack,
                vec![self.element_offset],
            ),
            content_mask_stack: mem::replace(
                &mut window.content_mask_stack,
                self.content_mask.into_iter().collect(),
            ),
            pixel_snapping: mem::replace(&mut window.pixel_snapping, self.pixel_snapping),
            element_opacity: mem::replace(&mut window.element_opacity, self.element_opacity),
            overscan_suppressed: mem::replace(
                &mut window.overscan_suppressed,
                self.overscan_suppressed,
            ),
            image_cache_stack: mem::replace(
                &mut window.image_cache_stack,
                self.image_cache_stack.clone(),
            ),
        }
    }
}

impl Saved {
    fn restore(self, window: &mut Window) {
        window.element_id_stack = self.element_id_stack;
        window.text_style_stack = self.text_style_stack;
        window.rem_size_override_stack = self.rem_size_override_stack;
        window.element_offset_stack = self.element_offset_stack;
        window.content_mask_stack = self.content_mask_stack;
        window.pixel_snapping = self.pixel_snapping;
        window.element_opacity = self.element_opacity;
        window.overscan_suppressed = self.overscan_suppressed;
        window.image_cache_stack = self.image_cache_stack;
    }
}

/// Lists the cached views of the last frame's islands and the views around them, whose recorded
/// ranges a replay has to carry along. Call it once a frame, before drawing.
pub(crate) fn collect_chains(window: &mut Window) {
    window.island_chains.clear();
    let mut seen = FxHashSet::default();
    for (island, record) in &window.rendered_frame.islands {
        for (entity, global_id) in record
            .chain
            .iter()
            .chain(std::iter::once(&(*island, record.global_id.clone())))
        {
            if seen.insert(*entity) {
                window.island_chains.push((*entity, global_id.clone()));
            }
        }
    }
}

/// Whether a replay of the cached view `entity` may carry islands along with it.
pub(super) fn on_chain(window: &Window, entity: EntityId) -> bool {
    window
        .island_chains
        .iter()
        .any(|(chained, _)| *chained == entity)
}

/// Notes the island `view`, laid out at `layout_id`, as this frame prepaints it in place. Call it
/// from inside its prepaint, where the window holds the state the views around it set up.
pub(super) fn record_prepaint(
    window: &mut Window,
    view: &AnyView,
    global_id: &GlobalElementId,
    layout_id: crate::LayoutId,
) {
    if window.island_blocked > 0 || window.a11y.is_active() {
        return;
    }
    let Some(place) = window.layout_place(layout_id) else {
        return;
    };
    let record = IslandRecord {
        view: view.clone(),
        global_id: global_id.clone(),
        chain: window.island_path.iter().cloned().collect(),
        prepaint: DrawContext::capture(window, true),
        place,
        paint: None,
    };
    window.next_frame.islands.insert(view.entity_id(), record);
}

/// Notes the state of the window the island `entity` paints in. Call it from inside its paint.
pub(super) fn record_paint(window: &mut Window, entity: EntityId) {
    if !window.next_frame.islands.contains_key(&entity) {
        return;
    }
    let context = DrawContext::capture(window, false);
    if let Some(record) = window.next_frame.islands.get_mut(&entity) {
        record.paint = Some(context);
    }
}

/// How the cached view `holder`, which recorded `prepaint` and `paint` last frame, can replay
/// around the dirty islands it holds, or `None` when it has to render.
pub(super) fn plan(
    window: &Window,
    holder: EntityId,
    prepaint: &Range<PrepaintStateIndex>,
    paint: &Range<PaintIndex>,
) -> Option<Splice> {
    if window.a11y.is_active() || window.island_blocked > 0 {
        return None;
    }
    let last = window.drawn_frames.checked_sub(1)?;
    let mut holes: Vec<Hole> = Vec::new();
    for (island, record) in &window.rendered_frame.islands {
        if !window.dirty_views.contains(island) {
            continue;
        }
        let Some(at) = record
            .chain
            .iter()
            .position(|(entity, _)| *entity == holder)
        else {
            continue;
        };
        let (child, global_id) = match record.chain.get(at + 1) {
            Some((entity, global_id)) => (*entity, global_id.clone()),
            None => (*island, record.global_id.clone()),
        };
        if holes.iter().any(|hole| hole.entity == child) {
            continue;
        }
        let state = peek_state(window, &global_id)?;
        if state.frame != last
            || state.painted != Some(last)
            || !PrepaintStateIndex::within(&state.prepaint_range, prepaint)
            || !PaintIndex::within(&state.paint_range, paint)
        {
            return None;
        }
        let kind = match window.dirty_views.contains(&child) {
            true => {
                let record = window.rendered_frame.islands.get(&child)?;
                // The masks an island was drawn in reach past the window's edges as far as it
                // drew past them then, which only a render around it can carry out anew.
                let overscan = window.backdrop_overscan;
                if record
                    .paint
                    .as_ref()
                    .is_none_or(|paint| paint.overscan != overscan)
                    || record.prepaint.overscan != overscan
                    || state.cache_key.bounds.size != record.place.bounds().size
                {
                    return None;
                }
                HoleKind::Island
            }
            false => HoleKind::Around(plan(
                window,
                child,
                &state.prepaint_range,
                &state.paint_range,
            )?),
        };
        holes.push(Hole {
            entity: child,
            global_id,
            prepaint: state.prepaint_range.clone(),
            paint: state.paint_range.clone(),
            kind,
        });
    }
    if holes.is_empty() {
        return None;
    }
    holes.sort_by_key(|hole| hole.prepaint.start.dispatch_tree_index());
    let ordered = holes.windows(2).all(|pair| {
        PrepaintStateIndex::within(
            &(pair[0].prepaint.end.clone()..pair[1].prepaint.start.clone()),
            prepaint,
        ) && PaintIndex::within(
            &(pair[0].paint.end.clone()..pair[1].paint.start.clone()),
            paint,
        )
    });
    ordered.then_some(Splice { holes })
}

/// The layout nodes the dirty islands of `splice` requested when they last rendered, which they
/// request again as they render in their holes. Call it before [`splice_prepaint`].
pub(super) fn layout_scopes(window: &Window, splice: &Splice) -> Vec<ScopeRun> {
    let mut scopes = Vec::new();
    collect_layout_scopes(window, splice, &mut scopes);
    scopes
}

fn collect_layout_scopes(window: &Window, splice: &Splice, scopes: &mut Vec<ScopeRun>) {
    for hole in &splice.holes {
        match &hole.kind {
            HoleKind::Island => {
                if let Some(state) = peek_state(window, &hole.global_id) {
                    scopes.extend_from_slice(&state.layout_scopes);
                }
            }
            HoleKind::Around(inner) => collect_layout_scopes(window, inner, scopes),
        }
    }
}

/// Prepaints a view that recorded `outer` last frame by replaying it around the holes of
/// `splice`, rendering the dirty islands among them again.
pub(super) fn splice_prepaint(
    window: &mut Window,
    cx: &mut App,
    outer: &Range<PrepaintStateIndex>,
    splice: &Splice,
    reuse: &mut SplicedReuse,
) {
    let mut cursor = outer.start.clone();
    for hole in &splice.holes {
        prepaint_run(window, cursor..hole.prepaint.start.clone(), reuse);
        match &hole.kind {
            HoleKind::Island => render_island(window, cx, hole),
            HoleKind::Around(inner) => {
                window.with_element_state::<ViewElementState, _>(
                    &hole.global_id,
                    |state, window| {
                        let mut state = state.expect("a planned hole has a state");
                        let start = window.prepaint_index();
                        splice_prepaint(window, cx, &hole.prepaint, inner, reuse);
                        state.prepaint_range = start..window.prepaint_index();
                        state.frame = window.drawn_frames;
                        cx.entities
                            .extend_accessed(state.accessed_entities.iter().copied());
                        ((), state)
                    },
                );
            }
        }
        cursor = hole.prepaint.end.clone();
    }
    prepaint_run(window, cursor..outer.end.clone(), reuse);
}

/// Paints a view replayed by [`splice_prepaint`], which recorded `outer` last frame.
pub(super) fn splice_paint(
    window: &mut Window,
    cx: &mut App,
    outer: &Range<PaintIndex>,
    splice: &Splice,
) {
    let mut cursor = outer.start.clone();
    for hole in &splice.holes {
        paint_run(window, cursor..hole.paint.start.clone());
        match &hole.kind {
            HoleKind::Island => paint_island(window, cx, hole),
            HoleKind::Around(inner) => {
                window.with_element_state::<ViewElementState, _>(
                    &hole.global_id,
                    |state, window| {
                        let mut state = state.expect("a planned hole has a state");
                        let start = window.paint_index();
                        splice_paint(window, cx, &hole.paint, inner);
                        state.paint_range = start..window.paint_index();
                        state.painted = Some(window.drawn_frames);
                        ((), state)
                    },
                );
            }
        }
        cursor = hole.paint.end.clone();
    }
    paint_run(window, cursor..outer.end.clone());
}

/// Moves the ranges the views on island chains recorded inside `run` along with the run, which
/// last frame recorded from `run.start` and this frame from `to`, and carries the islands among
/// them into this frame.
pub(super) fn carry_prepaint(
    window: &mut Window,
    run: &Range<PrepaintStateIndex>,
    to: &PrepaintStateIndex,
) {
    let Some(last) = window.drawn_frames.checked_sub(1) else {
        return;
    };
    if window.island_chains.is_empty() || !run.start.same_generation(to) {
        return;
    }
    let now = window.drawn_frames;
    let chains = mem::take(&mut window.island_chains);
    for (entity, global_id) in &chains {
        let Some(state) = rendered_state(window, global_id) else {
            continue;
        };
        if state.frame != last || !PrepaintStateIndex::within(&state.prepaint_range, run) {
            continue;
        }
        state.prepaint_range = state.prepaint_range.start.moved(&run.start, to)
            ..state.prepaint_range.end.moved(&run.start, to);
        state.frame = now;
        if let Some(record) = window.rendered_frame.islands.get(entity) {
            let record = record.clone();
            window.next_frame.islands.insert(*entity, record);
        }
    }
    window.island_chains = chains;
}

/// [`carry_prepaint`] for the paint ranges, of a run of paint last frame recorded from
/// `run.start` and this frame from `to`.
pub(super) fn carry_paint(window: &mut Window, run: &Range<PaintIndex>, to: &PaintIndex) {
    let Some(last) = window.drawn_frames.checked_sub(1) else {
        return;
    };
    if window.island_chains.is_empty() || !run.start.same_generation(to) {
        return;
    }
    let now = window.drawn_frames;
    let chains = mem::take(&mut window.island_chains);
    for (_, global_id) in &chains {
        let Some(state) = rendered_state(window, global_id) else {
            continue;
        };
        if state.painted != Some(last) || !PaintIndex::within(&state.paint_range, run) {
            continue;
        }
        state.paint_range = state.paint_range.start.moved(&run.start, to)
            ..state.paint_range.end.moved(&run.start, to);
        state.painted = Some(now);
    }
    window.island_chains = chains;
}

/// Replays last frame's prepaint in `run` as one run of a spliced replay.
fn prepaint_run(window: &mut Window, run: Range<PrepaintStateIndex>, reuse: &mut SplicedReuse) {
    let start = window.prepaint_index();
    window.reuse_prepaint_run(run.clone(), reuse);
    carry_prepaint(window, &run, &start);
}

/// Replays last frame's paint in `run` as one run of a spliced replay.
fn paint_run(window: &mut Window, run: Range<PaintIndex>) {
    let start = window.paint_index();
    window.reuse_paint(run.clone(), None);
    carry_paint(window, &run, &start);
}

/// Renders the dirty island of `hole` and prepaints it where it stood last frame, in the state
/// of the window it prepainted in then, keeping the element for its paint.
fn render_island(window: &mut Window, cx: &mut App, hole: &Hole) {
    let record = window
        .rendered_frame
        .islands
        .get(&hole.entity)
        .cloned()
        .expect("a planned island has a record");
    let global_id = record.global_id.clone();
    window.with_element_state::<ViewElementState, _>(&global_id, |state, window| {
        let mut state = state.expect("a planned island has a state");
        let saved = record.prepaint.enter(window);
        let mut path = record.chain.to_vec();
        path.push((hole.entity, record.global_id.clone()));
        let path = mem::replace(&mut window.island_path, path);
        let bounds = record.place.bounds();
        let element = window.with_rendered_view(hole.entity, |window| {
            window.note_view_cache(false);
            window.note_notified(hole.entity, bounds);
            window.note_repaint(hole.entity, bounds);
            let start = window.prepaint_index();
            let scopes_start = window.layout_scope_mark();
            let (element, accessed_entities) = cx.detect_accessed_entities(|cx| {
                let mut element = render_view(record.view.clone(), window, cx);
                let root = element.request_layout(window, cx);
                window.stand_in_place(root, &record.place);
                element.layout_as_root(Size::<AvailableSpace>::from(bounds.size), window, cx);
                element.prepaint_at(window.element_offset(), window, cx);
                element
            });
            state.prepaint_range = start..window.prepaint_index();
            state.accessed_entities = accessed_entities;
            state.layout_scopes = window.layout_scopes_since(scopes_start);
            element
        });
        window.island_path = path;
        saved.restore(window);
        state.frame = window.drawn_frames;
        state.footprint = None;
        state.moved = false;
        state.shift = None;
        window.island_elements.insert(hole.entity, element);
        window.next_frame.islands.insert(hole.entity, record);
        ((), state)
    });
}

/// Paints the island [`render_island`] rendered for `hole`, in the state of the window it
/// painted in last frame.
fn paint_island(window: &mut Window, cx: &mut App, hole: &Hole) {
    let Some(mut element) = window.island_elements.remove(&hole.entity) else {
        return;
    };
    let context = window
        .next_frame
        .islands
        .get(&hole.entity)
        .and_then(|record| record.paint.clone())
        .expect("a planned island recorded its paint");
    window.with_element_state::<ViewElementState, _>(&hole.global_id, |state, window| {
        let mut state = state.expect("a planned island has a state");
        let saved = context.enter(window);
        window.with_rendered_view(hole.entity, |window| {
            let start = window.paint_index();
            let culled_start = window.next_frame.scene.clipped_away();
            let shown_start = window.next_frame.scene.shown_count();
            let opacity = window.element_opacity();
            let ((), accessed_entities) = cx.detect_accessed_entities(|cx| {
                window.paint_group(|window| element.paint(window, cx))
            });
            state.accessed_entities.extend(accessed_entities);
            state.cache_key.opacity = opacity;
            let end = window.paint_index();
            state.culled.clear();
            state
                .culled
                .extend_from_slice(window.next_frame.scene.culled_since(culled_start));
            state.shown.clear();
            state
                .shown
                .extend_from_slice(window.next_frame.scene.shown_since(shown_start));
            state.paint_range = start..end;
            state.painted = Some(window.drawn_frames);
        });
        saved.restore(window);
        ((), state)
    });
}

/// The state the cached view `global_id` recorded, wherever it is kept this frame.
fn peek_state<'a>(window: &'a Window, global_id: &GlobalElementId) -> Option<&'a ViewElementState> {
    let key = (
        global_id.clone(),
        std::any::TypeId::of::<ViewElementState>(),
    );
    window
        .next_frame
        .element_states
        .get(&key)
        .or_else(|| window.rendered_frame.element_states.get(&key))?
        .inner
        .downcast_ref::<Option<ViewElementState>>()?
        .as_ref()
}

/// The state the cached view `global_id` recorded last frame, while no view drawn this frame has
/// taken it yet.
fn rendered_state<'a>(
    window: &'a mut Window,
    global_id: &GlobalElementId,
) -> Option<&'a mut ViewElementState> {
    let key = (
        global_id.clone(),
        std::any::TypeId::of::<ViewElementState>(),
    );
    window
        .rendered_frame
        .element_states
        .get_mut(&key)?
        .inner
        .downcast_mut::<Option<ViewElementState>>()?
        .as_mut()
}
