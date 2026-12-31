use crate::{
    AbsoluteLength, App, Bounds, DefiniteLength, Edges, GridTemplate, Length, Pixels, Point, Size,
    Style, Window,
    element::PathHash,
    size,
    util::{round_half_toward_zero, round_stroke_to_device_pixel, round_to_device_pixel},
};
use gpui_util::collections::{FxHashMap, FxHashSet};
use slotmap::{DefaultKey, KeyData, SecondaryMap};
use smallvec::SmallVec;
use std::{any::Any, collections::hash_map::Entry, fmt::Debug, mem, ops::Range, time::Duration};
use taffy::{
    ResolveOrZero as _, TaffyTree, TraversePartialTree as _,
    geometry::{Point as TaffyPoint, Rect as TaffyRect, Size as TaffySize},
    prelude::{max_content, min_content},
    style::AvailableSpace as TaffyAvailableSpace,
    tree::NodeId,
};

#[cfg(feature = "stacker")]
type StackSafe<T> = stacksafe::StackSafe<T>;
#[cfg(not(feature = "stacker"))]
type StackSafe<T> = T;

type NodeContext = StackSafe<Box<dyn Measure>>;

/// Lets a node hold any [`KeyedMeasure`] in a single allocation.
trait Measure: Any {
    /// `final_layout` is false when Taffy is only probing the node's size.
    fn measure(
        &mut self,
        known_dimensions: Size<Option<Pixels>>,
        available_space: Size<AvailableSpace>,
        final_layout: bool,
        window: &mut Window,
        cx: &mut App,
    ) -> LeafMeasurement;
}

/// What a measure function found for a leaf node's content.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LeafMeasurement {
    pub size: Size<Pixels>,
    /// The distance from the top of the content to its first baseline, such as that of
    /// the first line of text. Flex items aligned with `items_baseline` line up on it.
    pub first_baseline: Option<Pixels>,
}

/// Replaces `previous` in place when it already holds a `KeyedMeasure<K, F>`, returning
/// whether `reuse` said its cached sizes still apply. Returns `Err((key, measure))` when
/// the node held a measure of a different type and needs a fresh allocation.
///
/// Unlike the rest of a layout request, this reads the node's context, which with the
/// `stacker` feature may only be done from a stack-safe function.
#[cfg_attr(feature = "stacker", stacksafe::stacksafe)]
fn replace_measure_in_place<K, F>(
    previous: &mut NodeContext,
    mut key: K,
    reuse: fn(&mut K, &mut K) -> bool,
    measure: F,
) -> Result<bool, (K, F)>
where
    K: 'static,
    F: FnMut(
            &K,
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            bool,
            &mut Window,
            &mut App,
        ) -> LeafMeasurement
        + 'static,
{
    let previous: &mut Box<dyn Measure> = previous;
    let Some(previous) = (&mut **previous as &mut dyn Any).downcast_mut::<KeyedMeasure<K, F>>()
    else {
        return Err((key, measure));
    };
    let reused = reuse(&mut key, &mut previous.key);
    previous.key = key;
    previous.measure = measure;
    Ok(reused)
}

fn box_measure<K, F>(key: K, measure: F) -> NodeContext
where
    K: 'static,
    F: FnMut(
            &K,
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            bool,
            &mut Window,
            &mut App,
        ) -> LeafMeasurement
        + 'static,
{
    let measure: Box<dyn Measure> = Box::new(KeyedMeasure { key, measure });
    #[cfg(feature = "stacker")]
    let measure = StackSafe::new(measure);
    measure
}

/// A measure function and the key describing what its measured size depends on.
struct KeyedMeasure<K, F> {
    key: K,
    measure: F,
}

impl<K, F> Measure for KeyedMeasure<K, F>
where
    K: 'static,
    F: FnMut(
            &K,
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            bool,
            &mut Window,
            &mut App,
        ) -> LeafMeasurement
        + 'static,
{
    fn measure(
        &mut self,
        known_dimensions: Size<Option<Pixels>>,
        available_space: Size<AvailableSpace>,
        final_layout: bool,
        window: &mut Window,
        cx: &mut App,
    ) -> LeafMeasurement {
        (self.measure)(
            &self.key,
            known_dimensions,
            available_space,
            final_layout,
            window,
            cx,
        )
    }
}

pub(crate) struct TaffyLayoutEngine {
    taffy: TaffyTree,
    /// Kept outside of Taffy, whose context map hashes every access and marks a node dirty
    /// whenever its context is replaced.
    contexts: SecondaryMap<DefaultKey, NodeContext>,
    /// Keeps layout nodes alive from one frame to the next, so Taffy's layout cache can
    /// skip subtrees whose styles and children didn't change.
    cache: LayoutCache,
    absolute_layouts: FxHashMap<LayoutId, AbsoluteLayout>,
    /// For a root laid out in place of a node of another tree, that node. The root is placed as
    /// its only child, filling its unrounded box, so its subtree rounds every edge where it
    /// would round inline.
    stand_ins: FxHashMap<LayoutId, LayoutId>,
    computed_layouts: FxHashSet<LayoutId>,
    layout_bounds_scratch_space: Vec<LayoutId>,
    /// The nodes whose style chose on or off the device pixel grid along an axis, `false` for
    /// off and `None` where it follows the parent.
    pixel_snap: FxHashMap<LayoutId, Point<Option<bool>>>,
    /// For each node laid out off the grid along an axis, how far its subtree was shifted as one
    /// along it to land on a device pixel, `None` along an axis it keeps on the grid.
    grid_shifts: FxHashMap<LayoutId, Point<Option<f32>>>,
    /// Whether this frame was asked for by an animation, so that a node whose edges moved since
    /// the last frame is moving rather than jumping.
    motion: bool,
    /// Whether a length that kept its fractions rounded onto the grid this frame. The edges that
    /// moves stay where they were drawn and settle from there, rather than jumping with it.
    landing: bool,
    /// Time since the previous frame, clamped to at least [`SHORTEST_FRAME`], which paces both
    /// the hold after motion stops and easing onto the grid.
    elapsed: Duration,
    /// How much of its distance to the grid an easing edge keeps this frame.
    ease: f32,
    /// The nodes with an edge an animation moved lately, drawn off the grid where it moved, and
    /// along each axis how far their origin is drawn from where layout put it, `None` where it
    /// keeps the grid.
    gliding: FxHashMap<LayoutId, Point<Option<f32>>>,
    /// The nodes an animation moved or resized lately, which need frames until they settle.
    unsettled: FxHashSet<LayoutId>,
    /// Leaf nodes that stand for a node of an earlier frame, which [`Self::stand_in_place`] lays
    /// a root out in place of. They are never attached to a tree and are reused every frame.
    phantoms: Vec<NodeId>,
    /// How many of `phantoms` this frame took.
    phantoms_used: usize,
    /// Where each phantom taken this frame stands.
    phantom_places: FxHashMap<LayoutId, Place>,
}

/// Where a laid out node stood, kept so that a later frame that does not lay the node out can
/// still lay a root out in its place with every edge rounding as it would inside it.
#[derive(Clone, Debug)]
pub(crate) struct Place {
    /// The node itself before rounding.
    unrounded: Unrounded,
    /// The node's bounds after rounding.
    bounds: Bounds<Pixels>,
    /// The origin and size, in device pixels, of each box above the node, nearest first, as far
    /// as a root laid out inside it could look for the grid.
    above: SmallVec<[(Point<f32>, Size<f32>); 4]>,
}

impl Place {
    pub(crate) fn unrounded(&self) -> Unrounded {
        self.unrounded
    }
}

/// Where a node ended up in window coordinates, computed from its ancestors' layouts.
#[derive(Clone, Copy)]
struct AbsoluteLayout {
    /// Pixel-snapped bounds in logical pixels.
    bounds: Bounds<Pixels>,
    /// Unrounded border-box top-left in device pixels, which children are placed from.
    outer_origin: Point<f32>,
}

/// Layout nodes requested by elements under one element ID path, in request order.
///
/// Elements without IDs are distinguished only by their order within the nearest ancestor
/// with one. Which node a request reuses only affects how much of Taffy's cache survives:
/// a reused node's style, children and measure function are always brought up to date.
#[derive(Default)]
struct LayoutScope {
    /// How many of `nodes` were requested in `frame`.
    requested: usize,
    frame: u64,
    nodes: SmallVec<[NodeId; 4]>,
}

struct CachedNode {
    /// What the node's Taffy style was converted from, compared before converting again.
    style: LayoutStyle,
    /// The last frame its element requested the node in. A frame that only kept it laid nothing
    /// out, so an animation's motion carries on only from a frame that laid it out.
    laid_out: u64,
    /// Whether `stretch_auto_size_to_fill` changed the Taffy style since it was converted.
    stretched: bool,
    /// Where the node was placed in the latest frame that placed it.
    placed: Option<Placed>,
    /// Where it was placed in the frame before that, which tells whether its edges move.
    before: Option<Placed>,
    /// How each edge moved into where it is `placed`.
    carry: [Carry; 4],
    /// For how long the authored lengths an animation changed keep their fractions.
    springing: Duration,
    /// Which authored lengths keep their fractions while `springing` lasts, as `Loose` bits.
    loose: u32,
    /// Along which axes an animation changed the insets or margins the node is placed by since
    /// the last frame.
    slid: Point<bool>,
    /// Along which axes an animation changed the node's authored size since the last frame.
    resized: Point<bool>,
}

/// Where a node's edges were before rounding in one frame, in device pixels from its root.
#[derive(Clone, Copy)]
struct Placed {
    frame: u64,
    /// Unrounded edges in device pixels: left, top, right, bottom.
    edges: [f32; 4],
    /// Where each edge stood when its motion state last updated, so slow motion whose per-frame
    /// step is below `MOTION_SLACK` accumulates across frames.
    anchor: [f32; 4],
    /// Whether each edge was drawn off the grid, where an animation moved it, across and down at
    /// its origin and then across and down at the far corner.
    gliding: [bool; 4],
    /// For how long each edge holds where it was drawn before it eases onto the grid, counted
    /// from when an animation last moved it.
    hold: [Hold; 4],
    /// How far each edge was drawn from where layout put it, in device pixels.
    offset: [f32; 4],
}

/// A time of at most [`SETTLE_HOLD`] in a quarter of the bytes of a `Duration`, since every node of
/// every tree keeps eight of them.
#[derive(Clone, Copy, Default)]
struct Hold {
    nanos: u32,
}

impl From<Duration> for Hold {
    fn from(time: Duration) -> Self {
        Self {
            nanos: u32::try_from(time.as_nanos()).unwrap_or(u32::MAX),
        }
    }
}

impl From<Hold> for Duration {
    fn from(hold: Hold) -> Self {
        Self::from_nanos(hold.nanos.into())
    }
}

struct LayoutCache {
    scopes: FxHashMap<PathHash, LayoutScope>,
    /// Scopes no element requested lately, kept whole with their nodes still linked and
    /// measured, so that an element coming back, as a row of a list scrolled back does, finds
    /// the layout Taffy cached for it. See [`RETIRED_NODES`].
    retired: FxHashMap<PathHash, (u64, LayoutScope)>,
    /// The scopes in `retired`, oldest first, with the stamp each was retired under. A scope
    /// taken back leaves its entry behind, which no longer matches its stamp.
    retired_order: std::collections::VecDeque<(u64, PathHash)>,
    /// How many nodes `retired` holds.
    retired_nodes: usize,
    /// Counts retirements, which stamps them.
    retired_clock: u64,
    /// Scopes requested for the first time during the current frame.
    requested_scopes: Vec<PathHash>,
    nodes: SecondaryMap<DefaultKey, CachedNode>,
    /// Nodes no element requested last frame, detached from the tree. A request that
    /// misses reuses one before allocating, and those still unused at the end of this
    /// frame are removed.
    free_nodes: Vec<NodeId>,
    frame: u64,
    /// How many requests found no node of their own kept from the frame before.
    #[cfg(test)]
    fresh: usize,
    /// Scale factor Taffy's cached device-pixel styles and measurements were computed at.
    scale_factor: Option<f32>,
}

impl Default for LayoutCache {
    fn default() -> Self {
        Self {
            scopes: FxHashMap::default(),
            retired: FxHashMap::default(),
            retired_order: std::collections::VecDeque::new(),
            retired_nodes: 0,
            retired_clock: 0,
            requested_scopes: Vec::new(),
            nodes: SecondaryMap::new(),
            free_nodes: Vec::new(),
            frame: 1,
            #[cfg(test)]
            fresh: 0,
            scale_factor: None,
        }
    }
}

fn node_key(id: NodeId) -> DefaultKey {
    KeyData::from_ffi(id.into()).into()
}

const EXPECT_MESSAGE: &str = "we should avoid taffy layout errors by construction if possible";
/// How many layout nodes the scopes no element requested lately may hold before the oldest of
/// them are freed.
const RETIRED_NODES: usize = 2048;
/// How many slots a tree may hold before [`TaffyLayoutEngine::compact`] looks at how many it uses.
const COMPACT_NODES: usize = 512;
/// How far apart the distances of a box's two edges to the device pixel grid may sit and still
/// count as one, which covers the error layout arithmetic leaves in them.
const WHOLE_SLACK: f32 = 1e-3;
/// How far in device pixels an edge has to move from one frame to the next to count as moving,
/// which leaves out the error layout arithmetic leaves in it.
const MOTION_SLACK: f32 = 1e-3;
/// How long a length an animation changed keeps its fractions, and an edge it moved holds off
/// the grid, after it last moved. Measured in time so slow spring tails hold equally long at
/// 60 Hz and high refresh rates.
pub(crate) const SETTLE_HOLD: Duration = Duration::from_millis(128);
/// How fast an edge that stopped eases onto the grid: the distance left shrinks by a factor of
/// e in this long, so the last half pixel takes about a tenth of a second at any frame rate.
const LANDING: Duration = Duration::from_millis(40);
/// How close to the grid an easing edge lands on it, in device pixels. Text is placed at an
/// eighth of a pixel, so nothing it draws moves for less.
const LANDED: f32 = 1. / 16.;
/// The least time a frame counts for while an edge eases, so frames drawn at once still settle.
const SHORTEST_FRAME: Duration = Duration::from_micros(4_000);

impl TaffyLayoutEngine {
    pub(crate) fn new() -> Self {
        let mut taffy = TaffyTree::new();
        taffy.disable_rounding();
        TaffyLayoutEngine {
            taffy,
            contexts: SecondaryMap::new(),
            cache: LayoutCache::default(),
            absolute_layouts: FxHashMap::default(),
            stand_ins: FxHashMap::default(),
            computed_layouts: FxHashSet::default(),
            layout_bounds_scratch_space: Vec::new(),
            pixel_snap: FxHashMap::default(),
            grid_shifts: FxHashMap::default(),
            motion: false,
            landing: false,
            elapsed: SHORTEST_FRAME,
            ease: 0.,
            gliding: FxHashMap::default(),
            unsettled: FxHashSet::default(),
            phantoms: Vec::new(),
            phantoms_used: 0,
            phantom_places: FxHashMap::default(),
        }
    }

    /// Says whether the coming frame was asked for by an animation, and how long after the last
    /// one it comes. Only on such a frame do edges that moved leave the grid, so a resize or a
    /// change of content stays sharp, and the time paces how fast stopped edges ease back.
    pub(crate) fn set_motion(&mut self, motion: bool, elapsed: Duration) {
        self.motion = motion;
        self.landing = false;
        let elapsed = elapsed.max(SHORTEST_FRAME);
        self.elapsed = elapsed;
        self.ease = (-elapsed.as_secs_f32() / LANDING.as_secs_f32()).exp();
    }

    /// Whether `id` has an edge an animation moved lately and was placed off the grid, so what it
    /// paints should follow it there.
    pub(crate) fn gliding(&self, id: LayoutId) -> bool {
        self.gliding.contains_key(&id)
    }

    /// Whether `id` still holds lengths or edges off the grid, so its view has to draw again
    /// until they settle onto it.
    pub(crate) fn unsettled(&self, id: LayoutId) -> bool {
        self.unsettled.contains(&id)
    }

    /// Drops every layout node kept from earlier frames, so the next frame builds its
    /// tree from scratch.
    pub(crate) fn clear_layout_cache(&mut self) {
        self.taffy.clear();
        self.phantoms.clear();
        self.phantoms_used = 0;
        self.phantom_places.clear();
        self.contexts.clear();
        self.cache = LayoutCache::default();
        self.absolute_layouts.clear();
        self.stand_ins.clear();
        self.computed_layouts.clear();
        self.pixel_snap.clear();
        self.grid_shifts.clear();
        self.gliding.clear();
        self.unsettled.clear();
    }

    /// Moves the nodes of the last frame into a tree of their own size and frees the old one,
    /// whose slots never shrink, along with the nodes kept for elements that left. Call it
    /// between frames. Every element finds its node where it left it, but Taffy computes the
    /// next layout anew.
    pub(crate) fn compact(&mut self) {
        let LayoutCache {
            scopes,
            retired,
            retired_order,
            retired_nodes,
            retired_clock: _,
            requested_scopes,
            nodes: cached,
            free_nodes,
            frame: _,
            #[cfg(test)]
                fresh: _,
            scale_factor: _,
        } = &mut self.cache;
        let live: usize = scopes.values().map(|scope| scope.nodes.len()).sum();
        // A slotmap doubles as it grows, so a tree under twice its nodes would grow right back.
        if cached.capacity() <= (2 * live).max(COMPACT_NODES) {
            return;
        }
        let mut taffy = TaffyTree::with_capacity(live);
        taffy.disable_rounding();
        let mut contexts = SecondaryMap::new();
        let mut nodes = SecondaryMap::new();
        let mut moved = FxHashMap::default();
        for id in scopes.values_mut().flat_map(|scope| &mut scope.nodes) {
            let style = self.taffy.style(*id).expect(EXPECT_MESSAGE).clone();
            let was = mem::replace(id, taffy.new_leaf(style).expect(EXPECT_MESSAGE));
            if let Some(context) = self.contexts.remove(node_key(was)) {
                contexts.insert(node_key(*id), context);
            }
            if let Some(node) = cached.remove(node_key(was)) {
                nodes.insert(node_key(*id), node);
            }
            moved.insert(was, *id);
        }
        let mut children = Vec::new();
        for (&was, &id) in &moved {
            children.clear();
            children.extend(
                self.taffy
                    .child_ids(was)
                    .filter_map(|child| moved.get(&child).copied()),
            );
            if !children.is_empty() {
                taffy.set_children(id, &children).expect(EXPECT_MESSAGE);
            }
        }
        self.taffy = taffy;
        self.contexts = contexts;
        self.phantoms.clear();
        *cached = nodes;
        scopes.shrink_to_fit();
        *retired = FxHashMap::default();
        *retired_order = std::collections::VecDeque::new();
        *retired_nodes = 0;
        requested_scopes.shrink_to_fit();
        *free_nodes = Vec::new();
    }

    /// Clears the layout cache when the window's scale factor changes. Taffy stores styles
    /// and measured leaf sizes in device pixels, so none of the cached layouts apply at a
    /// different scale factor.
    pub(crate) fn clear_if_scale_factor_changed(&mut self, scale_factor: f32) {
        if self
            .cache
            .scale_factor
            .is_some_and(|previous| previous != scale_factor)
        {
            self.clear_layout_cache();
        }
        self.cache.scale_factor = Some(scale_factor);
    }

    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.taffy.total_node_count() - self.cache.retired_nodes
    }

    /// How many entries the queue of retired scopes holds, stale ones included.
    #[cfg(test)]
    pub(crate) fn retired_queue_len(&self) -> usize {
        self.cache.retired_order.len()
    }

    /// The layout nodes there is room for, used or free.
    #[cfg(test)]
    pub(crate) fn layout_slots(&self) -> usize {
        self.cache.nodes.capacity()
    }

    /// How many layout requests so far found no node kept for them.
    #[cfg(test)]
    pub(crate) fn fresh_node_count(&self) -> usize {
        self.cache.fresh
    }

    /// Ends a full frame: nodes that weren't requested during it are evicted.
    pub(crate) fn clear(&mut self) {
        self.cache
            .evict_unrequested(&mut self.taffy, &mut self.contexts, None);
        self.clear_placements();
    }

    /// Ends a frame where reused cached views kept their layout nodes: evicts only
    /// unrequested nodes from scopes requested this frame or explicitly dropped.
    pub(crate) fn clear_dropping(&mut self, dropped: &[PathHash]) {
        self.cache
            .evict_unrequested(&mut self.taffy, &mut self.contexts, Some(dropped));
        self.clear_placements();
    }

    /// Forgets where this frame placed its nodes, which the next one works out again.
    fn clear_placements(&mut self) {
        self.phantoms_used = 0;
        self.phantom_places.clear();
        self.absolute_layouts.clear();
        self.stand_ins.clear();
        self.computed_layouts.clear();
        self.pixel_snap.clear();
        self.grid_shifts.clear();
        self.gliding.clear();
        self.unsettled.clear();
    }

    pub(crate) fn requested_scope_count(&self) -> usize {
        self.cache.requested_scopes.len()
    }

    /// `snapping` is whether the subtree the node sits in keeps to the device pixel grid, which
    /// decides how its authored lengths are rounded when its own style does not say.
    pub(crate) fn request_layout(
        &mut self,
        scope: PathHash,
        style: &Style,
        rem_size: Pixels,
        scale_factor: f32,
        snapping: bool,
        children: &[LayoutId],
    ) -> LayoutId {
        let id = self.acquire_node(scope, style, rem_size, scale_factor, snapping, children);
        if self.contexts.remove(node_key(id)).is_some() {
            self.taffy.mark_dirty(id).expect(EXPECT_MESSAGE);
        }
        id.into()
    }

    /// Remembers whether `id` chose on or off the device pixel grid along each axis, for
    /// `layout_bounds`.
    fn note_pixel_snap(&mut self, id: LayoutId, snap: Point<Option<bool>>) {
        if snap.x.is_some() || snap.y.is_some() {
            self.pixel_snap.insert(id, snap);
        }
    }

    /// See [`Window::request_keyed_measure`].
    pub(crate) fn request_keyed_measure<K, F>(
        &mut self,
        scope: PathHash,
        style: &Style,
        rem_size: Pixels,
        scale_factor: f32,
        snapping: bool,
        key: K,
        reuse: fn(&mut K, &mut K) -> bool,
        measure: F,
    ) -> LayoutId
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> LeafMeasurement
            + 'static,
    {
        let id = self.acquire_node(scope, style, rem_size, scale_factor, snapping, &[]);
        let key_id = node_key(id);
        // A measure that measures the same as the node's previous one keeps the sizes
        // Taffy cached from it; any other must invalidate them. Updating a same-type
        // context in place avoids allocating and freeing a Box on steady-state frames.
        let reused = if let Some(previous) = self.contexts.get_mut(key_id) {
            match replace_measure_in_place(previous, key, reuse, measure) {
                Ok(reused) => reused,
                Err((key, measure)) => {
                    *previous = box_measure(key, measure);
                    false
                }
            }
        } else {
            self.contexts.insert(key_id, box_measure(key, measure));
            false
        };
        if !reused {
            self.taffy.mark_dirty(id).expect(EXPECT_MESSAGE);
        }
        id.into()
    }

    fn acquire_node(
        &mut self,
        scope: PathHash,
        style: &Style,
        rem_size: Pixels,
        scale_factor: f32,
        snapping: bool,
        children: &[LayoutId],
    ) -> NodeId {
        let snap = axis_snap(style);
        let snapping = grid_snap(snap, snapping);
        let grid = Grid::new(scale_factor, Some(snapping));
        // This is safe because LayoutId is repr(transparent) to taffy::tree::NodeId.
        let children = LayoutId::to_taffy_slice(children);
        let taffy = &mut self.taffy;
        let cache = &mut self.cache;
        let motion = self.motion;
        let elapsed = self.elapsed;

        let frame = cache.frame;
        let hash = scope;
        let scope = match cache.scopes.entry(scope) {
            Entry::Occupied(scope) => scope.into_mut(),
            Entry::Vacant(vacant) => {
                let retired = cache.retired.remove(&hash).map(|(_, retired)| retired);
                if let Some(retired) = &retired {
                    cache.retired_nodes -= retired.nodes.len();
                }
                vacant.insert(retired.unwrap_or_default())
            }
        };
        if scope.frame != frame {
            scope.frame = frame;
            scope.requested = 0;
            cache.requested_scopes.push(hash);
        }
        let ordinal = scope.requested;
        scope.requested += 1;
        let id = if let Some(&id) = scope.nodes.get(ordinal) {
            let node = &mut cache.nodes[node_key(id)];
            debug_assert_ne!(
                node.laid_out, frame,
                "layout node requested twice in one frame"
            );
            // A node an element of another kind takes over, as one without an ID does when an
            // element before it comes or goes, starts over rather than moving from where the
            // other one was.
            let same = node.style.same_kind(style);
            if !same {
                node.placed = None;
                node.before = None;
            }
            // A length an animation changed lately keeps its fractions, or a size springing
            // through layout would round to whole pixels before layout placed it. The lengths it
            // left alone keep rounding.
            let continuous = node.laid_out + 1 == frame && same;
            let changed = match motion && continuous && snapping {
                true => node
                    .style
                    .changed_lengths(style, rem_size, scale_factor, node.loose),
                false => 0,
            };
            (node.slid, node.resized) = match motion && continuous {
                true => (node.style.slides_to(style), node.style.resizes_to(style)),
                false => Default::default(),
            };
            let was = node.springing;
            (node.springing, node.loose) = match (continuous && snapping, changed) {
                (false, _) => (Duration::ZERO, 0),
                (true, 0) => match was.saturating_sub(elapsed) {
                    Duration::ZERO => (Duration::ZERO, 0),
                    left => (left, node.loose),
                },
                (true, changed) => (SETTLE_HOLD, node.loose | changed),
            };
            let landed = continuous && snapping && !was.is_zero() && node.springing.is_zero();
            let grid = Grid::new(scale_factor, Some(snapping)).loosen(node.loose);
            if node.stretched || !node.style.matches(style, rem_size, grid) {
                node.style = LayoutStyle::new(style, rem_size, grid);
                node.stretched = false;
                let taffy_style = node.style.to_taffy();
                if taffy.style(id).expect(EXPECT_MESSAGE) != &taffy_style {
                    taffy.set_style(id, taffy_style).expect(EXPECT_MESSAGE);
                    self.landing |= landed;
                }
            }
            if !taffy.child_ids(id).eq(children.iter().copied()) {
                taffy.set_children(id, children).expect(EXPECT_MESSAGE);
            }
            id
        } else {
            #[cfg(test)]
            {
                cache.fresh += 1;
            }
            let style = LayoutStyle::new(style, rem_size, grid);
            let taffy_style = style.to_taffy();
            let id = if let Some(id) = cache.free_nodes.pop() {
                taffy.set_style(id, taffy_style).expect(EXPECT_MESSAGE);
                let node = &mut cache.nodes[node_key(id)];
                node.style = style;
                node.stretched = false;
                node.placed = None;
                node.before = None;
                node.springing = Duration::ZERO;
                node.loose = 0;
                node.slid = Point::default();
                node.resized = Point::default();
                id
            } else {
                let id = taffy.new_leaf(taffy_style).expect(EXPECT_MESSAGE);
                let node = CachedNode {
                    style,
                    laid_out: frame,
                    stretched: false,
                    placed: None,
                    before: None,
                    carry: Default::default(),
                    springing: Duration::ZERO,
                    loose: 0,
                    slid: Point::default(),
                    resized: Point::default(),
                };
                cache.nodes.insert(node_key(id), node);
                id
            };
            if !children.is_empty() {
                // Unlike `new_with_children`, this detaches children from their previous parents.
                taffy.set_children(id, children).expect(EXPECT_MESSAGE);
            }
            scope.nodes.push(id);
            id
        };

        let node = &mut cache.nodes[node_key(id)];
        node.laid_out = frame;
        self.note_pixel_snap(id.into(), snap);
        id
    }

    /// Treats any `auto` dimension of the given node's style as filling `size`.
    ///
    /// This is applied to window roots before layout so they behave like the
    /// root element on the web, which stretches to fill the initial containing
    /// block (the viewport) unless given an explicit size. Explicitly styled
    /// dimensions are preserved.
    pub(crate) fn stretch_auto_size_to_fill(
        &mut self,
        id: LayoutId,
        size: Size<Pixels>,
        scale_factor: f32,
    ) {
        let style = self.taffy.style(id.0).expect(EXPECT_MESSAGE);
        let stretch_width = style.size.width.is_auto();
        let stretch_height = style.size.height.is_auto();
        if !stretch_width && !stretch_height {
            return;
        }
        // The next request for this node must restore its style, unless it is stretched
        // again; it may not be a root by then.
        if let Some(node) = self.cache.nodes.get_mut(node_key(id.0)) {
            node.stretched = true;
        }
        let mut style = style.clone();
        if stretch_width {
            style.size.width =
                taffy::style::Dimension::length(round_to_device_pixel(size.width.0, scale_factor));
        }
        if stretch_height {
            style.size.height =
                taffy::style::Dimension::length(round_to_device_pixel(size.height.0, scale_factor));
        }
        self.taffy.set_style(id.0, style).expect(EXPECT_MESSAGE);
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn count_all_children(&self, parent: LayoutId) -> anyhow::Result<u32> {
        let mut count = 0;

        for child in self.taffy.children(parent.0)? {
            // Count this child.
            count += 1;

            // Count all of this child's children.
            count += self.count_all_children(LayoutId(child))?
        }

        Ok(count)
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn max_depth(&self, depth: u32, parent: LayoutId) -> anyhow::Result<u32> {
        println!(
            "{parent:?} at depth {depth} has {} children",
            self.taffy.child_count(parent.0)
        );

        let mut max_child_depth = 0;

        for child in self.taffy.children(parent.0)? {
            max_child_depth = std::cmp::max(max_child_depth, self.max_depth(0, LayoutId(child))?);
        }

        Ok(depth + 1 + max_child_depth)
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn get_edges(&self, parent: LayoutId) -> anyhow::Result<Vec<(LayoutId, LayoutId)>> {
        let mut edges = Vec::new();

        for child in self.taffy.children(parent.0)? {
            edges.push((parent, LayoutId(child)));

            edges.extend(self.get_edges(LayoutId(child))?);
        }

        Ok(edges)
    }

    #[cfg_attr(feature = "stacker", stacksafe::stacksafe)]
    pub(crate) fn compute_layout(
        &mut self,
        id: LayoutId,
        available_space: Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) {
        // Leaving this here until we have a better instrumentation approach.
        // println!("Laying out {} children", self.count_all_children(id)?);
        // println!("Max layout depth: {}", self.max_depth(0, id)?);

        // Output the edges (branches) of the tree in Mermaid format for visualization.
        // println!("Edges:");
        // for (a, b) in self.get_edges(id)? {
        //     println!("N{} --> N{}", u64::from(a), u64::from(b));
        // }
        //

        // A node computed as a root may still be attached to a parent from an earlier
        // frame that no element requested in this one, kept for a cached view or until the
        // frame ends. Its layout must not be relative to that parent.
        let cache = &self.cache;
        if let Some(parent) = self.taffy.parent(id.0)
            && cache
                .nodes
                .get(node_key(parent))
                .is_none_or(|node| node.laid_out != cache.frame)
        {
            self.taffy.remove_child(parent, id.0).expect(EXPECT_MESSAGE);
        }

        if !self.computed_layouts.insert(id) {
            let stack = &mut self.layout_bounds_scratch_space;
            stack.push(id);
            while let Some(id) = stack.pop() {
                self.absolute_layouts.remove(&id);
                self.grid_shifts.remove(&id);
                self.gliding.remove(&id);
                self.unsettled.remove(&id);
                stack.extend(
                    self.taffy
                        .children(id.into())
                        .expect(EXPECT_MESSAGE)
                        .into_iter()
                        .map(LayoutId::from),
                );
            }
        }

        let scale_factor = window.scale_factor();

        let transform = |v: AvailableSpace| match v {
            AvailableSpace::Definite(pixels) => {
                AvailableSpace::Definite(Pixels(pixels.0 * scale_factor))
            }
            AvailableSpace::MinContent => AvailableSpace::MinContent,
            AvailableSpace::MaxContent => AvailableSpace::MaxContent,
        };
        let available_space = size(
            transform(available_space.width),
            transform(available_space.height),
        );
        // A root standing in for a node fills the box that node has before rounding.
        let available_space = match self.stand_ins.get(&id) {
            Some(node) => self
                .device_size(*node)
                .map(|length: f32| AvailableSpace::Definite(Pixels(length))),
            None => available_space,
        };

        let contexts = &mut self.contexts;
        self.taffy
            .compute_layout_with_measure(
                id.into(),
                available_space.into(),
                |input, id, _, style| {
                    let node_context = contexts.get_mut(node_key(id));
                    let mut first_baseline = None;
                    let mut output = taffy::compute_leaf_layout(
                        input,
                        style,
                        |_, _| 0.0,
                        |known_dimensions, available_space| {
                            let Some(node_context) = node_context else {
                                return taffy::geometry::Size::default();
                            };

                            let to_logical = |d| logical_measurement_limit(d, scale_factor);
                            let known_dimensions = Size {
                                width: known_dimensions.width.map(to_logical),
                                height: known_dimensions.height.map(to_logical),
                            };

                            let available_space: Size<AvailableSpace> = available_space.into();
                            let untransform = |ev: AvailableSpace| match ev {
                                AvailableSpace::Definite(pixels) => {
                                    AvailableSpace::Definite(to_logical(pixels.0))
                                }
                                AvailableSpace::MinContent => AvailableSpace::MinContent,
                                AvailableSpace::MaxContent => AvailableSpace::MaxContent,
                            };
                            let available_space = size(
                                untransform(available_space.width),
                                untransform(available_space.height),
                            );

                            let final_layout = input.run_mode == taffy::RunMode::PerformLayout;
                            let LeafMeasurement {
                                size,
                                first_baseline: measured_baseline,
                            } = node_context.measure(
                                known_dimensions,
                                available_space,
                                final_layout,
                                window,
                                cx,
                            );
                            first_baseline = measured_baseline
                                .map(|baseline| round_to_device_pixel(baseline.0, scale_factor));
                            snap_measured_size_to_device_pixels(size, scale_factor).into()
                        },
                    );
                    // The measured content starts below the node's top padding and border.
                    let inset = |edge: taffy::style::LengthPercentage| {
                        edge.resolve_or_zero(input.parent_size.width, |_, _| 0.0)
                    };
                    let content_top = inset(style.padding.top) + inset(style.border.top);
                    output.baselines.first = first_baseline.map(|baseline| content_top + baseline);
                    output
                },
            )
            .expect(EXPECT_MESSAGE);
    }

    // Pixel snapping
    //
    // Painting primitives at non-integer pixel coordinates produces blurry
    // output. Pixel snapping converts layout coordinates into integer
    // device-pixel coordinates so painted edges land exactly on physical
    // pixel boundaries.
    //
    // Non-integer coordinates can arise for several reasons, including:
    //   - flex distribution, percentages, centering, and text measurement
    //     can produce fractional element sizes and positions;
    //   - at fractional scale factors (for example 125% or 150%), integer
    //     logical-pixel values can map to non-integer device-pixel values.
    //
    // We pixel-snap by rounding in device-pixel space, after multiplying
    // by `scale_factor`, so that snapping targets physical pixels. Bounds
    // are divided by `scale_factor` before being returned to GPUI.
    //
    // Midpoints are rounded toward zero. This is a stylistic choice: a
    // 1-logical-pixel line at 150% scale should render as 1 dp rather than
    // 2 dp.
    //
    // Pixel snapping is done in two phases:
    //
    //  1. Pre-layout metric snapping. Before Taffy computes layout, all
    //     authored absolute lengths are rounded in `to_taffy`. This
    //     includes borders, padding, gaps, and explicit sizes.
    //     Custom-measured leaf nodes have their measured sizes rounded up
    //     to integer device-pixel lengths.
    //
    //  2. Post-layout edge snapping. After Taffy resolves the tree, layout
    //     relationships such as flex shares, grid tracks, percentages, and
    //     centering can produce new fractional edge positions. Boxes now
    //     have edges in absolute coordinates, and snapping must decide
    //     where those edges land on the device-pixel grid.
    //
    // Ideally, post-layout snapping would satisfy:
    //
    //  - Edge closure. Two raw layout edges at the same absolute position
    //    should snap to the same pixel column.
    //  - Translation stability. A component's internal geometry should not
    //    change when it moves to a new absolute position.
    //
    // These goals are in tension because rounding is not associative.
    // The simple local schemes make different tradeoffs:
    //
    //  - Absolute edge rounding gives each window coordinate one answer,
    //    so coincident edges always close globally. But a span's snapped
    //    length is `round(far) - round(near)`, which may change by 1 dp
    //    as its absolute origin moves.
    //
    //  - Parent-relative edge rounding rounds each child inside its
    //    parent's coordinate space. This guarantees translation stability,
    //    but a shared edge reached through different parents can
    //    accumulate different rounding, causing non-closure between
    //    cousins.
    //
    //  - Length rounding rounds each width, height, and thickness
    //    independently and then places boxes from those rounded lengths.
    //    Sizes stay stable under translation, but neighboring boxes derive
    //    their shared boundary from different sources, so closure is not
    //    guaranteed.
    //
    // We apply absolute edge rounding for each element's outer box in
    // post-layout rounding to preserve closure. Absolute border and padding
    // lengths keep their pre-layout snapped values regardless of position.
    //
    // A subtree may opt out (`Styled::pixel_snap(false)`), for layout that
    // animates. Its root and every node inside keep their authored lengths
    // and their edges unrounded, shifted as one by however far the root's
    // origin had to move to land on a device pixel. Whole-pixel metrics
    // inside such a subtree therefore still land on the grid.
    //
    // A root whose own size is a fraction of a pixel, as one springing to a
    // new width, takes that axis's shift from the nearest box around it that
    // spans whole pixels instead. Whichever edge layout ties the root to,
    // the start, the end or the middle of that box, then keeps one place on
    // the grid while the other glides, rather than every edge trembling by
    // the fraction of the root's width.
    //
    // Each axis is decided and shifted on its own, so a node can leave the
    // grid across while it keeps it up and down (`Styled::pixel_snap_x`).
    //
    // This gives both closure and translation stability in the case that
    // all local metrics are integer device-pixel lengths. Pre-layout
    // rounding covers that in most cases. The exception is metrics
    // resolved by layout relationships, such as percentages. Outer box
    // edges will still close globally, and painted border widths are still
    // snapped independently, but the raw content-box origin can carry a
    // 1dp residual into descendants.
    //
    // The distance between snapped edges can nevertheless differ from
    // the resolved padding by a device pixel. For example, -0.5 and 1.5
    // snap to 0 and 1. Scroll containers and lists use these distances
    // so their content bounds agree with the snapped positions of children.

    pub(crate) fn layout_bounds(&mut self, id: LayoutId, scale_factor: f32) -> Bounds<Pixels> {
        self.absolute_layout(id, scale_factor).bounds
    }

    pub(crate) fn snapped_padding(&mut self, id: LayoutId, scale_factor: f32) -> Edges<Pixels> {
        let origin = self.absolute_layout(id, scale_factor).outer_origin;
        let layout = self.taffy.layout(id.into()).expect(EXPECT_MESSAGE);
        let far = origin + Point::from(Size::from(layout.size));
        let padding = layout.padding;
        let span = |start, end| {
            Pixels((round_half_toward_zero(end) - round_half_toward_zero(start)) / scale_factor)
        };
        Edges {
            top: span(origin.y, origin.y + padding.top),
            right: span(far.x - padding.right, far.x),
            bottom: span(far.y - padding.bottom, far.y),
            left: span(origin.x, origin.x + padding.left),
        }
    }

    fn absolute_layout(&mut self, id: LayoutId, scale_factor: f32) -> AbsoluteLayout {
        if let Some(layout) = self.absolute_layouts.get(&id) {
            return *layout;
        }

        let layout = self.taffy.layout(id.into()).expect(EXPECT_MESSAGE);
        let layout_location = Point::from(layout.location);
        let layout_size = Size::from(layout.size);
        let parent = self.taffy.parent(id.0);
        let parent = parent.or_else(|| self.stand_ins.get(&id).map(|node| node.0));

        let outer_origin = match parent {
            Some(parent_id) => {
                self.absolute_layout(parent_id.into(), scale_factor)
                    .outer_origin
                    + layout_location
            }
            None => layout_location,
        };

        let absolute_far = outer_origin + Point::from(layout_size);
        let parent_shift = parent
            .and_then(|parent_id| self.grid_shifts.get(&LayoutId::from(parent_id)).copied())
            .unwrap_or_default();
        let chosen = self.pixel_snap.get(&id).copied().unwrap_or_default();
        let on_grid = Point {
            x: chosen.x.unwrap_or(parent_shift.x.is_none()),
            y: chosen.y.unwrap_or(parent_shift.y.is_none()),
        };
        let moved = self.moved(id, parent.map(LayoutId::from), outer_origin, absolute_far);
        // An axis that leaves the grid here, rather than inside its parent, finds its own shift.
        // One an animation moves, by itself or inside a parent it carries off the grid, has
        // none to find, since it stands where layout put it until it settles.
        let fresh = Point {
            x: !on_grid.x && parent_shift.x.is_none(),
            y: !on_grid.y && parent_shift.y.is_none(),
        };
        let carried = parent
            .and_then(|parent_id| self.gliding.get(&LayoutId::from(parent_id)).copied())
            .unwrap_or_default();
        let mut own = (fresh.x || fresh.y)
            .then(|| self.grid_shift(id, outer_origin))
            .unwrap_or_default();
        // A subtree a gliding parent carries keeps to that parent as drawn. One that moves by
        // itself keeps the shift it was drawn with and settles onto its own.
        let moving = |axis: usize, carried: Option<f32>, own: f32| match carried {
            Some(offset) => (offset, false),
            None => match moved.offset(axis, own, self.ease) {
                Some(offset) => (offset, true),
                None => (own, false),
            },
        };
        let (x, settling_x) = moving(0, carried.x, own.x);
        let (y, settling_y) = moving(1, carried.y, own.y);
        own = Point { x, y };
        let settling = Point {
            x: fresh.x && settling_x,
            y: fresh.y && settling_y,
        };
        let held = settling.x || settling.y;
        let shift = Point {
            x: (!on_grid.x).then(|| parent_shift.x.unwrap_or(own.x)),
            y: (!on_grid.y).then(|| parent_shift.y.unwrap_or(own.y)),
        };
        if shift.x.is_some() || shift.y.is_some() {
            self.grid_shifts.insert(id, shift);
        }
        // An edge an animation moves keeps the distance from layout it was drawn at, so it moves
        // exactly as far as layout moves it and never jumps when it starts. Once it stands still
        // that distance eases onto the grid, so whatever rests is sharp and nothing jumps when it
        // lands.
        let edges = [
            outer_origin.x,
            outer_origin.y,
            absolute_far.x,
            absolute_far.y,
        ];
        let shifts = [shift.x, shift.y];
        let rest = |edge: usize| round_half_toward_zero(edges[edge]) - edges[edge];
        let eased: [Option<f32>; 4] = std::array::from_fn(|edge| match shifts[edge % 2] {
            Some(_) => None,
            None => moved.offset(edge, rest(edge), self.ease),
        });
        let gliding = eased.map(|offset| offset.is_some());
        let offset: [f32; 4] = std::array::from_fn(|edge| match shifts[edge % 2] {
            Some(shift) => shift,
            None => eased[edge].unwrap_or_else(|| rest(edge)),
        });
        let settled = [settling.x, settling.y, settling.x, settling.y];
        let recorded_gliding = std::array::from_fn(|edge| gliding[edge] || settled[edge]);
        let anchor = std::array::from_fn(|edge| match recorded_gliding[edge] {
            false if moved.edges[edge] == Edge::Settling => edges[edge],
            _ => moved.anchor[edge],
        });
        self.record(id, edges, anchor, recorded_gliding, offset, &moved);
        let near = Point {
            x: gliding[0].then_some(offset[0]),
            y: gliding[1].then_some(offset[1]),
        };
        if gliding.iter().any(|&edge| edge) {
            self.gliding.insert(id, near);
        }
        if gliding.iter().any(|&edge| edge) || moved.springing || held {
            self.unsettled.insert(id);
        }
        let place = |edge: usize| match shifts[edge % 2].is_none() && !gliding[edge] {
            true => round_half_toward_zero(edges[edge]),
            false => edges[edge] + offset[edge],
        };
        let device_bounds = Bounds::from_corners(
            Point {
                x: place(0),
                y: place(1),
            },
            // a far edge eased up to a pixel from its near one never crosses it
            Point {
                x: place(2).max(place(0)),
                y: place(3).max(place(1)),
            },
        );
        let layout = AbsoluteLayout {
            bounds: (device_bounds / scale_factor).map(Pixels),
            outer_origin,
        };
        self.absolute_layouts.insert(id, layout);
        layout
    }

    /// Says how each edge of `id` moved since the last frame, from where it was placed then. A
    /// node that was not laid out in the last frame rests. Its `parent` has to be placed first.
    fn moved(
        &mut self,
        id: LayoutId,
        parent: Option<LayoutId>,
        near: Point<f32>,
        far: Point<f32>,
    ) -> Moved {
        let frame = self.cache.frame;
        let (motion, landing, elapsed) = (self.motion, self.landing, self.elapsed);
        let now = [near.x, near.y, far.x, far.y];
        let around = parent
            .and_then(|parent| self.cache.nodes.get(node_key(parent.0)))
            .filter(|parent| parent.placed.is_some_and(|placed| placed.frame == frame))
            .map(|parent| parent.carry);
        let Some(node) = self.cache.nodes.get_mut(node_key(id.0)) else {
            return Moved {
                anchor: now,
                ..Moved::default()
            };
        };
        if node.placed.is_some_and(|placed| placed.frame != frame) {
            node.before = node.placed.take();
        }
        let springing = !node.springing.is_zero();
        let Some(before) = node.before.filter(|before| before.frame + 1 == frame) else {
            return Moved {
                springing,
                anchor: now,
                ..Moved::default()
            };
        };
        let mut moved = Moved {
            springing,
            carry: before.offset,
            anchor: now,
            ..Moved::default()
        };
        moved.step = std::array::from_fn(|edge| now[edge] - before.edges[edge]);
        for (axis, slid, resized) in [
            (0, node.slid.x, node.resized.x),
            (1, node.slid.y, node.resized.y),
        ] {
            let [near, far] = [axis, axis + 2];
            [moved.driven[near], moved.driven[far]] = driven_steps(
                [moved.step[near], moved.step[far]],
                around.map(|around| [near, far].map(|edge| around[edge])),
                slid,
                resized,
            );
        }
        for edge in 0..4 {
            let step = moved.step[edge];
            let drift = now[edge] - before.anchor[edge];
            let rest_now = round_half_toward_zero(now[edge]) - now[edge];
            let (gliding, hold) = (before.gliding[edge], Duration::from(before.hold[edge]));
            // A resting edge carried by whole device pixels, as a list scroll moves on a frame
            // something else animates, stays on the grid so its view remains free to replay.
            let whole_from_rest = !gliding
                && drift.round() != 0.
                && (drift - drift.round()).abs() <= WHOLE_SLACK
                && (before.offset[edge] - rest_now).abs() <= MOTION_SLACK;
            let crossed_half = step != 0. && (before.offset[edge] - rest_now).abs() > 0.5;
            let moves = match gliding {
                true => drift.abs() > MOTION_SLACK,
                false => !whole_from_rest && (drift.abs() > MOTION_SLACK || crossed_half),
            };
            // Lengths rounding onto the grid move an edge by a pixel at most, and the edge stays
            // where it was drawn and settles from there. The part of the step an animation set on
            // this node or a box around it is left out, since a header a scroll moves would lag
            // behind it otherwise. A step that comes from an animated neighbour cannot be told
            // apart and is still lost, so what the edge keeps is bounded.
            let rounded = step - moved.driven[edge];
            let kept = before.offset[edge] - rounded;
            let lands = landing
                && (gliding || !whole_from_rest)
                && (rounded.abs() > MOTION_SLACK
                    || (gliding && step != 0. && moved.driven[edge] == 0.))
                && rounded.abs() <= 1. + MOTION_SLACK
                && kept.abs() <= 1.5 + MOTION_SLACK;
            (moved.edges[edge], moved.hold[edge], moved.anchor[edge]) =
                match (lands, motion && moves) {
                    (true, _) => {
                        moved.carry[edge] = kept;
                        (Edge::Held, Duration::ZERO, now[edge])
                    }
                    (false, true) => (Edge::Held, SETTLE_HOLD, now[edge]),
                    // an edge holds while its lengths keep their fractions, so the two settle together
                    _ if gliding && springing => (
                        Edge::Held,
                        hold.saturating_sub(elapsed),
                        before.anchor[edge],
                    ),
                    _ if gliding && !hold.is_zero() => (
                        Edge::Held,
                        hold.saturating_sub(elapsed),
                        before.anchor[edge],
                    ),
                    _ if gliding => (Edge::Settling, Duration::ZERO, before.anchor[edge]),
                    _ => (
                        Edge::Resting,
                        Duration::ZERO,
                        match !motion || whole_from_rest {
                            true => now[edge],
                            false => before.anchor[edge],
                        },
                    ),
                };
        }
        moved
    }

    /// Remembers where `id` was placed this frame, which edges were drawn off the grid, how long
    /// each still holds and how far each was drawn from where layout put it.
    fn record(
        &mut self,
        id: LayoutId,
        edges: [f32; 4],
        anchor: [f32; 4],
        gliding: [bool; 4],
        offset: [f32; 4],
        moved: &Moved,
    ) {
        let frame = self.cache.frame;
        if let Some(node) = self.cache.nodes.get_mut(node_key(id.0)) {
            node.placed = Some(Placed {
                frame,
                edges,
                anchor,
                gliding,
                hold: moved.hold.map(Hold::from),
                offset,
            });
            node.carry = std::array::from_fn(|edge| Carry {
                step: moved.step[edge],
                driven: moved.driven[edge],
            });
        }
    }

    /// Lays `root` out in place of `node`, a node of another tree laid out this frame. Call it
    /// before [`Self::compute_layout`] computes `root`.
    pub(crate) fn stand_in(&mut self, root: LayoutId, node: LayoutId) {
        self.stand_ins.insert(root, node);
    }

    /// Where `id` stands this frame, with the boxes above it a root laid out in its place could
    /// look at for the grid. `None` before [`Self::layout_bounds`] has placed it.
    pub(crate) fn place(&self, id: LayoutId) -> Option<Place> {
        let unrounded = self.unrounded(id)?;
        let bounds = self.absolute_layouts.get(&id)?.bounds;
        let mut above = SmallVec::new();
        let mut node = self.above(id);
        while let Some(at) = node
            && let Some(layout) = self.absolute_layouts.get(&at)
        {
            above.push((layout.outer_origin, self.device_size(at)));
            node = self.above(at);
        }
        Some(Place {
            unrounded,
            bounds,
            above,
        })
    }

    /// Lays `root` out in place of the node that stood at `place` on an earlier frame, which
    /// this frame does not lay out. Every edge of the root's subtree rounds where it would
    /// have inside the node. Call it before [`Self::compute_layout`] computes `root`.
    pub(crate) fn stand_in_place(&mut self, root: LayoutId, place: &Place) {
        let phantom = match self.phantoms.get(self.phantoms_used) {
            Some(&node) => node,
            None => {
                let node = self
                    .taffy
                    .new_leaf(taffy::Style::default())
                    .expect(EXPECT_MESSAGE);
                self.phantoms.push(node);
                node
            }
        };
        self.phantoms_used += 1;
        let phantom = LayoutId(phantom);
        self.absolute_layouts.insert(
            phantom,
            AbsoluteLayout {
                bounds: place.bounds,
                outer_origin: place.unrounded.origin,
            },
        );
        let shift = place.unrounded.shift;
        if shift.x.is_some() || shift.y.is_some() {
            self.grid_shifts.insert(phantom, shift);
        }
        self.phantom_places.insert(phantom, place.clone());
        self.stand_ins.insert(root, phantom);
    }

    /// The size of a node in device pixels, a phantom's being that of the node it stands for.
    fn device_size(&self, id: LayoutId) -> Size<f32> {
        match self.phantom_places.get(&id) {
            Some(place) => place.unrounded.size,
            None => Size::from(self.taffy.layout(id.into()).expect(EXPECT_MESSAGE).size),
        }
    }

    /// Where a node was placed before rounding. `None` before [`Self::layout_bounds`] has placed
    /// it this frame.
    pub(crate) fn unrounded(&self, id: LayoutId) -> Option<Unrounded> {
        Some(Unrounded {
            origin: self.absolute_layouts.get(&id)?.outer_origin,
            size: Size::from(self.taffy.layout(id.into()).ok()?.size),
            shift: self.grid_shifts.get(&id).copied().unwrap_or_default(),
        })
    }

    /// The node above `id`: its parent, or for a root standing in for another node, that node.
    fn above(&self, id: LayoutId) -> Option<LayoutId> {
        match self.taffy.parent(id.0) {
            Some(parent) => Some(LayoutId::from(parent)),
            None => self.stand_ins.get(&id).copied(),
        }
    }

    /// How far the subtree rooted at `id` shifts as one to land on the device pixel grid. Each
    /// axis takes the shift from the nearest box, from `id` outwards, whose edges both land on
    /// the grid under one shift along it. The ancestors of `id` must already be placed.
    fn grid_shift(&self, id: LayoutId, origin: Point<f32>) -> Point<f32> {
        let residual = |at: f32| round_half_toward_zero(at) - at;
        let (mut x, mut y) = (None, None);
        let mut look = |origin: &Point<f32>, size: &Size<f32>| {
            if x.is_none() && spans_whole(origin.x, size.width) {
                x = Some(residual(origin.x));
            }
            if y.is_none() && spans_whole(origin.y, size.height) {
                y = Some(residual(origin.y));
            }
            x.is_some() && y.is_some()
        };
        let mut next = Some((id, origin));
        while let Some((at, origin)) = next {
            if look(&origin, &self.device_size(at)) {
                break;
            }
            // A phantom has no parent of its own, so the boxes the node it stands for had above
            // it are looked at in their place.
            if let Some(place) = self.phantom_places.get(&at) {
                for (origin, size) in &place.above {
                    if look(origin, size) {
                        break;
                    }
                }
                break;
            }
            next = self.above(at).and_then(|above| {
                let layout = self.absolute_layouts.get(&above)?;
                Some((above, layout.outer_origin))
            });
        }
        Point {
            x: x.unwrap_or_else(|| residual(origin.x)),
            y: y.unwrap_or_else(|| residual(origin.y)),
        }
    }
}

/// Whether a box from `at` spanning `length` device pixels lands both edges on the grid under one
/// shift, give or take the error layout arithmetic leaves. A length a hair short of whole, whose
/// edges round to either side of a half pixel, does not.
fn spans_whole(at: f32, length: f32) -> bool {
    let residual = |at: f32| round_half_toward_zero(at) - at;
    (residual(at) - residual(at + length)).abs() < WHOLE_SLACK
}

/// Whether `style` chose on or off the device pixel grid along each axis, `None` where it follows
/// its parent.
fn axis_snap(style: &Style) -> Point<Option<bool>> {
    Point {
        x: style.pixel_snap_x.or(style.pixel_snap),
        y: style.pixel_snap,
    }
}

/// Whether a node's authored lengths round to the grid before layout, which they do only while
/// it keeps the grid both ways. `snapping` is what the subtree it sits in does.
fn grid_snap(snap: Point<Option<bool>>, snapping: bool) -> bool {
    snap.x.unwrap_or(snapping) && snap.y.unwrap_or(snapping)
}

/// Where a node sits in its layout before its edges round to the device pixel grid, which decides
/// where the edges of a root laid out in its place land.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Unrounded {
    /// The origin in device pixels from the outermost root above the node, through any stand-ins.
    pub(crate) origin: Point<f32>,
    /// The size in device pixels.
    pub(crate) size: Size<f32>,
    /// How far the node and its subtree are shifted off the grid along each axis.
    pub(crate) shift: Point<Option<f32>>,
}

impl Unrounded {
    /// Whether a root laid out in place of a node standing at `self` rounds every edge where it
    /// would at `other`, moved along with the node. It does when the node keeps its size and
    /// shift and moved a whole number of device pixels, so its edges keep their place on the
    /// grid.
    pub(crate) fn lands_alike(&self, other: &Self) -> bool {
        let residual = |at: f32| round_half_toward_zero(at) - at;
        let alike = |a: f32, b: f32| {
            let moved = a - b;
            (moved - moved.round()).abs() < WHOLE_SLACK
                && (residual(a) - residual(b)).abs() < WHOLE_SLACK
        };
        self.size == other.size
            && self.shift == other.shift
            && alike(self.origin.x, other.origin.x)
            && alike(self.origin.y, other.origin.y)
    }
}

/// How the edges of a node moved since the last frame: across and down at its origin, then
/// across and down at the far corner.
#[derive(Clone, Copy, Default)]
struct Moved {
    edges: [Edge; 4],
    /// For how long each edge holds after this frame.
    hold: [Duration; 4],
    /// Whether the node's authored lengths still keep their fractions.
    springing: bool,
    /// How far from layout each edge was drawn in the last frame, or for an edge a landing length
    /// moved, how far it has to be drawn to stay where it was.
    carry: [f32; 4],
    /// Reference edge positions to record for slow-drift accumulation.
    anchor: [f32; 4],
    /// How far each edge moved since the last frame, in device pixels.
    step: [f32; 4],
    /// How much of `step` an animation asked for, rather than lengths rounding onto the grid.
    driven: [f32; 4],
}

/// How far an edge of the box around a node moved in one frame, and how much of that an
/// animation asked for, in device pixels.
#[derive(Clone, Copy, Default)]
struct Carry {
    step: f32,
    driven: f32,
}

/// How much of the `steps` a node's near and far edges took along an axis an animation asked for.
/// `around` is what the same edges of the box around the node did. `slid` says that the node's
/// own insets or margins changed, and `resized` that its own size did. An edge that kept its
/// place is never told to have moved.
fn driven_steps(
    steps: [f32; 2],
    around: Option<[Carry; 2]>,
    slid: bool,
    resized: bool,
) -> [f32; 2] {
    let around = around.unwrap_or_default();
    // Inside a box that changes size an edge moves with the side it is anchored to, or by a share
    // of both when it is centered.
    let grown_around = around[1].step - around[0].step;
    let carry = |step: f32| match grown_around.abs() > MOTION_SLACK {
        true => {
            let share = ((step - around[0].step) / grown_around).clamp(0., 1.);
            let between = |near: f32, far: f32| near + (far - near) * share;
            Carry {
                step: between(around[0].step, around[1].step),
                driven: between(around[0].driven, around[1].driven),
            }
        }
        false => around[0],
    };
    // `wanted` as far as the edge really moved that way.
    let within = |wanted: f32, moved: f32| match wanted * moved > 0. {
        true => wanted.abs().min(moved.abs()).copysign(moved),
        false => 0.,
    };
    let carries = steps.map(carry);
    let own = [steps[0] - carries[0].step, steps[1] - carries[1].step];
    let grown = match resized {
        true => steps[1] - steps[0],
        false => 0.,
    };
    let near = carries[0].driven
        + match slid {
            true => own[0],
            false => within(-grown, own[0]),
        };
    let far = carries[1].driven
        + match slid || resized {
            true => within(near + grown - carries[1].driven, own[1]),
            false => 0.,
        };
    let moved = |edge: usize, driven: f32| match steps[edge].abs() > MOTION_SLACK {
        true => driven,
        false => 0.,
    };
    [moved(0, near), moved(1, far)]
}

/// What an edge does this frame.
#[derive(Clone, Copy, Default, PartialEq)]
enum Edge {
    /// It sits on the grid.
    #[default]
    Resting,
    /// An animation moves it, or holds it while its lengths keep their fractions, so it keeps
    /// the distance from layout it was drawn at.
    Held,
    /// It stopped off the grid and eases onto it.
    Settling,
}

impl Moved {
    /// How far from layout to draw `edge` this frame, given the distance `rest` it is drawn at
    /// on the grid and the share `ease` of its distance to the grid an easing edge keeps. `None`
    /// when it is on the grid.
    fn offset(&self, edge: usize, rest: f32, ease: f32) -> Option<f32> {
        let carry = self.carry[edge];
        match self.edges[edge] {
            Edge::Resting => None,
            Edge::Held => Some(carry),
            Edge::Settling => {
                let eased = rest + (carry - rest) * ease;
                ((eased - rest).abs() > LANDED).then_some(eased)
            }
        }
    }
}

impl LayoutCache {
    fn evict_unrequested(
        &mut self,
        taffy: &mut TaffyTree,
        contexts: &mut SecondaryMap<DefaultKey, NodeContext>,
        dropped: Option<&[PathHash]>,
    ) {
        for id in self.free_nodes.drain(..) {
            self.nodes.remove(node_key(id));
            taffy.remove(id).expect(EXPECT_MESSAGE);
        }

        let frame = self.frame;
        let free_nodes = &mut self.free_nodes;
        let requested_of = |scope: &LayoutScope| match scope.frame == frame {
            true => scope.requested,
            false => 0,
        };
        let mut unused = Vec::new();
        match dropped {
            Some(dropped) => {
                for hash in self.requested_scopes.iter().chain(dropped) {
                    let Some(scope) = self.scopes.get_mut(hash) else {
                        continue;
                    };
                    match requested_of(scope) {
                        0 => unused.push(*hash),
                        requested => free_nodes.extend(scope.nodes.drain(requested..)),
                    }
                }
            }
            None => {
                for (hash, scope) in &mut self.scopes {
                    match requested_of(scope) {
                        0 => unused.push(*hash),
                        requested => free_nodes.extend(scope.nodes.drain(requested..)),
                    }
                }
            }
        }
        self.requested_scopes.clear();
        // A scope nobody requested is kept whole, linked as it was laid out last.
        for hash in unused {
            let Some(scope) = self.scopes.remove(&hash) else {
                continue;
            };
            self.retired_clock += 1;
            self.retired_nodes += scope.nodes.len();
            self.retired_order.push_back((self.retired_clock, hash));
            self.retired.insert(hash, (self.retired_clock, scope));
        }
        // A scope taken back leaves its entry behind, so the queue is compacted once stale
        // entries outnumber live ones.
        if self.retired_order.len() > 2 * self.retired.len() + 64 {
            let retired = &self.retired;
            self.retired_order
                .retain(|(stamp, hash)| retired.get(hash).is_some_and(|(kept, _)| kept == stamp));
        }
        while self.retired_nodes > RETIRED_NODES {
            let Some((stamp, hash)) = self.retired_order.pop_front() else {
                break;
            };
            if self
                .retired
                .get(&hash)
                .is_some_and(|(kept, _)| *kept == stamp)
                && let Some((_, scope)) = self.retired.remove(&hash)
            {
                self.retired_nodes -= scope.nodes.len();
                self.free_nodes.extend(scope.nodes);
            }
        }

        // Every node an element requested this frame had its children set to nodes also
        // requested this frame, so an unrequested node's parent is unrequested too, kept in a
        // retired scope, or it has none. Clearing their children and taking them out of a
        // retired parent therefore detaches all of them without touching the live tree.
        // Measure functions can hold on to anything, so they're dropped now rather than when
        // the node is reused or removed.
        for &id in &self.free_nodes {
            contexts.remove(node_key(id));
            if taffy.child_count(id) > 0 {
                taffy.set_children(id, &[]).expect(EXPECT_MESSAGE);
            }
            if let Some(parent) = taffy.parent(id) {
                taffy.remove_child(parent, id).expect(EXPECT_MESSAGE);
            }
        }
        debug_assert!(self.free_nodes.iter().all(|&id| taffy.parent(id).is_none()));
        self.frame += 1;
    }
}

/// A unique identifier for a layout node, generated when requesting a layout from Taffy
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[repr(transparent)]
pub struct LayoutId(NodeId);

impl LayoutId {
    fn to_taffy_slice(node_ids: &[Self]) -> &[taffy::NodeId] {
        // SAFETY: LayoutId is repr(transparent) to taffy::tree::NodeId.
        unsafe { std::mem::transmute::<&[LayoutId], &[taffy::NodeId]>(node_ids) }
    }
}

impl std::hash::Hash for LayoutId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        u64::from(self.0).hash(state);
    }
}

impl From<NodeId> for LayoutId {
    fn from(node_id: NodeId) -> Self {
        Self(node_id)
    }
}

impl From<LayoutId> for NodeId {
    fn from(layout_id: LayoutId) -> NodeId {
        layout_id.0
    }
}

// A leaf given the device pixels it requested must still fit. Division can
// round down (36 / 1.2 = 29.999998), even though 30 * 1.2 rounds to 36.
fn logical_measurement_limit(device: f32, scale_factor: f32) -> Pixels {
    let logical = device / scale_factor;
    let next = logical.next_up();
    Pixels(if next * scale_factor == device {
        next
    } else {
        logical
    })
}

fn snap_measured_size_to_device_pixels(size: Size<Pixels>, scale_factor: f32) -> Size<f32> {
    size.map(|d| {
        let logical = d.0.max(0.);
        let device = logical * scale_factor;
        // Conversely, returning the given limit must not request another
        // pixel when multiplication rounds up (27 / 1.2 * 1.2 = 27.000002).
        let floor = device.floor();
        if floor / scale_factor == logical {
            floor
        } else {
            device.ceil()
        }
    })
}

fn border_widths_to_taffy(
    widths: &Edges<AbsoluteLength>,
    rem_size: Pixels,
    scale_factor: f32,
) -> TaffyRect<taffy::style::LengthPercentage> {
    let snap = |w: &AbsoluteLength| {
        taffy::style::LengthPercentage::length(round_stroke_to_device_pixel(
            w.to_pixels(rem_size).0,
            scale_factor,
        ))
    };
    TaffyRect {
        top: snap(&widths.top),
        right: snap(&widths.right),
        bottom: snap(&widths.bottom),
        left: snap(&widths.left),
    }
}

/// How authored lengths turn into device pixels: rounded onto the grid, or scaled with their
/// fractions kept for a node that chose to leave it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Grid {
    scale_factor: f32,
    snap: bool,
    /// The `Loose` bits of the lengths an animation is changing, which keep their fractions.
    loose: u32,
}

/// Bits naming each authored length that rounds to the grid before layout, so the ones an
/// animation changes keep their fractions while the rest round. A size takes two bits from its
/// first, width then height, and a set of edges four, top, right, bottom then left.
struct Loose;

impl Loose {
    const SIZE: u32 = 1;
    const MIN_SIZE: u32 = 1 << 2;
    const MAX_SIZE: u32 = 1 << 4;
    const INSET: u32 = 1 << 6;
    const MARGIN: u32 = 1 << 10;
    const PADDING: u32 = 1 << 14;
    const GAP: u32 = 1 << 18;
    const FLEX_BASIS: u32 = 1 << 20;

    /// The bits of the sides of `edges` that differ from `was` by other than whole device pixels
    /// of `(rem_size, scale_factor)`, from `first` on. A length already in `loose` refreshes on
    /// any change so motion passing through an integer pixel-per-frame speed stays loose.
    fn edges<T: PartialEq + Clone + Debug + Default + Step>(
        edges: &Edges<T>,
        was: &Edges<T>,
        first: u32,
        loose: u32,
        (rem_size, scale_factor): (Pixels, f32),
    ) -> u32 {
        let moved = |now: &T, was: &T, bit: u32| {
            now != was && (loose & bit != 0 || !now.steps_whole(was, rem_size, scale_factor))
        };
        [
            moved(&edges.top, &was.top, first),
            moved(&edges.right, &was.right, first << 1),
            moved(&edges.bottom, &was.bottom, first << 2),
            moved(&edges.left, &was.left, first << 3),
        ]
        .into_iter()
        .enumerate()
        .filter(|(_, changed)| *changed)
        .fold(0, |bits, (side, _)| bits | first << side)
    }

    /// The bits of the axes of `size` that differ from `was` by other than whole device pixels
    /// of `(rem_size, scale_factor)`, from `first` on.
    fn size<T: PartialEq + Clone + Debug + Default + Step>(
        size: &Size<T>,
        was: &Size<T>,
        first: u32,
        loose: u32,
        (rem_size, scale_factor): (Pixels, f32),
    ) -> u32 {
        let moved = |now: &T, was: &T, bit: u32| {
            now != was && (loose & bit != 0 || !now.steps_whole(was, rem_size, scale_factor))
        };
        let width = match moved(&size.width, &was.width, first) {
            true => first,
            false => 0,
        };
        let height = match moved(&size.height, &was.height, first << 1) {
            true => first << 1,
            false => 0,
        };
        width | height
    }
}

/// A length that can tell whether it moved from another by whole device pixels.
trait Step {
    /// Whether the length differs from `was` by a non-zero whole number of device pixels at
    /// `scale_factor` (or zero device pixels), so it keeps its fraction and rounds where it did,
    /// only moved. Sub-pixel steps below `WHOLE_SLACK` are not whole-pixel steps.
    fn steps_whole(&self, was: &Self, rem_size: Pixels, scale_factor: f32) -> bool;
}

impl Step for AbsoluteLength {
    fn steps_whole(&self, was: &Self, rem_size: Pixels, scale_factor: f32) -> bool {
        let step = (self.to_pixels(rem_size) - was.to_pixels(rem_size)).0 * scale_factor;
        step == 0. || (step.round() != 0. && (step - step.round()).abs() <= WHOLE_SLACK)
    }
}

impl Step for DefiniteLength {
    fn steps_whole(&self, was: &Self, rem_size: Pixels, scale_factor: f32) -> bool {
        match (self, was) {
            (DefiniteLength::Absolute(now), DefiniteLength::Absolute(was)) => {
                now.steps_whole(was, rem_size, scale_factor)
            }
            _ => false,
        }
    }
}

impl Step for Length {
    fn steps_whole(&self, was: &Self, rem_size: Pixels, scale_factor: f32) -> bool {
        match (self, was) {
            (Length::Definite(now), Length::Definite(was)) => {
                now.steps_whole(was, rem_size, scale_factor)
            }
            _ => false,
        }
    }
}

/// `edges` in device pixels, each side rounded unless its `Loose` bit from `first` on is loose.
fn loose_edges<T: ToTaffy<U>, U>(
    edges: &Edges<T>,
    rem_size: Pixels,
    grid: Grid,
    first: u32,
) -> TaffyRect<U>
where
    T: Clone + Debug + Default + PartialEq,
{
    TaffyRect {
        top: edges.top.to_taffy(rem_size, grid.of(first)),
        right: edges.right.to_taffy(rem_size, grid.of(first << 1)),
        bottom: edges.bottom.to_taffy(rem_size, grid.of(first << 2)),
        left: edges.left.to_taffy(rem_size, grid.of(first << 3)),
    }
}

/// `size` in device pixels, each axis rounded unless its `Loose` bit from `first` on is loose.
fn loose_size<T: ToTaffy<U>, U>(
    size: &Size<T>,
    rem_size: Pixels,
    grid: Grid,
    first: u32,
) -> TaffySize<U>
where
    T: Clone + Debug + Default + PartialEq,
{
    TaffySize {
        width: size.width.to_taffy(rem_size, grid.of(first)),
        height: size.height.to_taffy(rem_size, grid.of(first << 1)),
    }
}

impl Grid {
    fn new(scale_factor: f32, snap: Option<bool>) -> Self {
        Self {
            scale_factor,
            snap: snap != Some(false),
            loose: 0,
        }
    }

    /// The same grid with the lengths in `loose`, a set of `Loose` bits, keeping their fractions.
    fn loosen(self, loose: u32) -> Self {
        Self { loose, ..self }
    }

    /// How the lengths under the `Loose` bit `length` turn into device pixels.
    fn of(self, length: u32) -> Self {
        Self {
            snap: self.snap && self.loose & length == 0,
            loose: 0,
            ..self
        }
    }

    /// A logical length in device pixels.
    fn place(self, logical: f32) -> f32 {
        match self.snap {
            true => round_to_device_pixel(logical, self.scale_factor),
            false => logical * self.scale_factor,
        }
    }
}

trait ToTaffy<Output> {
    fn to_taffy(&self, rem_size: Pixels, grid: Grid) -> Output;
}

// Conversion reads the copied fields, not `Style`, so a field can't affect layout
// without also being compared to decide whether to convert again.
macro_rules! layout_style {
    ($($field:ident: $field_type:ty),* $(,)?) => {
        /// The fields of a [`Style`] that affect layout, and what their lengths are
        /// resolved against.
        #[derive(Clone, Debug)]
        struct LayoutStyle {
            rem_size: Pixels,
            grid: Grid,
            $($field: $field_type,)*
        }

        impl LayoutStyle {
            fn new(style: &Style, rem_size: Pixels, grid: Grid) -> Self {
                Self {
                    rem_size,
                    grid,
                    $($field: Clone::clone(&style.$field),)*
                }
            }

            fn matches(&self, style: &Style, rem_size: Pixels, grid: Grid) -> bool {
                self.rem_size == rem_size
                    && self.grid == grid
                    $(&& self.$field == style.$field)*
            }
        }
    };
}

layout_style! {
    display: crate::Display,
    overflow: Point<crate::Overflow>,
    scrollbar_width: AbsoluteLength,
    position: crate::Position,
    inset: Edges<Length>,
    size: Size<Length>,
    min_size: Size<Length>,
    max_size: Size<Length>,
    aspect_ratio: Option<f32>,
    margin: Edges<Length>,
    padding: Edges<DefiniteLength>,
    border_widths: Edges<AbsoluteLength>,
    align_items: Option<crate::AlignItems>,
    align_self: Option<crate::AlignSelf>,
    align_content: Option<crate::AlignContent>,
    justify_content: Option<crate::JustifyContent>,
    gap: Size<DefiniteLength>,
    flex_direction: crate::FlexDirection,
    flex_wrap: crate::FlexWrap,
    flex_basis: Length,
    flex_grow: f32,
    flex_shrink: f32,
    grid_rows: Option<GridTemplate>,
    grid_cols: Option<GridTemplate>,
    grid_location: Option<crate::GridLocation>,
}

impl LayoutStyle {
    /// Whether `style` could belong to the same element, one an animation changed some lengths
    /// or flex factors of. It differs at most in those values, never in the units of its lengths
    /// or whether they are set.
    fn same_kind(&self, style: &Style) -> bool {
        fn edges<T: PartialEq + Clone + Debug + Default>(
            a: &Edges<T>,
            b: &Edges<T>,
            kind: fn(&T) -> u8,
        ) -> bool {
            kind(&a.top) == kind(&b.top)
                && kind(&a.right) == kind(&b.right)
                && kind(&a.bottom) == kind(&b.bottom)
                && kind(&a.left) == kind(&b.left)
        }
        fn size<T: PartialEq + Clone + Debug + Default>(
            a: &Size<T>,
            b: &Size<T>,
            kind: fn(&T) -> u8,
        ) -> bool {
            kind(&a.width) == kind(&b.width) && kind(&a.height) == kind(&b.height)
        }
        fn definite(length: &DefiniteLength) -> u8 {
            match length {
                DefiniteLength::Absolute(AbsoluteLength::Pixels(_)) => 0,
                DefiniteLength::Absolute(AbsoluteLength::Rems(_)) => 1,
                DefiniteLength::Fraction(_) => 2,
            }
        }
        fn length(length: &Length) -> u8 {
            match length {
                Length::Definite(length) => definite(length),
                Length::Auto => 3,
            }
        }
        self.display == style.display
            && self.overflow == style.overflow
            && self.scrollbar_width == style.scrollbar_width
            && self.position == style.position
            && self.aspect_ratio == style.aspect_ratio
            && self.border_widths == style.border_widths
            && self.align_items == style.align_items
            && self.align_self == style.align_self
            && self.align_content == style.align_content
            && self.justify_content == style.justify_content
            && self.flex_direction == style.flex_direction
            && self.flex_wrap == style.flex_wrap
            && self.grid_rows == style.grid_rows
            && self.grid_cols == style.grid_cols
            && self.grid_location == style.grid_location
            && edges(&self.inset, &style.inset, length)
            && size(&self.size, &style.size, length)
            && size(&self.min_size, &style.min_size, length)
            && size(&self.max_size, &style.max_size, length)
            && edges(&self.margin, &style.margin, length)
            && edges(&self.padding, &style.padding, definite)
            && size(&self.gap, &style.gap, definite)
            && length(&self.flex_basis) == length(&style.flex_basis)
    }

    /// Along which axes `style` changes the insets or margins that place the node.
    fn slides_to(&self, style: &Style) -> Point<bool> {
        Point {
            x: self.inset.left != style.inset.left
                || self.inset.right != style.inset.right
                || self.margin.left != style.margin.left
                || self.margin.right != style.margin.right,
            y: self.inset.top != style.inset.top
                || self.inset.bottom != style.inset.bottom
                || self.margin.top != style.margin.top
                || self.margin.bottom != style.margin.bottom,
        }
    }

    /// Along which axes `style` changes the node's authored size.
    fn resizes_to(&self, style: &Style) -> Point<bool> {
        Point {
            x: self.size.width != style.size.width,
            y: self.size.height != style.size.height,
        }
    }

    /// Which authored lengths, the ones that round to the grid before layout, `style` changes
    /// by other than whole device pixels, as `Loose` bits. A length that moves by whole device
    /// pixels, as a sticky offset a scroll moves does, keeps its fraction and rounds as before,
    /// so it has nothing to keep.
    fn changed_lengths(
        &self,
        style: &Style,
        rem_size: Pixels,
        scale_factor: f32,
        loose: u32,
    ) -> u32 {
        let grid = (rem_size, scale_factor);
        let basis = match self.flex_basis != style.flex_basis
            && (loose & Loose::FLEX_BASIS != 0
                || !style
                    .flex_basis
                    .steps_whole(&self.flex_basis, rem_size, scale_factor))
        {
            true => Loose::FLEX_BASIS,
            false => 0,
        };
        Loose::size(&style.size, &self.size, Loose::SIZE, loose, grid)
            | Loose::size(
                &style.min_size,
                &self.min_size,
                Loose::MIN_SIZE,
                loose,
                grid,
            )
            | Loose::size(
                &style.max_size,
                &self.max_size,
                Loose::MAX_SIZE,
                loose,
                grid,
            )
            | Loose::edges(&style.inset, &self.inset, Loose::INSET, loose, grid)
            | Loose::edges(&style.margin, &self.margin, Loose::MARGIN, loose, grid)
            | Loose::edges(&style.padding, &self.padding, Loose::PADDING, loose, grid)
            | Loose::size(&style.gap, &self.gap, Loose::GAP, loose, grid)
            | basis
    }

    fn to_taffy(&self) -> taffy::style::Style {
        use taffy::style_helpers::{fr, length, minmax, repeat};

        let rem_size = self.rem_size;
        let grid = self.grid;

        fn to_grid_line(
            placement: &Range<crate::GridPlacement>,
        ) -> taffy::Line<taffy::GridPlacement> {
            taffy::Line {
                start: placement.start.into(),
                end: placement.end.into(),
            }
        }

        fn to_grid_repeat<T: taffy::style::CheapCloneStr>(
            unit: &Option<GridTemplate>,
        ) -> Vec<taffy::GridTemplateComponent<T>> {
            unit.map(|template| {
                match template.min_size {
                    // grid-template-*: repeat(<number>, minmax(0, 1fr));
                    crate::GridTemplateMinSize::Zero => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(length(0.0_f32), fr(1.0_f32))],
                        )]
                    }
                    // grid-template-*: repeat(<number>, minmax(min-content, 1fr));
                    crate::GridTemplateMinSize::MinContent => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(min_content(), fr(1.0_f32))],
                        )]
                    }
                    // grid-template-*: repeat(<number>, minmax(0, max-content))
                    crate::GridTemplateMinSize::MaxContent => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(length(0.0_f32), max_content())],
                        )]
                    }
                }
            })
            .unwrap_or_default()
        }

        taffy::style::Style {
            display: self.display.into(),
            overflow: self.overflow.into(),
            scrollbar_width: self.scrollbar_width.to_taffy(rem_size, grid),
            position: self.position.into(),
            inset: loose_edges(&self.inset, rem_size, grid, Loose::INSET),
            size: loose_size(&self.size, rem_size, grid, Loose::SIZE),
            min_size: loose_size(&self.min_size, rem_size, grid, Loose::MIN_SIZE),
            max_size: loose_size(&self.max_size, rem_size, grid, Loose::MAX_SIZE),
            aspect_ratio: self.aspect_ratio,
            margin: loose_edges(&self.margin, rem_size, grid, Loose::MARGIN),
            padding: loose_edges(&self.padding, rem_size, grid, Loose::PADDING),
            border: border_widths_to_taffy(&self.border_widths, rem_size, grid.scale_factor),
            align_items: self.align_items.map(Into::into).unwrap_or_default(),
            align_self: self.align_self.map(|x| x.into()),
            align_content: self.align_content.map(Into::into).unwrap_or_default(),
            justify_content: self.justify_content.map(Into::into).unwrap_or_default(),
            gap: loose_size(&self.gap, rem_size, grid, Loose::GAP),
            flex_direction: self.flex_direction.into(),
            flex_wrap: self.flex_wrap.into(),
            flex_basis: self
                .flex_basis
                .to_taffy(rem_size, grid.of(Loose::FLEX_BASIS)),
            flex_grow: self.flex_grow,
            flex_shrink: self.flex_shrink,
            grid_template_rows: to_grid_repeat(&self.grid_rows),
            grid_template_columns: to_grid_repeat(&self.grid_cols),
            grid_row: self
                .grid_location
                .as_ref()
                .map(|location| to_grid_line(&location.row))
                .unwrap_or_default(),
            grid_column: self
                .grid_location
                .as_ref()
                .map(|location| to_grid_line(&location.column))
                .unwrap_or_default(),
            ..Default::default()
        }
    }
}

impl ToTaffy<f32> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, grid: Grid) -> f32 {
        grid.place(self.to_pixels(rem_size).0)
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for Length {
    fn to_taffy(&self, rem_size: Pixels, grid: Grid) -> taffy::prelude::LengthPercentageAuto {
        match self {
            Length::Definite(length) => length.to_taffy(rem_size, grid),
            Length::Auto => taffy::prelude::LengthPercentageAuto::auto(),
        }
    }
}

impl ToTaffy<taffy::style::Dimension> for Length {
    fn to_taffy(&self, rem_size: Pixels, grid: Grid) -> taffy::prelude::Dimension {
        match self {
            Length::Definite(length) => length.to_taffy(rem_size, grid),
            Length::Auto => taffy::prelude::Dimension::auto(),
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentage> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, grid: Grid) -> taffy::style::LengthPercentage {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, grid),
            DefiniteLength::Fraction(fraction) => {
                taffy::style::LengthPercentage::percent(*fraction)
            }
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, grid: Grid) -> taffy::style::LengthPercentageAuto {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, grid),
            DefiniteLength::Fraction(fraction) => {
                taffy::style::LengthPercentageAuto::percent(*fraction)
            }
        }
    }
}

impl ToTaffy<taffy::style::Dimension> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, grid: Grid) -> taffy::style::Dimension {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, grid),
            DefiniteLength::Fraction(fraction) => taffy::style::Dimension::percent(*fraction),
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentage> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, grid: Grid) -> taffy::style::LengthPercentage {
        taffy::style::LengthPercentage::length(self.to_taffy(rem_size, grid))
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, grid: Grid) -> taffy::style::LengthPercentageAuto {
        taffy::style::LengthPercentageAuto::length(self.to_taffy(rem_size, grid))
    }
}

impl ToTaffy<taffy::style::Dimension> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, grid: Grid) -> taffy::style::Dimension {
        taffy::style::Dimension::length(self.to_taffy(rem_size, grid))
    }
}

impl<T, T2> From<TaffyPoint<T>> for Point<T2>
where
    T: Into<T2>,
    T2: Clone + Debug + Default + PartialEq,
{
    fn from(point: TaffyPoint<T>) -> Point<T2> {
        Point {
            x: point.x.into(),
            y: point.y.into(),
        }
    }
}

impl<T, T2> From<Point<T>> for TaffyPoint<T2>
where
    T: Into<T2> + Clone + Debug + Default + PartialEq,
{
    fn from(val: Point<T>) -> Self {
        TaffyPoint {
            x: val.x.into(),
            y: val.y.into(),
        }
    }
}

impl<T, U> From<TaffySize<T>> for Size<U>
where
    T: Into<U>,
    U: Clone + Debug + Default + PartialEq,
{
    fn from(taffy_size: TaffySize<T>) -> Self {
        Size {
            width: taffy_size.width.into(),
            height: taffy_size.height.into(),
        }
    }
}

impl<T, U> From<Size<T>> for TaffySize<U>
where
    T: Into<U> + Clone + Debug + Default + PartialEq,
{
    fn from(size: Size<T>) -> Self {
        TaffySize {
            width: size.width.into(),
            height: size.height.into(),
        }
    }
}

/// The space available for an element to be laid out in
#[derive(Copy, Clone, Default, Debug, Eq, PartialEq)]
pub enum AvailableSpace {
    /// The amount of space available is the specified number of pixels
    Definite(Pixels),
    /// The amount of space available is indefinite and the node should be laid out under a min-content constraint
    #[default]
    MinContent,
    /// The amount of space available is indefinite and the node should be laid out under a max-content constraint
    MaxContent,
}

impl AvailableSpace {
    /// Returns a `Size` with both width and height set to `AvailableSpace::MinContent`.
    ///
    /// This function is useful when you want to create a `Size` with the minimum content constraints
    /// for both dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use gpui::AvailableSpace;
    /// let min_content_size = AvailableSpace::min_size();
    /// assert_eq!(min_content_size.width, AvailableSpace::MinContent);
    /// assert_eq!(min_content_size.height, AvailableSpace::MinContent);
    /// ```
    pub const fn min_size() -> Size<Self> {
        Size {
            width: Self::MinContent,
            height: Self::MinContent,
        }
    }
}

impl From<AvailableSpace> for TaffyAvailableSpace {
    fn from(space: AvailableSpace) -> TaffyAvailableSpace {
        match space {
            AvailableSpace::Definite(Pixels(value)) => TaffyAvailableSpace::Definite(value),
            AvailableSpace::MinContent => TaffyAvailableSpace::MinContent,
            AvailableSpace::MaxContent => TaffyAvailableSpace::MaxContent,
        }
    }
}

impl From<TaffyAvailableSpace> for AvailableSpace {
    fn from(space: TaffyAvailableSpace) -> AvailableSpace {
        match space {
            TaffyAvailableSpace::Definite(value) => AvailableSpace::Definite(Pixels(value)),
            TaffyAvailableSpace::MinContent => AvailableSpace::MinContent,
            TaffyAvailableSpace::MaxContent => AvailableSpace::MaxContent,
        }
    }
}

impl From<Pixels> for AvailableSpace {
    fn from(pixels: Pixels) -> Self {
        AvailableSpace::Definite(pixels)
    }
}

impl From<Size<Pixels>> for Size<AvailableSpace> {
    fn from(size: Size<Pixels>) -> Self {
        Size {
            width: AvailableSpace::Definite(size.width),
            height: AvailableSpace::Definite(size.height),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AnyElement, AnyWindowHandle, AppContext as _, Context, Element, ElementId, GlobalElementId,
        InspectorElementId, InteractiveElement as _, IntoElement, ParentElement as _, Render,
        Styled as _, StyledText, TestAppContext, TestBackgroundExecutorExt as _, TextAlign,
        TextLayout, canvas, div, px,
        randomized_element_tree::{RandomizedElementTree, RandomizedElementTreeConfig},
        rems,
    };
    use proptest::prelude::*;
    use std::{cell::Cell, rc::Rc};

    type Frame = Box<dyn Fn(&mut Window) -> AnyElement>;

    struct FrameView {
        frame: Rc<Cell<usize>>,
        frames: Rc<Vec<Frame>>,
    }

    impl Render for FrameView {
        fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            (self.frames[self.frame.get()])(window)
        }
    }

    /// Draws each frame in a window that keeps its layout nodes and in one that rebuilds
    /// them, checking that every element with a debug selector has the same bounds in
    /// both.
    fn assert_frames_match_uncached(cx: &mut TestAppContext, frames: Vec<Frame>) {
        assert_frames_match_uncached_with(cx, frames, |_| {}, |_| ());
    }

    /// Observes each frame after drawing it with retained and rebuilt layout nodes.
    fn assert_frames_match_uncached_with<T>(
        cx: &mut TestAppContext,
        frames: Vec<Frame>,
        mut before_cached: impl FnMut(&mut Window),
        mut after_draw: impl FnMut(&Window) -> T,
    ) -> Vec<[T; 2]> {
        let frames = Rc::new(frames);
        let frame = Rc::new(Cell::new(0));
        let windows = [false, true].map(|rebuild| {
            let frames = frames.clone();
            let frame = frame.clone();
            let window = cx.open_window(size(px(800.), px(600.)), move |_, _| FrameView {
                frame,
                frames,
            });
            (AnyWindowHandle::from(window), rebuild)
        });
        let mut observations = Vec::new();
        for index in 0..frames.len() {
            frame.set(index);
            let [cached, uncached] = windows.map(|(window, rebuild)| {
                cx.update_window(window, |_, window, cx| {
                    if rebuild {
                        window.clear_layout_cache();
                    } else {
                        before_cached(window);
                    }
                    window.refresh();
                    window.draw(cx).clear(cx);
                    let observation = after_draw(window);
                    let mut bounds = window
                        .rendered_frame
                        .debug_bounds
                        .iter()
                        .map(|(selector, bounds)| (selector.clone(), *bounds))
                        .collect::<Vec<_>>();
                    bounds.sort_by(|a, b| a.0.cmp(&b.0));
                    (bounds, observation)
                })
                .expect("window should remain open")
            });
            assert!(
                !uncached.0.is_empty(),
                "frame {index} has no debug selectors"
            );
            assert_eq!(cached.0, uncached.0, "frame {index}");
            observations.push([cached.1, uncached.1]);
        }
        observations
    }

    fn frame(render: impl Fn(&mut Window) -> AnyElement + 'static) -> Frame {
        Box::new(render)
    }

    /// A leaf whose size comes from its measure function, which captures it and is keyed
    /// by it.
    struct MeasuredLeaf {
        size: Size<Pixels>,
        measurements: Option<Rc<Cell<usize>>>,
    }

    impl MeasuredLeaf {
        fn new(size: Size<Pixels>) -> Self {
            Self {
                size,
                measurements: None,
            }
        }

        fn with_counter(size: Size<Pixels>, measurements: Rc<Cell<usize>>) -> Self {
            Self {
                size,
                measurements: Some(measurements),
            }
        }
    }

    impl Element for MeasuredLeaf {
        type RequestLayoutState = ();
        type PrepaintState = ();

        fn id(&self) -> Option<ElementId> {
            None
        }

        fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
            None
        }

        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            _: &mut App,
        ) -> (LayoutId, ()) {
            let measured = self.size;
            let measurements = self.measurements.clone();
            let layout_id = window.request_keyed_measured_layout(
                Style::default(),
                measured,
                move |_, _, _, _| {
                    if let Some(measurements) = &measurements {
                        measurements.set(measurements.get() + 1);
                    }
                    measured
                },
            );
            (layout_id, ())
        }

        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            _: &mut Window,
            _: &mut App,
        ) {
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            _: &mut (),
            _: &mut Window,
            _: &mut App,
        ) {
        }
    }

    #[crate::test]
    fn an_element_back_after_frames_away_finds_its_layout(cx: &mut TestAppContext) {
        // The element with an id leaves for two frames and comes back as it was, so its
        // retired scope still holds every node it needs.
        let tree = |shown: bool| {
            frame(move |_| {
                let mut root = div().flex().flex_col().child(
                    div()
                        .id("stays")
                        .h(px(10.))
                        .debug_selector(|| "stays".into()),
                );
                if shown {
                    root = root.child(
                        div()
                            .id("away")
                            .flex()
                            .p(px(3.))
                            .debug_selector(|| "away".into())
                            .child(div().w(px(20.)).h(px(4.)))
                            .child(MeasuredLeaf::new(size(px(7.), px(9.)))),
                    );
                }
                root.into_any_element()
            })
        };
        let fresh = assert_frames_match_uncached_with(
            cx,
            vec![tree(true), tree(false), tree(false), tree(true)],
            |_| {},
            |window| window.fresh_layout_nodes(),
        );
        assert_eq!(fresh[3][0], fresh[2][0], "the element back finds its nodes");
    }

    /// A page with many elements leaves its slots behind. Compacting frees them without a
    /// difference in the next frame, whose elements still find their nodes.
    #[crate::test]
    fn compacting_after_a_large_page_keeps_the_nodes_still_drawn(cx: &mut TestAppContext) {
        let page = |rows: usize| {
            frame(move |_| {
                div()
                    .flex()
                    .flex_col()
                    .children((0..rows).map(|row| {
                        div()
                            .id(row)
                            .flex()
                            .p(px(3.))
                            .debug_selector(move || format!("row-{row}"))
                            .child(MeasuredLeaf::new(size(px(7. + row as f32), px(9.))))
                            .child(div().flex_1().h(px(4.)))
                    }))
                    .into_any_element()
            })
        };
        let mut drawn = 0;
        let counts = assert_frames_match_uncached_with(
            cx,
            vec![page(1500), page(20), page(20), page(21), page(400)],
            |window| {
                if drawn == 3 {
                    window.compact();
                }
                drawn += 1;
            },
            |window| (window.fresh_layout_nodes(), window.layout_slots()),
        );
        let [(fresh, slots), (fresh_after, slots_after)] = [counts[2][0], counts[3][0]];
        assert_eq!(fresh_after, fresh + 3, "only the new row takes new nodes");
        assert!(slots >= 4500 && slots_after < 256, "{slots} {slots_after}");
    }

    #[crate::test]
    fn an_element_leaving_every_other_frame_keeps_the_retired_queue_bounded(
        cx: &mut TestAppContext,
    ) {
        let tree = |shown: bool| {
            frame(move |_| {
                let mut root = div().flex().debug_selector(|| "root".into());
                if shown {
                    root = root.child(div().id("blinks").w(px(20.)).h(px(4.)));
                }
                root.into_any_element()
            })
        };
        let frames = (0..400).map(|ix| tree(ix % 2 == 0)).collect();
        let queued = assert_frames_match_uncached_with(
            cx,
            frames,
            |_| {},
            |window| window.retired_queue_len(),
        );
        assert!(
            queued.iter().flatten().all(|&len| len <= 2 * 2 + 64 + 1),
            "{:?}",
            &queued[queued.len() - 10..]
        );
    }

    #[crate::test]
    fn stretched_root_style_is_restored_when_its_node_is_reused(cx: &mut TestAppContext) {
        // Elements without IDs are matched by request order, and children request first,
        // so the second frame's child reuses the first frame's root node.
        assert_frames_match_uncached(
            cx,
            vec![
                frame(|_| div().debug_selector(|| "root".into()).into_any_element()),
                frame(|_| {
                    div()
                        .size(px(100.))
                        .child(div().debug_selector(|| "child".into()))
                        .into_any_element()
                }),
            ],
        );
    }

    #[crate::test]
    fn root_is_detached_from_a_parent_no_longer_requested(cx: &mut TestAppContext) {
        // The second frame's root reuses the first frame's innermost node, whose parent
        // sat inside padding.
        assert_frames_match_uncached(
            cx,
            vec![
                frame(|_| {
                    div()
                        .p(px(10.))
                        .child(
                            div()
                                .p(px(7.))
                                .child(div().size(px(5.)).debug_selector(|| "leaf".into())),
                        )
                        .into_any_element()
                }),
                frame(|_| {
                    div()
                        .size(px(50.))
                        .debug_selector(|| "root".into())
                        .into_any_element()
                }),
            ],
        );
    }

    #[crate::test]
    fn root_is_detached_from_a_parent_whose_scope_was_not_requested(cx: &mut TestAppContext) {
        // The element keeps its node through its ID while nothing requests the scope its old
        // parent is in, which is still kept until the frame ends.
        let named = || {
            div()
                .id("named")
                .size(px(50.))
                .debug_selector(|| "named".into())
        };
        assert_frames_match_uncached(
            cx,
            vec![
                frame(move |_| {
                    div()
                        .p(px(10.))
                        .child(div().p(px(7.)).child(named()))
                        .into_any_element()
                }),
                frame(move |_| named().into_any_element()),
            ],
        );
    }

    #[crate::test]
    fn hidden_element_is_laid_out_again_when_shown(cx: &mut TestAppContext) {
        let with_child_shown = |shown: bool| {
            frame(move |_| {
                let mut child = div().size(px(20.)).debug_selector(|| "child".into());
                if !shown {
                    child.style().display = Some(crate::Display::None);
                }
                div()
                    .flex()
                    .child(div().debug_selector(|| "wrapper".into()).child(child))
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![
                with_child_shown(false),
                with_child_shown(false),
                with_child_shown(true),
                with_child_shown(false),
                with_child_shown(true),
            ],
        );
    }

    #[crate::test]
    fn measured_leaf_is_measured_again_only_when_its_key_changes(cx: &mut TestAppContext) {
        let counter = Rc::new(Cell::new(0));
        let measured = |width: f32, height: f32| {
            let counter = counter.clone();
            frame(move |_| {
                div()
                    .flex()
                    .child(div().debug_selector(|| "wrapper".into()).child(
                        MeasuredLeaf::with_counter(size(px(width), px(height)), counter.clone()),
                    ))
                    .into_any_element()
            })
        };
        let measurements = assert_frames_match_uncached_with(
            cx,
            vec![
                measured(10., 10.),
                measured(10., 10.),
                measured(30., 20.),
                measured(30., 20.),
                measured(5., 40.),
            ],
            |_| counter.set(0),
            |_| counter.get(),
        );
        // Opening the window draws the first frame, so drawing it again measures nothing.
        let measured = measurements
            .iter()
            .map(|[count, _]| *count > 0)
            .collect::<Vec<_>>();
        assert_eq!(
            measured,
            [false, false, true, false, true],
            "measurements per frame: {measurements:?}"
        );
    }

    #[crate::test]
    fn rem_size_changes_resolve_lengths_again(cx: &mut TestAppContext) {
        let with_rem_size = |rem_size: f32| {
            frame(move |window| {
                window.set_rem_size(px(rem_size));
                div()
                    .flex()
                    .child(
                        div()
                            .w(rems(2.5))
                            .h(rems(1.25))
                            .debug_selector(|| "sized".into()),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![with_rem_size(16.), with_rem_size(13.), with_rem_size(13.)],
        );
    }

    #[crate::test]
    fn element_ids_reused_by_different_elements(cx: &mut TestAppContext) {
        // One ID names a measured leaf, then nothing, then a container whose children
        // have no IDs, then a measured leaf again.
        let leaf = || {
            frame(|_| {
                div()
                    .flex()
                    .child(
                        div()
                            .id("reused")
                            .debug_selector(|| "reused".into())
                            .child(MeasuredLeaf::new(size(px(12.), px(9.)))),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![
                leaf(),
                frame(|_| {
                    div()
                        .flex()
                        .child(div().size(px(3.)).debug_selector(|| "other".into()))
                        .into_any_element()
                }),
                frame(|_| {
                    div()
                        .flex()
                        .child(
                            div()
                                .id("reused")
                                .flex_col()
                                .p(px(4.))
                                .debug_selector(|| "reused".into())
                                .child(div().size(px(20.)))
                                .child(div().size(px(8.)).debug_selector(|| "inner".into())),
                        )
                        .into_any_element()
                }),
                leaf(),
            ],
        );
    }

    #[crate::test]
    fn text_is_measured_again_only_when_it_changes(cx: &mut TestAppContext) {
        let text = |width: f32, text: &'static str, font_size: f32| {
            frame(move |_| {
                div()
                    .flex()
                    .child(
                        div()
                            .w(px(width))
                            .text_size(px(font_size))
                            .debug_selector(|| "wrapper".into())
                            .child(text),
                    )
                    .child(div().size(px(10.)).debug_selector(|| "sibling".into()))
                    .into_any_element()
            })
        };
        let short = "Some text";
        let same_length = "Same text";
        let long = "Some longer text that wraps in narrow parents";
        // Opening the window draws the first frame, so drawing it again measures nothing.
        let frames = [
            (text(200., short, 14.), false),
            (text(200., short, 14.), false),
            (text(200., same_length, 14.), true),
            (text(200., long, 14.), true),
            (text(200., long, 14.), false),
            (text(60., long, 14.), true),
            (text(60., long, 18.), true),
            (text(60., long, 18.), false),
            (text(200., long, 14.), true),
        ];
        let expected = frames
            .iter()
            .map(|(_, measured)| *measured)
            .collect::<Vec<_>>();
        let measurements = assert_frames_match_uncached_with(
            cx,
            frames.into_iter().map(|(frame, _)| frame).collect(),
            |_| {},
            |window| window.text_system().last_frame_wrapped_line_count(),
        );
        let measured = measurements
            .iter()
            .map(|[count, _]| *count > 0)
            .collect::<Vec<_>>();
        assert_eq!(
            measured, expected,
            "text measurements per frame: {measurements:?}"
        );
    }

    #[derive(Clone, Copy, Debug)]
    enum TextChange {
        Repeat,
        Move,
        Resize,
        Replace,
        ResizeFont,
        LineHeight,
        Align,
        Clamp,
        Ellipsis,
        Scale,
        Reset,
    }

    #[gpui::property_test]
    fn retained_text_matches_rebuilt_frames(
        cx: &mut TestAppContext,
        hold_layouts: bool,
        #[strategy = prop::collection::vec(prop::sample::select(vec![
            TextChange::Repeat, TextChange::Move, TextChange::Resize, TextChange::Replace,
            TextChange::ResizeFont, TextChange::LineHeight, TextChange::Align,
            TextChange::Clamp, TextChange::Ellipsis, TextChange::Scale, TextChange::Reset,
        ]), 3..8)]
        changes: Vec<TextChange>,
    ) {
        #[derive(Default, Clone, Copy)]
        struct Inputs {
            moved: bool,
            narrow: bool,
            replaced: bool,
            large: bool,
            tall: bool,
            align: TextAlign,
            clamp: bool,
            ellipsis: bool,
            scaled: bool,
        }

        let current = Rc::new(Cell::new(None));
        let mut inputs = Inputs::default();
        let mut frames = Vec::new();
        for change in std::iter::once(TextChange::Repeat).chain(changes) {
            match change {
                TextChange::Repeat => {}
                TextChange::Move => inputs.moved ^= true,
                TextChange::Resize => inputs.narrow ^= true,
                TextChange::Replace => inputs.replaced ^= true,
                TextChange::ResizeFont => inputs.large ^= true,
                TextChange::LineHeight => inputs.tall ^= true,
                TextChange::Align => {
                    inputs.align = match inputs.align {
                        TextAlign::Left => TextAlign::Center,
                        TextAlign::Center => TextAlign::Right,
                        TextAlign::Right => TextAlign::Left,
                    }
                }
                TextChange::Clamp => inputs.clamp ^= true,
                TextChange::Ellipsis => inputs.ellipsis ^= true,
                TextChange::Scale => inputs.scaled ^= true,
                TextChange::Reset => inputs = Inputs::default(),
            }
            let current = current.clone();
            frames.push(frame(move |window| {
                window.set_scale_factor(if inputs.scaled { 1.25 } else { 1. });
                let text = StyledText::new(if inputs.replaced {
                    "🙂 alpha beta\nnext"
                } else {
                    "abcd alpha beta\nnext"
                });
                current.set(Some(text.layout().clone()));
                let mut wrapper = div()
                    .debug_selector(|| "text".into())
                    .w(px(if inputs.narrow { 52. } else { 155. }))
                    .text_size(px(if inputs.large { 20. } else { 14. }))
                    .line_height(px(if inputs.tall { 28. } else { 19. }))
                    .text_align(inputs.align);
                if inputs.clamp {
                    wrapper = wrapper.line_clamp(2);
                }
                if inputs.ellipsis {
                    wrapper = wrapper.text_ellipsis();
                }
                div()
                    .p(px(if inputs.moved { 17. } else { 0. }))
                    .child(wrapper.child(text))
                    .into_any_element()
            }));
        }
        let snapshot = |layout: &TextLayout| {
            let text = layout.text();
            let positions = text
                .char_indices()
                .map(|(i, _)| i)
                .chain([text.len()])
                .map(|index| {
                    let position = layout.position_for_index(index).unwrap();
                    (position, layout.index_for_position(position))
                })
                .collect::<Vec<_>>();
            (
                text,
                layout.wrapped_text(),
                layout.bounds(),
                layout.line_height(),
                positions,
            )
        };
        let observations = assert_frames_match_uncached_with(
            cx,
            frames,
            |_| {},
            |_| {
                let layout = current.take().unwrap();
                (snapshot(&layout), hold_layouts.then_some(layout))
            },
        );
        for (ix, [(cached, retained), (rebuilt, _)]) in observations.into_iter().enumerate() {
            assert_eq!(cached, rebuilt, "frame {ix}");
            if let Some(retained) = retained {
                assert_eq!(snapshot(&retained), cached, "retained frame {ix}");
            }
        }
    }

    #[crate::test]
    fn text_fits_its_measured_width_at_fractional_scale(cx: &mut TestAppContext) {
        // The test font advances each digit by 0.6 em. At 1.2x the two
        // digits need exactly 36 and 27 device pixels, respectively.
        for (font_size, device_width) in [(25., 36.), (18.75, 27.)] {
            let label = frame(move |window| {
                window.set_scale_factor(1.2);
                div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .child(
                        div()
                            .debug_selector(|| "label".into())
                            .text_size(px(font_size))
                            .line_height(px(40.))
                            .child("15"),
                    )
                    .into_any_element()
            });
            assert_frames_match_uncached_with(
                cx,
                vec![label],
                |_| {},
                |window| {
                    let bounds = window.rendered_frame.debug_bounds["label"];
                    assert_eq!(bounds.size, size(px(device_width / 1.2), px(40.)));
                },
            );
        }
    }

    #[test]
    fn measurement_limit_is_the_largest_size_that_fits() {
        for scale in [1., 1.2, 1.25, 1.3, 1.5, 1.75, 2.] {
            for device in 1..=4096 {
                let device = device as f32;
                let limit = logical_measurement_limit(device, scale);
                let measured = size(limit, px(limit.0.next_up()));
                let snapped = snap_measured_size_to_device_pixels(measured, scale);
                assert_eq!(snapped.width, device, "scale {scale}");
                assert_eq!(snapped.height, device + 1., "scale {scale}");
            }
        }
    }

    #[crate::test]
    fn measured_leaf_updates_when_scale_factor_changes(cx: &mut TestAppContext) {
        let at_scale = |scale_factor: f32| {
            frame(move |window| {
                window.set_scale_factor(scale_factor);
                div()
                    .flex()
                    .child(
                        div()
                            .debug_selector(|| "wrapper".into())
                            .child(MeasuredLeaf::new(size(px(100.), px(40.)))),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(cx, vec![at_scale(1.0), at_scale(2.0), at_scale(1.0)]);
    }

    #[crate::test]
    fn text_is_measured_again_when_fonts_are_added(cx: &mut TestAppContext) {
        let with_text = || {
            frame(|_| {
                div()
                    .flex()
                    .child(
                        div()
                            .w(px(200.))
                            .debug_selector(|| "wrapper".into())
                            .child("Some text"),
                    )
                    .into_any_element()
            })
        };
        let mut frame_index = 0;
        let measurements = assert_frames_match_uncached_with(
            cx,
            vec![with_text(), with_text(), with_text()],
            |window| {
                if frame_index == 1 {
                    window
                        .text_system()
                        .add_fonts(Vec::new())
                        .expect("noop text system accepts empty font list");
                }
                frame_index += 1;
            },
            |window| window.text_system().last_frame_wrapped_line_count(),
        );
        let measured = measurements
            .iter()
            .map(|[count, _]| *count > 0)
            .collect::<Vec<_>>();
        assert_eq!(
            measured,
            [false, true, false],
            "text measurements per frame: {measurements:?}"
        );
    }

    #[crate::test]
    fn evicted_nodes_do_not_accumulate_when_ids_change_every_frame(cx: &mut TestAppContext) {
        let window = cx.open_window(size(px(800.), px(600.)), |_, cx| {
            RandomizedElementTree::new_with_config(RandomizedElementTreeConfig::new(3, 64), cx)
        });
        let root = window.root(cx).expect("window should have a root");
        let mut node_counts = Vec::new();
        for _ in 0..120 {
            root.update(cx, |tree, cx| tree.churn_element_ids(cx));
            cx.run_frame();
            let node_count = cx
                .update_window(window.into(), |_, window, cx| {
                    window.draw(cx).clear(cx);
                    window.layout_node_count()
                })
                .expect("window should remain open");
            node_counts.push(node_count);
        }
        // Each frame's evicted nodes are kept for the next frame to reuse, the scopes of the
        // last frames are retired up to `RETIRED_NODES`, and every other node is removed, so
        // the tree stays within one frame, its free nodes and the retired ones.
        let frame = node_counts[0];
        assert!(
            node_counts
                .iter()
                .all(|&count| count <= 2 * frame + RETIRED_NODES),
            "{node_counts:?}"
        );
        assert!(
            node_counts[100..].iter().max() <= node_counts[40..100].iter().max(),
            "the tree stops growing once the retired scopes fill up: {node_counts:?}"
        );
    }

    #[crate::test]
    fn unsnapped_subtree_matches_rebuilding_every_frame(cx: &mut TestAppContext) {
        let with_snap = |snap: Option<bool>, snap_x: Option<bool>, scale_factor: f32| {
            frame(move |window| {
                window.set_scale_factor(scale_factor);
                let mut parent = div().debug_selector(|| "parent".into()).flex();
                if let Some(snap) = snap {
                    parent = parent.pixel_snap(snap);
                }
                if let Some(snap_x) = snap_x {
                    parent = parent.pixel_snap_x(snap_x);
                }
                div()
                    .flex()
                    .pl(px(10.2))
                    .child(
                        parent
                            .child(
                                div()
                                    .debug_selector(|| "child".into())
                                    .w(px(40.2))
                                    .h(px(10.4)),
                            )
                            .child(
                                div()
                                    .debug_selector(|| "after".into())
                                    .w(px(20.0))
                                    .h(px(10.0)),
                            ),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![
                with_snap(None, None, 1.0),
                with_snap(Some(false), None, 1.0),
                with_snap(Some(false), None, 1.25),
                with_snap(Some(true), Some(false), 1.25),
                with_snap(Some(true), None, 1.25),
                with_snap(Some(false), None, 2.0),
                with_snap(None, None, 2.0),
            ],
        );
    }

    /// A node a replaying view kept was laid out in no frame since its last render, so a length
    /// that changed by then rounds onto the grid at once, as it would for a node made afresh,
    /// rather than springing as if an animation had moved it.
    #[test]
    fn a_node_kept_by_a_replay_does_not_spring_on_its_next_render() {
        let mut engine = TaffyLayoutEngine::new();
        let scope = PathHash::EMPTY.extend(&ElementId::Name("kept".into()));
        let style = |width: f32| Style {
            size: Size {
                width: px(width).into(),
                height: px(10.).into(),
            },
            ..Style::default()
        };
        let id = engine.request_layout(scope, &style(10.), px(16.), 1., true, &[]);
        engine.clear();
        engine.clear_dropping(&[]);
        engine.set_motion(true, Duration::from_millis(16));
        let again = engine.request_layout(scope, &style(10.5), px(16.), 1., true, &[]);
        assert_eq!(again, id, "the kept node is found again");
        assert_eq!(engine.cache.nodes[node_key(id.0)].springing, Duration::ZERO);
    }

    #[crate::test]
    fn baseline_aligned_items_align_the_first_line_of_their_text(cx: &mut TestAppContext) {
        struct Item {
            font_size: f32,
            line_height: f32,
            padding_top: f32,
        }
        let items = Rc::new([
            Item {
                font_size: 10.,
                line_height: 10.,
                padding_top: 0.,
            },
            Item {
                font_size: 32.,
                line_height: 32.,
                padding_top: 0.,
            },
            Item {
                font_size: 16.,
                line_height: 24.,
                padding_top: 7.,
            },
        ]);
        let selector = |index: usize| format!("item-{index}");
        let row = {
            let items = items.clone();
            frame(move |_| {
                div()
                    .flex()
                    .items_baseline()
                    .children(items.iter().enumerate().map(|(index, item)| {
                        let Item {
                            font_size,
                            line_height,
                            padding_top,
                        } = *item;
                        div()
                            .pt(px(padding_top))
                            .text_size(px(font_size))
                            .line_height(px(line_height))
                            .debug_selector(|| selector(index))
                            .child("Baseline")
                    }))
                    .into_any_element()
            })
        };
        let baselines = assert_frames_match_uncached_with(
            cx,
            vec![row],
            |_| {},
            |window| {
                let font_id = window
                    .text_system()
                    .resolve_font(&window.text_style().font());
                items
                    .iter()
                    .enumerate()
                    .map(|(index, item)| {
                        let Item {
                            font_size,
                            line_height,
                            padding_top,
                        } = *item;
                        let bounds = window.rendered_frame.debug_bounds[&selector(index)];
                        let offset = window.text_system().baseline_offset(
                            font_id,
                            px(font_size),
                            px(line_height),
                        );
                        bounds.top() + px(padding_top) + offset
                    })
                    .collect::<Vec<_>>()
            },
        );
        // Each item's baseline is snapped to a device pixel, so painted baselines may
        // differ by less than one.
        for baselines in &baselines[0] {
            for baseline in baselines {
                assert!(
                    (*baseline - baselines[0]).abs() < px(1.),
                    "baselines: {baselines:?}"
                );
            }
        }
    }

    #[test]
    fn border_widths_to_taffy_use_stroke_snapping() {
        let border_widths = Edges {
            top: Pixels(0.0).into(),
            right: Pixels(0.4).into(),
            bottom: Pixels(0.5).into(),
            left: Pixels(1.6).into(),
        };
        let taffy_border = border_widths_to_taffy(&border_widths, Pixels(16.0), 1.0);

        assert_eq!(
            taffy_border.top,
            taffy::style::LengthPercentage::length(0.0)
        );
        assert_eq!(
            taffy_border.right,
            taffy::style::LengthPercentage::length(1.0)
        );
        assert_eq!(
            taffy_border.bottom,
            taffy::style::LengthPercentage::length(1.0)
        );
        assert_eq!(
            taffy_border.left,
            taffy::style::LengthPercentage::length(2.0)
        );
    }

    /// A box an animation slides and widens by fractions of a pixel while its height stays put,
    /// holding a box of its own off the grid, beside one that stands still at a fractional
    /// offset.
    struct Slide {
        /// The moving box's left edge and width, and whether this frame asks for the next.
        at: Rc<Cell<(f32, f32, bool)>>,
    }

    impl Render for Slide {
        fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let (left, width, animating) = self.at.get();
            if animating {
                window.request_animation_frame();
            }
            div()
                .size_full()
                .child(
                    div()
                        .absolute()
                        .left(px(left))
                        .top(px(5.))
                        .w(px(width))
                        .h(px(10.2))
                        .debug_selector(|| "moving".into())
                        .child(
                            div()
                                .absolute()
                                .pixel_snap(false)
                                .size(px(4.))
                                .debug_selector(|| "carried".into()),
                        ),
                )
                .child(
                    div()
                        .absolute()
                        .left(px(3.2))
                        .top(px(40.))
                        .w(px(20.))
                        .h(px(10.))
                        .debug_selector(|| "still".into()),
                )
        }
    }

    #[crate::test]
    fn edges_an_animation_moves_glide_without_jumping_and_ease_onto_the_grid(
        cx: &mut TestAppContext,
    ) {
        let at = Rc::new(Cell::new((10.0, 20.0, true)));
        let window = cx.open_window(size(px(800.), px(600.)), {
            let at = at.clone();
            move |_, _| Slide { at }
        });
        let window = AnyWindowHandle::from(window);
        let frame = Duration::from_millis(16);
        let mut draw = |left: f32, width: f32, animating: bool| {
            at.set((left, width, animating));
            cx.executor().advance_clock(frame);
            cx.update_window(window, |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
                let bounds = |selector: &str| window.rendered_frame.debug_bounds[selector];
                let (moving, still) = (bounds("moving"), bounds("still"));
                // the height it leaves alone keeps rounding, and what it holds rides along
                assert_eq!(moving.size.height.0, 10.0);
                assert!((bounds("carried").left() - moving.left()).0.abs() < 1e-4);
                assert_eq!(still.left().0, 3.0);
                (moving.left().0, moving.right().0)
            })
            .expect("window should remain open")
        };
        let near = |(left, right): (f32, f32), (l, r): (f32, f32)| {
            (left - l).abs() < 1e-4 && (right - r).abs() < 1e-4
        };

        assert_eq!(draw(10.0, 20.0, true), (10.0, 30.0));
        // moved by a fraction of a pixel, it moves by exactly that much
        let moved = draw(10.2, 20.2, true);
        assert!(near(moved, (10.2, 30.4)), "{moved:?}");
        let hold_frames = (SETTLE_HOLD.as_millis() / frame.as_millis()) as usize;
        // it holds while its lengths keep their fractions, and when they round onto the grid it
        // stays where it was drawn rather than jumping with them
        for frame in 0..hold_frames {
            let now = draw(10.2, 20.2, true);
            assert!(near(now, moved), "{frame}: {now:?}");
        }
        // then each edge eases onto the grid, keeping the same share of its distance each frame,
        // and lands once the distance left, in device pixels, is too small to see
        let ease = (-frame.as_secs_f32() / LANDING.as_secs_f32()).exp();
        let mut left = [0.4, 0.8];
        let shown = |left: f32| match left > LANDED {
            true => left / 2.,
            false => 0.,
        };
        while left[1] > LANDED {
            left = left.map(|left| left * ease);
            let now = draw(10.2, 20.2, true);
            assert!(
                near(now, (10.0 + shown(left[0]), 30.0 + shown(left[1]))),
                "{now:?}"
            );
        }
        assert_eq!(draw(10.2, 20.2, true), (10.0, 30.0));
        for _ in 0..hold_frames {
            draw(10.2, 20.2, false);
        }
        // nothing asked for this frame, so a change jumps to whole pixels
        assert_eq!(draw(12.2, 20.0, false), (12.0, 32.0));
    }

    /// A box held at the top by a `top` a scroll moves by whole device pixels, as a sticky table
    /// head, while something else in the window asks for every frame. It notes whether it was drawn gliding
    /// and whether any view was left to settle.
    struct Stuck {
        top: Rc<Cell<f32>>,
        seen: Rc<Cell<(bool, bool)>>,
    }

    impl Render for Stuck {
        fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            window.request_animation_frame();
            let seen = self.seen.clone();
            div().size_full().child(
                div()
                    .absolute()
                    .top(px(self.top.get()))
                    .w(px(20.))
                    .h(px(10.))
                    .debug_selector(|| "stuck".into())
                    .child(
                        canvas(
                            |_, _, _| {},
                            move |_, _, window, _| seen.set(window.motion_state()),
                        )
                        .size_full(),
                    ),
            )
        }
    }

    #[crate::test]
    fn a_box_moved_by_whole_pixels_while_something_animates_stays_on_the_grid(
        cx: &mut TestAppContext,
    ) {
        let top = Rc::new(Cell::new(10.25));
        let seen = Rc::new(Cell::new((false, false)));
        let window = cx.open_window(size(px(800.), px(600.)), {
            let (top, seen) = (top.clone(), seen.clone());
            move |_, _| Stuck { top, seen }
        });
        let window = AnyWindowHandle::from(window);
        let mut draw = |at: f32| {
            top.set(at);
            cx.executor().advance_clock(Duration::from_millis(16));
            cx.update_window(window, |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
                window.rendered_frame.debug_bounds["stuck"].top().0
            })
            .expect("window should remain open")
        };

        // The test window draws at scale 2, so the box starts half a device pixel off the grid,
        // rounds onto it, and then moves by whole device pixels, keeping that half.
        for (at, drawn) in [
            (10.25, 10.0),
            (12.25, 12.0),
            (15.75, 15.5),
            (15.75, 15.5),
            (9.25, 9.0),
        ] {
            assert_eq!(draw(at), drawn, "at {at}");
            // nothing to glide or keep, so the view holding it is free to replay next frame
            assert_eq!(seen.get(), (false, false), "at {at}");
        }
        // a move by a fraction of a device pixel is still motion, which glides off the grid
        let glided = draw(9.4);
        assert!((glided - 9.4).abs() < 1e-4, "{glided}");
        assert_eq!(seen.get(), (true, true));
    }

    /// A box without an ID that shows up in front of another, and takes over the layout node the
    /// other had, while an animation runs.
    struct Arrival {
        arrived: Rc<Cell<bool>>,
    }

    impl Render for Arrival {
        fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            window.request_animation_frame();
            div()
                .size_full()
                .children(self.arrived.get().then(|| {
                    div()
                        .left(px(3.2))
                        .size(px(4.))
                        .debug_selector(|| "arrived".into())
                }))
                .child(div().absolute().left(px(10.4)).size(px(4.)))
        }
    }

    #[crate::test]
    fn a_node_another_kind_of_element_takes_over_does_not_move_from_where_it_was(
        cx: &mut TestAppContext,
    ) {
        let arrived = Rc::new(Cell::new(false));
        let window = cx.open_window(size(px(800.), px(600.)), {
            let arrived = arrived.clone();
            move |_, _| Arrival { arrived }
        });
        let window = AnyWindowHandle::from(window);
        let mut draw = || {
            cx.update_window(window, |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
                window
                    .rendered_frame
                    .debug_bounds
                    .get("arrived")
                    .map(|bounds| bounds.left().0)
            })
            .expect("window should remain open")
        };
        draw();
        draw();
        arrived.set(true);
        // it rounds where it stands, rather than gliding in from the place of the box it took
        // the node of
        assert_eq!(draw(), Some(3.0));
    }

    const REFRESH_RATES_HZ: [u32; 4] = [60, 120, 180, 240];

    fn frame_duration(hz: u32) -> Duration {
        Duration::from_nanos(1_000_000_000 / hz as u64)
    }

    #[test]
    fn slow_spring_tail_across_half_pixel_does_not_jump_at_any_refresh_rate() {
        let spring = crate::SpringConfig::new(
            (std::f32::consts::TAU / 0.38).powi(2),
            2. * (1. - 0.12) * (std::f32::consts::TAU / 0.38),
            1.,
        );
        for hz in REFRESH_RATES_HZ {
            let dt = frame_duration(hz);
            for scale in [1.0f32, 1.25] {
                let mut engine = TaffyLayoutEngine::new();
                let parent_scope = PathHash::EMPTY.extend(&ElementId::Name("parent".into()));
                let child_scope = PathHash::EMPTY.extend(&ElementId::Name("bar".into()));
                let mut state = crate::SpringState {
                    position: 0.,
                    velocity: 0.,
                };
                let mut prev_bottom: Option<f32> = None;
                let mut max_jump = 0.0f32;
                let mut jump_info = None;
                let frames = (hz as usize) * 2;
                let stop_frame = hz as usize;

                for frame in 0..frames {
                    let animating = frame > 0 && frame < stop_frame;
                    if frame > 0 {
                        engine.set_motion(animating, dt);
                    }
                    if animating {
                        state = spring.step(state, 0.4, dt.as_secs_f32());
                    } else if frame >= stop_frame {
                        state.position = 0.4;
                        state.velocity = 0.;
                    }
                    let side = if state.position <= 0.4 {
                        state.position / 0.4
                    } else {
                        1. + 2. * ((state.position - 0.4) / 0.6)
                    };
                    let child_style = Style {
                        position: crate::Position::Absolute,
                        inset: Edges {
                            top: px(-side / scale).into(),
                            left: px(0.).into(),
                            right: px(0.).into(),
                            bottom: Length::Auto,
                        },
                        size: Size {
                            width: Length::Auto,
                            height: px((4. + 2. * side) / scale).into(),
                        },
                        ..Style::default()
                    };
                    let child =
                        engine.request_layout(child_scope, &child_style, px(16.), scale, true, &[]);
                    // Parent sits on a half device pixel (100.5 dp), matching a centred row in an
                    // odd-height bar.
                    let parent_style = Style {
                        position: crate::Position::Absolute,
                        inset: Edges {
                            top: px(100.5 / scale).into(),
                            left: px(0.).into(),
                            right: Length::Auto,
                            bottom: Length::Auto,
                        },
                        size: Size {
                            width: px(400.).into(),
                            height: px(4. / scale).into(),
                        },
                        ..Style::default()
                    };
                    let parent = engine.request_layout(
                        parent_scope,
                        &parent_style,
                        px(16.),
                        scale,
                        false,
                        &[child],
                    );
                    engine
                        .taffy
                        .compute_layout(
                            parent.0,
                            taffy::Size {
                                width: TaffyAvailableSpace::Definite(800. * scale),
                                height: TaffyAvailableSpace::Definite(600. * scale),
                            },
                        )
                        .unwrap();
                    let bottom_dp = engine.layout_bounds(child, scale).bottom().0 * scale;
                    if let Some(was) = prev_bottom {
                        let jump = (bottom_dp - was).abs();
                        if jump > max_jump {
                            max_jump = jump;
                            jump_info = Some((frame, was, bottom_dp, side));
                        }
                    }
                    prev_bottom = Some(bottom_dp);
                    if frame == frames - 1 {
                        assert!(
                            !engine.gliding(child),
                            "{hz} Hz @{scale}x should have landed"
                        );
                        assert!(
                            !engine.unsettled(child),
                            "{hz} Hz @{scale}x should be settled"
                        );
                        assert!(
                            (bottom_dp - 105.0).abs() < 1e-4,
                            "{hz} Hz @{scale}x landed at {bottom_dp}, expected 105.0"
                        );
                    }
                    engine.clear();
                }

                // Max single-frame spring step at 60 Hz is ~0.25 dp; a snap across 105.5 would
                // jump by ~1.0 dp.
                let limit = 0.35 * (60.0 / hz as f32).max(0.25);
                assert!(
                    max_jump < limit,
                    "{hz} Hz @{scale}x jumped {max_jump:.4} dp (limit {limit:.4}) at {jump_info:?}"
                );
            }
        }
    }

    #[test]
    fn slow_creep_below_motion_slack_glides_across_half_pixel_at_any_refresh_rate() {
        for hz in REFRESH_RATES_HZ {
            let dt = frame_duration(hz);
            // Both starting at a whole pixel and creeping across 100.5, and starting right on
            // 100.5 and creeping across it at 0.0004 dp/frame (below MOTION_SLACK).
            for (start_width, frames) in [(210.0f32, 1600usize), (211.0f32, 400usize)] {
                let mut engine = TaffyLayoutEngine::new();
                let root_scope = PathHash::EMPTY.extend(&ElementId::Name("root".into()));
                let child_scope = PathHash::EMPTY.extend(&ElementId::Name("child".into()));
                let mut prev_left: Option<f32> = None;
                let mut max_jump = 0.0f32;
                for frame in 0..frames {
                    if frame > 0 {
                        engine.set_motion(true, dt);
                    }
                    let child_style = Style {
                        size: Size {
                            width: px(10.).into(),
                            height: px(10.).into(),
                        },
                        ..Style::default()
                    };
                    let child =
                        engine.request_layout(child_scope, &child_style, px(16.), 1., true, &[]);
                    let parent_width = start_width + frame as f32 * 0.0008;
                    let root_style = Style {
                        display: crate::Display::Flex,
                        justify_content: Some(crate::JustifyContent::Center),
                        size: Size {
                            width: px(parent_width).into(),
                            height: px(40.).into(),
                        },
                        ..Style::default()
                    };
                    let root =
                        engine.request_layout(root_scope, &root_style, px(16.), 1., true, &[child]);
                    engine
                        .taffy
                        .compute_layout(
                            root.0,
                            taffy::Size {
                                width: TaffyAvailableSpace::Definite(800.),
                                height: TaffyAvailableSpace::Definite(600.),
                            },
                        )
                        .unwrap();
                    let left = engine.layout_bounds(child, 1.).left().0;
                    if let Some(was) = prev_left {
                        max_jump = max_jump.max((left - was).abs());
                    }
                    prev_left = Some(left);
                    engine.clear();
                }
                assert!(
                    max_jump < 0.01,
                    "{hz} Hz slow creep from {start_width} jumped {max_jump:.4} dp across half pixel"
                );
            }
        }
    }

    #[test]
    fn landing_time_is_governed_by_duration_across_refresh_rates() {
        let mut hold_times = Vec::new();
        let mut land_times = Vec::new();
        for hz in REFRESH_RATES_HZ {
            let dt = frame_duration(hz);
            let mut engine = TaffyLayoutEngine::new();
            let scope = PathHash::EMPTY.extend(&ElementId::Name("box".into()));
            let draw = |engine: &mut TaffyLayoutEngine, left: f32, motion: bool| {
                engine.set_motion(motion, dt);
                let style = Style {
                    position: crate::Position::Absolute,
                    inset: Edges {
                        left: px(left).into(),
                        top: px(10.).into(),
                        right: Length::Auto,
                        bottom: Length::Auto,
                    },
                    size: Size {
                        width: px(20.).into(),
                        height: px(10.).into(),
                    },
                    ..Style::default()
                };
                let id = engine.request_layout(scope, &style, px(16.), 1., true, &[]);
                engine
                    .taffy
                    .compute_layout(
                        id.0,
                        taffy::Size {
                            width: TaffyAvailableSpace::Definite(800.),
                            height: TaffyAvailableSpace::Definite(600.),
                        },
                    )
                    .unwrap();
                let x = engine.layout_bounds(id, 1.).left().0;
                let unsettled = engine.unsettled(id);
                engine.clear();
                (x, unsettled)
            };

            draw(&mut engine, 10.0, true);
            let (moved, _) = draw(&mut engine, 10.4, true);
            assert!((moved - 10.4).abs() < 1e-4);

            let mut elapsed = Duration::ZERO;
            let mut hold_end = None;
            let mut land_end = None;
            for _ in 0..(hz * 2) {
                elapsed += dt;
                let (x, unsettled) = draw(&mut engine, 10.4, false);
                if hold_end.is_none() && (x - moved).abs() > 1e-4 {
                    hold_end = Some(elapsed);
                }
                if !unsettled {
                    assert_eq!(x, 10.0, "{hz} Hz did not land on whole pixel");
                    land_end = Some(elapsed);
                    break;
                }
            }
            let hold_end = hold_end.expect("edge should start easing");
            let land_end = land_end.expect("edge should settle");
            assert!(
                hold_end >= SETTLE_HOLD && hold_end <= SETTLE_HOLD + dt * 2,
                "{hz} Hz hold ended at {hold_end:?}, expected ~{SETTLE_HOLD:?}"
            );
            hold_times.push((hz, hold_end));
            land_times.push((hz, land_end));
        }

        let min_land = land_times.iter().map(|(_, t)| *t).min().unwrap();
        let max_land = land_times.iter().map(|(_, t)| *t).max().unwrap();
        assert!(
            max_land.saturating_sub(min_land) <= Duration::from_millis(35),
            "landing times diverged across refresh rates: hold={hold_times:?}, land={land_times:?}"
        );
    }

    #[test]
    fn an_edge_an_animation_moves_keeps_its_steps_while_other_lengths_land() {
        let scale = 1.25;
        let dt = frame_duration(180);
        let mut engine = TaffyLayoutEngine::new();
        let scope = |name: &'static str| PathHash::EMPTY.extend(&ElementId::Name(name.into()));
        let boxed = |top: f32, width: f32| Style {
            position: crate::Position::Absolute,
            inset: Edges {
                left: px(0.).into(),
                top: px(top).into(),
                right: Length::Auto,
                bottom: Length::Auto,
            },
            size: Size {
                width: px(width).into(),
                height: px(20.).into(),
            },
            ..Style::default()
        };
        for frame in 0..90 {
            engine.set_motion(true, dt);
            // a scroll easing to its end carries a header, and what stands in it, along
            let top = 40. - 40. * 0.88f32.powi(frame);
            let title =
                engine.request_layout(scope("title"), &boxed(8., 40.), px(16.), scale, true, &[]);
            let header = engine.request_layout(
                scope("header"),
                &boxed(top, 100.),
                px(16.),
                scale,
                true,
                &[title],
            );
            // each of these springs until a frame of its own, so that one lands on every frame
            // the scroll slows down in
            let mut children = vec![header];
            for last in 1..=40 {
                let width = 30. + 0.13 * frame.min(last) as f32;
                let style = boxed(200., width);
                children.push(engine.request_layout(
                    PathHash::EMPTY.extend(&ElementId::Integer(last as u64)),
                    &style,
                    px(16.),
                    scale,
                    true,
                    &[],
                ));
            }
            let root = engine.request_layout(
                scope("root"),
                &boxed(0., 400.),
                px(16.),
                scale,
                true,
                &children,
            );
            engine
                .taffy
                .compute_layout(
                    root.0,
                    taffy::Size {
                        width: TaffyAvailableSpace::Definite(800.),
                        height: TaffyAvailableSpace::Definite(600.),
                    },
                )
                .unwrap();
            for (id, rest) in [(header, 0.), (title, 8.)] {
                let bounds = engine.layout_bounds(id, scale);
                for (drawn, laid) in [
                    (bounds.top(), top + rest),
                    (bounds.bottom(), top + rest + 20.),
                ] {
                    let astray = (drawn.0 - laid) * scale;
                    assert!(
                        astray.abs() <= 0.5 + 1e-3,
                        "frame {frame}: drawn {astray:.3} dp from where the scroll put it"
                    );
                }
            }
            engine.clear();
        }
    }

    #[test]
    fn an_edge_that_stands_still_is_not_driven() {
        let none = Carry::default();
        // (steps, around, slid, resized, driven)
        let cases = [
            // a header a scroll moves, and what stands in it
            ([0.8, 0.8], [none; 2], true, false, [0.8, 0.8]),
            (
                [0.8, 0.8],
                [Carry {
                    step: 0.8,
                    driven: 0.8,
                }; 2],
                false,
                false,
                [0.8, 0.8],
            ),
            // a box that grows from its left, from its right and from its middle
            ([0., 0.25], [none; 2], false, true, [0., 0.25]),
            ([-0.25, 0.], [none; 2], false, true, [-0.25, 0.]),
            ([-0.125, 0.125], [none; 2], false, true, [-0.125, 0.125]),
            // a box held by both insets, one of which moves
            ([0.25, 0.], [none; 2], true, false, [0.25, 0.]),
            // a box anchored to the still right side of one that shrinks from its left
            (
                [0., 0.],
                [
                    Carry {
                        step: 0.25,
                        driven: 0.25,
                    },
                    none,
                ],
                false,
                false,
                [0., 0.],
            ),
            // a box centered in one that grows both ways, and in one that shrinks from its left
            (
                [0., 0.],
                [
                    Carry {
                        step: -0.5,
                        driven: -0.5,
                    },
                    Carry {
                        step: 0.5,
                        driven: 0.5,
                    },
                ],
                false,
                false,
                [0., 0.],
            ),
            (
                [0.25, 0.25],
                [
                    Carry {
                        step: 0.5,
                        driven: 0.5,
                    },
                    none,
                ],
                false,
                false,
                [0.25, 0.25],
            ),
            // a neighbour's length rounding onto the grid
            ([0.4, 0.4], [none; 2], false, false, [0., 0.]),
        ];
        for (steps, around, slid, resized, expected) in cases {
            assert_eq!(
                driven_steps(steps, Some(around), slid, resized),
                expected,
                "{steps:?} slid {slid} resized {resized}"
            );
        }
    }

    #[crate::test]
    fn a_view_settling_onto_the_grid_does_not_notify_its_observers(cx: &mut TestAppContext) {
        let at = Rc::new(Cell::new((10.0, 20.0, true)));
        let window = cx.open_window(size(px(800.), px(600.)), {
            let at = at.clone();
            move |_, _| Slide { at }
        });
        let handle = AnyWindowHandle::from(window);
        let notified = Rc::new(Cell::new(0));
        let slide = window.root(cx).expect("the window has a root");
        let _observer = cx.update(|cx| {
            let notified = notified.clone();
            cx.observe(&slide, move |_, _| notified.set(notified.get() + 1))
        });
        let tick = |cx: &mut TestAppContext| {
            cx.executor().advance_clock(Duration::from_millis(16));
            cx.platform()
                .expect_window(handle)
                .simulate_scheduled_frame();
            cx.executor().run_until_parked();
            cx.update_window(handle, |_, window, _| {
                window.rendered_frame.debug_bounds["moving"].left().0
            })
            .expect("the window is open")
        };

        tick(cx);
        at.set((10.35, 20.35, true));
        assert!((tick(cx) - 10.35).abs() < 1e-4);
        at.set((10.35, 20.35, false));
        // This is the last frame the animation asked for.
        tick(cx);
        notified.set(0);

        let frames = (1..120).find(|_| tick(cx) == 10.5);
        assert!(frames.is_some(), "it draws on until it lands");
        assert_eq!(notified.get(), 0);
    }

    #[crate::test]
    fn window_idles_after_gliding_edges_land_at_any_refresh_rate(cx: &mut TestAppContext) {
        for hz in REFRESH_RATES_HZ {
            let dt = frame_duration(hz);
            let at = Rc::new(Cell::new((10.0, 20.0, true)));
            let window = cx.open_window(size(px(800.), px(600.)), {
                let at = at.clone();
                move |_, _| Slide { at }
            });
            cx.executor().run_until_parked();
            let handle = AnyWindowHandle::from(window);
            let tick = |cx: &mut TestAppContext| {
                cx.executor().advance_clock(dt);
                let pending = cx
                    .update_window(handle, |_, window, _| {
                        window.next_frame_callbacks.borrow().len()
                    })
                    .unwrap();
                let delivered = cx
                    .platform()
                    .expect_window(handle)
                    .simulate_scheduled_frame();
                assert!(delivered || pending == 0);
                cx.executor().run_until_parked();
                let (bounds, motion_state, after_pending) = cx
                    .update_window(handle, |_, window, _| {
                        (
                            window.rendered_frame.debug_bounds["moving"],
                            window.motion_state(),
                            window.next_frame_callbacks.borrow().len(),
                        )
                    })
                    .unwrap();
                (bounds, motion_state, pending, after_pending)
            };

            at.set((10.0, 20.0, true));
            tick(cx);
            at.set((10.35, 20.35, true));
            let (moved, _, _, _) = tick(cx);
            assert!((moved.left().0 - 10.35).abs() < 1e-4);

            // Stop animating and let the window settle on its own.
            at.set((10.35, 20.35, false));
            let mut settled_in = None;
            for step in 1..=(hz as usize * 2) {
                let (bounds, motion_state, _, after_pending) = tick(cx);
                if after_pending == 0 {
                    assert_eq!(bounds.left().0, 10.5, "{hz} Hz scale-2 resting left");
                    assert_eq!(bounds.right().0, 31.0, "{hz} Hz scale-2 resting right");
                    assert_eq!(motion_state, (false, false));
                    settled_in = Some(step);
                    break;
                }
            }
            assert!(settled_in.is_some(), "{hz} Hz window never idled");
            // One more check: no further frame callbacks are scheduled once idle.
            let (_, _, pending, after_pending) = tick(cx);
            assert_eq!((pending, after_pending), (0, 0), "{hz} Hz woke while idle");
            cx.update_window(handle, |_, window, _| window.remove_window())
                .unwrap();
        }
    }
}
