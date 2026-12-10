use crate::{
    AbsoluteLength, App, Bounds, DefiniteLength, Edges, GridTemplate, Length, PathHash, Pixels,
    Point, Size, Style, Window, size,
    util::{
        ceil_to_device_pixel, round_half_toward_zero, round_stroke_to_device_pixel,
        round_to_device_pixel,
    },
};
use gpui_util::collections::{FxHashMap, FxHashSet};
use slotmap::{DefaultKey, KeyData, SecondaryMap};
use smallvec::SmallVec;
use std::{any::Any, collections::hash_map::Entry, fmt::Debug, ops::Range, time::Duration};
use taffy::{
    TaffyTree, TraversePartialTree as _,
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
    ) -> Size<Pixels>;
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
        ) -> Size<Pixels>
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
        ) -> Size<Pixels>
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
        ) -> Size<Pixels>
        + 'static,
{
    fn measure(
        &mut self,
        known_dimensions: Size<Option<Pixels>>,
        available_space: Size<AvailableSpace>,
        final_layout: bool,
        window: &mut Window,
        cx: &mut App,
    ) -> Size<Pixels> {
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

pub struct TaffyLayoutEngine {
    taffy: TaffyTree,
    /// Kept outside of Taffy, whose context map hashes every access and marks a node dirty
    /// whenever its context is replaced.
    contexts: SecondaryMap<DefaultKey, NodeContext>,
    /// Keeps layout nodes alive from one frame to the next, so Taffy's layout cache can
    /// skip subtrees whose styles and children didn't change.
    cache: LayoutCache,
    absolute_layout_bounds: FxHashMap<LayoutId, Bounds<Pixels>>,
    /// Unrounded absolute border-box top-left per-node coordinate in device pixels.
    absolute_outer_origins: FxHashMap<LayoutId, Point<f32>>,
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

/// Layout nodes requested by elements under one element ID path, in request order.
///
/// Elements without IDs are distinguished only by their order within the nearest ancestor
/// with one. Which node a request reuses only affects how much of Taffy's cache survives:
/// a reused node's style, children and measure function are always brought up to date.
#[derive(Default)]
struct LayoutScope {
    /// How many of `nodes` were requested this frame.
    requested: usize,
    nodes: SmallVec<[NodeId; 4]>,
}

/// Nodes `start..end` of a scope, in request order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ScopeRun {
    scope: PathHash,
    start: usize,
    end: usize,
}

/// Where the runs of [`ScopeRun`]s requested this frame stood at some point: how many there were
/// and where the last one ended.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ScopeMark {
    runs: usize,
    end: usize,
}

struct CachedNode {
    /// What the node's Taffy style was converted from, compared before converting again.
    style: LayoutStyle,
    /// The last frame its element requested the node in. A frame that only kept it laid nothing
    /// out, so an animation's motion carries on only from a frame that laid it out.
    laid_out: u64,
    /// The scope the node was last handed out in and its ordinal there. It is requested this
    /// frame while that scope still holds it there and has requested or kept that far, see
    /// [`LayoutCache::requested`], so keeping a run of nodes touches none of them.
    scope: PathHash,
    ordinal: usize,
    /// Whether `stretch_auto_size_to_fill` changed the Taffy style since it was converted.
    stretched: bool,
    /// Where the node was placed in the latest frame that placed it.
    placed: Option<Placed>,
    /// Where it was placed in the frame before that, which tells whether its edges move.
    before: Option<Placed>,
    /// For how many more frames the authored lengths an animation changed keep their fractions.
    springing: u8,
    /// Which authored lengths keep their fractions while `springing` lasts, as `Loose` bits.
    loose: u32,
}

/// Where a node's edges were before rounding in one frame, in device pixels from its root.
#[derive(Clone, Copy)]
struct Placed {
    frame: u64,
    near: Point<f32>,
    far: Point<f32>,
    /// Whether each edge was drawn off the grid, where an animation moved it, across and down at
    /// its origin and then across and down at the far corner.
    gliding: [bool; 4],
    /// For how many more frames each edge holds where it was drawn before it eases onto the
    /// grid, counted from when an animation last moved it.
    hold: [u8; 4],
    /// How far each edge was drawn from where layout put it, in device pixels.
    offset: [f32; 4],
}

#[derive(Default)]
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
    nodes: SecondaryMap<DefaultKey, CachedNode>,
    /// Nodes no element requested last frame, detached from the tree. A request that
    /// misses reuses one before allocating, and those still unused at the end of this
    /// frame are removed.
    free_nodes: Vec<NodeId>,
    /// The nodes requested or kept this frame, as runs of ordinals within a scope in the order
    /// they were.
    requests: Vec<ScopeRun>,
    frame: u64,
    /// How many requests found no node of their own kept from the frame before.
    #[cfg(test)]
    fresh: usize,
    /// Scale factor Taffy's cached device-pixel styles and measurements were computed at.
    scale_factor: Option<f32>,
}

impl LayoutCache {
    /// Whether an element requested the node `id`, cached as `node`, this frame, or a view
    /// that replayed kept it.
    fn requested(&self, id: NodeId, node: &CachedNode) -> bool {
        self.scopes.get(&node.scope).is_some_and(|scope| {
            node.ordinal < scope.requested && scope.nodes.get(node.ordinal) == Some(&id)
        })
    }
}

fn node_key(id: NodeId) -> DefaultKey {
    KeyData::from_ffi(id.into()).into()
}

const EXPECT_MESSAGE: &str = "we should avoid taffy layout errors by construction if possible";
/// How many layout nodes the scopes no element requested lately may hold before the oldest of
/// them are freed.
const RETIRED_NODES: usize = 2048;
/// How far apart the distances of a box's two edges to the device pixel grid may sit and still
/// count as one, which covers the error layout arithmetic leaves in them.
const WHOLE_SLACK: f32 = 1e-3;
/// How far in device pixels an edge has to move from one frame to the next to count as moving,
/// which leaves out the error layout arithmetic leaves in it.
const MOTION_SLACK: f32 = 1e-3;
/// How many frames a length an animation changed keeps its fractions, and an edge it moved holds
/// off the grid, after it last changed. The slow tail of a spring may move only every few frames,
/// and rounding in between would make it tremble by up to half a pixel.
pub(crate) const SETTLE_FRAMES: u8 = 8;
/// How fast an edge that stopped eases onto the grid: the distance left shrinks by a factor of
/// e in this long, so the last half pixel takes about a tenth of a second at any frame rate.
const LANDING: Duration = Duration::from_millis(40);
/// How close to the grid an easing edge lands on it, in device pixels. Text is placed at an
/// eighth of a pixel, so nothing it draws moves for less.
const LANDED: f32 = 1. / 16.;
/// The least time a frame counts for while an edge eases, so frames drawn at once still settle.
const SHORTEST_FRAME: Duration = Duration::from_micros(4_000);

impl TaffyLayoutEngine {
    pub fn new() -> Self {
        let mut taffy = TaffyTree::new();
        taffy.disable_rounding();
        TaffyLayoutEngine {
            taffy,
            contexts: SecondaryMap::new(),
            cache: LayoutCache::default(),
            absolute_layout_bounds: FxHashMap::default(),
            absolute_outer_origins: FxHashMap::default(),
            stand_ins: FxHashMap::default(),
            computed_layouts: FxHashSet::default(),
            layout_bounds_scratch_space: Vec::new(),
            pixel_snap: FxHashMap::default(),
            grid_shifts: FxHashMap::default(),
            motion: false,
            landing: false,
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
        let elapsed = elapsed.max(SHORTEST_FRAME).as_secs_f32();
        self.ease = (-elapsed / LANDING.as_secs_f32()).exp();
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
        self.absolute_layout_bounds.clear();
        self.absolute_outer_origins.clear();
        self.stand_ins.clear();
        self.computed_layouts.clear();
        self.pixel_snap.clear();
        self.grid_shifts.clear();
        self.gliding.clear();
        self.unsettled.clear();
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
        self.taffy.total_node_count()
    }

    /// How many entries the queue of retired scopes holds, stale ones included.
    #[cfg(test)]
    pub(crate) fn retired_queue_len(&self) -> usize {
        self.cache.retired_order.len()
    }

    /// How many layout requests so far found no node kept for them.
    #[cfg(test)]
    pub(crate) fn fresh_node_count(&self) -> usize {
        self.cache.fresh
    }

    /// Ends the frame: nodes that weren't requested during it are evicted.
    pub fn clear(&mut self) {
        self.cache
            .evict_unrequested(&mut self.taffy, &mut self.contexts);
        self.phantoms_used = 0;
        self.phantom_places.clear();
        self.absolute_layout_bounds.clear();
        self.absolute_outer_origins.clear();
        self.stand_ins.clear();
        self.computed_layouts.clear();
        self.pixel_snap.clear();
        self.grid_shifts.clear();
        self.gliding.clear();
        self.unsettled.clear();
    }

    /// `snapping` is whether the subtree the node sits in keeps to the device pixel grid, which
    /// decides how its authored lengths are rounded when its own style does not say.
    pub fn request_layout(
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
            ) -> Size<Pixels>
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
        let ordinal = scope.requested;
        match cache.requests.last_mut() {
            Some(run) if run.scope == hash && run.end == ordinal => run.end += 1,
            _ => cache.requests.push(ScopeRun {
                scope: hash,
                start: ordinal,
                end: ordinal + 1,
            }),
        }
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
                true => node.style.changed_lengths(style, rem_size, scale_factor),
                false => 0,
            };
            let was = node.springing;
            (node.springing, node.loose) = match (continuous && snapping, changed) {
                (false, _) => (0, 0),
                (true, 0) if was > 1 => (was - 1, node.loose),
                (true, 0) => (0, 0),
                (true, changed) => (SETTLE_FRAMES, node.loose | changed),
            };
            let landed = continuous && snapping && was > 0 && node.springing == 0;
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
                node.springing = 0;
                node.loose = 0;
                id
            } else {
                let id = taffy.new_leaf(taffy_style).expect(EXPECT_MESSAGE);
                let node = CachedNode {
                    style,
                    laid_out: frame,
                    scope: hash,
                    ordinal,
                    stretched: false,
                    placed: None,
                    before: None,
                    springing: 0,
                    loose: 0,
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
        node.scope = hash;
        node.ordinal = ordinal;
        self.note_pixel_snap(id.into(), snap);
        id
    }

    /// Treats any `auto` dimension of the given node's style as filling `size`.
    ///
    /// This is applied to window roots before layout so they behave like the
    /// root element on the web, which stretches to fill the initial containing
    /// block (the viewport) unless given an explicit size. Explicitly styled
    /// dimensions are preserved.
    pub fn stretch_auto_size_to_fill(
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
    pub fn compute_layout(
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
        // frame that no element requested in this one. Its layout must not be relative to
        // that parent.
        let cache = &self.cache;
        if let Some(parent) = self.taffy.parent(id.0)
            && cache
                .nodes
                .get(node_key(parent))
                .is_none_or(|node| !cache.requested(parent, node))
        {
            self.taffy.remove_child(parent, id.0).expect(EXPECT_MESSAGE);
        }

        if !self.computed_layouts.insert(id) {
            let stack = &mut self.layout_bounds_scratch_space;
            stack.push(id);
            while let Some(id) = stack.pop() {
                self.absolute_layout_bounds.remove(&id);
                self.absolute_outer_origins.remove(&id);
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
                    taffy::compute_leaf_layout(
                        input,
                        style,
                        |_, _| 0.0,
                        |known_dimensions, available_space| {
                            let Some(node_context) = node_context else {
                                return taffy::geometry::Size::default();
                            };

                            let known_dimensions = Size {
                                width: known_dimensions.width.map(|e| Pixels(e / scale_factor)),
                                height: known_dimensions.height.map(|e| Pixels(e / scale_factor)),
                            };

                            let available_space: Size<AvailableSpace> = available_space.into();
                            let untransform = |ev: AvailableSpace| match ev {
                                AvailableSpace::Definite(pixels) => {
                                    AvailableSpace::Definite(Pixels(pixels.0 / scale_factor))
                                }
                                AvailableSpace::MinContent => AvailableSpace::MinContent,
                                AvailableSpace::MaxContent => AvailableSpace::MaxContent,
                            };
                            let available_space = size(
                                untransform(available_space.width),
                                untransform(available_space.height),
                            );

                            let final_layout = input.run_mode == taffy::RunMode::PerformLayout;
                            let measured_size = node_context.measure(
                                known_dimensions,
                                available_space,
                                final_layout,
                                window,
                                cx,
                            );
                            snap_measured_size_to_device_pixels(measured_size, scale_factor).into()
                        },
                    )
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
    // post-layout rounding to preserve closure. Border and padding widths
    // are not touched by post-layout rounding; they keep their pre-layout
    // rounded value so that they remain stable under translation.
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

    pub fn layout_bounds(&mut self, id: LayoutId, scale_factor: f32) -> Bounds<Pixels> {
        if let Some(layout) = self.absolute_layout_bounds.get(&id).cloned() {
            return layout;
        }

        let layout = self.taffy.layout(id.into()).expect(EXPECT_MESSAGE);
        let layout_location = layout.location;
        let layout_size = layout.size;
        let parent = self.taffy.parent(id.0);
        let parent = parent.or_else(|| self.stand_ins.get(&id).map(|node| node.0));

        let absolute_outer_origin = match parent {
            Some(parent_id) => {
                let parent_id = LayoutId::from(parent_id);
                self.layout_bounds(parent_id, scale_factor);
                let parent_origin = *self
                    .absolute_outer_origins
                    .get(&parent_id)
                    .expect("parent absolute outer origin should be cached");
                parent_origin + Point::from(layout_location)
            }
            None => Point::from(layout_location),
        };
        self.absolute_outer_origins
            .insert(id, absolute_outer_origin);

        let absolute_far = absolute_outer_origin + Point::from(Size::from(layout_size));
        let parent_shift = parent
            .and_then(|parent_id| self.grid_shifts.get(&LayoutId::from(parent_id)).copied())
            .unwrap_or_default();
        let chosen = self.pixel_snap.get(&id).copied().unwrap_or_default();
        let on_grid = Point {
            x: chosen.x.unwrap_or(parent_shift.x.is_none()),
            y: chosen.y.unwrap_or(parent_shift.y.is_none()),
        };
        let moved = self.moved(id, absolute_outer_origin, absolute_far);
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
            .then(|| self.grid_shift(id))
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
            absolute_outer_origin.x,
            absolute_outer_origin.y,
            absolute_far.x,
            absolute_far.y,
        ];
        let shifts = [shift.x, shift.y];
        let rest = |edge: usize| round_half_toward_zero(edges[edge]) - edges[edge];
        // An edge an animation carries to where it rests on the grid, as one a scroll moves by
        // whole pixels on a frame something else animates, is drawn where it rests and so does
        // not glide, which leaves the view drawing it free to replay.
        let eased: [Option<f32>; 4] = std::array::from_fn(|edge| match shifts[edge % 2] {
            Some(_) => None,
            None => moved
                .offset(edge, rest(edge), self.ease)
                .filter(|offset| (offset - rest(edge)).abs() > MOTION_SLACK),
        });
        let gliding = eased.map(|offset| offset.is_some());
        let offset: [f32; 4] = std::array::from_fn(|edge| match shifts[edge % 2] {
            Some(shift) => shift,
            None => eased[edge].unwrap_or_else(|| rest(edge)),
        });
        let settled = [settling.x, settling.y, settling.x, settling.y];
        self.record(
            id,
            edges,
            std::array::from_fn(|edge| gliding[edge] || settled[edge]),
            moved.hold,
            offset,
        );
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

        let bounds = (device_bounds / scale_factor).map(Pixels);
        self.absolute_layout_bounds.insert(id, bounds);
        bounds
    }

    /// Says how each edge of `id` moved since the last frame, from where it was placed then. A
    /// node that was not laid out in the last frame rests.
    fn moved(&mut self, id: LayoutId, near: Point<f32>, far: Point<f32>) -> Moved {
        let frame = self.cache.frame;
        let (motion, landing) = (self.motion, self.landing);
        let Some(node) = self.cache.nodes.get_mut(node_key(id.0)) else {
            return Moved::default();
        };
        if node.placed.is_some_and(|placed| placed.frame != frame) {
            node.before = node.placed.take();
        }
        let springing = node.springing > 0;
        let Some(before) = node.before.filter(|before| before.frame + 1 == frame) else {
            return Moved {
                springing,
                ..Moved::default()
            };
        };
        let now = [near.x, near.y, far.x, far.y];
        let was = [before.near.x, before.near.y, before.far.x, before.far.y];
        let mut moved = Moved {
            springing,
            carry: before.offset,
            ..Moved::default()
        };
        for edge in 0..4 {
            let step = now[edge] - was[edge];
            let moves = step.abs() > MOTION_SLACK;
            let (gliding, hold) = (before.gliding[edge], before.hold[edge]);
            // Lengths rounding onto the grid move an edge by a pixel at most, and the edge stays
            // where it was drawn and settles from there. Another animation moving it on the same
            // frame loses that step, so what it keeps is bounded and never adds up.
            let kept = before.offset[edge] - step;
            let lands = landing
                && moves
                && step.abs() <= 1. + MOTION_SLACK
                && kept.abs() <= 1.5 + MOTION_SLACK;
            (moved.edges[edge], moved.hold[edge]) = match (lands, motion && moves) {
                (true, _) => {
                    moved.carry[edge] = kept;
                    (Edge::Held, 0)
                }
                (false, true) => (Edge::Held, SETTLE_FRAMES),
                // an edge holds while its lengths keep their fractions, so the two settle together
                _ if gliding && springing => (Edge::Held, hold.saturating_sub(1)),
                _ if gliding && hold > 0 => (Edge::Held, hold - 1),
                _ if gliding => (Edge::Settling, 0),
                _ => (Edge::Resting, 0),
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
        gliding: [bool; 4],
        hold: [u8; 4],
        offset: [f32; 4],
    ) {
        let frame = self.cache.frame;
        if let Some(node) = self.cache.nodes.get_mut(node_key(id.0)) {
            node.placed = Some(Placed {
                frame,
                near: crate::point(edges[0], edges[1]),
                far: crate::point(edges[2], edges[3]),
                gliding,
                hold,
                offset,
            });
        }
    }

    /// Lays `root` out in place of `node`, a node of another tree laid out this frame. Call it
    /// before [`Self::compute_layout`] computes `root`.
    pub(crate) fn stand_in(&mut self, root: LayoutId, node: LayoutId) {
        self.stand_ins.insert(root, node);
    }

    /// Where the runs a view requests from here on begin, for [`Self::scopes_since`].
    pub(crate) fn scope_mark(&self) -> ScopeMark {
        ScopeMark {
            runs: self.cache.requests.len(),
            end: self.cache.requests.last().map_or(0, |run| run.end),
        }
    }

    /// The nodes requested or kept this frame from `mark` on, in request order. A request that
    /// continued the run before the mark counts from where that run stood then. The runs of one
    /// scope follow each other in ordinal order, as [`Self::keep_scopes`] needs.
    pub(crate) fn scopes_since(&self, mark: ScopeMark) -> Vec<ScopeRun> {
        let requests = &self.cache.requests;
        let continued = mark
            .runs
            .checked_sub(1)
            .map(|at| requests[at])
            .filter(|run| run.end > mark.end)
            .map(|run| ScopeRun {
                start: mark.end,
                ..run
            });
        continued
            .into_iter()
            .chain(requests[mark.runs..].iter().copied())
            .collect()
    }

    /// Keeps the nodes of `runs` through this frame as if their elements had requested them
    /// again, for a cached view that replays what they laid out. Its next render then finds
    /// its nodes with their styles, children and Taffy's cached sizes, so a layout that did not
    /// change costs nothing to compute. A run is kept only where the scope's requests this
    /// frame have reached its start and no further, as they had when the view rendered.
    pub(crate) fn keep_scopes(&mut self, runs: &[ScopeRun]) {
        for run in runs {
            self.keep_run(*run);
        }
    }

    /// [`Self::keep_scopes`] for a view that replays around islands which render this frame and
    /// request the nodes of `islands` themselves. Those are left out of `runs`. The answer is
    /// what could not be kept yet because the scope's requests have not reached it, which is
    /// kept with [`Self::keep_scopes`] once the islands have rendered.
    pub(crate) fn keep_scopes_around(
        &mut self,
        runs: &[ScopeRun],
        islands: &[ScopeRun],
    ) -> Vec<ScopeRun> {
        let mut cut = FxHashMap::<PathHash, SmallVec<[(usize, usize); 2]>>::default();
        for island in islands {
            cut.entry(island.scope)
                .or_default()
                .push((island.start, island.end));
        }
        for ranges in cut.values_mut() {
            ranges.sort_unstable();
        }
        let mut pending = Vec::new();
        let mut keep = |this: &mut Self, run: ScopeRun| {
            if run.start < run.end
                && !this.keep_run(run)
                && this
                    .cache
                    .scopes
                    .get(&run.scope)
                    .is_some_and(|scope| scope.requested < run.start)
            {
                pending.push(run);
            }
        };
        for run in runs {
            let Some(ranges) = cut.get(&run.scope) else {
                keep(self, *run);
                continue;
            };
            let mut start = run.start;
            for &(from, to) in ranges {
                if to <= start || from >= run.end {
                    continue;
                }
                keep(
                    self,
                    ScopeRun {
                        end: from.max(start),
                        start,
                        ..*run
                    },
                );
                start = start.max(to);
            }
            keep(self, ScopeRun { start, ..*run });
        }
        pending
    }

    /// Keeps one run as [`Self::keep_scopes`] does, answering whether it could.
    fn keep_run(&mut self, run: ScopeRun) -> bool {
        let cache = &mut self.cache;
        let Some(scope) = cache.scopes.get_mut(&run.scope) else {
            return false;
        };
        if scope.requested != run.start || scope.nodes.len() < run.end {
            return false;
        }
        scope.requested = run.end;
        match cache.requests.last_mut() {
            Some(last) if last.scope == run.scope && last.end == run.start => last.end = run.end,
            _ => cache.requests.push(run),
        }
        true
    }

    /// Where `id` stands this frame, with the boxes above it a root laid out in its place could
    /// look at for the grid. `None` before [`Self::layout_bounds`] has placed it.
    pub(crate) fn place(&self, id: LayoutId) -> Option<Place> {
        let unrounded = self.unrounded(id)?;
        let bounds = *self.absolute_layout_bounds.get(&id)?;
        let mut above = SmallVec::new();
        let mut node = self.above(id);
        while let Some(at) = node
            && let Some(origin) = self.absolute_outer_origins.get(&at)
        {
            above.push((*origin, self.device_size(at)));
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
        self.absolute_layout_bounds.insert(phantom, place.bounds);
        self.absolute_outer_origins
            .insert(phantom, place.unrounded.origin);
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
            origin: *self.absolute_outer_origins.get(&id)?,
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
    /// the grid under one shift along it. The origins of `id` and its ancestors must already be
    /// known.
    fn grid_shift(&self, id: LayoutId) -> Point<f32> {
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
        let mut node = Some(id);
        while let Some(at) = node
            && let Some(origin) = self.absolute_outer_origins.get(&at)
        {
            if look(origin, &self.device_size(at)) {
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
            node = self.above(at);
        }
        let origin = self.absolute_outer_origins[&id];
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

impl Place {
    /// The node's bounds after rounding.
    pub(crate) fn bounds(&self) -> Bounds<Pixels> {
        self.bounds
    }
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
    /// For how many more frames each edge holds after this one.
    hold: [u8; 4],
    /// Whether the node's authored lengths still keep their fractions.
    springing: bool,
    /// How far from layout each edge was drawn in the last frame, or for an edge a landing length
    /// moved, how far it has to be drawn to stay where it was.
    carry: [f32; 4],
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
    ) {
        for id in self.free_nodes.drain(..) {
            self.nodes.remove(node_key(id));
            taffy.remove(id).expect(EXPECT_MESSAGE);
        }

        let free_nodes = &mut self.free_nodes;
        let retired = &mut self.retired;
        let retired_order = &mut self.retired_order;
        let retired_nodes = &mut self.retired_nodes;
        let retired_clock = &mut self.retired_clock;
        self.scopes.retain(|hash, scope| {
            let requested = std::mem::take(&mut scope.requested);
            if requested > 0 {
                free_nodes.extend(scope.nodes.drain(requested..));
                return true;
            }
            // A scope nobody requested is kept whole, linked as it was laid out last.
            *retired_clock += 1;
            *retired_nodes += scope.nodes.len();
            retired_order.push_back((*retired_clock, *hash));
            retired.insert(*hash, (*retired_clock, std::mem::take(scope)));
            false
        });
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
        self.requests.clear();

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

fn snap_measured_size_to_device_pixels(size: Size<Pixels>, scale_factor: f32) -> Size<f32> {
    size.map(|d| ceil_to_device_pixel(d.0.max(0.0), scale_factor))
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
    /// of `(rem_size, scale_factor)`, from `first` on.
    fn edges<T: PartialEq + Clone + Debug + Default + Step>(
        edges: &Edges<T>,
        was: &Edges<T>,
        first: u32,
        (rem_size, scale_factor): (Pixels, f32),
    ) -> u32 {
        let moved = |now: &T, was: &T| now != was && !now.steps_whole(was, rem_size, scale_factor);
        [
            moved(&edges.top, &was.top),
            moved(&edges.right, &was.right),
            moved(&edges.bottom, &was.bottom),
            moved(&edges.left, &was.left),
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
        (rem_size, scale_factor): (Pixels, f32),
    ) -> u32 {
        let moved = |now: &T, was: &T| now != was && !now.steps_whole(was, rem_size, scale_factor);
        let width = match moved(&size.width, &was.width) {
            true => first,
            false => 0,
        };
        let height = match moved(&size.height, &was.height) {
            true => first << 1,
            false => 0,
        };
        width | height
    }
}

/// A length that can tell whether it moved from another by whole device pixels.
trait Step {
    /// Whether the length differs from `was` by a whole number of device pixels at
    /// `scale_factor`, so it keeps its fraction and rounds where it did, only moved. A length
    /// that is or was a fraction of the parent or `auto` never does.
    fn steps_whole(&self, was: &Self, rem_size: Pixels, scale_factor: f32) -> bool;
}

impl Step for AbsoluteLength {
    fn steps_whole(&self, was: &Self, rem_size: Pixels, scale_factor: f32) -> bool {
        let step = (self.to_pixels(rem_size) - was.to_pixels(rem_size)).0 * scale_factor;
        (step - step.round()).abs() <= MOTION_SLACK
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

    /// Which authored lengths, the ones that round to the grid before layout, `style` changes
    /// by other than whole device pixels, as `Loose` bits. A length that moves by whole device
    /// pixels, as a sticky offset a scroll moves does, keeps its fraction and rounds as before,
    /// so it has nothing to keep.
    fn changed_lengths(&self, style: &Style, rem_size: Pixels, scale_factor: f32) -> u32 {
        let grid = (rem_size, scale_factor);
        let basis = match self.flex_basis != style.flex_basis
            && !style
                .flex_basis
                .steps_whole(&self.flex_basis, rem_size, scale_factor)
        {
            true => Loose::FLEX_BASIS,
            false => 0,
        };
        Loose::size(&style.size, &self.size, Loose::SIZE, grid)
            | Loose::size(&style.min_size, &self.min_size, Loose::MIN_SIZE, grid)
            | Loose::size(&style.max_size, &self.max_size, Loose::MAX_SIZE, grid)
            | Loose::edges(&style.inset, &self.inset, Loose::INSET, grid)
            | Loose::edges(&style.margin, &self.margin, Loose::MARGIN, grid)
            | Loose::edges(&style.padding, &self.padding, Loose::PADDING, grid)
            | Loose::size(&style.gap, &self.gap, Loose::GAP, grid)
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
        Styled as _, TestAppContext, canvas, div, px,
        randomized_element_tree::{RandomizedElementTree, RandomizedElementTreeConfig},
        rems,
    };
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

    /// Like [`assert_frames_match_uncached`], running `before_cached` before and
    /// `after_cached` after each cached frame draw and returning the observations.
    fn assert_frames_match_uncached_with<T>(
        cx: &mut TestAppContext,
        frames: Vec<Frame>,
        mut before_cached: impl FnMut(&Window),
        mut after_cached: impl FnMut(&Window) -> T,
    ) -> Vec<T> {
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
                    let observation = (!rebuild).then(|| after_cached(window));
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
            observations.push(cached.1.expect("cached window observation"));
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
        assert_eq!(fresh[3], fresh[2], "the element back finds its nodes");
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
            queued.iter().all(|&len| len <= 2 * 2 + 64 + 1),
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
            .map(|count| *count > 0)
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
            .map(|count| *count > 0)
            .collect::<Vec<_>>();
        assert_eq!(
            measured, expected,
            "text measurements per frame: {measurements:?}"
        );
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
            .map(|count| *count > 0)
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
        let mark = engine.scope_mark();
        let id = engine.request_layout(scope, &style(10.), px(16.), 1., true, &[]);
        let runs = engine.scopes_since(mark);
        engine.clear();
        engine.keep_scopes(&runs);
        engine.clear();
        engine.set_motion(true, Duration::from_millis(16));
        let again = engine.request_layout(scope, &style(10.5), px(16.), 1., true, &[]);
        assert_eq!(again, id, "the kept node is found again");
        assert_eq!(engine.cache.nodes[node_key(id.0)].springing, 0);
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
        // it holds while its lengths keep their fractions, and when they round onto the grid it
        // stays where it was drawn rather than jumping with them
        for frame in 0..SETTLE_FRAMES {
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
        for _ in 0..SETTLE_FRAMES {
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
}
