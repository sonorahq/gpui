use crate::{Bounds, ScaledPixels, scene::PrimitiveKind};
use std::cmp::{self, Ordering};

/// Maximum entries per page. Eight lanes of each coordinate fit in two 16-byte
/// aligned vectors for 32-bit coordinates.
const PAGE_CAPACITY: usize = 8;

/// When a full page receives a ninth entry, this many entries stay in the
/// original page and the rest move to a new sibling page.
const SPLIT_LEFT_LEN: usize = 4;

/// Bounds are stored in separate trees by size relative to everything inserted
/// so far, so that large bounds don't inflate the pages holding small ones.
const TIER_COUNT: usize = 3;
const LARGE_TIER_MIN_FRACTION: f32 = 0.25;
const MEDIUM_TIER_MIN_FRACTION: f32 = 0.0625;

/// Maps between `f32` bits and integers ordered exactly like
/// [`f32::total_cmp`], which `ScaledPixels` uses for its ordering. The mapping
/// is its own inverse.
///
/// As `i32`, negative floats already sort below non-negative ones, but in
/// reverse order; flipping their low 31 bits corrects that.
///
/// If `ScaledPixels` stops ordering by `total_cmp`, this must change with it,
/// or the tree's intersections will disagree with [`Bounds::intersects`].
#[inline]
fn total_order_bits(bits: i32) -> i32 {
    bits ^ (((bits >> 31) as u32 >> 1) as i32)
}

#[inline]
fn encode_scaled_pixels(value: ScaledPixels) -> i32 {
    total_order_bits(value.0.to_bits() as i32)
}

#[inline]
fn decode_scaled_pixels(key: i32) -> f32 {
    f32::from_bits(total_order_bits(key) as u32)
}

fn clamped_extent(min: f32, max: f32) -> f32 {
    let extent = max - min;
    if extent > 0.0 { extent } else { 0.0 }
}

/// The approximate length from `min` to `max`, or zero if `max` isn't greater.
/// Only used to decide where bounds are stored.
fn heuristic_extent(min: i32, max: i32) -> f32 {
    clamped_extent(decode_scaled_pixels(min), decode_scaled_pixels(max))
}

/// The approximate midpoint of `min` and `max`. Only used to decide where
/// bounds are stored.
fn heuristic_center(min: i32, max: i32) -> f32 {
    decode_scaled_pixels(min) * 0.5 + decode_scaled_pixels(max) * 0.5
}

/// A spatial tree optimized for finding the maximum key among intersecting bounds.
///
/// This is a paged R-tree specifically designed for assigning z-order to
/// overlapping UI elements. Each bounds has an ordering and a kind; bounds
/// sharing an ordering are drawn in the order of their kinds.
///
/// Every page stores its entries' bounds in structure-of-arrays lanes along with
/// their keys sorted ascending, so searches can scan from the highest key down and
/// stop as soon as no remaining entry can improve on the best match. Within each
/// size tier, all leaf pages are at the same depth.
///
/// Bounds that can never affect a future query result are not stored: a new
/// bounds contained in an intersecting bounds with an equal or greater key is
/// dropped, and a stored bounds contained in a new bounds with an equal or greater
/// key is overwritten by it.
///
/// Tiers, split axes and subtree choice only affect speed, never orderings.
/// Search pruning requires each internal slot's key to equal its child's
/// maximum key exactly, though its bounds may be looser.
#[derive(Debug, Default)]
pub(crate) struct BoundsTree {
    /// From largest to smallest bounds.
    tiers: [PageTree; TIER_COUNT],
    /// The union of every stored bounds.
    scene_bounds: Option<NodeBounds>,
    /// The bounds and key of a stored bounds with the greatest key, which answers
    /// any query that intersects it without searching.
    max_leaf: Option<(NodeBounds, Key)>,
    /// Reusable stack of the internal pages and slots visited while inserting.
    insert_path: Vec<PathStep>,
    /// Reusable stack of internal page indices and their max keys for searching.
    search_stack: Vec<(usize, Key)>,
    /// An ordering every insert has to stay above, raised while a layer is open.
    floor: u32,
    /// Each open layer or group, innermost last.
    open: Vec<Open>,
    /// The orderings closed layers hold, inclusive, sorted, with nested ones folded into the
    /// layer around them and back-to-back ones joined. An insert that lands in one is lifted
    /// past it.
    reserved: Vec<(u32, u32)>,
    /// Bounds whose orderings are known, stored only once a search has to see them. A search
    /// inside an open layer or group sees nothing at or below its floor, so it only needs the
    /// bounds that came in since that layer opened, and a frame that replays whole with its
    /// orderings kept may never fill the tree at all.
    pending: Vec<(NodeBounds, Key)>,
    /// The highest key that went into `pending` since the tree was cleared. Each of those is
    /// pending still or stored, so with the highest stored key it gives the highest key of all.
    pending_max: Option<Key>,
    /// The ordering the last closed group ended at, which nothing inserted after it goes
    /// below in [`BoundsTree::highest`].
    ceiling: u32,
    /// How many orderings were searched for since the tree was made.
    #[cfg(test)]
    pub(crate) searches: usize,
    /// How many bounds went in through [`BoundsTree::insert_known`] since the tree was made.
    #[cfg(test)]
    pub(crate) known_inserts: usize,
}

/// A layer or group that is open: the ordering it starts at, the floor it raised, and how many
/// bounds were pending when it opened, the ones a search inside it can leave pending.
#[derive(Clone, Copy, Debug)]
struct Open {
    start: u32,
    floor: u32,
    pending: usize,
}

#[derive(Debug, Default)]
struct PageTree {
    leaf_pages: Vec<LeafPage>,
    internal_pages: Vec<InternalPage>,
    root: Option<NodeId>,
    /// The union of every bounds in this tree, valid when `root` is set.
    root_bounds: NodeBounds,
    /// The greatest key in this tree, valid when `root` is set.
    root_max_key: Key,
}

/// The ordering of a bounds in the high bits, then its kind, which orders the
/// bounds that share an ordering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Key(u64);

impl Key {
    /// Orderings start at 1, so this compares below every stored key.
    const MIN: Key = Key(0);

    fn new(ordering: u32, kind: PrimitiveKind) -> Self {
        debug_assert!(
            (kind as u64) < 1 << 8,
            "{kind:?} doesn't fit in the kind bits"
        );
        Self((u64::from(ordering) << 8) | kind as u64)
    }

    fn ordering(self) -> u32 {
        (self.0 >> 8) as u32
    }
}

/// Identifies a leaf page or an internal page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NodeId(u32);

enum PageIndex {
    Leaf(usize),
    Internal(usize),
}

impl NodeId {
    const LEAF_PAGE_BIT: u32 = 1 << 31;

    fn leaf_page(index: usize) -> Self {
        debug_assert!(
            index < Self::LEAF_PAGE_BIT as usize,
            "page index {index} collides with the leaf page bit"
        );
        Self(index as u32 | Self::LEAF_PAGE_BIT)
    }

    fn internal_page(index: usize) -> Self {
        debug_assert!(
            index < Self::LEAF_PAGE_BIT as usize,
            "page index {index} collides with the leaf page bit"
        );
        Self(index as u32)
    }

    fn is_leaf_page(self) -> bool {
        self.0 & Self::LEAF_PAGE_BIT != 0
    }

    fn index(self) -> usize {
        (self.0 & !Self::LEAF_PAGE_BIT) as usize
    }

    fn page_index(self) -> PageIndex {
        if self.is_leaf_page() {
            PageIndex::Leaf(self.index())
        } else {
            PageIndex::Internal(self.index())
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PathStep {
    page_index: usize,
    slot: usize,
}

/// Bounds stored as encoded corners.
///
/// Coordinates are stored as [`total_order_bits`] integers so comparisons match
/// `ScaledPixels`'s `Ord` (`f32::total_cmp`). The corners are not reordered for
/// negative sizes, so `intersects` agrees with [`Bounds::intersects`] for every
/// input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NodeBounds {
    min_x: i32,
    min_y: i32,
    max_x: i32,
    max_y: i32,
}

impl NodeBounds {
    fn from_bounds(bounds: &Bounds<ScaledPixels>) -> Self {
        let max_x = bounds.origin.x + bounds.size.width;
        let max_y = bounds.origin.y + bounds.size.height;
        Self {
            min_x: encode_scaled_pixels(bounds.origin.x),
            min_y: encode_scaled_pixels(bounds.origin.y),
            max_x: encode_scaled_pixels(max_x),
            max_y: encode_scaled_pixels(max_y),
        }
    }

    fn heuristic_half_perimeter(&self) -> f32 {
        heuristic_extent(self.min_x, self.max_x) + heuristic_extent(self.min_y, self.max_y)
    }

    #[inline]
    fn intersects(&self, other: &Self) -> bool {
        self.min_x < other.max_x
            && self.max_x > other.min_x
            && self.min_y < other.max_y
            && self.max_y > other.min_y
    }

    /// Whenever this holds, every bounds that intersects `inner` also intersects
    /// `self`, regardless of the sign of either size.
    #[inline]
    fn contains(&self, inner: &Self) -> bool {
        self.min_x <= inner.min_x
            && inner.max_x <= self.max_x
            && self.min_y <= inner.min_y
            && inner.max_y <= self.max_y
    }

    #[inline]
    fn union(&self, other: &Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
        }
    }
}

#[derive(Clone, Debug)]
#[repr(C, align(16))]
struct BoundsLanes {
    min_x: [i32; PAGE_CAPACITY],
    min_y: [i32; PAGE_CAPACITY],
    max_x: [i32; PAGE_CAPACITY],
    max_y: [i32; PAGE_CAPACITY],
}

impl BoundsLanes {
    fn new() -> Self {
        Self {
            min_x: [0; PAGE_CAPACITY],
            min_y: [0; PAGE_CAPACITY],
            max_x: [0; PAGE_CAPACITY],
            max_y: [0; PAGE_CAPACITY],
        }
    }

    fn get(&self, slot: usize) -> NodeBounds {
        NodeBounds {
            min_x: self.min_x[slot],
            min_y: self.min_y[slot],
            max_x: self.max_x[slot],
            max_y: self.max_y[slot],
        }
    }

    fn set(&mut self, slot: usize, bounds: NodeBounds) {
        self.min_x[slot] = bounds.min_x;
        self.min_y[slot] = bounds.min_y;
        self.max_x[slot] = bounds.max_x;
        self.max_y[slot] = bounds.max_y;
    }

    fn swap(&mut self, a: usize, b: usize) {
        self.min_x.swap(a, b);
        self.min_y.swap(a, b);
        self.max_x.swap(a, b);
        self.max_y.swap(a, b);
    }

    /// Returns a bit per slot, including unused slots, set when the slot
    /// intersects `query`.
    #[inline(always)]
    fn intersection_mask(&self, query: &NodeBounds) -> u8 {
        let mut mask = 0u8;
        // Non-short-circuiting `&` keeps this loop branch-free so it can be
        // vectorized across all lanes.
        for slot in 0..PAGE_CAPACITY {
            let hit = (self.min_x[slot] < query.max_x)
                & (self.max_x[slot] > query.min_x)
                & (self.min_y[slot] < query.max_y)
                & (self.max_y[slot] > query.min_y);
            mask |= (hit as u8) << slot;
        }
        mask
    }

    #[inline(always)]
    fn slot_contains(&self, slot: usize, inner: &NodeBounds) -> bool {
        self.min_x[slot] <= inner.min_x
            && inner.max_x <= self.max_x[slot]
            && self.min_y[slot] <= inner.min_y
            && inner.max_y <= self.max_y[slot]
    }

    #[inline(always)]
    fn is_contained_by(&self, slot: usize, outer: &NodeBounds) -> bool {
        outer.min_x <= self.min_x[slot]
            && self.max_x[slot] <= outer.max_x
            && outer.min_y <= self.min_y[slot]
            && self.max_y[slot] <= outer.max_y
    }
}

/// An entry being moved into a page.
#[derive(Clone, Copy, Debug)]
struct Entry<Child> {
    bounds: NodeBounds,
    key: Key,
    child: Child,
}

/// Up to [`PAGE_CAPACITY`] entries, sorted ascending by key.
///
/// Never empty, since splits leave entries on both sides and nothing is removed.
///
/// In a leaf page, each entry is a stored bounds and its key. In an internal
/// page, each entry is a child page with the union of its bounds and its
/// maximum key.
#[derive(Clone, Debug)]
struct Page<Child> {
    lanes: BoundsLanes,
    keys: [Key; PAGE_CAPACITY],
    children: [Child; PAGE_CAPACITY],
    len: u8,
}

type LeafPage = Page<()>;
type InternalPage = Page<NodeId>;

impl<Child: Copy + Default> Page<Child> {
    fn new() -> Self {
        Self {
            lanes: BoundsLanes::new(),
            keys: [Key::MIN; PAGE_CAPACITY],
            children: [Child::default(); PAGE_CAPACITY],
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len as usize
    }

    fn is_full(&self) -> bool {
        self.len() == PAGE_CAPACITY
    }

    fn max_key(&self) -> Key {
        self.keys[self.len() - 1]
    }

    /// Bits of the slots that `query` intersects, excluding unused slots.
    #[inline(always)]
    fn intersection_mask(&self, query: &NodeBounds) -> u8 {
        let used_slots = ((1u16 << self.len) - 1) as u8;
        self.lanes.intersection_mask(query) & used_slots
    }

    fn entry(&self, slot: usize) -> Entry<Child> {
        Entry {
            bounds: self.lanes.get(slot),
            key: self.keys[slot],
            child: self.children[slot],
        }
    }

    fn bounds(&self) -> NodeBounds {
        let mut bounds = self.lanes.get(0);
        for slot in 1..self.len() {
            bounds = bounds.union(&self.lanes.get(slot));
        }
        bounds
    }

    fn swap_slots(&mut self, a: usize, b: usize) {
        self.lanes.swap(a, b);
        self.keys.swap(a, b);
        self.children.swap(a, b);
    }

    fn restore_key_order(&mut self, mut slot: usize) {
        while slot > 0 && self.keys[slot - 1] > self.keys[slot] {
            self.swap_slots(slot - 1, slot);
            slot -= 1;
        }
        while slot + 1 < self.len() && self.keys[slot + 1] < self.keys[slot] {
            self.swap_slots(slot, slot + 1);
            slot += 1;
        }
    }

    fn update_slot(&mut self, slot: usize, bounds: NodeBounds, key: Key) {
        self.lanes.set(slot, bounds);
        self.keys[slot] = key;
        self.restore_key_order(slot);
    }

    fn push(&mut self, entry: Entry<Child>) {
        debug_assert!(!self.is_full());
        let slot = self.len();
        self.lanes.set(slot, entry.bounds);
        self.keys[slot] = entry.key;
        self.children[slot] = entry.child;
        self.len += 1;
        self.restore_key_order(slot);
    }

    /// Splits this full page and `extra` along the longer axis of their union,
    /// keeping [`SPLIT_LEFT_LEN`] entries here and returning the rest as a new page.
    fn split(&mut self, extra: Entry<Child>) -> Self {
        debug_assert!(self.is_full());
        let mut entries: [Entry<Child>; PAGE_CAPACITY + 1] = std::array::from_fn(|slot| {
            if slot < PAGE_CAPACITY {
                self.entry(slot)
            } else {
                extra
            }
        });

        let mut union = entries[0].bounds;
        for entry in &entries[1..] {
            union = union.union(&entry.bounds);
        }
        let width = heuristic_extent(union.min_x, union.max_x);
        let height = heuristic_extent(union.min_y, union.max_y);
        let split_along_x = height.partial_cmp(&width) != Some(Ordering::Greater);
        let mut centers: [f32; PAGE_CAPACITY + 1] = std::array::from_fn(|slot| {
            let bounds = &entries[slot].bounds;
            if split_along_x {
                heuristic_center(bounds.min_x, bounds.max_x)
            } else {
                heuristic_center(bounds.min_y, bounds.max_y)
            }
        });

        // Insertion sort with `total_cmp` handles NaN centers without panicking.
        for start in 1..entries.len() {
            let mut slot = start;
            while slot > 0 && centers[slot - 1].total_cmp(&centers[slot]) == Ordering::Greater {
                centers.swap(slot - 1, slot);
                entries.swap(slot - 1, slot);
                slot -= 1;
            }
        }

        let mut entries = entries.into_iter();
        self.len = 0;
        for entry in entries.by_ref().take(SPLIT_LEFT_LEN) {
            self.push(entry);
        }
        let mut sibling = Self::new();
        for entry in entries {
            sibling.push(entry);
        }
        sibling
    }
}

impl LeafPage {
    /// Finds a stored bounds that `bounds` with `key` makes redundant.
    ///
    /// Best effort: other pages aren't checked and only the first match is
    /// replaced, so redundant bounds can remain.
    fn subsumed_slot(&self, bounds: &NodeBounds, key: Key) -> Option<usize> {
        (0..self.len())
            .find(|&slot| self.keys[slot] <= key && self.lanes.is_contained_by(slot, bounds))
    }

    #[inline(always)]
    fn scan(&self, tier: usize, page_index: usize, query: &NodeBounds, best: &mut SearchResult) {
        if self.max_key() <= best.key {
            return;
        }
        let mask = self.intersection_mask(query);
        if mask == 0 {
            return;
        }
        // Keys ascend with slots, so the highest set bit has the greatest key.
        let slot = highest_slot(mask);
        if self.keys[slot] > best.key {
            best.key = self.keys[slot];
            best.location = Some(WinnerLocation::Leaf {
                tier,
                page_index,
                slot,
            });
        }
    }
}

impl InternalPage {
    fn choose_subtree(&self, bounds: &NodeBounds) -> usize {
        let lanes = &self.lanes;
        let half_perimeters: [f32; PAGE_CAPACITY] = std::array::from_fn(|slot| {
            heuristic_extent(lanes.min_x[slot], lanes.max_x[slot])
                + heuristic_extent(lanes.min_y[slot], lanes.max_y[slot])
        });
        let enlargements: [f32; PAGE_CAPACITY] = std::array::from_fn(|slot| {
            let union_width = heuristic_extent(
                lanes.min_x[slot].min(bounds.min_x),
                lanes.max_x[slot].max(bounds.max_x),
            );
            let union_height = heuristic_extent(
                lanes.min_y[slot].min(bounds.min_y),
                lanes.max_y[slot].max(bounds.max_y),
            );
            union_width + union_height - half_perimeters[slot]
        });

        let mut best_slot = 0;
        for slot in 1..self.len() {
            let is_better = match enlargements[slot].partial_cmp(&enlargements[best_slot]) {
                Some(Ordering::Less) => true,
                Some(Ordering::Equal) => half_perimeters[slot] < half_perimeters[best_slot],
                _ => false,
            };
            if is_better {
                best_slot = slot;
            }
        }
        best_slot
    }
}

#[inline(always)]
fn highest_slot(mask: u8) -> usize {
    debug_assert_ne!(mask, 0, "callers skip pages with no intersecting slots");
    7 - mask.leading_zeros() as usize
}

/// Where the bounds with the greatest intersecting key is stored.
#[derive(Clone, Copy, Debug)]
enum WinnerLocation {
    MaxLeaf,
    Leaf {
        tier: usize,
        page_index: usize,
        slot: usize,
    },
}

struct SearchResult {
    key: Key,
    location: Option<WinnerLocation>,
}

/// A page that split while inserting, described for its parent.
struct Split {
    left: Entry<NodeId>,
    right: Entry<NodeId>,
}

impl PageTree {
    fn clear(&mut self) {
        self.leaf_pages.clear();
        self.internal_pages.clear();
        self.root = None;
    }

    fn search(
        &self,
        tier: usize,
        query: &NodeBounds,
        global_max_key: Key,
        best: &mut SearchResult,
        search_stack: &mut Vec<(usize, Key)>,
    ) {
        let Some(root) = self.root else {
            return;
        };
        if self.root_max_key <= best.key || !self.root_bounds.intersects(query) {
            return;
        }
        search_stack.clear();
        match root.page_index() {
            PageIndex::Leaf(page_index) => {
                self.leaf_pages[page_index].scan(tier, page_index, query, best);
            }
            PageIndex::Internal(page_index) => {
                search_stack.push((page_index, self.root_max_key));
            }
        }

        while let Some((page_index, max_key)) = search_stack.pop() {
            if max_key <= best.key {
                continue;
            }
            let page = &self.internal_pages[page_index];
            let mut mask = page.intersection_mask(query);
            if mask == 0 {
                continue;
            }
            if page.children[0].is_leaf_page() {
                while mask != 0 {
                    let slot = highest_slot(mask);
                    mask &= !(1 << slot);
                    if page.keys[slot] <= best.key {
                        break;
                    }
                    let leaf_index = page.children[slot].index();
                    self.leaf_pages[leaf_index].scan(tier, leaf_index, query, best);
                }
            } else {
                // Pushing in ascending key order pops the highest key first.
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if page.keys[slot] > best.key {
                        search_stack.push((page.children[slot].index(), page.keys[slot]));
                    }
                }
            }
            if best.key == global_max_key {
                break;
            }
        }
        search_stack.clear();
    }

    fn insert(&mut self, bounds: NodeBounds, key: Key, insert_path: &mut Vec<PathStep>) {
        let Some(root) = self.root else {
            let mut page = LeafPage::new();
            page.push(Entry {
                bounds,
                key,
                child: (),
            });
            self.root = Some(NodeId::leaf_page(self.leaf_pages.len()));
            self.root_bounds = bounds;
            self.root_max_key = key;
            self.leaf_pages.push(page);
            return;
        };
        self.root_bounds = self.root_bounds.union(&bounds);
        self.root_max_key = cmp::max(self.root_max_key, key);

        insert_path.clear();
        let mut node = root;
        let leaf_index = loop {
            match node.page_index() {
                PageIndex::Leaf(page_index) => break page_index,
                PageIndex::Internal(page_index) => {
                    let page = &self.internal_pages[page_index];
                    let slot = page.choose_subtree(&bounds);
                    insert_path.push(PathStep { page_index, slot });
                    node = page.children[slot];
                }
            }
        };

        let mut split = None;
        let leaf_page = &mut self.leaf_pages[leaf_index];
        // The overwritten bounds is contained in the new one, whose key is at
        // least as great, so it can never decide a future query.
        if let Some(slot) = leaf_page.subsumed_slot(&bounds, key) {
            leaf_page.update_slot(slot, bounds, key);
        } else if !leaf_page.is_full() {
            leaf_page.push(Entry {
                bounds,
                key,
                child: (),
            });
        } else {
            let sibling = leaf_page.split(Entry {
                bounds,
                key,
                child: (),
            });
            let left = Entry {
                bounds: leaf_page.bounds(),
                key: leaf_page.max_key(),
                child: NodeId::leaf_page(leaf_index),
            };
            let right = Entry {
                bounds: sibling.bounds(),
                key: sibling.max_key(),
                child: NodeId::leaf_page(self.leaf_pages.len()),
            };
            self.leaf_pages.push(sibling);
            split = Some(Split { left, right });
        }

        for step in insert_path.iter().rev() {
            let page = &mut self.internal_pages[step.page_index];
            let Some(Split { left, right }) = split.take() else {
                // Neither this child's bounds nor its max key change, so no
                // ancestor's does either.
                if key <= page.keys[step.slot] && page.lanes.slot_contains(step.slot, &bounds) {
                    break;
                }
                // Pages below only redistributed their contents, so this page
                // gains exactly the new bounds.
                let merged_bounds = page.lanes.get(step.slot).union(&bounds);
                let merged_key = cmp::max(page.keys[step.slot], key);
                page.update_slot(step.slot, merged_bounds, merged_key);
                continue;
            };

            page.update_slot(step.slot, left.bounds, left.key);
            if !page.is_full() {
                page.push(right);
                continue;
            }
            let sibling = page.split(right);
            let left = Entry {
                bounds: page.bounds(),
                key: page.max_key(),
                child: NodeId::internal_page(step.page_index),
            };
            let right = Entry {
                bounds: sibling.bounds(),
                key: sibling.max_key(),
                child: NodeId::internal_page(self.internal_pages.len()),
            };
            self.internal_pages.push(sibling);
            split = Some(Split { left, right });
        }

        if let Some(Split { left, right }) = split {
            let mut new_root = InternalPage::new();
            new_root.push(left);
            new_root.push(right);
            self.root = Some(NodeId::internal_page(self.internal_pages.len()));
            self.internal_pages.push(new_root);
        }
    }
}

impl BoundsTree {
    /// Clears all bounds from the tree.
    pub fn clear(&mut self) {
        for tier in &mut self.tiers {
            tier.clear();
        }
        self.scene_bounds = None;
        self.max_leaf = None;
        self.floor = 0;
        self.open.clear();
        self.reserved.clear();
        self.pending.clear();
        self.pending_max = None;
        self.ceiling = 0;
        self.insert_path.clear();
        self.search_stack.clear();
    }

    /// Opens a layer that has to be drawn as a whole: returns an ordering above everything
    /// inserted so far, and holds every insert above it until [`BoundsTree::close`].
    pub fn open(&mut self) -> u32 {
        let start = self.highest() + 1;
        self.open.push(Open {
            start,
            floor: self.floor,
            pending: self.pending.len(),
        });
        self.floor = start;
        start
    }

    /// Opens a group: everything inserted until [`BoundsTree::close_group`] goes above all that
    /// came before it, as in a layer, and the group then holds a fixed run of orderings, so what
    /// comes after it is ordered the same whatever the group holds.
    pub fn open_group(&mut self) -> u32 {
        self.open()
    }

    /// Closes the innermost group, opened by [`BoundsTree::open_group`], and returns how many
    /// orderings it held, `span` or more when its contents reach further, and whether it
    /// reserves them. `footprint` has to hold every bounds inserted inside the group. A later
    /// insert that meets it goes above the group, so the group's contents never decide a later
    /// ordering, and one that does not meet it orders as if the group were not there. The
    /// ranges layers closed inside the group reserved become the group's whole range, since
    /// where they lay depends on what the group holds.
    pub fn close_group(&mut self, footprint: Bounds<ScaledPixels>, span: u32) -> (u32, bool) {
        let Some(open) = self.open.pop() else {
            return (0, false);
        };
        let end = (open.start + span).max(self.highest() + 1);
        self.floor = open.floor;
        self.ceiling = self.ceiling.max(end);
        let inner = self
            .reserved
            .partition_point(|(from, _)| *from < open.start);
        let reserved = inner < self.reserved.len();
        if reserved {
            self.reserved.truncate(inner);
            match self.reserved.last_mut() {
                Some((_, last)) if *last + 1 == open.start => *last = end,
                _ => self.reserved.push((open.start, end)),
            }
        }
        if !footprint.is_empty() {
            // Its kind sorts last, so nothing shares the ordering the group ends at.
            let key = Key::new(end, PrimitiveKind::NativeView);
            self.defer(NodeBounds::from_bounds(&footprint), key);
        }
        (end - open.start, reserved)
    }

    /// Closes the innermost open layer and returns the ordering it ends at. `footprint` is
    /// where the layer lands in the frame. A later insert that meets it goes above the layer,
    /// and one that does not keeps the ordering it would have had without the layer, so a
    /// layer opened for a press does not lift the rest of the frame over what it was drawn on.
    pub fn close(&mut self, footprint: Bounds<ScaledPixels>) -> u32 {
        let end = self.highest() + 1;
        let Some(Open { start, floor, .. }) = self.open.pop() else {
            return end;
        };
        self.floor = floor;
        // A layer clipped away lands nowhere, and a flat footprint would still meet whatever
        // straddles it.
        if !footprint.is_empty() {
            // Its kind sorts last, so nothing shares the ordering the layer ends at.
            let key = Key::new(end, PrimitiveKind::NativeView);
            self.defer(NodeBounds::from_bounds(&footprint), key);
        }
        // Ranges closed inside this one start after it, so they sit at the end, in order.
        let inner = self.reserved.partition_point(|(from, _)| *from < start);
        self.reserved.truncate(inner);
        // Layers closed back to back hold one run of orderings, so an insert is lifted past all
        // of them at once.
        match self.reserved.last_mut() {
            Some((_, last)) if *last + 1 == start => *last = end,
            _ => self.reserved.push((start, end)),
        }
        end
    }

    fn highest(&self) -> u32 {
        self.max_leaf
            .as_ref()
            .map(|(_, key)| key.ordering())
            .unwrap_or_default()
            .max(self.pending_max.map_or(0, Key::ordering))
            .max(self.floor)
            .max(self.ceiling)
            .max(self.reserved.last().map_or(0, |(_, end)| *end))
    }

    /// Notes bounds whose key is known, for the tree to store once a search needs them.
    fn defer(&mut self, bounds: NodeBounds, key: Key) {
        self.pending_max = self.pending_max.max(Some(key));
        self.pending.push((bounds, key));
    }

    /// Stores the pending bounds a search inside the innermost open layer or group can meet
    /// above its floor. Those that came before it all lie at or below the floor.
    fn take_pending(&mut self) {
        let from = self.open.last().map_or(0, |open| open.pending);
        if self.pending.len() <= from {
            return;
        }
        let mut pending = std::mem::take(&mut self.pending);
        for (bounds, key) in pending.drain(from..) {
            self.store(bounds, key);
        }
        self.pending = pending;
    }

    /// Moves an ordering that landed in a closed layer's range just past it, since nothing
    /// outside a layer may be drawn among its contents.
    fn lifted(&self, mut ordering: u32) -> u32 {
        loop {
            let after = self
                .reserved
                .partition_point(|(start, _)| *start <= ordering);
            match after.checked_sub(1).map(|index| self.reserved[index]) {
                Some((_, end)) if ordering <= end => ordering = end + 1,
                _ => return ordering,
            }
        }
    }

    /// Inserts bounds of the given kind into the tree and returns its assigned
    /// ordering.
    ///
    /// The ordering is one greater than the maximum ordering of any existing
    /// bounds that intersect with the new bounds. The new bounds share that
    /// maximum ordering instead if every intersecting bounds there has a kind
    /// of at most `max_shared_kind`, since those are drawn first. Inside an open
    /// layer the ordering stays above the layer's start, and an ordering that lands
    /// in a closed layer's range is lifted past it.
    pub fn insert(
        &mut self,
        new_bounds: Bounds<ScaledPixels>,
        kind: PrimitiveKind,
        max_shared_kind: PrimitiveKind,
    ) -> u32 {
        let new_bounds = NodeBounds::from_bounds(&new_bounds);
        let max_intersecting = self.find_max_key(&new_bounds);
        let ordering = self.lifted(self.ordering_over(
            max_intersecting.as_ref().map(|(key, _)| *key),
            max_shared_kind,
        ));
        let key = Key::new(ordering, kind);

        // Any query intersecting the new bounds would also intersect the winner,
        // whose key is at least as great, so storing the new bounds changes nothing.
        // This holds later too: the winner is only overwritten by bounds that
        // contain it with a key at least as great.
        if let Some((max_key, winner)) = max_intersecting
            && key <= max_key
            && self.winner_contains(winner, &new_bounds)
        {
            return ordering;
        }

        self.store(new_bounds, key);
        ordering
    }

    /// Inserts bounds that read what lies around them, as a backdrop's blur reads `reach`, and
    /// returns their ordering, above everything `reach` meets. Bounds of a kind of at most
    /// `max_shared_reach` that meet `reach` but not `new_bounds` may share the ordering, as
    /// [`BoundsTree::insert`] lets bounds share with what they cover. `reach` is then marked
    /// with [`BoundsTree::insert_read`].
    pub fn insert_reaching(
        &mut self,
        new_bounds: Bounds<ScaledPixels>,
        reach: Bounds<ScaledPixels>,
        kind: PrimitiveKind,
        max_shared_kind: PrimitiveKind,
        max_shared_reach: PrimitiveKind,
    ) -> u32 {
        let new_bounds = NodeBounds::from_bounds(&new_bounds);
        let covered = self.find_max_key(&new_bounds).map(|(key, _)| key);
        let covered = self.ordering_over(covered, max_shared_kind);
        let reached = self
            .find_max_key(&NodeBounds::from_bounds(&reach))
            .map(|(key, _)| key);
        let reached = self.ordering_over(reached, max_shared_reach);
        let ordering = self.lifted(covered.max(reached));
        self.store(new_bounds, Key::new(ordering, kind));
        self.insert_read(reach, ordering);
        ordering
    }

    /// Marks `reach` as read by bounds just inserted at `ordering`, so whatever lands there
    /// later takes at least that ordering and draws after them rather than in what they read.
    /// The mark sorts with shadows, so nothing goes above it, and a backdrop that only meets it
    /// shares the ordering and blurs in the same batch.
    pub fn insert_read(&mut self, reach: Bounds<ScaledPixels>, ordering: u32) {
        self.store(
            NodeBounds::from_bounds(&reach),
            Key::new(ordering, PrimitiveKind::Shadow),
        );
    }

    /// The ordering the lowest bounds of a run inserted as one at `bounds` takes, as
    /// [`BoundsTree::insert`] would order bounds there that may share an ordering with bounds
    /// of a kind of at most `max_shared_kind`. `None` when that ordering lands in a closed
    /// layer's range, which `insert` lifts.
    pub fn run_start(
        &mut self,
        bounds: Bounds<ScaledPixels>,
        max_shared_kind: PrimitiveKind,
    ) -> Option<u32> {
        let bounds = NodeBounds::from_bounds(&bounds);
        let max_key = self.find_max_key(&bounds).map(|(key, _)| key);
        let ordering = self.ordering_over(max_key, max_shared_kind);
        (self.lifted(ordering) == ordering).then_some(ordering)
    }

    /// Whether no closed layer holds an ordering from `start` to `end`, both included.
    pub fn clear_of_layers(&self, start: u32, end: u32) -> bool {
        self.reserved
            .iter()
            .all(|(from, to)| *to < start || *from > end)
    }

    /// Inserts bounds of the given kind with the ordering [`BoundsTree::insert`] gave them in an
    /// earlier frame that told the tree the same things up to this point. Every later search
    /// answers as it would after `insert`, without searching for the ordering.
    pub fn insert_known(
        &mut self,
        new_bounds: Bounds<ScaledPixels>,
        ordering: u32,
        kind: PrimitiveKind,
    ) {
        #[cfg(test)]
        {
            self.known_inserts += 1;
        }
        self.defer(
            NodeBounds::from_bounds(&new_bounds),
            Key::new(ordering, kind),
        );
    }

    /// The ordering bounds take over the highest key they meet, `max_key`: the same ordering
    /// when its kind is at most `max_shared_kind`, or one above it. Nothing at or below an open
    /// layer's floor counts, and nothing shares the floor.
    fn ordering_over(&self, max_key: Option<Key>, max_shared_kind: PrimitiveKind) -> u32 {
        match max_key {
            Some(max_key)
                if max_key.ordering() > self.floor
                    && max_key <= Key::new(max_key.ordering(), max_shared_kind) =>
            {
                max_key.ordering()
            }
            Some(max_key) if max_key.ordering() > self.floor => max_key.ordering() + 1,
            _ => self.floor + 1,
        }
    }

    /// Stores bounds under `key`, keeping the highest key and the scene's extent current.
    fn store(&mut self, new_bounds: NodeBounds, key: Key) {
        let is_new_max = match &self.max_leaf {
            None => true,
            Some((_, max_key)) => key >= *max_key,
        };
        if is_new_max {
            self.max_leaf = Some((new_bounds, key));
        }
        let scene_bounds = match &self.scene_bounds {
            None => new_bounds,
            Some(scene_bounds) => scene_bounds.union(&new_bounds),
        };
        self.scene_bounds = Some(scene_bounds);
        let tier = Self::tier_for(&new_bounds, &scene_bounds);
        self.tiers[tier].insert(new_bounds, key, &mut self.insert_path);
    }

    fn tier_for(bounds: &NodeBounds, scene_bounds: &NodeBounds) -> usize {
        let half_perimeter = bounds.heuristic_half_perimeter();
        let scene_half_perimeter = scene_bounds.heuristic_half_perimeter();
        if half_perimeter > scene_half_perimeter * LARGE_TIER_MIN_FRACTION {
            0
        } else if half_perimeter > scene_half_perimeter * MEDIUM_TIER_MIN_FRACTION {
            1
        } else {
            2
        }
    }

    fn winner_contains(&self, winner: WinnerLocation, inner: &NodeBounds) -> bool {
        match winner {
            WinnerLocation::MaxLeaf => self
                .max_leaf
                .as_ref()
                .is_some_and(|(bounds, _)| bounds.contains(inner)),
            WinnerLocation::Leaf {
                tier,
                page_index,
                slot,
            } => self.tiers[tier].leaf_pages[page_index]
                .lanes
                .slot_contains(slot, inner),
        }
    }

    /// Finds the maximum key among all bounds that intersect with the query,
    /// along with where the bounds that has it is stored.
    fn find_max_key(&mut self, query: &NodeBounds) -> Option<(Key, WinnerLocation)> {
        #[cfg(test)]
        {
            self.searches += 1;
        }
        self.take_pending();
        let (global_max_bounds, global_max_key) = self.max_leaf.as_ref()?;
        if global_max_bounds.intersects(query) {
            return Some((*global_max_key, WinnerLocation::MaxLeaf));
        }
        let global_max_key = *global_max_key;

        let mut best = SearchResult {
            key: Key::MIN,
            location: None,
        };
        for (tier_index, tier) in self.tiers.iter().enumerate() {
            tier.search(
                tier_index,
                query,
                global_max_key,
                &mut best,
                &mut self.search_stack,
            );
            if best.key == global_max_key {
                break;
            }
        }
        Some((best.key, best.location?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Bounds, Point, ScaledPixels, Size};
    use rand::{Rng, SeedableRng};

    #[test]
    fn test_insert() {
        let mut tree = BoundsTree::default();
        let (quad, shadow) = (PrimitiveKind::Quad, PrimitiveKind::Shadow);
        let bounds1 = bounds(0.0, 0.0, 10.0, 10.0);
        let bounds2 = bounds(5.0, 5.0, 10.0, 10.0);
        let bounds3 = bounds(10.0, 10.0, 10.0, 10.0);

        // Insert the bounds into the tree and verify the order is correct
        assert_eq!(tree.insert(bounds1, quad, shadow), 1);
        assert_eq!(tree.insert(bounds2, quad, shadow), 2);
        assert_eq!(tree.insert(bounds3, quad, shadow), 3);

        // Insert non-overlapping bounds and verify they can reuse orders
        let bounds4 = bounds(20.0, 20.0, 10.0, 10.0);
        let bounds5 = bounds(40.0, 40.0, 10.0, 10.0);
        let bounds6 = bounds(25.0, 25.0, 10.0, 10.0);
        assert_eq!(tree.insert(bounds4, quad, shadow), 1); // bounds4 does not overlap with bounds1, bounds2, or bounds3
        assert_eq!(tree.insert(bounds5, quad, shadow), 1); // bounds5 does not overlap with any other bounds
        assert_eq!(tree.insert(bounds6, quad, shadow), 2); // bounds6 overlaps with bounds4, so it should have a different order
    }

    #[test]
    fn test_random_iterations() {
        let max_bounds = 100;
        for seed in 1..=1000 {
            let mut tree = BoundsTree::default();
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed as u64);
            let mut expected_quads: Vec<(Bounds<ScaledPixels>, u32, PrimitiveKind)> = Vec::new();
            let kinds = [
                PrimitiveKind::Shadow,
                PrimitiveKind::Quad,
                PrimitiveKind::Path,
                PrimitiveKind::Underline,
            ];

            // Insert a random number of random AABBs into the tree.
            let num_bounds = rng.random_range(1..=max_bounds);
            for _ in 0..num_bounds {
                let min_x: f32 = rng.random_range(-100.0..100.0);
                let min_y: f32 = rng.random_range(-100.0..100.0);
                let width: f32 = rng.random_range(0.0..50.0);
                let height: f32 = rng.random_range(0.0..50.0);
                let bounds = bounds(min_x, min_y, width, height);
                let kind = kinds[rng.random_range(0..kinds.len())];
                let max_shared_kind = kinds[rng.random_range(0..kinds.len())];

                let max_intersecting = expected_quads
                    .iter()
                    .filter(|quad| quad.0.intersects(&bounds))
                    .map(|quad| (quad.1, quad.2))
                    .max();
                let expected_ordering = match max_intersecting {
                    None => 1,
                    Some((ordering, max_kind)) if max_kind <= max_shared_kind => ordering,
                    Some((ordering, _)) => ordering + 1,
                };
                expected_quads.push((bounds, expected_ordering, kind));

                let actual_ordering = tree.insert(bounds, kind, max_shared_kind);
                assert_eq!(actual_ordering, expected_ordering);
            }
        }
    }

    const ITEM_COUNT: usize = 2_500;
    const INVARIANT_CHECK_INTERVAL: usize = 97;

    const ALL_KINDS: [PrimitiveKind; 9] = [
        PrimitiveKind::Shadow,
        PrimitiveKind::Quad,
        PrimitiveKind::Path,
        PrimitiveKind::Underline,
        PrimitiveKind::MonochromeSprite,
        PrimitiveKind::SubpixelSprite,
        PrimitiveKind::PolychromeSprite,
        PrimitiveKind::Surface,
        PrimitiveKind::NativeView,
    ];

    #[derive(Clone, Copy, Debug)]
    enum KindMode {
        Shared,
        MonochromeSpriteUnderline,
        QuadShadow,
        AllKinds,
    }

    const KIND_MODES: [KindMode; 4] = [
        KindMode::Shared,
        KindMode::MonochromeSpriteUnderline,
        KindMode::QuadShadow,
        KindMode::AllKinds,
    ];

    impl KindMode {
        fn kinds(self, rng: &mut impl Rng) -> (PrimitiveKind, PrimitiveKind) {
            match self {
                KindMode::Shared => (PrimitiveKind::Quad, PrimitiveKind::Quad),
                KindMode::MonochromeSpriteUnderline => {
                    (PrimitiveKind::MonochromeSprite, PrimitiveKind::Underline)
                }
                KindMode::QuadShadow => (PrimitiveKind::Quad, PrimitiveKind::Shadow),
                KindMode::AllKinds => (
                    ALL_KINDS[rng.random_range(0..ALL_KINDS.len())],
                    ALL_KINDS[rng.random_range(0..ALL_KINDS.len())],
                ),
            }
        }
    }

    fn bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: Point {
                x: ScaledPixels(x),
                y: ScaledPixels(y),
            },
            size: Size {
                width: ScaledPixels(width),
                height: ScaledPixels(height),
            },
        }
    }

    fn expected_ordering(
        inserted: &[(Bounds<ScaledPixels>, u32, PrimitiveKind)],
        new_bounds: &Bounds<ScaledPixels>,
        max_shared_kind: PrimitiveKind,
    ) -> u32 {
        let max_intersecting = inserted
            .iter()
            .filter(|(bounds, _, _)| bounds.intersects(new_bounds))
            .map(|(_, ordering, kind)| (*ordering, *kind))
            .max();
        match max_intersecting {
            None => 1,
            Some((ordering, max_kind)) if max_kind <= max_shared_kind => ordering,
            Some((ordering, _)) => ordering + 1,
        }
    }

    /// Inserts every item into `tree` and a brute-force oracle, asserting that
    /// they agree on every ordering and that the tree stays well-formed.
    fn assert_matches_oracle(
        tree: &mut BoundsTree,
        items: &[(Bounds<ScaledPixels>, PrimitiveKind, PrimitiveKind)],
        label: &str,
    ) {
        let mut inserted: Vec<(Bounds<ScaledPixels>, u32, PrimitiveKind)> =
            Vec::with_capacity(items.len());
        for (item_index, (new_bounds, kind, max_shared_kind)) in items.iter().enumerate() {
            let expected = expected_ordering(&inserted, new_bounds, *max_shared_kind);
            let actual = tree.insert(*new_bounds, *kind, *max_shared_kind);
            assert_eq!(
                actual, expected,
                "{label}: item {item_index} {new_bounds:?} kind {kind:?} max shared {max_shared_kind:?}"
            );
            inserted.push((*new_bounds, expected, *kind));
            if item_index % INVARIANT_CHECK_INTERVAL == 0 {
                assert_invariants(tree, inserted.len(), label);
            }
        }
        assert_invariants(tree, inserted.len(), label);
    }

    fn covers(outer: &NodeBounds, inner: &NodeBounds) -> bool {
        outer.min_x <= inner.min_x
            && inner.max_x <= outer.max_x
            && outer.min_y <= inner.min_y
            && inner.max_y <= outer.max_y
    }

    fn assert_invariants(tree: &BoundsTree, inserted_count: usize, label: &str) {
        let mut stored_count = 0;
        let mut max_key = None;
        for (tier_index, tier) in tree.tiers.iter().enumerate() {
            let label = format!("{label} tier {tier_index}");
            stored_count += assert_tier_invariants(tier, &label);
            if tier.root.is_some() {
                max_key = cmp::max(max_key, Some(tier.root_max_key));
                let Some(scene_bounds) = &tree.scene_bounds else {
                    panic!("{label}: missing scene bounds");
                };
                assert!(covers(scene_bounds, &tier.root_bounds), "{label}");
            }
        }
        assert!(stored_count <= inserted_count, "{label}");
        assert_eq!(
            tree.max_leaf
                .as_ref()
                .map(|(_, max_leaf_key)| *max_leaf_key),
            max_key,
            "{label}"
        );
        if max_key.is_none() {
            assert!(tree.scene_bounds.is_none(), "{label}");
        }
    }

    /// Returns the number of stored bounds.
    fn assert_tier_invariants(tier: &PageTree, label: &str) -> usize {
        let Some(root) = tier.root else {
            assert!(tier.leaf_pages.is_empty(), "{label}");
            assert!(tier.internal_pages.is_empty(), "{label}");
            return 0;
        };

        let mut visited_leaf_pages = vec![false; tier.leaf_pages.len()];
        let mut visited_internal_pages = vec![false; tier.internal_pages.len()];
        let mut leaf_depth = None;
        let mut stored_count = 0;
        let mut stack = vec![(root, 0usize)];
        while let Some((node, depth)) = stack.pop() {
            match node.page_index() {
                PageIndex::Leaf(page_index) => {
                    assert!(!visited_leaf_pages[page_index], "{label}: leaf page reused");
                    visited_leaf_pages[page_index] = true;
                    assert_eq!(
                        *leaf_depth.get_or_insert(depth),
                        depth,
                        "{label}: leaf pages at different depths"
                    );
                    let page = &tier.leaf_pages[page_index];
                    assert!((1..=PAGE_CAPACITY).contains(&page.len()), "{label}");
                    assert!(page.keys[..page.len()].is_sorted(), "{label}");
                    assert!(page.keys[0] > Key::MIN, "{label}");
                    stored_count += page.len();
                }
                PageIndex::Internal(page_index) => {
                    assert!(
                        !visited_internal_pages[page_index],
                        "{label}: internal page reused"
                    );
                    visited_internal_pages[page_index] = true;
                    let page = &tier.internal_pages[page_index];
                    let min_len = if node == root { 2 } else { 1 };
                    assert!((min_len..=PAGE_CAPACITY).contains(&page.len()), "{label}");
                    assert!(page.keys[..page.len()].is_sorted(), "{label}");
                    let children_are_leaves = page.children[0].is_leaf_page();
                    for slot in 0..page.len() {
                        let child = page.children[slot];
                        assert_eq!(child.is_leaf_page(), children_are_leaves, "{label}");
                        let (child_bounds, child_max_key) = page_summary(tier, child);
                        assert_eq!(page.keys[slot], child_max_key, "{label}: stale max key");
                        let slot_bounds = page.lanes.get(slot);
                        assert!(
                            covers(&slot_bounds, &child_bounds),
                            "{label}: {slot_bounds:?} does not cover child {child_bounds:?}"
                        );
                        stack.push((child, depth + 1));
                    }
                }
            }
        }

        assert!(visited_leaf_pages.iter().all(|visited| *visited), "{label}");
        assert!(
            visited_internal_pages.iter().all(|visited| *visited),
            "{label}"
        );
        let (root_page_bounds, root_page_max_key) = page_summary(tier, root);
        assert_eq!(tier.root_max_key, root_page_max_key, "{label}");
        assert!(covers(&tier.root_bounds, &root_page_bounds), "{label}");
        stored_count
    }

    fn page_summary(tier: &PageTree, node: NodeId) -> (NodeBounds, Key) {
        match node.page_index() {
            PageIndex::Leaf(page_index) => {
                let page = &tier.leaf_pages[page_index];
                (page.bounds(), page.max_key())
            }
            PageIndex::Internal(page_index) => {
                let page = &tier.internal_pages[page_index];
                (page.bounds(), page.max_key())
            }
        }
    }

    fn stored_count(tree: &BoundsTree) -> usize {
        tree.tiers
            .iter()
            .flat_map(|tier| &tier.leaf_pages)
            .map(|page| page.len())
            .sum()
    }

    fn tree_height(tree: &BoundsTree) -> usize {
        tree.tiers
            .iter()
            .map(|tier| {
                let mut height = 0;
                let mut node = tier.root;
                while let Some(current) = node {
                    height += 1;
                    node = match current.page_index() {
                        PageIndex::Leaf(_) => None,
                        PageIndex::Internal(page_index) => {
                            Some(tier.internal_pages[page_index].children[0])
                        }
                    };
                }
                height
            })
            .max()
            .unwrap_or(0)
    }

    fn log_uniform(rng: &mut impl Rng, min: f32, max: f32) -> f32 {
        rng.random_range(min.ln()..max.ln()).exp()
    }

    fn overlap_scenario(rng: &mut impl Rng) -> Vec<Bounds<ScaledPixels>> {
        (0..ITEM_COUNT)
            .map(|_| {
                bounds(
                    rng.random_range(0.0..200.0),
                    rng.random_range(0.0..200.0),
                    rng.random_range(10.0..100.0),
                    rng.random_range(10.0..100.0),
                )
            })
            .collect()
    }

    fn nested_shrinking_scenario() -> Vec<Bounds<ScaledPixels>> {
        (0..ITEM_COUNT)
            .map(|item_index| {
                let inset = item_index as f32 * 0.2;
                bounds(inset, inset, 1_200.0 - inset * 2.0, 1_000.0 - inset * 2.0)
            })
            .collect()
    }

    fn nested_growing_scenario() -> Vec<Bounds<ScaledPixels>> {
        let mut items = nested_shrinking_scenario();
        items.reverse();
        items
    }

    fn clusters_scenario(rng: &mut impl Rng) -> Vec<Bounds<ScaledPixels>> {
        let centers: Vec<(f32, f32)> = (0..24)
            .map(|_| {
                (
                    rng.random_range(0.0..4_000.0),
                    rng.random_range(0.0..3_000.0),
                )
            })
            .collect();
        (0..ITEM_COUNT)
            .map(|_| {
                let (center_x, center_y) = centers[rng.random_range(0..centers.len())];
                bounds(
                    center_x + rng.random_range(-60.0..60.0),
                    center_y + rng.random_range(-60.0..60.0),
                    rng.random_range(1.0..40.0),
                    rng.random_range(1.0..40.0),
                )
            })
            .collect()
    }

    fn grid_scenario(rng: &mut impl Rng) -> Vec<Bounds<ScaledPixels>> {
        let columns = 50;
        (0..ITEM_COUNT)
            .map(|item_index| {
                let column = (item_index % columns) as f32;
                let row = (item_index / columns) as f32;
                if rng.random_ratio(1, 10) {
                    bounds(
                        column * 20.0 - 5.0,
                        row * 20.0 - 5.0,
                        rng.random_range(20.0..90.0),
                        rng.random_range(20.0..90.0),
                    )
                } else {
                    bounds(column * 20.0, row * 20.0, 20.0, 20.0)
                }
            })
            .collect()
    }

    fn stripes_scenario(rng: &mut impl Rng) -> Vec<Bounds<ScaledPixels>> {
        (0..ITEM_COUNT)
            .map(|item_index| {
                let offset = (item_index % 200) as f32 * 18.0;
                if item_index % 2 == 0 {
                    bounds(0.0, offset, 3_600.0, rng.random_range(4.0..24.0))
                } else {
                    bounds(offset, 0.0, rng.random_range(4.0..24.0), 3_600.0)
                }
            })
            .collect()
    }

    fn overlay_scenario(rng: &mut impl Rng) -> Vec<Bounds<ScaledPixels>> {
        (0..ITEM_COUNT)
            .map(|item_index| {
                if item_index % 250 == 249 {
                    bounds(
                        rng.random_range(-50.0..50.0),
                        rng.random_range(-50.0..50.0),
                        rng.random_range(800.0..1_200.0),
                        rng.random_range(600.0..900.0),
                    )
                } else {
                    bounds(
                        rng.random_range(0.0..1_000.0),
                        rng.random_range(0.0..800.0),
                        rng.random_range(2.0..60.0),
                        rng.random_range(2.0..20.0),
                    )
                }
            })
            .collect()
    }

    fn random_scenario(rng: &mut impl Rng) -> Vec<Bounds<ScaledPixels>> {
        (0..ITEM_COUNT)
            .map(|_| {
                bounds(
                    rng.random_range(-500.0..3_000.0),
                    rng.random_range(-500.0..2_000.0),
                    log_uniform(rng, 0.5, 2_000.0),
                    log_uniform(rng, 0.5, 2_000.0),
                )
            })
            .collect()
    }

    fn with_kinds(
        items: &[Bounds<ScaledPixels>],
        mode: KindMode,
        rng: &mut impl Rng,
    ) -> Vec<(Bounds<ScaledPixels>, PrimitiveKind, PrimitiveKind)> {
        items
            .iter()
            .map(|item| {
                let (kind, max_shared_kind) = mode.kinds(rng);
                (*item, kind, max_shared_kind)
            })
            .collect()
    }

    fn assert_scenario_matches_oracle(name: &str, items: &[Bounds<ScaledPixels>], seed: u64) {
        for mode in KIND_MODES {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let label = format!("{name} {mode:?} seed {seed}");
            let items = with_kinds(items, mode, &mut rng);
            assert_matches_oracle(&mut BoundsTree::default(), &items, &label);
        }
    }

    #[test]
    fn test_oracle_overlap() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        assert_scenario_matches_oracle("overlap", &overlap_scenario(&mut rng), 1);
    }

    #[test]
    fn test_oracle_nested_shrinking() {
        assert_scenario_matches_oracle("nested shrinking", &nested_shrinking_scenario(), 2);
    }

    #[test]
    fn test_oracle_nested_growing() {
        assert_scenario_matches_oracle("nested growing", &nested_growing_scenario(), 3);
    }

    #[test]
    fn test_oracle_clusters() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(4);
        assert_scenario_matches_oracle("clusters", &clusters_scenario(&mut rng), 4);
    }

    #[test]
    fn test_oracle_grid() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        assert_scenario_matches_oracle("grid", &grid_scenario(&mut rng), 5);
    }

    #[test]
    fn test_oracle_stripes() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(6);
        assert_scenario_matches_oracle("stripes", &stripes_scenario(&mut rng), 6);
    }

    #[test]
    fn test_oracle_overlay() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        assert_scenario_matches_oracle("overlay", &overlay_scenario(&mut rng), 7);
    }

    #[test]
    fn test_oracle_random() {
        for seed in [8, 9, 10] {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            assert_scenario_matches_oracle("random", &random_scenario(&mut rng), seed);
        }
    }

    #[test]
    fn test_union_keeps_exact_corners() {
        let mut tree = BoundsTree::default();
        let (quad, path, shadow) = (
            PrimitiveKind::Quad,
            PrimitiveKind::Path,
            PrimitiveKind::Shadow,
        );
        assert_eq!(tree.insert(bounds(0.0, 0.0, 0.1, 10.0), quad, shadow), 1);
        // Stored as an origin and size, the union of these would put its right
        // edge at `-1000.0 + 1000.1`, which rounds to just below `0.1`.
        assert_eq!(
            tree.insert(bounds(-1000.0, 0.0, 1.0, 10.0), path, shadow),
            1
        );
        assert_eq!(
            tree.insert(bounds(0.09999, 0.0, 1.0, 10.0), quad, shadow),
            2
        );
    }

    #[test]
    fn test_nested_bounds_are_subsumed() {
        let (quad, shadow) = (PrimitiveKind::Quad, PrimitiveKind::Shadow);

        let mut shrinking = BoundsTree::default();
        for item in nested_shrinking_scenario() {
            assert_eq!(shrinking.insert(item, quad, quad), 1);
        }
        assert_eq!(stored_count(&shrinking), 1);
        assert_invariants(&shrinking, ITEM_COUNT, "shrinking");

        let mut growing = BoundsTree::default();
        for item in nested_growing_scenario() {
            assert_eq!(growing.insert(item, quad, quad), 1);
        }
        assert_eq!(stored_count(&growing), 1);
        assert_invariants(&growing, ITEM_COUNT, "growing");

        // Each bounds needs a new ordering, so it can never be dropped in favor
        // of the bounds containing it, but it does replace the one it contains.
        let mut incrementing = BoundsTree::default();
        for (item_index, item) in nested_growing_scenario().into_iter().enumerate() {
            assert_eq!(
                incrementing.insert(item, quad, shadow),
                item_index as u32 + 1
            );
        }
        assert_eq!(stored_count(&incrementing), 1);

        let mut disjoint = BoundsTree::default();
        for item_index in 0..ITEM_COUNT {
            let item = bounds(item_index as f32 * 10.0, 0.0, 5.0, 5.0);
            assert_eq!(disjoint.insert(item, quad, shadow), 1);
        }
        assert_eq!(stored_count(&disjoint), ITEM_COUNT);
        assert_invariants(&disjoint, ITEM_COUNT, "disjoint");
        assert!(
            tree_height(&disjoint) <= 6,
            "height {}",
            tree_height(&disjoint)
        );
    }

    #[test]
    fn test_touching_edges() {
        let mut tree = BoundsTree::default();
        let (quad, shadow) = (PrimitiveKind::Quad, PrimitiveKind::Shadow);
        assert_eq!(tree.insert(bounds(0.0, 0.0, 10.0, 10.0), quad, shadow), 1);
        assert_eq!(tree.insert(bounds(10.0, 0.0, 10.0, 10.0), quad, shadow), 1);
        assert_eq!(tree.insert(bounds(0.0, 10.0, 10.0, 10.0), quad, shadow), 1);
        assert_eq!(tree.insert(bounds(10.0, 10.0, 10.0, 10.0), quad, shadow), 1);
        assert_eq!(
            tree.insert(bounds(-10.0, -10.0, 10.0, 10.0), quad, shadow),
            1
        );
        assert_eq!(tree.insert(bounds(9.0, 9.0, 2.0, 2.0), quad, shadow), 2);

        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let items: Vec<_> = (0..ITEM_COUNT)
            .map(|_| {
                let (kind, max_shared_kind) = KindMode::AllKinds.kinds(&mut rng);
                let item = bounds(
                    rng.random_range(0..40) as f32 * 5.0,
                    rng.random_range(0..40) as f32 * 5.0,
                    rng.random_range(0..6) as f32 * 5.0,
                    rng.random_range(0..6) as f32 * 5.0,
                );
                (item, kind, max_shared_kind)
            })
            .collect();
        assert_matches_oracle(&mut BoundsTree::default(), &items, "touching");
    }

    #[test]
    fn test_zero_and_negative_sizes() {
        let mut tree = BoundsTree::default();
        let (quad, shadow) = (PrimitiveKind::Quad, PrimitiveKind::Shadow);
        assert_eq!(tree.insert(bounds(0.0, 0.0, 100.0, 100.0), quad, shadow), 1);
        assert_eq!(tree.insert(bounds(10.0, 10.0, 0.0, 0.0), quad, shadow), 2);
        assert_eq!(tree.insert(bounds(10.0, 10.0, 0.0, 10.0), quad, shadow), 2);
        assert_eq!(
            tree.insert(bounds(50.0, 50.0, -10.0, -10.0), quad, shadow),
            2
        );
        assert_eq!(tree.insert(bounds(50.0, 50.0, 10.0, 10.0), quad, shadow), 2);
        assert_eq!(tree.insert(bounds(200.0, 200.0, 0.0, 0.0), quad, shadow), 1);
        assert_eq!(tree.insert(bounds(200.0, 200.0, 0.0, 0.0), quad, shadow), 1);
        assert_eq!(
            tree.insert(bounds(300.0, 300.0, -10.0, -10.0), quad, shadow),
            1
        );
        assert_eq!(
            tree.insert(bounds(300.0, 300.0, -10.0, -10.0), quad, shadow),
            1
        );

        let mut rng = rand::rngs::StdRng::seed_from_u64(12);
        for mode in KIND_MODES {
            let items: Vec<_> = (0..ITEM_COUNT)
                .map(|_| {
                    let (kind, max_shared_kind) = mode.kinds(&mut rng);
                    let item = bounds(
                        rng.random_range(-300.0..300.0),
                        rng.random_range(-300.0..300.0),
                        rng.random_range(-80.0..80.0),
                        rng.random_range(-80.0..80.0),
                    );
                    (item, kind, max_shared_kind)
                })
                .collect();
            assert_matches_oracle(
                &mut BoundsTree::default(),
                &items,
                &format!("negative sizes {mode:?}"),
            );
        }
    }

    #[test]
    fn test_negative_coordinates() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(13);
        let items: Vec<_> = (0..ITEM_COUNT)
            .map(|_| {
                let (kind, max_shared_kind) = KindMode::AllKinds.kinds(&mut rng);
                let item = bounds(
                    rng.random_range(-5_000.0..-1_000.0),
                    rng.random_range(-5_000.0..-1_000.0),
                    log_uniform(&mut rng, 1.0, 1_500.0),
                    log_uniform(&mut rng, 1.0, 1_500.0),
                );
                (item, kind, max_shared_kind)
            })
            .collect();
        assert_matches_oracle(&mut BoundsTree::default(), &items, "negative coordinates");
    }

    #[test]
    fn test_clear_reuse() {
        let mut tree = BoundsTree::default();
        for seed in 15..18 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let items = with_kinds(&random_scenario(&mut rng), KindMode::AllKinds, &mut rng);
            tree.clear();
            assert_invariants(&tree, 0, "cleared");
            assert_matches_oracle(&mut tree, &items, &format!("clear reuse seed {seed}"));
        }
    }

    #[test]
    fn test_scaled_pixels_edge_values() {
        let edge_values = [
            -0.0,
            0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0xffc0_0001),
        ];
        let mut rng = rand::rngs::StdRng::seed_from_u64(20);
        let value = |rng: &mut rand::rngs::StdRng, min: f32, max: f32| {
            if rng.random_ratio(1, 6) {
                edge_values[rng.random_range(0..edge_values.len())]
            } else {
                rng.random_range(min..max)
            }
        };
        for mode in KIND_MODES {
            let items: Vec<_> = (0..ITEM_COUNT)
                .map(|_| {
                    let (kind, max_shared_kind) = mode.kinds(&mut rng);
                    let item = bounds(
                        value(&mut rng, -200.0, 200.0),
                        value(&mut rng, -200.0, 200.0),
                        value(&mut rng, -20.0, 100.0),
                        value(&mut rng, -20.0, 100.0),
                    );
                    (item, kind, max_shared_kind)
                })
                .collect();
            assert_matches_oracle(
                &mut BoundsTree::default(),
                &items,
                &format!("scaled pixels edge values {mode:?}"),
            );
        }
    }
}
