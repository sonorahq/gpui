//! Keeps the blurred result of filtered layers that a frame draws exactly as the frame before, so
//! a layer that stands still is composited from its copy instead of being drawn and blurred again.

use super::{
    Backend, Texels,
    items::{ListVisitor, SceneItem, within},
    keys::{KeyWriter, hash},
    layer_walk::{LayerGroup, LayerWalk},
};
use crate::{BlurPasses, Bounds, DrawOrder, LayerEffect, ScaledPixels, Scene};
use gpui_util::collections::FxHashMap;
use std::ops::Range;

/// How many frames the copy of a group that rises on a grid coarser than a pixel outlives the last
/// frame that used it. A pyramid blur repeats only after a move by a whole number of its deepest
/// texels, so a layer scrolling by a few pixels a frame comes back to each copy every few frames.
const LINGER_FRAMES: u32 = 8;

/// How far past its blur the composite of a layer may sample, which a copy has to hold too.
const SAMPLED: f32 = 2.;

/// What a frame does with one group of layers.
#[derive(Clone, Copy, PartialEq)]
enum Plan {
    /// Draws and blurs it as usual.
    Draw,
    /// Draws and blurs it, then keeps a copy of the result. A copy that `lingers` outlives frames
    /// that do not use it.
    Record { lingers: bool },
    /// Composites the copy an earlier frame kept.
    Reuse,
}

/// What the frame being drawn does with the group at the same place in its walk.
struct Planned {
    plan: Plan,
    hash: u64,
    /// The part of the frame the group's composite reads.
    region: Texels,
}

/// The copy of one group's blurred result.
struct Entry<T> {
    /// Everything the group's pixels follow from. An entry is reused only for equal bytes, so a
    /// colliding hash never shows the wrong layer.
    key: Vec<u8>,
    texture: T,
    /// The part of the frame the copy was cut out of.
    region: Texels,
    /// Whether the entry outlives frames that do not use it, for up to `LINGER_FRAMES`.
    lingers: bool,
    /// How many frames in a row have not used the entry.
    idle: u32,
}

/// The copy kept of a layer's result, as the frame composites it.
pub struct KeptLayer<'a, T> {
    /// The copy, as large as `region`.
    pub texture: &'a T,
    /// The pixels of the frame the copy stands for.
    pub region: Texels,
}

/// The result of a group a frame has to keep, handed back with its copy to [`KeptLayers::keep`].
pub struct LayerRecord {
    group: usize,
    /// The part of the frame to copy.
    pub region: Texels,
}

/// The kept layers of a window, each copied into a texture `T`, and what the frame being drawn does
/// with each. [`Self::clear`] it when the frame changes size, fails or stops coming.
pub struct KeptLayers<T> {
    entries: FxHashMap<u64, Entry<T>>,
    planned: Vec<Planned>,
    /// The frame each key a group could have kept was last planned in. A group is copied only
    /// once a second frame draws it unchanged, the frame right after for most groups and within
    /// `LINGER_FRAMES` for one that lingers, so layers that change every frame cost no copies.
    seen: FxHashMap<u64, u32>,
    /// Counts the frames planned, for `seen`.
    frame: u32,
    /// The key and hash each group had the last time a frame planned it, by the group's place in
    /// the frame, so a group that did not change is not hashed again.
    last: Vec<(Vec<u8>, u64)>,
    /// The pixels every entry holds together.
    held_px: u64,
    key: KeyWriter,
}

impl<T> Default for KeptLayers<T> {
    fn default() -> Self {
        Self {
            entries: FxHashMap::default(),
            planned: Vec::new(),
            seen: FxHashMap::default(),
            frame: 0,
            last: Vec::new(),
            held_px: 0,
            key: KeyWriter::default(),
        }
    }
}

impl<T> KeptLayers<T> {
    /// Decides for every group of `walk` whether it is drawn, drawn and kept, or composited from
    /// the copy an earlier frame kept, and has the walk leave out the last. `frame_size` is in
    /// pixels.
    pub fn plan(
        &mut self,
        scene: &Scene,
        walk: &mut LayerWalk,
        backend: &impl Backend,
        frame_size: (u32, u32),
    ) {
        self.planned.clear();
        self.frame = self.frame.wrapping_add(1);
        let frame = self.frame;
        self.seen
            .retain(|_, seen| frame.wrapping_sub(*seen) <= LINGER_FRAMES);
        // The copies together hold at most a frame's worth of pixels.
        let budget = u64::from(frame_size.0) * u64::from(frame_size.1);
        for group in walk.groups() {
            let planned = self.plan_group(scene, group, backend, frame_size, budget);
            self.planned.push(planned.unwrap_or(Planned {
                plan: Plan::Draw,
                hash: 0,
                region: Texels::default(),
            }));
        }
        walk.place(|group| self.reuses(group));
    }

    /// What the frame does with the next group, or `None` for one that cannot be kept.
    fn plan_group(
        &mut self,
        scene: &Scene,
        group: &LayerGroup,
        backend: &impl Backend,
        frame_size: (u32, u32),
        budget: u64,
    ) -> Option<Planned> {
        let (blurred, reach) = (group.blurred(), group.reach);
        let unfinished = backend.unfinished(&group.layer, reach);
        let margin = unfinished.unwrap_or_default() + ScaledPixels(SAMPLED);
        let region = Texels::covering(blurred.dilate(margin), frame_size, 0);
        if region.is_empty() {
            return None;
        }
        let step = match unfinished {
            // The pass still to run reads along the columns of the frame it is composited in, so
            // the copy serves every place.
            Some(_) => Some(1),
            None => rise_step(&group.layer, blurred, reach),
        };
        let step = step.filter(|_| rises(scene, group));
        // The key holds vertical places from the step at or above the region, so two frames share
        // a key only when the group moved by whole steps.
        let rise = step.map_or(0., |step| (region.top - region.top % step) as f32);
        self.key.start(rise);
        if !write_key(scene, group, blurred, &mut self.key)
            || !self.key.generations(|id| backend.generation(id))
        {
            return None;
        }
        // The top and the bottom of the reach say nothing of a group that rises, which reads
        // nowhere near them.
        self.key.push(&u32::from(step.is_some()));
        self.key.float(reach.left().0);
        self.key.float(reach.right().0);
        if step.is_none() {
            self.key.float(reach.top().0);
            self.key.float(reach.bottom().0);
        }

        let key = self.key.as_bytes();
        let index = self.planned.len();
        if self.last.len() <= index {
            self.last.resize_with(index + 1, Default::default);
        }
        let last = &mut self.last[index];
        if last.0 != key {
            last.0.clear();
            last.0.extend_from_slice(key);
            last.1 = hash(key);
        }
        let hash = last.1;
        let lingers = step.is_some_and(|step| step > 1);
        let window = match lingers {
            true => LINGER_FRAMES,
            false => 1,
        };
        let frame = self.frame;
        let seen = self
            .seen
            .insert(hash, frame)
            .is_some_and(|seen| seen != frame && frame.wrapping_sub(seen) <= window);
        let held = self.entries.get(&hash).is_some_and(|entry| {
            // A copy of a group that rises serves the same columns at any height.
            let top = match step {
                Some(_) => region.top,
                None => entry.region.top,
            };
            entry.key == key
                && Texels {
                    top,
                    ..entry.region
                } == region
        });
        let affordable = self.held_px + region.area() <= budget;
        let plan = match (held, seen && affordable) {
            (true, _) => Plan::Reuse,
            (false, true) => Plan::Record { lingers },
            (false, false) => Plan::Draw,
        };
        Some(Planned { plan, hash, region })
    }

    /// Whether the frame composites the group at `group` in its walk from a copy.
    pub fn reuses(&self, group: usize) -> bool {
        self.planned
            .get(group)
            .is_some_and(|planned| planned.plan == Plan::Reuse)
    }

    /// The copy of the group at `group` in the walk, where it stands in this frame. `None` unless
    /// the frame composites the group from it.
    pub fn kept(&self, group: usize) -> Option<KeptLayer<'_, T>> {
        let planned = self.planned.get(group)?;
        if planned.plan != Plan::Reuse {
            return None;
        }
        Some(KeptLayer {
            texture: &self.entries.get(&planned.hash)?.texture,
            region: planned.region,
        })
    }

    /// Which part of the result of the group at `group` the frame has to copy and hand to
    /// [`Self::keep`], if any.
    pub fn record(&self, group: usize) -> Option<LayerRecord> {
        let planned = self.planned.get(group)?;
        matches!(planned.plan, Plan::Record { .. }).then_some(LayerRecord {
            group,
            region: planned.region,
        })
    }

    /// Keeps `texture` as the copy `record` asked for.
    pub fn keep(&mut self, record: LayerRecord, texture: T) {
        let planned = &self.planned[record.group];
        let Plan::Record { lingers } = planned.plan else {
            debug_assert!(false, "a record is only given out for a group to keep");
            return;
        };
        self.held_px += planned.region.area();
        let entry = Entry {
            key: self.last[record.group].0.clone(),
            texture,
            region: planned.region,
            lingers,
            idle: 0,
        };
        if let Some(old) = self.entries.insert(planned.hash, entry) {
            self.held_px -= old.region.area();
        }
    }

    /// Ends a frame: drops every copy it neither made nor used, except one that lingers and has not
    /// been idle for longer than `LINGER_FRAMES`.
    pub fn finish(&mut self) {
        for entry in self.entries.values_mut() {
            entry.idle += 1;
        }
        for planned in &self.planned {
            if planned.plan != Plan::Draw
                && let Some(entry) = self.entries.get_mut(&planned.hash)
            {
                entry.idle = 0;
            }
        }
        let held_px = &mut self.held_px;
        self.entries.retain(|_, entry| {
            let kept = entry.idle == 0 || (entry.lingers && entry.idle <= LINGER_FRAMES);
            if !kept {
                *held_px -= entry.region.area();
            }
            kept
        });
    }

    /// Drops every copy, as when the frame changes size or was never drawn.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.planned.clear();
        self.seen.clear();
        self.last.clear();
        self.held_px = 0;
    }

    /// How many copies are kept.
    #[cfg(any(test, feature = "test-support"))]
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// How many groups of the frame are composited from a copy.
    #[cfg(any(test, feature = "test-support"))]
    pub fn reused(&self) -> usize {
        self.planned
            .iter()
            .filter(|planned| planned.plan == Plan::Reuse)
            .count()
    }
}

/// The steps, in device pixels, by which a layer's blurred result follows its contents when they
/// move up or down, or `None` when it does not. A gaussian follows every whole pixel and a pyramid
/// whole texels of its deepest level, since its passes halve on a grid fixed to the frame, as long
/// as no pass reads as far up or down as the edges of its reach, where reads are clamped.
fn rise_step(
    layer: &LayerEffect,
    blurred: Bounds<ScaledPixels>,
    reach: Bounds<ScaledPixels>,
) -> Option<u32> {
    if !layer.filter.blurs() {
        return None;
    }
    let passes = BlurPasses::for_sigma(layer.filter.blur);
    let step = match passes {
        BlurPasses::Gaussian(_) => 1,
        BlurPasses::Pyramid(pyramid) => 1 << pyramid.levels,
    };
    let reads = blurred.dilate(passes.source_margin() + ScaledPixels(2. + 2. * step as f32));
    let inside = reads.top() >= reach.top() && reads.bottom() <= reach.bottom();
    inside.then_some(step)
}

/// The draw orders a group holds.
fn orders(scene: &Scene, group: &LayerGroup) -> Range<DrawOrder> {
    scene.effects[group.layers[0]].start..group.layer.end
}

/// The layers of the scene that open within `orders`, by their index.
fn layers_in(
    scene: &Scene,
    orders: Range<DrawOrder>,
) -> impl Iterator<Item = (usize, &LayerEffect)> {
    let first = scene
        .effects
        .partition_point(|layer| layer.start < orders.start);
    scene
        .effects
        .iter()
        .enumerate()
        .skip(first)
        .take_while(move |(_, layer)| layer.start < orders.end)
}

/// Whether a group draws the same wherever it lands up or down the frame: one that holds no other
/// layer and only what follows it. Whether its blurred result moves with it is for [`rise_step`].
fn rises(scene: &Scene, group: &LayerGroup) -> bool {
    struct Follow {
        orders: Range<DrawOrder>,
        all: bool,
    }
    impl ListVisitor for Follow {
        fn list<T: SceneItem>(&mut self, items: &[T]) {
            self.all = self.all && within(items, self.orders.clone()).iter().all(T::follows);
        }
    }
    let orders = orders(scene, group);
    if layers_in(scene, orders.clone()).any(|(index, _)| !group.layers.contains(&index)) {
        return false;
    }
    let mut follow = Follow { orders, all: true };
    scene.each_list(&mut follow);
    follow.all
}

/// Writes everything a group's blurred result follows from: the area `blurred` the blur covers, the
/// blur and orders of the group's layers, every layer nested in them in full, and every primitive
/// they hold, with orders counted from where the group starts. What only its composite uses, such
/// as an edge fade, rounded corners or a translation, is left out, since the composite runs every
/// frame. Returns false for a group that cannot be kept: one that does not blur, unless it holds a
/// custom shader, which can cost as much to draw as a blur, one that is scaled and blurs, or one
/// that holds something drawn from more than its own data.
fn write_key(
    scene: &Scene,
    group: &LayerGroup,
    blurred: Bounds<ScaledPixels>,
    key: &mut KeyWriter,
) -> bool {
    let orders = orders(scene, group);
    let filter = group.layer.filter;
    let costly = match filter.blurs() {
        true => !filter.scales(),
        false => !within(&scene.shaders, orders.clone()).is_empty(),
    };
    if !costly || orders.is_empty() {
        return false;
    }
    key.bounds(blurred);
    key.float(filter.blur);
    key.push(&(group.layers.len() as u32));
    for (index, layer) in layers_in(scene, orders.clone()) {
        match group.layers.contains(&index) {
            true => {
                key.push(&(layer.start - orders.start));
                key.push(&layer.end.saturating_sub(orders.start));
            }
            false => key.layer(layer, Some(orders.start)),
        }
    }

    struct Contents<'a> {
        orders: Range<DrawOrder>,
        key: &'a mut KeyWriter,
        kept: bool,
    }
    impl ListVisitor for Contents<'_> {
        fn list<T: SceneItem>(&mut self, items: &[T]) {
            if !self.kept {
                return;
            }
            let items = within(items, self.orders.clone());
            self.key.push(&(items.len() as u32));
            for item in items {
                self.key.push(&(item.order() - self.orders.start));
                self.kept = self.kept && item.write(self.key);
            }
        }
    }
    let mut contents = Contents {
        orders,
        key,
        kept: true,
    };
    scene.each_list(&mut contents);
    contents.kept
}
