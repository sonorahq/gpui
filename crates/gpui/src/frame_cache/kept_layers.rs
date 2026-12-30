//! Keeps the blurred result of filtered layers that a frame draws exactly as the frame before, so
//! a layer that stands still is composited from its copy instead of being drawn and blurred again.

use super::{
    layer_clips,
    layers::{Group, LayerCache, Plan, group_clip, plan_groups, rises, write_key},
    push,
};
use anyhow::Result;
use gpui::{
    AtlasTextureId, BlurPasses, Bounds, LayerEffect, PrimitiveBatch, ScaledPixels, Scene, Size,
};
use std::time::{Duration, Instant};

/// The copy kept of a layer's result, as the frame composites it.
pub struct KeptLayer<'a, T> {
    pub texture: &'a T,
    /// The pixels of the frame the copy stands for: left, top, width and height.
    pub region: [u32; 4],
}

/// The kept layers of a window, each copied into a texture `T`, and what the frame being drawn does
/// with each. The renderer drops all of it when the frame changes size.
pub struct KeptLayers<T> {
    cache: LayerCache<T>,
    groups: Vec<Group>,
    /// What the frame does with each of `groups`.
    plans: Vec<Plan>,
    /// How much of the frame each layer of the scene has anything to show in.
    clips: Vec<Bounds<ScaledPixels>>,
    key: Vec<u8>,
    /// When a frame last held a layer.
    used: Option<Instant>,
}

impl<T> Default for KeptLayers<T> {
    fn default() -> Self {
        Self {
            cache: LayerCache::default(),
            groups: Vec::new(),
            plans: Vec::new(),
            clips: Vec::new(),
            key: Vec::new(),
            used: None,
        }
    }
}

impl<T> KeptLayers<T> {
    /// Decides for every group of filtered layers the frame opens whether it is drawn, drawn and
    /// kept, or composited from the copy an earlier frame kept. `depth` is how deeply layers can
    /// nest and `extent` the size of the frame. `visible` cuts an area to the pixels of the frame
    /// it covers and `generation` tells apart textures that had the same id.
    pub fn plan(
        &mut self,
        scene: &Scene,
        batches: &[PrimitiveBatch],
        depth: usize,
        extent: Size<ScaledPixels>,
        now: Instant,
        visible: impl Fn(Bounds<ScaledPixels>) -> Result<Option<[u32; 4]>>,
        generation: impl Fn(AtlasTextureId) -> Option<u64>,
    ) -> Result<()> {
        self.plans.clear();
        self.groups.clear();
        self.clips.clear();
        self.cache.begin();
        if scene.effects.is_empty() {
            return Ok(());
        }
        self.used = Some(now);
        layer_clips::find(scene, &mut self.clips);
        plan_groups(scene, batches, depth, extent, &mut self.groups);
        // The copies together hold at most a frame's worth of pixels.
        let budget = extent.width.0 as u64 * extent.height.0 as u64;
        let mut textures = Default::default();
        for group in &self.groups {
            let (Some(first), Some(last)) = (group.first(), group.last()) else {
                self.plans.push(Plan::Draw);
                continue;
            };
            let layer = scene.effects[*last];
            let blurred = layer.blur_bounds(group_clip(&self.clips, group));
            // Merged layers share the reach of the first, which decides how far the blur reads.
            let reach = scene.effects[*first].blur_reach(extent);
            let Some(region) = visible(blurred.dilate(ScaledPixels(2.)))? else {
                self.plans.push(Plan::Draw);
                continue;
            };
            let step = rise_step(layer, blurred, reach).filter(|_| rises(scene, group));
            // The key holds vertical places from the step at or above the region, so two frames
            // share a key only when the group moved by whole steps.
            let rise = step.map_or(0., |step| (region[1] - region[1] % step) as f32);
            let keyed = write_key(scene, group, blurred, rise, &mut textures, &mut self.key)
                && textures.iter().all(|id| {
                    generation(*id)
                        .map(|generation| push(&mut self.key, &generation))
                        .is_some()
                });
            if !keyed {
                self.plans.push(Plan::Draw);
                continue;
            }
            push(&mut self.key, &u32::from(step.is_some()));
            push(&mut self.key, &[reach.left().0, reach.right().0]);
            if step.is_none() {
                push(&mut self.key, &[reach.top().0, reach.bottom().0]);
            }
            let plan = self.cache.plan(
                self.plans.len(),
                &self.key,
                region,
                step.is_some(),
                step.is_some_and(|step| step > 1),
                budget,
            );
            self.plans.push(plan);
        }
        Ok(())
    }

    /// The part of the frame the layer `index` of the scene has anything to show in.
    pub fn clip(&self, index: usize) -> Bounds<ScaledPixels> {
        self.clips.get(index).copied().unwrap_or_default()
    }

    /// The layers of the `group`th group the frame opens, by their index in the scene.
    pub fn group(&self, group: usize) -> &[usize] {
        self.groups.get(group).map_or(&[], |group| group.as_slice())
    }

    /// Whether the frame composites the `group`th group it opens from a copy.
    pub fn reuses(&self, group: usize) -> bool {
        matches!(self.plans.get(group), Some(Plan::Reuse { .. }))
    }

    /// What was kept for the `group`th group, where it stands in this frame. `None` unless the frame
    /// planned to composite the group from it.
    pub fn kept(&self, group: usize) -> Option<KeptLayer<'_, T>> {
        let Some(Plan::Reuse { hash, origin }) = self.plans.get(group) else {
            return None;
        };
        let (texture, [width, height]) = self.cache.entry(*hash)?;
        let [left, top] = *origin;
        Some(KeptLayer {
            texture,
            region: [left, top, width, height],
        })
    }

    /// Keeps the result of the `group`th group, if the frame planned to. `copy` gets the pixels of the
    /// frame its composite reads, as left, top, width and height, and returns a copy of them.
    pub fn record(&mut self, group: usize, copy: impl FnOnce([u32; 4]) -> Result<T>) -> Result<()> {
        let Some(plan) = self.plans.get_mut(group) else {
            return Ok(());
        };
        let Plan::Record { hash, key, region } = std::mem::replace(plan, Plan::Draw) else {
            return Ok(());
        };
        self.cache.insert(hash, key, copy(region)?, region);
        Ok(())
    }

    /// Ends a frame, dropping the copies it did not use.
    pub fn finish(&mut self) {
        self.cache.finish();
    }

    /// Frees every copy once no frame has held a layer within `rest` of `now`.
    pub fn release_idle(&mut self, now: Instant, rest: Duration) {
        if self
            .used
            .is_some_and(|used| now.duration_since(used) >= rest)
        {
            self.cache.clear();
            self.used = None;
        }
    }
}

/// The steps, in device pixels, by which a layer's blurred result follows its contents when they
/// move up or down, or `None` when it does not. A gaussian follows every whole pixel and a pyramid
/// whole texels of its deepest level, since its passes halve on a grid fixed to the frame, as long
/// as no pass reads as far up or down as the edges of its reach, where reads are clamped.
fn rise_step(
    layer: LayerEffect,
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
