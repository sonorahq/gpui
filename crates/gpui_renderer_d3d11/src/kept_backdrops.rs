//! Keeps the blur each run of backdrops samples while nothing under it changes, so a frame whose
//! frosted surfaces stand over still content copies that blur back instead of blurring again.

use anyhow::{Context as _, Result};
use gpui::frame_cache::{
    backdrops::{BackdropCache, KeyScratch, Plan, write_key},
    push,
    stacks::{Shown, ShownRuns, Stack, texel},
};
use gpui::{AtlasTextureId, BlurPasses, Bounds, DrawOrder, PrimitiveBatch, ScaledPixels, Scene};
use smallvec::{SmallVec, smallvec};
use std::time::{Duration, Instant};
use windows::Win32::Graphics::{
    Direct3D11::{D3D11_BOX, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D},
    Dxgi::Common::DXGI_FORMAT,
};

use crate::directx_renderer::create_copy;

/// What the frame being drawn does with one run of backdrops.
struct Planned {
    /// The first backdrop of the run in the scene.
    first: usize,
    plan: Plan,
    /// The blur level the run samples. Level zero is a finished blur at full size, and a run of a
    /// stack samples a deeper one through the B-spline.
    level: usize,
    /// The texels of that level the run samples: left, top, width and height. Nothing for a run
    /// that is not on screen.
    region: [u32; 4],
    /// The backdrops of the run that show when it draws from a kept blur.
    shown: Shown,
}

/// The blur one run sampled, cut out of the frame.
struct Kept {
    texture: ID3D11Texture2D,
    size: [u32; 2],
    used: Instant,
}

/// The kept blurs of a swap chain and what the frame being drawn does with each. Everything here
/// goes when the swap chain changes size, since the blurs belong to one size of the frame.
#[derive(Default)]
pub(crate) struct KeptBackdrops {
    cache: BackdropCache,
    /// The copies by the place of their run in the frame.
    kept: Vec<Option<Kept>>,
    planned: Vec<Planned>,
    /// The runs the frame blurs together, in the order it draws them.
    stacks: Vec<Stack>,
    /// What showed of each stack last, by its place in the frame.
    shown: Vec<ShownRuns>,
    /// Blurs every run on its own, so tests can compare stacked ones.
    #[cfg(test)]
    pub(crate) unstacked: bool,
    key: Vec<u8>,
    scratch: KeyScratch,
}

impl KeptBackdrops {
    /// Decides for every run of backdrops whether it blurs what lies under it, blurs it and keeps
    /// the result, or uses the blur an earlier frame kept of the same content. `visible` cuts an
    /// area to the texels it covers of the frame shrunk by a factor and `generation` tells apart textures that had
    /// the same id.
    pub(crate) fn plan(
        &mut self,
        scene: &Scene,
        batches: &[PrimitiveBatch],
        visible: impl Fn(Bounds<ScaledPixels>, u32) -> Result<Option<[u32; 4]>>,
        generation: impl Fn(AtlasTextureId) -> Option<u64>,
    ) -> Result<()> {
        self.planned.clear();
        self.stacks.clear();
        self.cache.begin();
        if scene.backdrops.is_empty() {
            return Ok(());
        }
        let mut earlier: Vec<(DrawOrder, Option<u64>)> = Vec::new();
        for (index, batch) in batches.iter().enumerate() {
            let PrimitiveBatch::Backdrops(range) = batch else {
                continue;
            };
            let first = range.start;
            let order = scene.backdrops[first].order;
            let run = self.planned.len();
            let area = blurred_area(&scene.backdrops[range.clone()]);
            let on_screen = match area {
                Some((clip, _)) => visible(clip, 1)?,
                None => None,
            };
            let (Some((clip, sigma)), Some(whole)) = (area, on_screen) else {
                // A run with nothing on screen draws nothing, whatever lies under it.
                earlier.push((order, Some(0)));
                self.planned.push(Planned {
                    first,
                    plan: Plan::Draw,
                    level: 0,
                    region: [0; 4],
                    shown: Shown::new(),
                });
                continue;
            };
            let place = |stack: &Stack| stack.runs.iter().position(|run| run == range);
            if self.stacks.last().and_then(place).is_none()
                && let Some(mut stack) = self.stack_at(scene, batches, index)
            {
                let place = self.stacks.len();
                if self.shown.len() <= place {
                    self.shown.push(ShownRuns::default());
                }
                stack.shown = self.shown[place].of(&scene.backdrops, &stack.runs);
                self.stacks.push(stack);
            }
            let stacked = self
                .stacks
                .last()
                .and_then(|stack| Some((stack, place(stack)?)));
            // The run's place in a stack decides its blur along with its own radius.
            let mut stack_key: SmallVec<[(u32, u32); 4]> = SmallVec::new();
            let (level, region, margin, shown) = match stacked {
                Some((stack, place)) => {
                    let blurs = &stack.blur.runs[..=place];
                    stack_key.extend(
                        blurs
                            .iter()
                            .map(|(level, gaussian)| (*level as u32, gaussian.to_bits())),
                    );
                    let level = blurs[place].0;
                    // The B-spline reads two texels past the one a pixel falls in.
                    let sampled = clip.dilate(ScaledPixels(3. * texel(level)));
                    (
                        level,
                        visible(sampled, 1 << level)?.unwrap_or_default(),
                        ScaledPixels(stack.blur.source_margin()),
                        stack.shown[place].clone(),
                    )
                }
                None => (
                    0,
                    whole,
                    BlurPasses::for_sigma(sigma).source_margin(),
                    smallvec![range.clone()],
                ),
            };
            let keyed = self.cache.keys(run)
                && write_key(
                    scene,
                    order,
                    clip.dilate(margin + ScaledPixels(2.)),
                    &earlier,
                    &mut self.scratch,
                    &mut self.key,
                )
                && self.scratch.textures.iter().all(|id| {
                    generation(*id)
                        .map(|generation| push(&mut self.key, &generation))
                        .is_some()
                });
            let plan = match keyed {
                true => {
                    push(&mut self.key, &sigma.to_bits());
                    push(&mut self.key, &(level as u32));
                    push(&mut self.key, &region);
                    for (level, gaussian) in &stack_key {
                        push(&mut self.key, level);
                        push(&mut self.key, gaussian);
                    }
                    let (plan, hash) = self.cache.plan(run, &self.key, level, region);
                    earlier.push((order, Some(hash)));
                    plan
                }
                false => {
                    self.cache.skip(run);
                    earlier.push((order, None));
                    Plan::Draw
                }
            };
            self.planned.push(Planned {
                first,
                plan,
                level,
                region,
                shown,
            });
        }
        Ok(())
    }

    /// The stack of backdrops from the batch at `index` on, see [`Stack::at`].
    fn stack_at(&self, scene: &Scene, batches: &[PrimitiveBatch], index: usize) -> Option<Stack> {
        #[cfg(test)]
        if self.unstacked {
            return None;
        }
        Stack::at(scene, batches, index, blurred_area)
    }

    /// Takes the stack whose bottom run starts at the backdrop `first`, if any of its runs has to
    /// blur. All of them do then, since each starts from the one under it.
    pub(crate) fn take_stack(&mut self, first: usize) -> Option<Stack> {
        let at = self
            .stacks
            .iter()
            .position(|stack| stack.runs[0].start == first)?;
        let settled = self.stacks[at].runs.iter().all(|run| {
            self.run(run.start).is_none_or(|run| {
                let planned = &self.planned[run];
                matches!(planned.plan, Plan::Reuse) || planned.region[2] == 0
            })
        });
        (!settled).then(|| self.stacks.swap_remove(at))
    }

    /// The level the kept blur of the run starting at the backdrop `first` belongs to and the
    /// backdrops that show over it. `None` when the run has to blur.
    pub(crate) fn kept(&self, first: usize) -> Option<(usize, Shown)> {
        let run = self.run(first)?;
        let planned = &self.planned[run];
        let kept = self.kept.get(run).is_some_and(Option::is_some);
        (kept && matches!(planned.plan, Plan::Reuse))
            .then(|| (planned.level, planned.shown.clone()))
    }

    /// Whether any run of the frame has to blur what lies under it.
    pub(crate) fn blurs(&self) -> bool {
        self.planned
            .iter()
            .any(|planned| !matches!(planned.plan, Plan::Reuse) && planned.region[2] > 0)
    }

    /// Copies the blur kept for the run starting at the backdrop `first` back to its place in
    /// `blurred`, the target of the level [`Self::kept`] names.
    pub(crate) fn restore(
        &mut self,
        context: &ID3D11DeviceContext,
        first: usize,
        blurred: &ID3D11Texture2D,
        now: Instant,
    ) {
        let Some(run) = self.run(first) else {
            return;
        };
        let [left, top, ..] = self.planned[run].region;
        let Some(Some(kept)) = self.kept.get_mut(run) else {
            return;
        };
        kept.used = now;
        // SAFETY: Both textures belong to the device of `context` and share a format. The copy
        // was cut out of the same place of a texture of this size.
        unsafe {
            context.CopySubresourceRegion(blurred, 0, left, top, 0, &kept.texture, 0, None);
        }
    }

    /// Keeps the part of `blurred`, the target of the level the run samples, that the run starting
    /// at the backdrop `first` samples, if the frame planned to.
    pub(crate) fn record(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        first: usize,
        blurred: &ID3D11Texture2D,
        format: DXGI_FORMAT,
        now: Instant,
    ) -> Result<()> {
        let Some(run) = self.run(first) else {
            return Ok(());
        };
        let planned = &mut self.planned[run];
        let (level, region) = (planned.level, planned.region);
        let Plan::Record { hash, key } = std::mem::replace(&mut planned.plan, Plan::Draw) else {
            return Ok(());
        };
        let [left, top, width, height] = region;
        if self.kept.len() <= run {
            self.kept.resize_with(run + 1, || None);
        }
        let slot = &mut self.kept[run];
        if slot
            .as_ref()
            .is_none_or(|kept| kept.size != [width, height])
        {
            *slot = Some(Kept {
                texture: create_copy(device, width, height, format)?,
                size: [width, height],
                used: now,
            });
        }
        let kept = slot.as_mut().context("missing kept backdrop")?;
        kept.used = now;
        let part = D3D11_BOX {
            left,
            top,
            front: 0,
            right: left + width,
            bottom: top + height,
            back: 1,
        };
        // SAFETY: Both textures belong to the device of `context` and share a format, the region
        // lies within the level and the copy has its size.
        unsafe {
            context.CopySubresourceRegion(&kept.texture, 0, 0, 0, 0, blurred, 0, Some(&part));
        }
        self.cache.insert(run, hash, key, level, region);
        Ok(())
    }

    /// Ends a frame, forgetting every blur it did not use.
    pub(crate) fn finish(&mut self) {
        self.cache.finish();
    }

    /// Frees the copies no frame has used within `rest` of `now`.
    pub(crate) fn release_idle(&mut self, now: Instant, rest: Duration) {
        for (run, slot) in self.kept.iter_mut().enumerate() {
            if slot
                .as_ref()
                .is_some_and(|kept| now.duration_since(kept.used) >= rest)
            {
                *slot = None;
                self.cache.forget(run);
            }
        }
    }

    fn run(&self, first: usize) -> Option<usize> {
        self.planned
            .iter()
            .position(|planned| planned.first == first)
    }
}

/// The area a run of backdrops is drawn in and the widest blur it asks for.
pub(crate) fn blurred_area(backdrops: &[gpui::Backdrop]) -> Option<(Bounds<ScaledPixels>, f32)> {
    let sigma = backdrops
        .iter()
        .fold(0., |widest: f32, backdrop| widest.max(backdrop.blur));
    let clip = backdrops
        .iter()
        .map(|backdrop| backdrop.bounds.intersect(&backdrop.content_mask.bounds))
        .reduce(|union, bounds| union.union(&bounds))?;
    Some((clip, sigma))
}
