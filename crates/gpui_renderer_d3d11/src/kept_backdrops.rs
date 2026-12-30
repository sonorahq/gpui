//! Keeps the blur each run of backdrops samples while nothing under it changes, so a frame whose
//! frosted surfaces stand over still content copies that blur back instead of blurring again.

use anyhow::{Context as _, Result};
use gpui::frame_cache::{
    backdrops::{BackdropCache, KeyScratch, Plan, write_key},
    push,
};
use gpui::{AtlasTextureId, BlurPasses, Bounds, DrawOrder, PrimitiveBatch, ScaledPixels, Scene};
use std::time::{Duration, Instant};
use windows::Win32::Graphics::{
    Direct3D11::{
        D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
        ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
    },
    Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC},
};

/// What the frame being drawn does with one run of backdrops.
struct Planned {
    /// The first backdrop of the run in the scene.
    first: usize,
    plan: Plan,
    /// The part of the frame the run samples: left, top, width and height.
    region: [u32; 4],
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
    key: Vec<u8>,
    scratch: KeyScratch,
}

impl KeptBackdrops {
    /// Decides for every run of backdrops whether it blurs what lies under it, blurs it and keeps
    /// the result, or uses the blur an earlier frame kept of the same content. `visible` cuts an
    /// area to the pixels of the frame it covers and `generation` tells apart textures that had
    /// the same id.
    pub(crate) fn plan(
        &mut self,
        scene: &Scene,
        visible: impl Fn(Bounds<ScaledPixels>) -> Result<Option<[u32; 4]>>,
        generation: impl Fn(AtlasTextureId) -> Option<u64>,
    ) -> Result<()> {
        self.planned.clear();
        self.cache.begin();
        if scene.backdrops.is_empty() {
            return Ok(());
        }
        let mut earlier: Vec<(DrawOrder, Option<u64>)> = Vec::new();
        for batch in scene.batches() {
            let PrimitiveBatch::Backdrops(range) = batch else {
                continue;
            };
            let first = range.start;
            let order = scene.backdrops[first].order;
            let run = self.planned.len();
            let area = blurred_area(&scene.backdrops[range]);
            let region = match area {
                Some((clip, _)) => visible(clip)?,
                None => None,
            };
            let (Some((clip, sigma)), Some(region)) = (area, region) else {
                // A run with nothing on screen draws nothing, whatever lies under it.
                earlier.push((order, Some(0)));
                self.planned.push(Planned {
                    first,
                    plan: Plan::Draw,
                    region: [0; 4],
                });
                continue;
            };
            let margin = BlurPasses::for_sigma(sigma).source_margin();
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
                    push(&mut self.key, &region);
                    let (plan, hash) = self.cache.plan(run, &self.key, 0, region);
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
                region,
            });
        }
        Ok(())
    }

    /// Whether any run of the frame has to blur what lies under it.
    pub(crate) fn blurs(&self) -> bool {
        self.planned
            .iter()
            .any(|planned| !matches!(planned.plan, Plan::Reuse) && planned.region[2] > 0)
    }

    /// Copies the blur kept for the run starting at the backdrop `first` back to its place in
    /// `blurred`. Returns false when the run has none and has to be blurred.
    pub(crate) fn restore(
        &mut self,
        context: &ID3D11DeviceContext,
        first: usize,
        blurred: &ID3D11Texture2D,
        now: Instant,
    ) -> bool {
        let Some(run) = self.run(first) else {
            return false;
        };
        let Planned {
            plan: Plan::Reuse,
            region: [left, top, ..],
            ..
        } = self.planned[run]
        else {
            return false;
        };
        let Some(Some(kept)) = self.kept.get_mut(run) else {
            return false;
        };
        kept.used = now;
        // SAFETY: Both textures belong to the device of `context` and share a format. The copy
        // was cut out of the same place of a texture of this size.
        unsafe {
            context.CopySubresourceRegion(blurred, 0, left, top, 0, &kept.texture, 0, None);
        }
        true
    }

    /// Keeps the part of `blurred` that the run starting at the backdrop `first` samples, if the
    /// frame planned to.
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
        let region = planned.region;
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
        // lies within the frame and the copy has its size.
        unsafe {
            context.CopySubresourceRegion(&kept.texture, 0, 0, 0, 0, blurred, 0, Some(&part));
        }
        self.cache.insert(run, hash, key, 0, region);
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

fn create_copy(
    device: &ID3D11Device,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
) -> Result<ID3D11Texture2D> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let mut texture = None;
    // SAFETY: The description is valid and the texture is written to a live local.
    unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture)) }
        .context("Creating a kept backdrop")?;
    texture.context("missing kept backdrop")
}
