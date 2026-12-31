//! Keeps the blur each run of backdrops samples while nothing under it changes, so a frame whose
//! frosted surfaces stand over still content draws from that blur instead of blurring again.

use super::{
    Backend, RunBlur, Texels,
    backdrop_key::{Earlier, Scratch, write_key},
    keys::{KeyWriter, hash},
};
use crate::{Backdrop, Bounds, PrimitiveBatch, ScaledPixels, Scene};
use std::{
    ops::Range,
    time::{Duration, Instant},
};

/// A run whose key changed this many times in a row is keyed only every `RESAMPLE` frames, which
/// spares a frame that scrolls what lies under it from building a key it cannot use.
const SETTLING: u32 = 2;
const RESAMPLE: u32 = 8;

/// What a frame does with one run of backdrops.
#[derive(Clone, Copy, PartialEq)]
enum Plan {
    /// Nothing of the run is on screen.
    Hidden,
    /// Blurs what lies under the run as usual.
    Draw,
    /// Blurs as usual, then keeps the part of the result the run samples.
    Record,
    /// Samples the blur an earlier frame kept of the same content.
    Reuse,
}

/// What the frame being drawn does with the run at the same place among its runs.
struct Planned {
    /// The first backdrop of the run in the scene.
    first: usize,
    plan: Plan,
    /// The texels the run samples of the blur level it draws from.
    region: Texels,
}

/// What is known of a run from the frames before, by its place among the runs of a frame.
struct Run<T> {
    /// What the run was keyed with the last time it was.
    key: Vec<u8>,
    hash: u64,
    /// How many times in a row its key changed.
    changes: u32,
    kept: Option<Kept<T>>,
}

/// The blur one run sampled, cut out of the frame.
struct Kept<T> {
    texture: T,
    /// Everything the blur follows from, which says as well what part of it the copy holds.
    key: Vec<u8>,
    size: (u32, u32),
    used: Instant,
}

/// A kept blur as a run draws from it.
pub struct KeptBlur<T> {
    /// The copy, as large as `region`.
    pub texture: T,
    /// The texels the copy holds of the blur level the run samples.
    pub region: Texels,
}

/// What a renderer does when it comes to a run of backdrops.
pub enum RunTurn<T> {
    /// Draws nothing, since nothing of the run is on screen.
    Skip,
    /// Draws the run from a kept blur.
    Reuse(KeptBlur<T>),
    /// Blurs what lies under the run.
    Blur,
}

/// The blur of a run a frame has to keep, handed back with its copy to [`KeptBackdrops::keep`].
pub struct BackdropRecord<T> {
    run: usize,
    /// The texels to copy of the blur level the run samples.
    pub region: Texels,
    /// A texture of that size from an earlier frame that nothing needs any more.
    pub spare: Option<T>,
}

/// The kept blurs of a window, each copied into a texture `T`, and what the frame being drawn does
/// with each run of backdrops. [`Self::clear`] it when the frame changes size or fails.
pub struct KeptBackdrops<T> {
    runs: Vec<Run<T>>,
    planned: Vec<Planned>,
    /// Counts frames, to key runs that keep changing only now and then.
    frame: u32,
    earlier: Earlier,
    key: KeyWriter,
    scratch: Scratch,
}

impl<T> Default for KeptBackdrops<T> {
    fn default() -> Self {
        Self {
            runs: Vec::new(),
            planned: Vec::new(),
            frame: 0,
            earlier: Vec::new(),
            key: KeyWriter::default(),
            scratch: Scratch::default(),
        }
    }
}

impl<T> KeptBackdrops<T> {
    /// Decides for every run of backdrops in the `batches` of a frame whether it blurs what lies
    /// under it, blurs it and keeps the result, or uses the blur an earlier frame kept of the same
    /// content. The frame has `frame_size` pixels. A renderer that draws no filters hands in no
    /// batches.
    pub fn plan(
        &mut self,
        scene: &Scene,
        batches: &[PrimitiveBatch],
        backend: &impl Backend,
        frame_size: (u32, u32),
    ) {
        self.planned.clear();
        self.earlier.clear();
        self.frame = self.frame.wrapping_add(1);
        for batch in batches {
            let PrimitiveBatch::Backdrops(range) = batch else {
                continue;
            };
            let planned = self.plan_run(scene, range.clone(), backend, frame_size);
            // What a run draws follows from its key. One that draws nothing changes nothing, and
            // of one without a key nothing is known.
            let hash = match planned.plan {
                Plan::Hidden => Some(0),
                Plan::Draw if self.runs[self.planned.len()].key.is_empty() => None,
                Plan::Draw | Plan::Record | Plan::Reuse => Some(self.runs[self.planned.len()].hash),
            };
            self.earlier
                .push((scene.backdrops[range.start].order, hash));
            self.planned.push(planned);
        }
    }

    fn plan_run(
        &mut self,
        scene: &Scene,
        range: Range<usize>,
        backend: &impl Backend,
        frame_size: (u32, u32),
    ) -> Planned {
        let first = range.start;
        let index = self.planned.len();
        if self.runs.len() <= index {
            self.runs.push(Run {
                key: Vec::new(),
                hash: 0,
                changes: 0,
                kept: None,
            });
        }
        let area = blurred_area(&scene.backdrops[range])
            .filter(|(area, _)| !Texels::covering(*area, frame_size, 0).is_empty());
        let Some((area, sigma)) = area else {
            return Planned {
                first,
                plan: Plan::Hidden,
                region: Texels::default(),
            };
        };
        let RunBlur {
            level,
            sampled,
            read,
            kind,
        } = backend.run_blur(sigma);
        let region = Texels::covering(area.dilate(sampled), frame_size, level);
        let planned = |plan| Planned {
            first,
            plan,
            region,
        };
        let run = &mut self.runs[index];
        let due = run.changes < SETTLING || self.frame.is_multiple_of(RESAMPLE);
        let keyed =
            due && write_key(
                scene,
                scene.backdrops[first].order,
                area.dilate(read + ScaledPixels(2.)),
                &self.earlier,
                &mut self.scratch,
                &mut self.key,
            ) && self.key.generations(|id| backend.generation(id));
        if !keyed {
            run.key.clear();
            run.changes = run.changes.saturating_add(1);
            return planned(Plan::Draw);
        }
        self.key.float(sigma);
        self.key.push(&kind);
        self.key.push(&(level as u32));
        for side in [region.left, region.top, region.width, region.height] {
            self.key.push(&side);
        }

        let key = self.key.as_bytes();
        let held = run.key == key;
        if held {
            run.changes = 0;
        } else {
            run.key.clear();
            run.key.extend_from_slice(key);
            run.hash = hash(key);
            run.changes = run.changes.saturating_add(1);
        }
        let kept = run.kept.as_ref().is_some_and(|kept| kept.key == key);
        // A run is copied only once its key held since it was last keyed, so backdrops over moving
        // content cost no copies.
        planned(match (kept, held && !region.is_empty()) {
            (true, _) => Plan::Reuse,
            (false, true) => Plan::Record,
            (false, false) => Plan::Draw,
        })
    }

    /// What to do for the run starting at the backdrop `first`. A kept blur counts as used at
    /// `now`.
    pub fn turn(&mut self, first: usize, now: Instant) -> RunTurn<T>
    where
        T: Clone,
    {
        let Some(index) = self.index(first) else {
            return RunTurn::Skip;
        };
        let Planned { plan, region, .. } = self.planned[index];
        match (plan, self.runs[index].kept.as_mut()) {
            (Plan::Hidden, _) => RunTurn::Skip,
            (Plan::Reuse, Some(kept)) => {
                kept.used = now;
                RunTurn::Reuse(KeptBlur {
                    texture: kept.texture.clone(),
                    region,
                })
            }
            (Plan::Draw | Plan::Record | Plan::Reuse, _) => RunTurn::Blur,
        }
    }

    /// Whether any run of the frame has to blur what lies under it.
    pub fn blurs(&self) -> bool {
        self.planned
            .iter()
            .any(|planned| matches!(planned.plan, Plan::Draw | Plan::Record))
    }

    /// Which part of the blur of the run starting at the backdrop `first` the frame has to copy and
    /// hand to [`Self::keep`], if any. Whatever was kept for the run before is gone with this.
    pub fn record(&mut self, first: usize) -> Option<BackdropRecord<T>> {
        let run = self.index(first)?;
        let Planned { plan, region, .. } = self.planned[run];
        if plan != Plan::Record {
            return None;
        }
        let kept = self.runs[run].kept.take();
        Some(BackdropRecord {
            run,
            region,
            spare: kept
                .filter(|kept| kept.size == (region.width, region.height))
                .map(|kept| kept.texture),
        })
    }

    /// Keeps `texture` as the copy `record` asked for, used at `now`.
    pub fn keep(&mut self, record: BackdropRecord<T>, texture: T, now: Instant) {
        let run = &mut self.runs[record.run];
        run.kept = Some(Kept {
            texture,
            key: run.key.clone(),
            size: (record.region.width, record.region.height),
            used: now,
        });
    }

    /// Drops every copy, as when the frame changes size or was never drawn.
    pub fn clear(&mut self) {
        self.runs.clear();
        self.planned.clear();
    }

    /// Frees the copies no frame has used within `rest` of `now`.
    pub fn release_idle(&mut self, now: Instant, rest: Duration) {
        for run in &mut self.runs {
            run.kept
                .take_if(|kept| now.duration_since(kept.used) >= rest);
        }
    }

    fn index(&self, first: usize) -> Option<usize> {
        self.planned
            .iter()
            .position(|planned| planned.first == first)
    }

    /// How many runs of the frame draw from a kept blur.
    #[cfg(any(test, feature = "test-support"))]
    pub fn reused(&self) -> usize {
        self.planned
            .iter()
            .filter(|planned| planned.plan == Plan::Reuse)
            .count()
    }
}

/// The area a run of backdrops is drawn in and the widest blur it asks for. `None` for a run whose
/// masks leave nothing of it.
pub fn blurred_area(backdrops: &[Backdrop]) -> Option<(Bounds<ScaledPixels>, f32)> {
    let sigma = backdrops
        .iter()
        .fold(0., |widest: f32, backdrop| widest.max(backdrop.blur));
    let area = backdrops
        .iter()
        .map(|backdrop| backdrop.bounds.intersect(&backdrop.content_mask.bounds))
        .filter(|area| !area.is_empty())
        .reduce(|all, area| all.union(&area))?;
    Some((area, sigma))
}
