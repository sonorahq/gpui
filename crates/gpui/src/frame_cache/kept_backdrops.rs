//! Keeps the blur each run of backdrops samples while nothing under it changes, so a frame whose
//! frosted surfaces stand over still content draws from that blur instead of blurring again.

use super::{
    Backend, RunBlur, Texels,
    backdrop_key::{Earlier, Scratch, write_key},
    keys::{KeyWriter, hash},
    stacks::{RunLevel, Shown, ShownRuns, Stack},
};
use crate::{Backdrop, Bounds, PrimitiveBatch, ScaledPixels, Scene};
use smallvec::{SmallVec, smallvec};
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
    /// The blur level the run draws from.
    level: usize,
    /// The texels the run samples of that level.
    region: Texels,
    /// The backdrops of the run that show.
    shown: Shown,
    /// Whether the run is drawn along with the stack it lies in, before its own turn.
    drawn: bool,
}

/// How a run blurs, alone or in a stack.
struct Sampled {
    blur: RunBlur,
    /// The backdrops of the run that show.
    shown: Shown,
    /// The levels of the runs of its stack up to its own. Its blur starts from theirs, so they
    /// decide it too.
    under: SmallVec<[RunLevel; 4]>,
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
    /// The blur level the run samples. Zero is a finished blur at full size, and any other is
    /// sampled through the B-spline.
    pub level: usize,
    /// The texels the copy holds of that level.
    pub region: Texels,
    /// The backdrops of the run that show.
    pub shown: Shown,
}

/// What a renderer does when it comes to a run of backdrops.
pub enum RunTurn<T> {
    /// Draws nothing, since nothing of the run is on screen or it was drawn with its stack.
    Skip,
    /// Draws the run from a kept blur.
    Reuse(KeptBlur<T>),
    /// Blurs what lies under the run.
    Blur,
    /// Blurs what lies under the runs of a stack, whose bottom one this is, and draws them all.
    BlurStack(Stack),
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
    /// The runs the frame may blur together, in the order it draws them.
    stacks: Vec<Stack>,
    /// What showed of each stack last, by its place in the frame.
    shown: Vec<ShownRuns>,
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
            stacks: Vec::new(),
            shown: Vec::new(),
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
        self.stacks.clear();
        self.earlier.clear();
        self.frame = self.frame.wrapping_add(1);
        for (index, batch) in batches.iter().enumerate() {
            let PrimitiveBatch::Backdrops(range) = batch else {
                continue;
            };
            let covered = self
                .stacks
                .last()
                .is_some_and(|stack| stack.place(range.start).is_some());
            if !covered && backend.stacks() {
                self.find_stack(scene, batches, index);
            }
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

    /// Adds the stack whose bottom run is the batch at `index`, if there is one.
    fn find_stack(&mut self, scene: &Scene, batches: &[PrimitiveBatch], index: usize) {
        let place = self.stacks.len();
        if self.shown.len() <= place {
            self.shown.push(ShownRuns::default());
        }
        let stack = Stack::at(scene, batches, index, &mut self.shown[place]);
        self.stacks.extend(stack);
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
        let area = blurred_area(&scene.backdrops[range.clone()])
            .filter(|(area, _)| !Texels::covering(*area, frame_size, 0).is_empty());
        let Some((area, sigma)) = area else {
            return Planned {
                first,
                plan: Plan::Hidden,
                level: 0,
                region: Texels::default(),
                shown: Shown::new(),
                drawn: false,
            };
        };
        let Sampled {
            blur:
                RunBlur {
                    level,
                    sampled,
                    read,
                    kind,
                },
            shown,
            under,
        } = self.sampled(range, sigma, backend);
        let region = Texels::covering(area.dilate(sampled), frame_size, level);
        let planned = |plan| Planned {
            first,
            plan,
            level,
            region,
            shown,
            drawn: false,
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
        for run in under {
            self.key.push(&(run.level as u32));
            self.key.float(run.sigma);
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

    /// How the run of backdrops `range` blurs, whose widest blur is `sigma`: as its place in a stack
    /// says, or on its own.
    fn sampled(&self, range: Range<usize>, sigma: f32, backend: &impl Backend) -> Sampled {
        let stacked = self
            .stacks
            .last()
            .and_then(|stack| Some((stack, stack.place(range.start)?)));
        match stacked {
            Some((stack, place)) => Sampled {
                blur: stack.blur.run_blur(place),
                shown: stack.runs[place].shown.clone(),
                under: stack.blur.runs[..=place].iter().copied().collect(),
            },
            None => Sampled {
                blur: backend.run_blur(sigma),
                shown: smallvec![range],
                under: SmallVec::new(),
            },
        }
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
        if self.planned[index].drawn {
            return RunTurn::Skip;
        }
        if let Some(stack) = self.take_stack(first) {
            return RunTurn::BlurStack(stack);
        }
        let planned = &self.planned[index];
        match (planned.plan, self.runs[index].kept.as_mut()) {
            (Plan::Hidden, _) => RunTurn::Skip,
            (Plan::Reuse, Some(kept)) => {
                kept.used = now;
                RunTurn::Reuse(KeptBlur {
                    texture: kept.texture.clone(),
                    level: planned.level,
                    region: planned.region,
                    shown: planned.shown.clone(),
                })
            }
            (Plan::Draw | Plan::Record | Plan::Reuse, _) => RunTurn::Blur,
        }
    }

    /// Takes the stack whose bottom run starts at the backdrop `first` if any of its runs has to
    /// blur. All of them do then, since each starts from the one under it.
    fn take_stack(&mut self, first: usize) -> Option<Stack> {
        let bottom = |stack: &Stack| stack.place(first) == Some(0);
        let at = self.stacks.iter().position(bottom)?;
        let mut runs: SmallVec<[usize; 4]> = SmallVec::new();
        for run in &self.stacks[at].runs {
            runs.extend(self.index(run.range.start));
        }
        let blurs = |run: &usize| matches!(self.planned[*run].plan, Plan::Draw | Plan::Record);
        if !runs.iter().any(blurs) {
            return None;
        }
        for run in runs {
            self.planned[run].drawn = true;
        }
        Some(self.stacks.swap_remove(at))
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
        let Planned { plan, region, .. } = &self.planned[run];
        let region = *region;
        if *plan != Plan::Record {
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
        self.stacks.clear();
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
