//! Finds the runs of backdrops drawn straight over one another and works out one chain of blur levels
//! that serves them all.

use super::{RunBlur, items::SceneItem, kept_backdrops::blurred_area};
use crate::{
    BLUR_LEVELS, Backdrop, Bounds, Corners, DOWN_VARIANCE, GAUSSIAN_REACH, PrimitiveBatch,
    ScaledPixels, Scene,
};
use smallvec::SmallVec;
use std::ops::Range;

/// The blurs of runs of backdrops drawn straight over one another, as the bands that blur ever
/// more towards an edge are. Each run blurs what the runs under it left, so its blur starts from
/// theirs: the frame is halved level by level, and every run samples the level that is as blurred
/// as it and all under it together. One chain of passes serves every run, and the runs are drawn
/// in one pass.
///
/// A level only comes close to the blur a run would get on its own. Where stripes of full contrast
/// meet the sharp edge of a band, a channel is up to 17 of 255 off, which the renderers' tests allow
/// for. A change to how levels are picked that fails them shows.
#[derive(Clone, Debug, PartialEq)]
pub struct StackedBlur {
    /// What each run samples, from the bottom one up. Each samples a deeper level than the one
    /// under it.
    pub runs: SmallVec<[RunLevel; 4]>,
}

/// The blur level one run of a stack samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunLevel {
    /// How many times the frame is halved to that level.
    pub level: usize,
    /// The standard deviation of the gaussian the level still needs, in its texels. Zero runs none.
    pub sigma: f32,
}

impl StackedBlur {
    /// The narrowest gaussian worth its two passes, in texels of the level it blurs.
    const LEAST: f32 = 0.3;
    /// How much more a level may spread than a run asks for and still serve it without a gaussian,
    /// as a share of the variance.
    const SPARE: f32 = 1.2;

    /// The levels for runs of these standard deviations, in scaled pixels, from the bottom one
    /// up. `None` when a run is too narrow for a level or two runs would share one.
    pub fn for_sigmas(sigmas: impl IntoIterator<Item = f32>) -> Option<Self> {
        let mut runs = SmallVec::new();
        // The variance the runs so far add up to, and the one the deepest level holds.
        let (mut wanted, mut held) = (0., 0.);
        let mut deepest = 0;
        for sigma in sigmas {
            wanted += sigma * sigma;
            let sampled = |level: usize| texel(level).powi(2) / 3.;
            let down = |from: usize, to: usize| -> f32 {
                (from..to)
                    .map(|level| DOWN_VARIANCE * texel(level).powi(2))
                    .sum()
            };
            let level = (deepest + 1..=BLUR_LEVELS)
                .take_while(|level| {
                    held + down(deepest, *level) + sampled(*level) <= wanted * Self::SPARE
                })
                .last()?;
            held += down(deepest, level);
            let rest = (wanted - held - sampled(level)).max(0.).sqrt() / texel(level);
            let gaussian = match rest > Self::LEAST {
                true => rest,
                false => 0.,
            };
            held += (gaussian * texel(level)).powi(2);
            deepest = level;
            runs.push(RunLevel {
                level,
                sigma: gaussian,
            });
        }
        (!runs.is_empty()).then_some(Self { runs })
    }

    /// The last level of the chain the blur draws from.
    pub fn deepest(&self) -> usize {
        self.runs.last().map_or(0, |run| run.level)
    }

    /// The gaussian that `level` still needs, or zero.
    pub fn gaussian(&self, level: usize) -> f32 {
        self.runs
            .iter()
            .find(|run| run.level == level)
            .map_or(0., |run| run.sigma)
    }

    /// How far the gaussian of `level` reads, in scaled pixels.
    pub fn spread(&self, level: usize) -> f32 {
        match self.gaussian(level) {
            sigma if sigma > 0. => ((sigma * GAUSSIAN_REACH).ceil() + 1.) * texel(level),
            _ => 0.,
        }
    }

    /// How far around the clip `level` has to be right once it is done, for the B-spline that
    /// samples it and for the levels made from it.
    pub fn done_margin(&self, level: usize) -> f32 {
        let deeper = match level < self.deepest() {
            // a pass down reads two texels past the corner it writes
            true => self.down_margin(level + 1) + texel(level + 1),
            false => 0.,
        };
        deeper.max(3. * texel(level))
    }

    /// How far around the clip the pass down into `level` has to write.
    pub fn down_margin(&self, level: usize) -> f32 {
        self.done_margin(level) + 2. * self.spread(level)
    }

    /// How far around the clip the source has to hold what lies under it.
    pub fn source_margin(&self) -> f32 {
        self.down_margin(1) + texel(1)
    }

    /// How the run at `place` blurs, as far as keeping its blur goes.
    pub(super) fn run_blur(&self, place: usize) -> RunBlur {
        let level = self.runs[place].level;
        RunBlur {
            level,
            // The B-spline reads two texels past the one a pixel falls in.
            sampled: ScaledPixels(3. * texel(level)),
            read: ScaledPixels(self.source_margin()),
            kind: 0,
        }
    }
}

/// The ranges of a run's backdrops that no run over it in its stack replaces.
pub type Shown = SmallVec<[Range<usize>; 2]>;

/// Runs of backdrops the frame blurs together.
pub struct Stack {
    /// The runs, from the bottom one up.
    pub runs: SmallVec<[StackedRun; 4]>,
    /// The blur that serves them all, with a level for each.
    pub blur: StackedBlur,
    /// The bounds of the bottom run, which hold those of every run over it.
    pub clip: Bounds<ScaledPixels>,
}

/// One run of a [`Stack`].
pub struct StackedRun {
    /// The run's backdrops in the scene.
    pub range: Range<usize>,
    /// Those of them that show.
    pub shown: Shown,
}

impl Stack {
    /// The place in the stack of the run starting at the backdrop `first`.
    pub(super) fn place(&self, first: usize) -> Option<usize> {
        self.runs.iter().position(|run| run.range.start == first)
    }

    /// The runs of backdrops from the batch at `index` on that a [`StackedBlur`] can blur
    /// together: those drawn after one another, each within the bounds of the one under it, with at
    /// most a few things between them that lie beside the runs over them, as a scrollbar's thumb does.
    /// `known` is what showed of the stack at the same place the frame before. `None` for a run
    /// nothing is stacked on.
    pub(super) fn at(
        scene: &Scene,
        batches: &[PrimitiveBatch],
        index: usize,
        known: &mut ShownRuns,
    ) -> Option<Self> {
        let layer = |batch: &PrimitiveBatch| scene.filtered(scene.batch_order(batch));
        let first = layer(batches.get(index)?);
        let mut runs: SmallVec<[Range<usize>; 4]> = SmallVec::new();
        let mut sigmas: SmallVec<[f32; 4]> = SmallVec::new();
        let mut clips: SmallVec<[Bounds<ScaledPixels>; 4]> = SmallVec::new();
        // What is drawn between two runs and will be drawn after them instead.
        let mut between: SmallVec<[Bounds<ScaledPixels>; 4]> = SmallVec::new();
        for batch in &batches[index..] {
            let PrimitiveBatch::Backdrops(range) = batch else {
                match small_batch(scene, batch) {
                    Some(items) if layer(batch) == first => between.extend(items),
                    _ => break,
                }
                continue;
            };
            let (clip, sigma) = blurred_area(&scene.backdrops[range.clone()])?;
            let within = clips
                .last()
                .is_none_or(|under| under.intersect(&clip) == clip);
            let clear = between.iter().all(|item| !item.intersects(&clip));
            if !within || !clear || layer(batch) != first {
                break;
            }
            runs.push(range.clone());
            sigmas.push(sigma);
            clips.push(clip);
        }
        if runs.len() < 2 {
            return None;
        }
        let blur = StackedBlur::for_sigmas(sigmas)?;
        let shown = known.of(&scene.backdrops, &runs);
        Some(Self {
            runs: runs
                .into_iter()
                .zip(shown)
                .map(|(range, shown)| StackedRun { range, shown })
                .collect(),
            blur,
            clip: clips[0],
        })
    }
}

/// What [`shown_runs`] last found for one stack, kept because a band's strips stand still while
/// what lies under them scrolls.
#[derive(Default)]
pub(super) struct ShownRuns {
    runs: SmallVec<[Range<usize>; 4]>,
    /// The backdrops of the runs, from the first run's start to the last one's end.
    backdrops: Vec<Backdrop>,
    shown: SmallVec<[Shown; 4]>,
}

impl ShownRuns {
    /// The backdrops of each of `runs` that show, worked out again only when the runs changed.
    fn of(&mut self, backdrops: &[Backdrop], runs: &[Range<usize>]) -> SmallVec<[Shown; 4]> {
        let (Some(first), Some(last)) = (runs.first(), runs.last()) else {
            return SmallVec::new();
        };
        let held = &backdrops[first.start..last.end];
        let same = |(a, b): (&Backdrop, &Backdrop)| {
            a.bounds == b.bounds
                && a.content_mask.bounds == b.content_mask.bounds
                && a.corner_radii == b.corner_radii
                && a.opacity == b.opacity
        };
        if self.runs[..] != *runs
            || self.backdrops.len() != held.len()
            || !self.backdrops.iter().zip(held).all(same)
        {
            self.runs = runs.iter().cloned().collect();
            self.backdrops.clear();
            self.backdrops.extend_from_slice(held);
            self.shown = shown_runs(backdrops, runs);
        }
        self.shown.clone()
    }
}

/// The backdrops of each run of a stack that show. A backdrop at full opacity replaces what is
/// under it, so those of the runs below that lie within the whole ones of a run above are left out.
fn shown_runs(backdrops: &[Backdrop], runs: &[Range<usize>]) -> SmallVec<[Shown; 4]> {
    // What each of the runs over the one in hand replaces entirely.
    let mut replaced: SmallVec<[Bounds<ScaledPixels>; 4]> = SmallVec::new();
    let mut shown: SmallVec<[Shown; 4]> = SmallVec::new();
    for run in runs.iter().rev() {
        let mut ranges = Shown::new();
        let mut whole: Option<Bounds<ScaledPixels>> = None;
        for index in run.clone() {
            let item = &backdrops[index];
            let area = item.drawn();
            if replaced.iter().all(|over| over.intersect(&area) != area) {
                match ranges.last_mut() {
                    Some(last) if last.end == index => last.end += 1,
                    _ => ranges.push(index..index + 1),
                }
            }
            let square = item.corner_radii == Corners::default();
            if item.opacity < 1. || !square || !on_grid(area) {
                continue;
            }
            // Strips laid edge to edge make up one area.
            whole = match whole {
                Some(held) if beside(held, area) => Some(held.union(&area)),
                Some(held) if held.size.height >= area.size.height => Some(held),
                _ => Some(area),
            };
        }
        replaced.extend(whole);
        shown.push(ranges);
    }
    shown.reverse();
    shown
}

/// Whether two areas are as wide as each other and share an edge, one above the other.
fn beside(a: Bounds<ScaledPixels>, b: Bounds<ScaledPixels>) -> bool {
    a.left() == b.left()
        && a.right() == b.right()
        && (a.bottom() == b.top() || b.bottom() == a.top())
}

/// Whether every edge of an area lies between two pixels, so it covers no pixel in part.
fn on_grid(area: Bounds<ScaledPixels>) -> bool {
    let edges = [area.left(), area.top(), area.right(), area.bottom()];
    edges.iter().all(|edge| edge.0.fract() == 0.)
}

/// The bounds of what a batch of a few quads or sprites draws, or `None` for any other batch.
fn small_batch(
    scene: &Scene,
    batch: &PrimitiveBatch,
) -> Option<SmallVec<[Bounds<ScaledPixels>; 4]>> {
    /// `None` as well when one is turned or scaled, which reaches past its bounds.
    fn few<T: SceneItem>(items: &[T]) -> Option<SmallVec<[Bounds<ScaledPixels>; 4]>> {
        const MOST: usize = 16;
        let plain = items.len() <= MOST && !items.iter().any(T::turned);
        plain.then(|| items.iter().map(T::drawn).collect())
    }
    match batch {
        PrimitiveBatch::Quads(range) => few(&scene.quads[range.clone()]),
        PrimitiveBatch::PolychromeSprites { range, .. } => {
            few(&scene.polychrome_sprites[range.clone()])
        }
        PrimitiveBatch::MonochromeSprites { range, .. } => {
            few(&scene.monochrome_sprites[range.clone()])
        }
        PrimitiveBatch::SubpixelSprites { range, .. } => {
            few(&scene.subpixel_sprites[range.clone()])
        }
        PrimitiveBatch::Shadows(_)
        | PrimitiveBatch::Shaders { .. }
        | PrimitiveBatch::Paths(_)
        | PrimitiveBatch::Underlines(_)
        | PrimitiveBatch::Backdrops(_)
        | PrimitiveBatch::Surfaces(_)
        | PrimitiveBatch::NativeViews(_) => None,
    }
}

/// The side of a texel of a blur level, in pixels of the frame.
pub fn texel(level: usize) -> f32 {
    (1u32 << level) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ContentMask, point, size};

    /// Every run of a stack samples a deeper level than the one under it, and the levels under a
    /// band that doubles its blur from run to run need no gaussian of their own.
    #[test]
    fn stacked_blurs_sample_ever_deeper_levels() {
        let doubling = StackedBlur::for_sigmas([3.125, 6.25, 12.5, 25.]).unwrap();
        let plain = |level| RunLevel { level, sigma: 0. };
        assert_eq!(doubling.runs[..], [2, 3, 4, 5].map(plain));
        let veil = StackedBlur::for_sigmas([5., 15.]).unwrap();
        assert!(veil.runs[0].level < veil.runs[1].level);
        assert_eq!(StackedBlur::for_sigmas([0.5, 1.25]), None);
        assert_eq!(StackedBlur::for_sigmas([12., 1.]), None);
    }

    /// A run is left out where a run over it is whole, but not under rounded corners or an edge
    /// off the grid, which let it through.
    #[test]
    fn runs_show_only_beside_the_whole_ones_over_them() {
        let strip = |index: usize, opacity: f32| {
            let bounds = Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(10. * index as f32)),
                size: size(ScaledPixels(100.), ScaledPixels(10.)),
            };
            Backdrop {
                opacity,
                bounds,
                content_mask: ContentMask { bounds },
                ..Default::default()
            }
        };
        let light = [1., 1., 1., 0.5].into_iter().enumerate();
        let full = [1., 1., 0.5].into_iter().enumerate();
        let mut backdrops: Vec<_> = light
            .chain(full)
            .map(|(index, opacity)| strip(index, opacity))
            .collect();
        let shown = |backdrops: &[Backdrop]| {
            let mut runs = shown_runs(backdrops, &[0..4, 4..7]);
            assert_eq!(runs.pop().unwrap()[..], [4..7]);
            runs.pop().unwrap().to_vec()
        };
        assert_eq!(shown(&backdrops), [2..4]);
        backdrops[4].corner_radii = Corners::all(ScaledPixels(4.));
        assert_eq!(shown(&backdrops), [0..1, 2..4]);
        backdrops[4].corner_radii = Corners::default();
        backdrops[5].bounds.size.height = ScaledPixels(9.5);
        assert_eq!(shown(&backdrops), [1..4]);
    }
}
