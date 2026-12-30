//! Finds the runs of backdrops drawn straight over one another and works out one chain of blur levels
//! that serves them all.

use super::unit;
use gpui::{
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
#[derive(Clone, Debug, PartialEq)]
pub struct StackedBlur {
    /// The level each run samples and the standard deviation of the gaussian that level still
    /// needs, in its texels. Zero runs no gaussian. Every run samples a deeper level than the
    /// one under it.
    pub runs: SmallVec<[(usize, f32); 4]>,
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
            runs.push((level, gaussian));
        }
        (!runs.is_empty()).then_some(Self { runs })
    }

    /// The last level of the chain the blur draws from.
    pub fn deepest(&self) -> usize {
        self.runs.last().map_or(0, |(level, _)| *level)
    }

    /// The gaussian that `level` still needs, or zero.
    pub fn gaussian(&self, level: usize) -> f32 {
        self.runs
            .iter()
            .find(|(at, _)| *at == level)
            .map_or(0., |(_, gaussian)| *gaussian)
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
}

/// The ranges of a run's backdrops that no run over it in its stack replaces.
pub type Shown = SmallVec<[Range<usize>; 2]>;

/// Runs of backdrops the frame blurs together.
pub struct Stack {
    /// The ranges of the runs' backdrops in the scene, from the bottom one up.
    pub runs: SmallVec<[Range<usize>; 4]>,
    /// The batches of the runs, by their index in the frame.
    pub batches: SmallVec<[usize; 4]>,
    /// The backdrops of each run that show, without those a run over it replaces. Empty until the
    /// frame's plan fills it in from [`ShownRuns`].
    pub shown: SmallVec<[Shown; 4]>,
    pub blur: StackedBlur,
    /// The bounds of the bottom run, which hold those of every run over it.
    pub clip: Bounds<ScaledPixels>,
}

impl Stack {
    /// The runs of backdrops from the batch at `index` on that a [`StackedBlur`] can blur
    /// together: those drawn after one another, each within the bounds of the one under it, with at
    /// most a few things between them that lie beside the runs over them, as a scrollbar's thumb does.
    /// `area` answers the bounds a run covers and its widest blur. `None` for a run nothing is
    /// stacked on.
    pub fn at(
        scene: &Scene,
        batches: &[PrimitiveBatch],
        index: usize,
        area: impl Fn(&[Backdrop]) -> Option<(Bounds<ScaledPixels>, f32)>,
    ) -> Option<Self> {
        let layer = |batch: &PrimitiveBatch| scene.filtered(scene.batch_order(batch));
        let first = layer(batches.get(index)?);
        let mut runs = SmallVec::new();
        let mut places = SmallVec::new();
        let mut sigmas: SmallVec<[f32; 4]> = SmallVec::new();
        let mut clips: SmallVec<[Bounds<ScaledPixels>; 4]> = SmallVec::new();
        // What is drawn between two runs and will be drawn after them instead.
        let mut between: SmallVec<[Bounds<ScaledPixels>; 4]> = SmallVec::new();
        for (place, batch) in batches.iter().enumerate().skip(index) {
            let PrimitiveBatch::Backdrops(range) = batch else {
                match small_batch(scene, batch) {
                    Some(items) if layer(batch) == first => between.extend(items),
                    _ => break,
                }
                continue;
            };
            let (clip, sigma) = area(&scene.backdrops[range.clone()])?;
            let within = clips
                .last()
                .is_none_or(|under| under.intersect(&clip) == clip);
            let clear = between.iter().all(|item| !item.intersects(&clip));
            if !within || !clear || layer(batch) != first {
                break;
            }
            runs.push(range.clone());
            places.push(place);
            sigmas.push(sigma);
            clips.push(clip);
        }
        if runs.len() < 2 {
            return None;
        }
        Some(Self {
            shown: SmallVec::new(),
            runs,
            batches: places,
            blur: StackedBlur::for_sigmas(sigmas)?,
            clip: clips[0],
        })
    }
}

/// What [`shown_runs`] last found for one stack, kept because a band's strips stand still while
/// what lies under them scrolls.
#[derive(Default)]
pub struct ShownRuns {
    runs: SmallVec<[Range<usize>; 4]>,
    /// The backdrops of the runs, from the first run's start to the last one's end.
    backdrops: Vec<Backdrop>,
    shown: SmallVec<[Shown; 4]>,
}

impl ShownRuns {
    /// The backdrops of each of `runs` that show, worked out again only when the runs changed.
    pub fn of(&mut self, backdrops: &[Backdrop], runs: &[Range<usize>]) -> SmallVec<[Shown; 4]> {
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
    let area = |item: &Backdrop| item.bounds.intersect(&item.content_mask.bounds);
    // What each of the runs over the one in hand replaces entirely.
    let mut replaced: SmallVec<[Bounds<ScaledPixels>; 4]> = SmallVec::new();
    let mut shown: SmallVec<[Shown; 4]> = SmallVec::new();
    for run in runs.iter().rev() {
        let mut ranges = Shown::new();
        let mut whole: Option<Bounds<ScaledPixels>> = None;
        for index in run.clone() {
            let item = &backdrops[index];
            let area = area(item);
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
    const MOST: usize = 16;
    macro_rules! drawn {
        ($items:expr, $range:expr) => {
            ($range.len() <= MOST).then(|| {
                let items = $items[$range.clone()].iter();
                items
                    .map(|item| item.bounds.intersect(&item.content_mask.bounds))
                    .collect()
            })
        };
    }
    match batch {
        PrimitiveBatch::Quads(range) => drawn!(scene.quads, range),
        PrimitiveBatch::PolychromeSprites { range, .. } => {
            drawn!(scene.polychrome_sprites, range)
        }
        // A turned or scaled sprite reaches past its bounds.
        PrimitiveBatch::MonochromeSprites { range, .. }
            if scene.monochrome_sprites[range.clone()]
                .iter()
                .all(|sprite| unit(&sprite.transformation)) =>
        {
            drawn!(scene.monochrome_sprites, range)
        }
        PrimitiveBatch::SubpixelSprites { range, .. }
            if scene.subpixel_sprites[range.clone()]
                .iter()
                .all(|sprite| unit(&sprite.transformation)) =>
        {
            drawn!(scene.subpixel_sprites, range)
        }
        _ => None,
    }
}

/// The side of a texel of a blur level, in pixels of the frame.
pub fn texel(level: usize) -> f32 {
    (1u32 << level) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{ContentMask, point, size};

    /// Every run of a stack samples a deeper level than the one under it, and the levels under a
    /// band that doubles its blur from run to run need no gaussian of their own.
    #[test]
    fn stacked_blurs_sample_ever_deeper_levels() {
        let doubling = StackedBlur::for_sigmas([3.125, 6.25, 12.5, 25.]).unwrap();
        assert_eq!(doubling.runs[..], [(2, 0.), (3, 0.), (4, 0.), (5, 0.)]);
        let veil = StackedBlur::for_sigmas([5., 15.]).unwrap();
        assert!(veil.runs[0].0 < veil.runs[1].0);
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
