//! What the renderers share to draw less. [`LayerWalk`] works out which layers a frame opens and
//! closes, [`KeptLayers`] and [`KeptBackdrops`] which of their results an earlier frame left to draw
//! from, and [`Stack`] which runs of backdrops one blur serves. [`flat_part`] and [`find_covered_quads`] find the pixels that need less shading or
//! none. Nothing here draws or knows a graphics API: a renderer answers for its own through
//! [`Backend`] and makes the copies.

use crate::{
    AtlasTextureId, BlurPasses, Bounds, DrawOrder, LayerEffect, ScaledPixels, Scene, Size, point,
    size,
};
use smallvec::SmallVec;

mod backdrop_key;
mod flat;
mod hidden;
mod items;
mod kept_backdrops;
mod kept_layers;
mod keys;
mod layer_clips;
mod layer_walk;
mod stacks;

pub use flat::flat_part;
pub use hidden::{CoveredQuad, find_covered_quads};
pub(crate) use items::{ListVisitor, SceneItem};
pub use kept_backdrops::{BackdropRecord, KeptBackdrops, KeptBlur, RunTurn, blurred_area};
pub use kept_layers::{KeptLayer, KeptLayers, LayerRecord};
pub use layer_walk::{LayerGroup, LayerStep, LayerWalk};
pub use stacks::{RunLevel, Shown, Stack, StackedBlur, StackedRun, texel};

/// What the shared plan asks of the renderer that follows it, for the frame it is about to draw.
pub trait Backend {
    /// Tells apart the textures that had the id `texture` one after the other. `None` for one that
    /// is gone.
    fn generation(&self, texture: AtlasTextureId) -> Option<u64>;

    /// How far up and down a composite reads the kept result of `layer`, when it runs the blur's
    /// pass down itself, or `None` when the result is finished. `reach` is the part of the frame
    /// the blur reads.
    fn unfinished(
        &self,
        _layer: &LayerEffect,
        _reach: Bounds<ScaledPixels>,
    ) -> Option<ScaledPixels> {
        None
    }

    /// Whether the renderer can draw runs of backdrops from the levels of a [`StackedBlur`].
    fn stacks(&self) -> bool {
        false
    }

    /// How a run of backdrops blurs on its own whose widest blur is `sigma`.
    fn run_blur(&self, sigma: f32) -> RunBlur {
        RunBlur {
            level: 0,
            sampled: ScaledPixels(0.),
            read: BlurPasses::for_sigma(sigma).source_margin(),
            kind: 0,
        }
    }
}

/// How a run of backdrops blurs, as far as keeping the result goes.
#[derive(Clone, Copy, Debug)]
pub struct RunBlur {
    /// The blur level the run samples, zero for a finished blur at full size.
    pub level: usize,
    /// How far around the area it covers the run samples that level.
    pub sampled: ScaledPixels,
    /// How far around the area it covers the blur reads the frame.
    pub read: ScaledPixels,
    /// Tells this blur from others of the same width a renderer draws differently.
    pub kind: u32,
}

/// A rectangle of texels of the frame, or of the frame halved a number of times.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(missing_docs)]
pub struct Texels {
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
}

#[expect(missing_docs)]
impl Texels {
    pub const fn new(left: u32, top: u32, width: u32, height: u32) -> Self {
        Self {
            left,
            top,
            width,
            height,
        }
    }

    /// The texels from the corner `start` up to the corner `end`, none when they cross.
    pub fn between(start: [u32; 2], end: [u32; 2]) -> Self {
        let [left, top] = start;
        Self {
            left,
            top,
            width: end[0].saturating_sub(left),
            height: end[1].saturating_sub(top),
        }
    }

    /// The texels `area` touches of a frame of `frame` pixels halved `level` times. A level rounds
    /// its size up, so its last texel can hang past the frame's edge.
    pub fn covering(area: Bounds<ScaledPixels>, frame: (u32, u32), level: usize) -> Self {
        let shrink = 1u32 << level;
        let edges = |low: ScaledPixels, high: ScaledPixels, frame: u32| {
            let most = frame.div_ceil(shrink) as f32;
            let start = (low.0 / shrink as f32).floor().clamp(0., most);
            let end = (high.0 / shrink as f32).ceil().clamp(start, most);
            (start as u32, (end - start) as u32)
        };
        let (left, width) = edges(area.left(), area.right(), frame.0);
        let (top, height) = edges(area.top(), area.bottom(), frame.1);
        Self {
            left,
            top,
            width,
            height,
        }
    }

    pub fn right(self) -> u32 {
        self.left + self.width
    }

    pub fn bottom(self) -> u32 {
        self.top + self.height
    }

    pub fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    pub fn area(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// The part of the frame these texels cover at full size.
    pub fn bounds(self) -> Bounds<ScaledPixels> {
        let [left, top, width, height] =
            [self.left, self.top, self.width, self.height].map(|side| ScaledPixels(side as f32));
        Bounds::new(point(left, top), size(width, height))
    }

    /// Whether the two share a texel.
    pub fn overlaps(self, other: Self) -> bool {
        self.left < other.right()
            && other.left < self.right()
            && self.top < other.bottom()
            && other.top < self.bottom()
    }

    /// The texels both hold.
    pub fn intersect(self, other: Self) -> Self {
        Self::between(
            [self.left.max(other.left), self.top.max(other.top)],
            [
                self.right().min(other.right()),
                self.bottom().min(other.bottom()),
            ],
        )
    }

    /// What this rectangle holds beside `inner`: the strip above it, below it, to its left and to
    /// its right, some of which can be empty.
    pub fn around(self, inner: Self) -> [Self; 4] {
        let inner = self.intersect(inner);
        if inner.is_empty() {
            let none = Self::default();
            return [self, none, none, none];
        }
        let (left, top) = (self.left, self.top);
        let (right, bottom) = (self.right(), self.bottom());
        [
            Self::between([left, top], [right, inner.top]),
            Self::between([left, inner.bottom()], [right, bottom]),
            Self::between([left, inner.top], [inner.left, inner.bottom()]),
            Self::between([inner.right(), inner.top], [right, inner.bottom()]),
        ]
    }

    /// The smallest rectangle that holds both.
    pub fn union(self, other: Self) -> Self {
        let (left, top) = (self.left.min(other.left), self.top.min(other.top));
        Self {
            left,
            top,
            width: self.right().max(other.right()) - left,
            height: self.bottom().max(other.bottom()) - top,
        }
    }

    /// Whether all of `other` lies in this one.
    pub fn holds(self, other: Self) -> bool {
        self.union(other) == self
    }
}

/// The whole of a frame of `frame` pixels.
fn extent(frame: (u32, u32)) -> Size<ScaledPixels> {
    size(ScaledPixels(frame.0 as f32), ScaledPixels(frame.1 as f32))
}

/// Finds the innermost layer that holds each of a run of draw orders that only grow, in one sweep
/// over the scene's layers, which are sorted by where they open. `Scene::filtered` answers the
/// same for one order by walking back over every layer before it.
#[derive(Default)]
pub(crate) struct Innermost {
    /// The layers open at the last order asked about, outermost first.
    open: SmallVec<[usize; 8]>,
    /// The first layer not opened yet.
    next: usize,
}

impl Innermost {
    /// The innermost layer holding `order`, which is at least the order asked about last.
    pub(crate) fn at(&mut self, scene: &Scene, order: DrawOrder) -> Option<usize> {
        while let Some(layer) = scene.effects.get(self.next)
            && layer.start <= order
        {
            while self
                .open
                .last()
                .is_some_and(|open| scene.effects[*open].end <= layer.start)
            {
                self.open.pop();
            }
            self.open.push(self.next);
            self.next += 1;
        }
        while self
            .open
            .last()
            .is_some_and(|open| scene.effects[*open].end <= order)
        {
            self.open.pop();
        }
        self.open.last().copied()
    }

    /// The first order past the one asked about last that another layer may hold.
    pub(crate) fn until(&self, scene: &Scene) -> DrawOrder {
        let opens = scene
            .effects
            .get(self.next)
            .map_or(DrawOrder::MAX, |layer| layer.start);
        let closes = self
            .open
            .last()
            .map_or(DrawOrder::MAX, |open| scene.effects[*open].end);
        opens.min(closes)
    }
}

#[cfg(test)]
mod tests;
