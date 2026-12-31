//! Walks the filtered layers of a frame once: which layers share a target, when each target is
//! opened and closed, and what is left out because its result already stands ready.

use super::{extent, layer_clips};
use crate::{Bounds, LayerEffect, PrimitiveBatch, ScaledPixels, Scene, Size};
use smallvec::{SmallVec, smallvec};
use std::ops::Range;

/// The layers a frame composites through one target: a layer and the siblings after it whose
/// filter is the same, so a list of separately blurred rows costs one blur, not one per row.
#[derive(Clone, Debug)]
pub struct LayerGroup {
    /// The layers by their index in the scene, in the order the frame meets them.
    pub layers: SmallVec<[usize; 2]>,
    /// The group around this one.
    pub parent: Option<usize>,
    /// How many groups are around this one.
    pub depth: usize,
    /// What the group does on its way back into the frame, which is what its last layer asks for.
    pub layer: LayerEffect,
    /// The part of the frame the layers have anything to show in.
    pub clip: Bounds<ScaledPixels>,
    /// The area the layers' edges fade within.
    pub fade: Bounds<ScaledPixels>,
    /// The part of the frame the one blur of all the layers reads.
    pub reach: Bounds<ScaledPixels>,
    state: State,
}

impl LayerGroup {
    /// The area the blur of the group covers.
    pub fn blurred(&self) -> Bounds<ScaledPixels> {
        self.layer.blur_bounds(self.clip)
    }
}

/// What a frame does with a group.
#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    /// Draws it into a target of its own.
    Drawn,
    /// Leaves its contents out, since its result stands ready.
    Placed,
    /// Leaves it out along with the group around it.
    LeftOut,
}

/// What a renderer does with the groups before it draws a batch, by their index in the walk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LayerStep {
    /// Starts drawing into the target of the group.
    Open(usize),
    /// Ends the group, blurs its target and composites it into what is around it.
    Close(usize),
    /// Composites the result that stands ready for the group into the target in hand.
    Place(usize),
}

#[derive(Clone, Copy)]
enum Turn {
    Open(usize),
    Close(usize),
}

/// What the walk does before one batch.
struct Stop {
    turns: Range<usize>,
    /// The innermost group the batch is drawn in.
    inside: Option<usize>,
}

/// The groups of filtered layers of a frame and when each opens and closes. Kept between frames for
/// its allocations.
#[derive(Default)]
pub struct LayerWalk {
    groups: Vec<LayerGroup>,
    turns: Vec<Turn>,
    /// One for every batch, and one for the end of the frame.
    stops: Vec<Stop>,
    clips: Vec<Bounds<ScaledPixels>>,
}

impl LayerWalk {
    /// Walks the `batches` of a frame of `frame` pixels in which layers nest at most `depth` deep.
    /// What nests deeper is drawn into the innermost target. A renderer that draws no filters hands
    /// in no batches.
    pub fn plan(
        &mut self,
        scene: &Scene,
        batches: &[PrimitiveBatch],
        depth: usize,
        frame: (u32, u32),
    ) {
        let extent = extent(frame);
        self.groups.clear();
        self.turns.clear();
        self.stops.clear();
        if batches.is_empty() || scene.effects.is_empty() {
            return;
        }
        layer_clips::find(scene, &mut self.clips);
        // The layer on top of each open group, with the group.
        let mut open: SmallVec<[(usize, usize); 8]> = SmallVec::new();
        let mut wanted: SmallVec<[usize; 8]> = SmallVec::new();
        for batch in batches {
            let turns = self.turns.len();
            chain(scene, scene.filtered(scene.batch_order(batch)), &mut wanted);
            let mut shared = open
                .iter()
                .zip(&wanted)
                .take_while(|((layer, _), next)| layer == *next)
                .count();
            while open.len() > shared {
                if open.len() == shared + 1
                    && wanted.len() == open.len()
                    && let Some((layer, group)) = open.last_mut()
                    && self.merge(scene, *group, wanted[shared], extent)
                {
                    *layer = wanted[shared];
                    shared += 1;
                    break;
                }
                let (_, group) = open.pop().expect("a group is open");
                self.turns.push(Turn::Close(group));
            }
            for &index in &wanted[shared..] {
                if open.len() >= depth {
                    break;
                }
                let layer = scene.effects[index];
                let group = self.groups.len();
                self.groups.push(LayerGroup {
                    layers: smallvec![index],
                    parent: open.last().map(|(_, group)| *group),
                    depth: open.len(),
                    layer,
                    clip: self.clips[index],
                    fade: layer.destination_clip(),
                    reach: layer.blur_reach(extent),
                    state: State::Drawn,
                });
                self.turns.push(Turn::Open(group));
                open.push((index, group));
            }
            self.stops.push(Stop {
                turns: turns..self.turns.len(),
                inside: open.last().map(|(_, group)| *group),
            });
        }
        let turns = self.turns.len();
        self.turns
            .extend(open.iter().rev().map(|(_, group)| Turn::Close(*group)));
        self.stops.push(Stop {
            turns: turns..self.turns.len(),
            inside: None,
        });
    }

    /// Takes the layer `index` into `group` when one target serves both. A neighbour shares it only
    /// when its blur reads as far, since one blur runs for all of them.
    fn merge(
        &mut self,
        scene: &Scene,
        group: usize,
        index: usize,
        extent: Size<ScaledPixels>,
    ) -> bool {
        let next = scene.effects[index];
        let group = &mut self.groups[group];
        if !group.layer.can_merge_with(&next) || group.reach != next.blur_reach(extent) {
            return false;
        }
        group.layers.push(index);
        group.layer = next;
        group.clip = join(group.clip, self.clips[index]);
        group.fade = group.fade.union(&next.destination_clip());
        true
    }

    /// Leaves out the contents of every group whose result stands `ready`, and every group nested
    /// in one.
    pub fn place(&mut self, ready: impl Fn(usize) -> bool) {
        for index in 0..self.groups.len() {
            let parent = self.groups[index].parent;
            let left_out = parent.is_some_and(|parent| !self.is_drawn(parent));
            let state = &mut self.groups[index].state;
            match (left_out, *state) {
                (true, _) => *state = State::LeftOut,
                (false, State::Drawn) if ready(index) => *state = State::Placed,
                _ => {}
            }
        }
    }

    /// The groups in the order the frame opens them, each after the group around it.
    pub fn groups(&self) -> &[LayerGroup] {
        &self.groups
    }

    /// Whether the frame draws the contents of a group.
    pub fn is_drawn(&self, group: usize) -> bool {
        self.groups[group].state == State::Drawn
    }

    /// Whether another group is drawn inside `group`.
    pub fn holds_group(&self, group: usize) -> bool {
        self.groups
            .get(group + 1)
            .is_some_and(|next| next.parent == Some(group))
    }

    /// What to do before the batch at `index` is drawn, or after the last one for the index past
    /// it.
    pub fn steps(&self, index: usize) -> impl Iterator<Item = LayerStep> + '_ {
        let turns = self
            .stops
            .get(index)
            .map_or(0..0, |stop| stop.turns.clone());
        self.turns[turns].iter().filter_map(|turn| match *turn {
            Turn::Open(group) => match self.groups[group].state {
                State::Drawn => Some(LayerStep::Open(group)),
                State::Placed | State::LeftOut => None,
            },
            Turn::Close(group) => match self.groups[group].state {
                State::Drawn => Some(LayerStep::Close(group)),
                State::Placed => Some(LayerStep::Place(group)),
                State::LeftOut => None,
            },
        })
    }

    /// The innermost group the batch at `index` is drawn in.
    pub fn inside(&self, index: usize) -> Option<usize> {
        self.stops.get(index).and_then(|stop| stop.inside)
    }

    /// Whether the batch at `index` belongs to a group whose contents the frame leaves out.
    pub fn leaves_out(&self, index: usize) -> bool {
        self.inside(index)
            .is_some_and(|group| !self.is_drawn(group))
    }

    /// The groups around `group` from the inside out, itself included.
    pub fn around(&self, group: Option<usize>) -> impl Iterator<Item = &LayerGroup> {
        std::iter::successors(group, |group| self.groups[*group].parent)
            .map(|group| &self.groups[group])
    }

    /// The depth of the innermost group around `group`, itself included, that fades as one image. A
    /// backdrop inside such a group blurs only what the group holds.
    pub fn dimmed_depth(&self, group: Option<usize>) -> Option<usize> {
        self.around(group)
            .find(|group| group.layer.filter.dims())
            .map(|group| group.depth)
    }
}

/// Fills `chain` with the layer `index` and every layer around it, outermost first.
fn chain(scene: &Scene, index: Option<usize>, chain: &mut SmallVec<[usize; 8]>) {
    chain.clear();
    chain.extend(std::iter::successors(index, |layer| {
        scene.effects[*layer].parent
    }));
    chain.reverse();
}

/// The smallest bounds that hold both, leaving out one that is empty.
fn join(a: Bounds<ScaledPixels>, b: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
    match (a.is_empty(), b.is_empty()) {
        (true, _) => b,
        (_, true) => a,
        _ => a.union(&b),
    }
}
