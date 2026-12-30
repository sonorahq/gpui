//! Offscreen targets that hold only the part of the frame their filters draw and read, and the
//! passes that draw into them. A shader keeps working in the frame's coordinates: the viewport
//! places the frame around the target and the globals say where the target starts.

use crate::globals::{Globals, Window};
use smallvec::SmallVec;
use std::ops::{Deref, DerefMut, Range};

/// The sides of a target are rounded up to this many texels, so one outlives small changes of
/// what it holds.
const STEP: u32 = 64;

/// The most separate places [`pack`] gives to the contents of one target.
const MOST_PLACES: usize = 6;

/// Texels left free between two places in a target, which a bilinear tap at an edge can touch.
const GAP: u32 = 2;

/// The most parts of the frame a pass remembers drawing over before it takes all of it for drawn.
pub(crate) const MOST_DRAWN: usize = 16;

/// The area two contents may waste by sharing a place, so a column of rows takes one place.
const SPARE: u64 = 64 * 1024;

/// A view a pass draws into or samples, and the part of the frame it holds.
#[derive(Clone)]
pub(crate) struct Canvas {
    pub(crate) view: wgpu::TextureView,
    /// The texel of the frame the view's first texel holds, in the view's own texels.
    pub(crate) origin: [i32; 2],
    /// The view's size in texels.
    pub(crate) size: (u32, u32),
    /// The size of the whole frame in the view's texels.
    pub(crate) frame: (u32, u32),
    /// How many times the frame is halved in the view.
    pub(crate) level: usize,
    /// Whether the view holds several parts of the frame, each at a place of its own that the
    /// draws which use it name.
    pub(crate) packed: bool,
}

impl Canvas {
    /// A view that holds the whole frame at full size.
    pub(crate) fn whole(view: wgpu::TextureView, frame: (u32, u32)) -> Self {
        Self {
            view,
            origin: [0, 0],
            size: frame,
            frame,
            level: 0,
            packed: false,
        }
    }

    /// The canvas as the contents placed at `origin` in it see it.
    pub(crate) fn at(&self, origin: [i32; 2]) -> Self {
        match self.packed {
            true => Self {
                origin,
                ..self.clone()
            },
            false => self.clone(),
        }
    }

    /// The window of a draw into this canvas that samples `source`.
    pub(crate) fn sampling(&self, source: &Self) -> Window {
        Window {
            origin: self.origin,
            source_origin: source.origin,
            source_level: source.level,
        }
    }

    /// The window of draws into this canvas that sample no other.
    pub(crate) fn window(&self) -> Window {
        Window {
            origin: self.origin,
            ..Window::default()
        }
    }

    /// Where a texel of the frame lies in the view.
    pub(crate) fn texel(&self, x: u32, y: u32) -> wgpu::Origin3d {
        wgpu::Origin3d {
            x: (x as i32 - self.origin[0]).max(0) as u32,
            y: (y as i32 - self.origin[1]).max(0) as u32,
            z: 0,
        }
    }
}

/// A pass into a [`Canvas`]. Its scissors are given in texels of the frame.
pub(crate) struct CanvasPass<'a> {
    pass: wgpu::RenderPass<'a>,
    origin: [i32; 2],
    size: (u32, u32),
    frame: (u32, u32),
    globals: Globals,
    /// Whether the pass has a viewport of its own rather than the one it began with.
    placed: bool,
    /// The part of the frame draws are cut to, as left, top, width and height.
    cut: Option<[u32; 4]>,
    ground: Option<Ground>,
    /// The parts of the frame drawn over since the pass cleared it, as left, top, width and height.
    drawn: SmallVec<[[u32; 4]; MOST_DRAWN]>,
}

/// What a pass cleared its canvas to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Ground {
    Clear,
    Black,
}

impl Ground {
    /// The ground a pass that begins with `load` draws on. `None` for one that goes on over what
    /// an earlier pass drew, or clears to a colour nothing here knows.
    pub(crate) fn of(load: wgpu::LoadOp<wgpu::Color>) -> Option<Self> {
        match load {
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) => Some(Self::Clear),
            wgpu::LoadOp::Clear(wgpu::Color::BLACK) => Some(Self::Black),
            _ => None,
        }
    }
}

impl<'a> CanvasPass<'a> {
    /// Takes over a pass that has just begun, with the globals of the canvas's window and the
    /// ground it cleared the canvas to.
    pub(crate) fn new(
        pass: wgpu::RenderPass<'a>,
        canvas: &Canvas,
        globals: Globals,
        ground: Option<Ground>,
    ) -> Self {
        let mut pass = Self {
            pass,
            origin: canvas.origin,
            size: canvas.size,
            frame: canvas.frame,
            globals: globals.clone(),
            placed: false,
            cut: None,
            ground: None,
            drawn: SmallVec::new(),
        };
        pass.place(canvas.origin, globals);
        pass.ground = ground;
        pass
    }

    /// Draws with the bindings in hand, over the whole scissor as far as [`Self::bare`] knows.
    pub(crate) fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.cover(self.cut);
        self.pass.draw(vertices, instances);
    }

    /// Draws as [`Self::draw`] does, for instances that reach no further than `parts`.
    pub(crate) fn draw_within(
        &mut self,
        parts: impl IntoIterator<Item = [u32; 4]>,
        vertices: Range<u32>,
        instances: Range<u32>,
    ) {
        for part in parts {
            self.cover(Some(part));
        }
        self.pass.draw(vertices, instances);
    }

    /// The ground a part of the frame still shows, given as left, top, width and height. `None`
    /// once anything may have been drawn there.
    pub(crate) fn bare(&self, part: [u32; 4]) -> Option<Ground> {
        self.ground
            .filter(|_| !self.drawn.iter().any(|drawn| overlap(*drawn, part)))
    }

    /// Marks a part of the frame as drawn over, or all of it.
    pub(crate) fn cover(&mut self, part: Option<[u32; 4]>) {
        match part {
            Some(part) if self.drawn.len() < MOST_DRAWN => self.drawn.push(part),
            _ => self.ground = None,
        }
    }

    /// Moves the draws that follow to another place in the canvas. Scissors set before it stay
    /// where they were. Nothing counts as bare after it, since the frame lies elsewhere.
    pub(crate) fn place(&mut self, origin: [i32; 2], globals: Globals) {
        self.ground = None;
        self.origin = origin;
        self.placed |= origin != [0, 0] || self.size != self.frame;
        if self.placed {
            self.depth_range(0., 1.);
        }
        self.globals = globals;
        self.renderer_globals();
    }

    /// Lays the frame around the canvas, with depths between `near` and `far`.
    pub(crate) fn depth_range(&mut self, near: f32, far: f32) {
        self.pass.set_viewport(
            -self.origin[0] as f32,
            -self.origin[1] as f32,
            self.frame.0 as f32,
            self.frame.1 as f32,
            near,
            far,
        );
    }

    pub(crate) fn renderer_globals(&mut self) {
        self.pass.set_bind_group(0, &self.globals.renderer, &[]);
    }

    pub(crate) fn shader_globals(&mut self) {
        self.pass.set_bind_group(0, &self.globals.shader, &[]);
    }

    /// The window of a draw in this pass that samples `source`.
    pub(crate) fn sampling(&self, source: &Canvas) -> Window {
        Window {
            origin: self.origin,
            source_origin: source.origin,
            source_level: source.level,
        }
    }

    /// Cuts the draws that follow to a rectangle of the frame: left, top, width and height.
    pub(crate) fn scissor(&mut self, [left, top, width, height]: [u32; 4]) {
        self.cut = Some([left, top, width, height]);
        let [x, y] = self.origin;
        let clamp = |at: i64, most: u32| at.clamp(0, i64::from(most)) as u32;
        let (left, top) = (
            i64::from(left) - i64::from(x),
            i64::from(top) - i64::from(y),
        );
        let right = clamp(left + i64::from(width), self.size.0);
        let bottom = clamp(top + i64::from(height), self.size.1);
        let (left, top) = (clamp(left, self.size.0), clamp(top, self.size.1));
        self.pass
            .set_scissor_rect(left, top, right - left, bottom - top);
    }

    /// Lets the draws that follow cover the whole canvas again.
    pub(crate) fn unscissor(&mut self) {
        self.cut = None;
        self.pass.set_scissor_rect(0, 0, self.size.0, self.size.1);
    }
}

impl<'a> Deref for CanvasPass<'a> {
    type Target = wgpu::RenderPass<'a>;

    fn deref(&self) -> &Self::Target {
        &self.pass
    }
}

impl DerefMut for CanvasPass<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.pass
    }
}

fn overlap(one: [u32; 4], other: [u32; 4]) -> bool {
    let along = |axis: usize| {
        one[axis] < other[axis] + other[axis + 2] && other[axis] < one[axis] + one[axis + 2]
    };
    along(0) && along(1)
}

/// The size of the target that holds a part of the frame as large as `part`.
pub(crate) fn roomy(part: (u32, u32), frame: (u32, u32)) -> (u32, u32) {
    (
        part.0.max(1).next_multiple_of(STEP).min(frame.0.max(1)),
        part.1.max(1).next_multiple_of(STEP).min(frame.1.max(1)),
    )
}

/// Places contents that lie apart in the frame close together in one target. Returns the size
/// they take and the origin of each, in the order given. Contents that share texels of the frame
/// share a place, and so do neighbours. `frame` is the size of the frame, which the target never
/// outgrows.
pub(crate) fn pack(contents: &[[u32; 4]], frame: (u32, u32)) -> ((u32, u32), Vec<[i32; 2]>) {
    let area = |part: [u32; 4]| u64::from(part[2]) * u64::from(part[3]);
    let empty = |part: [u32; 4]| part[2] == 0 || part[3] == 0;
    let mut places: SmallVec<[[u32; 4]; MOST_PLACES]> = SmallVec::new();
    for content in contents.iter().copied().filter(|content| !empty(*content)) {
        let wasted = |place: [u32; 4]| {
            area(union(place, content)).saturating_sub(area(place) + area(content))
        };
        let nearest = (0..places.len()).min_by_key(|index| wasted(places[*index]));
        match nearest {
            Some(index) if wasted(places[index]) <= SPARE || places.len() == MOST_PLACES => {
                places[index] = union(places[index], content);
            }
            _ => places.push(content),
        }
        // A place that grew can run into another, and a content must lie in one of them.
        while let Some((one, other)) = touching(&places) {
            places[one] = union(places[one], places[other]);
            places.swap_remove(other);
        }
    }

    let widths = places.iter().map(|place| place[2]);
    let (widest, all) = (
        widths.clone().max().unwrap_or(0),
        widths.sum::<u32>() + GAP * places.len() as u32,
    );
    let pixels = |size: (u32, u32)| u64::from(size.0) * u64::from(size.1);
    let shelved = [widest, all.min(frame.0), frame.0]
        .into_iter()
        .map(|width| shelve(&places, width))
        .filter(|(size, _)| size.0 <= frame.0 && size.1 <= frame.1)
        .min_by_key(|(size, _)| pixels(*size));
    let Some((size, corners)) = shelved.filter(|_| !places.is_empty()) else {
        let whole = match places.is_empty() {
            true => (1, 1),
            false => frame,
        };
        return (whole, vec![[0, 0]; contents.len()]);
    };
    let origins: SmallVec<[[i32; 2]; MOST_PLACES]> = places
        .iter()
        .zip(corners)
        .map(|(place, at)| {
            [
                place[0] as i32 - at[0] as i32,
                place[1] as i32 - at[1] as i32,
            ]
        })
        .collect();
    let of = |content: &[u32; 4]| {
        places
            .iter()
            .position(|place| union(*place, *content) == *place)
            .map_or([0, 0], |index| origins[index])
    };
    (size, contents.iter().map(of).collect())
}

/// Lays places from left to right on shelves at most `width` wide, the tallest first. Returns the
/// size they take together and the corner of each, in the order given.
fn shelve(places: &[[u32; 4]], width: u32) -> ((u32, u32), SmallVec<[[u32; 2]; MOST_PLACES]>) {
    let mut order: SmallVec<[usize; MOST_PLACES]> = (0..places.len()).collect();
    order.sort_by_key(|index| std::cmp::Reverse(places[*index][3]));
    let mut corners = SmallVec::from_elem([0, 0], places.len());
    let (mut left, mut top, mut tallest) = (0, 0, 0);
    let mut size = (0, 0);
    for index in order {
        let [_, _, wide, tall] = places[index];
        if left > 0 && left + wide > width {
            (left, top, tallest) = (0, top + tallest + GAP, 0);
        }
        corners[index] = [left, top];
        size = (size.0.max(left + wide), size.1.max(top + tall));
        tallest = tallest.max(tall);
        left += wide + GAP;
    }
    (size, corners)
}

/// Two places that share a texel, the lower index first.
fn touching(places: &[[u32; 4]]) -> Option<(usize, usize)> {
    (0..places.len()).find_map(|one| {
        (one + 1..places.len())
            .find(|other| crate::backdrop_cache::overlaps(places[one], places[*other]))
            .map(|other| (one, other))
    })
}

/// The smallest rectangle that holds both, as left, top, width and height.
fn union(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let (left, top) = (a[0].min(b[0]), a[1].min(b[1]));
    let right = (a[0] + a[2]).max(b[0] + b[2]);
    let bottom = (a[1] + a[3]).max(b[1] + b[3]);
    [left, top, right - left, bottom - top]
}

#[cfg(test)]
mod tests {
    use super::{GAP, pack};
    use crate::backdrop_cache::overlaps;

    const FRAME: (u32, u32) = (2656, 1536);

    /// Where each content lands in the target.
    fn placed(contents: &[[u32; 4]]) -> ((u32, u32), Vec<[u32; 4]>) {
        let (size, origins) = pack(contents, FRAME);
        let placed = contents
            .iter()
            .zip(origins)
            .map(|([left, top, width, height], [x, y])| {
                [
                    (*left as i32 - x) as u32,
                    (*top as i32 - y) as u32,
                    *width,
                    *height,
                ]
            })
            .collect::<Vec<_>>();
        for [left, top, width, height] in &placed {
            assert!(left + width <= size.0 && top + height <= size.1);
        }
        (size, placed)
    }

    #[test]
    fn far_parts_sit_side_by_side() {
        let sidebar = [2240, 40, 320, 1400];
        let bar = [900, 1380, 700, 60];
        let (size, placed) = placed(&[sidebar, bar]);
        assert!(!overlaps(placed[0], placed[1]));
        assert!(size.0 * size.1 < 1100 * 1410, "{size:?} is wasteful");
    }

    #[test]
    fn rows_of_a_column_keep_their_places_to_each_other() {
        let rows: Vec<_> = (0..12).map(|row| [2240, 100 + row * 70, 320, 76]).collect();
        let (size, placed) = placed(&rows);
        assert!(size.0 <= 322, "{size:?} is wider than the column");
        for pair in placed.windows(2) {
            assert_eq!(pair[1][0], pair[0][0], "rows stay in line");
            assert_eq!(pair[1][1] - pair[0][1], 70, "rows keep their overlap");
        }
    }

    #[test]
    fn parts_share_a_shelf_under_one_as_wide_as_the_frame() {
        let band = [0, 960, 2560, 544];
        let lines = [
            [100, 40, 1150, 400],
            [1300, 520, 1150, 380],
            [40, 460, 200, 40],
        ];
        let contents = [band, lines[0], lines[1], lines[2]];
        let (size, placed) = placed(&contents);
        assert!(
            size.1 <= 544 + GAP + 400,
            "{size:?} is taller than two shelves"
        );
        for (index, one) in placed.iter().enumerate() {
            assert!(
                placed[index + 1..]
                    .iter()
                    .all(|other| !overlaps(*one, *other))
            );
        }
    }

    #[test]
    fn contents_too_large_to_move_keep_the_frame() {
        let (size, origins) = pack(&[[0, 0, 2656, 1536], [40, 40, 90, 90]], FRAME);
        assert_eq!((size, origins), (FRAME, vec![[0, 0]; 2]));
        assert_eq!(pack(&[[0, 0, 0, 0]], FRAME).0, (1, 1));
    }
}
