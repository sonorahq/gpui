// todo("windows"): remove
#![cfg_attr(windows, allow(dead_code))]

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    AtlasTextureId, AtlasTile, Background, Bounds, ContentMask, Corners, DevicePixels, Edges,
    HitboxId, Hsla, NativeViewId, Path, PathTiles, Pixels, Point, Radians, ScaledPixels, ShaderId,
    Size, TimedTransformation, bounds_tree::BoundsTree, point,
};
use gpui_util::collections::FxHashMap;
use smallvec::SmallVec;
use std::{
    collections::VecDeque, fmt::Debug, iter::Peekable, ops::Range, rc::Rc, slice, time::Duration,
};

#[expect(missing_docs)]
pub type DrawOrder = u32;

/// Mixed into the history a mark inside a moved run carries, so it matches no history a frame
/// reaches by inserting.
const RUN_SEAL: u64 = 0x9e37_79b9_7f4a_7c15;

/// Names a run of paint operations, so a later frame can find what an element drew and draw it
/// again.
pub type SpanId = u64;

/// How many orderings a group holds, which its contents almost never fill. A group whose
/// contents reach past it ends just above them instead, and what follows it orders afresh.
const GROUP_SPAN: u32 = 512;

/// The multiplier of the Fx hash, which folds what the bounds tree was told into
/// [`Scene::history`].
const HISTORY_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

/// What a scene tells its bounds tree, as folded into [`Scene::history`].
#[derive(Clone, Copy)]
enum TreeEvent {
    /// Bounds going in with the kind they take and the highest kind they may share an order
    /// with, which together decide the order they get.
    Insert(PrimitiveKind, PrimitiveKind),
    /// How far around the bounds of the insert before it the primitive reads, which raises
    /// its order over whatever lies there and holds what lands there later after it.
    Reach,
    PushLayer,
    PopLayer,
    Open,
    Close,
    /// A run of primitives replayed moved, going in as one box at the ordering and kind of its
    /// highest primitive.
    Run(u32, PrimitiveKind),
    /// A group closed after holding this many orderings, standing for everything inside it,
    /// and whether it reserved them for layers closed inside it.
    Group(u32, bool),
}

impl TreeEvent {
    fn word(self) -> u64 {
        match self {
            Self::Insert(kind, shared) => 1 | (kind as u64) << 8 | (shared as u64) << 16,
            Self::PushLayer => 2,
            Self::PopLayer => 3,
            Self::Open => 4,
            Self::Close => 5,
            Self::Reach => 6,
            Self::Run(ordering, kind) => 7 | (kind as u64) << 8 | u64::from(ordering) << 16,
            Self::Group(span, reserved) => 8 | u64::from(reserved) << 8 | u64::from(span) << 16,
        }
    }
}

/// Where a named span sits among a scene's paint operations, with the bounds it was given.
struct PaintSpan {
    operations: Range<usize>,
    bounds: Bounds<Pixels>,
}

/// A boolean stored as a `u32` so that GPU-facing structs contain no
/// compiler-inserted padding bytes, which would be undefined behavior to
/// reinterpret as `&[u8]` when writing instance buffers. Guaranteed to be
/// `0` or `1` by construction; shaders read it as a `u32`/`uint`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct PaddedBool32(u32);

impl From<bool> for PaddedBool32 {
    fn from(value: bool) -> Self {
        PaddedBool32(value as u32)
    }
}

impl PaddedBool32 {
    /// The wrapped boolean.
    pub fn as_bool(self) -> bool {
        self.0 != 0
    }
}

/// A paint layer, whose primitives get one order between them once the outermost open layer
/// closes.
struct Layer {
    /// The paint operation that opened the layer, which keeps the layer's key once it closes.
    start: usize,
    primitives: SmallVec<[Range<usize>; 1]>,
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    /// Whether a native view was painted in the layer, which then can't be
    /// drawn as one: what was painted after the view has to cover it.
    has_native_view: bool,
    /// The order an earlier frame gave this layer, when a replay that keeps its orders opened it
    /// along with every layer around it. Its bounds and kinds are then that frame's too, so its
    /// primitives go in without adding to them.
    known: Option<DrawOrder>,
    /// Whether its primitives go straight into the scene at the known order. Only an outermost
    /// layer can, since a nested layer's primitives follow all of its parent's.
    direct: bool,
}

/// How a closed paint layer went into the bounds tree, kept with the paint operation that opened
/// it so that a replay can open it again settled.
#[derive(Clone, Copy)]
pub(crate) struct LayerKey {
    bounds: Bounds<ScaledPixels>,
    order: DrawOrder,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
}

/// How far a cached view moved since it painted what a replay paints again, and the clip it was
/// painted inside, which stayed where it was.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shift {
    /// The move in logical pixels.
    pub(crate) logical: Point<Pixels>,
    /// The same move in device pixels, a whole number of them along each axis, so everything
    /// snapped to the pixel grid stays on it.
    pub(crate) device: Point<ScaledPixels>,
    /// The device mask around the view where it recorded its output, and the one around it
    /// now. A primitive clipped by the first alone takes the second, and one clipped inside the
    /// view moves with the view.
    pub(crate) outer: (Bounds<ScaledPixels>, Bounds<ScaledPixels>),
    /// The same two masks as hitboxes take them, in logical pixels and cut to the window.
    pub(crate) hitbox_outer: (Bounds<Pixels>, Bounds<Pixels>),
    /// The window in device pixels, which a backdrop's mask is cut to.
    pub(crate) visible: Bounds<ScaledPixels>,
}

/// What a replay that moves a run of paint operations has to know about them, gathered once
/// when they are painted and moved along with them after that.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Footprint {
    /// The solid quads and filters of the run before clipping, joined, in device pixels, with
    /// the largest width and height among them. The window carries a solid quad at least as
    /// large as the overscan that ends at its right or bottom edge on through the overscan, so
    /// a move that brings one to such an edge or away from it changes what a render draws.
    pub(crate) edged: Option<(Bounds<ScaledPixels>, [f32; 2])>,
    /// Along each axis, the spans of the masks that cut the run narrower there than the one
    /// around it, joined. A mask that clips only across, as truncated text does, takes the
    /// outer span along the other axis and adds nothing to it.
    pub(crate) inner: [Option<Span>; 2],
    /// Along each axis, whether a mask took the outer span there while it cut narrower along
    /// the other axis. Such a mask follows the outer one along this axis when the view moves.
    pub(crate) partial: [bool; 2],
    /// Along each axis, whether a backdrop took the span of the outer mask cut to the window
    /// there, which it follows when the view moves as other masks follow the outer one.
    pub(crate) windowed: [bool; 2],
    /// Along each axis, how far the things left out whole before the start of the mask around
    /// the run reach, which stay out while they do not reach its start after a move.
    pub(crate) before: [Option<f32>; 2],
    /// Along each axis, where the first of the things left out whole after the end of the mask
    /// around the run starts, which stay out while they do not reach back past its end.
    pub(crate) after: [Option<f32>; 2],
    /// Along each axis, whether something left out whole lay outside the mask around the run
    /// in a way neither of the above tells, so any move along it could bring that into view.
    pub(crate) exposed: [bool; 2],
    /// Whether the run holds something a move cannot carry: a path, whose tiles are binned on
    /// the grid where it was painted, a surface or a native view.
    pub(crate) fixed: bool,
}

/// Where a box starts and ends along one axis, in device pixels.
pub(crate) type Span = (f32, f32);

/// Something an element left out whole because it lay outside its clip, as text does with
/// glyphs, kept so that a replay moving it can tell whether the move brings it into view.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Culled {
    /// Where it would have drawn, in device pixels.
    pub(crate) bounds: Bounds<ScaledPixels>,
    /// The device mask it lay outside.
    pub(crate) mask: Bounds<ScaledPixels>,
    /// The axes along which it lay wholly outside that mask.
    pub(crate) outside: [bool; 2],
}

impl Culled {
    /// What `bounds`, left out by the clip `clip` whose device mask is `mask`, lay outside, with
    /// `device` the same bounds in device pixels. A box that only touches the clip along an edge
    /// lies outside along that axis.
    pub(crate) fn new<T>(
        bounds: Bounds<T>,
        device: Bounds<ScaledPixels>,
        mask: Bounds<ScaledPixels>,
        clip: Bounds<T>,
    ) -> Self
    where
        T: Clone + Debug + Default + PartialEq + PartialOrd + std::ops::Add<Output = T>,
    {
        let apart = |start: T, length: T, clip_start: T, clip_length: T| {
            start >= clip_start.clone() + clip_length || start + length <= clip_start
        };
        Self {
            bounds: device,
            mask,
            outside: [
                apart(
                    bounds.origin.x,
                    bounds.size.width,
                    clip.origin.x,
                    clip.size.width,
                ),
                apart(
                    bounds.origin.y,
                    bounds.size.height,
                    clip.origin.y,
                    clip.size.height,
                ),
            ],
        }
    }
}

/// Where the glyphs a line drew stand, by the boxes text culls glyphs with, and how far the
/// glyphs themselves reach past those boxes. A render leaves out a glyph whose box no longer
/// meets its mask, where a replay that moved it keeps whatever of the glyph still shows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shown {
    /// Along each axis, the span the ends of the boxes fall in, in device pixels.
    pub(crate) ends: [Span; 2],
    /// Along each axis, the span the starts of the boxes fall in, in device pixels.
    pub(crate) starts: [Span; 2],
    /// Along each axis, how far a glyph reaches past the end of its box and before its start.
    pub(crate) past: [Span; 2],
    /// The device mask the glyphs were drawn inside.
    pub(crate) mask: Bounds<ScaledPixels>,
}

impl Shown {
    /// A line whose first glyph has the box `bounds` and drew `glyph`, inside `mask`.
    pub(crate) fn new(
        bounds: Bounds<ScaledPixels>,
        glyph: Option<Bounds<ScaledPixels>>,
        mask: Bounds<ScaledPixels>,
    ) -> Self {
        let mut shown = Self {
            ends: [0, 1].map(|axis| {
                let end = span(bounds, axis).1;
                (end, end)
            }),
            starts: [0, 1].map(|axis| {
                let start = span(bounds, axis).0;
                (start, start)
            }),
            past: [(0., 0.); 2],
            mask,
        };
        shown.include(bounds, glyph);
        shown
    }

    /// Takes in one more glyph whose box is `bounds` and which drew `glyph`.
    pub(crate) fn include(
        &mut self,
        bounds: Bounds<ScaledPixels>,
        glyph: Option<Bounds<ScaledPixels>>,
    ) {
        for axis in 0..2 {
            let (start, end) = span(bounds, axis);
            let widen = |(low, high): Span, at: f32| (low.min(at), high.max(at));
            self.ends[axis] = widen(self.ends[axis], end);
            self.starts[axis] = widen(self.starts[axis], start);
            if let Some(glyph) = glyph {
                let (glyph_start, glyph_end) = span(glyph, axis);
                let (after, before) = self.past[axis];
                self.past[axis] = (after.max(glyph_end - end), before.max(start - glyph_start));
            }
        }
    }

    /// The same line moved by `shift`.
    pub(crate) fn moved(self, shift: &Shift) -> Self {
        let offset = [shift.device.x.0, shift.device.y.0];
        let move_span = |(low, high): Span, axis: usize| (low + offset[axis], high + offset[axis]);
        Self {
            ends: [0, 1].map(|axis| move_span(self.ends[axis], axis)),
            starts: [0, 1].map(|axis| move_span(self.starts[axis], axis)),
            mask: shift.mask(self.mask),
            ..self
        }
    }

    /// Whether moving the line by `offset` device pixels along `axis`, inside a mask spanning
    /// `outer` there, lands one of its boxes where a render would leave the glyph out while a
    /// replay would still show part of it. A device pixel of slack on either side covers how
    /// masks round out to the device grid.
    pub(crate) fn diverges(&self, axis: usize, offset: f32, outer: Span) -> bool {
        let (start, end) = outer;
        let meets =
            |(low, high): Span, (from, to): Span| low + offset <= to && high + offset >= from;
        let (after, before) = self.past[axis];
        (after > 0. && meets(self.ends[axis], (start - after - 1., start + 1.)))
            || (before > 0. && meets(self.starts[axis], (end - 1., end + before + 1.)))
    }
}

/// Where `bounds` starts and ends along `axis`, 0 for x and 1 for y.
#[inline]
pub(crate) fn span(bounds: Bounds<ScaledPixels>, axis: usize) -> Span {
    match axis {
        0 => (bounds.origin.x.0, bounds.origin.x.0 + bounds.size.width.0),
        _ => (bounds.origin.y.0, bounds.origin.y.0 + bounds.size.height.0),
    }
}

/// Whether `a` and `b` start and end at the same place along each axis.
#[inline]
pub(crate) fn same_along<T: PartialEq + Clone + Debug + Default>(
    a: &Bounds<T>,
    b: &Bounds<T>,
) -> [bool; 2] {
    [
        a.origin.x == b.origin.x && a.size.width == b.size.width,
        a.origin.y == b.origin.y && a.size.height == b.size.height,
    ]
}

/// `mask` replayed moved by `offset`, given `outer`, the mask around the view where it painted
/// and the one around it now. Along each axis where `mask` spans the first, it takes the span of
/// the second, and along any other it moves by `offset`.
pub(crate) fn remask<T>(
    mask: Bounds<T>,
    outer: (Bounds<T>, Bounds<T>),
    offset: Point<T>,
) -> Bounds<T>
where
    T: Clone + Debug + Default + PartialEq + std::ops::Add<Output = T>,
{
    let (from, to) = outer;
    let [x, y] = same_along(&mask, &from);
    Bounds {
        origin: Point {
            x: match x {
                true => to.origin.x.clone(),
                false => mask.origin.x.clone() + offset.x,
            },
            y: match y {
                true => to.origin.y.clone(),
                false => mask.origin.y.clone() + offset.y,
            },
        },
        size: Size {
            width: match x {
                true => to.size.width,
                false => mask.size.width,
            },
            height: match y {
                true => to.size.height,
                false => mask.size.height,
            },
        },
    }
}

/// Joins `span` into `into`.
fn join_span(into: &mut Option<Span>, span: Span) {
    *into = Some(into.map_or(span, |(start, end)| (start.min(span.0), end.max(span.1))));
}

impl Shift {
    /// `bounds` moved along.
    #[inline]
    pub(crate) fn bounds(&self, bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        Bounds::new(bounds.origin + self.device, bounds.size)
    }

    /// The mask a primitive moved along clips to. Along each axis where the mask took the span
    /// of the one around the view it takes the span of the one around it now, and along any
    /// other it moves with the view.
    #[inline]
    pub(crate) fn mask(&self, mask: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        remask(mask, self.outer, self.device)
    }

    /// The mask a backdrop moved along clips to. A backdrop clips to the mask around it cut to
    /// the window, so along an axis where it spanned that cut mask it takes the mask around the
    /// view now, and it is cut to the window again, as painting it there would.
    fn backdrop_mask(&self, mask: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        let from = self.outer.0;
        let uncut = remask(
            mask,
            (from.intersect(&self.visible), from),
            Point::default(),
        );
        self.mask(uncut).intersect(&self.visible)
    }

    fn content_mask(&self, mask: ContentMask<ScaledPixels>) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: self.mask(mask.bounds),
        }
    }

    /// A transformation that does to the moved sprite what `matrix` did where it was. It turns
    /// the sprite about the same point of it, so the translation takes up what the rotation and
    /// scale make of the move.
    fn transformation(&self, matrix: TransformationMatrix) -> TransformationMatrix {
        if matrix.is_unit() {
            return matrix;
        }
        let [[xx, xy], [yx, yy]] = matrix.rotation_scale;
        let (x, y) = (self.device.x.0, self.device.y.0);
        TransformationMatrix {
            rotation_scale: matrix.rotation_scale,
            translation: [
                matrix.translation[0] + x - (xx * x + xy * y),
                matrix.translation[1] + y - (yx * x + yy * y),
            ],
        }
    }

    /// The `clipped_bounds` of `primitive` moved along, without moving the rest of it.
    fn clipped_bounds(&self, primitive: &Primitive) -> Bounds<ScaledPixels> {
        let mask = match primitive {
            Primitive::Path(_) | Primitive::Surface(_) | Primitive::NativeView(_) => {
                return primitive.clipped_bounds();
            }
            Primitive::Backdrop(backdrop) => self.backdrop_mask(backdrop.content_mask.bounds),
            _ => self.mask(primitive.content_mask().bounds),
        };
        self.transformation(primitive.transformation())
            .transform_bounds(self.bounds(*primitive.bounds()))
            .intersect(&mask)
    }

    pub(crate) fn sprite(&self, sprite: MonochromeSprite) -> MonochromeSprite {
        MonochromeSprite {
            bounds: self.bounds(sprite.bounds),
            content_mask: self.content_mask(sprite.content_mask),
            transformation: self.transformation(sprite.transformation),
            ..sprite
        }
    }

    pub(crate) fn filter(&self, filter: Filter) -> Filter {
        Filter {
            clip: match filter.clip.is_empty() {
                true => filter.clip,
                false => self.bounds(filter.clip),
            },
            ..filter
        }
    }

    /// `primitive` moved along. A path, a surface and a native view come back as they were,
    /// since a [`Footprint`] holding one is never moved.
    pub(crate) fn primitive(&self, primitive: Primitive) -> Primitive {
        match primitive {
            Primitive::Shadow(shadow) => Primitive::Shadow(Shadow {
                bounds: self.bounds(shadow.bounds),
                content_mask: self.content_mask(shadow.content_mask),
                shape_bounds: self.bounds(shadow.shape_bounds),
                element_bounds: self.bounds(shadow.element_bounds),
                ..shadow
            }),
            Primitive::Backdrop(backdrop) => Primitive::Backdrop(Backdrop {
                bounds: self.bounds(backdrop.bounds),
                content_mask: ContentMask {
                    bounds: self.backdrop_mask(backdrop.content_mask.bounds),
                },
                ..backdrop
            }),
            Primitive::Quad(quad) => Primitive::Quad(Quad {
                bounds: self.bounds(quad.bounds),
                content_mask: self.content_mask(quad.content_mask),
                ..quad
            }),
            Primitive::Shader(shader) => Primitive::Shader(ShaderQuad {
                bounds: self.bounds(shader.bounds),
                content_mask: self.content_mask(shader.content_mask),
                ..shader
            }),
            Primitive::Underline(underline) => Primitive::Underline(Underline {
                bounds: self.bounds(underline.bounds),
                content_mask: self.content_mask(underline.content_mask),
                ..underline
            }),
            Primitive::MonochromeSprite(sprite) => Primitive::MonochromeSprite(self.sprite(sprite)),
            Primitive::SubpixelSprite(sprite) => Primitive::SubpixelSprite(SubpixelSprite {
                bounds: self.bounds(sprite.bounds),
                content_mask: self.content_mask(sprite.content_mask),
                transformation: self.transformation(sprite.transformation),
                ..sprite
            }),
            Primitive::PolychromeSprite(sprite) => Primitive::PolychromeSprite(PolychromeSprite {
                bounds: self.bounds(sprite.bounds),
                content_mask: self.content_mask(sprite.content_mask),
                ..sprite
            }),
            Primitive::Path(_) | Primitive::Surface(_) | Primitive::NativeView(_) => {
                debug_assert!(false, "a fixed primitive was moved");
                primitive
            }
        }
    }
}

impl Footprint {
    /// The footprint of the same run moved by `device` pixels.
    pub(crate) fn moved(self, device: Point<ScaledPixels>) -> Self {
        let shift = |bounds: Bounds<ScaledPixels>| Bounds::new(bounds.origin + device, bounds.size);
        let offset = [device.x.0, device.y.0];
        Self {
            edged: self.edged.map(|(bounds, reach)| (shift(bounds), reach)),
            inner: [0, 1].map(|axis| {
                self.inner[axis].map(|(start, end)| (start + offset[axis], end + offset[axis]))
            }),
            before: [0, 1].map(|axis| self.before[axis].map(|end| end + offset[axis])),
            after: [0, 1].map(|axis| self.after[axis].map(|start| start + offset[axis])),
            ..self
        }
    }

    /// Takes in a primitive or filter drawing `bounds` inside `mask`, which the window carries
    /// on past its edges when `edged`.
    fn include(
        &mut self,
        bounds: Bounds<ScaledPixels>,
        mask: Bounds<ScaledPixels>,
        outer: Bounds<ScaledPixels>,
        edged: bool,
    ) {
        if edged {
            let size = [bounds.size.width.0, bounds.size.height.0];
            self.edged = Some(match self.edged {
                Some((joined, reach)) => (
                    joined.join(&bounds),
                    [0, 1].map(|axis| reach[axis].max(size[axis])),
                ),
                None => (bounds, size),
            });
        }
        self.include_mask(same_along(&mask, &outer), mask);
    }

    /// Takes in a backdrop drawing inside `mask`, which is the mask it was painted in cut to
    /// `visible`, the window. Along an axis where it spans the outer mask cut to the window it
    /// follows the outer mask, since a replay cuts it to the window again.
    fn include_backdrop(
        &mut self,
        mask: Bounds<ScaledPixels>,
        outer: Bounds<ScaledPixels>,
        visible: Bounds<ScaledPixels>,
    ) {
        let same = same_along(&mask, &outer);
        let cut = same_along(&mask, &outer.intersect(&visible));
        for axis in 0..2 {
            self.windowed[axis] |= cut[axis] && !same[axis];
        }
        self.include_mask([0, 1].map(|axis| same[axis] || cut[axis]), mask);
    }

    /// Notes a mask that follows the outer one along the axes `same` and cuts narrower along
    /// the others.
    fn include_mask(&mut self, same: [bool; 2], mask: Bounds<ScaledPixels>) {
        for axis in 0..2 {
            match same[axis] {
                true => self.partial[axis] |= !same[1 - axis],
                false => join_span(&mut self.inner[axis], span(mask, axis)),
            }
        }
    }

    /// Takes in something the run left out whole. It stays out after a move when one axis it
    /// lies outside along is cut by a mask of the run's own, which moves with it. One that lies
    /// outside the mask around the run along one axis alone stays out while the move keeps it
    /// on the same side of that mask's new span. Otherwise a move along any axis it lies outside
    /// along could bring it into view.
    pub(crate) fn cull(&mut self, culled: &Culled, outer: Bounds<ScaledPixels>) {
        let same = same_along(&culled.mask, &outer);
        if let Some(axis) = (0..2).find(|&axis| culled.outside[axis] && !same[axis]) {
            join_span(&mut self.inner[axis], span(culled.mask, axis));
            return;
        }
        if let [x, y] = culled.outside
            && x != y
        {
            let axis = usize::from(y);
            let ((start, end), (outer_start, outer_end)) =
                (span(culled.bounds, axis), span(outer, axis));
            if end <= outer_start {
                self.before[axis] = Some(self.before[axis].map_or(end, |reach| reach.max(end)));
                return;
            }
            if start >= outer_end {
                self.after[axis] = Some(self.after[axis].map_or(start, |first| first.min(start)));
                return;
            }
        }
        let anywhere = !culled.outside.contains(&true);
        for axis in 0..2 {
            self.exposed[axis] |= culled.outside[axis] || anywhere;
        }
    }
}

#[derive(Default)]
#[expect(missing_docs)]
pub struct Scene {
    pub(crate) paint_operations: Vec<PaintOperation>,
    primitive_bounds: BoundsTree,
    /// A running hash of every insert into the bounds tree this frame, a primitive's or a closed
    /// paint layer's, and of every layer and filter it opened and closed, in order. A closed
    /// group counts as one event in place of everything inside it. Two scenes with the same
    /// history hand out the same orders from there on.
    history: u64,
    /// The history at chosen paint operation indices, in rising index order, so a later frame
    /// that replays from one of them can tell whether its orders still hold.
    marks: Vec<(usize, u64)>,
    layer_stack: Vec<usize>,
    layers: VecDeque<Layer>,
    spans: FxHashMap<SpanId, PaintSpan>,
    span_stack: Vec<(SpanId, usize, Bounds<Pixels>)>,
    pub shadows: Vec<Shadow>,
    pub backdrops: Vec<Backdrop>,
    pub effects: Vec<LayerEffect>,
    effect_stack: Vec<usize>,
    pub quads: Vec<Quad>,
    pub shaders: Vec<ShaderQuad>,
    pub paths: Vec<PaintedPath>,
    pub underlines: Vec<Underline>,
    pub monochrome_sprites: Vec<MonochromeSprite>,
    pub subpixel_sprites: Vec<SubpixelSprite>,
    pub polychrome_sprites: Vec<PolychromeSprite>,
    pub surfaces: Vec<PaintSurface>,
    pub native_views: Vec<PaintNativeView>,
    /// How far past the window's right and bottom edges the frame is drawn, in device pixels,
    /// so a backdrop blur near those edges reads what lies there instead of nothing. The
    /// renderer draws the frame this much larger and shows only the window's part of it.
    pub overscan: Size<DevicePixels>,
    /// Whether the frame's backdrops may blur a level shallower than usual, because what lies
    /// under them moves and the difference cannot be seen. See [`Window::coarsen_backdrops`].
    ///
    /// [`Window::coarsen_backdrops`]: crate::Window::coarsen_backdrops
    pub coarse_backdrops: bool,
    animations: Vec<SpriteAnimation>,
    /// What this frame left out whole because it lay outside its clip, in the order it was
    /// left out.
    culled: Vec<Culled>,
    /// How far the glyphs of each line this frame drew reach, in the order they were drawn.
    shown: Vec<Shown>,
    /// The paint operations of each outermost paint layer, in rising order. Primitives in a
    /// layer share its order, so a later frame cannot take their orders apart.
    layered: Vec<Range<usize>>,
    /// The paint operation indices of the primitives a moved replay keeps in view, kept to
    /// reuse the allocation.
    run: Vec<usize>,
    /// How many movable views are painting or replaying, whose clipped away primitives stay
    /// as dormant paint operations a later move can bring into view.
    dormant: usize,
    /// Whether the next primitive goes in dormant whether it is clipped or not, as a glyph does
    /// whose culling box lies outside its clip.
    asleep: bool,
    /// The buffers [`Scene::finish`] sorts the primitives of each kind with, kept to reuse
    /// their allocations.
    sort_keys: SortKeys,
    /// The groups open now, innermost last.
    groups: Vec<OpenGroup>,
}

/// A group that is open, see [`Scene::push_group`].
struct OpenGroup {
    /// The history when the group opened, which it puts back as it closes.
    history: u64,
    /// The bounds the group was given, which its contents are expected to stay inside.
    footprint: Bounds<ScaledPixels>,
    /// Where the contents went into the bounds tree, joined.
    reach: Option<Bounds<ScaledPixels>>,
}

#[expect(missing_docs)]
impl Scene {
    pub fn clear(&mut self) {
        self.paint_operations.clear();
        self.primitive_bounds.clear();
        self.history = 0;
        self.groups.clear();
        self.marks.clear();
        self.layer_stack.clear();
        self.layers.clear();
        self.spans.clear();
        self.span_stack.clear();
        self.paths.clear();
        self.shadows.clear();
        self.backdrops.clear();
        self.effects.clear();
        self.effect_stack.clear();
        self.quads.clear();
        self.shaders.clear();
        self.underlines.clear();
        self.monochrome_sprites.clear();
        self.subpixel_sprites.clear();
        self.polychrome_sprites.clear();
        self.surfaces.clear();
        self.native_views.clear();
        self.overscan = Size::default();
        self.coarse_backdrops = false;
        self.animations.clear();
        self.culled.clear();
        self.shown.clear();
        self.layered.clear();
        self.dormant = 0;
        self.asleep = false;
    }

    /// Opens or closes a stretch of painting inside a movable view whose clipped away
    /// primitives stay dormant. Every open is matched by a close.
    pub(crate) fn set_keeping_dormant(&mut self, keeping: bool) {
        match keeping {
            true => self.dormant += 1,
            false => self.dormant -= 1,
        }
    }

    /// Whether primitives clipped away now stay as dormant paint operations.
    pub(crate) fn keeps_dormant(&self) -> bool {
        self.dormant > 0
    }

    /// Has the primitives inserted while `asleep` go in dormant even where they show, as the
    /// glyphs a render leaves out by their culling box do.
    pub(crate) fn set_asleep(&mut self, asleep: bool) {
        self.asleep = asleep;
    }

    /// Inserts a sprite that [`Self::advance_animations`] keeps moving. The
    /// sprite's color is taken as its color before the animation's alpha.
    pub(crate) fn insert_animated_sprite(
        &mut self,
        mut sprite: MonochromeSprite,
        mut animation: SpriteAnimation,
    ) {
        sprite.animation = SpriteAnimationId(self.animations.len() as u32);
        animation.base_color = sprite.color;
        // An animation indexes the sprite it moves, so an animated sprite is never kept dormant.
        let (dormant, asleep) = (self.dormant, self.asleep);
        (self.dormant, self.asleep) = (0, false);
        let kept = self.try_insert_primitive(sprite.into());
        (self.dormant, self.asleep) = (dormant, asleep);
        if kept {
            self.animations.push(animation);
        }
    }

    /// Inserts a sprite replayed from a scene whose history matched, with the order it was drawn
    /// at there, as [`Self::insert_animated_sprite`] does.
    fn keep_animated_sprite(
        &mut self,
        mut sprite: MonochromeSprite,
        mut animation: SpriteAnimation,
    ) {
        sprite.animation = SpriteAnimationId(self.animations.len() as u32);
        animation.base_color = sprite.color;
        self.keep_primitive(&sprite.into());
        self.animations.push(animation);
    }

    /// The sprite and its animation when `primitive` is a sprite this scene animates. Animation
    /// ids index the scene they were inserted into, so a replay into another scene inserts the
    /// pair again rather than the primitive alone.
    fn animated_sprite(
        &self,
        primitive: &Primitive,
    ) -> Option<(MonochromeSprite, SpriteAnimation)> {
        let Primitive::MonochromeSprite(sprite) = primitive else {
            return None;
        };
        let animation = self.animations.get(sprite.animation.0 as usize)?;
        Some((*sprite, *animation))
    }

    /// How long the window may wait between presents of this scene while only
    /// its animations need a frame: `None` when nothing in it animates, and
    /// zero when an animation wants every frame.
    pub(crate) fn animation_frame_interval(&self) -> Option<Duration> {
        self.animations
            .iter()
            .map(|animation| {
                animation
                    .transformation
                    .min_frame_interval()
                    .unwrap_or_default()
            })
            .min()
    }

    /// Moves every animated sprite to its pose at `elapsed` time on the app's
    /// synced animation clock, without the scene being rebuilt.
    pub(crate) fn advance_animations(&mut self, elapsed: Duration) {
        for animation in &self.animations {
            let Some(sprite) = self.monochrome_sprites.get_mut(animation.sprite_index) else {
                continue;
            };
            let pose = animation.transformation.at(elapsed);
            sprite.transformation = pose.into_matrix(animation.center, animation.scale_factor);
            sprite.color = animation.base_color.opacity(pose.alpha_factor());
        }
    }

    pub fn len(&self) -> usize {
        self.paint_operations.len()
    }

    /// How many things this frame left out whole because they lay outside their clip, which
    /// marks where a run of paint operations starts in [`Self::culled_since`].
    pub(crate) fn clipped_away(&self) -> usize {
        self.culled.len()
    }

    /// What this frame left out whole from the count `start` on.
    pub(crate) fn culled_since(&self, start: usize) -> &[Culled] {
        &self.culled[start..]
    }

    /// Notes something an element left out because it lay outside its clip, as text does with
    /// glyphs, among the primitives clipped away.
    pub(crate) fn note_clipped_away(&mut self, culled: Culled) {
        self.culled.push(culled);
    }

    /// How many lines of glyphs this frame drew, which marks where a run of paint operations
    /// starts in [`Self::shown_since`].
    pub(crate) fn shown_count(&self) -> usize {
        self.shown.len()
    }

    /// How far the glyphs of the lines drawn from the count `start` on reach.
    pub(crate) fn shown_since(&self, start: usize) -> &[Shown] {
        &self.shown[start..]
    }

    /// Notes how far the glyphs of a line just drawn reach.
    pub(crate) fn note_shown(&mut self, shown: Shown) {
        self.shown.push(shown);
    }

    /// What a replay that moves the paint operations `range` has to know about them, with
    /// `culled` what they left out whole, `outer` the device mask they were painted inside and
    /// `visible` the window in device pixels.
    pub(crate) fn footprint(
        &self,
        range: Range<usize>,
        culled: &[Culled],
        outer: Bounds<ScaledPixels>,
        visible: Bounds<ScaledPixels>,
    ) -> Footprint {
        let mut footprint = Footprint::default();
        for culled in culled {
            footprint.cull(culled, outer);
        }
        for operation in &self.paint_operations[range] {
            match operation {
                PaintOperation::Primitive(primitive) | PaintOperation::Dormant(primitive) => {
                    match primitive {
                        Primitive::Path(_) | Primitive::Surface(_) | Primitive::NativeView(_) => {
                            footprint.fixed = true;
                        }
                        Primitive::Backdrop(backdrop) => {
                            footprint.include_backdrop(
                                backdrop.content_mask.bounds,
                                outer,
                                visible,
                            );
                        }
                        primitive => {
                            let solid = matches!(
                                primitive,
                                Primitive::Quad(quad) if quad.background.as_solid().is_some()
                            );
                            footprint.include(
                                primitive
                                    .transformation()
                                    .transform_bounds(*primitive.bounds()),
                                primitive.content_mask().bounds,
                                outer,
                                solid,
                            )
                        }
                    }
                }
                PaintOperation::StartFilter(bounds, _, content_mask, _) => {
                    footprint.include(*bounds, *content_mask, outer, true);
                    footprint.edged = footprint
                        .edged
                        .map(|(edged, _)| (edged, [f32::INFINITY; 2]));
                }
                PaintOperation::StartLayer(_)
                | PaintOperation::EndLayer
                | PaintOperation::EndFilter
                | PaintOperation::StartSpan(..)
                | PaintOperation::EndSpan
                | PaintOperation::StartGroup(_)
                | PaintOperation::EndGroup => {}
            }
        }
        footprint
    }

    /// Notes the history at the current paint operation index, so a later frame can replay
    /// from here with the orders this frame gives out.
    pub(crate) fn mark(&mut self) {
        let index = self.paint_operations.len();
        if self.marks.last().is_none_or(|(last, _)| *last < index) {
            self.marks.push((index, self.history));
        }
    }

    pub fn push_layer(&mut self) {
        self.open_layer(None);
    }

    /// Opens a paint layer, settled on `key` when a replay that keeps its orders knows how the
    /// layer went into the tree in an earlier frame.
    fn open_layer(&mut self, key: Option<LayerKey>) {
        self.record(TreeEvent::PushLayer, Bounds::default());
        let direct = key.is_some() && self.layer_stack.is_empty();
        self.layer_stack.push(self.layers.len());
        let start = self.paint_operations.len();
        self.layers.push_back(match key {
            Some(key) => Layer {
                start,
                primitives: SmallVec::new(),
                bounds: key.bounds,
                max_kind: key.max_kind,
                max_shared_kind: key.max_shared_kind,
                has_native_view: false,
                known: Some(key.order),
                direct,
            },
            None => Layer {
                start,
                primitives: SmallVec::new(),
                bounds: Bounds::default(),
                max_kind: PrimitiveKind::Shadow,
                max_shared_kind: PrimitiveKind::NativeView,
                has_native_view: false,
                known: None,
                direct,
            },
        });
        self.paint_operations.push(PaintOperation::StartLayer(None));
    }

    pub fn pop_layer(&mut self) {
        self.record(TreeEvent::PopLayer, Bounds::default());
        self.layer_stack.pop();
        let outermost = match self.layer_stack.is_empty() {
            true => self.layers.front().map(|layer| layer.start),
            false => None,
        };
        if self.layer_stack.is_empty() {
            while let Some(layer) = self.layers.pop_front() {
                self.insert_layer(layer);
            }
        }
        self.paint_operations.push(PaintOperation::EndLayer);
        if let Some(start) = outermost {
            self.layered.push(start..self.paint_operations.len());
        }
    }

    /// Gives a closed layer its order and its primitives that order, in the scene and in the
    /// paint operations a later frame may replay with their orders kept.
    fn insert_layer(&mut self, layer: Layer) {
        if layer.primitives.is_empty() {
            return;
        }
        if layer.has_native_view {
            self.insert_layer_around_native_views(layer);
            return;
        }
        self.record(
            TreeEvent::Insert(layer.max_kind, layer.max_shared_kind),
            layer.bounds,
        );
        let order = match layer.known {
            Some(order) => {
                self.primitive_bounds
                    .insert_known(layer.bounds, order, layer.max_kind);
                order
            }
            None => {
                self.primitive_bounds
                    .insert(layer.bounds, layer.max_kind, layer.max_shared_kind)
            }
        };
        self.paint_operations[layer.start] = PaintOperation::StartLayer(Some(LayerKey {
            bounds: layer.bounds,
            order,
            max_kind: layer.max_kind,
            max_shared_kind: layer.max_shared_kind,
        }));
        if layer.direct {
            return;
        }
        self.order_layered(layer.primitives.into_iter().flatten(), order);
    }

    /// Gives the paint operations at `indices` the order of the layer they were painted in, and
    /// copies them into the lists of their kinds.
    fn order_layered(&mut self, indices: impl IntoIterator<Item = usize>, order: DrawOrder) {
        let mut operations = std::mem::take(&mut self.paint_operations);
        for index in indices {
            if let PaintOperation::Primitive(primitive) = &mut operations[index] {
                primitive.set_order(order);
                self.push_primitive(primitive, order);
            }
        }
        self.paint_operations = operations;
    }

    /// Inserts a layer that a native view was painted in.
    ///
    /// A layer's primitives share one place in the drawing order, where they
    /// are drawn by kind and not in the order they were painted. A native
    /// view erases what is drawn before it, so the layer is inserted in parts:
    /// what was painted before each view, the view, and what was painted after.
    fn insert_layer_around_native_views(&mut self, layer: Layer) {
        let mut part = Vec::new();
        for index in layer.primitives.into_iter().flatten() {
            let PaintOperation::Primitive(primitive) = &self.paint_operations[index] else {
                continue;
            };
            if primitive.kind() == PrimitiveKind::NativeView {
                self.insert_layer_part(std::mem::take(&mut part));
                self.insert_layer_part(vec![index]);
            } else {
                part.push(index);
            }
        }
        self.insert_layer_part(part);
    }

    fn insert_layer_part(&mut self, indices: Vec<usize>) {
        let Some(&first_index) = indices.first() else {
            return;
        };
        let PaintOperation::Primitive(first) = &self.paint_operations[first_index] else {
            return;
        };
        let mut bounds = first.reached_bounds(first.clipped_bounds());
        let mut max_kind = PrimitiveKind::Shadow;
        let mut max_shared_kind = PrimitiveKind::NativeView;
        for &index in &indices {
            if let PaintOperation::Primitive(primitive) = &self.paint_operations[index] {
                let kind = primitive.kind();
                bounds = bounds.join(&primitive.reached_bounds(primitive.clipped_bounds()));
                max_kind = max_kind.max(kind);
                max_shared_kind = max_shared_kind.min(kind.max_shared_kind());
            }
        }
        self.record(TreeEvent::Insert(max_kind, max_shared_kind), bounds);
        let order = self
            .primitive_bounds
            .insert(bounds, max_kind, max_shared_kind);
        self.order_layered(indices, order);
    }

    /// Starts a layer that is drawn offscreen, put through the given filter, and composited back.
    ///
    /// The layer claims a range of orders nothing outside it can share, above everything painted
    /// before it, while its contents order among themselves the way they would anywhere else, so
    /// a quad still covers an image painted before it. Only what is painted later over the area
    /// the layer lands on goes above the range. The rest keeps the order it would have had
    /// without the layer, so a backdrop beside a pressed button blurs what it always did.
    ///
    /// No paint layer may be open, since its primitives get their orders only once it closes,
    /// after this layer. gpui opens paint layers only around a line of text.
    pub fn push_filter(
        &mut self,
        source_bounds: Bounds<ScaledPixels>,
        transform_origin: Point<ScaledPixels>,
        content_mask: Bounds<ScaledPixels>,
        filter: Filter,
    ) {
        debug_assert!(
            self.layer_stack.is_empty(),
            "a filtered layer opened inside a paint layer"
        );
        self.record(TreeEvent::Open, Bounds::default());
        let start = self.primitive_bounds.open();
        let mut destination_bounds =
            scale_bounds_around(source_bounds, transform_origin, filter.scale);
        destination_bounds.origin += filter.translate;
        self.effects.push(LayerEffect {
            start,
            end: DrawOrder::MAX,
            source_bounds,
            transform_origin,
            destination_bounds,
            content_mask,
            filter,
            parent: self.effect_stack.last().copied(),
        });
        self.effect_stack.push(self.effects.len() - 1);
        self.paint_operations.push(PaintOperation::StartFilter(
            source_bounds,
            transform_origin,
            content_mask,
            filter,
        ));
    }

    pub fn pop_filter(&mut self) {
        if let Some(index) = self.effect_stack.pop() {
            let footprint = self.effects[index].destination_clip();
            self.record(TreeEvent::Close, footprint);
            self.effects[index].end = self.primitive_bounds.close(footprint);
        }
        self.paint_operations.push(PaintOperation::EndFilter);
    }

    /// Opens a group, which paints what follows until [`Scene::pop_group`] above everything painted
    /// before it and then holds a fixed run of orders, so whatever is painted after it gets the
    /// orders it would get whatever the group holds. `footprint` is where the group's contents
    /// stay, the device mask they are painted under. A view that redraws alone every frame
    /// paints into a group, so the cached views around it keep their orders as they replay. No
    /// paint layer may be open.
    pub(crate) fn push_group(&mut self, footprint: Bounds<ScaledPixels>) {
        debug_assert!(
            self.layer_stack.is_empty(),
            "a group opened inside a paint layer"
        );
        self.groups.push(OpenGroup {
            history: self.history,
            footprint,
            reach: None,
        });
        self.primitive_bounds.open_group();
        self.paint_operations
            .push(PaintOperation::StartGroup(footprint));
    }

    /// Closes the innermost group. The history goes on from where it was when the group opened,
    /// with the group in place of everything inside it. Contents that reached past the group's
    /// footprint widen it, which keeps every later order right but makes the history differ.
    pub(crate) fn pop_group(&mut self) {
        if let Some(group) = self.groups.pop() {
            let footprint = match group.reach {
                Some(reach) if !holds(group.footprint, reach) => group.footprint.join(&reach),
                _ => group.footprint,
            };
            let (span, reserved) = self.primitive_bounds.close_group(footprint, GROUP_SPAN);
            self.history = group.history;
            self.record(TreeEvent::Group(span, reserved), footprint);
        }
        self.paint_operations.push(PaintOperation::EndGroup);
    }

    /// Starts a named span. Everything painted until [`Scene::pop_span`] can be found again under
    /// `id`, in this scene and in the next one that replays it.
    pub fn push_span(&mut self, id: SpanId, bounds: Bounds<Pixels>) {
        self.paint_operations
            .push(PaintOperation::StartSpan(id, bounds));
        self.span_stack
            .push((id, self.paint_operations.len(), bounds));
    }

    pub fn pop_span(&mut self) {
        if let Some((id, start, bounds)) = self.span_stack.pop() {
            let operations = start..self.paint_operations.len();
            self.spans.insert(id, PaintSpan { operations, bounds });
        }
        self.paint_operations.push(PaintOperation::EndSpan);
    }

    /// The bounds the span `id` was given, when this scene holds one.
    pub fn span(&self, id: SpanId) -> Option<Bounds<Pixels>> {
        self.spans.get(&id).map(|span| span.bounds)
    }

    /// Paints what `prev_scene` painted in its span `id` again, under the same name, with the
    /// alpha of every colour scaled by `fade`. Spans nested in it lose their names. Returns
    /// whether `prev_scene` held the span.
    pub fn replay_span(&mut self, id: SpanId, prev_scene: &Scene, fade: f32) -> bool {
        let Some(span) = prev_scene.spans.get(&id) else {
            return false;
        };
        self.push_span(id, span.bounds);
        // A span pushed by hand can open a layer or a filter it does not close, or close one
        // it did not open. The replay keeps count, so it never closes the caller's and never
        // leaves one of its own open. A paint layer opens only inside a filter, so the layers
        // left open close first.
        let (mut layers, mut filters, mut groups) = (0usize, 0usize, 0usize);
        for operation in &prev_scene.paint_operations[span.operations.clone()] {
            match operation {
                PaintOperation::Primitive(primitive) => {
                    let primitive = primitive.clone().faded(fade);
                    match prev_scene.animated_sprite(&primitive) {
                        Some((sprite, animation)) => self.insert_animated_sprite(sprite, animation),
                        None => self.insert_primitive(primitive),
                    }
                }
                PaintOperation::StartLayer(_) => {
                    layers += 1;
                    self.push_layer();
                }
                PaintOperation::EndLayer if layers > 0 => {
                    layers -= 1;
                    self.pop_layer();
                }
                PaintOperation::StartFilter(bounds, transform_origin, content_mask, filter) => {
                    filters += 1;
                    self.push_filter(*bounds, *transform_origin, *content_mask, *filter);
                }
                PaintOperation::EndFilter if filters > 0 => {
                    filters -= 1;
                    self.pop_filter();
                }
                PaintOperation::Dormant(primitive) => self
                    .paint_operations
                    .push(PaintOperation::Dormant(primitive.clone())),
                PaintOperation::StartGroup(footprint) => {
                    groups += 1;
                    self.push_group(*footprint);
                }
                PaintOperation::EndGroup if groups > 0 => {
                    groups -= 1;
                    self.pop_group();
                }
                PaintOperation::EndLayer
                | PaintOperation::EndFilter
                | PaintOperation::EndGroup
                | PaintOperation::StartSpan(..)
                | PaintOperation::EndSpan => {}
            }
        }
        for _ in 0..layers {
            self.pop_layer();
        }
        for _ in 0..groups {
            self.pop_group();
        }
        for _ in 0..filters {
            self.pop_filter();
        }
        self.pop_span();
        true
    }

    /// The draw order of a batch's first primitive.
    pub fn batch_order(&self, batch: &PrimitiveBatch) -> DrawOrder {
        match batch {
            PrimitiveBatch::Shadows(range) => self.shadows[range.start].order,
            PrimitiveBatch::Backdrops(range) => self.backdrops[range.start].order,
            PrimitiveBatch::Quads(range) => self.quads[range.start].order,
            PrimitiveBatch::Shaders { range, .. } => self.shaders[range.start].order,
            PrimitiveBatch::Paths(range) => self.paths[range.start].order,
            PrimitiveBatch::Underlines(range) => self.underlines[range.start].order,
            PrimitiveBatch::MonochromeSprites { range, .. } => {
                self.monochrome_sprites[range.start].order
            }
            PrimitiveBatch::SubpixelSprites { range, .. } => {
                self.subpixel_sprites[range.start].order
            }
            PrimitiveBatch::PolychromeSprites { range, .. } => {
                self.polychrome_sprites[range.start].order
            }
            PrimitiveBatch::Surfaces(range) => self.surfaces[range.start].order,
            PrimitiveBatch::NativeViews(range) => self.native_views[range.start].order,
        }
    }

    /// The innermost layer a primitive drawn at the given order belongs to, if any.
    ///
    /// Membership is a range rather than an exact order: elements open stacking layers of their
    /// own inside a filtered subtree, and their primitives carry those orders instead.
    pub fn filtered(&self, order: DrawOrder) -> Option<usize> {
        let after = self.effects.partition_point(|layer| layer.start <= order);
        (0..after)
            .rev()
            .find(|index| self.effects[*index].end > order)
    }

    /// A layer and everything that encloses it, outermost first.
    pub fn filter_chain(&self, index: usize) -> Vec<usize> {
        let mut chain = vec![index];
        let mut walk = self.effects[index].parent;
        while let Some(parent) = walk {
            chain.push(parent);
            walk = self.effects[parent].parent;
        }
        chain.reverse();
        chain
    }
    pub fn insert_primitive(&mut self, primitive: impl Into<Primitive>) {
        self.try_insert_primitive(primitive.into());
    }

    /// Returns whether the primitive was kept, rather than clipped away.
    fn try_insert_primitive(&mut self, mut primitive: Primitive) -> bool {
        let clipped_bounds = primitive.clipped_bounds();
        if self.asleep || (clipped_bounds.is_empty() && self.dormant > 0) {
            self.paint_operations
                .push(PaintOperation::Dormant(primitive));
            return false;
        }
        if clipped_bounds.is_empty() {
            let mask = primitive.content_mask().bounds;
            let bounds = primitive
                .transformation()
                .transform_bounds(*primitive.bounds());
            self.culled.push(Culled::new(bounds, bounds, mask, mask));
            return false;
        }

        let kind = primitive.kind();
        if !self.add_to_layer(primitive.reached_bounds(clipped_bounds), kind) {
            let reach = self.record_insert(&primitive, clipped_bounds);
            let order = match reach {
                // A backdrop never paints over the backdrops it only reaches, so it blurs in one
                // batch with them, as a haze of strips does.
                Some(reach) => self.primitive_bounds.insert_reaching(
                    clipped_bounds,
                    reach,
                    kind,
                    kind.max_shared_kind(),
                    PrimitiveKind::Backdrop,
                ),
                None => self
                    .primitive_bounds
                    .insert(clipped_bounds, kind, kind.max_shared_kind()),
            };
            primitive.set_order(order);
            self.push_primitive(&primitive, order);
        }
        self.paint_operations
            .push(PaintOperation::Primitive(primitive));
        true
    }

    /// Inserts the pieces of one shape at one order between them, the one the highest piece
    /// needs, so whatever lies under any piece draws before all of them.
    pub(crate) fn insert_as_one<P: Into<Primitive>>(
        &mut self,
        pieces: impl IntoIterator<Item = P>,
    ) {
        // The innermost open paint layer already gives everything in it one order.
        let layered = self.layer_stack.is_empty();
        if layered {
            self.push_layer();
        }
        for piece in pieces {
            self.insert_primitive(piece);
        }
        if layered {
            self.pop_layer();
        }
    }

    /// Inserts a primitive replayed from a scene whose history matched this one's where the
    /// replay began, with the order it was drawn at there.
    #[inline]
    fn keep_primitive(&mut self, primitive: &Primitive) {
        let index = self.paint_operations.len();
        if let Some(layer) = self
            .layer_stack
            .last()
            .and_then(|index| self.layers.get_mut(*index))
            && let Some(order) = layer.known
        {
            let direct = layer.direct;
            Self::extend_layer(layer, index);
            if direct {
                self.push_primitive(primitive, order);
            }
            self.paint_operations
                .push(PaintOperation::Primitive(primitive.clone()));
            return;
        }
        let clipped_bounds = primitive.clipped_bounds();
        let kind = primitive.kind();
        let order = primitive.order();
        if !self.add_to_layer(primitive.reached_bounds(clipped_bounds), kind) {
            let reach = self.record_insert(&primitive, clipped_bounds);
            self.primitive_bounds
                .insert_known(clipped_bounds, order, kind);
            if let Some(reach) = reach {
                self.primitive_bounds.insert_read(reach, order);
            }
            self.push_primitive(primitive, order);
        }
        self.paint_operations
            .push(PaintOperation::Primitive(primitive.clone()));
    }

    /// Inserts a dormant primitive a replay moved where it shows, as a render there would, and
    /// keeps it dormant where it is still clipped away.
    fn wake(&mut self, primitive: Primitive) {
        match primitive.clipped_bounds().is_empty() {
            true => self
                .paint_operations
                .push(PaintOperation::Dormant(primitive)),
            false => self.insert_primitive(primitive),
        }
    }

    /// Adds the primitive that becomes the next paint operation to the innermost open paint
    /// layer, or returns false when none is open.
    fn add_to_layer(&mut self, clipped_bounds: Bounds<ScaledPixels>, kind: PrimitiveKind) -> bool {
        let index = self.paint_operations.len();
        let Some(layer) = self
            .layer_stack
            .last()
            .and_then(|index| self.layers.get_mut(*index))
        else {
            return false;
        };
        layer.bounds = layer.bounds.join(&clipped_bounds);
        layer.max_kind = layer.max_kind.max(kind);
        layer.max_shared_kind = layer.max_shared_kind.min(kind.max_shared_kind());
        layer.has_native_view |= kind == PrimitiveKind::NativeView;
        Self::extend_layer(layer, index);
        true
    }

    /// Counts the paint operation at `index` among the layer's primitives.
    fn extend_layer(layer: &mut Layer, index: usize) {
        match layer.primitives.last_mut() {
            Some(range) if range.end == index => range.end += 1,
            _ => layer.primitives.push(index..index + 1),
        }
    }

    /// Copies `primitive` at `order` into the list of its kind, the one place the renderers read
    /// it from. Taking it by reference spares a replay the copies a move through here costs.
    fn push_primitive(&mut self, primitive: &Primitive, order: DrawOrder) {
        match primitive {
            Primitive::Shadow(shadow) => self.shadows.push(Shadow { order, ..*shadow }),
            Primitive::Backdrop(backdrop) => self.backdrops.push(Backdrop { order, ..*backdrop }),
            Primitive::Quad(quad) => self.quads.push(Quad { order, ..*quad }),
            Primitive::Shader(shader) => self.shaders.push(ShaderQuad { order, ..*shader }),
            Primitive::Path(path) => {
                let mut path = path.clone();
                path.order = order;
                self.paths.push(path);
            }
            Primitive::Underline(underline) => self.underlines.push(Underline {
                order,
                ..*underline
            }),
            Primitive::MonochromeSprite(sprite) => self
                .monochrome_sprites
                .push(MonochromeSprite { order, ..*sprite }),
            Primitive::SubpixelSprite(sprite) => self
                .subpixel_sprites
                .push(SubpixelSprite { order, ..*sprite }),
            Primitive::PolychromeSprite(sprite) => self
                .polychrome_sprites
                .push(PolychromeSprite { order, ..*sprite }),
            Primitive::Surface(surface) => {
                let mut surface = surface.clone();
                surface.order = order;
                self.surfaces.push(surface);
            }
            Primitive::NativeView(native_view) => self.native_views.push(PaintNativeView {
                order,
                ..*native_view
            }),
        }
    }

    /// Paints the operations `range` of `prev_scene` again. When this scene's history matches
    /// the one `prev_scene` marked at `range.start`, every primitive keeps the order it had
    /// there, which is the order a fresh insert would give it, and the bounds tree skips its
    /// searches. The history covers open filters and layers too, so a match holds inside them.
    pub fn replay(&mut self, range: Range<usize>, prev_scene: &Scene) {
        self.replay_with(range, prev_scene, None);
    }

    /// Paints the operations `range` of `prev_scene` again, moved by `shift`. Moved primitives
    /// land in new places of the bounds tree, so none of them keeps its order.
    pub(crate) fn replay_moved(&mut self, range: Range<usize>, prev_scene: &Scene, shift: &Shift) {
        self.replay_with(range, prev_scene, Some(shift));
    }

    fn replay_with(&mut self, range: Range<usize>, prev_scene: &Scene, shift: Option<&Shift>) {
        if let Some(shift) = shift
            && self.replay_run(range.clone(), prev_scene, shift)
        {
            return;
        }
        let first_mark = prev_scene
            .marks
            .partition_point(|(index, _)| *index < range.start);
        // Inside an open paint layer every primitive takes the layer's order when it closes,
        // which the history does not foresee, so nothing there keeps its order.
        let keep = shift.is_none()
            && self.layer_stack.is_empty()
            && prev_scene.marks.get(first_mark) == Some(&(range.start, self.history));
        // A paint layer gets its order when the outermost one closes, so a layer keeps its
        // order only when the replay opens every layer around it and closes it again.
        let layers_kept = keep && prev_scene.closes_its_layers(&range);
        let mut marks = prev_scene.marks[first_mark..]
            .iter()
            .map(|(index, _)| *index)
            .peekable();
        let has_animations = !prev_scene.animations.is_empty();
        for (index, operation) in (range.start..).zip(&prev_scene.paint_operations[range]) {
            // A cached view nested in this range may be replayed alone next frame, so the
            // marks inside it move along with what they mark.
            if marks.next_if_eq(&index).is_some() {
                self.mark();
            }
            match operation {
                PaintOperation::Primitive(primitive) => {
                    if has_animations
                        && let Some((sprite, animation)) = prev_scene.animated_sprite(primitive)
                    {
                        match (keep, shift) {
                            (true, _) => self.keep_animated_sprite(sprite, animation),
                            (false, None) => self.insert_animated_sprite(sprite, animation),
                            (false, Some(shift)) => self.insert_animated_sprite(
                                shift.sprite(sprite),
                                animation.moved(shift.logical),
                            ),
                        }
                    } else {
                        match (keep, shift) {
                            (true, _) => self.keep_primitive(primitive),
                            (false, None) => self.insert_primitive(primitive.clone()),
                            (false, Some(shift)) => {
                                self.insert_primitive(shift.primitive(primitive.clone()))
                            }
                        }
                    }
                }
                PaintOperation::Dormant(primitive) => match shift {
                    None => self
                        .paint_operations
                        .push(PaintOperation::Dormant(primitive.clone())),
                    Some(shift) => self.wake(shift.primitive(primitive.clone())),
                },
                PaintOperation::StartLayer(key) => match layers_kept {
                    true => self.open_layer(*key),
                    false => self.push_layer(),
                },
                PaintOperation::EndLayer => self.pop_layer(),
                PaintOperation::StartFilter(bounds, transform_origin, content_mask, filter) => {
                    match shift {
                        None => {
                            self.push_filter(*bounds, *transform_origin, *content_mask, *filter)
                        }
                        Some(shift) => self.push_filter(
                            shift.bounds(*bounds),
                            *transform_origin + shift.device,
                            shift.mask(*content_mask),
                            shift.filter(*filter),
                        ),
                    }
                }
                PaintOperation::EndFilter => self.pop_filter(),
                PaintOperation::StartGroup(footprint) => match shift {
                    None => self.push_group(*footprint),
                    Some(shift) => self.push_group(shift.mask(*footprint)),
                },
                PaintOperation::EndGroup => self.pop_group(),
                PaintOperation::StartSpan(id, bounds) => match shift {
                    None => self.push_span(*id, *bounds),
                    Some(shift) => {
                        self.push_span(*id, Bounds::new(bounds.origin + shift.logical, bounds.size))
                    }
                },
                PaintOperation::EndSpan => self.pop_span(),
            }
        }
    }

    /// Records a primitive going into the bounds tree at `clipped_bounds`, with how far around
    /// them it reads when it reads past them, and returns that reach.
    fn record_insert(
        &mut self,
        primitive: &Primitive,
        clipped_bounds: Bounds<ScaledPixels>,
    ) -> Option<Bounds<ScaledPixels>> {
        let kind = primitive.kind();
        self.record(
            TreeEvent::Insert(kind, kind.max_shared_kind()),
            clipped_bounds,
        );
        let reach = primitive.reach(clipped_bounds);
        if let Some(reach) = reach {
            self.record(TreeEvent::Reach, reach);
        }
        reach
    }

    /// Paints the operations `range` of `prev_scene` moved by `shift` as one run, or returns
    /// false having painted nothing when the range holds a filter or a primitive a move cannot
    /// carry, or lay inside a paint layer. Each primitive and paint layer keeps its distance in
    /// order from the lowest one of the run, and the run starts where one search of the bounds
    /// tree over all of it says. Every pair of overlapping primitives then keeps the order the
    /// paint gave it, which is all the frame's pixels depend on, while the tree takes the run as
    /// one box at its highest order instead of an insert per primitive.
    fn replay_run(&mut self, range: Range<usize>, prev_scene: &Scene, shift: &Shift) -> bool {
        if !self.layer_stack.is_empty() {
            return false;
        }
        // Primitives painted in a layer that was open around the run share its order, which
        // tells nothing of their own.
        let layered = prev_scene
            .layered
            .partition_point(|layer| layer.end <= range.start);
        if prev_scene
            .layered
            .get(layered)
            .is_some_and(|layer| layer.start < range.start)
        {
            return false;
        }
        let has_animations = !prev_scene.animations.is_empty();
        let mut run = std::mem::take(&mut self.run);
        run.clear();
        let mut culled = SmallVec::<[Culled; 4]>::new();
        // The bounds each paint layer's own primitives reach once moved, by the layer's place
        // among the layers of the run, and the layers open around the primitive in hand.
        let mut layers = SmallVec::<[Option<Bounds<ScaledPixels>>; 8]>::new();
        let mut open = SmallVec::<[usize; 4]>::new();
        let mut bounds: Option<Bounds<ScaledPixels>> = None;
        let (mut lowest, mut highest) = (DrawOrder::MAX, 0);
        // What the run's lowest primitives may share an order with: what all of them may.
        let mut lowest_shared = PrimitiveKind::Shadow;
        let refuse = |this: &mut Self, run| {
            this.run = run;
            false
        };
        for (index, operation) in (range.start..).zip(&prev_scene.paint_operations[range.clone()]) {
            let primitive = match operation {
                PaintOperation::Primitive(primitive) => primitive,
                // One the move brings into view goes in where a render would put it, which
                // the run's orders cannot tell.
                PaintOperation::Dormant(primitive) => {
                    match shift.clipped_bounds(primitive).is_empty() {
                        true => continue,
                        false => return refuse(self, run),
                    }
                }
                PaintOperation::StartLayer(_) => {
                    open.push(layers.len());
                    layers.push(None);
                    continue;
                }
                PaintOperation::EndLayer => {
                    if open.pop().is_none() {
                        return refuse(self, run);
                    }
                    continue;
                }
                PaintOperation::StartSpan(..)
                | PaintOperation::EndSpan
                | PaintOperation::StartGroup(_)
                | PaintOperation::EndGroup => continue,
                PaintOperation::StartFilter(..) | PaintOperation::EndFilter => {
                    return refuse(self, run);
                }
            };
            let plain = !matches!(
                primitive.kind(),
                PrimitiveKind::Backdrop
                    | PrimitiveKind::Shader
                    | PrimitiveKind::Path
                    | PrimitiveKind::Surface
                    | PrimitiveKind::NativeView
            );
            if !plain || (has_animations && prev_scene.animated_sprite(primitive).is_some()) {
                return refuse(self, run);
            }
            let clipped = shift.clipped_bounds(primitive);
            if clipped.is_empty() {
                if self.dormant == 0 {
                    let moved = shift.primitive(primitive.clone());
                    let mask = moved.content_mask().bounds;
                    let whole = moved.transformation().transform_bounds(*moved.bounds());
                    culled.push(Culled::new(whole, whole, mask, mask));
                }
                continue;
            }
            let join = |bounds: Option<Bounds<ScaledPixels>>| {
                Some(bounds.map_or(clipped, |bounds| bounds.join(&clipped)))
            };
            bounds = join(bounds);
            if let Some(&layer) = open.last() {
                layers[layer] = join(layers[layer]);
            }
            let (order, shared) = (primitive.order(), primitive.kind().max_shared_kind());
            if run.is_empty() || order < lowest {
                (lowest, lowest_shared) = (order, shared);
            } else if order == lowest {
                lowest_shared = lowest_shared.min(shared);
            }
            highest = highest.max(order);
            run.push(index);
        }
        if !open.is_empty() {
            return refuse(self, run);
        }
        let start = match bounds {
            None => 0,
            Some(bounds) => {
                let start = self.primitive_bounds.run_start(bounds, lowest_shared);
                match start.filter(|start| {
                    self.primitive_bounds
                        .clear_of_layers(*start, start + (highest - lowest))
                }) {
                    Some(start) => start,
                    None => return refuse(self, run),
                }
            }
        };
        self.culled.extend(culled);

        let first_mark = prev_scene
            .marks
            .partition_point(|(index, _)| *index < range.start);
        let mut marks = prev_scene.marks[first_mark..]
            .iter()
            .map(|(index, _)| *index)
            .peekable();
        // A cached view nested in the run never finds its orders kept next frame, since they
        // were given out for the whole run, which no history before its own start tells.
        let sealed = self.history.rotate_left(17) ^ RUN_SEAL;
        let mut primitives = run.drain(..).peekable();
        let mut top_kind = PrimitiveKind::Shadow;
        let mut layer = 0;
        let mut outermost = None;
        let mut depth = 0usize;
        for (index, operation) in (range.start..).zip(&prev_scene.paint_operations[range.clone()]) {
            if marks.next_if_eq(&index).is_some() {
                match index == range.start {
                    true => self.mark(),
                    false => {
                        let at = self.paint_operations.len();
                        if self.marks.last().is_none_or(|(last, _)| *last < at) {
                            self.marks.push((at, sealed));
                        }
                    }
                }
            }
            match operation {
                PaintOperation::Dormant(primitive) => self
                    .paint_operations
                    .push(PaintOperation::Dormant(shift.primitive(primitive.clone()))),
                PaintOperation::Primitive(primitive) => {
                    // A primitive the move clipped away is left out, or kept dormant inside a
                    // movable view.
                    if primitives.next_if_eq(&index).is_none() {
                        if self.dormant > 0 {
                            self.paint_operations
                                .push(PaintOperation::Dormant(shift.primitive(primitive.clone())));
                        }
                        continue;
                    }
                    let mut primitive = shift.primitive(primitive.clone());
                    let order = start + (primitive.order() - lowest);
                    if order == start + (highest - lowest) {
                        top_kind = top_kind.max(primitive.kind());
                    }
                    primitive.set_order(order);
                    self.push_primitive(&primitive, order);
                    self.paint_operations
                        .push(PaintOperation::Primitive(primitive));
                }
                PaintOperation::StartLayer(key) => {
                    if depth == 0 {
                        outermost = Some(self.paint_operations.len());
                    }
                    depth += 1;
                    // A layer the move clipped away whole goes in nowhere, as one painted
                    // empty does.
                    let key = key.zip(layers[layer]).map(|(key, bounds)| LayerKey {
                        bounds,
                        order: start + (key.order - lowest),
                        ..key
                    });
                    layer += 1;
                    self.paint_operations.push(PaintOperation::StartLayer(key));
                }
                PaintOperation::EndLayer => {
                    depth -= 1;
                    self.paint_operations.push(PaintOperation::EndLayer);
                    if depth == 0
                        && let Some(start) = outermost.take()
                    {
                        self.layered.push(start..self.paint_operations.len());
                    }
                }
                PaintOperation::StartSpan(id, bounds) => {
                    self.push_span(*id, Bounds::new(bounds.origin + shift.logical, bounds.size))
                }
                PaintOperation::EndSpan => self.pop_span(),
                // The run goes in as one box above all it holds, so a group inside it orders
                // nothing and only travels along.
                PaintOperation::StartGroup(footprint) => self
                    .paint_operations
                    .push(PaintOperation::StartGroup(shift.mask(*footprint))),
                PaintOperation::EndGroup => self.paint_operations.push(PaintOperation::EndGroup),
                PaintOperation::StartFilter(..) | PaintOperation::EndFilter => {}
            }
        }
        drop(primitives);
        self.run = run;
        if let Some(bounds) = bounds {
            let top = start + (highest - lowest);
            self.record(TreeEvent::Run(top, top_kind), bounds);
            self.primitive_bounds.insert_known(bounds, top, top_kind);
        }
        true
    }

    /// Whether every paint layer the operations `range` open closes inside it, and none of them
    /// closes a layer opened before it: no outermost layer reaches across either end.
    fn closes_its_layers(&self, range: &Range<usize>) -> bool {
        let cut = |at: usize| {
            let after = self.layered.partition_point(|layer| layer.end <= at);
            self.layered
                .get(after)
                .is_some_and(|layer| layer.start < at)
        };
        !cut(range.start) && !cut(range.end)
    }

    /// Folds one event into the history, and the bounds it put into the tree into the reach of
    /// the innermost open group.
    fn record(&mut self, event: TreeEvent, bounds: Bounds<ScaledPixels>) {
        if let Some(group) = self.groups.last_mut()
            && !matches!(
                event,
                TreeEvent::PushLayer | TreeEvent::PopLayer | TreeEvent::Open
            )
            && !bounds.is_empty()
        {
            group.reach = Some(group.reach.map_or(bounds, |reach| reach.join(&bounds)));
        }
        let pair = |a: ScaledPixels, b: ScaledPixels| {
            (u64::from(a.0.to_bits()) << 32) | u64::from(b.0.to_bits())
        };
        for word in [
            event.word(),
            pair(bounds.origin.x, bounds.origin.y),
            pair(bounds.size.width, bounds.size.height),
        ] {
            self.history = (self.history.rotate_left(5) ^ word).wrapping_mul(HISTORY_SEED);
        }
    }

    pub fn finish(&mut self) {
        debug_assert!(self.layer_stack.is_empty(), "unbalanced scene layers");
        self.span_stack.clear();
        // A layer that never closed would otherwise swallow everything painted after it.
        for index in self.effect_stack.drain(..) {
            log::warn!("scene: a filtered layer was left open");
            self.effects[index].end = self.effects[index].start;
        }
        let keys = &mut std::mem::take(&mut self.sort_keys);
        sort_in_place(&mut self.shadows, keys, |shadow| (shadow.order, 0));
        sort_in_place(&mut self.backdrops, keys, |backdrop| (backdrop.order, 0));
        sort_in_place(&mut self.quads, keys, |quad| (quad.order, 0));
        sort_in_place(&mut self.shaders, keys, |shader| {
            (shader.order, shader.shader.0)
        });
        self.paths.sort_by_key(|path| path.order);
        sort_in_place(&mut self.underlines, keys, |underline| (underline.order, 0));
        sort_in_place(&mut self.monochrome_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.subpixel_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.polychrome_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        self.sort_keys = std::mem::take(keys);
        self.surfaces.sort_by_key(|surface| surface.order);
        self.native_views
            .sort_by_key(|native_view| native_view.order);
        self.keep_first_painted_native_views();

        // Sorting moved the sprites, so animations learn where theirs ended up.
        if !self.animations.is_empty() {
            for (index, sprite) in self.monochrome_sprites.iter().enumerate() {
                if let Some(animation) = self.animations.get_mut(sprite.animation.0 as usize) {
                    animation.sprite_index = index;
                }
            }
        }
    }

    /// Drops every occurrence of a native view but the one painted first,
    /// because a platform view can only be in one place.
    ///
    /// That is the occurrence whose hitbox takes the view's mouse input. It
    /// isn't always the first in the drawing order, which depends on what each
    /// occurrence overlaps.
    fn keep_first_painted_native_views(&mut self) {
        let native_views = &self.native_views;
        let is_repeated = native_views.iter().enumerate().any(|(index, native_view)| {
            native_views[..index]
                .iter()
                .any(|earlier| earlier.id == native_view.id)
        });
        if !is_repeated {
            return;
        }
        let mut first_painted: Vec<(NativeViewId, HitboxId)> = Vec::new();
        for operation in &self.paint_operations {
            if let PaintOperation::Primitive(Primitive::NativeView(native_view)) = operation
                && !first_painted.iter().any(|(id, _)| *id == native_view.id)
            {
                first_painted.push((native_view.id, native_view.hitbox_id));
            }
        }
        self.native_views
            .retain(|native_view| first_painted.contains(&(native_view.id, native_view.hitbox_id)));
    }

    #[cfg_attr(
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(any(feature = "x11", feature = "wayland"))
        ),
        allow(dead_code)
    )]
    pub fn batches(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        BatchIterator {
            layered: {
                // A layer whose contents were clipped away holds nothing to redirect, so it does
                // not get to split a batch.
                let mut edges: Vec<DrawOrder> = self
                    .effects
                    .iter()
                    .filter(|layer| layer.end > layer.start + 1)
                    .flat_map(|layer| [layer.start, layer.end])
                    .collect();
                edges.sort_unstable();
                edges
            },
            shadows_start: 0,
            shadows_iter: self.shadows.iter().peekable(),
            backdrops_start: 0,
            backdrops_iter: self.backdrops.iter().peekable(),
            quads_start: 0,
            quads_iter: self.quads.iter().peekable(),
            shaders_start: 0,
            shaders_iter: self.shaders.iter().peekable(),
            paths_start: 0,
            paths_iter: self.paths.iter().peekable(),
            underlines_start: 0,
            underlines_iter: self.underlines.iter().peekable(),
            monochrome_sprites_start: 0,
            monochrome_sprites_iter: self.monochrome_sprites.iter().peekable(),
            subpixel_sprites_start: 0,
            subpixel_sprites_iter: self.subpixel_sprites.iter().peekable(),
            polychrome_sprites_start: 0,
            polychrome_sprites_iter: self.polychrome_sprites.iter().peekable(),
            surfaces_start: 0,
            surfaces_iter: self.surfaces.iter().peekable(),
            native_views_start: 0,
            native_views_iter: self.native_views.iter().peekable(),
        }
    }
}

/// Sorts small `(key, index)` pairs instead of the primitives themselves, then moves each
/// primitive into place once. Primitives are large, so a comparison sort that shuffles them
/// directly spends most of its time copying. Ties keep insertion order, as `sort_by_key`
/// does, because the index is part of what is sorted.
fn sort_in_place<T: Copy>(
    primitives: &mut [T],
    sort_keys: &mut SortKeys,
    key: impl Fn(&T) -> (u32, u32),
) {
    // The keys are read once, for the check and the sort both, since the primitives are
    // large and reading them is most of the work when they are already in order.
    let keys = &mut sort_keys.keys;
    keys.clear();
    let mut sorted = true;
    let mut last = 0;
    keys.extend(primitives.iter().enumerate().map(|(index, primitive)| {
        let (major, minor) = key(primitive);
        let joined = (major as u64) << 32 | minor as u64;
        sorted &= joined >= last;
        last = joined;
        (joined, index as u32)
    }));
    if sorted {
        return;
    }
    sort_keys.sort();
    let keys = &mut sort_keys.keys;

    // `keys[target].1` is the source index for `target`. Follow each cycle of that
    // permutation, marking visited slots by pointing them at themselves.
    for start in 0..primitives.len() {
        if keys[start].1 as usize == start {
            continue;
        }
        let displaced = primitives[start];
        let mut target = start;
        loop {
            let source = keys[target].1 as usize;
            keys[target].1 = target as u32;
            if source == start {
                primitives[target] = displaced;
                break;
            }
            primitives[target] = primitives[source];
            target = source;
        }
    }
}

/// Whether `inner` lies inside `outer`.
fn holds(outer: Bounds<ScaledPixels>, inner: Bounds<ScaledPixels>) -> bool {
    inner.origin.x >= outer.origin.x
        && inner.origin.y >= outer.origin.y
        && inner.origin.x + inner.size.width <= outer.origin.x + outer.size.width
        && inner.origin.y + inner.size.height <= outer.origin.y + outer.size.height
}

/// Sort keys of one kind of primitive with the buffers a radix sort of them needs, kept from
/// frame to frame.
#[derive(Default)]
struct SortKeys {
    /// Each primitive's key, its major key in the high half, with its index.
    keys: Vec<(u64, u32)>,
    /// The keys packed into the bits they use, with their indices, and the buffer each radix
    /// pass scatters them into.
    packed: Vec<(u32, u32)>,
    scattered: Vec<(u32, u32)>,
}

impl SortKeys {
    /// Below this many keys a comparison sort is cheaper than the radix passes.
    const RADIX_MIN: usize = 128;

    /// Sorts the keys by key, then by index. That is the order `sort_unstable` gives, since no
    /// two indices are equal, and a stable radix sort over the indices in rising order gives it
    /// too. The radix sort runs over the bits the largest major and minor keys use, in two
    /// passes for keys of up to 22 bits.
    fn sort(&mut self) {
        let len = self.keys.len();
        if len < Self::RADIX_MIN {
            self.keys.sort_unstable();
            return;
        }
        let (major_max, minor_max) = self
            .keys
            .iter()
            .fold((0u32, 0u32), |(major, minor), (key, _)| {
                (major.max((key >> 32) as u32), minor.max(*key as u32))
            });
        let minor_bits = u32::BITS - minor_max.leading_zeros();
        let bits = minor_bits + (u32::BITS - major_max.leading_zeros());
        if bits > u32::BITS {
            self.keys.sort_unstable();
            return;
        }
        let pack = |key: u64| (((key >> 32) << minor_bits) | (key & u64::from(u32::MAX))) as u32;
        self.packed.clear();
        self.packed
            .extend(self.keys.iter().map(|(key, index)| (pack(*key), *index)));
        self.scattered.clear();
        self.scattered.resize(len, (0, 0));
        // As few passes of at most 11 bits as cover the key, of equal width.
        let passes = bits.div_ceil(11);
        let width = bits.div_ceil(passes.max(1));
        let mask = (1u32 << width) - 1;
        let mut starts = [0u32; 1 << 11];
        let starts = &mut starts[..1 << width];
        for pass in 0..passes {
            let shift = pass * width;
            starts.fill(0);
            for (key, _) in &self.packed {
                starts[((key >> shift) & mask) as usize] += 1;
            }
            let mut sum = 0;
            for start in starts.iter_mut() {
                let count = *start;
                *start = sum;
                sum += count;
            }
            for entry in &self.packed {
                let digit = ((entry.0 >> shift) & mask) as usize;
                self.scattered[starts[digit] as usize] = *entry;
                starts[digit] += 1;
            }
            std::mem::swap(&mut self.packed, &mut self.scattered);
        }
        for (key, (_, index)) in self.keys.iter_mut().zip(&self.packed) {
            key.1 = *index;
        }
    }
}

/// Whether renderers draw opaque quads front to back in a depth pre-pass before the rest.
/// The fork leaves it off, since its offscreen layer, blur and backdrop passes have no depth
/// attachment. With it off a filled quad is painted whole and no shader culls opaque rectangles.
pub const DEPTH_PREPASS: bool = false;

/// The depth step between consecutive quads in a frame with `quad_count` quads.
pub fn quad_depth_scale(quad_count: usize) -> f32 {
    let denominator = (quad_count.min((1 << 24) - 1) + 1).next_power_of_two();
    1.0 / denominator as f32
}

/// Maps a quad's index in [`Scene::quads`] to depth, with greater values closer.
pub fn quad_depth(quad_id: u32, scale: f32) -> f32 {
    ((quad_id + 1) as f32 * scale).min(1.0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
pub(crate) enum PrimitiveKind {
    Shadow,
    Backdrop,
    #[default]
    Quad,
    Shader,
    Path,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Surface,
    NativeView,
}

impl PrimitiveKind {
    /// We guarantee that overlapping primitives are drawn in paint order.
    /// But, to improve GPU draw batching, the renderer sorts primitives that
    /// share a draw order by kind, then by atlas texture, and only then in
    /// paint order. So, a primitive can only share the draw order of the
    /// topmost primitive it overlaps if that primitive's kind is at most the
    /// one returned here. Otherwise, it needs a new draw order. A backdrop shares only
    /// with shadows, so everything it overlaps, another backdrop included, is drawn before it
    /// blurs. A custom shader shares at most with a quad, since shaders sharing an order are
    /// sorted by their id rather than in paint order.
    fn max_shared_kind(self) -> Self {
        match self {
            Self::Backdrop => Self::Shadow,
            Self::Shader => Self::Quad,
            Self::MonochromeSprite => Self::Underline,
            Self::SubpixelSprite => Self::MonochromeSprite,
            Self::PolychromeSprite => Self::SubpixelSprite,
            kind => kind,
        }
    }
}

pub(crate) enum PaintOperation {
    Primitive(Primitive),
    /// A primitive a movable view painted clipped away, or a glyph its line left out, kept in
    /// the paint operations without going into the scene. A replay that moves it to where it
    /// shows inserts it as a render there would.
    Dormant(Primitive),
    /// A paint layer opens, with how it went into the tree once it closed.
    StartLayer(Option<LayerKey>),
    EndLayer,
    StartFilter(
        Bounds<ScaledPixels>,
        Point<ScaledPixels>,
        Bounds<ScaledPixels>,
        Filter,
    ),
    EndFilter,
    StartSpan(SpanId, Bounds<Pixels>),
    EndSpan,
    /// A group opens, given these bounds. See [`Scene::push_group`].
    StartGroup(Bounds<ScaledPixels>),
    EndGroup,
}

/// A run of primitives that is drawn offscreen, put through [`Effect`], and composited back.
#[derive(Clone, Copy, Debug, PartialEq)]
#[expect(missing_docs)]
pub struct LayerEffect {
    /// The order the layer opened at. Everything it contains is drawn between this and `end`.
    pub start: DrawOrder,
    /// The order the layer closed at.
    pub end: DrawOrder,
    /// The area of the untransformed offscreen source, including blur reach.
    pub source_bounds: Bounds<ScaledPixels>,
    /// The center of the element's original bounds, before adding blur reach.
    pub transform_origin: Point<ScaledPixels>,
    /// The source bounds after applying the layer scale and translation.
    pub destination_bounds: Bounds<ScaledPixels>,
    /// The parent content mask that was in force when the layer opened.
    pub content_mask: Bounds<ScaledPixels>,
    pub filter: Filter,
    /// The enclosing layer, if this one is nested.
    pub parent: Option<usize>,
}

impl LayerEffect {
    /// The transformed destination area after clipping to the parent content mask.
    pub fn destination_clip(&self) -> Bounds<ScaledPixels> {
        self.destination_bounds.intersect(&self.content_mask)
    }

    /// The destination span rounded out to whole pixels when a transform made it fractional.
    pub fn destination_scissor_bounds(
        &self,
        destination_span: Bounds<ScaledPixels>,
    ) -> Bounds<ScaledPixels> {
        if !self.filter.transforms() {
            return destination_span;
        }

        Bounds::from_corners(
            point(
                ScaledPixels(destination_span.origin.x.0.floor()),
                ScaledPixels(destination_span.origin.y.0.floor()),
            ),
            point(
                ScaledPixels(destination_span.bottom_right().x.0.ceil()),
                ScaledPixels(destination_span.bottom_right().y.0.ceil()),
            ),
        )
    }

    /// The source area the blur passes need to update.
    ///
    /// Unscaled layers retain the previous clipped processing area. A transformed layer must keep
    /// its whole source because the destination clip is in a different coordinate space.
    pub fn blur_bounds(&self, destination_span: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        if self.filter.transforms() {
            self.source_bounds
        } else {
            destination_span
        }
    }

    /// The part of a frame `frame` large that the blur of this layer reads, as corners from the
    /// top left. Where the parent content mask cuts into the layer, the blur stops at the cut as
    /// it stops at the frame's edges, so a layer that runs on past a clip does not darken towards
    /// the empty texels the clip left. A transformed layer reads the whole frame.
    pub fn blur_reach(&self, frame: Size<ScaledPixels>) -> Bounds<ScaledPixels> {
        let whole = Bounds::new(Point::default(), frame);
        if self.filter.transforms() {
            return whole;
        }
        let (layer, mask) = (self.destination_bounds, self.content_mask);
        let cut = |mask: ScaledPixels, inside: bool, edge: ScaledPixels| match inside {
            true => mask,
            false => edge,
        };
        Bounds::from_corners(
            point(
                cut(mask.left(), mask.left() > layer.left(), whole.left()),
                cut(mask.top(), mask.top() > layer.top(), whole.top()),
            ),
            point(
                cut(mask.right(), mask.right() < layer.right(), whole.right()),
                cut(
                    mask.bottom(),
                    mask.bottom() < layer.bottom(),
                    whole.bottom(),
                ),
            ),
        )
    }

    /// Whether adjacent sibling layers may share one composite operation.
    pub fn can_merge_with(&self, next: &Self) -> bool {
        self.filter == next.filter
            && self.parent == next.parent
            && !next.filter.masks()
            && !self.filter.transforms()
    }
}

/// What a layer does to its contents on the way back into the frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Filter {
    /// The standard deviation of the blur, in scaled pixels.
    pub blur: f32,
    /// How far the contents fade out at the top edge, in scaled pixels.
    pub fade_top: f32,
    /// How far the contents fade out at the bottom edge, in scaled pixels.
    pub fade_bottom: f32,
    /// How far the contents fade out at the left edge, in scaled pixels.
    pub fade_left: f32,
    /// How far the contents fade out at the right edge, in scaled pixels.
    pub fade_right: f32,
    /// Uniform compositor scale around the layer's transform origin.
    pub scale: f32,
    /// Compositor translation in scaled pixels.
    pub translate: Point<ScaledPixels>,
    /// The element bounds the contents are clipped to when `corners` rounds any corner, in
    /// scaled pixels and before the layer's transform.
    pub clip: Bounds<ScaledPixels>,
    /// The radius of each corner of `clip`. All zero leaves the layer unclipped.
    pub corners: Corners<ScaledPixels>,
    /// How far the corners of `clip` are smoothed towards a squircle, from 0 to 1, as on a quad.
    pub corner_smoothing: f32,
}

/// The widest blur, as a standard deviation in scaled pixels, that runs as a gaussian at full
/// resolution. Anything wider goes through [`Pyramid`], whose first level halves the image.
pub const GAUSSIAN_SIGMA: f32 = 4.;

/// How far a gaussian pass reads to either side, in texels, before its weights stop mattering.
pub const GAUSSIAN_REACH: f32 = 3.;

/// How many times a pyramid blur can halve the image. The gaussian at the deepest level spreads
/// up to four of its texels, so six reach a standard deviation of about 250 scaled pixels.
pub const BLUR_LEVELS: usize = 6;

/// The spread a gaussian at the deepest level of a pyramid starts from, in its texels. It takes
/// the fewest levels that leave the gaussian at least this wide, since a narrower one leaves the
/// level's texel grid showing through the passes back up.
const PYRAMID_SPREAD: f32 = 2.;

/// The variance a pass down adds, in squared texels of the level it reads: four bilinear taps,
/// one on each corner around the texel it writes, average the four by four texels under it.
pub const DOWN_VARIANCE: f32 = 1.25;

/// The variance a pass up adds, in squared texels of the level it reads: four bilinear taps half
/// a texel out on each diagonal, a box of one texel on top of the bilinear tent.
const UP_VARIANCE: f32 = 1. / 6. + 1. / 4.;

/// How a renderer blurs by a given standard deviation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlurPasses {
    /// Two separable gaussian passes at full resolution, across and then down, with this
    /// standard deviation in scaled pixels.
    Gaussian(f32),
    /// A gaussian at a level of a pyramid.
    Pyramid(Pyramid),
}

impl BlurPasses {
    /// The source margin needed around a clipped blur.
    pub fn source_margin(self) -> ScaledPixels {
        ScaledPixels(match self {
            Self::Gaussian(sigma) => (sigma * GAUSSIAN_REACH).ceil() + 1.,
            Self::Pyramid(pyramid) => pyramid.source_margin(),
        })
    }

    /// The blur that spreads a point as far as a gaussian of standard deviation `sigma`, in
    /// scaled pixels.
    pub fn for_sigma(sigma: f32) -> Self {
        match sigma <= GAUSSIAN_SIGMA {
            true => Self::Gaussian(sigma.max(0.)),
            false => Self::Pyramid(Pyramid::for_sigma(sigma)),
        }
    }
}

/// A wide blur. It halves the image `levels` times, blurs the deepest level with a separable
/// gaussian, and grows it back level by level to full size, so its cost barely grows with the
/// radius. Every pass is separable, so the blur stays round, and the gaussian carries most of
/// the spread, so it keeps the gaussian's soft falloff. A dual Kawase blur spread a point into
/// a square or a diamond depending on its radius, and stopping a level short of full size showed
/// the deepest level's texels as a grid of soft squares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pyramid {
    /// How many times the image is halved, at least one.
    pub levels: usize,
    /// The standard deviation of the gaussian at the deepest level, in its texels. The passes
    /// down and up add the rest of the spread.
    pub sigma: f32,
}

impl Pyramid {
    /// The passes that spread a point as far as a gaussian of standard deviation `sigma`, in
    /// scaled pixels. A radius past the deepest level is capped there.
    pub fn for_sigma(sigma: f32) -> Self {
        let sigma = sigma.max(GAUSSIAN_SIGMA);
        let levels = ((sigma / PYRAMID_SPREAD).log2().floor() as usize).clamp(1, BLUR_LEVELS);
        // Every pass adds its variance, scaled by the size of the texels it reads. What the
        // gaussian leaves to them it does not have to spread itself.
        let added: f32 = (1..=levels)
            .map(|level| {
                DOWN_VARIANCE * (1u32 << (2 * (level - 1))) as f32
                    + UP_VARIANCE * (1u32 << (2 * level)) as f32
            })
            .sum();
        let deepest = (1u32 << levels) as f32;
        let rest = (sigma * sigma - added).max(0.);
        Self {
            levels,
            sigma: (rest.sqrt() / deepest).min(PYRAMID_SPREAD * 2.),
        }
    }

    /// How far the gaussian reads past a texel, in texels of the deepest level.
    fn spread(&self) -> f32 {
        (self.sigma * GAUSSIAN_REACH).ceil() + 1.
    }

    /// How far around the clip, in scaled pixels of the frame, the pass up into `level` has to
    /// write, so the passes up after it read only texels it wrote. Level zero gets a pixel more
    /// than the clip for the sample that composites it.
    pub fn up_margin(&self, level: usize) -> f32 {
        // the pass into level `k - 1` reads two texels of level `k` out
        1. + 2. * ((2u32 << level) - 2) as f32
    }

    /// How far around the clip the pass down the deepest level, the second half of the gaussian,
    /// has to write.
    pub fn along_margin(&self) -> f32 {
        let deepest = (1u32 << self.levels) as f32;
        self.up_margin(self.levels - 1) + 2. * deepest
    }

    /// How far around the clip the pass across the deepest level, the first half of the
    /// gaussian, has to write.
    pub fn across_margin(&self) -> f32 {
        self.along_margin() + self.spread() * (1u32 << self.levels) as f32
    }

    /// How far around the clip the pass down into `level` has to write. The deepest level feeds
    /// the gaussian, and every shallower one the pass down below it. The passes up write into
    /// the same levels afterwards, but only once the passes down are done with them.
    pub fn down_margin(&self, level: usize) -> f32 {
        // the gaussian reads its spread out of the deepest level, and the pass into level
        // `k + 1` two texels of level `k`
        let deepest = (1u32 << self.levels) as f32;
        let below: f32 = (level + 1..=self.levels)
            .map(|deeper| (1u32 << deeper) as f32)
            .sum();
        self.across_margin() + self.spread() * deepest + below
    }

    /// How far around the clip the source has to hold what lies under it, which is what the
    /// first pass down reads.
    pub fn source_margin(&self) -> f32 {
        self.down_margin(0)
    }
}

impl Default for Filter {
    fn default() -> Self {
        Self {
            blur: 0.0,
            fade_top: 0.0,
            fade_bottom: 0.0,
            fade_left: 0.0,
            fade_right: 0.0,
            scale: 1.0,
            translate: Point::default(),
            clip: Bounds::default(),
            corners: Corners::default(),
            corner_smoothing: 0.0,
        }
    }
}

impl Filter {
    /// Whether the layer changes its contents at all.
    pub fn is_noop(&self) -> bool {
        self.blur <= 0. && !self.masks() && !self.transforms()
    }

    /// Whether the layer is clipped to rounded corners on its way back.
    pub fn rounds(&self) -> bool {
        self.corners.top_left.0 > 0.
            || self.corners.top_right.0 > 0.
            || self.corners.bottom_right.0 > 0.
            || self.corners.bottom_left.0 > 0.
    }

    /// Whether the layer goes back through a mask, for an edge fade or rounded corners.
    pub fn masks(&self) -> bool {
        self.fades() || self.rounds()
    }

    /// Whether the layer has to go through the blur passes.
    pub fn blurs(&self) -> bool {
        self.blur > 0.
    }

    /// Whether the layer is masked on its way back.
    pub fn fades(&self) -> bool {
        self.fade_top > 0. || self.fade_bottom > 0. || self.fade_left > 0. || self.fade_right > 0.
    }

    /// Whether the layer is transformed while it is composited.
    pub fn scales(&self) -> bool {
        self.scale != 1.0
    }

    /// Whether the layer is translated while it is composited.
    pub fn translates(&self) -> bool {
        self.translate != Point::default()
    }

    /// Whether the layer is transformed while it is composited.
    pub fn transforms(&self) -> bool {
        self.scales() || self.translates()
    }
}

pub(crate) fn scale_bounds_around(
    bounds: Bounds<ScaledPixels>,
    origin: Point<ScaledPixels>,
    scale: f32,
) -> Bounds<ScaledPixels> {
    let scaled_x = |value: ScaledPixels| ScaledPixels(origin.x.0 + (value.0 - origin.x.0) * scale);
    let scaled_y = |value: ScaledPixels| ScaledPixels(origin.y.0 + (value.0 - origin.y.0) * scale);

    Bounds::from_corners(
        point(scaled_x(bounds.origin.x), scaled_y(bounds.origin.y)),
        point(
            scaled_x(bounds.bottom_right().x),
            scaled_y(bounds.bottom_right().y),
        ),
    )
}

#[cfg(test)]
mod layer_filter_tests {
    use super::*;
    use crate::{bounds, size};

    fn rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        bounds(
            point(ScaledPixels(x), ScaledPixels(y)),
            size(ScaledPixels(width), ScaledPixels(height)),
        )
    }

    fn origin(x: f32, y: f32) -> Point<ScaledPixels> {
        point(ScaledPixels(x), ScaledPixels(y))
    }

    fn filter(scale: f32) -> Filter {
        Filter {
            scale,
            ..Default::default()
        }
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 0.0001,
            "expected {expected}, got {actual}"
        );
    }

    fn assert_bounds_close(actual: Bounds<ScaledPixels>, expected: Bounds<ScaledPixels>) {
        assert_close(actual.origin.x.0, expected.origin.x.0);
        assert_close(actual.origin.y.0, expected.origin.y.0);
        assert_close(actual.size.width.0, expected.size.width.0);
        assert_close(actual.size.height.0, expected.size.height.0);
    }

    #[test]
    fn filter_scale_participates_in_noop_detection() {
        assert!(Filter::default().is_noop());
        assert!(filter(1.0).is_noop());
        assert!(!filter(0.99).is_noop());

        let translated = Filter {
            translate: origin(0.25, -0.75),
            ..Default::default()
        };
        assert!(!translated.is_noop());
        assert!(translated.transforms());
    }

    #[test]
    fn fractional_translation_moves_only_the_destination() {
        let source = rect(10.0, 20.0, 100.0, 40.0);
        let mut scene = Scene::default();
        scene.push_filter(
            source,
            origin(60.0, 40.0),
            rect(0.0, 0.0, 200.0, 100.0),
            Filter {
                translate: origin(0.25, -0.75),
                ..Default::default()
            },
        );
        scene.pop_filter();

        assert_eq!(scene.effects[0].source_bounds, source);
        assert_bounds_close(
            scene.effects[0].destination_bounds,
            rect(10.25, 19.25, 100.0, 40.0),
        );
    }

    #[test]
    fn center_based_scaling_keeps_the_origin_fixed() {
        let source = rect(10.0, 20.0, 100.0, 40.0);
        let transform_origin = origin(60.0, 40.0);
        let destination = scale_bounds_around(source, transform_origin, 0.99);

        assert_bounds_close(destination, rect(10.5, 20.2, 99.0, 39.6));
        assert_bounds_close(
            Bounds::centered_at(destination.center(), destination.size),
            destination,
        );
        assert_eq!(destination.center(), transform_origin);
    }

    #[test]
    fn fractional_scale_preserves_subpixel_destination_bounds() {
        let destination =
            scale_bounds_around(rect(4.25, 8.5, 137.0, 53.0), origin(72.75, 35.0), 0.9973);

        assert_close(destination.origin.x.0, 4.43495);
        assert_close(destination.origin.y.0, 8.57155);
        assert_close(destination.size.width.0, 136.6301);
        assert_close(destination.size.height.0, 52.8569);
    }

    #[test]
    fn layer_effect_separates_source_destination_and_parent_clip() {
        let source = rect(10.0, 20.0, 100.0, 40.0);
        let content_mask = rect(20.0, 10.0, 80.0, 80.0);
        let mut scene = Scene::default();
        scene.push_filter(source, origin(60.0, 40.0), content_mask, filter(1.1));
        scene.pop_filter();

        let effect = scene.effects[0];
        assert_eq!(effect.source_bounds, source);
        assert_eq!(effect.transform_origin, origin(60.0, 40.0));
        assert_bounds_close(effect.destination_bounds, rect(5.0, 18.0, 110.0, 44.0));
        assert_bounds_close(effect.destination_clip(), rect(20.0, 18.0, 80.0, 44.0));
        assert_eq!(effect.blur_bounds(effect.destination_clip()), source);

        let fractional_span = rect(20.25, 18.75, 79.5, 43.5);
        assert_eq!(
            effect.destination_scissor_bounds(fractional_span),
            rect(20.0, 18.0, 80.0, 45.0)
        );
    }

    #[test]
    fn nested_effects_keep_their_parent_and_geometry() {
        let mut scene = Scene::default();
        scene.push_filter(
            rect(0.0, 0.0, 200.0, 100.0),
            origin(100.0, 50.0),
            rect(0.0, 0.0, 300.0, 200.0),
            filter(0.99),
        );
        scene.push_filter(
            rect(20.0, 10.0, 50.0, 30.0),
            origin(45.0, 25.0),
            rect(0.0, 0.0, 200.0, 100.0),
            filter(0.9973),
        );
        scene.pop_filter();
        scene.pop_filter();

        assert_eq!(scene.effects[0].parent, None);
        assert_eq!(scene.effects[1].parent, Some(0));
        assert_eq!(scene.filter_chain(1), vec![0, 1]);
        assert_eq!(scene.effects[1].transform_origin, origin(45.0, 25.0));
    }

    #[test]
    fn scene_replay_restores_scaled_layer_effects() {
        let mut previous = Scene::default();
        previous.push_filter(
            rect(10.0, 20.0, 100.0, 40.0),
            origin(60.0, 40.0),
            rect(0.0, 0.0, 120.0, 80.0),
            Filter {
                blur: 3.0,
                fade_top: 2.0,
                scale: 0.9973,
                ..Default::default()
            },
        );
        previous.pop_filter();

        let mut replayed = Scene::default();
        replayed.replay(0..previous.len(), &previous);

        assert_eq!(replayed.effects, previous.effects);
    }

    #[test]
    fn transformed_sibling_layers_cannot_merge() {
        let bounds = rect(0.0, 0.0, 100.0, 50.0);
        let content_mask = rect(0.0, 0.0, 500.0, 500.0);
        let mut scene = Scene::default();
        scene.push_filter(bounds, origin(50.0, 25.0), content_mask, filter(0.99));
        scene.pop_filter();
        scene.push_filter(bounds, origin(150.0, 25.0), content_mask, filter(0.99));
        scene.pop_filter();

        assert!(!scene.effects[0].can_merge_with(&scene.effects[1]));

        let mut unscaled = scene.effects;
        unscaled[0].filter.scale = 1.0;
        unscaled[1].filter.scale = 1.0;
        assert!(unscaled[0].can_merge_with(&unscaled[1]));
    }

    #[test]
    fn a_closed_layer_lifts_only_what_is_painted_over_it() {
        let content_mask = rect(0.0, 0.0, 500.0, 500.0);
        let button = rect(100.0, 60.0, 20.0, 20.0);
        let mut scene = Scene::default();
        let row = quad_order(&mut scene, rect(0.0, 50.0, 500.0, 40.0));
        scene.push_filter(button, origin(110.0, 70.0), content_mask, filter(0.9));
        quad_order(&mut scene, button);
        scene.pop_filter();
        let layer = scene.effects[0];

        // A table head painted after the pressed row, above it, keeps the order it has with the
        // button at rest, so its backdrop still blurs before the row is drawn.
        let head = quad_order(&mut scene, rect(0.0, 10.0, 500.0, 30.0));
        assert!(head <= row, "head at {head}, row at {row}");
        assert!(scene.filtered(head).is_none());

        // What stacks on the head without sharing its order climbs past the layer's orders
        // rather than into them.
        let label = scene.primitive_bounds.insert(
            rect(10.0, 15.0, 40.0, 20.0),
            PrimitiveKind::Shadow,
            PrimitiveKind::Shadow,
        );
        assert!(
            label > layer.end,
            "label at {label}, layer ends at {}",
            layer.end
        );

        // What is painted over the button still lands above its layer.
        let over = quad_order(&mut scene, rect(105.0, 65.0, 5.0, 5.0));
        assert!(
            over > layer.end,
            "over at {over}, layer ends at {}",
            layer.end
        );
    }

    /// The orders of the primitives painted from paint operation `from` on.
    fn orders_from(scene: &Scene, from: usize) -> Vec<DrawOrder> {
        scene.paint_operations[from..]
            .iter()
            .filter_map(|operation| match operation {
                PaintOperation::Primitive(primitive) => Some(primitive.order()),
                _ => None,
            })
            .collect()
    }

    /// Paints a quad under a group holding `inside`, then two quads after the group, one over
    /// its footprint and one beside it over the first quad. Returns where the two begin.
    fn paint_around_group(scene: &mut Scene, inside: &[Bounds<ScaledPixels>]) -> usize {
        scene.insert_primitive(quad(rect(0.0, 0.0, 300.0, 300.0)));
        scene.push_group(rect(0.0, 0.0, 200.0, 200.0));
        for bounds in inside {
            scene.insert_primitive(quad(*bounds));
        }
        scene.pop_group();
        let after = scene.paint_operations.len();
        scene.insert_primitive(quad(rect(150.0, 150.0, 100.0, 100.0)));
        scene.insert_primitive(quad(rect(250.0, 0.0, 40.0, 40.0)));
        after
    }

    #[test]
    fn what_follows_a_group_orders_the_same_whatever_the_group_holds() {
        let mut few = Scene::default();
        let after_few = paint_around_group(&mut few, &[rect(10.0, 10.0, 20.0, 20.0)]);
        let stack: Vec<_> = (0..5)
            .map(|step| rect(100.0 + step as f32, 100.0, 90.0, 90.0))
            .collect();
        let mut many = Scene::default();
        let after_many = paint_around_group(&mut many, &stack);

        assert_eq!(few.history, many.history);
        assert_eq!(orders_from(&few, after_few), orders_from(&many, after_many));
        let inside = orders_from(&many, 0);
        let [under, group @ .., over, beside] = inside.as_slice() else {
            panic!("seven quads");
        };
        assert!(group.iter().all(|order| order > under));
        assert!(group.iter().all(|order| order < over));
        // Two quads that meet share an order, as they would with no group between them.
        assert_eq!(
            beside, under,
            "a quad beside the group orders as without it"
        );
    }

    #[test]
    fn a_group_whose_contents_reach_past_it_still_orders_what_meets_them_above() {
        let mut scene = Scene::default();
        let after = paint_around_group(&mut scene, &[rect(240.0, 10.0, 20.0, 20.0)]);
        let reaching = orders_from(&scene, 0)[1];
        let beside = orders_from(&scene, after)[1];
        assert!(beside > reaching, "{beside} over {reaching}");
    }

    /// Asks the scene's bounds tree for the order of a quad at `bounds`.
    fn quad_order(scene: &mut Scene, bounds: Bounds<ScaledPixels>) -> DrawOrder {
        scene
            .primitive_bounds
            .insert(bounds, PrimitiveKind::Quad, PrimitiveKind::Quad)
    }

    fn quad(bounds: Bounds<ScaledPixels>) -> Quad {
        Quad {
            order: 0,
            border_style: BorderStyle::default(),
            bounds,
            content_mask: ContentMask {
                bounds: rect(0.0, 0.0, 500.0, 500.0),
            },
            background: Background::default(),
            border_color: Hsla::default(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
            corner_smoothing: 0.0,
            pad: 0,
        }
    }

    fn underline(bounds: Bounds<ScaledPixels>) -> Underline {
        Underline {
            order: 0,
            pad: 0,
            bounds,
            content_mask: ContentMask {
                bounds: rect(0.0, 0.0, 500.0, 500.0),
            },
            color: Hsla::default(),
            thickness: ScaledPixels(1.0),
            wavy: false.into(),
        }
    }

    /// Paints three views the way a window does, marking the scene around each one, and
    /// returns their paint operation ranges. A view is painted live when `prev` is `None`,
    /// and otherwise replayed from the matching range of `prev`. The first view's middle
    /// primitive is an underline drawn at `moved`, so a quad over it takes a new order.
    fn paint_views(
        scene: &mut Scene,
        prev: Option<(&Scene, &[Range<usize>])>,
        moved: Bounds<ScaledPixels>,
        replay_first: bool,
    ) -> Vec<Range<usize>> {
        let content_mask = rect(0.0, 0.0, 500.0, 500.0);
        let views: [&dyn Fn(&mut Scene); 3] = [
            &|scene| {
                scene.insert_primitive(quad(rect(0.0, 0.0, 200.0, 100.0)));
                scene.insert_primitive(underline(moved));
                scene.insert_primitive(quad(rect(150.0, 50.0, 100.0, 100.0)));
            },
            &|scene| {
                scene.push_layer();
                scene.insert_primitive(quad(rect(100.0, 80.0, 120.0, 60.0)));
                scene.insert_primitive(quad(rect(110.0, 90.0, 20.0, 20.0)));
                scene.pop_layer();
                scene.insert_primitive(quad(rect(300.0, 0.0, 50.0, 50.0)));
            },
            &|scene| {
                scene.push_filter(
                    rect(120.0, 100.0, 80.0, 80.0),
                    origin(160.0, 140.0),
                    content_mask,
                    Filter {
                        blur: 4.0,
                        ..Default::default()
                    },
                );
                scene.insert_primitive(quad(rect(120.0, 100.0, 80.0, 80.0)));
                scene.insert_primitive(quad(rect(130.0, 110.0, 10.0, 10.0)));
                scene.pop_filter();
                scene.insert_primitive(quad(rect(0.0, 120.0, 400.0, 20.0)));
            },
        ];
        let mut ranges = Vec::new();
        for (index, view) in views.iter().enumerate() {
            scene.mark();
            let start = scene.len();
            match prev {
                Some((prev, ranges)) if index > 0 || replay_first => {
                    scene.replay(ranges[index].clone(), prev)
                }
                _ => view(scene),
            }
            ranges.push(start..scene.len());
        }
        scene.mark();
        ranges
    }

    /// Whether every pair of overlapping primitives draws in the order it was painted: the later
    /// one has a higher order, or the same order and a kind drawn no earlier.
    fn drawn_as_painted(scene: &Scene) -> bool {
        let painted: Vec<&Primitive> = scene
            .paint_operations
            .iter()
            .filter_map(|operation| match operation {
                PaintOperation::Primitive(primitive) => Some(primitive),
                _ => None,
            })
            .collect();
        painted.iter().enumerate().all(|(later, b)| {
            painted[..later].iter().all(|a| {
                !a.clipped_bounds().intersects(&b.clipped_bounds())
                    || a.order() < b.order()
                    || (a.order() == b.order() && a.kind() <= b.kind())
            })
        })
    }

    #[test]
    fn a_moved_replay_orders_its_run_as_painted_with_one_search() {
        let underline = |bounds| Underline {
            order: 0,
            pad: 0,
            bounds,
            content_mask: ContentMask {
                bounds: rect(0.0, 0.0, 500.0, 500.0),
            },
            color: Hsla::default(),
            thickness: ScaledPixels(1.0),
            wavy: PaddedBool32::default(),
        };
        let view = |scene: &mut Scene, dy: f32| {
            scene.insert_primitive(quad(rect(10.0, 10.0 + dy, 100.0, 20.0)));
            scene.insert_primitive(underline(rect(15.0, 15.0 + dy, 20.0, 2.0)));
            scene.insert_primitive(quad(rect(12.0, 12.0 + dy, 30.0, 10.0)));
            scene.insert_primitive(quad(rect(60.0, 12.0 + dy, 10.0, 10.0)));
            scene.push_layer();
            scene.insert_primitive(underline(rect(13.0, 13.0 + dy, 5.0, 2.0)));
            scene.insert_primitive(underline(rect(62.0, 14.0 + dy, 5.0, 2.0)));
            scene.pop_layer();
        };
        let ground = || quad(rect(0.0, 0.0, 200.0, 200.0));
        let over = || quad(rect(50.0, 0.0, 10.0, 200.0));

        let mut painted = Scene::default();
        painted.insert_primitive(ground());
        let start = painted.len();
        view(&mut painted, 0.0);
        let range = start..painted.len();
        painted.insert_primitive(over());

        let mask = rect(0.0, 0.0, 500.0, 500.0);
        let logical = Bounds::new(
            Point::default(),
            crate::size(crate::px(500.0), crate::px(500.0)),
        );
        let shift = Shift {
            logical: point(crate::px(0.0), crate::px(30.0)),
            device: point(ScaledPixels(0.0), ScaledPixels(30.0)),
            outer: (mask, mask),
            hitbox_outer: (logical, logical),
            visible: mask,
        };
        let mut replayed = Scene::default();
        replayed.insert_primitive(ground());
        let searches = replayed.primitive_bounds.searches;
        replayed.replay_moved(range, &painted, &shift);
        assert_eq!(replayed.primitive_bounds.searches, searches + 1);
        replayed.insert_primitive(over());

        let mut fresh = Scene::default();
        fresh.insert_primitive(ground());
        view(&mut fresh, 30.0);
        fresh.insert_primitive(over());

        let bounds = |scene: &Scene| {
            scene
                .paint_operations
                .iter()
                .filter_map(|operation| match operation {
                    PaintOperation::Primitive(primitive) => Some(primitive.clipped_bounds()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(bounds(&replayed), bounds(&fresh));
        assert!(drawn_as_painted(&fresh));
        assert!(drawn_as_painted(&replayed));
    }

    /// A backdrop clipped by the mask around its view cut to the window follows that mask when
    /// the view moves, as one spanning the mask around it does, and comes back cut to the window
    /// as painting it at the new place cuts it.
    #[test]
    fn a_moved_backdrop_follows_the_mask_around_its_view_cut_to_the_window() {
        // The frame runs 64 pixels past the bottom of a 400 pixel tall window.
        let outer = rect(0.0, 36.0, 300.0, 428.0);
        let visible = rect(0.0, 0.0, 300.0, 400.0);
        let backdrop = |y: f32| Backdrop {
            bounds: rect(20.0, y, 200.0, 32.0),
            content_mask: ContentMask {
                bounds: outer.intersect(&visible),
            },
            blur: 8.0,
            opacity: 1.0,
            ..Default::default()
        };
        let mut painted = Scene::default();
        let start = painted.len();
        painted.insert_primitive(backdrop(100.0));
        let range = start..painted.len();
        let footprint = painted.footprint(range, &[], outer, visible);
        assert_eq!(footprint.inner, [None, None]);
        assert_eq!(footprint.windowed, [false, true]);

        let logical = Bounds::new(
            Point::default(),
            crate::size(crate::px(300.0), crate::px(400.0)),
        );
        let shift = Shift {
            logical: point(crate::px(0.0), crate::px(-30.0)),
            device: point(ScaledPixels(0.0), ScaledPixels(-30.0)),
            outer: (outer, outer),
            hitbox_outer: (logical, logical),
            visible,
        };
        let Primitive::Backdrop(moved) = shift.primitive(Primitive::Backdrop(backdrop(100.0)))
        else {
            panic!("a moved backdrop stays a backdrop");
        };
        let fresh = backdrop(70.0);
        assert_eq!(moved.bounds, fresh.bounds);
        assert_eq!(moved.content_mask, fresh.content_mask);
    }

    /// The order of every primitive, in paint order.
    fn orders(scene: &Scene) -> Vec<DrawOrder> {
        scene
            .paint_operations
            .iter()
            .filter_map(|operation| match operation {
                PaintOperation::Primitive(primitive) => Some(primitive.order()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_replay_after_the_same_history_keeps_its_orders() {
        let at_rest = rect(10.0, 10.0, 30.0, 30.0);
        let mut painted = Scene::default();
        let ranges = paint_views(&mut painted, None, at_rest, false);

        let mut replayed = Scene::default();
        paint_views(&mut replayed, Some((&painted, &ranges)), at_rest, true);

        assert_eq!(orders(&replayed), orders(&painted));
        assert_eq!(replayed.effects, painted.effects);
        assert_eq!(replayed.history, painted.history);
        assert_eq!(replayed.marks, painted.marks);
        assert_eq!(replayed.primitive_bounds.searches, 0);
        assert_eq!(replayed.primitive_bounds.known_inserts, 8);
    }

    #[test]
    fn a_replay_after_a_changed_history_orders_afresh() {
        let at_rest = rect(10.0, 10.0, 30.0, 30.0);
        let moved = rect(105.0, 85.0, 100.0, 100.0);
        let mut painted = Scene::default();
        let ranges = paint_views(&mut painted, None, at_rest, false);

        let mut fresh = Scene::default();
        paint_views(&mut fresh, None, moved, false);
        assert_ne!(orders(&fresh), orders(&painted));

        let mut replayed = Scene::default();
        paint_views(&mut replayed, Some((&painted, &ranges)), moved, false);

        assert_eq!(orders(&replayed), orders(&fresh));
        assert_eq!(replayed.effects, fresh.effects);
        assert_eq!(replayed.marks, fresh.marks);
        assert_eq!(replayed.primitive_bounds.known_inserts, 0);
    }

    #[test]
    fn a_replay_after_a_quad_where_a_layer_was_orders_afresh() {
        let bounds = rect(40.0, 40.0, 100.0, 100.0);
        let paint = |scene: &mut Scene, prev: Option<(&Scene, Range<usize>)>, layer: bool| {
            match layer {
                true => scene.push_layer(),
                false => scene.insert_primitive(quad(bounds)),
            }
            scene.mark();
            let start = scene.len();
            match prev {
                Some((prev, range)) => scene.replay(range, prev),
                None => scene.insert_primitive(quad(rect(60.0, 60.0, 20.0, 20.0))),
            }
            let view = start..scene.len();
            scene.mark();
            if layer {
                scene.pop_layer();
            }
            view
        };
        let mut painted = Scene::default();
        let view = paint(&mut painted, None, true);

        let mut fresh = Scene::default();
        paint(&mut fresh, None, false);

        let mut replayed = Scene::default();
        paint(&mut replayed, Some((&painted, view)), false);

        assert_eq!(orders(&replayed), orders(&fresh));
        assert_eq!(replayed.primitive_bounds.known_inserts, 0);
    }

    #[test]
    fn a_kept_replay_of_nested_layers_draws_them_as_painted() {
        let view = |scene: &mut Scene| {
            scene.push_layer();
            scene.insert_primitive(quad(rect(0.0, 0.0, 10.0, 10.0)));
            scene.push_layer();
            scene.insert_primitive(quad(rect(5.0, 0.0, 10.0, 10.0)));
            scene.pop_layer();
            scene.insert_primitive(quad(rect(8.0, 0.0, 10.0, 10.0)));
            scene.pop_layer();
        };
        let mut painted = Scene::default();
        painted.mark();
        view(&mut painted);
        let range = 0..painted.len();
        painted.mark();

        let mut replayed = Scene::default();
        replayed.mark();
        replayed.replay(range, &painted);
        replayed.mark();

        // The nested layer shares its parent's order, so the quads draw in the order they went
        // into the scene, the parent's before the nested layer's.
        let quads = |scene: &Scene| {
            scene
                .quads
                .iter()
                .map(|quad| (quad.bounds, quad.order))
                .collect::<Vec<_>>()
        };
        assert_eq!(quads(&replayed), quads(&painted));
        assert_eq!(painted.quads[2].bounds, rect(5.0, 0.0, 10.0, 10.0));
        assert_eq!(replayed.history, painted.history);
        assert_eq!(replayed.primitive_bounds.searches, 0);
        assert_eq!(replayed.primitive_bounds.known_inserts, 2);
    }

    #[test]
    fn a_replay_inside_an_open_filter_keeps_its_orders() {
        let content_mask = rect(0.0, 0.0, 500.0, 500.0);
        let paint = |scene: &mut Scene, prev: Option<(&Scene, Range<usize>)>| {
            scene.insert_primitive(quad(rect(0.0, 0.0, 300.0, 300.0)));
            scene.push_filter(
                rect(20.0, 20.0, 200.0, 200.0),
                origin(120.0, 120.0),
                content_mask,
                Filter {
                    blur: 4.0,
                    ..Default::default()
                },
            );
            scene.insert_primitive(quad(rect(20.0, 20.0, 200.0, 200.0)));
            scene.mark();
            let start = scene.len();
            match prev {
                Some((prev, range)) => scene.replay(range, prev),
                None => {
                    scene.push_layer();
                    scene.insert_primitive(quad(rect(40.0, 40.0, 50.0, 50.0)));
                    scene.pop_layer();
                    scene.insert_primitive(quad(rect(60.0, 60.0, 100.0, 100.0)));
                }
            }
            let view = start..scene.len();
            scene.mark();
            scene.pop_filter();
            scene.insert_primitive(quad(rect(100.0, 100.0, 300.0, 50.0)));
            view
        };
        let mut painted = Scene::default();
        let view = paint(&mut painted, None);

        let mut replayed = Scene::default();
        paint(&mut replayed, Some((&painted, view)));

        assert_eq!(orders(&replayed), orders(&painted));
        assert_eq!(replayed.effects, painted.effects);
        assert_eq!(replayed.history, painted.history);
        assert_eq!(replayed.primitive_bounds.known_inserts, 2);
    }

    #[test]
    fn a_replayed_closed_layer_lifts_only_what_is_painted_over_it() {
        let content_mask = rect(0.0, 0.0, 500.0, 500.0);
        let button = rect(100.0, 60.0, 20.0, 20.0);
        let paint_layer = |scene: &mut Scene| {
            scene.push_filter(button, origin(110.0, 70.0), content_mask, filter(0.9));
            scene.insert_primitive(quad(button));
            scene.pop_filter();
        };
        let mut painted = Scene::default();
        painted.insert_primitive(quad(rect(0.0, 50.0, 500.0, 40.0)));
        painted.mark();
        let start = painted.len();
        paint_layer(&mut painted);
        let layer = start..painted.len();
        painted.mark();

        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0.0, 50.0, 500.0, 40.0)));
        scene.mark();
        scene.replay(layer, &painted);
        scene.mark();
        assert_eq!(scene.primitive_bounds.known_inserts, 1);
        assert_eq!(orders(&scene), orders(&painted));
        let row = scene.quads[0].order;
        let layer = scene.effects[0];

        let head = quad_order(&mut scene, rect(0.0, 10.0, 500.0, 30.0));
        assert!(head <= row, "head at {head}, row at {row}");
        assert!(scene.filtered(head).is_none());

        let label = scene.primitive_bounds.insert(
            rect(10.0, 15.0, 40.0, 20.0),
            PrimitiveKind::Shadow,
            PrimitiveKind::Shadow,
        );
        assert!(
            label > layer.end,
            "label at {label}, layer ends at {}",
            layer.end
        );

        let over = quad_order(&mut scene, rect(105.0, 65.0, 5.0, 5.0));
        assert!(
            over > layer.end,
            "over at {over}, layer ends at {}",
            layer.end
        );
    }

    #[test]
    fn backdrops_of_another_radius_blur_in_a_batch_of_their_own() {
        let content_mask = rect(0.0, 0.0, 500.0, 500.0);
        let mut scene = Scene::default();
        // A faint haze of thin strips along the top and a frosted menu further down, apart by
        // more than their blurs read, so nothing else orders between them.
        for (bounds, blur) in [
            (rect(0.0, 0.0, 500.0, 10.0), 1.0),
            (rect(0.0, 20.0, 500.0, 10.0), 1.0),
            (rect(300.0, 200.0, 150.0, 200.0), 8.0),
        ] {
            scene.insert_primitive(Backdrop {
                blur,
                opacity: 1.0,
                bounds,
                content_mask: ContentMask {
                    bounds: content_mask,
                },
                ..Default::default()
            });
        }
        scene.finish();

        let batches: Vec<_> = scene
            .batches()
            .map(|batch| match batch {
                PrimitiveBatch::Backdrops(range) => scene.backdrops[range]
                    .iter()
                    .map(|backdrop| backdrop.blur)
                    .collect::<Vec<_>>(),
                other => panic!("expected only backdrops, got {other:?}"),
            })
            .collect();
        assert_eq!(batches, vec![vec![1.0, 1.0], vec![8.0]]);
    }

    #[test]
    fn a_backdrop_draws_after_what_was_painted_within_its_blur_and_before_what_follows() {
        let content_mask = ContentMask {
            bounds: rect(0.0, 0.0, 500.0, 500.0),
        };
        let mut scene = Scene::default();
        // A row just under a frosted header, which blurs it in along its lower edge, and a quad
        // painted after the header just under it, which the blur must not read.
        scene.insert_primitive(quad(rect(0.0, 0.0, 500.0, 500.0)));
        scene.insert_primitive(quad(rect(0.0, 104.0, 500.0, 20.0)));
        scene.insert_primitive(Backdrop {
            blur: 4.0,
            opacity: 1.0,
            bounds: rect(0.0, 0.0, 500.0, 100.0),
            content_mask,
            ..Default::default()
        });
        scene.insert_primitive(quad(rect(0.0, 110.0, 500.0, 20.0)));
        let orders = orders_from(&scene, 0);
        assert!(
            orders[1] < orders[2],
            "the row draws before the blur reads it: {orders:?}"
        );
        // A quad sharing the backdrop's order still draws after it, since backdrops draw first.
        assert!(
            orders[3] >= orders[2],
            "the later quad draws over the blur: {orders:?}"
        );
    }

    #[test]
    fn a_backdrop_over_another_blurs_once_the_one_under_it_is_drawn() {
        let content_mask = ContentMask {
            bounds: rect(0.0, 0.0, 500.0, 500.0),
        };
        let backdrop = |bounds| Backdrop {
            blur: 8.0,
            opacity: 1.0,
            bounds,
            content_mask,
            ..Default::default()
        };
        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0.0, 0.0, 200.0, 100.0)));
        // Two frosted panes apart from each other, and a third over both.
        scene.insert_primitive(backdrop(rect(0.0, 0.0, 50.0, 50.0)));
        scene.insert_primitive(backdrop(rect(100.0, 0.0, 50.0, 50.0)));
        scene.insert_primitive(backdrop(rect(25.0, 25.0, 100.0, 50.0)));
        scene.finish();

        let batches: Vec<_> = scene
            .batches()
            .filter_map(|batch| match batch {
                PrimitiveBatch::Backdrops(range) => Some(range),
                _ => None,
            })
            .collect();
        assert_eq!(batches, vec![0..2, 2..3]);
    }

    /// Renderers mix a backdrop batch against a single snapshot of the target, so overlapping
    /// backdrops must split into separate batches while touching strips stay together.
    #[test]
    fn no_two_backdrops_in_a_batch_overlap() {
        let content_mask = ContentMask {
            bounds: rect(0.0, 0.0, 400.0, 400.0),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0.0, 0.0, 400.0, 400.0)));
        let strip = 125.0 / 64.0;
        for index in 0..64 {
            scene.insert_primitive(Backdrop {
                blur: 1.25,
                opacity: 1.0 - index as f32 / 64.0,
                bounds: rect(0.0, index as f32 * strip, 400.0, strip),
                content_mask,
                ..Default::default()
            });
        }
        let mut seed = 0x2545_f491_u32;
        let mut next = |range: f32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 10_000) as f32 / 10_000.0 * range
        };
        for _ in 0..120 {
            let bounds = rect(next(360.0), next(360.0), 4.0 + next(60.0), 4.0 + next(60.0));
            let blur = [2.0, 6.0][next(2.0) as usize];
            let radius = ScaledPixels(next(12.0));
            scene.insert_primitive(Backdrop {
                blur,
                opacity: 0.25 + next(0.75),
                bounds,
                content_mask,
                corner_radii: Corners::all(radius),
                ..Default::default()
            });
        }
        scene.finish();

        let batches: Vec<_> = scene
            .batches()
            .filter_map(|batch| match batch {
                PrimitiveBatch::Backdrops(range) => Some(range),
                _ => None,
            })
            .collect();
        assert_eq!(batches[0], 0..64, "touching veil strips stay in one batch");
        assert!(batches.len() > 2, "overlapping panes split into batches");
        let clipped =
            |backdrop: &Backdrop| backdrop.bounds.intersect(&backdrop.content_mask.bounds);
        for range in batches {
            let batch = &scene.backdrops[range.clone()];
            for (index, under) in batch.iter().enumerate() {
                for over in &batch[index + 1..] {
                    assert!(
                        !clipped(under).intersects(&clipped(over)),
                        "batch {range:?} holds overlapping {:?} and {:?}",
                        under.bounds,
                        over.bounds
                    );
                }
            }
        }
    }

    #[test]
    fn a_backdrop_blurs_once_what_its_blur_reaches_is_drawn() {
        let content_mask = ContentMask {
            bounds: rect(0.0, 0.0, 500.0, 500.0),
        };
        let strip = |bounds| Backdrop {
            blur: 6.0,
            opacity: 1.0,
            bounds,
            content_mask,
            ..Default::default()
        };
        let mut scene = Scene::default();
        // A page, and a card over a line on it with an image on the card, so the card and the
        // image draw at a later order than the page.
        scene.insert_primitive(quad(rect(0.0, 0.0, 200.0, 200.0)));
        scene.insert_primitive(underline(rect(0.0, 100.0, 200.0, 100.0)));
        scene.insert_primitive(quad(rect(0.0, 100.0, 200.0, 100.0)));
        scene.insert_primitive(quad(rect(50.0, 110.0, 100.0, 50.0)));
        // A haze of two strips, the first lying over the page alone and ending just above the
        // card and the image.
        scene.insert_primitive(strip(rect(0.0, 90.0, 200.0, 10.0)));
        scene.insert_primitive(strip(rect(0.0, 100.0, 200.0, 20.0)));
        scene.finish();

        let image = scene.quads[2].order;
        assert!(image > scene.quads[0].order);
        assert!(
            scene.backdrops.iter().all(|strip| strip.order > image),
            "the image at {image} draws after a strip that blurs it: {:?}",
            scene
                .backdrops
                .iter()
                .map(|strip| strip.order)
                .collect::<Vec<_>>()
        );
        let batches: Vec<_> = scene
            .batches()
            .filter_map(|batch| match batch {
                PrimitiveBatch::Backdrops(range) => Some(range),
                _ => None,
            })
            .collect();
        assert_eq!(batches, vec![0..2]);
    }

    #[test]
    fn how_far_a_backdrop_reads_goes_into_the_history() {
        let history = |blur| {
            let mut scene = Scene::default();
            scene.insert_primitive(Backdrop {
                blur,
                opacity: 1.0,
                bounds: rect(0.0, 0.0, 100.0, 10.0),
                content_mask: ContentMask {
                    bounds: rect(0.0, 0.0, 500.0, 500.0),
                },
                ..Default::default()
            });
            scene.history
        };
        // A wider blur reaches more, so what is painted after it may order differently.
        assert_ne!(history(2.0), history(8.0));
    }

    #[test]
    fn what_is_painted_beside_a_backdrop_after_it_stays_out_of_its_blur() {
        // A page, a card over a line on it, and a strip over the page alone whose blur reaches
        // the card, painted live or replayed from `prev`. A bar is then painted on the card
        // beside the strip, at an order the card alone would leave below the strip's.
        let paint = |scene: &mut Scene, prev: Option<(&Scene, Range<usize>)>| {
            scene.mark();
            let start = scene.len();
            match prev {
                Some((prev, range)) => scene.replay(range, prev),
                None => {
                    scene.insert_primitive(quad(rect(0.0, 0.0, 200.0, 200.0)));
                    scene.insert_primitive(underline(rect(0.0, 100.0, 200.0, 100.0)));
                    scene.insert_primitive(quad(rect(0.0, 100.0, 200.0, 100.0)));
                    scene.insert_primitive(Backdrop {
                        blur: 4.0,
                        opacity: 1.0,
                        bounds: rect(0.0, 90.0, 200.0, 10.0),
                        content_mask: ContentMask {
                            bounds: rect(0.0, 0.0, 500.0, 500.0),
                        },
                        ..Default::default()
                    });
                }
            }
            let range = start..scene.len();
            scene.mark();
            scene.insert_primitive(quad(rect(50.0, 101.0, 100.0, 9.0)));
            scene.mark();
            range
        };
        let mut painted = Scene::default();
        let range = paint(&mut painted, None);
        let [.., strip, bar] = orders(&painted)[..] else {
            unreachable!()
        };
        assert!(
            bar >= strip,
            "the bar at {bar} draws before the strip at {strip}"
        );

        let mut replayed = Scene::default();
        paint(&mut replayed, Some((&painted, range)));
        assert_eq!(replayed.primitive_bounds.known_inserts, 4);
        assert_eq!(orders(&replayed), orders(&painted));
    }

    #[test]
    fn a_replay_that_closes_an_open_paint_layer_orders_afresh() {
        let mut painted = Scene::default();
        painted.push_layer();
        painted.insert_primitive(underline(rect(0.0, 0.0, 10.0, 10.0)));
        painted.mark();
        let start = painted.len();
        painted.pop_layer();
        painted.insert_primitive(quad(rect(50.0, 0.0, 10.0, 10.0)));
        let range = start..painted.len();

        // The history leaves out what goes into an open layer, so it matches although the layer
        // now ends under the quad.
        let mut replayed = Scene::default();
        replayed.push_layer();
        replayed.insert_primitive(underline(rect(50.0, 0.0, 10.0, 10.0)));
        replayed.replay(range, &painted);

        assert!(
            replayed.quads[0].order > replayed.underlines[0].order,
            "the quad at {} draws under the underline at {}",
            replayed.quads[0].order,
            replayed.underlines[0].order
        );
    }

    #[test]
    fn a_replayed_span_closes_its_paint_layers_inside_its_filters() {
        let mut painted = Scene::default();
        painted.push_span(1, Bounds::default());
        painted.push_filter(
            rect(0.0, 0.0, 100.0, 100.0),
            origin(50.0, 50.0),
            rect(0.0, 0.0, 500.0, 500.0),
            Filter {
                blur: 4.0,
                ..Default::default()
            },
        );
        painted.push_layer();
        painted.insert_primitive(quad(rect(10.0, 10.0, 20.0, 20.0)));
        // The span ends with the filter and the layer inside it still open.
        painted.pop_span();
        painted.pop_layer();
        painted.pop_filter();

        let mut replayed = Scene::default();
        assert!(replayed.replay_span(1, &painted, 1.0));
        assert_eq!(replayed.filtered(replayed.quads[0].order), Some(0));
    }

    #[test]
    fn an_order_shared_inside_a_filter_stays_inside_its_range() {
        let content_mask = rect(0.0, 0.0, 500.0, 500.0);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0.0, 0.0, 300.0, 300.0)));
        scene.push_filter(
            rect(20.0, 20.0, 200.0, 200.0),
            origin(120.0, 120.0),
            content_mask,
            Filter {
                blur: 4.0,
                ..Default::default()
            },
        );
        // Outside a filter this quad would share the order of the one under it.
        scene.insert_primitive(quad(rect(40.0, 40.0, 50.0, 50.0)));
        scene.pop_filter();
        // Nothing shares the order the layer ends at, so a quad over it goes above the layer.
        scene.insert_primitive(quad(rect(60.0, 60.0, 10.0, 10.0)));

        let layer = scene.effects[0];
        let [under, inside, over] = [0, 1, 2].map(|index| scene.quads[index].order);
        assert_eq!(scene.filtered(under), None);
        assert!(
            inside > layer.start,
            "inside at {inside}, layer at {layer:?}"
        );
        assert_eq!(scene.filtered(inside), Some(0));
        assert!(
            over > layer.end,
            "over at {over}, layer ends at {}",
            layer.end
        );
    }

    #[test]
    fn backdrops_and_shaders_take_their_place_among_the_kinds() {
        let content_mask = ContentMask {
            bounds: rect(0.0, 0.0, 500.0, 500.0),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0.0, 0.0, 200.0, 200.0)));
        // A backdrop blurs the quad under it, so it takes a new order.
        scene.insert_primitive(Backdrop {
            blur: 4.0,
            opacity: 1.0,
            bounds: rect(50.0, 50.0, 100.0, 100.0),
            content_mask,
            ..Default::default()
        });
        // A tint over the backdrop and a shader over the tint share its order and draw after it.
        scene.insert_primitive(quad(rect(50.0, 50.0, 100.0, 100.0)));
        scene.insert_primitive(ShaderQuad {
            order: 0,
            shader: ShaderId(7),
            opacity: 1.0,
            time: 0.0,
            bounds: rect(60.0, 60.0, 20.0, 20.0),
            content_mask,
            corner_radii: Corners::default(),
            scale_factor: 1.0,
            pad: [0; 3],
            params: [0.0; crate::SHADER_PARAM_COUNT],
            colors: [[0.0; 4]; crate::SHADER_COLOR_COUNT],
        });
        // Another shader over that one takes a new order, so it draws on top despite its lower id.
        scene.insert_primitive(ShaderQuad {
            order: 0,
            shader: ShaderId(3),
            opacity: 1.0,
            time: 0.0,
            bounds: rect(65.0, 65.0, 20.0, 20.0),
            content_mask,
            corner_radii: Corners::default(),
            scale_factor: 1.0,
            pad: [0; 3],
            params: [0.0; crate::SHADER_PARAM_COUNT],
            colors: [[0.0; 4]; crate::SHADER_COLOR_COUNT],
        });
        scene.finish();

        let labels: Vec<_> = scene.batches().map(|batch| batch.label()).collect();
        assert_eq!(
            labels,
            [
                "quads (1)",
                "backdrops (1)",
                "quads (1)",
                "shader 7 (1)",
                "shader 3 (1)"
            ]
        );
        assert!(scene.quads[0].order < scene.backdrops[0].order);
        assert_eq!(scene.quads[1].order, scene.backdrops[0].order);
        assert_eq!(scene.shaders[0].order, scene.backdrops[0].order);
        assert!(scene.shaders[1].order > scene.shaders[0].order);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a filtered layer opened inside a paint layer")]
    fn a_filter_cannot_open_inside_a_paint_layer() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.push_filter(
            rect(0.0, 0.0, 100.0, 100.0),
            origin(50.0, 50.0),
            rect(0.0, 0.0, 500.0, 500.0),
            Filter {
                blur: 4.0,
                ..Default::default()
            },
        );
    }
}

#[derive(Clone)]
#[expect(missing_docs)]
pub enum Primitive {
    Shadow(Shadow),
    Backdrop(Backdrop),
    Quad(Quad),
    Shader(ShaderQuad),
    Path(PaintedPath),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    Surface(PaintSurface),
    NativeView(PaintNativeView),
}

#[expect(missing_docs)]
impl Primitive {
    pub(crate) fn kind(&self) -> PrimitiveKind {
        match self {
            Primitive::Shadow(_) => PrimitiveKind::Shadow,
            Primitive::Backdrop(_) => PrimitiveKind::Backdrop,
            Primitive::Quad(_) => PrimitiveKind::Quad,
            Primitive::Shader(_) => PrimitiveKind::Shader,
            Primitive::Path(_) => PrimitiveKind::Path,
            Primitive::Underline(_) => PrimitiveKind::Underline,
            Primitive::MonochromeSprite(_) => PrimitiveKind::MonochromeSprite,
            Primitive::SubpixelSprite(_) => PrimitiveKind::SubpixelSprite,
            Primitive::PolychromeSprite(_) => PrimitiveKind::PolychromeSprite,
            Primitive::Surface(_) => PrimitiveKind::Surface,
            Primitive::NativeView(_) => PrimitiveKind::NativeView,
        }
    }

    /// The primitive with the alpha of its colours scaled by `fade`. A surface has no colour
    /// of its own and comes back as it was.
    pub fn faded(mut self, fade: f32) -> Self {
        let fade = fade.clamp(0., 1.);
        match &mut self {
            Primitive::Shadow(shadow) => shadow.color = shadow.color.opacity(fade),
            Primitive::Backdrop(backdrop) => backdrop.opacity *= fade,
            Primitive::Quad(quad) => {
                quad.background = quad.background.opacity(fade);
                quad.border_color = quad.border_color.opacity(fade);
            }
            Primitive::Shader(shader) => shader.opacity *= fade,
            Primitive::Path(path) => path.paint.color = path.paint.color.opacity(fade),
            Primitive::Underline(underline) => underline.color = underline.color.opacity(fade),
            Primitive::MonochromeSprite(sprite) => sprite.color = sprite.color.opacity(fade),
            Primitive::SubpixelSprite(sprite) => sprite.color = sprite.color.opacity(fade),
            Primitive::PolychromeSprite(sprite) => sprite.opacity *= fade,
            Primitive::Surface(_) | Primitive::NativeView(_) => {}
        }
        self
    }

    pub fn bounds(&self) -> &Bounds<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.bounds,
            Primitive::Backdrop(backdrop) => &backdrop.bounds,
            Primitive::Quad(quad) => &quad.bounds,
            Primitive::Shader(shader) => &shader.bounds,
            Primitive::Path(path) => &path.bounds,
            Primitive::Underline(underline) => &underline.bounds,
            Primitive::MonochromeSprite(sprite) => &sprite.bounds,
            Primitive::SubpixelSprite(sprite) => &sprite.bounds,
            Primitive::PolychromeSprite(sprite) => &sprite.bounds,
            Primitive::Surface(surface) => &surface.bounds,
            Primitive::NativeView(native_view) => &native_view.bounds,
        }
    }

    fn transformation(&self) -> TransformationMatrix {
        match self {
            Primitive::MonochromeSprite(sprite) => sprite.transformation,
            Primitive::SubpixelSprite(sprite) => sprite.transformation,
            _ => TransformationMatrix::unit(),
        }
    }

    fn clipped_bounds(&self) -> Bounds<ScaledPixels> {
        self.transformation()
            .transform_bounds(*self.bounds())
            .intersect(&self.content_mask().bounds)
    }

    /// What a primitive painted at `clipped_bounds` reads of the frame beyond them, which has to
    /// be drawn before it: the reach of a backdrop's blur, and nothing for the rest.
    fn reach(&self, clipped_bounds: Bounds<ScaledPixels>) -> Option<Bounds<ScaledPixels>> {
        match self {
            Primitive::Backdrop(backdrop) => Some(backdrop.reach(clipped_bounds)),
            _ => None,
        }
    }

    /// The `clipped_bounds` of a primitive painted in a paint layer, grown by its
    /// [`Primitive::reach`]. The layer takes one order for everything in it, so a backdrop in it
    /// lifts the whole layer over what its blur reads.
    fn reached_bounds(&self, clipped_bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        self.reach(clipped_bounds).unwrap_or(clipped_bounds)
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.content_mask,
            Primitive::Backdrop(backdrop) => &backdrop.content_mask,
            Primitive::Quad(quad) => &quad.content_mask,
            Primitive::Shader(shader) => &shader.content_mask,
            Primitive::Path(path) => &path.paint.content_mask,
            Primitive::Underline(underline) => &underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &sprite.content_mask,
            Primitive::Surface(surface) => &surface.content_mask,
            Primitive::NativeView(native_view) => &native_view.content_mask,
        }
    }

    /// The order the primitive was drawn at, once a scene has inserted it.
    pub(crate) fn order(&self) -> DrawOrder {
        match self {
            Primitive::Shadow(shadow) => shadow.order,
            Primitive::Backdrop(backdrop) => backdrop.order,
            Primitive::Quad(quad) => quad.order,
            Primitive::Shader(shader) => shader.order,
            Primitive::Path(path) => path.order,
            Primitive::Underline(underline) => underline.order,
            Primitive::MonochromeSprite(sprite) => sprite.order,
            Primitive::SubpixelSprite(sprite) => sprite.order,
            Primitive::PolychromeSprite(sprite) => sprite.order,
            Primitive::Surface(surface) => surface.order,
            Primitive::NativeView(native_view) => native_view.order,
        }
    }

    /// Stores the order the scene draws the primitive at.
    fn set_order(&mut self, order: DrawOrder) {
        match self {
            Primitive::Shadow(shadow) => shadow.order = order,
            Primitive::Backdrop(backdrop) => backdrop.order = order,
            Primitive::Quad(quad) => quad.order = order,
            Primitive::Shader(shader) => shader.order = order,
            Primitive::Path(path) => path.order = order,
            Primitive::Underline(underline) => underline.order = order,
            Primitive::MonochromeSprite(sprite) => sprite.order = order,
            Primitive::SubpixelSprite(sprite) => sprite.order = order,
            Primitive::PolychromeSprite(sprite) => sprite.order = order,
            Primitive::Surface(surface) => surface.order = order,
            Primitive::NativeView(native_view) => native_view.order = order,
        }
    }
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
struct BatchIterator<'a> {
    /// Where filtered layers open and close, sorted. A batch never spans one of these.
    layered: Vec<DrawOrder>,
    shadows_start: usize,
    shadows_iter: Peekable<slice::Iter<'a, Shadow>>,
    backdrops_start: usize,
    backdrops_iter: Peekable<slice::Iter<'a, Backdrop>>,
    quads_start: usize,
    quads_iter: Peekable<slice::Iter<'a, Quad>>,
    shaders_start: usize,
    shaders_iter: Peekable<slice::Iter<'a, ShaderQuad>>,
    paths_start: usize,
    paths_iter: Peekable<slice::Iter<'a, PaintedPath>>,
    underlines_start: usize,
    underlines_iter: Peekable<slice::Iter<'a, Underline>>,
    monochrome_sprites_start: usize,
    monochrome_sprites_iter: Peekable<slice::Iter<'a, MonochromeSprite>>,
    subpixel_sprites_start: usize,
    subpixel_sprites_iter: Peekable<slice::Iter<'a, SubpixelSprite>>,
    polychrome_sprites_start: usize,
    polychrome_sprites_iter: Peekable<slice::Iter<'a, PolychromeSprite>>,
    surfaces_start: usize,
    surfaces_iter: Peekable<slice::Iter<'a, PaintSurface>>,
    native_views_start: usize,
    native_views_iter: Peekable<slice::Iter<'a, PaintNativeView>>,
}

impl<'a> Iterator for BatchIterator<'a> {
    type Item = PrimitiveBatch;

    fn next(&mut self) -> Option<Self::Item> {
        let mut orders_and_kinds = [
            (
                self.shadows_iter.peek().map(|s| s.order),
                PrimitiveKind::Shadow,
            ),
            (
                self.backdrops_iter.peek().map(|b| b.order),
                PrimitiveKind::Backdrop,
            ),
            (self.quads_iter.peek().map(|q| q.order), PrimitiveKind::Quad),
            (
                self.shaders_iter.peek().map(|s| s.order),
                PrimitiveKind::Shader,
            ),
            (
                self.paths_iter.peek().map(|path| path.order),
                PrimitiveKind::Path,
            ),
            (
                self.underlines_iter.peek().map(|u| u.order),
                PrimitiveKind::Underline,
            ),
            (
                self.monochrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::MonochromeSprite,
            ),
            (
                self.subpixel_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::SubpixelSprite,
            ),
            (
                self.polychrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::PolychromeSprite,
            ),
            (
                self.surfaces_iter.peek().map(|s| s.order),
                PrimitiveKind::Surface,
            ),
            (
                self.native_views_iter
                    .peek()
                    .map(|native_view| native_view.order),
                PrimitiveKind::NativeView,
            ),
        ];
        orders_and_kinds.sort_by_key(|(order, kind)| (order.unwrap_or(u32::MAX), *kind));

        let first = orders_and_kinds[0];
        let second = orders_and_kinds[1];
        let (batch_kind, max_order_and_kind) = if first.0.is_some() {
            (first.1, (second.0.unwrap_or(u32::MAX), second.1))
        } else {
            return None;
        };

        let first_order = orders_and_kinds[0].0.unwrap_or_default();
        // A batch may not cross into or out of a filtered layer, or the layer's primitives could
        // not be redirected to its own target. Folding the nearest boundary into the threshold the
        // run already compares against keeps that free for every primitive that has no filter.
        let edge = self.layered.partition_point(|order| *order <= first_order);
        let limit = self.layered.get(edge).copied().unwrap_or(DrawOrder::MAX);
        let max_order_and_kind = max_order_and_kind.min((limit, PrimitiveKind::Shadow));

        match batch_kind {
            PrimitiveKind::Shadow => {
                let shadows_start = self.shadows_start;
                let mut shadows_end = shadows_start + 1;
                self.shadows_iter.next();
                while self
                    .shadows_iter
                    .next_if(|shadow| (shadow.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    shadows_end += 1;
                }
                self.shadows_start = shadows_end;
                Some(PrimitiveBatch::Shadows(shadows_start..shadows_end))
            }
            PrimitiveKind::Backdrop => {
                // The renderer blurs a batch once at a single radius, so a backdrop of another
                // radius starts a batch of its own rather than taking on its neighbours' blur.
                // A backdrop of a later order may lie over one in this batch, so it has to blur
                // what the batch drew and waits for a batch of its own too.
                let backdrops_start = self.backdrops_start;
                let mut backdrops_end = backdrops_start + 1;
                let blur = self
                    .backdrops_iter
                    .next()
                    .map_or(0., |backdrop| backdrop.blur);
                while self
                    .backdrops_iter
                    .next_if(|backdrop| backdrop.order == first_order && backdrop.blur == blur)
                    .is_some()
                {
                    backdrops_end += 1;
                }
                self.backdrops_start = backdrops_end;
                Some(PrimitiveBatch::Backdrops(backdrops_start..backdrops_end))
            }
            PrimitiveKind::Quad => {
                let quads_start = self.quads_start;
                let mut quads_end = quads_start + 1;
                self.quads_iter.next();
                while self
                    .quads_iter
                    .next_if(|quad| (quad.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    quads_end += 1;
                }
                self.quads_start = quads_end;
                Some(PrimitiveBatch::Quads(quads_start..quads_end))
            }
            PrimitiveKind::Shader => {
                let shader = self.shaders_iter.peek().unwrap().shader;
                let shaders_start = self.shaders_start;
                let mut shaders_end = shaders_start + 1;
                self.shaders_iter.next();
                while self
                    .shaders_iter
                    .next_if(|instance| {
                        (instance.order, batch_kind) < max_order_and_kind
                            && instance.shader == shader
                    })
                    .is_some()
                {
                    shaders_end += 1;
                }
                self.shaders_start = shaders_end;
                Some(PrimitiveBatch::Shaders {
                    shader,
                    range: shaders_start..shaders_end,
                })
            }
            PrimitiveKind::Path => {
                let paths_start = self.paths_start;
                let mut paths_end = paths_start + 1;
                self.paths_iter.next();
                while self
                    .paths_iter
                    .next_if(|path| (path.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    paths_end += 1;
                }
                self.paths_start = paths_end;
                Some(PrimitiveBatch::Paths(paths_start..paths_end))
            }
            PrimitiveKind::Underline => {
                let underlines_start = self.underlines_start;
                let mut underlines_end = underlines_start + 1;
                self.underlines_iter.next();
                while self
                    .underlines_iter
                    .next_if(|underline| (underline.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    underlines_end += 1;
                }
                self.underlines_start = underlines_end;
                Some(PrimitiveBatch::Underlines(underlines_start..underlines_end))
            }
            PrimitiveKind::MonochromeSprite => {
                let texture_id = self.monochrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.monochrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.monochrome_sprites_iter.next();
                while self
                    .monochrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.monochrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::MonochromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::SubpixelSprite => {
                let texture_id = self.subpixel_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.subpixel_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.subpixel_sprites_iter.next();
                while self
                    .subpixel_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.subpixel_sprites_start = sprites_end;
                Some(PrimitiveBatch::SubpixelSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::PolychromeSprite => {
                let texture_id = self.polychrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.polychrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.polychrome_sprites_iter.next();
                while self
                    .polychrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.polychrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::PolychromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::Surface => {
                let surfaces_start = self.surfaces_start;
                let mut surfaces_end = surfaces_start + 1;
                self.surfaces_iter.next();
                while self
                    .surfaces_iter
                    .next_if(|surface| (surface.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    surfaces_end += 1;
                }
                self.surfaces_start = surfaces_end;
                Some(PrimitiveBatch::Surfaces(surfaces_start..surfaces_end))
            }
            PrimitiveKind::NativeView => {
                let native_views_start = self.native_views_start;
                let mut native_views_end = native_views_start + 1;
                self.native_views_iter.next();
                while self
                    .native_views_iter
                    .next_if(|native_view| (native_view.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    native_views_end += 1;
                }
                self.native_views_start = native_views_end;
                Some(PrimitiveBatch::NativeViews(
                    native_views_start..native_views_end,
                ))
            }
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub enum PrimitiveBatch {
    Shadows(Range<usize>),
    Backdrops(Range<usize>),
    Quads(Range<usize>),
    /// Instances of one custom shader.
    Shaders {
        shader: ShaderId,
        range: Range<usize>,
    },
    Paths(Range<usize>),
    Underlines(Range<usize>),
    MonochromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    SubpixelSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    PolychromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    Surfaces(Range<usize>),
    NativeViews(Range<usize>),
}

impl PrimitiveBatch {
    #[expect(missing_docs)]
    pub fn label(&self) -> String {
        match self {
            Self::Shadows(range) => format!("shadows ({})", range.len()),
            Self::Backdrops(range) => format!("backdrops ({})", range.len()),
            Self::Quads(range) => format!("quads ({})", range.len()),
            Self::Shaders { shader, range } => {
                format!("shader {} ({})", shader.0, range.len())
            }
            Self::Paths(range) => format!("paths ({})", range.len()),
            Self::Underlines(range) => format!("underlines ({})", range.len()),
            Self::MonochromeSprites { texture_id, range } => {
                format!(
                    "monochrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::SubpixelSprites { texture_id, range } => {
                format!(
                    "subpixel sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::PolychromeSprites { texture_id, range } => {
                format!(
                    "polychrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::Surfaces(range) => format!("surfaces ({})", range.len()),
            Self::NativeViews(range) => format!("native views ({})", range.len()),
        }
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Backdrop {
    pub order: DrawOrder,
    /// How far the corners are smoothed from circular arcs towards a squircle, from 0 to 1.
    pub corner_smoothing: f32,
    /// The standard deviation of the blur, in scaled pixels.
    pub blur: f32,
    /// How much of the blurred backdrop shows through.
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    /// The colour the blurred copy is mixed towards, alpha included, and how far.
    pub tint: Hsla,
    pub tint_amount: f32,
    /// How saturated the blurred copy comes out before the tint, 1 for as it was.
    pub saturation: f32,
}

impl Default for Backdrop {
    fn default() -> Self {
        Self {
            order: DrawOrder::default(),
            corner_smoothing: 0.,
            blur: 0.,
            opacity: 0.,
            bounds: Bounds::default(),
            content_mask: ContentMask::default(),
            corner_radii: Corners::default(),
            tint: Hsla::default(),
            tint_amount: 0.,
            saturation: 1.,
        }
    }
}

impl Backdrop {
    /// The part of the frame the blur mixes into what shows at `shown`: those bounds grown by as
    /// far as a gaussian's weights still matter. A blur reads further for a wide radius, but what
    /// lies past this adds nothing that shows.
    fn reach(&self, shown: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        shown.dilate(ScaledPixels((self.blur * GAUSSIAN_REACH).ceil()))
    }
}

impl From<Backdrop> for Primitive {
    fn from(backdrop: Backdrop) -> Self {
        Primitive::Backdrop(backdrop)
    }
}

#[derive(Default, Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Quad {
    pub order: DrawOrder,
    pub border_style: BorderStyle,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: Background,
    pub border_color: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub border_widths: Edges<ScaledPixels>,
    /// How far the corners are smoothed from circular arcs towards a squircle, from 0 to 1.
    pub corner_smoothing: f32,
    pub pad: u32, // align to 8 bytes
}

impl From<Quad> for Primitive {
    fn from(quad: Quad) -> Self {
        Primitive::Quad(quad)
    }
}

/// One instance of a custom shader, drawn over a rounded rectangle. Its layout is the
/// `GpuiShaderInstance` struct of the shader prelude, so the renderers upload it as is.
#[derive(Debug, Copy, Clone)]
#[repr(C)]
pub struct ShaderQuad {
    /// Where the instance falls among the frame's primitives.
    pub order: DrawOrder,
    /// The shader that colours it.
    pub shader: ShaderId,
    /// The element opacity it is faded by.
    pub opacity: f32,
    /// The time the app painted it with, in seconds.
    pub time: f32,
    /// Its bounds in device pixels.
    pub bounds: Bounds<ScaledPixels>,
    /// The area it is clipped to.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The radii of its corners in device pixels.
    pub corner_radii: Corners<ScaledPixels>,
    /// Device pixels per logical pixel.
    pub scale_factor: f32,
    /// Keeps `params` on the 16 byte boundary the shader reads it at.
    pub pad: [u32; 3],
    /// The parameters the app painted it with.
    pub params: [f32; crate::SHADER_PARAM_COUNT],
    /// The colours the app painted it with, as straight alpha sRGB.
    pub colors: [[f32; 4]; crate::SHADER_COLOR_COUNT],
}

impl From<ShaderQuad> for Primitive {
    fn from(shader: ShaderQuad) -> Self {
        Primitive::Shader(shader)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Underline {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub thickness: ScaledPixels,
    pub wavy: PaddedBool32,
}

impl From<Underline> for Primitive {
    fn from(underline: Underline) -> Self {
        Primitive::Underline(underline)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Shadow {
    pub order: DrawOrder,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub shape_bounds: Bounds<ScaledPixels>,
    pub shape_corner_radii: Corners<ScaledPixels>,
    pub inset: PaddedBool32,
    /// The corner smoothing of the element's own outline, which clips the shadow.
    pub element_corner_smoothing: f32,
    /// The element that clips the shadow: a drop shadow is drawn only outside it, an inset one
    /// only inside it.
    pub element_bounds: Bounds<ScaledPixels>,
    pub element_corner_radii: Corners<ScaledPixels>,
}

impl From<Shadow> for Primitive {
    fn from(shadow: Shadow) -> Self {
        Primitive::Shadow(shadow)
    }
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[repr(C)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

/// A data type representing a 2 dimensional transformation that can be applied to an element.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct TransformationMatrix {
    /// 2x2 matrix containing rotation and scale,
    /// stored row-major
    pub rotation_scale: [[f32; 2]; 2],
    /// translation vector
    pub translation: [f32; 2],
}

impl Eq for TransformationMatrix {}

impl TransformationMatrix {
    /// The unit matrix, has no effect.
    pub fn unit() -> Self {
        Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [0.0, 0.0],
        }
    }

    /// Whether this is the unit matrix, as `== Self::unit()` answers, compared field by field
    /// since the comparison of the nested arrays is slow on the replay path.
    #[inline]
    pub(crate) fn is_unit(&self) -> bool {
        let [[xx, xy], [yx, yy]] = self.rotation_scale;
        let [x, y] = self.translation;
        xx == 1.0 && xy == 0.0 && yx == 0.0 && yy == 1.0 && x == 0.0 && y == 0.0
    }

    /// Move the origin by a given point
    pub fn translate(self, point: Point<ScaledPixels>) -> Self {
        self.compose(Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [point.x.0, point.y.0],
        })
    }

    /// Clockwise rotation in radians around the origin
    pub fn rotate(self, angle: Radians) -> Self {
        self.compose(Self {
            rotation_scale: [
                [angle.0.cos(), -angle.0.sin()],
                [angle.0.sin(), angle.0.cos()],
            ],
            translation: [0.0, 0.0],
        })
    }

    /// Scale around the origin
    pub fn scale(self, size: Size<f32>) -> Self {
        self.compose(Self {
            rotation_scale: [[size.width, 0.0], [0.0, size.height]],
            translation: [0.0, 0.0],
        })
    }

    /// Perform matrix multiplication with another transformation
    /// to produce a new transformation that is the result of
    /// applying both transformations: first, `other`, then `self`.
    #[inline]
    pub fn compose(self, other: TransformationMatrix) -> TransformationMatrix {
        if other.is_unit() {
            return self;
        }
        // Perform matrix multiplication
        TransformationMatrix {
            rotation_scale: [
                [
                    self.rotation_scale[0][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][0],
                    self.rotation_scale[0][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][1],
                ],
                [
                    self.rotation_scale[1][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][0],
                    self.rotation_scale[1][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][1],
                ],
            ],
            translation: [
                self.translation[0]
                    + self.rotation_scale[0][0] * other.translation[0]
                    + self.rotation_scale[0][1] * other.translation[1],
                self.translation[1]
                    + self.rotation_scale[1][0] * other.translation[0]
                    + self.rotation_scale[1][1] * other.translation[1],
            ],
        }
    }

    /// The smallest bounds that contain `bounds` once it is transformed.
    pub(crate) fn transform_bounds(&self, bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        if self.is_unit() {
            return bounds;
        }
        let [[xx, xy], [yx, yy]] = self.rotation_scale;
        let [translate_x, translate_y] = self.translation;
        let corners = [
            bounds.origin,
            bounds.top_right(),
            bounds.bottom_left(),
            bounds.bottom_right(),
        ]
        .map(|corner| {
            Point::new(
                ScaledPixels(xx * corner.x.0 + xy * corner.y.0 + translate_x),
                ScaledPixels(yx * corner.x.0 + yy * corner.y.0 + translate_y),
            )
        });
        let [first, rest @ ..] = corners;
        let top_left = rest.iter().fold(first, |min, corner| min.min(corner));
        let bottom_right = rest.iter().fold(first, |max, corner| max.max(corner));
        Bounds::from_corners(top_left, bottom_right)
    }

    /// Apply transformation to a point, mainly useful for debugging
    pub fn apply(&self, point: Point<Pixels>) -> Point<Pixels> {
        let input = [point.x.0, point.y.0];
        let mut output = self.translation;
        for (i, output_cell) in output.iter_mut().enumerate() {
            for (k, input_cell) in input.iter().enumerate() {
                *output_cell += self.rotation_scale[i][k] * *input_cell;
            }
        }
        Point::new(output[0].into(), output[1].into())
    }
}

impl Default for TransformationMatrix {
    fn default() -> Self {
        Self::unit()
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct MonochromeSprite {
    pub order: DrawOrder,
    pub animation: SpriteAnimationId,
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

/// Refers to an animation of the scene a sprite is inserted into.
///
/// A single `u32` so it fits the sprite's existing padding and leaves the
/// instance layout unchanged on every backend; renderers ignore it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct SpriteAnimationId(u32);

impl SpriteAnimationId {
    /// No animation.
    pub const NONE: Self = Self(u32::MAX);
}

impl Default for SpriteAnimationId {
    fn default() -> Self {
        Self::NONE
    }
}

/// A [`TimedTransformation`] the window applies to a sprite right before
/// every present, so the scene can be presented again without being redrawn.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SpriteAnimation {
    transformation: TimedTransformation,
    center: Point<Pixels>,
    scale_factor: f32,
    base_color: Hsla,
    sprite_index: usize,
}

impl SpriteAnimation {
    /// The same animation of a sprite moved by `offset`.
    fn moved(self, offset: Point<Pixels>) -> Self {
        Self {
            center: self.center + offset,
            ..self
        }
    }

    pub(crate) fn new(
        transformation: TimedTransformation,
        center: Point<Pixels>,
        scale_factor: f32,
    ) -> Self {
        Self {
            transformation,
            center,
            scale_factor,
            base_color: Hsla::default(),
            sprite_index: usize::MAX,
        }
    }
}

impl From<MonochromeSprite> for Primitive {
    fn from(sprite: MonochromeSprite) -> Self {
        Primitive::MonochromeSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct SubpixelSprite {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

impl From<SubpixelSprite> for Primitive {
    fn from(sprite: SubpixelSprite) -> Self {
        Primitive::SubpixelSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PolychromeSprite {
    pub order: DrawOrder,
    pub pad: u32,
    pub tile: AtlasTile,
    pub grayscale: PaddedBool32,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
}

impl From<PolychromeSprite> for Primitive {
    fn from(sprite: PolychromeSprite) -> Self {
        Primitive::PolychromeSprite(sprite)
    }
}

#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub struct PaintSurface {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub image_buffer: objc2_core_foundation::CFRetained<objc2_core_video::CVPixelBuffer>,
}

impl From<PaintSurface> for Primitive {
    fn from(surface: PaintSurface) -> Self {
        Primitive::Surface(surface)
    }
}

/// Where a platform view shows through the scene.
///
/// The view sits beneath the window's rendered content, so the renderer
/// erases everything painted earlier within these bounds, and everything
/// painted later covers the view. The view is therefore treated as opaque.
#[derive(Clone, Copy, Debug)]
pub struct PaintNativeView {
    /// The view's position among the scene's other primitives.
    pub order: DrawOrder,
    /// The view these bounds belong to.
    pub id: NativeViewId,
    /// The hitbox that decides whether a mouse position reaches the view.
    pub hitbox_id: HitboxId,
    /// Where the view is laid out, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The clip applied to the view.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The color to show where the view has not caught up with these bounds,
    /// or a transparent color for none.
    pub background: Hsla,
}

impl From<PaintNativeView> for Primitive {
    fn from(native_view: PaintNativeView) -> Self {
        Primitive::NativeView(native_view)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathCurve {
    pub p0: Point<f32>,
    pub p1: Point<f32>,
    pub a: Point<f32>,
    pub b: Point<f32>,
    pub sign: f32,
    pub pad: u32, // align to 8 bytes
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathPaint {
    /// The path's bounds, in device pixels.
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Background,
    pub even_odd: PaddedBool32,
    pub pad: u32, // align to 8 bytes
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathTile {
    pub paint: u32,
    pub curve_start: u32,
    pub curve_count: u32,
    pub backdrop: i32,
    pub top_left: Point<f32>,
    pub bottom_right: Point<f32>,
    pub reference: Point<f32>,
    pub curves_top_left: Point<f32>,
    pub curves_bottom_right: Point<f32>,
}

#[derive(Clone, Debug)]
#[expect(missing_docs)]
pub struct PaintedPath {
    order: DrawOrder,
    bounds: Bounds<ScaledPixels>,
    tiles: Rc<PathTiles>,
    paint: PathPaint,
}

#[expect(missing_docs)]
impl PaintedPath {
    /// Bins `path` into tiles, to be filled with `color` within `content_mask`.
    pub fn new(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<Pixels>,
        color: Background,
    ) -> Self {
        let content_mask = content_mask.scale(scale_factor);
        let mut tiles = path.bin(scale_factor);
        tiles.retain_visible(content_mask.bounds);
        let paint = PathPaint {
            bounds: tiles.bounds(),
            content_mask,
            color,
            even_odd: path.even_odd().into(),
            pad: 0,
        };
        Self {
            order: 0,
            bounds: tiles.painted_bounds(),
            tiles: Rc::new(tiles),
            paint,
        }
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.tiles().len()
    }

    /// Where the path is drawn among the scene's other primitives.
    pub fn order(&self) -> DrawOrder {
        self.order
    }

    /// The area the path paints, in device pixels.
    pub fn bounds(&self) -> Bounds<ScaledPixels> {
        self.bounds
    }

    pub fn append_to(
        &self,
        paints: &mut Vec<PathPaint>,
        curves: &mut Vec<PathCurve>,
        tiles: &mut Vec<PathTile>,
    ) {
        let paint_index = paints.len() as u32;
        let curve_start = curves.len() as u32;
        paints.push(self.paint);
        curves.extend_from_slice(self.tiles.curves());
        tiles.extend(self.tiles.tiles().iter().map(|tile| PathTile {
            paint: paint_index,
            curve_start: curve_start + tile.curve_start,
            ..*tile
        }));
    }
}

impl From<PaintedPath> for Primitive {
    fn from(path: PaintedPath) -> Self {
        Primitive::Path(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{point, size};

    #[test]
    fn the_radix_sort_orders_keys_as_a_comparison_sort_does() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |limit: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % limit
        };
        for (len, orders, textures) in
            [(300, 40, 1), (2000, 5000, 3), (700, 70_000, 2), (129, 1, 1)]
        {
            let mut sort_keys = SortKeys::default();
            sort_keys.keys = (0..len)
                .map(|index| ((next(orders) << 32) | next(textures), index as u32))
                .collect();
            let mut expected = sort_keys.keys.clone();
            expected.sort_unstable();
            sort_keys.sort();
            let indices =
                |keys: &[(u64, u32)]| keys.iter().map(|(_, index)| *index).collect::<Vec<_>>();
            assert_eq!(indices(&sort_keys.keys), indices(&expected), "{len} keys");
        }
    }

    /// A box 10 wide spanning `top` to `bottom` down the y axis.
    fn band(top: f32, bottom: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(top)),
            size: size(ScaledPixels(10.), ScaledPixels(bottom - top)),
        }
    }

    #[test]
    fn a_moved_line_diverges_only_where_a_render_culls_a_glyph_that_still_shows() {
        // The glyph sits lower than its box, as on a line taller than its font, and reaches 4
        // past the box's end.
        let lower = Shown::new(band(0., 20.), Some(band(6., 24.)), band(-100., 400.));
        let mask = (50., 300.);
        // Its box lands well above the mask, inside the gap where the glyph still shows, and
        // inside the mask.
        assert!(!lower.diverges(1, 20., mask));
        assert!(lower.diverges(1, 28., mask));
        assert!(!lower.diverges(1, 40., mask));
        // Past the far end the glyph starts after its box, so it leaves no gap there.
        assert!(!lower.diverges(1, 300., mask));

        // A glyph that rises 3 above its box leaves a gap past the far end instead.
        let higher = Shown::new(band(0., 20.), Some(band(-3., 15.)), band(-100., 400.));
        assert!(higher.diverges(1, 301., mask));
        assert!(!higher.diverges(1, 310., mask));
        assert!(!higher.diverges(1, 28., mask));

        // A line that drew no glyph leaves nothing to diverge.
        let blank = Shown::new(band(0., 20.), None, band(-100., 400.));
        assert!(!blank.diverges(1, 28., mask));
    }

    fn square(x: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(0.)),
            size: size(ScaledPixels(10.), ScaledPixels(10.)),
        }
    }

    fn quad(x: f32) -> Quad {
        Quad {
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            ..Default::default()
        }
    }

    fn underline(x: f32) -> Underline {
        Underline {
            order: 0,
            pad: 0,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: false.into(),
        }
    }

    fn batch_labels(scene: &mut Scene) -> Vec<String> {
        scene.finish();
        scene.batches().map(|batch| batch.label()).collect()
    }

    #[test]
    fn a_native_view_in_a_layer_is_covered_by_what_the_layer_paints_after_it() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        });
        scene.insert_primitive(quad(0.));
        // A quad beside the view shares nothing with it, so it isn't held back.
        scene.insert_primitive(quad(20.));
        scene.pop_layer();
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "native views (1)", "quads (2)"]
        );
    }

    #[test]
    fn a_native_view_painted_twice_is_kept_where_it_was_painted_first() {
        let native_view = |hitbox_id: HitboxId, x: f32| PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            background: Hsla::default(),
        };
        let first_hitbox = HitboxId::placeholder();
        let second_hitbox = first_hitbox.next();
        let mut scene = Scene::default();
        // The quad can't be drawn with the underline it covers, so the first
        // occurrence, painted over both, is drawn after the second, which
        // overlaps nothing.
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(native_view(first_hitbox, 0.));
        scene.insert_primitive(native_view(second_hitbox, 20.));
        scene.finish();

        let shown = scene
            .native_views
            .iter()
            .map(|native_view| native_view.bounds)
            .collect::<Vec<_>>();
        assert_eq!(shown, [square(0.)]);
    }

    #[test]
    fn layers_are_drawn_in_paint_order() {
        // A quad painted after a layer goes above it.
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(5.));
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "underlines (2)", "quads (1)"]
        );

        // A layer goes above the layer painted before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }

    #[test]
    fn nested_layers_are_drawn_above_their_parents() {
        // A layer has one draw order, so what it paints after a nested layer
        // still goes below that layer.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (2)", "quads (1)"]);

        // The same holds when the nested layer shares its parent's order.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(8.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["quads (3)"]);
        assert_eq!(
            scene
                .quads
                .iter()
                .map(|quad| quad.bounds)
                .collect::<Vec<_>>(),
            [square(0.), square(8.), square(5.)]
        );

        // A layer goes above the layers nested in the layer before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }

    #[test]
    fn a_blur_reads_up_to_the_clip_that_cuts_its_layer() {
        let rect = |left: f32, top: f32, right: f32, bottom: f32| {
            Bounds::from_corners(
                point(ScaledPixels(left), ScaledPixels(top)),
                point(ScaledPixels(right), ScaledPixels(bottom)),
            )
        };
        let layer = |content_mask, filter| LayerEffect {
            start: 0,
            end: 0,
            source_bounds: rect(100., 50., 900., 400.),
            transform_origin: Point::default(),
            destination_bounds: rect(100., 50., 900., 400.),
            content_mask,
            filter,
            parent: None,
        };
        let frame = Size {
            width: ScaledPixels(1000.),
            height: ScaledPixels(800.),
        };
        let blur = Filter {
            blur: 48.,
            ..Filter::default()
        };

        // A sheet narrower than the layer cuts it on the right, so the blur stops there and
        // reads the frame on every other side.
        let cut = layer(rect(0., 0., 700., 800.), blur);
        assert_eq!(cut.blur_reach(frame), rect(0., 0., 700., 800.));

        // A mask that holds the whole layer cuts nothing.
        let whole = layer(rect(50., 20., 950., 450.), blur);
        assert_eq!(whole.blur_reach(frame), rect(0., 0., 1000., 800.));

        // A transformed layer reads the whole frame, as its clip lies in another space.
        let moved = layer(rect(0., 0., 700., 800.), Filter { scale: 0.5, ..blur });
        assert_eq!(moved.blur_reach(frame), rect(0., 0., 1000., 800.));
    }
}
