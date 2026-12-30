//! What the fork paints beyond plain primitives: backdrops that blur what lies behind them,
//! rectangles coloured by custom shaders, and layers drawn offscreen and put through a filter on
//! the way back into the frame.

use super::{
    ContentMask, DrawOrder, PaintOperation, Primitive, PrimitiveBatch, Scene, SpriteAnimationId,
};
use crate::{Bounds, Corners, Hsla, PaintedPath, Point, ScaledPixels, ShaderId, Size, point};

/// Whether renderers draw opaque quads front to back in a depth pre-pass before the rest.
/// The fork leaves it off, since its offscreen layer, blur and backdrop passes have no depth
/// attachment. With it off a filled quad is painted whole and no shader culls opaque rectangles.
pub const DEPTH_PREPASS: bool = false;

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
        Primitive::Shader(Box::new(shader))
    }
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
    /// How much of the layer lands in the frame, from 0 to 1. Below 1 the layer fades as one
    /// image and a backdrop inside it blurs only what the layer holds.
    pub opacity: f32,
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
            opacity: 1.0,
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

    /// Whether the layer goes back through a mask, for an edge fade, rounded corners or an
    /// opacity.
    pub fn masks(&self) -> bool {
        self.fades() || self.rounds() || self.dims()
    }

    /// Whether the layer lands at less than full opacity. Such a layer is a backdrop root: a
    /// backdrop inside it blurs what the layer holds and nothing painted under the layer, so the
    /// blur fades in and out with the rest of it.
    pub fn dims(&self) -> bool {
        self.opacity < 1.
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

fn scale_bounds_around(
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

/// A filtered layer that opens, as a recorded paint operation. See [`Scene::push_filter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StartFilter {
    pub(crate) source_bounds: Bounds<ScaledPixels>,
    pub(crate) transform_origin: Point<ScaledPixels>,
    pub(crate) content_mask: Bounds<ScaledPixels>,
    pub(crate) filter: Filter,
}

impl Scene {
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
        self.spans.note(|| {
            PaintOperation::StartFilter(StartFilter {
                source_bounds,
                transform_origin,
                content_mask,
                filter,
            })
        });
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
    }

    /// Closes the layer [`Self::push_filter`] opened last.
    pub fn pop_filter(&mut self) {
        self.spans.note(|| PaintOperation::EndFilter);
        if let Some(index) = self.effect_stack.pop() {
            let footprint = self.effects[index].destination_clip();
            self.effects[index].end = self.primitive_bounds.close(footprint);
        }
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
}

impl Primitive {
    /// The animation a sprite is drawn by, if any.
    pub(super) fn animation(&self) -> Option<SpriteAnimationId> {
        match self {
            Primitive::MonochromeSprite(sprite) => {
                Some(sprite.animation).filter(|id| *id != SpriteAnimationId::NONE)
            }
            _ => None,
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

    /// What a primitive painted at `clipped_bounds` reads of the frame beyond them, which has to
    /// be drawn before it: the reach of a backdrop's blur, and nothing for the rest.
    pub(super) fn reach(
        &self,
        clipped_bounds: Bounds<ScaledPixels>,
    ) -> Option<Bounds<ScaledPixels>> {
        match self {
            Primitive::Backdrop(backdrop) => Some(backdrop.reach(clipped_bounds)),
            _ => None,
        }
    }

    /// The `clipped_bounds` of a primitive painted in a paint layer, grown by its
    /// [`Primitive::reach`]. The layer takes one order for everything in it, so a backdrop in it
    /// lifts the whole layer over what its blur reads.
    pub(super) fn reached_bounds(
        &self,
        clipped_bounds: Bounds<ScaledPixels>,
    ) -> Bounds<ScaledPixels> {
        self.reach(clipped_bounds).unwrap_or(clipped_bounds)
    }
}

impl PaintedPath {
    /// The draw order the scene gave the path.
    pub fn order(&self) -> DrawOrder {
        self.order
    }

    /// The device pixels the path may paint.
    pub fn bounds(&self) -> Bounds<ScaledPixels> {
        self.bounds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Background, BorderStyle, Edges, Quad, Underline, bounds, size};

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
            wave_thickness: ScaledPixels(1.0),
            bounds,
            content_mask: ContentMask {
                bounds: rect(0.0, 0.0, 500.0, 500.0),
            },
            color: Hsla::default(),
            thickness: ScaledPixels(1.0),
            wavy: false.into(),
        }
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
        scene.insert_primitive(quad(rect(0.0, 50.0, 500.0, 40.0)));
        let row = scene.quads[0].order;
        scene.push_filter(button, origin(110.0, 70.0), content_mask, filter(0.9));
        scene.insert_primitive(quad(button));
        scene.pop_filter();
        let layer = scene.effects[0];

        // A table head painted after the pressed row, above it, keeps the order it has with the
        // button at rest, so its backdrop still blurs before the row is drawn.
        scene.insert_primitive(quad(rect(0.0, 10.0, 500.0, 30.0)));
        let head = scene.quads[2].order;
        assert!(head <= row, "head at {head}, row at {row}");
        assert!(scene.filtered(head).is_none());

        // What stacks on the head without sharing its order climbs past the layer's orders
        // rather than into them.
        scene.insert_primitive(underline(rect(10.0, 15.0, 40.0, 20.0)));
        scene.insert_primitive(quad(rect(10.0, 15.0, 40.0, 20.0)));
        let label = scene.quads[3].order;
        assert!(
            label > layer.end,
            "label at {label}, layer ends at {}",
            layer.end
        );

        // What is painted over the button still lands above its layer.
        scene.insert_primitive(quad(rect(105.0, 65.0, 5.0, 5.0)));
        let over = scene.quads[4].order;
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
        let orders = [
            scene.quads[0].order,
            scene.quads[1].order,
            scene.backdrops[0].order,
            scene.quads[2].order,
        ];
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

    #[test]
    fn a_shifted_replay_carries_its_filters_and_drops_what_the_clip_cuts() {
        let filter = StartFilter {
            source_bounds: rect(10.0, 10.0, 40.0, 40.0),
            transform_origin: origin(30.0, 30.0),
            content_mask: rect(0.0, 0.0, 500.0, 500.0),
            filter: filter(0.5),
        };
        let operations = [
            PaintOperation::StartFilter(filter),
            PaintOperation::Primitive(quad(rect(10.0, 10.0, 40.0, 40.0)).into()),
            PaintOperation::EndFilter,
            PaintOperation::<()>::Primitive(quad(rect(10.0, 300.0, 40.0, 40.0)).into()),
        ];
        let shift = crate::scene::shift::Shift {
            logical: point(crate::px(0.0), crate::px(20.0)),
            device: origin(0.0, 20.0),
            clip: rect(0.0, 0.0, 200.0, 200.0),
        };
        let mut scene = Scene::default();
        scene.replay_shifted(&operations, &shift, &mut |_, ()| {});

        let effect = scene.effects[0];
        assert_eq!(effect.source_bounds, rect(10.0, 30.0, 40.0, 40.0));
        assert_eq!(effect.transform_origin, origin(30.0, 50.0));
        assert_eq!(effect.content_mask, rect(0.0, 20.0, 200.0, 180.0));
        let drawn: Vec<_> = scene.quads.iter().map(|quad| quad.bounds).collect();
        assert_eq!(drawn, [rect(10.0, 30.0, 40.0, 40.0)]);
    }
}
