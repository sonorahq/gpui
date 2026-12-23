use cosmic_text::skrifa::{
    FontRef, GlyphId, MetadataProvider as _,
    color::{Brush, ColorGlyphFormat, ColorPainter, ColorStop, CompositeMode, Extend, Transform},
    instance::{LocationRef, Size},
    outline::{DrawSettings, OutlineGlyphCollection, OutlinePen},
    raw::{
        TableProvider as _,
        tables::cpal::ColorRecord,
        types::{BoundingBox, F2Dot14},
    },
};
use swash::{
    scale::{
        Source,
        image::{Content, Image},
    },
    zeno::Vector,
};
use tiny_skia as sk;

/// The palette index COLR uses for the text colour, which an atlas image cannot know.
const FOREGROUND: u16 = 0xFFFF;

/// The widest or tallest glyph image painted, in device pixels. A font's clip box can ask for a
/// canvas of gigabytes, and every layer of the paint graph takes another one.
const MAX_SIDE: f32 = 2048.;

/// How many stops each span of a colour line is split into, so tiny-skia's interpolation of
/// encoded sRGB follows the premultiplied linear-light interpolation COLR asks for.
const STEPS_PER_SPAN: usize = 16;

/// Paints the COLRv1 glyph `glyph_id` of `font` at `pixels_per_em`, shifted by `offset` device
/// pixels with y pointing up, into a straight-alpha RGBA image placed the way swash places its own.
/// Swash draws only COLRv0 layers, so fonts such as the COLRv1 Noto Color Emoji that Fedora ships
/// came out blank. `coords` places a variable font as swash's normalized coordinates. Answers
/// `None` when the glyph has no COLRv1 paint, the paint graph is broken or the image is too large.
pub(crate) fn render(
    font: swash::FontRef,
    coords: &[swash::NormalizedCoord],
    glyph_id: u16,
    pixels_per_em: f32,
    offset: Vector,
) -> Option<Image> {
    let font = &skrifa_font(font)?;
    let coords: Vec<F2Dot14> = coords
        .iter()
        .map(|&coord| F2Dot14::from_bits(coord))
        .collect();
    let location = LocationRef::new(&coords);
    let glyph_id = GlyphId::new(glyph_id.into());
    let glyph = font
        .color_glyphs()
        .get_with_format(glyph_id, ColorGlyphFormat::ColrV1)?;
    let units_per_em = f32::from(font.head().ok()?.units_per_em());
    let scale = pixels_per_em / units_per_em;
    let bounds = glyph
        .bounding_box(location, Size::unscaled())
        .or_else(|| em_box(font, glyph_id, location))?;

    let left = (bounds.x_min * scale + offset.x).floor();
    let right = (bounds.x_max * scale + offset.x).ceil();
    let top = (bounds.y_max * scale + offset.y).ceil();
    let bottom = (bounds.y_min * scale + offset.y).floor();
    if right - left > MAX_SIDE || top - bottom > MAX_SIDE {
        return None;
    }
    let canvas = sk::Pixmap::new((right - left) as u32, (top - bottom) as u32)?;

    let palettes = font.color_palettes();
    let palette = palettes.get(0);
    let mut painter = Painter {
        width: canvas.width(),
        height: canvas.height(),
        outlines: font.outline_glyphs(),
        location,
        palette: palette.as_ref().map_or(&[], |palette| palette.colors()),
        transforms: vec![sk::Transform::from_row(
            scale,
            0.,
            0.,
            -scale,
            offset.x - left,
            top - offset.y,
        )],
        clips: Vec::new(),
        layers: vec![(canvas, CompositeMode::SrcOver)],
        failed: false,
    };
    glyph.paint(location, &mut painter).ok()?;
    if painter.failed {
        return None;
    }
    let (canvas, _) = painter.layers.into_iter().next()?;

    let mut image = Image::new();
    image.source = Source::ColorOutline(0);
    image.content = Content::Color;
    image.placement.left = left as i32;
    image.placement.top = top as i32;
    image.placement.width = canvas.width();
    image.placement.height = canvas.height();
    image.data = canvas
        .pixels()
        .iter()
        .flat_map(|pixel| {
            let color = pixel.demultiply();
            [color.red(), color.green(), color.blue(), color.alpha()]
        })
        .collect();
    Some(image)
}

/// A gradient stop as an offset along the colour line and its colour.
type Stop = (f32, sk::Color);

/// Replays a COLRv1 paint graph onto tiny-skia pixmaps. Transforms, clips and layers are stacks
/// that the traversal pushes and pops in nested order, and the first layer is the result.
struct Painter<'a> {
    width: u32,
    height: u32,
    outlines: OutlineGlyphCollection<'a>,
    location: LocationRef<'a>,
    palette: &'a [ColorRecord],
    transforms: Vec<sk::Transform>,
    clips: Vec<sk::Mask>,
    layers: Vec<(sk::Pixmap, CompositeMode)>,
    /// Set when a layer could not be allocated, which leaves the stack unbalanced.
    failed: bool,
}

impl Painter<'_> {
    fn transform(&self) -> sk::Transform {
        self.transforms.last().copied().unwrap_or_default()
    }

    /// The outline of `glyph_id` in font units, or `None` when it has no contours.
    fn outline(&self, glyph_id: GlyphId) -> Option<sk::Path> {
        let glyph = self.outlines.get(glyph_id)?;
        let mut pen = PathPen(sk::PathBuilder::new());
        glyph
            .draw(
                DrawSettings::unhinted(Size::unscaled(), self.location),
                &mut pen,
            )
            .ok()?;
        pen.0.finish()
    }

    /// Narrows the clip to `path` in font units. An empty path clips everything away.
    fn push_clip_path(&mut self, path: Option<sk::Path>) {
        let transform = self.transform();
        let mask = match (self.clips.last(), path) {
            (Some(clip), Some(path)) => {
                let mut mask = clip.clone();
                mask.intersect_path(&path, sk::FillRule::Winding, true, transform);
                Some(mask)
            }
            (None, Some(path)) => sk::Mask::new(self.width, self.height).map(|mut mask| {
                mask.fill_path(&path, sk::FillRule::Winding, true, transform);
                mask
            }),
            (_, None) => sk::Mask::new(self.width, self.height),
        };
        // The canvas is never empty, so a mask of its size always exists.
        self.clips.extend(mask);
    }

    fn color(&self, palette_index: u16, alpha: f32) -> sk::Color {
        let record = match palette_index {
            FOREGROUND => None,
            index => self.palette.get(usize::from(index)),
        };
        let (red, green, blue, base) = record.map_or((0, 0, 0, 255), |color| {
            (color.red, color.green, color.blue, color.alpha)
        });
        let mut color = sk::Color::from_rgba8(red, green, blue, base);
        color.apply_opacity(alpha);
        color
    }

    fn stops(&self, stops: &[ColorStop]) -> Vec<Stop> {
        stops
            .iter()
            .map(|stop| (stop.offset, self.color(stop.palette_index, stop.alpha)))
            .collect()
    }

    /// The shader for `brush`, whose geometry is in font units mapped through `transform`.
    fn shader(&self, brush: Brush<'_>, transform: sk::Transform) -> Option<sk::Shader<'static>> {
        let point = |p: cosmic_text::skrifa::raw::types::Point<f32>| sk::Point::from_xy(p.x, p.y);
        match brush {
            Brush::Solid {
                palette_index,
                alpha,
            } => Some(sk::Shader::SolidColor(self.color(palette_index, alpha))),
            Brush::LinearGradient {
                p0,
                p1,
                color_stops,
                extend,
            } => match self.stops(color_stops).as_slice() {
                [] => None,
                [(_, color)] => Some(sk::Shader::SolidColor(*color)),
                stops => sk::LinearGradient::new(
                    point(p0),
                    point(p1),
                    gradient_stops(stops),
                    spread(extend),
                    transform,
                ),
            },
            Brush::RadialGradient {
                c0,
                r0,
                c1,
                r1,
                color_stops,
                extend,
            } => {
                let (c0, r0, c1, r1, stops) =
                    clamp_radii(point(c0), r0, point(c1), r1, self.stops(color_stops));
                match stops.as_slice() {
                    [] => None,
                    [(_, color)] => Some(sk::Shader::SolidColor(*color)),
                    stops => sk::RadialGradient::new(
                        c0,
                        r0,
                        c1,
                        r1,
                        gradient_stops(stops),
                        spread(extend),
                        transform,
                    ),
                }
            }
            Brush::SweepGradient {
                c0,
                start_angle,
                end_angle,
                color_stops,
                extend,
            } => match self.stops(color_stops).as_slice() {
                [] => None,
                [(_, color)] => Some(sk::Shader::SolidColor(*color)),
                stops => {
                    let (start_angle, end_angle) = sweep_angles(start_angle, end_angle);
                    // skrifa turns the angles clockwise for a canvas whose y points down, and
                    // font units point up, so the sweep runs in a space flipped about its centre.
                    let transform = transform.pre_translate(c0.x, c0.y).pre_scale(1., -1.);
                    sk::SweepGradient::new(
                        sk::Point::zero(),
                        start_angle,
                        end_angle,
                        gradient_stops(stops),
                        spread(extend),
                        transform,
                    )
                }
            },
        }
    }

    /// Fills `path`, mapped to pixels by `transform`, with `brush` under the current clip.
    /// tiny-skia maps the shader through `transform` as well, so `brush_transform` only places the
    /// brush within the path's own space.
    fn paint_path(
        &mut self,
        path: &sk::Path,
        transform: sk::Transform,
        brush: Brush<'_>,
        brush_transform: sk::Transform,
    ) {
        let Some(shader) = self.shader(brush, brush_transform) else {
            return;
        };
        let paint = sk::Paint {
            shader,
            anti_alias: true,
            ..Default::default()
        };
        if let Some((canvas, _)) = self.layers.last_mut() {
            canvas.fill_path(
                path,
                &paint,
                sk::FillRule::Winding,
                transform,
                self.clips.last(),
            );
        }
    }
}

impl ColorPainter for Painter<'_> {
    fn push_transform(&mut self, transform: Transform) {
        let transform = self.transform().pre_concat(sk_transform(transform));
        self.transforms.push(transform);
    }

    fn pop_transform(&mut self) {
        self.transforms.pop();
    }

    fn push_clip_glyph(&mut self, glyph_id: GlyphId) {
        let path = self.outline(glyph_id);
        self.push_clip_path(path);
    }

    fn push_clip_box(&mut self, clip_box: BoundingBox<f32>) {
        let path = sk::Rect::from_ltrb(
            clip_box.x_min,
            clip_box.y_min,
            clip_box.x_max,
            clip_box.y_max,
        )
        .map(sk::PathBuilder::from_rect);
        self.push_clip_path(path);
    }

    fn pop_clip(&mut self) {
        self.clips.pop();
    }

    fn fill(&mut self, brush: Brush<'_>) {
        let Some(rect) = sk::Rect::from_xywh(0., 0., self.width as f32, self.height as f32) else {
            return;
        };
        let path = sk::PathBuilder::from_rect(rect);
        self.paint_path(&path, sk::Transform::identity(), brush, self.transform());
    }

    fn fill_glyph(
        &mut self,
        glyph_id: GlyphId,
        brush_transform: Option<Transform>,
        brush: Brush<'_>,
    ) {
        let Some(path) = self.outline(glyph_id) else {
            return;
        };
        let brush_transform = brush_transform.map_or_else(sk::Transform::identity, sk_transform);
        self.paint_path(&path, self.transform(), brush, brush_transform);
    }

    fn push_layer(&mut self, composite_mode: CompositeMode) {
        match sk::Pixmap::new(self.width, self.height) {
            Some(layer) => self.layers.push((layer, composite_mode)),
            None => self.failed = true,
        }
    }

    fn pop_layer(&mut self) {
        // The first layer is the result and is never merged away.
        if self.layers.len() < 2 {
            return;
        }
        let Some((layer, mode)) = self.layers.pop() else {
            return;
        };
        let paint = sk::PixmapPaint {
            blend_mode: blend_mode(mode),
            ..Default::default()
        };
        if let Some((canvas, _)) = self.layers.last_mut() {
            canvas.draw_pixmap(
                0,
                0,
                layer.as_ref(),
                &paint,
                sk::Transform::identity(),
                None,
            );
        }
    }
}

/// Collects a skrifa outline into a tiny-skia path.
struct PathPen(sk::PathBuilder);

impl OutlinePen for PathPen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.move_to(x, y);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.0.line_to(x, y);
    }

    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.0.quad_to(cx0, cy0, x, y);
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.0.cubic_to(cx0, cy0, cx1, cy1, x, y);
    }

    fn close(&mut self) {
        self.0.close();
    }
}

/// The same face as `font` for skrifa, which numbers the faces of a collection where swash keeps
/// the offset of their table directory.
fn skrifa_font(font: swash::FontRef<'_>) -> Option<FontRef<'_>> {
    if font.offset == 0 {
        return FontRef::new(font.data).ok();
    }
    let index = swash::FontDataRef::new(font.data)?
        .fonts()
        .position(|face| face.offset == font.offset)?;
    FontRef::from_index(font.data, index as u32).ok()
}

/// The glyph's advance by the font's ascent and descent in font units, for a COLRv1 glyph that
/// has no clip box to size its image.
fn em_box(font: &FontRef, glyph_id: GlyphId, location: LocationRef) -> Option<BoundingBox<f32>> {
    let metrics = font.metrics(Size::unscaled(), location);
    let advance = font
        .glyph_metrics(Size::unscaled(), location)
        .advance_width(glyph_id)?;
    Some(BoundingBox {
        x_min: 0.,
        y_min: metrics.descent,
        x_max: advance,
        y_max: metrics.ascent,
    })
}

fn sk_transform(transform: Transform) -> sk::Transform {
    sk::Transform::from_row(
        transform.xx,
        transform.yx,
        transform.xy,
        transform.yy,
        transform.dx,
        transform.dy,
    )
}

fn spread(extend: Extend) -> sk::SpreadMode {
    match extend {
        Extend::Repeat => sk::SpreadMode::Repeat,
        Extend::Reflect => sk::SpreadMode::Reflect,
        _ => sk::SpreadMode::Pad,
    }
}

/// The stops tiny-skia gets for a colour line, with each span split into [`STEPS_PER_SPAN`]
/// stops mixed the way COLR interpolates.
fn gradient_stops(stops: &[Stop]) -> Vec<sk::GradientStop> {
    let mut out = Vec::with_capacity(stops.len() * STEPS_PER_SPAN);
    for pair in stops.windows(2) {
        let [(from, from_color), (to, to_color)] = [pair[0], pair[1]];
        let steps = match to > from {
            true => STEPS_PER_SPAN,
            false => 1,
        };
        out.extend((0..steps).map(|step| {
            let t = step as f32 / steps as f32;
            sk::GradientStop::new(from + (to - from) * t, mix(from_color, to_color, t))
        }));
    }
    out.extend(
        stops
            .last()
            .map(|&(offset, color)| sk::GradientStop::new(offset, color)),
    );
    out
}

/// Truncates a radial gradient where a radius drops below zero, since stop normalisation can leave
/// one end negative and the COLR spec draws only the part of the colour line with a radius of zero
/// or more. The end circle moves to where the radius reaches zero and the stops are cut there.
/// Answers no stops when no radius is positive.
fn clamp_radii(
    c0: sk::Point,
    r0: f32,
    c1: sk::Point,
    r1: f32,
    stops: Vec<Stop>,
) -> (sk::Point, f32, sk::Point, f32, Vec<Stop>) {
    if r0 >= 0. && r1 >= 0. {
        return (c0, r0, c1, r1, stops);
    }
    if r0 <= 0. && r1 <= 0. {
        return (c0, 0., c1, 0., Vec::new());
    }
    if r1 < 0. {
        let (c1, r1, c0, r0, stops) = clamp_radii(c1, r1, c0, r0, reversed(stops));
        return (c0, r0, c1, r1, reversed(stops));
    }
    let cut = -r0 / (r1 - r0);
    let center = sk::Point::from_xy(c0.x + (c1.x - c0.x) * cut, c0.y + (c1.y - c0.y) * cut);
    let mut kept = Vec::with_capacity(stops.len());
    for (ix, &(offset, color)) in stops.iter().enumerate() {
        if offset < cut {
            continue;
        }
        if kept.is_empty() && ix > 0 && offset > cut {
            let (before, before_color) = stops[ix - 1];
            let t = (cut - before) / (offset - before);
            kept.push((0., mix(before_color, color, t)));
        }
        kept.push(((offset - cut) / (1. - cut), color));
    }
    (center, 0., c1, r1, kept)
}

fn reversed(stops: Vec<Stop>) -> Vec<Stop> {
    stops
        .into_iter()
        .rev()
        .map(|(offset, color)| (1. - offset, color))
        .collect()
}

/// Nudges sweep angles past a tiny-skia 0.12 bug that drops the start and span of a sweep unless
/// both differ from a full turn from zero, so a sweep from 0° or across a whole turn from another
/// angle would spread over the full circle or lose its rotation.
fn sweep_angles(start: f32, end: f32) -> (f32, f32) {
    const NUDGE: f32 = 1e-3;
    let from_zero = start == 0.;
    let full_turn = (end - start - 360.).abs() < NUDGE;
    match (from_zero, full_turn) {
        (true, false) => (-NUDGE, end),
        (false, true) => (start, end + NUDGE),
        _ => (start, end),
    }
}

/// The colour `t` of the way from `from` to `to`, interpolated on premultiplied linear-light
/// channels as the CPAL spec requires for COLR gradients.
fn mix(from: sk::Color, to: sk::Color, t: f32) -> sk::Color {
    let lerp = |a: f32, b: f32| a + (b - a) * t;
    let alpha = lerp(from.alpha(), to.alpha());
    let channel = |a: f32, b: f32| match alpha > 0. {
        true => encode(lerp(decode(a) * from.alpha(), decode(b) * to.alpha()) / alpha),
        false => 0.,
    };
    sk::Color::from_rgba(
        channel(from.red(), to.red()),
        channel(from.green(), to.green()),
        channel(from.blue(), to.blue()),
        alpha,
    )
    .unwrap_or(to)
}

/// An sRGB-encoded channel in linear light.
fn decode(channel: f32) -> f32 {
    match channel <= 0.04045 {
        true => channel / 12.92,
        false => ((channel + 0.055) / 1.055).powf(2.4),
    }
}

/// A linear-light channel encoded as sRGB.
fn encode(channel: f32) -> f32 {
    match channel <= 0.003_130_8 {
        true => channel * 12.92,
        false => 1.055 * channel.powf(1. / 2.4) - 0.055,
    }
    .clamp(0., 1.)
}

fn blend_mode(mode: CompositeMode) -> sk::BlendMode {
    match mode {
        CompositeMode::Clear => sk::BlendMode::Clear,
        CompositeMode::Src => sk::BlendMode::Source,
        CompositeMode::Dest => sk::BlendMode::Destination,
        CompositeMode::DestOver => sk::BlendMode::DestinationOver,
        CompositeMode::SrcIn => sk::BlendMode::SourceIn,
        CompositeMode::DestIn => sk::BlendMode::DestinationIn,
        CompositeMode::SrcOut => sk::BlendMode::SourceOut,
        CompositeMode::DestOut => sk::BlendMode::DestinationOut,
        CompositeMode::SrcAtop => sk::BlendMode::SourceAtop,
        CompositeMode::DestAtop => sk::BlendMode::DestinationAtop,
        CompositeMode::Xor => sk::BlendMode::Xor,
        CompositeMode::Plus => sk::BlendMode::Plus,
        CompositeMode::Screen => sk::BlendMode::Screen,
        CompositeMode::Overlay => sk::BlendMode::Overlay,
        CompositeMode::Darken => sk::BlendMode::Darken,
        CompositeMode::Lighten => sk::BlendMode::Lighten,
        CompositeMode::ColorDodge => sk::BlendMode::ColorDodge,
        CompositeMode::ColorBurn => sk::BlendMode::ColorBurn,
        CompositeMode::HardLight => sk::BlendMode::HardLight,
        CompositeMode::SoftLight => sk::BlendMode::SoftLight,
        CompositeMode::Difference => sk::BlendMode::Difference,
        CompositeMode::Exclusion => sk::BlendMode::Exclusion,
        CompositeMode::Multiply => sk::BlendMode::Multiply,
        CompositeMode::HslHue => sk::BlendMode::Hue,
        CompositeMode::HslSaturation => sk::BlendMode::Saturation,
        CompositeMode::HslColor => sk::BlendMode::Color,
        CompositeMode::HslLuminosity => sk::BlendMode::Luminosity,
        _ => sk::BlendMode::SourceOver,
    }
}
