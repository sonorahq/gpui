use crate::ImageFrame;
use crate::{
    AssetSource, DevicePixels, Font, FontId, FontStyle, FontWeight, GenericFontFamily, IsZero,
    RenderImage, Result, SharedString, Size, TextSystem,
    file_system::{FileSystem, ReadLimit},
    size, swap_rgba_pa_to_bgra,
};
use gpui_util::collections::FxHashMap;
use parking_lot::Mutex;
use resvg::tiny_skia::Pixmap;
use smallvec::SmallVec;
use std::{
    hash::Hash,
    path::Path,
    sync::{
        Arc, LazyLock,
        atomic::{AtomicBool, Ordering},
    },
};
use usvg::{FontData, FontKey, FontResolver};

/// Scale used when supersampling SVGs.
pub const SMOOTH_SVG_SCALE_FACTOR: f32 = 2.;

#[derive(Clone, PartialEq, Hash, Eq)]
#[expect(missing_docs)]
pub struct RenderSvgParams {
    pub path: SharedString,
    pub size: Size<DevicePixels>,
}

/// A monochrome SVG raster and its original document dimensions.
pub struct SvgAlphaMask {
    /// Dimensions in SVG units, before scaling and rounding.
    pub intrinsic_size: Size<f32>,
    /// Dimensions of the raster to upload.
    pub size: Size<DevicePixels>,
    /// One alpha byte per raster pixel.
    pub bytes: Vec<u8>,
}

#[derive(Clone)]
/// A struct holding everything necessary to render SVGs.
pub struct SvgRenderer {
    asset_source: Arc<dyn AssetSource>,
    text_system: Arc<TextSystem>,
}

/// A parsed SVG document that can be rasterized at any scale.
///
/// Produced by [`SvgRenderer::parse_svg`] and rasterized by
/// [`SvgRenderer::render_parsed`]. Parsing resolves fonts and converts text
/// to paths, so callers that need to rasterize the same SVG at multiple
/// scales should retain this value to avoid re-paying the parse cost.
pub struct ParsedSvg {
    tree: usvg::Tree,
    contains_raster_image: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum SvgContent<'a> {
    Embedded,
    Bytes(&'a [u8]),
    Parsed(&'a ParsedSvg),
}

impl SvgContent<'_> {
    pub(crate) fn atlas_path(self, path: &SharedString) -> SharedString {
        // Keep ordinary asset paths allocation-free, but escape the namespace
        // reserved for generated keys even when the asset name is itself a key.
        match self {
            Self::Embedded if path.starts_with("__") => format!("__embedded_svg__{path}").into(),
            Self::Bytes(_) if !path.starts_with("__binary_svg__") => {
                format!("__bytes_svg__{path}").into()
            }
            Self::Embedded | Self::Bytes(_) | Self::Parsed(_) => path.clone(),
        }
    }
}

/// The font of an SVG `<text>` element, as the values of its presentation attributes.
#[derive(Clone, Copy, Debug)]
pub struct SvgTextFont<'a> {
    /// The `font-family` list.
    pub family: &'a str,
    /// The `font-size`, in pixels.
    pub size: f32,
    /// The `font-weight`.
    pub weight: &'a str,
    /// The `font-style`.
    pub style: &'a str,
}

/// The size in which to rasterize the SVG.
#[derive(Clone, Copy)]
pub enum SvgSize {
    /// A width in device pixels. The SVG retains its aspect ratio.
    Size(Size<DevicePixels>),
    /// An exact width and height in device pixels.
    ExactSize(Size<DevicePixels>),
    /// A logical scaling factor to apply to the size provided by the SVG.
    ScaleFactor(f32),
}

impl From<f32> for SvgSize {
    fn from(scale_factor: f32) -> Self {
        Self::ScaleFactor(scale_factor)
    }
}

impl SvgRenderer {
    /// Creates a renderer using the application's assets and registered fonts.
    pub fn new(asset_source: Arc<dyn AssetSource>, text_system: Arc<TextSystem>) -> Self {
        Self {
            asset_source,
            text_system,
        }
    }

    /// Parses SVG data into a [`ParsedSvg`] that can be rasterized at any scale.
    /// Images must be embedded as data URLs; file references are ignored.
    pub fn parse_svg(&self, bytes: &[u8]) -> Result<ParsedSvg, usvg::Error> {
        self.parse_with_resolver(bytes, Box::new(|_, _, _| None))
    }

    fn parse_with_resolver(
        &self,
        bytes: &[u8],
        resolve_string: usvg::ImageHrefStringResolverFn<'_>,
    ) -> Result<ParsedSvg, usvg::Error> {
        let contains_raster_image = AtomicBool::new(false);
        let resolve_data = usvg::ImageHrefResolver::default_data_resolver();
        let resolvers = usvg::Resolvers {
            font: &SvgFonts(&self.text_system),
            image_href: usvg::ImageHrefResolver {
                resolve_data: Box::new(|mime, bytes, options, resolvers| {
                    if is_gzip(&bytes) {
                        return None;
                    }
                    let image = resolve_data(mime, bytes, options, resolvers)?;
                    if !fits_in_memory(&image) {
                        log::warn!("svg: leaving out an image larger than an SVG may hold");
                        return None;
                    }
                    if !matches!(image, usvg::ImageKind::SVG(_)) {
                        contains_raster_image.store(true, Ordering::Relaxed);
                    }
                    Some(image)
                }),
                resolve_string,
            },
        };
        static OPTIONS: LazyLock<usvg::Options> = LazyLock::new(usvg::Options::default);
        let tree = usvg::Tree::from_data(bytes, &OPTIONS, &resolvers)?;
        Ok(ParsedSvg {
            tree,
            contains_raster_image: contains_raster_image.load(Ordering::Relaxed),
        })
    }

    /// Loads an SVG and its directly referenced images through `fs`. Relative
    /// paths are resolved against the document's directory. Up to 64 distinct
    /// paths are read, with a combined limit of 128 MiB. Missing, denied and
    /// oversized images are omitted. Nested SVGs cannot request further files.
    ///
    /// Paths may be absolute or contain `..`. Use [`Self::parse_svg`] for
    /// untrusted bytes that should not be able to request files.
    pub(crate) async fn load_svg(&self, path: &Path, fs: &dyn FileSystem) -> Result<ParsedSvg> {
        let bytes = fs.read(path, ReadLimit::Unlimited).await?;
        Ok(self.prepare_svg(&bytes, path, fs).await?)
    }

    pub(crate) async fn prepare_svg(
        &self,
        bytes: &[u8],
        path: &Path,
        fs: &dyn FileSystem,
    ) -> Result<ParsedSvg, usvg::Error> {
        const MAX_REFERENCES: usize = 64;
        const MAX_REFERENCED_BYTES: u64 = 128 * 1024 * 1024;

        let directory = path.parent().unwrap_or(Path::new(""));
        let paths = Mutex::new(Vec::new());
        let parsed = self.parse_with_resolver(
            bytes,
            Box::new(|href, _, _| {
                let mut paths = paths.lock();
                if paths.len() >= MAX_REFERENCES || href.is_empty() || href.starts_with('#') {
                    return None;
                }
                if !Path::new(href).is_absolute() && url::Url::parse(href).is_ok() {
                    return None;
                }
                let path = directory.join(href);
                if !paths.contains(&path) {
                    paths.push(path);
                }
                None
            }),
        )?;
        let paths = paths.into_inner();
        if paths.is_empty() {
            return Ok(parsed);
        }
        drop(parsed);

        // Read in document order so each request can enforce the remaining budget.
        let mut remaining = MAX_REFERENCED_BYTES;
        let mut images = FxHashMap::default();
        for path in paths {
            if remaining == 0 {
                break;
            }
            let Ok(data) = fs.read(&path, ReadLimit::Bytes(remaining)).await else {
                continue;
            };
            let Some(left) = remaining.checked_sub(data.len() as u64) else {
                break;
            };
            remaining = left;
            images.insert(path, Arc::new(data));
        }

        self.parse_with_resolver(
            bytes,
            Box::new(|href, options, resolvers| {
                let data = images.get(&directory.join(href))?;
                // usvg's text/plain resolver sniffs raster formats and otherwise
                // parses a nested SVG with external references disabled.
                (resolvers.image_href.resolve_data)("text/plain", data.clone(), options, resolvers)
            }),
        )
    }

    /// Returns the advance of `text` drawn by this renderer as a single line of SVG `<text>`.
    pub fn measure_text_width(
        &self,
        text: &str,
        font: &SvgTextFont<'_>,
    ) -> Result<f32, usvg::Error> {
        let mut svg = String::from(
            r#"<svg xmlns="http://www.w3.org/2000/svg"><text xml:space="preserve" text-decoration="underline" font-family=""#,
        );
        push_xml_escaped(&mut svg, font.family);
        svg.push_str(r#"" font-weight=""#);
        push_xml_escaped(&mut svg, font.weight);
        svg.push_str(r#"" font-style=""#);
        push_xml_escaped(&mut svg, font.style);
        let size = font.size;
        svg.push_str(&format!(r#"" font-size="{size}">"#));
        push_xml_escaped(&mut svg, text);
        svg.push_str("</text></svg>");

        let ParsedSvg { tree, .. } = self.parse_svg(svg.as_bytes())?;
        Ok(underline_width(tree.root()))
    }

    /// Rasterizes a previously parsed SVG into an image buffer.
    pub fn render_parsed(
        &self,
        svg: &ParsedSvg,
        size: impl Into<SvgSize>,
    ) -> Result<Arc<RenderImage>, usvg::Error> {
        rasterize_image(&svg.tree, size.into()).map(Arc::new)
    }

    /// Renders the given bytes into an image buffer.
    ///
    /// Vector-only SVGs are rasterized again at their painted size. SVGs containing
    /// raster images reuse the initial bitmap to avoid decoding them during paint.
    pub fn render_single_frame(
        &self,
        bytes: &[u8],
        scale_factor: f32,
    ) -> Result<Arc<RenderImage>, usvg::Error> {
        self.parse_svg(bytes)?.into_image(scale_factor)
    }

    pub(crate) fn with_svg<T>(
        &self,
        path: &str,
        content: SvgContent<'_>,
        f: impl FnOnce(&ParsedSvg) -> Result<T>,
    ) -> Result<Option<T>> {
        let parsed;
        let svg = match content {
            SvgContent::Embedded => {
                let Some(bytes) = self.asset_source.load(path)? else {
                    return Ok(None);
                };
                parsed = self.parse_svg(&bytes)?;
                &parsed
            }
            SvgContent::Bytes(bytes) => {
                parsed = self.parse_svg(bytes)?;
                &parsed
            }
            SvgContent::Parsed(svg) => svg,
        };
        f(svg).map(Some)
    }
}

impl ParsedSvg {
    /// The width and height that the document declares, in SVG user units and
    /// before any scaling. Use it to lay out an SVG before rasterizing it.
    pub fn intrinsic_size(&self) -> Size<f32> {
        let dimensions = self.tree.size();
        size(dimensions.width(), dimensions.height())
    }

    pub(crate) fn render_alpha_mask(
        &self,
        requested_size: Size<DevicePixels>,
        max_dimension: DevicePixels,
    ) -> Result<SvgAlphaMask> {
        anyhow::ensure!(!requested_size.is_zero(), "can't render at a zero size");
        let pixmap = rasterize_tree(&self.tree, SvgSize::Size(requested_size), max_dimension)?;
        let size = Size::new(
            DevicePixels(pixmap.width() as i32),
            DevicePixels(pixmap.height() as i32),
        );
        let bytes = pixmap.pixels().iter().map(|p| p.alpha()).collect();
        Ok(SvgAlphaMask {
            intrinsic_size: self.intrinsic_size(),
            size,
            bytes,
        })
    }

    pub(crate) fn into_image(self, scale_factor: f32) -> Result<Arc<RenderImage>, usvg::Error> {
        let mut image = rasterize_image(&self.tree, SvgSize::ScaleFactor(scale_factor))?;
        if !self.contains_raster_image {
            image.svg = Some(Arc::new(self));
        }
        Ok(Arc::new(image))
    }

    /// Dimensions of the atlas tile, limited to 64 MiB and both pixmap and atlas side limits.
    pub(crate) fn paint_raster_size(
        requested_size: Size<DevicePixels>,
        max_dimension: DevicePixels,
    ) -> Size<DevicePixels> {
        const MAX_PAINT_PIXELS: f64 = 4096.0 * 4096.0;
        let pixels = f64::from(requested_size.width.0) * f64::from(requested_size.height.0);
        let requested_size = if pixels > MAX_PAINT_PIXELS {
            let scale = (MAX_PAINT_PIXELS / pixels).sqrt();
            requested_size.map(|length| DevicePixels((f64::from(length.0) * scale).max(1.0) as i32))
        } else {
            requested_size
        };
        let (width, height) = cap_pixmap_sides(
            requested_size.width.0 as f32,
            requested_size.height.0 as f32,
            max_dimension,
        );
        size(DevicePixels(width as i32), DevicePixels(height as i32))
    }

    /// Rasterizes in straight BGRA for the image atlas.
    pub(crate) fn rasterize_for_paint(
        &self,
        requested_size: Size<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>), usvg::Error> {
        const MAX_SUPERSAMPLED_PIXELS: i64 = 256 * 256;
        let requested_size = Self::paint_raster_size(requested_size, MAX_SIZE);
        let pixels = i64::from(requested_size.width.0) * i64::from(requested_size.height.0);
        let factor = SMOOTH_SVG_SCALE_FACTOR as i32;
        let supersample = pixels <= MAX_SUPERSAMPLED_PIXELS
            && requested_size.width.0.max(requested_size.height.0) <= MAX_SIZE.0 / factor;
        let sample_size = if supersample {
            requested_size.map(|length| DevicePixels(length.0 * factor))
        } else {
            requested_size
        };
        let pixmap = rasterize_tree(&self.tree, SvgSize::ExactSize(sample_size), MAX_SIZE)?;
        let mut bytes = if supersample {
            downsample_premultiplied(pixmap.data(), pixmap.width() as usize)
        } else {
            pixmap.take()
        };
        convert_to_bgra(&mut bytes);
        Ok((requested_size, bytes))
    }
}

/// Whether `bytes` are gzip, which usvg unpacks without a limit.
fn is_gzip(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0x1f, 0x8b])
}

/// Whether the pixels of an image embedded in an SVG are few enough to decode. The decoders
/// allocate what the header claims before they read a pixel, and an allocation that fails
/// aborts the process.
#[cfg(feature = "image")]
fn fits_in_memory(image: &usvg::ImageKind) -> bool {
    const MAX_PIXELS: u64 = 8192 * 8192;

    let (format, data) = match image {
        usvg::ImageKind::JPEG(data) => (image::ImageFormat::Jpeg, data),
        usvg::ImageKind::PNG(data) => (image::ImageFormat::Png, data),
        usvg::ImageKind::GIF(data) => (image::ImageFormat::Gif, data),
        usvg::ImageKind::WEBP(data) => (image::ImageFormat::WebP, data),
        usvg::ImageKind::SVG(_) => return true,
    };
    image::ImageReader::with_format(std::io::Cursor::new(data.as_slice()), format)
        .into_dimensions()
        .is_ok_and(|(width, height)| u64::from(width) * u64::from(height) <= MAX_PIXELS)
}

/// Without the `image` feature no embedded image is ever decoded.
#[cfg(not(feature = "image"))]
fn fits_in_memory(_: &usvg::ImageKind) -> bool {
    true
}

fn rasterize_image(tree: &usvg::Tree, size: SvgSize) -> Result<RenderImage, usvg::Error> {
    let (size, image_scale_factor) = match size {
        SvgSize::Size(size) => (SvgSize::Size(size), 1.0),
        SvgSize::ExactSize(size) => (SvgSize::ExactSize(size), 1.0),
        SvgSize::ScaleFactor(scale_factor) => (
            SvgSize::ScaleFactor(scale_factor * SMOOTH_SVG_SCALE_FACTOR),
            SMOOTH_SVG_SCALE_FACTOR,
        ),
    };
    let pixmap = rasterize_tree(tree, size, MAX_SIZE)?;
    let (width, height) = (pixmap.width(), pixmap.height());
    let mut rgba = pixmap.take();
    convert_to_bgra(&mut rgba);
    let frame = ImageFrame::from_bgra(width, height, rgba, std::time::Duration::ZERO)
        .expect("pixmap has exactly four bytes per pixel");
    let mut image = RenderImage::from_frames([frame]);
    image.scale_factor = image_scale_factor;
    Ok(image)
}

/// Averages each 2x2 block of premultiplied RGBA pixels into one pixel.
///
/// Averaging premultiplied values weighs each color by its coverage, so transparent pixels
/// don't darken the edge and two colors separated by a gap don't muddy each other.
fn downsample_premultiplied(rgba: &[u8], width: usize) -> Vec<u8> {
    const { assert!(SMOOTH_SVG_SCALE_FACTOR == 2.) }
    let row = width * 4;
    let mut out = vec![0; rgba.len() / 4];
    for (rows, out_row) in rgba
        .chunks_exact(row * 2)
        .zip(out.chunks_exact_mut(row / 2))
    {
        let (top, bottom) = rows.split_at(row);
        for ((top, bottom), pixel) in top
            .chunks_exact(8)
            .zip(bottom.chunks_exact(8))
            .zip(out_row.chunks_exact_mut(4))
        {
            for channel in 0..4 {
                let sum = u16::from(top[channel])
                    + u16::from(top[channel + 4])
                    + u16::from(bottom[channel])
                    + u16::from(bottom[channel + 4]);
                pixel[channel] = ((sum + 2) / 4) as u8;
            }
        }
    }
    out
}

fn convert_to_bgra(rgba: &mut [u8]) {
    for pixel in rgba.chunks_exact_mut(4) {
        swap_rgba_pa_to_bgra(pixel);
    }
}

/// Limit pixmap dimensions to avoid texture allocation panics (#56466).
const MAX_SIZE: DevicePixels = DevicePixels(8192);

fn cap_pixmap_sides(width: f32, height: f32, max_dimension: DevicePixels) -> (f32, f32) {
    let limit = MAX_SIZE.min(max_dimension).0 as f32;
    if width.max(height) <= limit || width <= 0.0 || height <= 0.0 {
        return (width, height);
    }
    if width >= height {
        (limit, (height / width * limit).floor().max(1.0))
    } else {
        ((width / height * limit).floor().max(1.0), limit)
    }
}

fn rasterize_tree(
    tree: &usvg::Tree,
    size: SvgSize,
    max_dimension: DevicePixels,
) -> Result<Pixmap, usvg::Error> {
    let svg_size = tree.size();
    let (width, height) = match size {
        SvgSize::Size(size) => {
            let scale = i32::from(size.width) as f32 / svg_size.width();
            (svg_size.width() * scale, svg_size.height() * scale)
        }
        SvgSize::ExactSize(size) => (i32::from(size.width) as f32, i32::from(size.height) as f32),
        SvgSize::ScaleFactor(scale) => (svg_size.width() * scale, svg_size.height() * scale),
    };

    if width > MAX_SIZE.0 as f32 {
        log::warn!("Attempted to render pixmap where width ({width}) > MAX_SIZE ({MAX_SIZE:?})");
    }
    if height > MAX_SIZE.0 as f32 {
        log::warn!("Attempted to render pixmap where height ({height}) > MAX_SIZE ({MAX_SIZE:?})");
    }
    let (width, height) = cap_pixmap_sides(width, height, max_dimension);

    // Render the SVG to a pixmap with the specified width and height.
    let mut pixmap = resvg::tiny_skia::Pixmap::new(width as u32, height as u32)
        .ok_or(usvg::Error::InvalidSize)?;

    let transform = resvg::tiny_skia::Transform::from_scale(
        width / svg_size.width(),
        height / svg_size.height(),
    );

    resvg::render(tree, transform, &mut pixmap.as_mut());

    Ok(pixmap)
}

struct SvgFonts<'a>(&'a TextSystem);

impl FontResolver for SvgFonts<'_> {
    fn select_font(&self, font: &usvg::Font) -> Option<FontKey> {
        let generic = |family| self.0.platform().generic_font_family(family);
        let families = font.families().iter().filter_map(|family| match family {
            usvg::FontFamily::Named(name) => Some(name.clone().into()),
            usvg::FontFamily::Serif => generic(GenericFontFamily::Serif),
            usvg::FontFamily::SansSerif => generic(GenericFontFamily::SansSerif),
            usvg::FontFamily::Monospace => generic(GenericFontFamily::Monospace),
            usvg::FontFamily::Cursive => generic(GenericFontFamily::Cursive),
            usvg::FontFamily::Fantasy => generic(GenericFontFamily::Fantasy),
        });
        let descriptor = Font {
            weight: FontWeight(f32::from(font.weight())),
            style: match font.style() {
                usvg::FontStyle::Normal => FontStyle::Normal,
                usvg::FontStyle::Italic => FontStyle::Italic,
                usvg::FontStyle::Oblique => FontStyle::Oblique,
            },
            ..Font::default()
        };
        self.0
            .resolve_font_stack(descriptor, families)
            .map(|id| FontKey(id.0 as u64))
    }

    fn select_fallback(&self, ch: char, _: &usvg::Font, used: &[FontKey]) -> Option<FontKey> {
        let excluded = used
            .iter()
            .map(|key| FontId(key.0 as usize))
            .collect::<SmallVec<[_; 4]>>();
        let id = self
            .0
            .platform()
            .fallback_font(*excluded.first()?, ch, &excluded)?;
        Some(FontKey(id.0 as u64))
    }

    fn load(&self, key: FontKey) -> Option<FontData> {
        let crate::FontData { data, index } =
            self.0.platform().font_data(FontId(key.0 as usize))?;
        Some(FontData { data, index })
    }
}

fn underline_width(group: &usvg::Group) -> f32 {
    group.children().iter().fold(0., |width, node| {
        width
            + match node {
                usvg::Node::Text(text) => text
                    .layouted()
                    .iter()
                    .filter_map(|span| span.underline.as_ref())
                    .fold(0., |width, underline| {
                        width + underline.data().bounds().width()
                    }),
                usvg::Node::Group(group) => underline_width(group),
                usvg::Node::Path(_) | usvg::Node::Image(_) => 0.,
            }
    })
}

fn push_xml_escaped(xml: &mut String, text: &str) {
    for character in text.chars() {
        match character {
            '&' => xml.push_str("&amp;"),
            '<' => xml.push_str("&lt;"),
            '>' => xml.push_str("&gt;"),
            '"' => xml.push_str("&quot;"),
            '\t' | '\n' | '\r' => xml.push(character),
            '\u{0}'..='\u{1f}' | '\u{fffe}' | '\u{ffff}' => {}
            _ => xml.push(character),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Bounds, FontMetrics, FontRun, GlyphId, LineLayout, Pixels, PlatformTextSystem,
        RenderGlyphParams, TextRenderingMode,
    };
    use std::borrow::Cow;

    const IBM_PLEX_REGULAR: &[u8] =
        include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf");
    const LILEX_REGULAR: &[u8] = include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf");

    #[derive(Default)]
    struct TestFonts(Mutex<Vec<Cow<'static, [u8]>>>);

    impl PlatformTextSystem for TestFonts {
        fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
            self.0.lock().extend(fonts);
            Ok(())
        }

        fn font_id(&self, descriptor: &Font) -> Result<FontId> {
            match descriptor.family.as_ref() {
                ".SystemUIFont"
                    if descriptor.weight == FontWeight::BOLD
                        && descriptor.style == FontStyle::Italic =>
                {
                    Ok(FontId(0))
                }
                "IBM Plex Sans" => Ok(FontId(0)),
                "Lilex" => Ok(FontId(1)),
                name => anyhow::bail!("unknown font: {name}"),
            }
        }

        fn generic_font_family(&self, family: GenericFontFamily) -> Option<SharedString> {
            Some(
                match family {
                    GenericFontFamily::Monospace => "Lilex",
                    GenericFontFamily::Serif
                    | GenericFontFamily::SansSerif
                    | GenericFontFamily::Cursive
                    | GenericFontFamily::Fantasy => "IBM Plex Sans",
                }
                .into(),
            )
        }

        fn font_data(&self, id: FontId) -> Option<crate::FontData> {
            Some(crate::FontData {
                data: Arc::new(self.0.lock().get(id.0)?.clone()),
                index: 0,
            })
        }

        fn fallback_font(&self, base: FontId, ch: char, excluded: &[FontId]) -> Option<FontId> {
            (base == FontId(0) && ch == '\u{e000}' && excluded == [base]).then_some(FontId(2))
        }

        fn all_font_names(&self) -> Vec<String> {
            unreachable!()
        }
        fn font_metrics(&self, _: FontId) -> FontMetrics {
            unreachable!()
        }
        fn typographic_bounds(&self, _: FontId, _: GlyphId) -> Result<Bounds<f32>> {
            unreachable!()
        }
        fn advance(&self, _: FontId, _: GlyphId) -> Result<Size<f32>> {
            unreachable!()
        }
        fn glyph_for_char(&self, _: FontId, _: char) -> Option<GlyphId> {
            unreachable!()
        }
        fn glyph_raster_bounds(&self, _: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
            unreachable!()
        }
        fn rasterize_glyph(
            &self,
            _: &RenderGlyphParams,
            _: Bounds<DevicePixels>,
        ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
            unreachable!()
        }
        fn layout_line(&self, _: &str, _: Pixels, _: &[FontRun]) -> LineLayout {
            unreachable!()
        }
        fn recommended_rendering_mode(&self, _: FontId, _: Pixels) -> TextRenderingMode {
            unreachable!()
        }
    }

    fn test_renderer() -> SvgRenderer {
        let system = Arc::new(TextSystem::new(Arc::new(TestFonts::default())));
        let renderer = SvgRenderer::new(Arc::new(()), system.clone());
        system
            .add_fonts(vec![
                Cow::Borrowed(IBM_PLEX_REGULAR),
                Cow::Borrowed(LILEX_REGULAR),
            ])
            .unwrap();
        renderer
    }

    /// A PNG of 45 bytes whose header claims a picture of petabytes.
    #[test]
    fn an_embedded_image_that_claims_too_much_is_left_out() {
        let renderer = test_renderer();
        let png = "iVBORw0KGgoAAAANSUhEUgAPQkB/////CAYAAAAmIq/zAAAAAElEQVQ1rwYe";
        let svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><image width="8" height="8" href="data:image/png;base64,{png}"/></svg>"#
        );
        assert!(renderer.render_single_frame(svg.as_bytes(), 1.).is_ok());
        let parsed = renderer.parse_svg(svg.as_bytes()).unwrap();
        assert!(!parsed.contains_raster_image);
    }

    #[test]
    fn svg_images_only_resolve_inline_data() {
        let renderer = test_renderer();
        let image_count = |href: &str| {
            let document = format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">
                    <image href="{href}" width="10" height="10"/>
                </svg>"#
            );
            let ParsedSvg { tree, .. } = renderer.parse_svg(document.as_bytes()).unwrap();
            tree.root().children().len()
        };
        assert_eq!(
            image_count("data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=="),
            1
        );
        assert_eq!(
            image_count(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/examples/image/app-icon.png"
            )),
            0
        );
    }

    #[test]
    fn renders_parsed_svg_at_requested_size() -> Result<()> {
        let renderer = test_renderer();
        let svg = renderer.parse_svg(
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="24pt" height="12pt"></svg>"#,
        )?;
        let requested_size = Size::new(DevicePixels(24), DevicePixels(12));
        let image = renderer.render_parsed(&svg, SvgSize::ExactSize(requested_size))?;

        assert_eq!(image.size(0), requested_size);
        Ok(())
    }

    #[test]
    fn svg_raster_averages_colors_by_coverage() -> Result<()> {
        // Red and blue each cover a quarter of the one pixel; the rest is transparent.
        let image = test_renderer().render_single_frame(
            br##"<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2"><rect width="1" height="1" fill="#ff0000"/><rect x="1" width="1" height="1" fill="#0000ff"/></svg>"##,
            1.0,
        )?;
        let (_, pixel) = image
            .svg
            .as_ref()
            .unwrap()
            .rasterize_for_paint(Size::new(DevicePixels(1), DevicePixels(1)))?;

        // An even mix of red and blue at half alpha, in BGRA: not darkened by the
        // transparent half.
        assert!(
            pixel[0].abs_diff(128) <= 1 && pixel[1] == 0 && pixel[2].abs_diff(128) <= 1,
            "{pixel:?}"
        );
        assert_eq!(pixel[3], 128);
        Ok(())
    }

    #[test]
    fn wide_svg_supersamples_within_the_pixel_budget() -> Result<()> {
        let svg = test_renderer().parse_svg(
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="128"><rect width=".5" height=".5"/><rect x=".5" y=".5" width=".5" height=".5"/></svg>"#,
        )?;
        let target = size(DevicePixels(512), DevicePixels(128));
        let (dimensions, bytes) = svg.rasterize_for_paint(target)?;
        assert_eq!(dimensions, target);
        assert_eq!(bytes[3], 128);
        Ok(())
    }

    #[test]
    fn large_svg_raster_has_the_requested_size() -> Result<()> {
        // Large rasters skip supersampling, so they take a different path than icons.
        let image = test_renderer().render_single_frame(
            br##"<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2"><rect width="1" height="2" fill="#ff0000"/></svg>"##,
            1.0,
        )?;
        let size = Size::new(DevicePixels(257), DevicePixels(300));
        let (raster_size, bytes) = image.svg.as_ref().unwrap().rasterize_for_paint(size)?;

        assert_eq!(raster_size, size);
        assert_eq!(&bytes[..4], [0, 0, 255, 255], "left half is red");
        Ok(())
    }

    #[test]
    fn capping_large_svg_rasters_preserves_the_thin_side() -> Result<()> {
        let renderer = test_renderer();
        let svg = renderer
            .parse_svg(br#"<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>"#)?;
        let invalid = Size::new(DevicePixels(0), DevicePixels(10_000));
        assert!(matches!(
            renderer.render_parsed(&svg, SvgSize::ExactSize(invalid)),
            Err(usvg::Error::InvalidSize)
        ));
        for ((width, height), (expected_width, expected_height)) in
            [((1, 10_000), (1, 8192)), ((10_000, 1), (8192, 1))]
        {
            let size = Size::new(DevicePixels(width), DevicePixels(height));
            let image = renderer.render_parsed(&svg, SvgSize::ExactSize(size))?;
            assert_eq!(
                image.size(0),
                Size::new(DevicePixels(expected_width), DevicePixels(expected_height))
            );
        }
        Ok(())
    }

    #[test]
    fn capped_svg_raster_keeps_the_far_edge() -> Result<()> {
        let renderer = test_renderer();
        let svg = renderer.parse_svg(
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="2" height="10000">
                <rect x="1.3" width="0.7" height="10000"/>
            </svg>"#,
        )?;
        let size = Size::new(DevicePixels(2), DevicePixels(10_000));
        let image = renderer.render_parsed(&svg, SvgSize::ExactSize(size))?;

        assert_eq!(
            image.size(0),
            Size::new(DevicePixels(1), DevicePixels(8192))
        );
        let alpha = image.as_bytes(0).unwrap()[3];
        assert!(alpha > 0, "the only column should include the right edge");
        Ok(())
    }

    #[test]
    fn preserves_aspect_ratio_for_width_constrained_size() -> Result<()> {
        let renderer = test_renderer();
        let svg = renderer.parse_svg(
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="24pt" height="12pt"></svg>"#,
        )?;
        let image = renderer.render_parsed(
            &svg,
            SvgSize::Size(Size::new(DevicePixels(24), DevicePixels(24))),
        )?;

        assert_eq!(image.size(0), Size::new(DevicePixels(24), DevicePixels(12)));
        Ok(())
    }

    #[test]
    fn displacement_map_with_layer_wider_than_filter_region_does_not_panic() -> Result<()> {
        let renderer = test_renderer();
        let image = renderer.render_single_frame(
            br##"<svg xmlns="http://www.w3.org/2000/svg" width="800" height="533.333"><filter id="f" x="-5" y="-5" width="100%" height="100%" filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB"><feFlood flood-color="#808080" result="map"/><feDisplacementMap in="SourceGraphic" in2="map" scale="5" xChannelSelector="R" yChannelSelector="G"/></filter><rect width="8" height="8" transform="translate(557.05 436.333)" filter="url(#f)"/></svg>"##,
            1.,
        )?;

        let size = image.size(0);
        assert_eq!(size, Size::new(DevicePixels(1600), DevicePixels(1066)));
        let rect_center_alpha = (880 * size.width.0 as usize + 1122) * 4 + 3;
        assert_eq!(
            image.as_bytes(0).map(|bytes| bytes[rect_center_alpha]),
            Some(255)
        );
        Ok(())
    }

    #[test]
    fn renders_gzip_compressed_svg() -> Result<()> {
        let svgz = [
            0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xb3, 0x29, 0x2e, 0x4b,
            0x57, 0xa8, 0xc8, 0xcd, 0xc9, 0x2b, 0xb6, 0x55, 0xca, 0x28, 0x29, 0x29, 0xb0, 0xd2,
            0xd7, 0x2f, 0x2f, 0x2f, 0xd7, 0x2b, 0x37, 0xd6, 0xcb, 0x2f, 0x4a, 0xd7, 0x37, 0x32,
            0x30, 0x30, 0xd0, 0x07, 0xaa, 0x50, 0x52, 0x28, 0xcf, 0x4c, 0x29, 0xc9, 0xb0, 0x55,
            0x32, 0x56, 0x52, 0xc8, 0x48, 0xcd, 0x4c, 0xcf, 0x28, 0xb1, 0x55, 0x32, 0x52, 0xd2,
            0xb7, 0x03, 0x00, 0x25, 0x08, 0xdc, 0x66, 0x3e, 0x00, 0x00, 0x00,
        ];
        let image = test_renderer().render_single_frame(&svgz, 1.)?;

        assert_eq!(image.size(0), Size::new(DevicePixels(6), DevicePixels(4)));
        Ok(())
    }

    #[test]
    fn measured_text_width_matches_rasterized_advance() -> Result<()> {
        let renderer = test_renderer();
        let font = SvgTextFont {
            family: "IBM Plex Sans",
            size: 40.,
            weight: "normal",
            style: "normal",
        };
        let frame_width = rasterized_text_width(&renderer, "MM")?;
        assert!(frame_width > 0.);

        for text in ["MMMM", " ", "   ", "\u{a0}", "\u{200b}", "M\u{200b}"] {
            let measured = renderer.measure_text_width(text, &font)?;
            let rasterized = rasterized_text_width(&renderer, &format!("M{text}M"))? - frame_width;
            assert!(
                (measured - rasterized).abs() <= 1.,
                "{text:?} measured {measured}px, rasterized {rasterized}px"
            );
        }
        assert_eq!(
            renderer.measure_text_width("M\u{200b}", &font)?,
            renderer.measure_text_width("M", &font)?
        );
        assert!(renderer.measure_text_width("<&\"\u{1}>", &font)? > 0.);
        Ok(())
    }

    #[test]
    fn parsed_svgs_leave_font_data_reuse_to_the_backend() -> Result<()> {
        let renderer = test_renderer();
        let document = br#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">
            <text y="25" font-family="IBM Plex Sans">A</text>
        </svg>"#;
        let first = renderer.parse_svg(document)?.tree;
        let second = renderer.parse_svg(document)?.tree;
        assert!(!Arc::ptr_eq(
            &first.font(FontKey(0)).unwrap().data,
            &second.font(FontKey(0)).unwrap().data
        ));
        Ok(())
    }

    #[test]
    fn missing_family_retains_weight_and_style() -> Result<()> {
        let ParsedSvg { tree, .. } = test_renderer().parse_svg(
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">
                <text id="line" y="25" font-family="Missing" font-weight="bold" font-style="italic">A</text>
            </svg>"#,
        )?;
        let Some(usvg::Node::Text(line)) = tree.node_by_id("line") else {
            panic!("expected a text node");
        };
        let glyph = &line.layouted()[0].positioned_glyphs[0];
        assert!(tree.font(glyph.font).unwrap().as_bytes() == IBM_PLEX_REGULAR);
        Ok(())
    }

    #[test]
    fn generic_family_uses_the_platform_mapping() -> Result<()> {
        let ParsedSvg { tree, .. } = test_renderer().parse_svg(
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">
                <text id="line" y="25" font-family="Missing, monospace">M</text>
            </svg>"#,
        )?;
        let Some(usvg::Node::Text(line)) = tree.node_by_id("line") else {
            panic!("expected a text node");
        };
        let glyph = &line.layouted()[0].positioned_glyphs[0];
        assert!(tree.font(glyph.font).unwrap().as_bytes() == LILEX_REGULAR);
        Ok(())
    }

    #[test]
    fn svg_text_falls_back_to_format_13_glyphs() -> Result<()> {
        let renderer = test_renderer();
        let fallback = include_bytes!("../test_fonts/GpuiTestFormat13.ttf");
        renderer
            .text_system
            .add_fonts(vec![Cow::Borrowed(fallback)])?;
        // Only Plex covers Å and only the format 13 font covers U+E000.
        let ParsedSvg { tree, .. } = renderer.parse_svg(
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">
                <text id="line" y="25" font-family="IBM Plex Sans">&#xC5;&#xE000;</text>
            </svg>"#,
        )?;
        let Some(usvg::Node::Text(line)) = tree.node_by_id("line") else {
            panic!("expected a text node");
        };
        let mut glyphs = line
            .layouted()
            .iter()
            .flat_map(|span| &span.positioned_glyphs);
        let primary = glyphs.next().unwrap();
        let replacement = glyphs.next().unwrap();
        assert!(tree.font(primary.font).unwrap().as_bytes() == IBM_PLEX_REGULAR);
        assert!(tree.font(replacement.font).unwrap().as_bytes() == fallback);
        assert_ne!(replacement.id.0, 0);
        Ok(())
    }

    #[test]
    fn text_with_split_glyph_clusters_in_mixed_fonts_does_not_panic() {
        let renderer = test_renderer();

        // A base letter followed by a stack of combining marks. Under HarfBuzz's
        // default cluster merging every mark glyph shares the base's byte index,
        // which is the "glyph splitting" condition that triggered the panic. The
        // chunk must use two different fonts so the buggy merge path runs.
        let zalgo = "e\u{0301}\u{0302}\u{0303}\u{0304}\u{0306}\u{0307}\u{0308}\u{030a}";
        let svg = format!(
            r#"<svg viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg"><text font-family="Lilex" font-size="32">{zalgo}<tspan font-family="IBM Plex Sans">{zalgo}</tspan></text></svg>"#
        );

        // Before the fix this aborts via panic with a message like
        // "removal index (is 5) should be < len (is 5)".
        renderer
            .parse_svg(svg.as_bytes())
            .expect("SVG with mixed-font text should parse");
    }

    fn rasterized_text_width(renderer: &SvgRenderer, text: &str) -> Result<f32> {
        let svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="400" height="60"><text xml:space="preserve" x="10" y="45" font-family="IBM Plex Sans" font-size="40">{text}</text></svg>"#
        );
        let svg = renderer.parse_svg(svg.as_bytes())?;
        let pixmap = rasterize_tree(&svg.tree, SvgSize::ScaleFactor(1.), MAX_SIZE)?;
        let width = pixmap.width() as usize;
        let inked_columns = (0..width)
            .filter(|column| {
                pixmap
                    .pixels()
                    .iter()
                    .skip(*column)
                    .step_by(width)
                    .any(|pixel| pixel.alpha() > 0)
            })
            .collect::<Vec<_>>();
        Ok(match (inked_columns.first(), inked_columns.last()) {
            (Some(first), Some(last)) => (last - first + 1) as f32,
            _ => 0.,
        })
    }
}
