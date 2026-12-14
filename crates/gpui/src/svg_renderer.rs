use crate::{
    AssetSource, DevicePixels, IsZero, RenderImage, Result, SharedString, Size,
    swap_rgba_pa_to_bgra,
};
use gpui_util::collections::FxHashMap;
use icu_properties::{CodePointSetData, props::EmojiPresentation};
use image::Frame;
use parking_lot::Mutex;
use resvg::tiny_skia::Pixmap;
use skrifa::{FontRef, MetadataProvider};
use smallvec::SmallVec;
use std::{
    hash::Hash,
    path::PathBuf,
    sync::{Arc, LazyLock, OnceLock},
};
use usvg::{FontData, FontKey, FontResolver, fontdb};

const EMOJI_FONT_FAMILIES: &[&str] = cfg_select! {
    target_os = "macos" => &["Apple Color Emoji", ".AppleColorEmojiUI"],
    target_os = "windows" => &["Segoe UI Emoji", "Segoe UI Symbol"],
    any(target_os = "linux", target_os = "freebsd") => &[
        "Noto Color Emoji",
        "Emoji One",
        "Twitter Color Emoji",
        "JoyPixels",
    ],
    _ => &[],
};

fn is_emoji_presentation(c: char) -> bool {
    CodePointSetData::new::<EmojiPresentation>().contains(c)
}

fn font_has_char(db: &usvg::fontdb::Database, id: usvg::fontdb::ID, ch: char) -> bool {
    db.with_face_data(id, |font_data, face_index| {
        FontRef::from_index(font_data, face_index)
            .ok()
            .and_then(|face| face.charmap().map(ch))
            .is_some()
    })
    .unwrap_or(false)
}

fn select_emoji_font(
    ch: char,
    fonts: &[usvg::fontdb::ID],
    db: &usvg::fontdb::Database,
    families: &[&str],
) -> Option<usvg::fontdb::ID> {
    for family_name in families {
        let query = usvg::fontdb::Query {
            families: &[usvg::fontdb::Family::Name(family_name)],
            weight: usvg::fontdb::Weight(400),
            stretch: usvg::fontdb::Stretch::Normal,
            style: usvg::fontdb::Style::Normal,
        };

        let Some(id) = db.query(&query) else {
            continue;
        };

        if fonts.contains(&id) || !font_has_char(db, id, ch) {
            continue;
        }

        return Some(id);
    }

    None
}

/// When rendering SVGs, we render them at twice the size to get a higher-quality result.
pub const SMOOTH_SVG_SCALE_FACTOR: f32 = 2.;

#[derive(Clone, PartialEq, Hash, Eq)]
#[expect(missing_docs)]
pub struct RenderSvgParams {
    pub path: SharedString,
    pub size: Size<DevicePixels>,
}

#[derive(Clone)]
/// A struct holding everything necessary to render SVGs.
pub struct SvgRenderer {
    asset_source: Arc<dyn AssetSource>,
    fonts: Arc<OnceLock<FontDatabase>>,
}

/// A parsed SVG document that can be rasterized at any scale.
///
/// Produced by [`SvgRenderer::parse_svg`] and rasterized by
/// [`SvgRenderer::render_parsed`]. Parsing resolves fonts and converts text
/// to paths, so callers that need to rasterize the same SVG at multiple
/// scales should retain this value to avoid re-paying the parse cost.
pub struct ParsedSvg(usvg::Tree);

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
    /// Creates a new SVG renderer with the provided asset source.
    pub fn new(asset_source: Arc<dyn AssetSource>) -> Self {
        Self {
            asset_source,
            fonts: Arc::new(OnceLock::new()),
        }
    }

    /// Initializes this renderer and its clones with only the supplied fonts, in fallback
    /// order, instead of system fonts. Call before parsing any SVG containing text.
    #[cfg(any(test, feature = "test-support"))]
    pub fn init_test_fonts(&self, fonts: &[&'static [u8]]) {
        let mut db = fontdb::Database::new();
        for &font in fonts {
            db.load_font_source(fontdb::Source::Binary(Arc::new(font)));
        }
        fix_generic_font_families(&mut db);
        assert!(
            self.fonts.set(FontDatabase::new(db)).is_ok(),
            "SVG fonts already initialized"
        );
    }

    fn fonts(&self) -> &FontDatabase {
        static SYSTEM_FONT_DB: LazyLock<fontdb::Database> = LazyLock::new(|| {
            let mut db = fontdb::Database::new();
            db.load_system_fonts();
            db
        });

        self.fonts.get_or_init(|| {
            let mut db = SYSTEM_FONT_DB.clone();
            load_bundled_fonts(&*self.asset_source, &mut db);
            fix_generic_font_families(&mut db);
            FontDatabase::new(db)
        })
    }

    /// Parses SVG data into a [`ParsedSvg`] that can be rasterized at any scale.
    pub fn parse_svg(&self, bytes: &[u8]) -> Result<ParsedSvg, usvg::Error> {
        let resolvers = usvg::Resolvers {
            font: &SvgFonts(self),
            ..Default::default()
        };
        static OPTIONS: LazyLock<usvg::Options> = LazyLock::new(usvg::Options::default);
        usvg::Tree::from_data(bytes, &OPTIONS, &resolvers).map(ParsedSvg)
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

        let ParsedSvg(tree) = self.parse_svg(svg.as_bytes())?;
        Ok(underline_width(tree.root()))
    }

    /// Rasterizes a previously parsed SVG into an image buffer.
    pub fn render_parsed(
        &self,
        svg: &ParsedSvg,
        size: impl Into<SvgSize>,
    ) -> Result<Arc<RenderImage>, usvg::Error> {
        let (size, image_scale_factor) = match size.into() {
            SvgSize::Size(size) => (SvgSize::Size(size), 1.0),
            SvgSize::ExactSize(size) => (SvgSize::ExactSize(size), 1.0),
            SvgSize::ScaleFactor(scale_factor) => (
                SvgSize::ScaleFactor(scale_factor * SMOOTH_SVG_SCALE_FACTOR),
                SMOOTH_SVG_SCALE_FACTOR,
            ),
        };
        let pixmap = rasterize_tree(&svg.0, size)?;
        let mut buffer =
            image::ImageBuffer::from_raw(pixmap.width(), pixmap.height(), pixmap.take()).unwrap();

        for pixel in buffer.chunks_exact_mut(4) {
            swap_rgba_pa_to_bgra(pixel);
        }

        let mut image = RenderImage::new(SmallVec::from_const([Frame::new(buffer)]));
        image.scale_factor = image_scale_factor;
        Ok(Arc::new(image))
    }

    /// Renders the given bytes into an image buffer.
    pub fn render_single_frame(
        &self,
        bytes: &[u8],
        scale_factor: f32,
    ) -> Result<Arc<RenderImage>, usvg::Error> {
        let svg = self.parse_svg(bytes)?;
        self.render_parsed(&svg, scale_factor)
    }

    pub(crate) fn render_alpha_mask(
        &self,
        params: &RenderSvgParams,
        bytes: Option<&[u8]>,
    ) -> Result<Option<(Size<DevicePixels>, Vec<u8>)>> {
        anyhow::ensure!(!params.size.is_zero(), "can't render at a zero size");

        let render_pixmap = |bytes| {
            let pixmap = self.render_pixmap(bytes, SvgSize::Size(params.size))?;

            // Convert the pixmap's pixels into an alpha mask.
            let size = Size::new(
                DevicePixels(pixmap.width() as i32),
                DevicePixels(pixmap.height() as i32),
            );
            let alpha_mask = pixmap
                .pixels()
                .iter()
                .map(|p| p.alpha())
                .collect::<Vec<_>>();

            Ok(Some((size, alpha_mask)))
        };

        if let Some(bytes) = bytes {
            render_pixmap(bytes)
        } else if let Some(bytes) = self.asset_source.load(&params.path)? {
            render_pixmap(&bytes)
        } else {
            Ok(None)
        }
    }

    fn render_pixmap(&self, bytes: &[u8], size: SvgSize) -> Result<Pixmap, usvg::Error> {
        let ParsedSvg(tree) = self.parse_svg(bytes)?;
        rasterize_tree(&tree, size)
    }
}

fn rasterize_tree(tree: &usvg::Tree, size: SvgSize) -> Result<Pixmap, usvg::Error> {
    // Cap the size of the rendered pixmap to avoid texture allocation panics
    // Related issue: #56466
    const MAX_SIZE: f32 = 8192.0;

    let svg_size = tree.size();
    let (mut width, mut height) = match size {
        SvgSize::Size(size) => {
            let scale = i32::from(size.width) as f32 / svg_size.width();
            (svg_size.width() * scale, svg_size.height() * scale)
        }
        SvgSize::ExactSize(size) => (i32::from(size.width) as f32, i32::from(size.height) as f32),
        SvgSize::ScaleFactor(scale) => (svg_size.width() * scale, svg_size.height() * scale),
    };

    if width > MAX_SIZE {
        log::warn!("Attempted to render pixmap where width ({width}) > MAX_SIZE ({MAX_SIZE})");
    }
    if height > MAX_SIZE {
        log::warn!("Attempted to render pixmap where height ({height}) > MAX_SIZE ({MAX_SIZE})");
    }
    let scale = (MAX_SIZE / width).min(MAX_SIZE / height).min(1.0);
    width *= scale;
    height *= scale;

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

const MAX_OWNED_FONT_BYTES: u64 = 64 * 1024 * 1024;

struct FontDatabase {
    database: fontdb::Database,
    // The database is immutable after initialization, so face indices are stable keys.
    ids: Vec<fontdb::ID>,
    files: Mutex<FontFiles>,
    fallback_faces: Mutex<FxHashMap<(FontKey, char), Option<FontKey>>>,
}

struct FontFiles {
    data: FxHashMap<PathBuf, Arc<Vec<u8>>>,
    remaining_owned_bytes: u64,
}

impl FontDatabase {
    fn new(database: fontdb::Database) -> Self {
        Self {
            ids: database.faces().map(|face| face.id).collect(),
            database,
            files: Mutex::new(FontFiles {
                data: FxHashMap::default(),
                remaining_owned_bytes: MAX_OWNED_FONT_BYTES,
            }),
            fallback_faces: Mutex::default(),
        }
    }

    fn key(&self, id: fontdb::ID) -> Option<FontKey> {
        self.ids
            .iter()
            .position(|&face| face == id)
            .map(|i| FontKey(i as u64))
    }

    fn id(&self, key: FontKey) -> Option<fontdb::ID> {
        self.ids.get(usize::try_from(key.0).ok()?).copied()
    }
}

struct SvgFonts<'a>(&'a SvgRenderer);

impl FontResolver for SvgFonts<'_> {
    fn select_font(&self, font: &usvg::Font) -> Option<FontKey> {
        use fontdb::Family;
        let fonts = self.0.fonts();
        let mut families = SmallVec::<[Family; 4]>::new();
        for family in font.families() {
            families.push(match family {
                usvg::FontFamily::Named(name) => Family::Name(name),
                usvg::FontFamily::Serif => Family::Serif,
                usvg::FontFamily::SansSerif => Family::SansSerif,
                usvg::FontFamily::Monospace => Family::Monospace,
                usvg::FontFamily::Cursive => Family::Cursive,
                usvg::FontFamily::Fantasy => Family::Fantasy,
            });
        }
        // Keep usvg's default serif fallback, then try sans-serif for system-ui.
        families.extend([Family::Serif, Family::SansSerif]);
        let id = fonts
            .database
            .query(&fontdb::Query {
                families: &families,
                weight: fontdb::Weight(font.weight()),
                stretch: font.stretch().into(),
                style: font.style().into(),
            })
            .or_else(|| fonts.ids.first().copied())?;
        fonts.key(id)
    }

    fn select_fallback(&self, ch: char, _: &usvg::Font, used: &[FontKey]) -> Option<FontKey> {
        let fonts = self.0.fonts();
        let db = &fonts.database;
        cached_fallback_face(fonts, ch, used, |excluded| {
            let excluded = excluded
                .iter()
                .map(|&key| fonts.id(key))
                .collect::<Option<SmallVec<[_; 4]>>>()?;
            if is_emoji_presentation(ch)
                && let Some(id) = select_emoji_font(ch, &excluded, db, EMOJI_FONT_FAMILIES)
            {
                return fonts.key(id);
            }
            // Match usvg's FontdbResolver: retain at least one style attribute.
            let base = db.face(*excluded.first()?)?;
            db.faces()
                .find(|face| {
                    !excluded.contains(&face.id)
                        && (face.style == base.style
                            || face.weight == base.weight
                            || face.stretch == base.stretch)
                        && font_has_char(db, face.id, ch)
                })
                .and_then(|face| fonts.key(face.id))
        })
    }

    fn load(&self, key: FontKey) -> Option<FontData> {
        let fonts = self.0.fonts();
        let (source, index) = fonts.database.face_source(fonts.id(key)?)?;
        let data = match source {
            fontdb::Source::Binary(data) | fontdb::Source::SharedFile(_, data) => data,
            fontdb::Source::File(path) => {
                // Cache by file so all faces of a collection share the same bytes.
                let mut files = fonts.files.lock();
                if let Some(data) = files.data.get(&path) {
                    return Some(FontData {
                        data: data.clone(),
                        index,
                    });
                }
                let data = Arc::new(std::fs::read(&path).ok()?);
                let size = data.len() as u64;
                if size <= files.remaining_owned_bytes {
                    files.remaining_owned_bytes -= size;
                    files.data.insert(path, data.clone());
                }
                data
            }
        };
        Some(FontData { data, index })
    }
}

const MAX_CACHED_FALLBACK_FACES: usize = 16 * 1024;

fn cached_fallback_face(
    fontdb: &FontDatabase,
    ch: char,
    fonts: &[FontKey],
    mut select: impl FnMut(&[FontKey]) -> Option<FontKey>,
) -> Option<FontKey> {
    let Some(base) = fonts.first() else {
        return select(fonts);
    };
    let key = (*base, ch);
    let cached_face = fontdb.fallback_faces.lock().get(&key).copied();
    let face = match cached_face {
        Some(face) => face,
        None => {
            let face = select(&fonts[..1]);
            let mut fallback_faces = fontdb.fallback_faces.lock();
            if fallback_faces.len() < MAX_CACHED_FALLBACK_FACES {
                fallback_faces.insert(key, face);
            }
            face
        }
    };
    match face {
        Some(face) if fonts.contains(&face) => select(fonts),
        face => face,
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

fn load_bundled_fonts(asset_source: &dyn AssetSource, db: &mut usvg::fontdb::Database) {
    let font_paths = [
        "fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf",
        "fonts/lilex/Lilex-Regular.ttf",
    ];
    for path in font_paths {
        match asset_source.load(path) {
            Ok(Some(data)) => db.load_font_data(data.into_owned()),
            Ok(None) => log::warn!("Bundled font not found: {path}"),
            Err(error) => log::warn!("Failed to load bundled font {path}: {error}"),
        }
    }
}

// fontdb defaults generic families to Microsoft fonts ("Arial", "Times New Roman")
// which aren't installed on most Linux systems. fontconfig normally overrides these,
// but when it fails the defaults remain and all generic family queries return None.
fn fix_generic_font_families(db: &mut usvg::fontdb::Database) {
    use usvg::fontdb::{Family, Query};

    let families_and_fallbacks: &[(Family<'_>, &str)] = &[
        (Family::SansSerif, "IBM Plex Sans"),
        // No serif font bundled; use sans-serif as best available fallback.
        (Family::Serif, "IBM Plex Sans"),
        (Family::Monospace, "Lilex"),
        (Family::Cursive, "IBM Plex Sans"),
        (Family::Fantasy, "IBM Plex Sans"),
    ];

    for (family, fallback_name) in families_and_fallbacks {
        let query = Query {
            families: &[*family],
            ..Default::default()
        };
        if db.query(&query).is_none() {
            match family {
                Family::SansSerif => db.set_sans_serif_family(*fallback_name),
                Family::Serif => db.set_serif_family(*fallback_name),
                Family::Monospace => db.set_monospace_family(*fallback_name),
                Family::Cursive => db.set_cursive_family(*fallback_name),
                Family::Fantasy => db.set_fantasy_family(*fallback_name),
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{borrow::Cow, cell::Cell};
    use usvg::fontdb::{Database, Family, Query};

    const IBM_PLEX_REGULAR: &[u8] =
        include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf");
    const LILEX_REGULAR: &[u8] = include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf");

    #[test]
    fn renders_parsed_svg_at_requested_size() -> Result<()> {
        let renderer = SvgRenderer::new(Arc::new(()));
        let svg = renderer.parse_svg(
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="24pt" height="12pt"></svg>"#,
        )?;
        let requested_size = Size::new(DevicePixels(24), DevicePixels(12));
        let image = renderer.render_parsed(&svg, SvgSize::ExactSize(requested_size))?;

        assert_eq!(image.size(0), requested_size);
        Ok(())
    }

    #[test]
    fn preserves_aspect_ratio_for_width_constrained_size() -> Result<()> {
        let renderer = SvgRenderer::new(Arc::new(()));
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
        let renderer = SvgRenderer::new(Arc::new(()));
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
        let image = SvgRenderer::new(Arc::new(())).render_single_frame(&svgz, 1.)?;

        assert_eq!(image.size(0), Size::new(DevicePixels(6), DevicePixels(4)));
        Ok(())
    }

    #[test]
    fn measured_text_width_matches_rasterized_advance() -> Result<()> {
        let renderer = SvgRenderer::new(Arc::new(BundledFonts));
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
    fn owns_font_bytes_within_budget() -> Result<()> {
        let font_path = |name| {
            std::env::temp_dir().join(format!(
                "gpui-svg-renderer-{}-{name}.ttf",
                std::process::id()
            ))
        };
        let (plex_path, lilex_path) = (font_path("plex"), font_path("lilex"));
        std::fs::write(&plex_path, IBM_PLEX_REGULAR)?;
        std::fs::write(&lilex_path, LILEX_REGULAR)?;
        let mut database = Database::new();
        database.load_font_file(&plex_path)?;
        database.load_font_file(&lilex_path)?;
        let renderer = SvgRenderer::new(Arc::new(()));
        let fonts = renderer.fonts.get_or_init(|| FontDatabase::new(database));
        fonts.files.lock().remaining_owned_bytes = IBM_PLEX_REGULAR.len() as u64;
        let resolver = SvgFonts(&renderer);
        let plex = resolver.load(FontKey(0)).unwrap();
        let lilex = resolver.load(FontKey(1)).unwrap();
        std::fs::remove_file(&plex_path)?;
        std::fs::remove_file(&lilex_path)?;

        assert_eq!(plex.as_bytes().len(), IBM_PLEX_REGULAR.len());
        assert_eq!(lilex.as_bytes().len(), LILEX_REGULAR.len());
        assert_eq!(fonts.files.lock().remaining_owned_bytes, 0);
        assert!(Arc::ptr_eq(
            &plex.data,
            &resolver.load(FontKey(0)).unwrap().data
        ));
        assert!(resolver.load(FontKey(1)).is_none());
        Ok(())
    }

    #[test]
    fn fallback_faces_are_remembered_until_excluded() {
        let (base, fallback) = (FontKey(0), FontKey(1));
        let fontdb = FontDatabase::new(db_with_bundled_fonts());
        let selections = Cell::new(0);
        let fallback_face = |ch, fonts: &[FontKey]| {
            cached_fallback_face(&fontdb, ch, fonts, |excluded| {
                selections.set(selections.get() + 1);
                (!excluded.contains(&fallback)).then_some(fallback)
            })
        };

        assert_eq!(fallback_face('x', &[base]), Some(fallback));
        assert_eq!(fallback_face('x', &[base]), Some(fallback));
        assert_eq!(selections.get(), 1);
        assert_eq!(fallback_face('x', &[base, fallback]), None);
        assert_eq!(selections.get(), 2);
        assert_eq!(fallback_face('y', &[base, fallback]), None);
        assert_eq!(selections.get(), 4);
        assert_eq!(fallback_face('y', &[base]), Some(fallback));
        assert_eq!(selections.get(), 4);
    }

    fn db_with_bundled_fonts() -> Database {
        let mut db = Database::new();
        db.load_font_data(IBM_PLEX_REGULAR.to_vec());
        db.load_font_data(LILEX_REGULAR.to_vec());
        db
    }

    #[test]
    fn svg_text_falls_back_to_format_13_glyphs() -> Result<()> {
        let renderer = SvgRenderer::new(Arc::new(()));
        let fallback = include_bytes!("../test_fonts/GpuiTestFormat13.ttf");
        renderer.init_test_fonts(&[IBM_PLEX_REGULAR, fallback]);
        // Only Plex covers Å and only the format 13 font covers U+E000.
        let ParsedSvg(tree) = renderer.parse_svg(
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
        let renderer = SvgRenderer::new(Arc::new(()));
        renderer
            .fonts
            .get_or_init(|| FontDatabase::new(db_with_bundled_fonts()));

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

    #[test]
    fn test_is_emoji_presentation() {
        let cases = [
            ("a", false),
            ("Z", false),
            ("1", false),
            ("#", false),
            ("*", false),
            ("漢", false),
            ("中", false),
            ("カ", false),
            ("©", false),
            ("♥", false),
            ("😀", true),
            ("✅", true),
            ("🇺🇸", true),
            // SVG fallback is not cluster-aware yet
            ("©️", false),
            ("♥️", false),
            ("1️⃣", false),
        ];
        for (s, expected) in cases {
            assert_eq!(
                is_emoji_presentation(s.chars().next().unwrap()),
                expected,
                "for char {:?}",
                s
            );
        }
    }

    #[test]
    fn fix_generic_font_families_sets_all_families() {
        let mut db = db_with_bundled_fonts();
        fix_generic_font_families(&mut db);

        let families = [
            Family::SansSerif,
            Family::Serif,
            Family::Monospace,
            Family::Cursive,
            Family::Fantasy,
        ];

        for family in families {
            let query = Query {
                families: &[family],
                ..Default::default()
            };
            assert!(
                db.query(&query).is_some(),
                "Expected generic family {family:?} to resolve after fix_generic_font_families"
            );
        }
    }

    #[test]
    fn fallback_rejects_invalid_face_data() {
        let mut db = db_with_bundled_fonts();
        let mut face = db.faces().next().unwrap().clone();
        assert!(font_has_char(&db, face.id, 'A'));

        // Both bundled fonts are standalone, so only face zero exists.
        face.index = 1;
        let invalid_index = db.push_face_info(face.clone());
        assert!(!font_has_char(&db, invalid_index, 'A'));

        face.index = 0;
        face.source = usvg::fontdb::Source::Binary(Arc::new(vec![0; 4]));
        let truncated = db.push_face_info(face);
        assert!(!font_has_char(&db, truncated, 'A'));
    }

    #[test]
    fn test_select_emoji_font_skips_family_without_glyph() {
        let db = db_with_bundled_fonts();

        let ibm_plex_sans = db
            .query(&usvg::fontdb::Query {
                families: &[usvg::fontdb::Family::Name("IBM Plex Sans")],
                weight: usvg::fontdb::Weight(400),
                stretch: usvg::fontdb::Stretch::Normal,
                style: usvg::fontdb::Style::Normal,
            })
            .unwrap();
        let lilex = db
            .query(&usvg::fontdb::Query {
                families: &[usvg::fontdb::Family::Name("Lilex")],
                weight: usvg::fontdb::Weight(400),
                stretch: usvg::fontdb::Stretch::Normal,
                style: usvg::fontdb::Style::Normal,
            })
            .unwrap();
        let selected = select_emoji_font('│', &[], &db, &["IBM Plex Sans", "Lilex"]).unwrap();

        assert_eq!(selected, lilex);
        assert!(!font_has_char(&db, ibm_plex_sans, '│'));
        assert!(font_has_char(&db, selected, '│'));
    }

    #[test]
    fn fix_generic_font_families_monospace_resolves_to_lilex() {
        let mut db = db_with_bundled_fonts();
        fix_generic_font_families(&mut db);

        let query = Query {
            families: &[Family::Monospace],
            ..Default::default()
        };
        let id = db.query(&query).expect("Monospace should resolve");
        let face = db.face(id).expect("Face should exist");
        assert!(
            face.families.iter().any(|(name, _)| name.contains("Lilex")),
            "Monospace should map to Lilex, got {:?}",
            face.families
        );
    }

    struct BundledFonts;

    impl AssetSource for BundledFonts {
        fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
            Ok(match path {
                "fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf" => {
                    Some(Cow::Borrowed(IBM_PLEX_REGULAR))
                }
                "fonts/lilex/Lilex-Regular.ttf" => Some(Cow::Borrowed(LILEX_REGULAR)),
                _ => None,
            })
        }

        fn list(&self, _path: &str) -> Result<Vec<SharedString>> {
            Ok(Vec::new())
        }
    }

    fn rasterized_text_width(renderer: &SvgRenderer, text: &str) -> Result<f32> {
        let svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="400" height="60"><text xml:space="preserve" x="10" y="45" font-family="IBM Plex Sans" font-size="40">{text}</text></svg>"#
        );
        let pixmap = renderer.render_pixmap(svg.as_bytes(), SvgSize::ScaleFactor(1.))?;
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
