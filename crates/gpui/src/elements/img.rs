use crate::{
    AnyElement, AnyImageCache, App, Asset, AssetLogger, Bounds, DefiniteLength, Element, ElementId,
    Entity, GlobalElementId, Hitbox, Image, ImageCache, ImageDecodeLimits, InspectorElementId,
    InteractiveElement, Interactivity, LayoutId, Length, ObjectFit, Pixels, ReadLimit, RenderImage,
    Resource, SharedString, SharedUri, StyleRefinement, Styled, Task, Window, px,
};
use anyhow::{Result, anyhow};

use futures::{AsyncReadExt as _, Future};
use gpui_scheduler::Instant;
use gpui_util::ResultExt;
use http_client::{
    AsyncBody, HttpClient, HttpRequestExt as _, RedirectPolicy, Request,
    http::header::CONTENT_LENGTH,
};
use std::{
    io,
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
    time::Duration,
};
use thiserror::Error;

use super::{Stateful, StatefulInteractiveElement};

/// The delay before showing the loading state.
pub const LOADING_DELAY: Duration = Duration::from_millis(200);

const MAX_REMOTE_IMAGE_BYTES: u64 = 32 * 1024 * 1024; // 32 MiB

/// Covers the whole request, from sending it to reading the last byte of the body.
/// The app's `HttpClient` enforces it.
const REMOTE_IMAGE_TIMEOUT: Duration = Duration::from_secs(60);

const MAX_LOCAL_IMAGE_BYTES: u64 = 128 * 1024 * 1024; // 128 MiB

/// The error only keeps the first line of a failure response body.
const MAX_ERROR_BODY_BYTES: u64 = 1024; // 1 KiB

/// A type alias to the resource loader that the `img()` element uses.
///
/// Note: that this is only for Resources, like URLs or file paths.
/// Custom loaders, or external images will not use this asset loader
pub type ImgResourceLoader = AssetLogger<ImageAssetLoader>;

/// A source of image content.
#[derive(Clone)]
pub enum ImageSource {
    /// The image content will be loaded from some resource location
    Resource(Resource),
    /// Cached image data
    Render(Arc<RenderImage>),
    /// Cached image data
    Image(Arc<Image>),
    /// A custom loading function to use
    Custom(Arc<dyn Fn(&mut Window, &mut App) -> Option<Result<Arc<RenderImage>, ImageCacheError>>>),
}

fn is_uri(uri: &str) -> bool {
    url::Url::from_str(uri).is_ok()
}

impl From<SharedUri> for ImageSource {
    fn from(value: SharedUri) -> Self {
        Self::Resource(Resource::Uri(value))
    }
}

impl<'a> From<&'a str> for ImageSource {
    fn from(s: &'a str) -> Self {
        if is_uri(s) {
            Self::Resource(Resource::Uri(s.to_string().into()))
        } else {
            Self::Resource(Resource::Embedded(s.to_string().into()))
        }
    }
}

impl From<String> for ImageSource {
    fn from(s: String) -> Self {
        if is_uri(&s) {
            Self::Resource(Resource::Uri(s.into()))
        } else {
            Self::Resource(Resource::Embedded(s.into()))
        }
    }
}

impl From<SharedString> for ImageSource {
    fn from(s: SharedString) -> Self {
        s.as_ref().into()
    }
}

impl From<&Path> for ImageSource {
    fn from(value: &Path) -> Self {
        Self::Resource(value.to_path_buf().into())
    }
}

impl From<Arc<Path>> for ImageSource {
    fn from(value: Arc<Path>) -> Self {
        Self::Resource(value.into())
    }
}

impl From<PathBuf> for ImageSource {
    fn from(value: PathBuf) -> Self {
        Self::Resource(value.into())
    }
}

impl From<Arc<RenderImage>> for ImageSource {
    fn from(value: Arc<RenderImage>) -> Self {
        Self::Render(value)
    }
}

impl From<Arc<Image>> for ImageSource {
    fn from(value: Arc<Image>) -> Self {
        Self::Image(value)
    }
}

impl<F> From<F> for ImageSource
where
    F: Fn(&mut Window, &mut App) -> Option<Result<Arc<RenderImage>, ImageCacheError>> + 'static,
{
    fn from(value: F) -> Self {
        Self::Custom(Arc::new(value))
    }
}

/// The style of an image element.
pub struct ImageStyle {
    grayscale: bool,
    object_fit: ObjectFit,
    loading: Option<Box<dyn Fn() -> AnyElement>>,
    fallback: Option<Box<dyn Fn() -> AnyElement>>,
}

impl Default for ImageStyle {
    fn default() -> Self {
        Self {
            grayscale: false,
            object_fit: ObjectFit::Contain,
            loading: None,
            fallback: None,
        }
    }
}

/// Style an image element.
pub trait StyledImage: Sized {
    /// Get a mutable [ImageStyle] from the element.
    fn image_style(&mut self) -> &mut ImageStyle;

    /// Set the image to be displayed in grayscale.
    fn grayscale(mut self, grayscale: bool) -> Self {
        self.image_style().grayscale = grayscale;
        self
    }

    /// Set the object fit for the image.
    fn object_fit(mut self, object_fit: ObjectFit) -> Self {
        self.image_style().object_fit = object_fit;
        self
    }

    /// Set a fallback function that will be invoked to render an error view should
    /// the image fail to load.
    fn with_fallback(mut self, fallback: impl Fn() -> AnyElement + 'static) -> Self {
        self.image_style().fallback = Some(Box::new(fallback));
        self
    }

    /// Set a fallback function that will be invoked to render a view while the image
    /// is still being loaded.
    fn with_loading(mut self, loading: impl Fn() -> AnyElement + 'static) -> Self {
        self.image_style().loading = Some(Box::new(loading));
        self
    }
}

impl StyledImage for Img {
    fn image_style(&mut self) -> &mut ImageStyle {
        &mut self.style
    }
}

impl StyledImage for Stateful<Img> {
    fn image_style(&mut self) -> &mut ImageStyle {
        &mut self.element.style
    }
}

/// An image element.
pub struct Img {
    interactivity: Interactivity,
    source: ImageSource,
    style: ImageStyle,
    image_cache: Option<AnyImageCache>,
}

/// Create a new image element.
#[track_caller]
pub fn img(source: impl Into<ImageSource>) -> Img {
    Img {
        interactivity: Interactivity::new(),
        source: source.into(),
        style: ImageStyle::default(),
        image_cache: None,
    }
}

impl Img {
    /// Extensions supported by this application's decoder and SVG renderer.
    pub fn extensions_for(cx: &App) -> impl Iterator<Item = &'static str> {
        cx.image_decoder()
            .extensions()
            .iter()
            .copied()
            .chain(std::iter::once("svg"))
    }

    /// Legacy extension list for the built-in decoder.
    #[deprecated(since = "0.4.0", note = "use Img::extensions_for instead")]
    pub fn extensions() -> &'static [&'static str] {
        use crate::ImageDecoder as _;
        static EXTENSIONS: std::sync::LazyLock<Vec<&str>> = std::sync::LazyLock::new(|| {
            let mut extensions = crate::DefaultImageDecoder.extensions().to_vec();
            extensions.push("svg");
            extensions
        });
        &EXTENSIONS
    }

    /// Sets the image cache for the current node.
    ///
    /// If the `image_cache` is not explicitly provided, the function will determine the image cache by:
    ///
    /// 1. Checking if any ancestor node of the current node contains an `ImageCacheElement`, If such a node exists, the image cache specified by that ancestor will be used.
    /// 2. If no ancestor node contains an `ImageCacheElement`, the global image cache will be used as a fallback.
    ///
    /// This mechanism provides a flexible way to manage image caching, allowing precise control when needed,
    /// while ensuring a default behavior when no cache is explicitly specified.
    #[inline]
    pub fn image_cache<I: ImageCache>(self, image_cache: &Entity<I>) -> Self {
        Self {
            image_cache: Some(image_cache.clone().into()),
            ..self
        }
    }
}

impl Deref for Stateful<Img> {
    type Target = Img;

    fn deref(&self) -> &Self::Target {
        &self.element
    }
}

impl DerefMut for Stateful<Img> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.element
    }
}

/// The image state between frames
struct ImgState {
    frame_index: usize,
    last_frame_time: Option<Instant>,
    started_loading: Option<(Instant, Task<()>)>,
}

/// The image layout state between frames
pub struct ImgLayoutState {
    frame_index: usize,
    replacement: Option<AnyElement>,
}

impl Element for Img {
    type RequestLayoutState = ImgLayoutState;
    type PrepaintState = Option<Hitbox>;

    fn id(&self) -> Option<ElementId> {
        self.interactivity.element_id.clone()
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        self.interactivity.source_location()
    }

    fn request_layout(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut layout_state = ImgLayoutState {
            frame_index: 0,
            replacement: None,
        };

        window.with_optional_element_state(global_id, |state, window| {
            let mut state = state.map(|state| {
                state.unwrap_or(ImgState {
                    frame_index: 0,
                    last_frame_time: None,
                    started_loading: None,
                })
            });

            let mut frame_index = state.as_ref().map(|state| state.frame_index).unwrap_or(0);

            let layout_id = self.interactivity.request_layout(
                global_id,
                inspector_id,
                window,
                cx,
                |mut style, window, cx| {
                    let mut replacement_id = None;

                    match self.source.use_data(
                        self.image_cache
                            .clone()
                            .or_else(|| window.image_cache_stack.last().cloned()),
                        window,
                        cx,
                    ) {
                        Some(Ok(data)) => {
                            let frame_count = data.frame_count();
                            let max_frame_index = frame_count.saturating_sub(1);

                            if let Some(state) = &mut state {
                                state.frame_index = state.frame_index.min(max_frame_index);
                                if frame_count > 1 && !cx.reduce_motion() {
                                    if window.is_window_active() {
                                        let current_time = Instant::now();
                                        if let Some(last_frame_time) = state.last_frame_time {
                                            let elapsed = current_time - last_frame_time;
                                            let frame_duration =
                                                data.frame_duration(state.frame_index);

                                            if elapsed >= frame_duration {
                                                state.frame_index =
                                                    (state.frame_index + 1) % frame_count;
                                                state.last_frame_time =
                                                    Some(current_time - (elapsed - frame_duration));
                                            }
                                        } else {
                                            state.last_frame_time = Some(current_time);
                                        }
                                    } else {
                                        state.last_frame_time = None;
                                    }
                                } else {
                                    state.last_frame_time = None;
                                }
                                state.started_loading = None;
                                frame_index = state.frame_index;
                            }

                            let image_size = data.render_size(frame_index);

                            // With one dimension and an explicit ratio, leave the other
                            // dimension automatic so layout can resolve it against the parent.
                            let use_intrinsic_size = style.aspect_ratio.is_none()
                                || (style.size.width == Length::Auto
                                    && style.size.height == Length::Auto);
                            if style.aspect_ratio.is_none() {
                                style.aspect_ratio = Some(image_size.width / image_size.height);
                            }

                            if use_intrinsic_size && style.size.width == Length::Auto {
                                style.size.width = match style.size.height {
                                    Length::Definite(DefiniteLength::Absolute(abs_length)) => {
                                        let height_px = abs_length.to_pixels(window.rem_size());
                                        Length::Definite(
                                            px(image_size.width.0 * height_px.0
                                                / image_size.height.0)
                                            .into(),
                                        )
                                    }
                                    Length::Definite(DefiniteLength::Fraction(_))
                                    | Length::Auto => Length::Definite(image_size.width.into()),
                                };
                            }

                            if use_intrinsic_size && style.size.height == Length::Auto {
                                style.size.height = match style.size.width {
                                    Length::Definite(DefiniteLength::Absolute(abs_length)) => {
                                        let width_px = abs_length.to_pixels(window.rem_size());
                                        Length::Definite(
                                            px(image_size.height.0 * width_px.0
                                                / image_size.width.0)
                                            .into(),
                                        )
                                    }
                                    Length::Definite(DefiniteLength::Fraction(_))
                                    | Length::Auto => Length::Definite(image_size.height.into()),
                                };
                            }

                            if global_id.is_some()
                                && data.frame_count() > 1
                                && window.is_window_active()
                                && !cx.reduce_motion()
                            {
                                window.request_animation_frame();
                            }
                        }
                        Some(_err) => {
                            if let Some(fallback) = self.style.fallback.as_ref() {
                                let mut element = fallback();
                                replacement_id = Some(element.request_layout(window, cx));
                                layout_state.replacement = Some(element);
                            }
                            if let Some(state) = &mut state {
                                state.started_loading = None;
                            }
                        }
                        None => {
                            if let Some(state) = &mut state {
                                if let Some((started_loading, _)) = state.started_loading {
                                    if started_loading.elapsed() > LOADING_DELAY
                                        && let Some(loading) = self.style.loading.as_ref()
                                    {
                                        let mut element = loading();
                                        replacement_id = Some(element.request_layout(window, cx));
                                        layout_state.replacement = Some(element);
                                    }
                                } else {
                                    let current_view = window.current_view();
                                    let task = window.spawn(cx, async move |cx| {
                                        cx.background_executor().timer(LOADING_DELAY).await;
                                        cx.update(move |_, cx| {
                                            cx.notify(current_view);
                                        })
                                        .ok();
                                    });
                                    state.started_loading = Some((Instant::now(), task));
                                }
                            }
                        }
                    }

                    window.request_layout(style, replacement_id, cx)
                },
            );

            layout_state.frame_index = frame_index;

            ((layout_id, layout_state), state)
        })
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        self.interactivity.prepaint(
            global_id,
            inspector_id,
            bounds,
            bounds.size,
            window,
            cx,
            |_, _, hitbox, window, cx| {
                if let Some(replacement) = &mut request_layout.replacement {
                    replacement.prepaint(window, cx);
                }

                hitbox
            },
        )
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        layout_state: &mut Self::RequestLayoutState,
        hitbox: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let source = self.source.clone();
        self.interactivity.paint(
            global_id,
            inspector_id,
            bounds,
            hitbox.as_ref(),
            window,
            cx,
            |style, window, cx| {
                if let Some(Ok(data)) = source.use_data(
                    self.image_cache
                        .clone()
                        .or_else(|| window.image_cache_stack.last().cloned()),
                    window,
                    cx,
                ) {
                    if data.frame_count() == 0 {
                        return;
                    }
                    let new_bounds = self
                        .style
                        .object_fit
                        .get_bounds(bounds, data.size(layout_state.frame_index));
                    let corner_radii = style.corner_radii.to_pixels(window.rem_size());
                    window
                        .paint_image(
                            bounds,
                            new_bounds,
                            corner_radii,
                            data,
                            layout_state.frame_index,
                            self.style.grayscale,
                        )
                        .log_err();
                } else if let Some(replacement) = &mut layout_state.replacement {
                    replacement.paint(window, cx);
                }
            },
        )
    }
}

impl Styled for Img {
    fn style(&mut self) -> &mut StyleRefinement {
        &mut self.interactivity.base_style
    }
}

impl InteractiveElement for Img {
    fn interactivity(&mut self) -> &mut Interactivity {
        &mut self.interactivity
    }
}

impl StatefulInteractiveElement for Img {}

impl ImageSource {
    pub(crate) fn use_data(
        &self,
        cache: Option<AnyImageCache>,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<Result<Arc<RenderImage>, ImageCacheError>> {
        match self {
            ImageSource::Resource(resource) => {
                if let Some(cache) = cache {
                    cache.load(resource, window, cx)
                } else {
                    window.use_asset::<ImgResourceLoader>(resource, cx)
                }
            }
            ImageSource::Custom(loading_fn) => loading_fn(window, cx),
            ImageSource::Render(data) => Some(Ok(data.to_owned())),
            ImageSource::Image(data) => {
                window.use_asset::<AssetLogger<MemoryImageLoader>>(data, cx)
            }
        }
    }

    pub(crate) fn get_data(
        &self,
        cache: Option<AnyImageCache>,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<Result<Arc<RenderImage>, ImageCacheError>> {
        match self {
            ImageSource::Resource(resource) => {
                if let Some(cache) = cache {
                    cache.load(resource, window, cx)
                } else {
                    window.get_asset::<ImgResourceLoader>(resource, cx)
                }
            }
            ImageSource::Custom(loading_fn) => loading_fn(window, cx),
            ImageSource::Render(data) => Some(Ok(data.to_owned())),
            ImageSource::Image(data) => {
                window.get_asset::<AssetLogger<MemoryImageLoader>>(data, cx)
            }
        }
    }

    /// Remove this image source from the asset system
    pub fn remove_asset(&self, cx: &mut App) {
        match self {
            ImageSource::Resource(resource) => {
                cx.remove_asset::<ImgResourceLoader>(resource);
            }
            ImageSource::Custom(_) | ImageSource::Render(_) => {}
            ImageSource::Image(data) => cx.remove_asset::<AssetLogger<MemoryImageLoader>>(data),
        }
    }

    /// Check whether this image source is present in the asset system (loading
    /// or loaded), without fetching it.
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_asset_cached(&self, cx: &App) -> bool {
        match self {
            ImageSource::Resource(resource) => cx.has_asset::<ImgResourceLoader>(resource),
            ImageSource::Custom(_) | ImageSource::Render(_) => false,
            ImageSource::Image(data) => cx.has_asset::<AssetLogger<MemoryImageLoader>>(data),
        }
    }
}

#[derive(Clone)]
enum MemoryImageLoader {}

impl Asset for MemoryImageLoader {
    type Source = Arc<Image>;
    type Output = Result<Arc<RenderImage>, ImageCacheError>;

    fn load(
        source: Self::Source,
        cx: &mut App,
    ) -> impl Future<Output = Self::Output> + Send + 'static {
        let renderer = cx.svg_renderer();
        let decoder = cx.image_decoder().clone();
        async move {
            source
                .to_image_data_with(renderer, &*decoder)
                .map_err(Into::into)
        }
    }
}

/// An image loader for the GPUI asset system
#[derive(Clone)]
pub enum ImageAssetLoader {}

impl Asset for ImageAssetLoader {
    type Source = Resource;
    type Output = Result<Arc<RenderImage>, ImageCacheError>;

    fn load(
        source: Self::Source,
        cx: &mut App,
    ) -> impl Future<Output = Self::Output> + Send + 'static {
        let client = cx.http_client();
        // TODO: Can we make SVGs always rescale?
        // let scale_factor = cx.scale_factor();
        let svg_renderer = cx.svg_renderer();
        let asset_source = cx.asset_source().clone();
        let file_system = cx.file_system().clone();
        let decoder = cx.image_decoder().clone();
        async move {
            let bytes = match &source {
                Resource::Path(path) => {
                    let bytes = file_system
                        .read(path, ReadLimit::Bytes(MAX_LOCAL_IMAGE_BYTES))
                        .await?;
                    if bytes.len() as u64 > MAX_LOCAL_IMAGE_BYTES {
                        return Err(io::Error::from(io::ErrorKind::FileTooLarge).into());
                    }
                    bytes
                }
                Resource::Uri(uri) => {
                    fetch_remote_image(client, uri, MAX_REMOTE_IMAGE_BYTES).await?
                }
                Resource::Embedded(path) => {
                    let data = asset_source.load(path).ok().flatten();
                    if let Some(data) = data {
                        data.to_vec()
                    } else {
                        return Err(ImageCacheError::Asset(
                            format!("Embedded resource not found: {}", path).into(),
                        ));
                    }
                }
            };

            if let Some(image) = decoder.decode(&bytes, None, ImageDecodeLimits::default())? {
                Ok(Arc::new(image))
            } else if let Resource::Path(path) = source {
                let svg = svg_renderer
                    .prepare_svg(&bytes, &path, &*file_system)
                    .await?;
                svg_renderer.render_parsed(&svg, 1.0).map_err(Into::into)
            } else {
                svg_renderer
                    .render_single_frame(&bytes, 1.0)
                    .map_err(Into::into)
            }
        }
    }
}

async fn fetch_remote_image(
    client: Arc<dyn HttpClient>,
    uri: &SharedUri,
    max_bytes: u64,
) -> Result<Vec<u8>, ImageCacheError> {
    use anyhow::Context as _;

    let too_large = || {
        ImageCacheError::from(anyhow!(
            "image at {uri} exceeds the limit of {max_bytes} bytes"
        ))
    };

    let request = Request::get(uri.as_ref())
        .follow_redirects(RedirectPolicy::FollowAll)
        .timeout(REMOTE_IMAGE_TIMEOUT)
        .body(AsyncBody::default())
        .with_context(|| format!("building image request for {uri:?}"))?;
    let mut response = client
        .send(request)
        .await
        .with_context(|| format!("loading image asset from {uri:?}"))?;

    if !response.status().is_success() {
        let mut body = Vec::new();
        response
            .body_mut()
            .take(MAX_ERROR_BODY_BYTES)
            .read_to_end(&mut body)
            .await?;
        let mut body = String::from_utf8_lossy(&body).into_owned();
        let first_line = body.lines().next().unwrap_or("").trim_end();
        body.truncate(first_line.len());
        return Err(ImageCacheError::BadStatus {
            uri: uri.clone(),
            status: response.status(),
            body,
        });
    }

    // The header can be missing or wrong, so the capped read below still enforces the limit.
    let content_length = response
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok());
    if content_length.is_some_and(|length| length > max_bytes) {
        return Err(too_large());
    }

    let mut body = Vec::new();
    response
        .body_mut()
        .take(max_bytes + 1)
        .read_to_end(&mut body)
        .await?;
    if body.len() as u64 > max_bytes {
        return Err(too_large());
    }
    Ok(body)
}

/// An error that can occur when interacting with the image cache.
#[derive(Debug, Error, Clone)]
pub enum ImageCacheError {
    /// A raster decoder error or another error without a dedicated variant.
    #[error("error: {0}")]
    Other(#[from] Arc<anyhow::Error>),
    /// An error that occurred while reading the image from disk.
    #[error("IO error: {0}")]
    Io(Arc<std::io::Error>),
    /// An error that occurred while processing an image.
    #[error("unexpected http status for {uri}: {status}, body: {body}")]
    BadStatus {
        /// The URI of the image.
        uri: SharedUri,
        /// The HTTP status code.
        status: http_client::StatusCode,
        /// The HTTP response body.
        body: String,
    },
    /// An error that occurred while processing an asset.
    #[error("asset error: {0}")]
    Asset(SharedString),
    /// Legacy error variant. Raster decoder errors are returned as [`Self::Other`].
    #[cfg(feature = "image")]
    #[deprecated(since = "0.4.0", note = "use ImageCacheError::Other instead")]
    #[error("image error: {0}")]
    Image(Arc<image::ImageError>),
    /// An error that occurred while processing an SVG.
    #[error("svg error: {0}")]
    Usvg(Arc<usvg::Error>),
}

impl From<anyhow::Error> for ImageCacheError {
    fn from(value: anyhow::Error) -> Self {
        Self::Other(Arc::new(value))
    }
}

impl From<io::Error> for ImageCacheError {
    fn from(value: io::Error) -> Self {
        Self::Io(Arc::new(value))
    }
}

impl From<usvg::Error> for ImageCacheError {
    fn from(value: usvg::Error) -> Self {
        Self::Usvg(Arc::new(value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AppContext as _, Context, IntoElement, ParentElement as _, Render, TestAppContext, canvas,
        div, point, px, relative, size,
    };

    const TEST_IMG_ID: &str = "test-img";

    fn test_image(frame_count: usize) -> Arc<RenderImage> {
        Arc::new(RenderImage::for_test(frame_count, 1, 1))
    }

    fn test_image_with_size(width: u32, height: u32) -> Arc<RenderImage> {
        Arc::new(RenderImage::for_test(1, width, height))
    }

    /// Overwrites the cached `frame_index` of the sibling `img` during paint.
    fn seed_frame_index(frame_index: usize) -> impl IntoElement {
        canvas(
            |_, _, _| (),
            move |_, _, window, _| {
                window.with_global_id(TEST_IMG_ID.into(), |id, window| {
                    window.with_element_state::<ImgState, _>(id, |state, _| {
                        let mut state = state.expect("img state should be initialized");
                        state.frame_index = frame_index;
                        ((), state)
                    });
                });
            },
        )
    }

    #[gpui::test]
    fn zero_frame_image_does_not_panic_on_paint(cx: &mut TestAppContext) {
        cx.add_empty_window()
            .draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
                img(ImageSource::Render(test_image(0))).into_any_element()
            });
    }

    #[gpui::test]
    fn image_object_fit_cover_crops_to_element_bounds(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();
        let image = test_image_with_size(200, 100);
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            img(ImageSource::Render(image.clone()))
                .size_full()
                .object_fit(ObjectFit::Fill)
                .into_any_element()
        });
        let full_tile_bounds = window.update(|window, _| {
            window
                .rendered_frame
                .scene
                .polychrome_sprites
                .last()
                .expect("fill image should paint a sprite")
                .tile
                .bounds
        });

        window.draw(point(px(10.), px(20.)), size(px(100.), px(100.)), |_, _| {
            img(ImageSource::Render(image))
                .size_full()
                .object_fit(ObjectFit::Cover)
                .into_any_element()
        });

        let (rendered_bounds, rendered_tile_bounds, scale_factor) = window.update(|window, _| {
            let sprite = window
                .rendered_frame
                .scene
                .polychrome_sprites
                .last()
                .expect("cover image should paint a sprite");
            (sprite.bounds, sprite.tile.bounds, window.scale_factor())
        });
        assert_eq!(
            rendered_bounds,
            Bounds {
                origin: point(px(10.).scale(scale_factor), px(20.).scale(scale_factor)),
                size: size(px(100.).scale(scale_factor), px(100.).scale(scale_factor)),
            }
        );
        assert_eq!(
            (
                rendered_tile_bounds.origin.x.0 - full_tile_bounds.origin.x.0,
                rendered_tile_bounds.origin.y.0 - full_tile_bounds.origin.y.0,
                rendered_tile_bounds.size.width.0,
                rendered_tile_bounds.size.height.0,
            ),
            (50, 0, 100, 100),
        );
    }

    #[gpui::test]
    fn explicit_aspect_ratio_sizes_the_auto_axis(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();
        let image = test_image_with_size(40, 80);
        for element in [
            img(ImageSource::Render(image.clone())).w(relative(0.5)),
            img(ImageSource::Render(image.clone())).h(relative(0.5)),
            img(ImageSource::Render(image.clone())).w(px(120.)),
            img(ImageSource::Render(image)).h(px(90.)),
        ] {
            let container = size(px(240.), px(180.));
            window.draw(point(px(0.), px(0.)), container, |_, _| {
                div()
                    .w(container.width)
                    .h(container.height)
                    .child(element.aspect_ratio(4. / 3.).object_fit(ObjectFit::Fill))
                    .into_any_element()
            });
            window.update(|window, _| {
                let sprite = window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .expect("loaded image should paint a sprite");
                assert_eq!(
                    sprite.bounds.size,
                    size(px(120.), px(90.)).scale(window.scale_factor())
                );
            });
        }
    }

    #[gpui::test]
    fn explicit_aspect_ratio_is_not_overridden_by_intrinsic_ratio(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();

        // A portrait image in a square container
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            div()
                .size(px(100.))
                .overflow_hidden()
                .child(
                    img(ImageSource::Render(test_image_with_size(100, 200)))
                        .size_full()
                        .aspect_square()
                        .object_fit(ObjectFit::Contain),
                )
                .into_any_element()
        });

        let (rendered_bounds, scale_factor) = window.update(|window, _| {
            let sprite = window
                .rendered_frame
                .scene
                .polychrome_sprites
                .last()
                .expect("contained image should paint a sprite");
            (sprite.bounds, window.scale_factor())
        });

        // The element stays 100x100, so the image is letterboxed horizontally
        assert_eq!(
            rendered_bounds,
            Bounds {
                origin: point(px(25.).scale(scale_factor), px(0.).scale(scale_factor)),
                size: size(px(50.).scale(scale_factor), px(100.).scale(scale_factor)),
            }
        );
    }

    #[gpui::test]
    fn image_object_fit_cover_clamps_corner_radii_to_visible_bounds(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            img(ImageSource::Render(test_image_with_size(200, 100)))
                .size_full()
                .rounded(px(100.))
                .object_fit(ObjectFit::Cover)
                .into_any_element()
        });

        let (corner_radius, expected_corner_radius) = window.update(|window, _| {
            (
                window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .last()
                    .map(|sprite| sprite.corner_radii.top_left),
                px(50.).scale(window.scale_factor()),
            )
        });
        assert_eq!(corner_radius, Some(expected_corner_radius));
    }

    #[gpui::test]
    fn rounded_image_radii_fit_snapped_bounds(cx: &mut TestAppContext) {
        struct RoundedImages {
            wide: Arc<RenderImage>,
            tall: Arc<RenderImage>,
        }

        impl Render for RoundedImages {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let sides = [17., 18., 19., 21., 23., 25., 29., 31.];
                div().size_full().children(
                    [self.wide.clone(), self.tall.clone()]
                        .into_iter()
                        .enumerate()
                        .flat_map(|(row, image)| {
                            sides.into_iter().enumerate().map(move |(column, side)| {
                                img(ImageSource::Render(image.clone()))
                                    .absolute()
                                    .left(px(column as f32 * 40.))
                                    .top(px(row as f32 * 40.))
                                    .size(px(side))
                                    .rounded_full()
                            })
                        }),
                )
            }
        }

        let window = cx.add_window(|_, _| RoundedImages {
            wide: test_image_with_size(16, 11),
            tall: test_image_with_size(11, 16),
        });
        for scale_factor in [1., 1.25, 1.5, 1.75, 2., 2.5, 3.] {
            cx.simulate_window_scale_factor_change(window.into(), scale_factor);
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                let sprites = &window.rendered_frame.scene.polychrome_sprites;
                assert_eq!(sprites.len(), 16);
                for sprite in sprites {
                    assert_eq!(
                        sprite.corner_radii,
                        sprite
                            .corner_radii
                            .clamp_radii_for_quad_size(sprite.bounds.size),
                        "scale={scale_factor}, bounds={:?}",
                        sprite.bounds,
                    );
                }
            })
            .unwrap();
        }
    }

    #[gpui::test]
    fn stale_frame_index_is_clamped_when_image_changes(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();

        // Assert that a cached frame_index from a previous multi-frame image
        // does not cause an out-of-bounds panic when the image is replaced
        // with one that has fewer frames.
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            div()
                .child(img(ImageSource::Render(test_image(5))).id(TEST_IMG_ID))
                .child(seed_frame_index(4))
                .into_any_element()
        });
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            img(ImageSource::Render(test_image(1)))
                .id(TEST_IMG_ID)
                .into_any_element()
        });
    }

    #[cfg(not(target_family = "wasm"))]
    mod remote {
        use super::*;
        use futures::{AsyncRead, executor::block_on};
        use http_client::{FakeHttpClient, RequestTimeout, Response};
        use std::{pin::Pin, task::Poll};

        fn test_uri() -> SharedUri {
            SharedUri::from("https://example.com/image.png")
        }

        fn client_with_response(
            status: u16,
            content_length: Option<u64>,
            body: impl Fn() -> AsyncBody + Send + Sync + 'static,
        ) -> Arc<dyn HttpClient> {
            let body = Arc::new(body);
            FakeHttpClient::create(move |_| {
                let body = body.clone();
                async move {
                    let mut response = Response::builder().status(status);
                    if let Some(content_length) = content_length {
                        response = response.header(CONTENT_LENGTH, content_length);
                    }
                    Ok(response.body(body())?)
                }
            })
        }

        fn assert_too_large(result: Result<Vec<u8>, ImageCacheError>) {
            match result {
                Err(ImageCacheError::Other(error)) => {
                    assert!(error.to_string().contains("exceeds the limit"), "{error}")
                }
                other => panic!("expected a size limit error, got {other:?}"),
            }
        }

        #[test]
        fn headless_decoder_handles_resources_and_declared_formats() {
            use crate::{ImageDecoder, ImageFormat, ImageFrame};

            struct Decoder([ImageFormat; 1]);

            impl ImageDecoder for Decoder {
                fn formats(&self) -> &[ImageFormat] {
                    &self.0
                }

                fn extensions(&self) -> &'static [&'static str] {
                    &["custom"]
                }

                fn decode(
                    &self,
                    bytes: &[u8],
                    format: Option<&ImageFormat>,
                    limits: ImageDecodeLimits,
                ) -> Result<Option<RenderImage>> {
                    assert_eq!(limits.max_image_bytes, 512 * 1024 * 1024);
                    assert_eq!(limits.max_frame_bytes, 128 * 1024 * 1024);
                    assert_eq!(bytes, b"custom");
                    let pixel = match format {
                        None => vec![1, 2, 3, 255],
                        Some(format) if self.formats().contains(format) => vec![4, 5, 6, 255],
                        Some(other) => panic!("unexpected format: {other:?}"),
                    };
                    Ok(Some(RenderImage::from_frames([ImageFrame::from_bgra(
                        1,
                        1,
                        pixel,
                        Duration::ZERO,
                    )?])))
                }
            }

            let mut cx = crate::HeadlessAppContext::new(Arc::new(crate::NoopTextSystem::new()));
            let resource = Resource::Uri(test_uri());
            let format = ImageFormat::from_mime_type("image/x-custom").unwrap();
            let image = Arc::new(Image::from_bytes(format.clone(), b"custom".to_vec()));
            cx.update(|cx| {
                cx.set_image_decoder(Arc::new(Decoder([format])));
                assert!(Img::extensions_for(cx).eq(["custom", "svg"]));
                cx.set_http_client(client_with_response(200, None, || {
                    AsyncBody::from("custom")
                }));
                assert!(cx.fetch_asset::<ImageAssetLoader>(&resource).is_none());
                assert!(cx.fetch_asset::<MemoryImageLoader>(&image).is_none());
            });
            cx.run_until_parked();
            cx.update(|cx| {
                let resource = cx
                    .fetch_asset::<ImageAssetLoader>(&resource)
                    .unwrap()
                    .unwrap();
                let image = cx
                    .fetch_asset::<MemoryImageLoader>(&image)
                    .unwrap()
                    .unwrap();
                assert_eq!(resource.as_bytes(0).unwrap(), [1, 2, 3, 255]);
                assert_eq!(image.as_bytes(0).unwrap(), [4, 5, 6, 255]);
            });
        }

        #[crate::test]
        fn decoder_error_does_not_fall_back_to_svg(cx: &mut TestAppContext) {
            struct Reject;
            impl crate::ImageDecoder for Reject {
                fn decode(
                    &self,
                    _: &[u8],
                    _: Option<&crate::ImageFormat>,
                    _: ImageDecodeLimits,
                ) -> Result<Option<RenderImage>> {
                    anyhow::bail!("rejected")
                }
            }

            cx.set_image_decoder(Arc::new(Reject));
            let source = Resource::Uri(test_uri());
            cx.update(|cx| {
                cx.set_http_client(client_with_response(200, None, || {
                    AsyncBody::from(
                        r#"<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>"#,
                    )
                }));
                assert!(cx.fetch_asset::<ImageAssetLoader>(&source).is_none());
            });
            cx.run_until_parked();
            cx.update(|cx| {
                let result = cx.fetch_asset::<ImageAssetLoader>(&source).unwrap();
                assert!(matches!(result, Err(ImageCacheError::Other(err)) if err.to_string() == "rejected"));
            });
        }

        #[crate::test]
        fn downloaded_svg_cannot_request_local_files(cx: &mut TestAppContext) {
            struct NoReads;

            impl crate::FileSystem for NoReads {
                fn read<'a>(
                    &'a self,
                    path: &'a Path,
                    _: ReadLimit,
                ) -> futures::future::BoxFuture<'a, io::Result<Vec<u8>>> {
                    panic!("unexpected local read: {}", path.display())
                }
            }

            cx.set_file_system(Arc::new(NoReads));
            let source = Resource::Uri(test_uri());
            cx.update(|cx| {
                cx.set_http_client(client_with_response(200, None, || {
                    AsyncBody::from(r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><image href="local.png" width="10" height="10"/></svg>"#)
                }));
                assert!(cx.fetch_asset::<ImageAssetLoader>(&source).is_none());
            });
            cx.run_until_parked();
            cx.update(|cx| {
                let image = cx
                    .fetch_asset::<ImageAssetLoader>(&source)
                    .unwrap()
                    .unwrap();
                assert!(image.as_bytes(0).unwrap().iter().all(|byte| *byte == 0));
            });
        }

        struct UnreadableBody;

        impl AsyncRead for UnreadableBody {
            fn poll_read(
                self: Pin<&mut Self>,
                _: &mut std::task::Context<'_>,
                _: &mut [u8],
            ) -> Poll<io::Result<usize>> {
                panic!("body should not be read")
            }
        }

        /// A body that panics if read past `prefix`. A broken read cap then fails the test
        /// instead of exhausting memory.
        fn prefix_then_unreadable(prefix: Vec<u8>) -> AsyncBody {
            AsyncBody::from_reader(futures::AsyncReadExt::chain(
                futures::io::Cursor::new(prefix),
                UnreadableBody,
            ))
        }

        #[test]
        fn reading_stops_one_byte_past_the_limit() {
            let client = client_with_response(200, None, || prefix_then_unreadable(vec![0; 1025]));
            assert_too_large(block_on(fetch_remote_image(client, &test_uri(), 1024)));
        }

        #[test]
        fn body_at_limit_is_accepted() {
            let limit = 16;
            let client = client_with_response(200, None, move || {
                AsyncBody::from_reader(futures::io::Cursor::new(vec![0; limit]))
            });
            let body = block_on(fetch_remote_image(client, &test_uri(), limit as u64))
                .expect("body at the limit should be accepted");
            assert_eq!(body.len(), limit);
        }

        #[test]
        fn oversized_content_length_is_rejected_before_reading() {
            let client =
                client_with_response(200, Some(1025), || AsyncBody::from_reader(UnreadableBody));
            assert_too_large(block_on(fetch_remote_image(client, &test_uri(), 1024)));
        }

        #[test]
        fn failure_status_reports_first_line_of_body() {
            let client = client_with_response(404, None, || {
                AsyncBody::from(b"not found\nmore details".as_slice())
            });
            match block_on(fetch_remote_image(client, &test_uri(), 1024)) {
                Err(ImageCacheError::BadStatus { uri, status, body }) => {
                    assert_eq!(uri, test_uri());
                    assert_eq!(status.as_u16(), 404);
                    assert_eq!(body, "not found");
                }
                other => panic!("expected a bad status error, got {other:?}"),
            }

            let client = client_with_response(500, None, || {
                prefix_then_unreadable(vec![b'a'; MAX_ERROR_BODY_BYTES as usize])
            });
            match block_on(fetch_remote_image(client, &test_uri(), 1024)) {
                Err(ImageCacheError::BadStatus { status, body, .. }) => {
                    assert_eq!(status.as_u16(), 500);
                    assert_eq!(body.len() as u64, MAX_ERROR_BODY_BYTES);
                }
                other => panic!("expected a bad status error, got {other:?}"),
            }
        }

        #[test]
        fn remote_image_request_has_timeout() {
            let timeout = Arc::new(std::sync::Mutex::new(None));
            let client = FakeHttpClient::create({
                let timeout = timeout.clone();
                move |request| {
                    *timeout.lock().unwrap() =
                        request.extensions().get::<RequestTimeout>().cloned();
                    async {
                        Ok(Response::builder()
                            .status(200)
                            .body(AsyncBody::from(vec![0]))?)
                    }
                }
            });
            block_on(fetch_remote_image(client, &test_uri(), 1024)).unwrap();
            assert_eq!(
                *timeout.lock().unwrap(),
                Some(RequestTimeout(REMOTE_IMAGE_TIMEOUT))
            );
        }
    }
}
