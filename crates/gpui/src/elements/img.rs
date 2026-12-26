use crate::{
    AnyElement, AnyImageCache, App, Bounds, DefiniteLength, Element, ElementId, Entity,
    GlobalElementId, Hitbox, ImageCache, ImageSource, InspectorElementId, InteractiveElement,
    Interactivity, LayoutId, Length, ObjectFit, Pixels, Stateful, StatefulInteractiveElement,
    StyleRefinement, Styled, Task, Window, element::ElementBox, px,
};
use gpui_scheduler::Instant;
use gpui_util::ResultExt;
use std::{
    ops::{Deref, DerefMut},
    time::Duration,
};

/// The delay before showing the loading state.
pub const LOADING_DELAY: Duration = Duration::from_millis(200);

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
    interactivity: ElementBox<Interactivity>,
    source: ImageSource,
    style: ImageStyle,
    image_cache: Option<AnyImageCache>,
}

/// Create a new image element.
#[track_caller]
pub fn img(source: impl Into<ImageSource>) -> Img {
    Img {
        interactivity: Interactivity::boxed(),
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
#[derive(Default)]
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

        window.with_optional_state_mut::<ImgState, _>(global_id, |mut state, window| {
            let mut frame_index = state.as_ref().map(|state| state.frame_index).unwrap_or(0);

            let layout_id = self.interactivity.request_layout(
                global_id,
                inspector_id,
                window,
                cx,
                |mut style, window, cx| {
                    let mut replacement_id = None;

                    let cache = window.resolve_image_cache(self.image_cache.as_ref());
                    match self.source.use_data(cache, window, cx) {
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
                            let sized = matches!(style.size.width, Length::Definite(_))
                                && matches!(style.size.height, Length::Definite(_));
                            if style.aspect_ratio.is_none() && !sized {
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

            (layout_id, layout_state)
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
                let cache = window.resolve_image_cache(self.image_cache.as_ref());
                if let Some(Ok(data)) = source.use_data(cache, window, cx) {
                    if data.frame_count() == 0 {
                        return;
                    }
                    let new_bounds = self
                        .style
                        .object_fit
                        .get_bounds(bounds, data.size(layout_state.frame_index));
                    let corner_radii = style.corner_radii.to_pixels(window.rem_size());
                    window
                        .paint_smooth_image(
                            bounds,
                            new_bounds,
                            corner_radii,
                            style.corner_smoothing,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RenderImage;
    use crate::{
        AppContext as _, Context, Corners, DevicePixels, IntoElement, ParentElement as _, Render,
        Size, TestAppContext, canvas, div, point, px, relative, size,
    };
    use std::sync::Arc;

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

    fn test_svg_image(cx: &TestAppContext) -> Arc<RenderImage> {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"><rect x="4" y="4" width="16" height="16" fill="#f00"/></svg>"##;
        cx.read(App::svg_renderer)
            .render_single_frame(svg, 1.0)
            .expect("test SVG should render")
    }

    #[gpui::test]
    fn svg_with_embedded_bitmap_reuses_the_loaded_frame(cx: &mut TestAppContext) {
        let bitmap = r#"<image width="8" height="8" href="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=="/>"#;
        for content in [
            format!(r#"<g opacity=".8">{bitmap}</g>"#),
            format!(
                r#"<defs>
                <mask id="a" mask="url(#b)"><rect width="8" height="8" fill="white"/></mask>
                <mask id="b" mask="url(#c)"><rect width="8" height="8" fill="white"/></mask>
                <mask id="c">{bitmap}</mask>
            </defs><rect width="8" height="8" mask="url(#a)"/>"#
            ),
        ] {
            let svg = format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8">{content}</svg>"#
            );
            let image = cx
                .read(App::svg_renderer)
                .render_single_frame(svg.as_bytes(), 1.)
                .unwrap();
            let mut window = cx.add_empty_window();
            window.simulate_scale_factor_change(1.);
            window.update(|window, cx| {
                window.replace_root(cx, |_, _| SvgImageView {
                    image: image.clone(),
                    sizes: vec![size(px(32.), px(32.)), size(px(64.), px(64.))],
                });
                window.draw(cx).clear(cx);
                let sprites = &window.rendered_frame.scene.polychrome_sprites;
                assert_eq!(sprites.len(), 2);
                assert_eq!(sprites[0].tile.bounds.size, image.size(0));
                assert_eq!(sprites[0].tile, sprites[1].tile);
                assert!(image.svg.is_none());
            });
        }
    }

    struct SvgImageView {
        image: Arc<RenderImage>,
        sizes: Vec<Size<Pixels>>,
    }

    impl Render for SvgImageView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().flex().children(self.sizes.iter().map(|&size| {
                img(ImageSource::Render(self.image.clone()))
                    .w(size.width)
                    .h(size.height)
                    .object_fit(ObjectFit::Fill)
            }))
        }
    }

    #[gpui::test]
    fn large_svg_raster_caps_pixels_without_changing_layout(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let mut window = cx.add_empty_window();
        window.simulate_scale_factor_change(4.);
        window.update(|window, cx| {
            window.replace_root(cx, |_, _| SvgImageView {
                image,
                sizes: vec![size(px(1280.), px(1280.))],
            });
            window.draw(cx).clear(cx);
        });
        window.run_until_parked();
        window.update(|window, _| {
            let sprite = window.rendered_frame.scene.polychrome_sprites[0];
            assert_eq!(
                sprite.bounds.size.map(DevicePixels::from),
                size(DevicePixels(5120), DevicePixels(5120))
            );
            assert_eq!(
                sprite.tile.bounds.size,
                size(DevicePixels(4096), DevicePixels(4096))
            );
        });
    }

    #[gpui::test]
    fn thin_svg_image_still_paints_when_capped(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let (_, mut window) = cx.add_window_view(|_, _| SvgImageView {
            image: image.clone(),
            sizes: vec![size(px(1.), px(10_000.))],
        });
        window.run_until_parked();
        window.update(|window, cx| {
            window.draw(cx).clear(cx);
            let tile = window.rendered_frame.scene.polychrome_sprites[0].tile;
            assert_eq!(tile.bounds.size, size(DevicePixels(1), DevicePixels(8192)));
        });
    }

    #[gpui::test]
    fn svg_image_reuses_nine_sizes_per_window(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let sizes: Vec<_> = (12..21)
            .map(|width| size(px(width as f32), px(width as f32)))
            .collect();
        for scale in [1., 2.] {
            let (_, mut window) = cx.add_window_view(|_, _| SvgImageView {
                image: image.clone(),
                sizes: sizes.clone(),
            });
            window.simulate_scale_factor_change(scale);
            window.run_until_parked();
            let mut tiles = || {
                window.update(|window, cx| {
                    window.draw(cx).clear(cx);
                    window
                        .rendered_frame
                        .scene
                        .polychrome_sprites
                        .iter()
                        .map(|sprite| {
                            assert_eq!(
                                sprite.tile.bounds.size,
                                sprite.bounds.size.map(DevicePixels::from)
                            );
                            (sprite.tile.texture_id, sprite.tile.bounds)
                        })
                        .collect::<Vec<_>>()
                })
            };
            let first = tiles();
            assert_eq!(first.len(), sizes.len());
            assert_eq!(tiles(), first);
        }
    }

    #[gpui::test]
    fn dropping_svg_image_drops_its_painted_rasters(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let (view, mut window) = cx.add_window_view(|_, _| SvgImageView {
            image: image.clone(),
            sizes: vec![size(px(40.), px(40.))],
        });
        window.run_until_parked();
        window.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert!(window.has_image_atlas_entry(&image));
            window.drop_image(image.clone()).unwrap();
            assert!(window.has_image_atlas_entry(&image));
            view.update(cx, |view, cx| {
                view.sizes.clear();
                cx.notify();
            });
            window.draw(cx).clear(cx);
            assert!(!window.has_image_atlas_entry(&image));
        });
    }

    #[gpui::test]
    fn clipped_svg_image_is_cropped_at_its_snapped_edges(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let window = &mut cx.add_empty_window();
        let snap = |bounds: Bounds<Pixels>, scale_factor: f32| {
            [bounds.left(), bounds.top(), bounds.right(), bounds.bottom()]
                .map(|edge| crate::util::round_to_device_pixel(edge.0, scale_factor) as i32)
        };
        let mut misaligned = Vec::new();
        for scale_factor in [1.25, 1.5] {
            window.simulate_scale_factor_change(scale_factor);
            for (x, y, width) in [(0.3, 0.7, 20.4), (1.5, 0.5, 17.3), (2.7, 3.3, 21.1)] {
                // A square image centered in and clipped by a shorter box, as `ObjectFit::Cover` does.
                let bounds = Bounds::new(point(px(x), px(y)), size(px(width), px(13.)));
                let image_bounds = ObjectFit::Cover.get_bounds(bounds, image.size(0));
                let paint = |window: &mut crate::VisualTestContext| {
                    window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
                        let image = image.clone();
                        canvas(
                            |_, _, _| (),
                            move |_, _, window, _| {
                                for clip in [image_bounds, bounds] {
                                    window
                                        .paint_image(
                                            clip,
                                            image_bounds,
                                            Corners::default(),
                                            image.clone(),
                                            0,
                                            false,
                                        )
                                        .unwrap();
                                }
                            },
                        )
                        .size_full()
                        .into_any_element()
                    })
                };
                paint(window);
                window.run_until_parked();
                paint(window);
                let (full_tile, clipped) = window.update(|window, _| {
                    let sprites = &window.rendered_frame.scene.polychrome_sprites;
                    let [.., full, clipped] = sprites.as_slice() else {
                        panic!("both paints should insert a sprite");
                    };
                    (full.tile.bounds, *clipped)
                });

                let [image_left, image_top, ..] = snap(image_bounds, scale_factor);
                let [left, top, right, bottom] = snap(bounds, scale_factor);
                assert_eq!(
                    clipped.bounds.origin.map(|value| value.0 as i32),
                    point(left, top),
                );
                let crop = (
                    clipped.tile.bounds.origin.x.0 - full_tile.origin.x.0,
                    clipped.tile.bounds.origin.y.0 - full_tile.origin.y.0,
                    clipped.tile.bounds.size.width.0,
                    clipped.tile.bounds.size.height.0,
                );
                let expected = (
                    left - image_left,
                    top - image_top,
                    right - left,
                    bottom - top,
                );
                if crop != expected {
                    misaligned.push((scale_factor, x, y, width, crop, expected));
                }
            }
        }
        assert!(
            misaligned.is_empty(),
            "(scale, x, y, width, crop, expected) not texel for texel: {misaligned:?}"
        );
    }

    #[gpui::test]
    fn image_object_fit_cover_crops_portrait_to_fixed_element_bounds(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
        let image = test_image_with_size(100, 200);
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            img(ImageSource::Render(image.clone()))
                .size(px(100.))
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

        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            img(ImageSource::Render(image))
                .size(px(100.))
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
                origin: point(px(0.).scale(scale_factor), px(0.).scale(scale_factor)),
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
            (0, 50, 100, 100),
        );
    }

    #[gpui::test]
    fn image_object_fit_cover_crops_to_element_bounds(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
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
    fn image_crop_narrower_than_half_a_texel_keeps_one_texel(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
        window.draw(point(px(0.), px(0.)), size(px(2.), px(32.)), |_, _| {
            img(ImageSource::Render(test_image_with_size(1, 4)))
                .size_full()
                .object_fit(ObjectFit::Cover)
                .into_any_element()
        });

        window.update(|window, _| {
            let sprite = window
                .rendered_frame
                .scene
                .polychrome_sprites
                .last()
                .expect("narrow image should paint a sprite");
            assert_eq!(
                sprite.tile.bounds.size,
                size(DevicePixels(1), DevicePixels(4))
            );
        });
    }

    #[gpui::test]
    fn image_crop_at_far_edge_stays_inside_source_tile(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
        let image = test_image_with_size(4, 4);
        window.draw(point(px(0.), px(0.)), size(px(16.), px(16.)), |_, _| {
            canvas(
                |_, _, _| (),
                move |bounds, _, window, _| {
                    let image_bounds = Bounds::new(bounds.origin, size(px(16.), px(16.)));
                    let crop = Bounds::new(
                        bounds.origin + point(px(14.), px(14.)),
                        size(px(2.), px(2.)),
                    );
                    for bounds in [image_bounds, crop] {
                        window
                            .paint_image(
                                bounds,
                                image_bounds,
                                Corners::default(),
                                image.clone(),
                                0,
                                false,
                            )
                            .unwrap();
                    }
                },
            )
            .size_full()
        });

        window.update(|window, _| {
            let [full, cropped] = window.rendered_frame.scene.polychrome_sprites.as_slice() else {
                panic!("expected full and cropped sprites");
            };
            assert_eq!(
                cropped.tile.bounds,
                Bounds::new(
                    full.tile.bounds.origin + point(DevicePixels(3), DevicePixels(3)),
                    size(DevicePixels(1), DevicePixels(1)),
                )
            );
        });
    }

    #[gpui::test]
    fn explicit_aspect_ratio_sizes_the_auto_axis(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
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
        let mut window = cx.add_empty_window();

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
        let mut window = cx.add_empty_window();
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
    fn an_image_keeps_its_smoothed_corners(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
        window.draw(point(px(0.), px(0.)), size(px(100.), px(100.)), |_, _| {
            div()
                .child(
                    img(ImageSource::Render(test_image_with_size(20, 20)))
                        .size(px(40.))
                        .rounded(px(8.)),
                )
                .child(
                    img(ImageSource::Render(test_image_with_size(20, 20)))
                        .size(px(40.))
                        .rounded(px(8.))
                        .squircle(),
                )
                .into_any_element()
        });

        let smoothings = window.update(|window, _| {
            window
                .rendered_frame
                .scene
                .polychrome_sprites
                .iter()
                .map(|sprite| sprite.corner_smoothing)
                .collect::<Vec<_>>()
        });
        assert_eq!(smoothings, [0., 1.]);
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
            cx.platform()
                .expect_window(window.into())
                .simulate_scale_factor_change(scale_factor);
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
        let mut window = cx.add_empty_window();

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
}
