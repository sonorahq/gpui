//! Backdrop blurs, filtered layers, custom shaders and named spans of paint, with the overscan
//! that lets a blur near the window's edge read real content past it.

use super::*;
use crate::{
    Backdrop, BackdropTint, Filter, LayerFilter, Shader, ShaderInstance, ShaderQuad, SpanId,
    scene::StartFilter,
};

/// A gaussian is cut off after three standard deviations.
const BLUR_REACH: f32 = 3.;
/// The step the overscan past an edge grows and shrinks by, in device pixels, so the offscreen
/// targets sized by it do not change with every pixel a blur's reach moves.
const OVERSCAN_STEP: i32 = 32;
/// The most the frame is drawn past an edge, in logical pixels.
const OVERSCAN_MOST: f32 = 128.;
/// How many frames a wider overscan is kept once nothing needs it, so a backdrop that comes and
/// goes, a toast or a hover, does not resize the offscreen targets every time.
const OVERSCAN_HOLD: u8 = 60;

/// How far past its edges the window draws for the backdrops near them, and whether they blur
/// coarsely.
#[derive(Default)]
pub(super) struct Backdrops {
    past_edges: PastEdges,
    /// How many more frames a wider overscan than needed is kept.
    hold_frames: u8,
    /// Whether backdrops blur only what the window shows, see
    /// [`Window::keep_backdrops_within_edges`].
    within_edges: bool,
    /// Until when backdrops may blur a level shallower, see [`Window::coarsen_backdrops`].
    coarse_until: Option<Instant>,
}

/// How far past the right and bottom edges what is being painted goes.
#[derive(Clone, Copy, Default)]
pub(super) struct PastEdges {
    /// How far the frame is drawn, in device pixels.
    overscan: Size<DevicePixels>,
    /// How many scaled layers are being painted, inside which nothing goes past the edges.
    suppressed: usize,
}

impl PastEdges {
    pub(super) fn overscan(&self) -> Size<DevicePixels> {
        self.overscan
    }
}

impl Backdrops {
    pub(super) fn past_edges(&self) -> PastEdges {
        self.past_edges
    }

    pub(super) fn overscan(&self) -> Size<DevicePixels> {
        self.past_edges.overscan
    }

    pub(super) fn replace_past_edges(&mut self, past_edges: PastEdges) -> PastEdges {
        mem::replace(&mut self.past_edges, past_edges)
    }
}

impl Window {
    /// Lets the frames drawn over the next `hold` blur backdrops a level shallower, which costs
    /// fewer passes and cannot be seen while the content under them moves. Call it on every
    /// frame that moves such content. Once the hold ends the window draws again, so it comes to
    /// rest with the full blur, and cached views that did not change are not rendered for it.
    /// Only the wgpu renderer has the shallower blur.
    pub fn coarsen_backdrops(&mut self, hold: Duration, cx: &mut App) {
        let settling = self.backdrops.coarse_until.is_some();
        self.backdrops.coarse_until = Some(Instant::now() + hold);
        if settling {
            return;
        }
        let handle = self.handle;
        cx.spawn(async move |cx| {
            let mut wait = hold;
            loop {
                cx.background_executor().timer(wait).await;
                let Ok(left) = handle.update(cx, |_, window, _| {
                    let left = window
                        .backdrops
                        .coarse_until
                        .map_or(Duration::ZERO, |until| {
                            until.saturating_duration_since(Instant::now())
                        });
                    if left.is_zero() {
                        window.backdrops.coarse_until = None;
                        window.dirty_window();
                    }
                    left
                }) else {
                    return;
                };
                if left.is_zero() {
                    return;
                }
                wait = left;
            }
        })
        .detach();
    }

    /// Whether backdrops blur only what the window shows. A blur near the right or the bottom edge
    /// otherwise reads what is drawn past it, which suits content that goes on there. Content that
    /// ends with the window leaves nothing to read, so its blurs darken towards those edges. Kept
    /// within them, a blur repeats the edge instead, as it always does at the left and the top.
    ///
    /// Call this while rendering. It holds from the next frame until it is set again.
    pub fn keep_backdrops_within_edges(&mut self, within: bool) {
        self.backdrops.within_edges = within;
    }

    /// The window in device pixels, without the overscan past its right and bottom edges.
    pub(crate) fn device_viewport(&self) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        Bounds::new(
            Point::default(),
            size(
                ScaledPixels((self.viewport_size.width.0 * scale_factor).round()),
                ScaledPixels((self.viewport_size.height.0 * scale_factor).round()),
            ),
        )
    }

    /// How far past the right and bottom edges the frame is drawn, in logical pixels. Nothing
    /// is inside a scaled layer, unless it asks for it with `scale_past_edges`.
    pub(crate) fn backdrop_overscan_pixels(&self) -> Size<Pixels> {
        if self.backdrops.past_edges.suppressed > 0 {
            return Size::default();
        }
        let scale = self.scale_factor().max(f32::EPSILON);
        size(
            px(self.backdrops.past_edges.overscan.width.0 as f32 / scale),
            px(self.backdrops.past_edges.overscan.height.0 as f32 / scale),
        )
    }

    /// Whether a scaled layer that keeps its content inside the edges is being painted.
    pub(super) fn goes_past_no_edge(&self) -> bool {
        self.backdrops.past_edges.suppressed > 0
    }

    /// `bounds` carried on into the overscan past every edge they reach, which is how far
    /// whatever reaches an edge is drawn.
    pub(crate) fn past_edges(&self, mut bounds: Bounds<Pixels>) -> Bounds<Pixels> {
        let overscan = self.backdrop_overscan_pixels();
        let viewport = self.viewport_size;
        // half a device pixel, so an edge snapped to the pixel grid still counts as reaching
        let slack = px(0.5 / self.scale_factor());
        if overscan.height > Pixels::ZERO && bounds.bottom() >= viewport.height - slack {
            bounds.size.height =
                bounds.bottom().max(viewport.height + overscan.height) - bounds.top();
        }
        if overscan.width > Pixels::ZERO && bounds.right() >= viewport.width - slack {
            bounds.size.width = bounds.right().max(viewport.width + overscan.width) - bounds.left();
        }
        bounds
    }

    /// The strips that carry a solid quad that ends at the right or bottom edge on through the
    /// overscan, so the panels and backgrounds a backdrop near that edge blurs go on past it as
    /// the window would if it were larger. A quad shallower than the overscan is a row or a
    /// control that only happens to end at the edge, and gets none. The strips lie past the
    /// edge only, so nothing in the window changes.
    pub(super) fn strips_past_edges(&self, quad: &Quad) -> SmallVec<[Quad; 3]> {
        let mut strips = SmallVec::new();
        let overscan = self.backdrops.past_edges.overscan;
        if self.backdrops.past_edges.suppressed > 0
            || (overscan.width.0 == 0 && overscan.height.0 == 0)
        {
            return strips;
        }
        if quad.background.as_solid().is_none() {
            return strips;
        }
        let scale = self.scale_factor();
        let width = (self.viewport_size.width.0 * scale).round();
        let height = (self.viewport_size.height.0 * scale).round();
        let (past_right, past_bottom) = (overscan.width.0 as f32, overscan.height.0 as f32);
        let bounds = quad.bounds;
        let right = past_right > 0.
            && (bounds.right().0 - width).abs() <= 0.5
            && bounds.size.width.0 >= past_right;
        let bottom = past_bottom > 0.
            && (bounds.bottom().0 - height).abs() <= 0.5
            && bounds.size.height.0 >= past_bottom;
        let strip = |left: f32, top: f32, right: f32, bottom: f32| Quad {
            bounds: Bounds::from_corners(
                point(ScaledPixels(left), ScaledPixels(top)),
                point(ScaledPixels(right), ScaledPixels(bottom)),
            ),
            border_widths: Edges::default(),
            corner_radii: Corners::default(),
            ..*quad
        };
        if right {
            strips.push(strip(
                width,
                bounds.top().0,
                width + past_right,
                bounds.bottom().0,
            ));
        }
        if bottom {
            strips.push(strip(
                bounds.left().0,
                height,
                bounds.right().0,
                height + past_bottom,
            ));
        }
        if right && bottom {
            strips.push(strip(
                width,
                height,
                width + past_right,
                height + past_bottom,
            ));
        }
        strips
    }

    /// Moves the overscan towards what the last frame's backdrops needed: at once when it has
    /// to grow, and after [`OVERSCAN_HOLD`] frames when it can shrink. A change redraws every
    /// view, since a cached one was painted for the old edges.
    fn settle_backdrop_overscan(&mut self) {
        let needed = self.required_backdrop_overscan(&self.rendered_frame.scene);
        let current = self.backdrops.past_edges.overscan;
        let settled = if needed.width > current.width || needed.height > current.height {
            self.backdrops.hold_frames = OVERSCAN_HOLD;
            size(
                current.width.max(needed.width),
                current.height.max(needed.height),
            )
        } else if needed == current {
            self.backdrops.hold_frames = OVERSCAN_HOLD;
            current
        } else if self.backdrops.hold_frames > 0 && !self.backdrops.within_edges {
            self.backdrops.hold_frames -= 1;
            current
        } else {
            needed
        };
        if settled != current {
            self.backdrops.past_edges.overscan = settled;
            self.refreshing = true;
        }
    }

    /// How far past the right and bottom edges a scene's backdrops read, in device pixels,
    /// rounded up to [`OVERSCAN_STEP`] and capped at [`OVERSCAN_MOST`].
    fn required_backdrop_overscan(&self, scene: &Scene) -> Size<DevicePixels> {
        if self.backdrops.within_edges {
            return Size::default();
        }
        let scale = self.scale_factor();
        let width = (self.viewport_size.width.0 * scale).round();
        let height = (self.viewport_size.height.0 * scale).round();
        let visible = Bounds::new(
            Point::default(),
            size(ScaledPixels(width), ScaledPixels(height)),
        );
        let mut right = 0f32;
        let mut bottom = 0f32;
        for backdrop in &scene.backdrops {
            if backdrop.blur <= 0. || backdrop.opacity <= 0. {
                continue;
            }
            let shown = backdrop
                .bounds
                .intersect(&backdrop.content_mask.bounds)
                .intersect(&visible);
            if shown.is_empty() {
                continue;
            }
            let reach = (backdrop.blur * BLUR_REACH).ceil();
            right = right.max(shown.right().0 + reach - width);
            bottom = bottom.max(shown.bottom().0 + reach - height);
        }
        let most = (OVERSCAN_MOST * scale).ceil() as i32;
        let step = |past: f32| {
            let steps = (past / OVERSCAN_STEP as f32).ceil().max(0.) as i32;
            DevicePixels((steps * OVERSCAN_STEP).min(most))
        };
        size(step(right), step(bottom))
    }

    /// Paints everything the callback draws into an offscreen layer, applies the given effects,
    /// and composites the result back into the frame. `reach` is how far past `bounds` the
    /// element paints on its own, its drop shadows, so the layer keeps room for them rather
    /// than clipping them until the filter lets go. An edge fade is measured from the layer's
    /// edge, so a layer that fades keeps no such room.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn with_filter<R>(
        &mut self,
        bounds: Bounds<Pixels>,
        filter: LayerFilter,
        reach: Pixels,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.with_clipped_filter(bounds, filter, Corners::default(), 0., reach, f)
    }

    /// [`Window::with_filter`] that also clips the layer to `bounds` rounded by `corners` and
    /// smoothed by `corner_smoothing`, when the filter asks for it with `clip_corners`. A clipped
    /// layer keeps no room past `bounds`.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn with_clipped_filter<R>(
        &mut self,
        bounds: Bounds<Pixels>,
        filter: LayerFilter,
        corners: Corners<Pixels>,
        corner_smoothing: f32,
        reach: Pixels,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        if let Some(scale) = filter.scale {
            assert!(
                scale.is_finite() && scale > 0.0,
                "layer scale must be finite and greater than zero"
            );
        }
        if let Some(translation) = filter.translate {
            assert!(
                translation.x.0.is_finite() && translation.y.0.is_finite(),
                "layer translation must be finite"
            );
        }
        if let Some(opacity) = filter.opacity {
            assert!(opacity.is_finite(), "layer opacity must be finite");
        }
        let grows_from = filter.scale_origin;
        let scale_past_edges = filter.scale_past_edges;
        let element_bounds = bounds.scale(scale_factor);
        // An unclipped layer leaves its clip empty, so siblings with the same effects still
        // compare equal and share one composite.
        let (clip, corners, corner_smoothing) = match filter.clip_corners {
            true => (
                element_bounds,
                corners.scale(scale_factor),
                corner_smoothing,
            ),
            false => (Bounds::default(), Corners::default(), 0.),
        };
        let filter = Filter {
            clip,
            corners,
            corner_smoothing,
            blur: filter.blur.map_or(0., |blur| blur.0 * scale_factor),
            fade_top: filter.fade_top.map_or(0., |fade| fade.0 * scale_factor),
            fade_bottom: filter.fade_bottom.map_or(0., |fade| fade.0 * scale_factor),
            fade_left: filter.fade_left.map_or(0., |fade| fade.0 * scale_factor),
            fade_right: filter.fade_right.map_or(0., |fade| fade.0 * scale_factor),
            scale: filter.scale.unwrap_or(1.0),
            translate: filter.translate.map_or_else(Point::default, |translation| {
                translation.scale(scale_factor)
            }),
            opacity: filter.opacity.map_or(1., |opacity| opacity.clamp(0., 1.)),
        };
        if filter.is_noop() {
            return f(self);
        }

        let transform_origin = match grows_from {
            Some(origin) => {
                element_bounds.origin
                    + point(
                        element_bounds.size.width * origin.x,
                        element_bounds.size.height * origin.y,
                    )
            }
            None => element_bounds.center(),
        };
        let fades = filter.fade_top + filter.fade_bottom + filter.fade_left + filter.fade_right;
        let reach = match fades > 0. || filter.rounds() {
            true => 0.,
            false => reach.0.max(0.) * scale_factor,
        };
        let mut source_bounds =
            element_bounds.dilate(ScaledPixels(filter.blur * BLUR_REACH + reach));
        // A layer reaching an edge holds what its content draws past it too, unless it fades
        // out towards that edge. A scaled one could carry the overscan back into the window, so
        // nothing inside it goes past the edges unless the element asks for it.
        let held = filter.scales() && !scale_past_edges;
        if held {
            self.backdrops.past_edges.suppressed += 1;
        } else if self.backdrops.past_edges.suppressed == 0 {
            let width = (self.viewport_size.width.0 * scale_factor).round();
            let height = (self.viewport_size.height.0 * scale_factor).round();
            let overscan = self.backdrops.past_edges.overscan;
            if overscan.height.0 > 0
                && filter.fade_bottom <= 0.
                && source_bounds.bottom().0 >= height - 0.5
            {
                let bottom = source_bounds
                    .bottom()
                    .0
                    .max(height + overscan.height.0 as f32);
                source_bounds.size.height.0 = bottom - source_bounds.origin.y.0;
            }
            if overscan.width.0 > 0
                && filter.fade_right <= 0.
                && source_bounds.right().0 >= width - 0.5
            {
                let right = source_bounds.right().0.max(width + overscan.width.0 as f32);
                source_bounds.size.width.0 = right - source_bounds.origin.x.0;
            }
        }
        let content_mask = self.snapped_content_mask().bounds;
        self.rendered_frame.push_filter(StartFilter {
            source_bounds,
            transform_origin,
            content_mask,
            filter,
        });
        let result = f(self);
        self.rendered_frame.pop_filter();
        if held {
            self.backdrops.past_edges.suppressed -= 1;
        }
        result
    }

    /// Paint one or more quads into the scene for the next frame at the current stacking context.
    /// Blur whatever has already been painted behind the given bounds, saturate it by
    /// `saturation` and mix it towards `tint`. A saturation of 1 and a tint of no amount leave
    /// the blur as it is.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_backdrop(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_smoothing: f32,
        blur: Pixels,
        saturation: f32,
        tint: BackdropTint,
    ) {
        self.invalidator.debug_assert_paint();

        if blur <= Pixels::ZERO {
            return;
        }

        let scale_factor = self.scale_factor();
        // A backdrop shows only in the window, never in the overscan another one reads.
        let visible = self.device_viewport();
        self.rendered_frame.insert_primitive(Backdrop {
            order: 0,
            corner_smoothing,
            blur: blur.0 * scale_factor,
            opacity: self.element_opacity(),
            bounds: self.snap_bounds(bounds),
            content_mask: ContentMask {
                bounds: self.snapped_content_mask().bounds.intersect(&visible),
            },
            corner_radii: corner_radii.scale(scale_factor),
            tint: tint.color,
            tint_amount: tint.amount,
            saturation,
        });
    }

    /// Compiles `shaders` for this window in the background. Without this the first frame that
    /// paints a shader compiles it, which can hold the window up for a tenth of a second.
    pub fn prepare_shaders(&self, shaders: &[Shader], cx: &App) {
        for shader in shaders {
            if let Some(work) = self.platform_window.prepare_shader(shader.id()) {
                cx.background_executor()
                    .spawn(async move { work() })
                    .detach();
            }
        }
    }

    /// Paints a custom shader over a rounded rectangle at the current stacking context. The
    /// shader's colour is clipped to the corners, antialiased at the edge and faded by the
    /// element's opacity. Radii larger than half the shorter side are clamped to it.
    ///
    /// The shader animates only by `instance.time`, so painting it never requests another
    /// frame. An animated caller requests one itself, and one that passes a constant time
    /// draws a still frame.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_shader(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shader: &Shader,
        instance: ShaderInstance,
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let bounds = self.snap_bounds(bounds);
        let corner_radii = corner_radii
            .scale(scale_factor)
            .clamp_radii_for_quad_size(bounds.size);
        self.rendered_frame.insert_primitive(ShaderQuad {
            order: 0,
            shader: shader.id(),
            opacity: self.element_opacity(),
            time: instance.time,
            bounds,
            content_mask: self.snapped_content_mask(),
            corner_radii,
            scale_factor,
            pad: [0; 3],
            params: instance.params,
            colors: instance.rgba_colors(),
        });
    }

    /// Grows or shrinks the overscan to what the last frame's backdrops need and hands the
    /// frame's settings to the scene about to be painted.
    pub(super) fn begin_backdrops(&mut self) {
        self.settle_backdrop_overscan();
    }

    /// How far the frame is drawn past the window's edges, and whether its backdrops may blur a
    /// level shallower.
    pub(super) fn scene_backdrops(&self) -> (Size<DevicePixels>, bool) {
        let coarse = self
            .backdrops
            .coarse_until
            .is_some_and(|until| Instant::now() < until);
        (self.backdrops.past_edges.overscan, coarse)
    }

    pub(super) fn set_scene_backdrops(&mut self) {
        let (overscan, coarse) = self.scene_backdrops();
        let scene = &mut self.rendered_frame.scene;
        scene.overscan = overscan;
        scene.coarse_backdrops = coarse;
    }

    /// A backdrop that reaches past an edge for the first time draws once more with the frame
    /// grown to hold what lies there, and one just kept within the edges with the frame cut to
    /// them.
    pub(super) fn redraw_for_overscan(&mut self) {
        let needed = self.required_backdrop_overscan(&self.rendered_frame.scene);
        let current = self.backdrops.past_edges.overscan;
        if needed.width > current.width
            || needed.height > current.height
            || (self.backdrops.within_edges && current != needed)
        {
            self.dirty_window();
        }
    }

    /// Names what `f` paints, so that [`Window::replay_span`] can paint it again on a later
    /// frame once the element that drew it is gone. `bounds` comes back from
    /// [`Window::rendered_span`]. A span survives a cached view replaying its paint.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn with_paint_span<R>(
        &mut self,
        id: SpanId,
        bounds: Bounds<Pixels>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint();

        self.rendered_frame.push_span(id, bounds);
        let result = f(self);
        self.rendered_frame.pop_span();
        result
    }

    /// Whether the frame being painted already holds a span named `id`. Only a deferred draw can
    /// tell, since the views painted before it are in the frame by then.
    pub fn span_painted(&self, id: SpanId) -> bool {
        self.rendered_frame.scene.painted_span(id).is_some()
    }

    /// The bounds of the span named `id` in the last frame drawn, when it held one.
    pub fn rendered_span(&self, id: SpanId) -> Option<Bounds<Pixels>> {
        let scene = &self.rendered_frame.scene;
        let span = match self.invalidator.phase() {
            DrawPhase::Paint => scene.last_span(id),
            DrawPhase::None | DrawPhase::Prepaint | DrawPhase::Focus => scene.painted_span(id),
        };
        span.map(|span| span.bounds)
    }

    /// Paints what the last frame painted in its span `id` again, under the same name, with
    /// the alpha of every colour scaled by `fade`. Only the pixels come back: nothing in the
    /// span answers the pointer or the keyboard. Returns whether the last frame held the span.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn replay_span(&mut self, id: SpanId, fade: f32) -> bool {
        self.invalidator.debug_assert_paint();

        let Some(span) = self.rendered_frame.scene.last_span(id) else {
            return false;
        };
        let (bounds, operations) = (span.bounds, span.faded(fade));
        self.rendered_frame.push_span(id, bounds);
        self.rendered_frame.paint_operations(operations);
        self.rendered_frame.pop_span();
        true
    }
}

impl Frame {
    pub(crate) fn push_filter(&mut self, filter: StartFilter) {
        match self.records.is_at_root() {
            true => self.scene.push_filter(
                filter.source_bounds,
                filter.transform_origin,
                filter.content_mask,
                filter.filter,
            ),
            false => self
                .records
                .push_operation(PaintOperation::StartFilter(filter)),
        }
    }

    pub(crate) fn pop_filter(&mut self) {
        match self.records.is_at_root() {
            true => self.scene.pop_filter(),
            false => self.records.push_operation(PaintOperation::EndFilter),
        }
    }

    fn push_span(&mut self, id: SpanId, bounds: Bounds<Pixels>) {
        match self.records.is_at_root() {
            true => self.scene.push_span(id, bounds),
            false => self
                .records
                .push_operation(PaintOperation::StartSpan(id, bounds)),
        }
    }

    fn pop_span(&mut self) {
        match self.records.is_at_root() {
            true => self.scene.pop_span(),
            false => self.records.push_operation(PaintOperation::EndSpan),
        }
    }

    fn paint_operations(&mut self, operations: Vec<PaintOperation>) {
        for operation in operations {
            match operation {
                PaintOperation::Primitive(primitive) => self.insert_primitive(primitive),
                PaintOperation::AnimatedSprite(animated) => {
                    let (sprite, animation) = *animated;
                    self.insert_animated_sprite(sprite, animation)
                }
                PaintOperation::StartLayer | PaintOperation::FlatLayer(_) => self.push_layer(),
                PaintOperation::EndLayer => self.pop_layer(),
                PaintOperation::StartFilter(filter) => self.push_filter(filter),
                PaintOperation::EndFilter => self.pop_filter(),
                PaintOperation::StartSpan(id, bounds) => self.push_span(id, bounds),
                PaintOperation::EndSpan => self.pop_span(),
                PaintOperation::Child(()) => {}
            }
        }
    }

    /// Inserts the pieces of one shape at one order between them.
    pub(crate) fn insert_as_one(&mut self, pieces: impl IntoIterator<Item = Quad>) {
        match self.records.is_at_root() {
            true => self.scene.insert_as_one(pieces),
            false => {
                let layered = !self.records.has_open_layer();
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Context, IntoElement, Render, TestAppContext, div, hsla};

    #[crate::test]
    fn coming_to_rest_with_the_full_blur_renders_no_cached_view(cx: &mut TestAppContext) {
        const HOLD: Duration = Duration::from_millis(1);

        struct Child {
            renders: usize,
        }

        impl Render for Child {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div()
            }
        }

        struct Root {
            child: crate::Entity<Child>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.child
                    .clone()
                    .cached(crate::StyleRefinement::default().size(px(10.)))
            }
        }

        let child = cx.new(|_| Child { renders: 0 });
        let window = cx.add_window(|_, _| Root {
            child: child.clone(),
        });
        let draw = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                window.rendered_frame.scene.coarse_backdrops
            })
            .unwrap()
        };
        window
            .update(cx, |_, window, cx| {
                window.backdrops.coarse_until = Some(Instant::now() + Duration::from_secs(60));
                window.refresh();
                cx.notify();
            })
            .unwrap();
        assert!(draw(cx), "a moving page blurs coarsely");
        let renders = child.read_with(cx, |child, _| child.renders);

        window
            .update(cx, |_, window, cx| {
                window.backdrops.coarse_until = None;
                window.coarsen_backdrops(HOLD, cx);
            })
            .unwrap();
        std::thread::sleep(HOLD * 2);
        cx.executor().advance_clock(HOLD);
        cx.run_until_parked();
        window
            .update(cx, |_, window, _| {
                assert!(window.backdrops.coarse_until.is_none());
                assert!(window.invalidator.is_dirty(), "the window draws once more");
            })
            .unwrap();
        assert!(!draw(cx), "a page at rest has the full blur");
        assert_eq!(child.read_with(cx, |child, _| child.renders), renders);
    }

    #[crate::test]
    fn layer_scale_does_not_change_layout_bounds(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
        let element = |scale| {
            div()
                .debug_selector(|| "scaled-root".into())
                .flex()
                .w(px(240.0))
                .h(px(120.0))
                .layer_scale(scale)
                .child(
                    div()
                        .debug_selector(|| "fixed-child".into())
                        .w(px(80.0))
                        .h_full()
                        .child("This text keeps the same wrapping width"),
                )
                .child(
                    div()
                        .debug_selector(|| "flex-child".into())
                        .flex_1()
                        .h_full(),
                )
        };

        window.draw(
            point(px(10.0), px(20.0)),
            size(px(400.0), px(300.0)),
            |_, _| element(1.0),
        );
        let (unscaled_bounds, unscaled_effects) = window.update(|window, _| {
            (
                window.rendered_frame.debug_bounds.clone(),
                window.rendered_frame.scene.effects.len(),
            )
        });

        window.draw(
            point(px(10.0), px(20.0)),
            size(px(400.0), px(300.0)),
            |_, _| element(0.9973),
        );
        let (scaled_bounds, scaled_effects) = window.update(|window, _| {
            (
                window.rendered_frame.debug_bounds.clone(),
                window.rendered_frame.scene.effects.len(),
            )
        });

        assert_eq!(unscaled_bounds, scaled_bounds);
        assert_eq!(unscaled_effects, 0);
        assert_eq!(scaled_effects, 1);
    }

    #[crate::test]
    fn test_hitboxes_stop_at_the_window_edge_over_overscan(cx: &mut TestAppContext) {
        struct EdgeBlurView;

        impl Render for EdgeBlurView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .relative()
                    // a clickable row that runs on past the bottom edge
                    .child(
                        div()
                            .id("row")
                            .absolute()
                            .left_0()
                            .right_0()
                            .bottom(px(-40.))
                            .h(px(80.))
                            .on_click(|_, _, _| {}),
                    )
                    // a frosted bar along the bottom edge, which draws the frame past it
                    .child(
                        div()
                            .absolute()
                            .left_0()
                            .right_0()
                            .bottom_0()
                            .h(px(20.))
                            .backdrop_blur(px(12.)),
                    )
            }
        }

        let window = cx.add_window(|_, _| EdgeBlurView);
        // The first frame finds the backdrop and the next one draws with the overscan.
        for _ in 0..2 {
            cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
                .unwrap();
        }
        cx.update_window(window.into(), |_, window, _| {
            assert!(window.backdrops.overscan().height.0 > 0);
            let bottom = window.viewport_size.height;
            let inside = window
                .rendered_frame
                .hit_test(point(px(10.), bottom - px(5.)));
            assert!(!inside.ids.is_empty());
            let past = window
                .rendered_frame
                .hit_test(point(px(10.), bottom + px(5.)));
            assert!(
                past.ids.is_empty(),
                "a pointer past the window edge must not reach a hitbox in the overscan"
            );
        })
        .unwrap();
    }

    #[crate::test]
    fn test_backdrops_kept_within_the_edges_draw_nothing_past_them(cx: &mut TestAppContext) {
        struct EdgeBlurView {
            within: bool,
        }

        impl Render for EdgeBlurView {
            fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                window.keep_backdrops_within_edges(self.within);
                div().size_full().relative().child(
                    div()
                        .absolute()
                        .left_0()
                        .right_0()
                        .bottom_0()
                        .h(px(20.))
                        .backdrop_blur(px(12.)),
                )
            }
        }

        let window = cx.add_window(|_, _| EdgeBlurView { within: false });
        for (within, past) in [(false, true), (true, false), (false, true)] {
            window
                .update(cx, |view, _, cx| {
                    view.within = within;
                    cx.notify();
                })
                .unwrap();
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                // The frame that sets it asks for the one that follows it.
                if window.invalidator.is_dirty() {
                    window.draw(cx).clear(cx);
                }
                assert_eq!(window.backdrops.overscan().height.0 > 0, past);
                assert!(!window.invalidator.is_dirty());
            })
            .unwrap();
        }
    }

    #[crate::test]
    fn test_a_tint_carried_past_the_edge_draws_over_its_backdrop(cx: &mut TestAppContext) {
        const TINT: crate::Hsla = crate::Hsla {
            h: 0.6,
            s: 0.5,
            l: 0.5,
            a: 0.5,
        };

        struct EdgePaneView;

        impl Render for EdgePaneView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .relative()
                    .bg(hsla(0., 0., 0.1, 1.))
                    // a frosted pane along the right edge, its translucent tint wider than the
                    // overscan
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .right_0()
                            .bottom_0()
                            .w(px(200.))
                            .backdrop_blur(px(12.))
                            .bg(TINT),
                    )
            }
        }

        let window = cx.add_window(|_, _| EdgePaneView);
        // The first frame finds the backdrop and the next one draws with the overscan.
        for _ in 0..2 {
            cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
                .unwrap();
        }
        cx.update_window(window.into(), |_, window, _| {
            assert!(window.backdrops.overscan().width.0 > 0);
            let scene = &window.rendered_frame.scene;
            let width = (window.viewport_size.width.0 * window.scale_factor()).round();
            let backdrop = scene.backdrops.first().expect("the pane's backdrop");
            let strips: Vec<_> = scene
                .quads
                .iter()
                .filter(|quad| {
                    quad.bounds.left().0 >= width && quad.background.as_solid() == Some(TINT)
                })
                .collect();
            assert!(!strips.is_empty());
            for strip in strips {
                assert!(
                    strip.order >= backdrop.order,
                    "a strip of the tint at {} draws under its backdrop at {}",
                    strip.order,
                    backdrop.order
                );
            }
        })
        .unwrap();
    }

    #[crate::test]
    fn test_a_scaled_layer_goes_past_the_edge_only_when_asked(cx: &mut TestAppContext) {
        const PAGE: crate::Hsla = crate::Hsla {
            h: 0.6,
            s: 0.5,
            l: 0.5,
            a: 1.,
        };

        struct ScaledPageView {
            past_edges: bool,
        }

        impl Render for ScaledPageView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let page = div().size_full().layer_scale(0.99);
                let page = match self.past_edges {
                    true => page.layer_scale_past_edges(),
                    false => page,
                };
                div()
                    .size_full()
                    .relative()
                    .child(page.child(div().size_full().bg(PAGE)))
                    // a frosted bar along the bottom edge, which draws the frame past it
                    .child(
                        div()
                            .absolute()
                            .left_0()
                            .right_0()
                            .bottom_0()
                            .h(px(20.))
                            .backdrop_blur(px(12.)),
                    )
            }
        }

        for past_edges in [false, true] {
            let window = cx.add_window(|_, _| ScaledPageView { past_edges });
            // The first frame finds the backdrop and the next one draws with the overscan.
            for _ in 0..2 {
                cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
                    .unwrap();
            }
            cx.update_window(window.into(), |_, window, _| {
                let overscan = window.backdrops.overscan().height.0 as f32;
                assert!(overscan > 0.);
                let height = (window.viewport_size.height.0 * window.scale_factor()).round();
                let page_bottom = window
                    .rendered_frame
                    .scene
                    .quads
                    .iter()
                    .filter(|quad| quad.background.as_solid() == Some(PAGE))
                    .map(|quad| quad.bounds.intersect(&quad.content_mask.bounds).bottom().0)
                    .fold(0., f32::max);
                let expected = match past_edges {
                    true => height + overscan,
                    false => height,
                };
                assert_eq!(page_bottom, expected);
            })
            .unwrap();
        }
    }

    #[crate::test]
    fn filled_rounded_quad_is_one_scene_quad(cx: &mut TestAppContext) {
        struct Card;

        impl Render for Card {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size(px(100.))
                    .rounded(px(12.))
                    .bg(crate::rgb(0xff0000))
            }
        }

        let window = cx.add_window(|_, _| Card);
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            let side = ScaledPixels(100. * window.scale_factor());
            let quads = window.painted_quads();
            assert_eq!(quads.len(), 1, "{quads:#?}");
            assert_eq!(
                quads[0].bounds,
                Bounds::new(point(ScaledPixels(0.), ScaledPixels(0.)), size(side, side))
            );
        })
        .expect("draw window");
    }

    #[test]
    fn largest_border_interior_clears_unequal_smoothed_borders() {
        let mut quad = Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(0.0)),
                size(ScaledPixels(200.0), ScaledPixels(200.0)),
            ),
            content_mask: ContentMask {
                bounds: Bounds::new(
                    point(ScaledPixels(0.0), ScaledPixels(0.0)),
                    size(ScaledPixels(200.0), ScaledPixels(200.0)),
                ),
            },
            background: crate::Background::default(),
            border_color: crate::black(),
            corner_radii: Corners::all(ScaledPixels(60.0)),
            border_widths: Edges {
                top: ScaledPixels(1.0),
                right: ScaledPixels(50.0),
                bottom: ScaledPixels(1.0),
                left: ScaledPixels(50.0),
            },
            corner_smoothing: 1.0,
            pad: 0,
        };
        let interior = Window::largest_border_interior(&quad);
        assert!(
            !interior.contains(&point(ScaledPixels(64.5), ScaledPixels(29.5))),
            "interior cutout {interior:?} must not clip a smoothed corner offset by the wider border"
        );
        assert!(interior.origin.y > ScaledPixels(63.0));

        quad.corner_radii = Corners::all(ScaledPixels(0.0));
        let square_interior = Window::largest_border_interior(&quad);
        assert_eq!(square_interior.origin.y, ScaledPixels(2.0));
        assert_eq!(square_interior.origin.x, ScaledPixels(51.0));
    }

    #[crate::test]
    fn test_collapsed_inset_shadow_hole_stays_empty_at_fractional_origin(cx: &mut TestAppContext) {
        struct BlankView;
        impl Render for BlankView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
            }
        }
        let window = cx.add_window(|_, _| BlankView);
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            window.invalidator.set_phase(DrawPhase::Paint);
            let bounds = Bounds::new(point(px(10.5), px(10.5)), size(px(20.0), px(20.0)));
            window.paint_inset_shadows(
                bounds,
                Corners::default(),
                0.0,
                &[BoxShadow {
                    color: crate::black(),
                    offset: point(px(0.0), px(0.0)),
                    blur_radius: px(4.0),
                    spread_radius: px(10.0),
                    inset: true,
                }],
            );
            let shadow = window
                .rendered_frame
                .scene
                .shadows
                .last()
                .expect("collapsed inset shadow inserted");
            assert!(
                shadow.shape_bounds.is_empty(),
                "collapsed inset hole at fractional origin must stay empty, got {:?}",
                shadow.shape_bounds
            );
        })
        .unwrap();
    }
}
