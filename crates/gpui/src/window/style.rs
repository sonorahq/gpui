#[cfg(debug_assertions)]
use crate::BorderStyle;
use crate::{
    App, Bounds, Corners, Edges, Fill, Hsla, Pixels, Style, Window, color::BackgroundTag, quad,
};

/// Use this struct for interfacing with the 'debug_below' styling from your own elements.
/// If a parent element has this style set on it, then this struct will be set as a global in
/// GPUI.
#[cfg(debug_assertions)]
pub struct DebugBelow;

#[cfg(debug_assertions)]
impl crate::Global for DebugBelow {}

impl Style {
    /// Paints the background of an element styled with this style.
    pub fn paint(
        &self,
        bounds: Bounds<Pixels>,
        window: &mut Window,
        cx: &mut App,
        continuation: impl FnOnce(&mut Window, &mut App),
    ) {
        if self.filter.is_none() {
            return self.paint_sharp(bounds, window, cx, continuation);
        }

        let corners = match self.filter.clip_corners {
            true => self
                .corner_radii
                .to_pixels(window.rem_size())
                .clamp_radii_for_quad_size(bounds.size),
            false => Corners::default(),
        };
        window.with_clipped_filter(
            bounds,
            self.filter,
            corners,
            self.corner_smoothing.clamp(0., 1.),
            self.shadow_reach(),
            |window| self.paint_sharp(bounds, window, cx, continuation),
        );
    }

    /// How far this element's drop shadows reach past its bounds, the gaussian tail included,
    /// which is the room a layer opened for its filter has to keep.
    fn shadow_reach(&self) -> Pixels {
        self.box_shadow
            .iter()
            .filter(|shadow| !shadow.inset)
            .map(|shadow| {
                shadow.offset.x.abs().max(shadow.offset.y.abs())
                    + shadow.spread_radius
                    + shadow.blur_radius * 3.
            })
            .fold(Pixels::ZERO, Pixels::max)
    }

    fn paint_sharp(
        &self,
        bounds: Bounds<Pixels>,
        window: &mut Window,
        cx: &mut App,
        continuation: impl FnOnce(&mut Window, &mut App),
    ) {
        #[cfg(debug_assertions)]
        if self.debug_below {
            cx.set_global(DebugBelow)
        }

        #[cfg(debug_assertions)]
        if self.debug || cx.has_global::<DebugBelow>() {
            window.paint_quad(crate::outline(bounds, crate::red(), BorderStyle::default()));
        }

        let rem_size = window.rem_size();
        let corner_radii = self
            .corner_radii
            .to_pixels(rem_size)
            .clamp_radii_for_quad_size(bounds.size);
        let smoothing = self.corner_smoothing.clamp(0., 1.);

        window.paint_drop_shadows(bounds, corner_radii, smoothing, &self.box_shadow);

        if let Some(blur) = self.backdrop_blur {
            let tint = self.backdrop_tint.unwrap_or_default();
            let saturation = self.backdrop_saturation.unwrap_or(1.);
            window.paint_backdrop(bounds, corner_radii, smoothing, blur, saturation, tint);
        }

        let background_color = self.background.as_ref().and_then(Fill::color);
        if background_color.is_some_and(|color| !color.is_transparent()) {
            let mut border_color = match background_color {
                Some(color) => match color.tag {
                    BackgroundTag::Solid
                    | BackgroundTag::PatternSlash
                    | BackgroundTag::Checkerboard => color.solid,

                    BackgroundTag::LinearGradient => color
                        .colors
                        .first()
                        .map(|stop| stop.color)
                        .unwrap_or_default(),
                },
                None => Hsla::default(),
            };
            border_color.a = 0.;
            window.paint_quad(
                quad(
                    bounds,
                    corner_radii,
                    background_color.unwrap_or_default(),
                    Edges::default(),
                    border_color,
                    self.border_style,
                )
                .corner_smoothing(smoothing),
            );
        }

        window.paint_inset_shadows(bounds, corner_radii, smoothing, &self.box_shadow);

        continuation(window, cx);

        if self.is_border_visible() {
            let border_widths = self.border_widths.to_pixels(rem_size);
            let mut background = self.border_color.unwrap_or_default();
            background.a = 0.;
            window.paint_quad(
                quad(
                    bounds,
                    corner_radii,
                    background,
                    border_widths,
                    self.border_color.unwrap_or_default(),
                    self.border_style,
                )
                .corner_smoothing(smoothing),
            );
        }

        #[cfg(debug_assertions)]
        if self.debug_below {
            cx.remove_global::<DebugBelow>();
        }
    }

    fn is_border_visible(&self) -> bool {
        self.border_color
            .is_some_and(|color| !color.is_transparent())
            && self.border_widths.any(|length| !length.is_zero())
    }
}
