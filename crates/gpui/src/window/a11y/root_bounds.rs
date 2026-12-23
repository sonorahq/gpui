//! Where the window's own accessibility node stands.

use super::device_rect;
use crate::{Bounds, Decorations, Pixels, Point, Size, Window, point, px, size};

/// The window's visible geometry in device pixels, leaving out the shadow its own decorations
/// draw around it on every edge that is not tiled.
fn root_bounds(
    viewport_size: Size<Pixels>,
    decorations: Decorations,
    client_inset: Option<Pixels>,
    scale_factor: f32,
) -> accesskit::Rect {
    let mut bounds = Bounds::new(Point::default(), viewport_size);
    if let (Decorations::Client { tiling }, Some(inset)) = (decorations, client_inset) {
        let left = if tiling.left { px(0.) } else { inset };
        let right = if tiling.right { px(0.) } else { inset };
        let top = if tiling.top { px(0.) } else { inset };
        let bottom = if tiling.bottom { px(0.) } else { inset };
        bounds = Bounds::new(
            point(left, top),
            size(
                (bounds.size.width - left - right).max(px(0.)),
                (bounds.size.height - top - bottom).max(px(0.)),
            ),
        );
    }
    device_rect(bounds, scale_factor)
}

impl Window {
    pub(in crate::window) fn a11y_root_bounds(&self) -> accesskit::Rect {
        root_bounds(
            self.viewport_size,
            self.window_decorations(),
            self.client_inset,
            self.scale_factor,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::root_bounds;
    use crate::{Decorations, Tiling, px, size};

    #[test]
    fn root_bounds_applies_client_inset_and_tiling() {
        let viewport = size(px(1000.), px(800.));

        // Server decorations ignore client_inset.
        assert_eq!(
            root_bounds(viewport, Decorations::Server, Some(px(12.)), 2.0),
            accesskit::Rect::new(0.0, 0.0, 2000.0, 1600.0)
        );

        // Floating client decorations inset all four edges and scale to device pixels.
        assert_eq!(
            root_bounds(
                viewport,
                Decorations::Client {
                    tiling: Tiling::default(),
                },
                Some(px(12.)),
                2.0,
            ),
            accesskit::Rect::new(24.0, 24.0, 1976.0, 1576.0)
        );

        // Tiled edges keep zero inset while untiled edges keep client_inset.
        let tiling = Tiling {
            left: true,
            top: true,
            right: false,
            bottom: false,
        };
        assert_eq!(
            root_bounds(viewport, Decorations::Client { tiling }, Some(px(10.)), 1.5),
            accesskit::Rect::new(0.0, 0.0, 1485.0, 1185.0)
        );

        // Oversized insets clamp width and height to zero rather than going negative.
        assert_eq!(
            root_bounds(
                size(px(10.), px(8.)),
                Decorations::Client {
                    tiling: Tiling::default(),
                },
                Some(px(20.)),
                1.0,
            ),
            accesskit::Rect::new(20.0, 20.0, 20.0, 20.0)
        );
    }
}
