//! The device pixel grid: subtrees that leave it, and what an animation moves through layout,
//! which glides off the grid until it settles.

use super::*;

/// How the elements being drawn sit on the device pixel grid.
pub(super) struct Snapping {
    /// Whether the subtree being drawn keeps to the grid.
    pub(super) snapped: bool,
    /// Whether an animation carries the element being painted off the grid.
    pub(super) gliding: bool,
    /// Where the gliding element starts, in device pixels, which its text is placed from.
    pub(super) glide_origin: Point<ScaledPixels>,
    /// Whether an animation asked for the frame about to be drawn.
    animation_requested: Cell<bool>,
    drawn_at: Option<gpui_scheduler::Instant>,
    drawn_viewport: Option<Size<Pixels>>,
    /// The views with something an animation left off the grid, which draw again until it lands.
    unsettled_views: FxHashSet<EntityId>,
    unsettled_window: bool,
}

impl Default for Snapping {
    fn default() -> Self {
        Self {
            snapped: true,
            gliding: false,
            glide_origin: Point::default(),
            animation_requested: Cell::new(false),
            drawn_at: None,
            drawn_viewport: None,
            unsettled_views: FxHashSet::default(),
            unsettled_window: false,
        }
    }
}

impl Snapping {
    /// Whether what is painted now goes on whole device pixels.
    pub(super) fn on_grid(&self) -> bool {
        self.snapped && !self.gliding
    }
}

impl Window {
    /// Takes a subtree off the grid or puts it back on it for as long as its element is laid out
    /// or painted, when its style says so. Hand the result to [`Self::leave_snapping`].
    pub(crate) fn enter_snapping(&mut self, snap: Option<bool>) -> bool {
        let snapped = snap.unwrap_or(self.snapping.snapped);
        mem::replace(&mut self.snapping.snapped, snapped)
    }

    pub(crate) fn leave_snapping(&mut self, was: bool) {
        self.snapping.snapped = was;
    }

    /// [`Self::enter_snapping`] for prepaint. A subtree leaving the grid keeps the offset its own
    /// bounds were placed with, so its children move with it rather than half a pixel apart.
    pub(crate) fn enter_snapping_offset(&mut self, snap: Option<bool>) -> (bool, bool) {
        let was = self.enter_snapping(snap);
        let leaves = was && !self.snapping.snapped;
        if leaves {
            let offset = self.pixel_snap_point(self.element_offset());
            self.element_offset_stack.push(offset);
        }
        (was, leaves)
    }

    pub(crate) fn leave_snapping_offset(&mut self, (was, leaves): (bool, bool)) {
        if leaves {
            self.element_offset_stack.pop();
        }
        self.leave_snapping(was);
    }

    /// Lays a subtree out at exactly the offset it was given, and paints its quads, images and
    /// icons at exactly the bounds they were given, instead of rounding either to the device
    /// pixel grid. Shadows still grow to cover whole device pixels, so a shadow's extent steps
    /// a pixel at a time under a quad that glides. An element that animates its own position
    /// wants this: rounding turns a smooth path into whole-pixel steps, so a decelerating one
    /// either sits on its last pixel for several frames or stops while it is still visibly
    /// moving. Text in such a subtree is drawn unhinted at an eighth of a pixel both ways, so it
    /// moves and scales smoothly too. Only an edge that falls between pixels softens. Elements
    /// styled with [`Styled::pixel_snap`](crate::Styled::pixel_snap) set this for themselves.
    /// This method should only be called during the prepaint or paint phase of element drawing.
    pub fn with_pixel_snapping<R>(&mut self, snap: bool, f: impl FnOnce(&mut Self) -> R) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();

        let was = std::mem::replace(&mut self.snapping.snapped, snap);
        let result = f(self);
        self.snapping.snapped = was;
        result
    }

    /// Paints what `f` draws for an element at `origin` whose layout bounds have an edge an
    /// animation moved off the grid this frame, with quads, icons and images at the bounds they
    /// were given.
    pub(crate) fn with_gliding<R>(
        &mut self,
        gliding: bool,
        origin: Point<Pixels>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let origin = origin.scale(self.scale_factor());
        let was = std::mem::replace(&mut self.snapping.gliding, gliding);
        let was_origin = std::mem::replace(&mut self.snapping.glide_origin, origin);
        let result = f(self);
        self.snapping.gliding = was;
        self.snapping.glide_origin = was_origin;
        result
    }

    /// Whether the node's bounds, once [`Self::layout_bounds`] placed it, have an edge an
    /// animation moved off the grid lately. A node that has not settled yet has the view drawing
    /// it draw again next frame.
    pub(crate) fn layout_gliding(&mut self, layout_id: LayoutId) -> bool {
        let layout_engine = self.layout_engine.as_ref().unwrap();
        if layout_engine.unsettled(layout_id) {
            match self.rendered_entity_stack.last() {
                Some(&view) => {
                    self.snapping.unsettled_views.insert(view);
                }
                None => self.snapping.unsettled_window = true,
            }
        }
        self.layout_engine.as_ref().unwrap().gliding(layout_id)
    }

    /// Whether the element painting now glides, and whether any view or the window was left to
    /// settle onto the grid this frame.
    #[cfg(test)]
    pub(crate) fn motion_state(&self) -> (bool, bool) {
        (
            self.snapping.gliding,
            !self.snapping.unsettled_views.is_empty() || self.snapping.unsettled_window,
        )
    }

    /// Where a laid out node was placed before rounding. `None` until its bounds are read this
    /// frame.
    pub(crate) fn layout_unrounded(&self, layout_id: LayoutId) -> Option<crate::taffy::Unrounded> {
        self.layout_engine.as_ref()?.unrounded(layout_id)
    }

    /// Paints a straight underline inside a subtree off the pixel grid as quads at its exact place,
    /// leaving out the device-space `exclusions`. The underline primitive fills whole pixel rows,
    /// so under text that glides between pixels it would step a row at a time, while a quad's
    /// edges are antialiased and move with the text. It keeps its thickness in whole device
    /// pixels.
    pub(super) fn paint_gliding_underline(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
        exclusions: &[Range<ScaledPixels>],
    ) {
        let scale_factor = self.scale_factor();
        let thickness = px(self.snap_stroke(style.thickness).0 / scale_factor);
        let color = style.color.unwrap_or_default();
        let left = origin.x;
        let right = origin.x + width;
        let mut exclusions = exclusions
            .iter()
            .filter_map(|span| {
                let start = px(span.start.0 / scale_factor).max(left);
                let end = px(span.end.0 / scale_factor).min(right);
                (start < end).then_some(start..end)
            })
            .collect::<SmallVec<[_; 4]>>();
        exclusions.sort_unstable_by(|a, b| a.start.0.total_cmp(&b.start.0));

        let mut start = left;
        for span in exclusions.into_iter().chain([right..right]) {
            if start < span.start {
                let bounds = Bounds::from_corners(
                    point(start, origin.y),
                    point(span.start, origin.y + thickness),
                );
                self.paint_quad(fill(bounds, color));
            }
            start = start.max(span.end);
        }
    }

    /// Lays `root` out in place of `node`, so its edges round where they would inside it.
    pub(super) fn stand_in(&mut self, root: LayoutId, node: LayoutId) {
        if let Some(layout_engine) = self.layout_engine.as_mut() {
            layout_engine.stand_in(root, node);
        }
    }

    /// [`Self::stand_in`] for a node an earlier frame laid out.
    pub(super) fn stand_in_place(&mut self, root: LayoutId, place: &crate::taffy::Place) {
        if let Some(layout_engine) = self.layout_engine.as_mut() {
            layout_engine.stand_in_place(root, place);
        }
    }

    /// Tells layout whether an animation moves what it lays out for this frame, and for how long
    /// the frame before it was shown.
    pub(super) fn begin_motion(&mut self, cx: &App) {
        let resized =
            self.snapping.drawn_viewport.replace(self.viewport_size) != Some(self.viewport_size);
        let motion = self.snapping.animation_requested.replace(false) && !resized;
        let now = cx.background_executor().now();
        let elapsed = self
            .snapping
            .drawn_at
            .replace(now)
            .map_or(Duration::ZERO, |at| now.saturating_duration_since(at));
        if let Some(layout_engine) = self.layout_engine.as_mut() {
            layout_engine.set_motion(motion, elapsed);
        }
    }

    /// Whatever an animation left off the grid draws again until it lands on the grid, so it
    /// settles right after rather than whenever the window next draws. Those frames are not
    /// motion, so what they move as it lands does not glide again. The observers of
    /// the views are not notified, since nothing in the views changed.
    pub(super) fn settle_motion(&mut self) {
        let unsettled: Vec<EntityId> = self.snapping.unsettled_views.drain().collect();
        for view in unsettled {
            self.on_next_frame(move |window, _| window.draw_again(view));
        }
        if mem::take(&mut self.snapping.unsettled_window) {
            self.on_next_frame(|window, _| window.refresh());
        }
    }

    /// Draws `view` again on the next frame without notifying its observers. It counts as nothing
    /// the view was asked for, so [`Self::only_scrolled`] still answers for it as if it were not
    /// called.
    pub(super) fn draw_again(&mut self, view: EntityId) {
        self.invalidator.insert_view(view);
        self.dirty_window();
    }

    pub(super) fn note_animation_frame(&self) {
        self.snapping.animation_requested.set(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TestAppContext, div};

    #[crate::test]
    fn unsnapped_subtree_keeps_fractional_layout(cx: &mut TestAppContext) {
        let mut window = cx.add_empty_window();
        let element = |snap: Option<bool>| {
            let row = div().debug_selector(|| "row".into()).flex();
            let grown = div()
                .debug_selector(|| "grown".into())
                .w(px(40.2))
                .h(px(10.0));
            let (row, grown) = match snap {
                Some(snap) => (row.pixel_snap(snap), grown.pixel_snap(snap)),
                None => (row, grown),
            };
            row.child(grown).child(
                div()
                    .debug_selector(|| "after".into())
                    .w(px(20.0))
                    .h(px(10.0)),
            )
        };
        let bounds = |window: &mut crate::VisualTestContext, snap| {
            window.draw(
                point(px(10.2), px(20.0)),
                size(px(400.0), px(300.0)),
                move |_, _| element(snap),
            );
            window.update(|window, _| {
                let bounds = &window.rendered_frame.debug_bounds;
                (bounds["row"], bounds["grown"], bounds["after"])
            })
        };

        let (row, grown, after) = bounds(&mut window, None);
        assert_eq!(row.origin.x, px(10.0));
        assert_eq!(grown.size.width, px(40.0));
        assert_eq!(after.origin.x, px(50.0));

        let (row, grown, after) = bounds(&mut window, Some(false));
        assert_eq!(row.origin.x, px(10.0));
        assert!((grown.size.width - px(40.2)).abs() < px(0.001));
        assert!((after.origin.x - px(50.2)).abs() < px(0.001));
        assert_eq!(after.size.width, px(20.0));
    }

    #[crate::test]
    fn unsnapped_box_of_fractional_width_keeps_its_pinned_edge(cx: &mut TestAppContext) {
        /// Lays a box `width` device pixels wide off the grid at the end of a row centred half a
        /// device pixel in, so the row's own place has a fraction to round, and returns the
        /// bounds of the row, the box and the label in it, and the scale factor.
        fn draw(
            cx: &mut TestAppContext,
            width: f32,
        ) -> (Bounds<Pixels>, Bounds<Pixels>, Bounds<Pixels>, f32) {
            let mut window = cx.add_empty_window();
            window.draw(
                point(px(10.2), px(20.0)),
                size(px(400.0), px(300.0)),
                |window, _| {
                    let scale = window.scale_factor();
                    div()
                        .flex()
                        .justify_center()
                        .w(px(200.0) + px(1.0 / scale))
                        .child(
                            div()
                                .debug_selector(|| "row".into())
                                .flex()
                                .justify_end()
                                .w(px(200.0))
                                .child(
                                    div()
                                        .debug_selector(|| "grown".into())
                                        .pixel_snap(false)
                                        .flex()
                                        .items_center()
                                        .w(px(width / scale))
                                        .h(px(11.25))
                                        .child(
                                            div()
                                                .debug_selector(|| "label".into())
                                                .pixel_snap(true)
                                                .pixel_snap_x(false)
                                                .w(px(10.0))
                                                .h(px(4.0)),
                                        ),
                                ),
                        )
                },
            );
            window.update(|window, _| {
                let bounds = &window.rendered_frame.debug_bounds;
                (
                    bounds["row"],
                    bounds["grown"],
                    bounds["label"],
                    window.scale_factor(),
                )
            })
        }

        let (row, grown, label, scale) = draw(cx, 80.4);
        let whole = |at: Pixels| {
            let device = at.0 * scale;
            (device - device.round()).abs() < 0.001
        };
        // the box pinned to the row's end ends where the row does, on a pixel, and its start glides
        assert!(whole(row.right()));
        assert!((grown.right() - row.right()).abs() < px(0.001));
        assert!((grown.size.width.0 * scale - 80.4).abs() < 0.001);
        assert!(!whole(grown.origin.x));
        // the label follows the box across by fractions but rounds its centred place up and down
        assert!((label.origin.x - grown.origin.x).abs() < px(0.001));
        assert!(whole(label.origin.y));

        // a width a hair short of whole still ends with the row, where its own start would round
        // the other way from the row's end
        let (row, grown, _, _) = draw(cx, 79.9992);
        assert!((grown.right() - row.right()).abs() < px(0.001));
    }
}
