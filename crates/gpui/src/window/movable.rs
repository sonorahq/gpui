//! Cached views that replay what they drew last at another place.
//!
//! What a movable view draws is recorded clipped only to the masks inside it. The mask around the
//! view is laid over the recording wherever the view stands, so a row scrolled further into view
//! shows the part its clip held back without rendering again.

use super::{
    frame_records::{FrameRecordId, FrameRecords},
    *,
};
use crate::{Primitive, scene::shift::Shift};

/// When the last event of the scroll under way arrived, which the moved views under the pointer
/// wait for the end of.
#[derive(Default)]
pub(super) struct ScrollUnderWay(Option<Instant>);

impl ScrollUnderWay {
    /// Notes a scroll event at `now` and answers whether it is the first of its scroll.
    fn note(&mut self, now: Instant) -> bool {
        self.0.replace(now).is_none()
    }

    /// How long the scroll still has to rest at `now` before it is over.
    fn left(&self, now: Instant) -> Duration {
        self.0.map_or(Duration::ZERO, |at| {
            SCROLL_REST.saturating_sub(now.saturating_duration_since(at))
        })
    }

    fn is_open(&self) -> bool {
        self.0.is_some()
    }
}

/// Where a record inside a movable view stands.
pub(super) struct Placed {
    /// The movable view that owns the record, with where it stands, or `None` for a cached view
    /// nested in one.
    view: Option<(EntityId, Bounds<Pixels>)>,
    /// The mask around the movable view inside the movable view around it, if any.
    mask: ContentMask<Pixels>,
    /// The mask laid over the record where it stands.
    clip: ContentMask<Pixels>,
    shift: Shift,
    carried: Option<Carried>,
}

/// What a move has to know of what a record drew, worked out by the first move.
struct Carried {
    /// Whether the record holds something no move can carry. What the platform draws or types
    /// into, and what floats outside the view, is placed as it is recorded.
    fixed: bool,
    /// How far right and down, in device pixels where the record was drawn, it holds a filtered
    /// layer, which is drawn on past an edge of the window it reaches.
    reach: [f32; 2],
    /// Where along each axis the solid quads in it end, which are drawn on past an edge of the
    /// window only while they end at it. See [`Window::strips_past_edges`].
    ends: SmallVec<[(usize, f32); 2]>,
}

impl Carried {
    /// Notes a filtered layer drawn at `bounds`, which goes on past any edge it reaches when it is
    /// at least as large as the overscan there.
    fn note_layer(&mut self, bounds: Bounds<ScaledPixels>, overscan: [f32; 2]) {
        for (axis, end, size) in ends(bounds) {
            if size >= overscan[axis] {
                self.reach[axis] = self.reach[axis].max(end);
            }
        }
    }

    /// Notes a solid quad drawn at `bounds`, which goes on past an edge it ends at when it is at
    /// least as large as the overscan there.
    fn note_quad(&mut self, bounds: Bounds<ScaledPixels>, overscan: [f32; 2]) {
        for (axis, end, size) in ends(bounds) {
            if size >= overscan[axis] && !self.ends.contains(&(axis, end)) {
                self.ends.push((axis, end));
            }
        }
    }
}

/// Where `bounds` ends along each axis and how large it is there, by the index of the axis.
fn ends(bounds: Bounds<ScaledPixels>) -> [(usize, f32, f32); 2] {
    [
        (0, bounds.right().0, bounds.size.width.0),
        (1, bounds.bottom().0, bounds.size.height.0),
    ]
}

/// The right and bottom edges of the window, and how far the frame is drawn past them.
#[derive(Clone, Copy)]
struct WindowEdges {
    ends: [f32; 2],
    overscan: [f32; 2],
}

impl WindowEdges {
    /// Whether what a record holds goes past the same edges carried by `to` as by `from`.
    fn look_alike(
        &self,
        carried: &Carried,
        from: Point<ScaledPixels>,
        to: Point<ScaledPixels>,
    ) -> bool {
        let moves = [(from.x.0, to.x.0), (from.y.0, to.y.0)];
        let still = |axis: usize| moves[axis].0 == moves[axis].1 || self.overscan[axis] == 0.;
        let layers = moves.into_iter().enumerate().all(|(axis, (from, to))| {
            still(axis) || carried.reach[axis] + from.max(to) < self.ends[axis] - 0.5
        });
        layers
            && carried.ends.iter().all(|&(axis, end)| {
                let (from, to) = moves[axis];
                let at_edge = |moved: f32| (end + moved - self.ends[axis]).abs() <= 0.5;
                still(axis) || !(at_edge(from) || at_edge(to))
            })
    }
}

/// How long no scroll event may arrive before a scroll counts as at rest.
const SCROLL_REST: Duration = Duration::from_millis(100);

/// The mask a movable view draws under, which cuts nothing.
const UNCLIPPED: ContentMask<Pixels> = ContentMask {
    bounds: Bounds {
        origin: point(px(-1_000_000.), px(-1_000_000.)),
        size: size(px(2_000_000.), px(2_000_000.)),
    },
};

impl FrameRecords {
    fn subtree(&self, id: FrameRecordId, visit: &mut impl FnMut(FrameRecordId)) {
        visit(id);
        if let Some(record) = self.records.get(id) {
            for child in &record.prepaint_children {
                self.subtree(child.record, visit);
            }
        }
    }

    /// Whether a move by `offset` can carry what the record drew.
    fn can_move(
        &mut self,
        id: FrameRecordId,
        offset: Point<ScaledPixels>,
        edges: WindowEdges,
    ) -> bool {
        let mut records = SmallVec::<[FrameRecordId; 8]>::new();
        self.subtree(id, &mut |id| records.push(id));
        records.into_iter().all(|id| {
            let from = self
                .shift(id)
                .map_or(Point::default(), |shift| shift.device);
            let movable = |carried: &Carried| {
                !carried.fixed && edges.look_alike(carried, from, from + offset)
            };
            if let Some(carried) = self
                .placed
                .get(id)
                .and_then(|placed| placed.carried.as_ref())
            {
                return movable(carried);
            }
            let carried = self.carried(id, edges.overscan);
            let movable = movable(&carried);
            if let Some(placed) = self.placed.get_mut(id) {
                placed.carried = Some(carried);
            }
            movable
        })
    }

    fn carried(&self, id: FrameRecordId, overscan: [f32; 2]) -> Carried {
        let mut carried = Carried {
            fixed: self.tooltip_requests.contains_key(id)
                || self.deferred_draws.contains_key(id)
                || self.input_handlers.contains_key(id)
                || self.native_view_hitboxes.contains_key(id),
            reach: [f32::MIN; 2],
            ends: SmallVec::new(),
        };
        let Some(record) = self.records.get(id) else {
            return Carried {
                fixed: true,
                ..carried
            };
        };
        for operation in record.painted_operations.iter() {
            match operation {
                PaintOperation::Primitive(primitive) => {
                    carried.fixed |= primitive.is_fixed();
                    if let Primitive::Quad(quad) = primitive
                        && quad.background.as_solid().is_some()
                    {
                        carried.note_quad(quad.bounds, overscan);
                    }
                }
                PaintOperation::StartFilter(filter) => {
                    carried.note_layer(filter.source_bounds, overscan);
                }
                _ => {}
            }
        }
        carried
    }

    /// Whether the pointer lies in the same hitboxes of the record once it moves by `offset`
    /// under `clip` in a window showing `visible`, so nothing in it hovers differently.
    fn hovers_alike(
        &self,
        id: FrameRecordId,
        offset: Point<Pixels>,
        clip: &ContentMask<Pixels>,
        visible: Bounds<Pixels>,
        pointer: Point<Pixels>,
    ) -> bool {
        let Some(record) = self.records.get(id) else {
            return false;
        };
        let alike = record.hitboxes.iter().all(|hitbox| {
            let was = hitbox.visible_bounds().contains(&pointer);
            let (bounds, mask) = hitbox.moved(offset, clip, visible);
            was == bounds.intersect(&mask.bounds).contains(&pointer)
        });
        alike
            && record.prepaint_children.iter().all(|child| {
                let clip = self.child_clip(child.record, offset, clip);
                self.hovers_alike(child.record, offset, &clip, visible, pointer)
            })
    }

    /// The mask over a record nested in one that moves by `offset` under `clip`.
    fn child_clip(
        &self,
        id: FrameRecordId,
        offset: Point<Pixels>,
        clip: &ContentMask<Pixels>,
    ) -> ContentMask<Pixels> {
        match self.placed.get(id) {
            Some(placed) if placed.view.is_some() => {
                moved_mask(placed.mask, offset).intersect(clip)
            }
            _ => *clip,
        }
    }

    /// Moves the record and everything nested in it by `offset` and lays `clip` over it. Pushes
    /// the mask each record stands under now to `clips`, for its device mask to follow.
    fn move_record(
        &mut self,
        id: FrameRecordId,
        offset: Point<Pixels>,
        device_offset: Point<ScaledPixels>,
        clip: ContentMask<Pixels>,
        visible: Bounds<Pixels>,
        clips: &mut SmallVec<[(FrameRecordId, ContentMask<Pixels>); 4]>,
    ) {
        let Some(record) = self.records.get_mut(id) else {
            return;
        };
        for hitbox in &mut record.hitboxes {
            let (bounds, content_mask) = hitbox.moved(offset, &clip, visible);
            hitbox.own_mask = moved_mask(hitbox.own_mask, offset);
            hitbox.bounds = bounds;
            hitbox.content_mask = content_mask;
        }
        let children: SmallVec<[FrameRecordId; 4]> = record
            .prepaint_children
            .iter()
            .map(|child| child.record)
            .collect();
        for child in children {
            let clip = self.child_clip(child, offset, &clip);
            self.move_record(child, offset, device_offset, clip, visible, clips);
        }
        if let Some(placed) = self.placed.get_mut(id) {
            if let Some((_, bounds)) = &mut placed.view {
                bounds.origin += offset;
            }
            placed.mask = moved_mask(placed.mask, offset);
            placed.clip = clip;
            placed.shift.logical += offset;
            placed.shift.device += device_offset;
            clips.push((id, clip));
        }
        #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
        if let Some(entries) = self.debug_bounds.get_mut(id) {
            for (_, bounds) in entries {
                bounds.origin += offset;
            }
        }
    }

    /// The shift a record inside a movable view is painted into the scene with.
    pub(super) fn shift(&self, id: FrameRecordId) -> Option<&Shift> {
        self.placed.get(id).map(|placed| &placed.shift)
    }

    pub(super) fn is_moved(&self, id: FrameRecordId) -> bool {
        self.shift(id)
            .is_some_and(|shift| shift.logical != Point::default())
    }

    fn place(&mut self, id: FrameRecordId, placed: Placed) {
        self.placed.insert(id, placed);
    }

    /// The movable views standing somewhere other than where they rendered that `pointer` is
    /// over.
    pub(super) fn moved_views_at(&self, pointer: Point<Pixels>) -> SmallVec<[EntityId; 2]> {
        let moved = self.placed.values().filter_map(|placed| {
            let (view, bounds) = placed.view?;
            let shows = bounds.intersect(&placed.clip.bounds).contains(&pointer);
            (shows && placed.shift.logical != Point::default()).then_some(view)
        });
        moved.collect()
    }
}

fn moved_mask(mask: ContentMask<Pixels>, offset: Point<Pixels>) -> ContentMask<Pixels> {
    ContentMask {
        bounds: Bounds::new(mask.bounds.origin + offset, mask.bounds.size),
    }
}

impl Hitbox {
    /// Where the hitbox answers the pointer: its bounds within its mask.
    pub(crate) fn visible_bounds(&self) -> Bounds<Pixels> {
        self.bounds.intersect(&self.content_mask.bounds)
    }

    fn moved(
        &self,
        offset: Point<Pixels>,
        clip: &ContentMask<Pixels>,
        visible: Bounds<Pixels>,
    ) -> (Bounds<Pixels>, ContentMask<Pixels>) {
        let mask = moved_mask(self.own_mask, offset).intersect(clip);
        (
            Bounds::new(self.bounds.origin + offset, self.bounds.size),
            ContentMask {
                bounds: mask.bounds.intersect(&visible),
            },
        )
    }
}

/// How a view that is about to replay got to where it stands now, see [`Window::movement`].
#[derive(Clone, Copy)]
pub(super) struct Movement {
    logical: Point<Pixels>,
    device: Point<ScaledPixels>,
}

impl Movement {
    /// Staying in place, where only the mask around the view may differ.
    pub(super) const NONE: Self = Self {
        logical: Point::new(Pixels::ZERO, Pixels::ZERO),
        device: Point::new(ScaledPixels(0.), ScaledPixels(0.)),
    };
}

impl Window {
    /// Draws a movable view, or a cached view inside one, whose record is the current one or
    /// becomes `record` for its paint. The mask around it stops clipping what it draws.
    pub(super) fn with_movable<R>(
        &mut self,
        movable: bool,
        record: Option<(EntityId, Bounds<Pixels>)>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        if !movable {
            if record.is_some()
                && let Some(clip) = self.movable_clip
            {
                self.place_current_record(None, UNCLIPPED, clip);
            }
            return f(self);
        }
        let mask = self.content_mask();
        let clip = self.clip_around(mask);
        if record.is_some() {
            self.place_current_record(record, mask, clip);
        }
        let was = self.movable_clip.replace(clip);
        self.content_mask_stack.push(UNCLIPPED);
        let result = f(self);
        self.content_mask_stack.pop();
        self.movable_clip = was;
        result
    }

    /// `mask` as it cuts what stands inside the movable view being drawn, if any.
    pub(super) fn clip_around(&self, mask: ContentMask<Pixels>) -> ContentMask<Pixels> {
        self.movable_clip.map_or(mask, |clip| mask.intersect(&clip))
    }

    fn place_current_record(
        &mut self,
        view: Option<(EntityId, Bounds<Pixels>)>,
        mask: ContentMask<Pixels>,
        clip: ContentMask<Pixels>,
    ) {
        let shift = Shift {
            logical: Point::default(),
            device: Point::default(),
            clip: self.cover_bounds(clip.bounds),
        };
        let id = self.rendered_frame.records.current_id();
        self.rendered_frame.records.place(
            id,
            Placed {
                view,
                mask,
                clip,
                shift,
                carried: None,
            },
        );
    }

    /// How `record` gets from where it stands to `to`, when replaying it there looks as
    /// rendering it there would: it moved a whole number of device pixels, holds nothing a move
    /// cannot carry, and nothing in it comes under the pointer or leaves it.
    pub(super) fn movement(
        &mut self,
        record: FrameRecordId,
        to: Point<Pixels>,
    ) -> Option<Movement> {
        let placed = self.rendered_frame.records.placed.get(record)?;
        let from = placed.view?.1.origin;
        let rendered = from - placed.shift.logical;
        let shifted = placed.shift.device;
        let clip = self.clip_around(self.content_mask());
        let logical = to - from;
        // Measured from where it rendered, or steps too short to paint would add up unseen.
        let device = to.scale(self.scale_factor) - rendered.scale(self.scale_factor);
        let whole = device.map(|along| ScaledPixels(along.0.round()));
        let off = device - whole;
        let whole = whole - shifted;
        if off.x.0.abs() > 1e-2 || off.y.0.abs() > 1e-2 {
            return None;
        }
        let (pointer, visible) = (self.mouse_position, self.visible_bounds());
        let overscan = self.backdrops.overscan();
        let edges = WindowEdges {
            ends: [self.viewport_size.width, self.viewport_size.height]
                .map(|end| (end.0 * self.scale_factor).round()),
            overscan: [overscan.width.0 as f32, overscan.height.0 as f32],
        };
        let records = &mut self.rendered_frame.records;
        if logical != Point::default() && !records.can_move(record, whole, edges) {
            return None;
        }
        records
            .hovers_alike(record, logical, &clip, visible, pointer)
            .then_some(Movement {
                logical,
                device: whole,
            })
    }

    /// Whether the pointer lies in the same hitboxes of `record` under the mask that is around it
    /// now, when it stays where it is.
    pub(super) fn hovers_alike_in_place(&self, record: FrameRecordId) -> bool {
        let clip = self.clip_around(self.content_mask());
        self.rendered_frame.records.hovers_alike(
            record,
            Point::default(),
            &clip,
            self.visible_bounds(),
            self.mouse_position,
        )
    }

    /// The part of the window that answers the pointer, without the overscan past its edges.
    pub(super) fn visible_bounds(&self) -> Bounds<Pixels> {
        Bounds::new(Point::default(), self.viewport_size)
    }

    /// Stands `record` where `movement` takes it, under the mask around it there.
    pub(super) fn apply_movement(&mut self, record: FrameRecordId, movement: Movement) {
        let mask = self.content_mask();
        let clip = self.clip_around(mask);
        let visible = self.visible_bounds();
        let records = &mut self.rendered_frame.records;
        if movement.logical == Point::default()
            && records
                .placed
                .get(record)
                .is_none_or(|placed| placed.clip == clip)
        {
            return;
        }
        let mut clips = SmallVec::new();
        records.move_record(
            record,
            movement.logical,
            movement.device,
            clip,
            visible,
            &mut clips,
        );
        if let Some(placed) = records.placed.get_mut(record) {
            placed.mask = mask;
        }
        for (id, clip) in clips {
            let device = self.cover_bounds(clip.bounds);
            if let Some(placed) = self.rendered_frame.records.placed.get_mut(id) {
                placed.shift.clip = device;
            }
        }
    }

    /// Has the movable views under the pointer render again once it reaches them where they were
    /// moved to, so the listeners after this event measure against where they stand.
    pub(super) fn notify_moved_views(&mut self, cx: &mut App) {
        let views = self
            .rendered_frame
            .records
            .moved_views_at(self.mouse_position);
        for view in views {
            cx.notify(view);
        }
    }

    /// [`Self::notify_moved_views`] once the scroll under way has rested for [`SCROLL_REST`]. The
    /// frame a scroll event asks for moves the views on again, so rendering them for each event
    /// would only be undone.
    pub(super) fn notify_moved_views_at_rest(&mut self, cx: &mut App) {
        if !self.scroll_under_way.note(cx.background_executor().now()) {
            return;
        }
        let handle = self.handle;
        cx.spawn(async move |cx| {
            let mut wait = SCROLL_REST;
            while !wait.is_zero() {
                cx.background_executor().timer(wait).await;
                let Ok(left) = handle.update(cx, |_, window, cx| {
                    let now = cx.background_executor().now();
                    let left = window.scroll_under_way.left(now);
                    if left.is_zero() {
                        window.scroll_under_way = ScrollUnderWay::default();
                        window.notify_moved_views(cx);
                    }
                    left
                }) else {
                    return;
                };
                wait = left;
            }
        })
        .detach();
    }

    /// Renders the moved views under the pointer that still wait for a scroll to rest, so a press
    /// or a release in the middle of one reaches listeners that know where they stand.
    pub(super) fn settle_moved_views(&mut self, cx: &mut App) {
        if !self.scroll_under_way.is_open() {
            return;
        }
        self.notify_moved_views(cx);
        if self.invalidator.is_dirty() {
            self.draw(cx).clear(cx);
        }
    }

    /// The bounds of `hitbox` where it stands now. They differ from its own once a movable view
    /// replays at another place than it rendered at.
    pub fn hitbox_bounds(&self, hitbox: &Hitbox) -> Bounds<Pixels> {
        self.drawn_hitbox_bounds(hitbox.id).unwrap_or(hitbox.bounds)
    }

    /// [`Self::hitbox_bounds`] cut to the mask over the hitbox.
    pub(crate) fn hitbox_visible_bounds(&self, hitbox: &Hitbox) -> Bounds<Pixels> {
        self.find_drawn_hitbox(hitbox.id, Hitbox::visible_bounds)
            .unwrap_or_else(|| hitbox.visible_bounds())
    }

    /// The bounds of the hitbox `id` in the frame drawn last or being drawn, if it holds one.
    pub(crate) fn drawn_hitbox_bounds(&self, id: HitboxId) -> Option<Bounds<Pixels>> {
        self.find_drawn_hitbox(id, |hitbox| hitbox.bounds)
    }

    fn find_drawn_hitbox<R>(&self, id: HitboxId, read: impl Fn(&Hitbox) -> R) -> Option<R> {
        let mut found = None;
        self.rendered_frame.records.hitboxes_rev(|hitbox| {
            if hitbox.id != id {
                return ControlFlow::Continue(());
            }
            found = Some(read(hitbox));
            ControlFlow::Break(())
        });
        found
    }
}
