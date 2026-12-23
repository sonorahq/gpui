//! What the debug overlay learns about the views a frame renders and replays.

use super::*;

impl WindowInvalidator {
    pub(super) fn phase(&self) -> DrawPhase {
        self.inner.borrow().draw_phase
    }
}

impl Window {
    /// Counts a view rendered this frame, cached or not.
    #[inline]
    pub(super) fn note_rendered_view(&mut self) {
        #[cfg(feature = "profiler")]
        if self.invalidator.phase() == DrawPhase::Prepaint {
            self.debug_frame_overlay.note_rendered_view();
        }
    }

    /// Counts a cached view the frame replayed or rendered.
    #[inline]
    pub(super) fn note_view_cache(&mut self, _reused: bool) {
        #[cfg(feature = "profiler")]
        self.debug_frame_overlay.note_view(_reused);
    }

    /// Marks where a view a notify reached renders.
    #[inline]
    pub(super) fn note_notified(&mut self, _view: EntityId, _bounds: Bounds<Pixels>) {
        #[cfg(feature = "profiler")]
        if self.debug_frame_overlay.was_notified(_view) {
            self.debug_frame_overlay.note_repaint(_view, _bounds);
        }
    }

    /// Marks where a cached view renders again.
    #[inline]
    pub(super) fn note_repaint(&mut self, _view: EntityId, _bounds: Bounds<Pixels>) {
        #[cfg(feature = "profiler")]
        self.debug_frame_overlay.note_repaint(_view, _bounds);
    }

    pub(super) fn begin_frame_work(&mut self) {
        #[cfg(feature = "profiler")]
        {
            self.debug_frame_overlay.begin_frame();
            let dirty = self.dirty_views.len() as u32;
            let refreshing = self.refreshing;
            self.debug_frame_overlay.note_start(dirty, refreshing);
        }
    }
}

#[cfg(feature = "profiler")]
impl Window {
    /// Whether views flash where they repaint.
    pub fn show_repaints(&self) -> bool {
        self.debug_frame_overlay.show_repaints()
    }

    /// Flashes each view where it repaints, or stops doing so.
    pub fn set_show_repaints(&mut self, show: bool) {
        self.debug_frame_overlay.set_show_repaints(show);
        self.refresh();
    }

    /// Turns [`Self::show_repaints`] on or off.
    pub fn toggle_repaints(&mut self) {
        self.set_show_repaints(!self.show_repaints());
    }

    pub(super) fn end_frame_work(&mut self, phases: &profiler::DrawPhases) {
        self.debug_frame_overlay
            .note_phases(phases.request_layout, phases.prepaint, phases.paint);
        self.debug_frame_overlay.settle_frame();
        self.debug_frame_overlay.settle_notified();
    }

    /// Prints the views notified most, when `GPUI_LOG_NOTIFIES` asks for it, and draws once more
    /// while a repaint flash is on screen, since it lives in the scene and only clears on a later
    /// frame.
    pub(super) fn report_frame_work(&mut self, cx: &App) {
        if let Some(tally) = self.debug_frame_overlay.take_tally() {
            let named = tally
                .iter()
                .take(12)
                .map(|(id, count)| {
                    let name = cx.entities.name(*id);
                    let name = name.rsplit("::").next().unwrap_or(name);
                    format!("{name} {count}")
                })
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!("notifies/s: {named}");
        }
        if self.debug_frame_overlay.wants_frame() {
            self.dirty_window();
        }
    }

    /// Records a present just handed to the platform, or leaves it pending when the backend holds
    /// the frame and tells its time later.
    pub(super) fn record_present(&mut self, present_start: Instant) {
        let scene_animating = self.scene_animation_interval.get().is_some();
        let next_frame_scheduled =
            scene_animating || !self.next_frame_callbacks.borrow().is_empty();
        match self
            .platform_window
            .take_present_timing(Some(present_start))
        {
            Some((start, end)) => self.window_profiler.record_present(
                start,
                end,
                self.active.get(),
                next_frame_scheduled,
                scene_animating,
            ),
            None => {
                self.pending_present = Some(
                    self.window_profiler
                        .take_pending_present(next_frame_scheduled, scene_animating),
                );
            }
        }
    }
}
