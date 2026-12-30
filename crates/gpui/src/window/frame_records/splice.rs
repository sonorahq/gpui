//! Drawing one record again inside records the frame reuses, as an island does.

use super::{Child, FrameRecordId, FrameRecords};
use crate::scene::{PaintOperation, run::Kept};
use smallvec::SmallVec;
use std::mem;

/// The record that was being drawn before [`FrameRecords::enter`].
pub(in crate::window) struct Cursor {
    current: FrameRecordId,
    open: SmallVec<[FrameRecordId; 16]>,
}

impl FrameRecords {
    /// Whether `id` is nested in `outer`, however deep.
    pub(in crate::window) fn is_inside(&self, id: FrameRecordId, outer: FrameRecordId) -> bool {
        self.around(id).any(|record| record == outer)
    }

    /// The records `id` is nested in, innermost first.
    fn around(&self, id: FrameRecordId) -> impl Iterator<Item = FrameRecordId> + '_ {
        let above = |id: FrameRecordId| self.records.get(id)?.parent;
        std::iter::successors(above(id), move |&id| above(id))
    }

    pub(in crate::window) fn parent(&self, id: FrameRecordId) -> Option<FrameRecordId> {
        self.records.get(id)?.parent
    }

    /// Whether `id` can be drawn again on its own. A record that looks up a group around it
    /// cannot, since the groups around it are only known while they are drawn, and nothing can
    /// inside a transaction, which could not put the record back.
    pub(in crate::window) fn can_splice(&self, id: FrameRecordId) -> bool {
        self.tx_depth == 0
            && self
                .records
                .get(id)
                .is_some_and(|record| record.painted && !record.has_outer_groups)
    }

    pub(in crate::window) fn reads_outer_groups(&self, id: FrameRecordId) -> bool {
        self.records
            .get(id)
            .is_some_and(|record| record.has_outer_groups)
    }

    /// Goes on drawing into `id`, a record the frame reuses, as when it was drawn. Hand the
    /// result to [`Self::leave`].
    pub(in crate::window) fn enter(&mut self, id: FrameRecordId) -> Cursor {
        let mut open = self.around(id).collect::<SmallVec<_>>();
        open.reverse();
        Cursor {
            current: mem::replace(&mut self.current, id),
            open: mem::replace(&mut self.open, open),
        }
    }

    pub(in crate::window) fn leave(&mut self, cursor: Cursor) {
        self.current = cursor.current;
        self.open = cursor.open;
    }

    /// Puts the record just prepainted into the current one where `old` was, and frees `old` once
    /// the frame ends.
    pub(in crate::window) fn splice_prepaint(&mut self, old: FrameRecordId) {
        let children = &mut self.current().prepaint_children;
        Self::splice(children, old);
        self.spliced.push(old);
    }

    /// [`Self::splice_prepaint`] for a record just painted.
    pub(in crate::window) fn splice_paint(&mut self, old: FrameRecordId) {
        let record = self.current();
        Self::splice(&mut record.paint_children, old);
        let operations = &mut record.paint_operations;
        let new = operations.pop();
        let place = operations
            .iter_mut()
            .find(|operation| matches!(operation, PaintOperation::Child(id) if *id == old));
        if let (Some(place), Some(new)) = (place, new) {
            *place = new;
            record.kept = Kept::default();
        }
    }

    fn splice(children: &mut Vec<Child>, old: FrameRecordId) {
        let new = children.pop();
        let place = children.iter_mut().find(|child| child.record == old);
        if let (Some(place), Some(new)) = (place, new) {
            place.record = new.record;
        }
    }
}
