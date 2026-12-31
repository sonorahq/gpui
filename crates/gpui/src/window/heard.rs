//! Which mouse events a record listens for, so an event passes over the records that do not.

use super::*;
use crate::{MouseDownEvent, MouseExitEvent, ScrollEvent, TouchDragEvent};

/// The kinds of mouse events some listeners hear, as a set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Heard(u8);

impl Heard {
    /// The set of the one kind of event `event` is. The rare kinds count as one.
    pub(crate) fn event(event: TypeId) -> Self {
        let common = [
            TypeId::of::<MouseMoveEvent>(),
            TypeId::of::<ScrollEvent>(),
            TypeId::of::<MouseDownEvent>(),
            TypeId::of::<MouseUpEvent>(),
            TypeId::of::<MouseExitEvent>(),
            TypeId::of::<TouchDragEvent>(),
        ];
        let kind = common.iter().position(|kind| *kind == event);
        Self(1 << kind.unwrap_or(common.len()))
    }

    pub(crate) fn add(&mut self, other: Self) {
        self.0 |= other.0;
    }

    pub(crate) fn any_of(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}
