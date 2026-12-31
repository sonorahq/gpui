//! The ranges of draw orders filtered layers hold.

/// The layers opened and closed so far this frame, as ranges of orderings. Everything drawn
/// between a layer's start and its end belongs to it, so nothing painted outside it may take an
/// ordering in its range.
#[derive(Debug, Default)]
pub(super) struct LayerRanges {
    /// An ordering every insert has to stay above, raised while a layer is open.
    floor: u32,
    /// Each open layer, innermost last.
    open: Vec<Open>,
    /// The orderings closed layers hold, inclusive, sorted, with nested ones folded into the
    /// layer around them and back-to-back ones joined. An insert that lands in one is lifted
    /// past it.
    reserved: Vec<(u32, u32)>,
}

/// A layer that is open: the ordering it starts at and the floor it raised.
#[derive(Clone, Copy, Debug)]
struct Open {
    start: u32,
    floor: u32,
}

impl LayerRanges {
    pub(super) fn clear(&mut self) {
        self.floor = 0;
        self.open.clear();
        self.reserved.clear();
    }

    pub(super) fn floor(&self) -> u32 {
        self.floor
    }

    /// The highest ordering a layer holds or stands on.
    pub(super) fn highest(&self) -> u32 {
        self.floor
            .max(self.reserved.last().map_or(0, |(_, end)| *end))
    }

    /// Opens a layer above `highest` and returns the ordering it starts at.
    pub(super) fn open(&mut self, highest: u32) -> u32 {
        let start = highest + 1;
        self.open.push(Open {
            start,
            floor: self.floor,
        });
        self.floor = start;
        start
    }

    /// Closes the innermost layer above `highest` and returns the ordering it ends at.
    pub(super) fn close(&mut self, highest: u32) -> u32 {
        let end = highest + 1;
        let Some(Open { start, floor }) = self.open.pop() else {
            return end;
        };
        self.floor = floor;
        // Ranges closed inside this one start after it, so they sit at the end, in order.
        let inner = self.reserved.partition_point(|(from, _)| *from < start);
        self.reserved.truncate(inner);
        // Layers closed back to back hold one run of orderings, so an insert is lifted past all
        // of them at once.
        match self.reserved.last_mut() {
            Some((_, last)) if *last + 1 == start => *last = end,
            _ => self.reserved.push((start, end)),
        }
        end
    }

    /// [`Self::lifted`] for the lowest of `depth` orderings in a row, none of which may land in a
    /// closed layer's range.
    pub(super) fn lifted_run(&self, ordering: u32, depth: u32) -> u32 {
        let mut lowest = self.lifted(ordering);
        for (start, end) in &self.reserved {
            if *start < lowest + depth && lowest <= *end {
                lowest = end + 1;
            }
        }
        lowest
    }

    /// Moves an ordering that landed in a closed layer's range just past it, since nothing
    /// outside a layer may be drawn among its contents.
    pub(super) fn lifted(&self, mut ordering: u32) -> u32 {
        loop {
            let after = self
                .reserved
                .partition_point(|(start, _)| *start <= ordering);
            match after.checked_sub(1).map(|index| self.reserved[index]) {
                Some((_, end)) if ordering <= end => ordering = end + 1,
                _ => return ordering,
            }
        }
    }
}
