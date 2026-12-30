//! Buffers that outlive what filled them, shared between holders of very different sizes.

use std::time::{Duration, Instant};

/// How many values the smallest class holds. Every next class holds twice as many.
const SMALLEST: usize = 4;

/// How long a buffer may lie unused before it is freed. A page that once drew much more than the
/// others would otherwise hold its peak for the life of the window.
const KEEP_UNUSED: Duration = Duration::from_secs(2);

struct Class<T> {
    spares: Vec<Vec<T>>,
    /// The fewest spares that lay here since the last trim, which nobody needed in that time.
    unused: usize,
}

/// Empty buffers kept by capacity, so that a holder grows into one of the size it needs.
/// Buffers left inside a recycled holder would all grow to the largest size any holder reached,
/// since holders come back in no particular order.
pub(crate) struct Spares<T> {
    classes: Vec<Class<T>>,
    trimmed: Instant,
}

impl<T> Default for Spares<T> {
    fn default() -> Self {
        Self {
            classes: Vec::new(),
            trimmed: Instant::now(),
        }
    }
}

impl<T> Spares<T> {
    /// Appends `value` to `buffer`, which moves into a larger spare once it is full.
    #[inline]
    pub(crate) fn push(&mut self, buffer: &mut Vec<T>, value: T) {
        if buffer.len() == buffer.capacity() {
            self.grow(buffer);
        }
        buffer.push(value);
    }

    #[cold]
    fn grow(&mut self, buffer: &mut Vec<T>) {
        let index = Self::class_of(buffer.capacity()).map_or(0, |index| index + 1);
        let mut larger = self.take(index);
        larger.append(buffer);
        self.give(std::mem::replace(buffer, larger));
    }

    /// An empty buffer with room for `len` values, for a holder that knows how many it will get.
    /// It spares the holder the copies of growing into one.
    pub(crate) fn sized(&mut self, len: usize) -> Vec<T> {
        match len {
            0 => Vec::new(),
            _ => self.take(len.div_ceil(SMALLEST).next_power_of_two().ilog2() as usize),
        }
    }

    fn take(&mut self, index: usize) -> Vec<T> {
        let spare = self.classes.get_mut(index).and_then(|class| {
            let spare = class.spares.pop();
            class.unused = class.unused.min(class.spares.len());
            spare
        });
        spare.unwrap_or_else(|| Vec::with_capacity(SMALLEST << index))
    }

    /// Takes the storage of a `buffer` that is no longer needed and drops what it holds.
    pub(crate) fn give(&mut self, mut buffer: Vec<T>) {
        buffer.clear();
        let Some(index) = Self::class_of(buffer.capacity()) else {
            return;
        };
        while self.classes.len() <= index {
            self.classes.push(Class {
                spares: Vec::new(),
                unused: 0,
            });
        }
        self.classes[index].spares.push(buffer);
    }

    /// Frees the buffers nobody needed lately. Call it once a frame.
    pub(crate) fn trim(&mut self) {
        if self.trimmed.elapsed() < KEEP_UNUSED {
            return;
        }
        self.trimmed = Instant::now();
        for class in &mut self.classes {
            class.spares.truncate(class.spares.len() - class.unused);
            class.unused = class.spares.len();
        }
    }

    /// Frees every spare buffer, for when no frame is about to take one.
    pub(crate) fn clear(&mut self) {
        self.classes = Vec::new();
    }

    /// The largest class a buffer of `capacity` can serve, or `None` for one too small for any.
    fn class_of(capacity: usize) -> Option<usize> {
        (capacity / SMALLEST)
            .checked_ilog2()
            .map(|index| index as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held<T>(spares: &Spares<T>) -> Vec<usize> {
        let mut held: Vec<_> = spares
            .classes
            .iter()
            .flat_map(|class| class.spares.iter().map(Vec::capacity))
            .collect();
        held.sort_unstable();
        held
    }

    fn fill(spares: &mut Spares<usize>, len: usize) -> Vec<usize> {
        let mut buffer = Vec::new();
        for value in 0..len {
            spares.push(&mut buffer, value);
        }
        buffer
    }

    #[test]
    fn a_small_holder_leaves_large_buffers_alone() {
        let mut spares = Spares::default();
        let large = fill(&mut spares, 100);
        assert_eq!(large, (0..100).collect::<Vec<_>>());
        assert_eq!(large.capacity(), 128);
        spares.give(large);
        assert_eq!(held(&spares), [4, 8, 16, 32, 64, 128]);

        let small = fill(&mut spares, 6);
        assert_eq!(small, (0..6).collect::<Vec<_>>());
        assert_eq!(small.capacity(), 8);
        let large = fill(&mut spares, 100);
        assert_eq!(large.capacity(), 128);
        spares.give(large);

        for (len, capacity) in [(0, 0), (1, 4), (4, 4), (5, 8), (100, 128)] {
            assert_eq!(spares.sized(len).capacity(), capacity);
        }
    }

    #[test]
    fn only_buffers_unused_for_a_whole_period_are_freed() {
        let mut spares = Spares::default();
        let first = fill(&mut spares, 4);
        let second = fill(&mut spares, 4);
        spares.give(first);
        spares.give(second);

        // The period in which both came back ends, so both stay.
        spares.trimmed -= KEEP_UNUSED;
        spares.trim();
        assert_eq!(held(&spares), [4, 4]);

        // A period in which one was enough frees the other.
        let used = fill(&mut spares, 4);
        spares.give(used);
        spares.trimmed -= KEEP_UNUSED;
        spares.trim();
        assert_eq!(held(&spares), [4]);
    }
}
