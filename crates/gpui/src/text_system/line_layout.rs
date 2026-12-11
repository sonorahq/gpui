use crate::{
    FontId, GlyphId, LetterSpacing, Pixels, PlatformTextSystem, Point, SharedString, Size, point,
    px,
};
use gpui_util::collections::{FxHashMap, FxHashSet};
use itertools::Itertools;
use smallvec::SmallVec;
use std::{
    borrow::Borrow,
    cell::RefCell,
    cmp,
    hash::{Hash, Hasher},
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use super::LineWrapper;

/// A laid out and styled line of text
#[derive(Default, Debug)]
pub struct LineLayout {
    /// The font size for this line
    pub font_size: Pixels,
    /// The width of the line
    pub width: Pixels,
    /// The ascent of the line
    pub ascent: Pixels,
    /// The descent of the line
    pub descent: Pixels,
    /// The shaped runs that make up this line
    pub runs: Vec<ShapedRun>,
    /// The length of the line in utf-8 bytes
    pub len: usize,
}

/// A run of text that has been shaped .
#[derive(Debug, Clone)]
pub struct ShapedRun {
    /// The font id for this run
    pub font_id: FontId,
    /// The glyphs that make up this run
    pub glyphs: ShapedGlyphs,
}

/// Glyphs in paint order, with the order of their source byte indices recorded.
#[derive(Clone, Debug, Default)]
pub struct ShapedGlyphs {
    glyphs: Vec<ShapedGlyph>,
    order: GlyphIndexOrder,
}

/// Order of source byte indices when visiting glyphs in paint order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum GlyphIndexOrder {
    /// The sequence is empty or all indices are equal.
    #[default]
    Constant,
    /// Indices never decrease, and at least one pair increases.
    Ascending,
    /// Indices never increase, and at least one pair decreases.
    Descending,
    /// Indices both increase and decrease.
    Unordered,
}

impl GlyphIndexOrder {
    fn between(first: usize, second: usize) -> Self {
        match first.cmp(&second) {
            cmp::Ordering::Less => Self::Ascending,
            cmp::Ordering::Equal => Self::Constant,
            cmp::Ordering::Greater => Self::Descending,
        }
    }

    fn combine(self, other: Self) -> Self {
        use GlyphIndexOrder::{Ascending, Constant, Descending, Unordered};
        match (self, other) {
            (Constant, order) | (order, Constant) => order,
            (Ascending, Ascending) => Ascending,
            (Descending, Descending) => Descending,
            (Ascending, Descending | Unordered)
            | (Descending, Ascending | Unordered)
            | (Unordered, Ascending | Descending | Unordered) => Unordered,
        }
    }
}

impl ShapedGlyphs {
    /// Reuse a glyph buffer, scanning its indices in paint order to classify their order.
    pub fn from_vec(glyphs: Vec<ShapedGlyph>) -> Self {
        let mut order = GlyphIndexOrder::Constant;
        for pair in glyphs.windows(2) {
            order = order.combine(GlyphIndexOrder::between(pair[0].index, pair[1].index));
            if order == GlyphIndexOrder::Unordered {
                break;
            }
        }
        Self { glyphs, order }
    }

    /// Create an empty sequence with room for at least `capacity` glyphs.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            glyphs: Vec::with_capacity(capacity),
            order: GlyphIndexOrder::Constant,
        }
    }

    /// Recover the glyph buffer for edits that may change its order.
    pub fn into_vec(self) -> Vec<ShapedGlyph> {
        self.glyphs
    }

    pub(crate) fn positions_mut(&mut self) -> impl Iterator<Item = &mut Point<Pixels>> {
        self.glyphs.iter_mut().map(|glyph| &mut glyph.position)
    }

    /// Each glyph's byte index with its position to move. The indices stay as they are, so the
    /// recorded index order still holds.
    pub(crate) fn indexed_positions_mut(
        &mut self,
    ) -> impl Iterator<Item = (usize, &mut Point<Pixels>)> {
        self.glyphs
            .iter_mut()
            .map(|glyph| (glyph.index, &mut glyph.position))
    }

    /// Append a glyph in paint order.
    pub fn push(&mut self, glyph: ShapedGlyph) {
        if let Some(last) = self.last() {
            self.order = self
                .order
                .combine(GlyphIndexOrder::between(last.index, glyph.index));
        }
        self.glyphs.push(glyph);
    }

    /// Move another sequence of glyphs onto the end of this one.
    pub fn append(&mut self, other: &mut Self) {
        if let (Some(last), Some(first)) = (self.last(), other.first()) {
            self.order = self
                .order
                .combine(GlyphIndexOrder::between(last.index, first.index));
        }
        self.order = self.order.combine(std::mem::take(&mut other.order));
        self.glyphs.append(&mut other.glyphs);
    }

    /// Move a segment's glyphs into the coordinate space of its containing line.
    pub fn translate(&mut self, text_offset: usize, x_offset: Pixels) {
        for glyph in &mut self.glyphs {
            glyph.index += text_offset;
            glyph.position.x += x_offset;
        }
    }

    fn split_at_index(&self, byte_index: usize, x_offset: Pixels) -> (Self, Self) {
        let rebase = |glyph: &ShapedGlyph| ShapedGlyph {
            index: glyph.index - byte_index,
            position: point(glyph.position.x - x_offset, glyph.position.y),
            ..*glyph
        };
        let (left, right) = match self.order {
            GlyphIndexOrder::Constant | GlyphIndexOrder::Ascending => {
                self.split_at(self.partition_point(|glyph| glyph.index < byte_index))
            }
            GlyphIndexOrder::Descending => {
                let (right, left) =
                    self.split_at(self.partition_point(|glyph| glyph.index >= byte_index));
                (left, right)
            }
            GlyphIndexOrder::Unordered => {
                let mut left = Self::default();
                let mut right = Self::default();
                for glyph in self.iter() {
                    if glyph.index < byte_index {
                        left.push(glyph.clone());
                    } else {
                        right.push(rebase(glyph));
                    }
                }
                return (left, right);
            }
        };
        let order = |slice: &[ShapedGlyph]| {
            if slice.first().map(|g| g.index) == slice.last().map(|g| g.index) {
                GlyphIndexOrder::Constant
            } else {
                self.order
            }
        };
        (
            Self {
                glyphs: left.to_vec(),
                order: order(left),
            },
            Self {
                glyphs: right.iter().map(rebase).collect(),
                order: order(right),
            },
        )
    }
}

impl std::ops::Deref for ShapedGlyphs {
    type Target = [ShapedGlyph];

    fn deref(&self) -> &Self::Target {
        &self.glyphs
    }
}

impl FromIterator<ShapedGlyph> for ShapedGlyphs {
    fn from_iter<T: IntoIterator<Item = ShapedGlyph>>(iter: T) -> Self {
        let iter = iter.into_iter();
        let mut result = Self::with_capacity(iter.size_hint().0);
        for glyph in iter {
            result.push(glyph);
        }
        result
    }
}

impl<'a> IntoIterator for &'a ShapedGlyphs {
    type Item = &'a ShapedGlyph;
    type IntoIter = std::slice::Iter<'a, ShapedGlyph>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for ShapedGlyphs {
    type Item = ShapedGlyph;
    type IntoIter = std::vec::IntoIter<ShapedGlyph>;

    fn into_iter(self) -> Self::IntoIter {
        self.glyphs.into_iter()
    }
}

/// A single glyph, ready to paint.
#[derive(Clone, Debug)]
pub struct ShapedGlyph {
    /// The ID for this glyph, as determined by the text system.
    pub id: GlyphId,

    /// The position of this glyph in its containing line.
    pub position: Point<Pixels>,

    /// The index of this glyph in the original text.
    pub index: usize,

    /// Whether this glyph is an emoji
    pub is_emoji: bool,
}

/// Where the glyphs of a layout fall once it is wrapped, for a layout whose glyphs do not sit left
/// to right in reading order. Glyphs are numbered in reading order across all runs.
pub(crate) struct BidiLines {
    /// Each glyph's run and its place in that run.
    pub(crate) glyphs: Vec<(usize, usize)>,
    /// Each glyph's left edge, from the left edge of the wrapped line it falls on.
    pub(crate) x: Vec<Pixels>,
    /// How much of the line each glyph covers.
    pub(crate) advance: Vec<Pixels>,
    /// The glyphs on each wrapped line, and how wide that line is.
    pub(crate) lines: Vec<(Range<usize>, Pixels)>,
}

/// The glyphs drawn for one or more characters, as one piece of a line.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cluster {
    /// The byte index of the first character the cluster draws.
    index: usize,
    left: Pixels,
    right: Pixels,
    /// Whether the cluster is read right to left, which puts the caret before it on its right
    /// edge.
    rtl: bool,
}

impl LineLayout {
    /// The index for the character at the given x coordinate
    pub fn index_for_x(&self, x: Pixels) -> Option<usize> {
        if x >= self.width {
            None
        } else if !self.reads_left_to_right() {
            Some(cluster_at(&self.reading_clusters(), x))
        } else {
            for run in self.runs.iter().rev() {
                for glyph in run.glyphs.iter().rev() {
                    if glyph.position.x <= x {
                        return Some(glyph.index);
                    }
                }
            }
            Some(0)
        }
    }

    /// closest_index_for_x returns the character boundary closest to the given x coordinate
    /// (e.g. to handle aligning up/down arrow keys)
    pub fn closest_index_for_x(&self, x: Pixels) -> usize {
        if !self.reads_left_to_right() {
            return closest_caret(&self.reading_clusters(), x, self.len);
        }
        let mut prev_index = 0;
        let mut prev_x = px(0.);

        for run in self.runs.iter() {
            for glyph in run.glyphs.iter() {
                if glyph.position.x >= x {
                    if glyph.position.x - x < x - prev_x {
                        return glyph.index;
                    } else {
                        return prev_index;
                    }
                }
                prev_index = glyph.index;
                prev_x = glyph.position.x;
            }
        }

        if self.len == 1 {
            if x > self.width / 2. {
                return 1;
            } else {
                return 0;
            }
        }

        self.len
    }

    /// The x position of the character at the given index
    pub fn x_for_index(&self, index: usize) -> Pixels {
        if !self.reads_left_to_right() {
            return caret_x(&self.reading_clusters(), index, self.width);
        }
        for run in &self.runs {
            for glyph in &run.glyphs {
                if glyph.index >= index {
                    return glyph.position.x;
                }
            }
        }
        self.width
    }

    /// Whether each glyph sits at or right of the one before it and draws a character at or after
    /// it, as in left-to-right text. Right-to-left text breaks one of the two, depending on whether
    /// the shaper hands its glyphs over in reading order or in visual order, and the layout is then
    /// measured by where its glyphs sit rather than by the order they come in.
    pub fn reads_left_to_right(&self) -> bool {
        let mut last = (0, Pixels::MIN);
        self.runs.iter().flat_map(|run| &run.glyphs).all(|glyph| {
            let ordered = glyph.index >= last.0 && glyph.position.x >= last.1;
            last = (glyph.index, glyph.position.x);
            ordered
        })
    }

    /// Each glyph's run and its place in that run, in reading order. Shapers hand right-to-left
    /// glyphs over in visual order or in a mix of both, so the character each glyph draws decides
    /// the order, and glyphs drawing the same character keep the order they were shaped in.
    fn reading_order(&self) -> Vec<(usize, usize)> {
        let mut glyphs = self
            .runs
            .iter()
            .enumerate()
            .flat_map(|(run_ix, run)| (0..run.glyphs.len()).map(move |glyph_ix| (run_ix, glyph_ix)))
            .collect::<Vec<_>>();
        glyphs.sort_by_key(|&(run_ix, glyph_ix)| self.runs[run_ix].glyphs[glyph_ix].index);
        glyphs
    }

    /// Where each glyph falls once this layout is wrapped at `boundaries`, for a layout that does
    /// not read left to right. Each glyph covers the line up to the next glyph to its right, and a
    /// wrapped line lays the glyphs between two boundaries side by side in the order they sat
    /// unwrapped, so right-to-left text still reads from the right on every line.
    pub(crate) fn bidi_lines(&self, boundaries: &[WrapBoundary]) -> BidiLines {
        let glyphs = self.reading_order();
        let x_of = |flat: usize| {
            let (run_ix, glyph_ix) = glyphs[flat];
            self.runs[run_ix].glyphs[glyph_ix].position.x
        };

        let mut order = (0..glyphs.len()).collect::<Vec<_>>();
        order.sort_by_key(|&flat| x_of(flat));
        let mut advance = vec![Pixels::ZERO; glyphs.len()];
        for (at, &flat) in order.iter().enumerate() {
            let right = order.get(at + 1).map_or(self.width, |&next| x_of(next));
            advance[flat] = (right - x_of(flat)).max(Pixels::ZERO);
        }

        let mut starts = vec![0];
        starts.extend(boundaries.iter().filter_map(|boundary| {
            glyphs
                .iter()
                .position(|&glyph| glyph == (boundary.run_ix, boundary.glyph_ix))
        }));
        starts.sort_unstable();
        starts.dedup();
        let mut x = vec![Pixels::ZERO; glyphs.len()];
        let mut widths = vec![Pixels::ZERO; starts.len()];
        for &flat in &order {
            let line = starts.partition_point(|&start| start <= flat) - 1;
            x[flat] = widths[line];
            widths[line] += advance[flat];
        }
        let ends = starts.iter().skip(1).copied().chain([glyphs.len()]);
        let lines = starts
            .iter()
            .copied()
            .zip(ends)
            .zip(widths)
            .map(|((start, end), width)| (start..end, width))
            .collect();

        BidiLines {
            glyphs,
            x,
            advance,
            lines,
        }
    }

    /// The clusters of this layout as it sits unwrapped, in reading order.
    fn reading_clusters(&self) -> Vec<Cluster> {
        let lines = self.bidi_lines(&[]);
        clusters(self, &lines, 0..lines.glyphs.len())
    }

    /// The corresponding Font at the given index
    pub fn font_id_for_index(&self, index: usize) -> Option<FontId> {
        for run in &self.runs {
            for glyph in &run.glyphs {
                if glyph.index >= index {
                    return Some(run.font_id);
                }
            }
        }
        None
    }

    /// Split this layout at a byte index, returning `(prefix, suffix)`.
    ///
    /// - `prefix` contains glyphs for bytes `[0, byte_index)` with original positions.
    ///   Its width equals the x-advance up to the split point.
    /// - `suffix` contains glyphs for bytes `[byte_index, len)` with positions
    ///   shifted left so the first glyph starts at x=0, and byte indices rebased to 0.
    /// - `font_size`, `ascent`, and `descent` are copied to both halves.
    pub fn split_at(&self, byte_index: usize) -> (LineLayout, LineLayout) {
        let x_offset = self.x_for_index(byte_index);

        // Partition glyph runs. A single run may contribute glyphs to both halves.
        let mut left_runs = Vec::new();
        let mut right_runs = Vec::new();

        for run in &self.runs {
            let (left_glyphs, right_glyphs) = run.glyphs.split_at_index(byte_index, x_offset);

            if !left_glyphs.is_empty() {
                left_runs.push(ShapedRun {
                    font_id: run.font_id,
                    glyphs: left_glyphs,
                });
            }

            if !right_glyphs.is_empty() {
                right_runs.push(ShapedRun {
                    font_id: run.font_id,
                    glyphs: right_glyphs,
                });
            }
        }

        let left = LineLayout {
            font_size: self.font_size,
            width: x_offset,
            ascent: self.ascent,
            descent: self.descent,
            runs: left_runs,
            len: byte_index,
        };

        let right = LineLayout {
            font_size: self.font_size,
            width: self.width - x_offset,
            ascent: self.ascent,
            descent: self.descent,
            runs: right_runs,
            len: self.len - byte_index,
        };

        (left, right)
    }

    fn compute_wrap_boundaries(
        &self,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
        scratch: &mut WrapScratch,
    ) -> SmallVec<[WrapBoundary; 1]> {
        let mut boundaries = SmallVec::new();
        let mut current_segment: Option<Range<usize>> = None;
        let mut last_candidate_ix = None;
        let mut last_candidate_x = px(0.);
        let mut last_boundary_at = 0;
        let mut last_boundary_x = px(0.);
        // Shaping can combine characters across a line break opportunity, so we ignore those
        // break opportunities that would separate them.
        let WrapScratch {
            glyph_indices,
            break_indices,
        } = scratch;
        glyph_indices.clear();
        glyph_indices.extend(
            self.runs
                .iter()
                .flat_map(|run| run.glyphs.iter().map(|glyph| glyph.index)),
        );
        break_indices.clear();
        break_indices
            .extend(LineWrapper::break_indices(text).filter(|index| glyph_indices.contains(index)));
        // right-to-left glyphs sit out of reading order, so they are walked in reading order, each
        // measured by how much of the line it covers and laid end to end
        let (order, end) = match self.reads_left_to_right() {
            true => (
                self.runs
                    .iter()
                    .enumerate()
                    .flat_map(|(run_ix, run)| {
                        run.glyphs.iter().enumerate().map(move |(glyph_ix, glyph)| {
                            (WrapBoundary { run_ix, glyph_ix }, glyph.position.x)
                        })
                    })
                    .collect::<Vec<_>>(),
                self.width,
            ),
            false => {
                let lines = self.bidi_lines(&[]);
                let mut at = Pixels::ZERO;
                let order = lines
                    .glyphs
                    .iter()
                    .zip(&lines.advance)
                    .map(|(&(run_ix, glyph_ix), &advance)| {
                        let x = at;
                        at += advance;
                        (WrapBoundary { run_ix, glyph_ix }, x)
                    })
                    .collect::<Vec<_>>();
                (order, at)
            }
        };
        let mut glyphs = order
            .into_iter()
            .enumerate()
            .map(|(at, (boundary, x))| {
                let index = self.runs[boundary.run_ix].glyphs[boundary.glyph_ix].index;
                (at, boundary, index, x)
            })
            .dedup_by(|(_, _, previous_index, _), (_, _, index, _)| previous_index == index)
            .peekable();

        while let Some((at, boundary, index, x)) = glyphs.next() {
            let byte = text.as_bytes()[index];
            if byte == b'\n' {
                continue;
            }

            if byte != b' '
                && current_segment
                    .as_ref()
                    .is_none_or(|segment| !segment.contains(&index))
            {
                // Detect transitions between line-break segments rather than matching glyph
                // indices directly, to accommodate RTL text. Workaround for the lack of complete
                // UAX #9 support.
                let segment = break_indices.partition_point(|break_index| *break_index <= index);
                if current_segment.is_some() {
                    last_candidate_ix = Some((boundary, at));
                    last_candidate_x = x;
                }
                let start = segment
                    .checked_sub(1)
                    .and_then(|previous| break_indices.get(previous))
                    .copied()
                    .unwrap_or(0);
                let end = break_indices.get(segment).copied().unwrap_or(text.len());
                current_segment = Some(start..end);
            }

            let next_x = glyphs.peek().map_or(end, |(_, _, _, x)| *x);
            let width = next_x - last_boundary_x;

            if width > wrap_width && at > last_boundary_at {
                // When used line_clamp, we should limit the number of lines.
                if let Some(max_lines) = max_lines
                    && boundaries.len() >= max_lines.saturating_sub(1)
                {
                    break;
                }

                let (wrap_at, wrap_at_x) = match last_candidate_ix.take() {
                    Some((candidate, candidate_at)) => {
                        last_boundary_at = candidate_at;
                        (candidate, last_candidate_x)
                    }
                    None => {
                        last_boundary_at = at;
                        (boundary, x)
                    }
                };
                last_boundary_x = wrap_at_x;
                boundaries.push(wrap_at);
            }
        }

        boundaries
    }
}

/// A line of text that has been wrapped to fit a given width
#[derive(Default, Debug)]
pub struct WrappedLineLayout {
    /// The line layout, pre-wrapping.
    pub unwrapped_layout: Arc<LineLayout>,

    /// The boundaries at which the line was wrapped
    pub wrap_boundaries: SmallVec<[WrapBoundary; 1]>,

    /// The width of the line, if it was wrapped
    pub wrap_width: Option<Pixels>,
}

/// A boundary at which a line was wrapped
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WrapBoundary {
    /// The index in the run just before the line was wrapped
    pub run_ix: usize,
    /// The index of the glyph just before the line was wrapped
    pub glyph_ix: usize,
}

impl WrappedLineLayout {
    /// The length of the underlying text, in utf8 bytes.
    pub fn len(&self) -> usize {
        self.unwrapped_layout.len
    }

    /// The width of this line, in pixels, whether or not it was wrapped.
    pub fn width(&self) -> Pixels {
        self.wrap_width
            .unwrap_or(Pixels::MAX)
            .min(self.unwrapped_layout.width)
    }

    /// The size of the whole wrapped text, for the given line_height.
    /// can span multiple lines if there are multiple wrap boundaries.
    pub fn size(&self, line_height: Pixels) -> Size<Pixels> {
        Size {
            width: self.width(),
            height: line_height * (self.wrap_boundaries.len() + 1),
        }
    }

    /// The ascent of a line in this layout
    pub fn ascent(&self) -> Pixels {
        self.unwrapped_layout.ascent
    }

    /// The descent of a line in this layout
    pub fn descent(&self) -> Pixels {
        self.unwrapped_layout.descent
    }

    /// The wrap boundaries in this layout
    pub fn wrap_boundaries(&self) -> &[WrapBoundary] {
        &self.wrap_boundaries
    }

    /// The font size of this layout
    pub fn font_size(&self) -> Pixels {
        self.unwrapped_layout.font_size
    }

    /// The runs in this layout, sans wrapping
    pub fn runs(&self) -> &[ShapedRun] {
        &self.unwrapped_layout.runs
    }

    /// The index corresponding to a given position in this layout for the given line height.
    ///
    /// See also [`Self::closest_index_for_position`].
    pub fn index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
    ) -> Result<usize, usize> {
        self._index_for_position(position, line_height, false)
    }

    /// The closest index to a given position in this layout for the given line height.
    ///
    /// Closest means the character boundary closest to the given position.
    ///
    /// See also [`LineLayout::closest_index_for_x`].
    pub fn closest_index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
    ) -> Result<usize, usize> {
        self._index_for_position(position, line_height, true)
    }

    fn _index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
        closest: bool,
    ) -> Result<usize, usize> {
        let wrapped_line_ix = (position.y / line_height) as usize;

        let wrapped_line_start_index;
        let wrapped_line_start_x;
        if wrapped_line_ix > 0 {
            let Some(line_start_boundary) = self.wrap_boundaries.get(wrapped_line_ix - 1) else {
                return Err(0);
            };
            let run = &self.unwrapped_layout.runs[line_start_boundary.run_ix];
            let glyph = &run.glyphs[line_start_boundary.glyph_ix];
            wrapped_line_start_index = glyph.index;
            wrapped_line_start_x = glyph.position.x;
        } else {
            wrapped_line_start_index = 0;
            wrapped_line_start_x = Pixels::ZERO;
        };

        let wrapped_line_end_index;
        let wrapped_line_end_x;
        if wrapped_line_ix < self.wrap_boundaries.len() {
            let next_wrap_boundary_ix = wrapped_line_ix;
            let next_wrap_boundary = self.wrap_boundaries[next_wrap_boundary_ix];
            let run = &self.unwrapped_layout.runs[next_wrap_boundary.run_ix];
            let glyph = &run.glyphs[next_wrap_boundary.glyph_ix];
            wrapped_line_end_index = glyph.index;
            wrapped_line_end_x = glyph.position.x;
        } else {
            wrapped_line_end_index = self.unwrapped_layout.len;
            wrapped_line_end_x = self.unwrapped_layout.width;
        };

        let mut position_in_unwrapped_line = position;
        position_in_unwrapped_line.x += wrapped_line_start_x;
        if position_in_unwrapped_line.x < wrapped_line_start_x {
            Err(wrapped_line_start_index)
        } else if position_in_unwrapped_line.x >= wrapped_line_end_x {
            Err(wrapped_line_end_index)
        } else {
            if closest {
                Ok(self
                    .unwrapped_layout
                    .closest_index_for_x(position_in_unwrapped_line.x))
            } else {
                // The shaper can place a trailing zero-width wrap boundary glyph slightly past
                // the line's width, so the row can extend past where `index_for_x` has glyphs.
                self.unwrapped_layout
                    .index_for_x(position_in_unwrapped_line.x)
                    .ok_or(wrapped_line_end_index)
            }
        }
    }

    /// Returns the pixel position for the given byte index.
    pub fn position_for_index(&self, index: usize, line_height: Pixels) -> Option<Point<Pixels>> {
        let mut line_start_ix = 0;
        let line_end_indices = self
            .wrap_boundaries
            .iter()
            .map(|wrap_boundary| {
                let run = &self.unwrapped_layout.runs[wrap_boundary.run_ix];
                let glyph = &run.glyphs[wrap_boundary.glyph_ix];
                glyph.index
            })
            .chain([self.len()])
            .enumerate();
        for (ix, line_end_ix) in line_end_indices {
            let line_y = ix as f32 * line_height;
            if index < line_start_ix {
                break;
            } else if index > line_end_ix {
                line_start_ix = line_end_ix;
                continue;
            } else {
                let line_start_x = self.unwrapped_layout.x_for_index(line_start_ix);
                let x = self.unwrapped_layout.x_for_index(index) - line_start_x;
                return Some(point(x, line_y));
            }
        }

        None
    }
}

/// How many lines [`Retired`] keeps.
const RETIRED_LINES: usize = 2048;

/// Moves the layouts in `unused` that are held outside the cache into `cache`, and drops
/// the rest. The two never share a key, so only the smaller map's entries are moved.
fn keep_held_layouts<V>(
    cache: &mut FxHashMap<Arc<CacheKey>, Arc<V>>,
    unused: &mut FxHashMap<Arc<CacheKey>, Arc<V>>,
) {
    unused.retain(|_, layout| Arc::strong_count(layout) > 1);
    if unused.len() > cache.len() {
        std::mem::swap(cache, unused);
    }
    cache.extend(unused.drain());
}

/// Moves the lines in `unused` that are held outside the cache into `cache`, and retires the
/// rest. The two never share a key, so only the smaller map's entries are moved.
fn keep_held_lines(
    cache: &mut FxHashMap<Arc<CacheKey>, Arc<LineLayout>>,
    unused: &mut FxHashMap<Arc<CacheKey>, Arc<LineLayout>>,
    retired: &mut Retired,
) {
    unused.retain(|key, layout| {
        let held = Arc::strong_count(layout) > 1;
        if !held {
            retired.keep(key.clone(), layout.clone());
        }
        held
    });
    if unused.len() > cache.len() {
        std::mem::swap(cache, unused);
    }
    cache.extend(unused.drain());
}

/// Shaped lines no frame used lately, kept for a while so that text coming back into view, as
/// the rows of a list scrolled back do, is not shaped again. Shaping gives the same layout for
/// the same key while the fonts stay, so a retired line is exactly what shaping would give.
/// Wrapped lines are not kept, since wrapping a shaped line again is cheap and a kept wrapped
/// line would hold its shaped line in the frame caches.
#[derive(Default)]
struct Retired {
    layouts: FxHashMap<Arc<CacheKey>, (u64, Arc<LineLayout>)>,
    /// Counts the lines retired, which orders them by age.
    clock: u64,
}

impl Retired {
    /// Keeps `layout`, dropping the older half of what it holds once it holds more than
    /// [`RETIRED_LINES`].
    fn keep(&mut self, key: Arc<CacheKey>, layout: Arc<LineLayout>) {
        self.clock += 1;
        self.layouts.insert(key, (self.clock, layout));
        if self.layouts.len() > RETIRED_LINES {
            let oldest_kept = self.clock - (RETIRED_LINES / 2) as u64;
            self.layouts
                .retain(|_, (retired, _)| *retired > oldest_kept);
        }
    }

    /// Takes the line retired under `key`, if any.
    fn take(&mut self, key: &dyn AsCacheKeyRef) -> Option<(Arc<CacheKey>, Arc<LineLayout>)> {
        self.layouts
            .remove_entry(key)
            .map(|(key, (_, layout))| (key, layout))
    }
}

pub(crate) struct LineLayoutCache {
    state: RefCell<LineLayoutCacheState>,
    wrap_scratch: RefCell<WrapScratch>,
    platform_text_system: Arc<dyn PlatformTextSystem>,
    /// Advances when [`TextSystem::add_fonts`] successfully changes the font database.
    font_generation: Arc<AtomicUsize>,
    /// Records the generation represented by both frame caches.
    cached_font_generation: AtomicUsize,
}

#[derive(Default)]
struct WrapScratch {
    glyph_indices: FxHashSet<usize>,
    break_indices: Vec<usize>,
}

#[derive(Default)]
struct LineLayoutCacheState {
    previous_frame: FrameCache,
    current_frame: FrameCache,
    retired_lines: Retired,
}

#[derive(Default)]
struct FrameCache {
    lines: FxHashMap<Arc<CacheKey>, Arc<LineLayout>>,
    wrapped_lines: FxHashMap<Arc<CacheKey>, Arc<WrappedLineLayout>>,
    used_lines: Vec<Arc<CacheKey>>,
    used_wrapped_lines: Vec<Arc<CacheKey>>,
}

#[derive(Clone, Default)]
pub(crate) struct LineLayoutIndex {
    font_generation: usize,
    lines_index: usize,
    wrapped_lines_index: usize,
}

impl LineLayoutIndex {
    /// Whether `inner` lies within `outer`, in the same font generation.
    pub(crate) fn within(inner: &Range<Self>, outer: &Range<Self>) -> bool {
        inner.start.font_generation == outer.start.font_generation
            && inner.end.font_generation == outer.end.font_generation
            && outer.start.lines_index <= inner.start.lines_index
            && inner.end.lines_index <= outer.end.lines_index
            && outer.start.wrapped_lines_index <= inner.start.wrapped_lines_index
            && inner.end.wrapped_lines_index <= outer.end.wrapped_lines_index
    }

    /// Whether two indices come from the same font generation, which is all a reuse carries
    /// layouts across.
    pub(crate) fn same_generation(&self, other: &Self) -> bool {
        self.font_generation == other.font_generation
    }

    /// This index moved along with a run of reused layouts that started at `from` and starts at
    /// `to` now.
    pub(crate) fn moved(&self, from: &Self, to: &Self) -> Self {
        Self {
            font_generation: to.font_generation,
            lines_index: self.lines_index - from.lines_index + to.lines_index,
            wrapped_lines_index: self.wrapped_lines_index - from.wrapped_lines_index
                + to.wrapped_lines_index,
        }
    }
}

impl LineLayoutCache {
    pub fn new(
        platform_text_system: Arc<dyn PlatformTextSystem>,
        font_generation: Arc<AtomicUsize>,
    ) -> Self {
        let cached_font_generation = font_generation.load(Ordering::Acquire);
        Self {
            state: RefCell::default(),
            wrap_scratch: RefCell::default(),
            platform_text_system,
            font_generation,
            cached_font_generation: AtomicUsize::new(cached_font_generation),
        }
    }

    pub fn layout_index(&self) -> LineLayoutIndex {
        let font_generation = self.clear_if_font_generation_changed();
        let state = self.state.borrow();
        let frame = &state.current_frame;
        LineLayoutIndex {
            font_generation,
            lines_index: frame.used_lines.len(),
            wrapped_lines_index: frame.used_wrapped_lines.len(),
        }
    }

    pub fn reuse_layouts(&self, range: Range<LineLayoutIndex>) {
        let font_generation = self.clear_if_font_generation_changed();
        if range.start.font_generation != font_generation
            || range.end.font_generation != font_generation
        {
            return;
        }
        let mut state = self.state.borrow_mut();
        let LineLayoutCacheState {
            previous_frame,
            current_frame,
            ..
        } = &mut *state;

        for key in &previous_frame.used_lines[range.start.lines_index..range.end.lines_index] {
            if let Some((key, line)) = previous_frame.lines.remove_entry(key) {
                current_frame.lines.insert(key, line);
            }
            current_frame.used_lines.push(key.clone());
        }

        for key in &previous_frame.used_wrapped_lines
            [range.start.wrapped_lines_index..range.end.wrapped_lines_index]
        {
            if let Some((key, line)) = previous_frame.wrapped_lines.remove_entry(key) {
                current_frame.wrapped_lines.insert(key, line);
            }
            current_frame.used_wrapped_lines.push(key.clone());
        }
    }

    pub fn truncate_layouts(&self, index: LineLayoutIndex) {
        let font_generation = self.clear_if_font_generation_changed();
        if index.font_generation != font_generation {
            return;
        }
        let mut state = self.state.borrow_mut();
        let current_frame = &mut state.current_frame;
        current_frame.used_lines.truncate(index.lines_index);
        current_frame
            .used_wrapped_lines
            .truncate(index.wrapped_lines_index);
    }

    pub fn finish_frame(&self) {
        let _font_generation = self.clear_if_font_generation_changed();
        let LineLayoutCacheState {
            previous_frame,
            current_frame,
            retired_lines,
        } = &mut *self.state.borrow_mut();
        std::mem::swap(previous_frame, current_frame);
        // Text that kept its measurement isn't shaped again, so the layouts it holds must
        // stay cached. Wrapped lines go first, since they hold their unwrapped lines.
        keep_held_layouts(
            &mut previous_frame.wrapped_lines,
            &mut current_frame.wrapped_lines,
        );
        keep_held_lines(
            &mut previous_frame.lines,
            &mut current_frame.lines,
            retired_lines,
        );
        current_frame.used_lines.clear();
        current_frame.used_wrapped_lines.clear();
    }

    #[cfg(test)]
    pub(crate) fn last_frame_wrapped_line_count(&self) -> usize {
        self.state.borrow().previous_frame.used_wrapped_lines.len()
    }

    pub fn layout_wrapped_line<Text>(
        &self,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        wrap_width: Option<Pixels>,
        max_lines: Option<usize>,
    ) -> Arc<WrappedLineLayout>
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        let _font_generation = self.clear_if_font_generation_changed();
        let key = &CacheKeyRef {
            text: text.as_ref(),
            font_size,
            runs,
            wrap_width,
            max_lines,
            force_width: None,
        } as &dyn AsCacheKeyRef;

        let state = self.state.borrow();
        if let Some(layout) = state.current_frame.wrapped_lines.get(key) {
            return layout.clone();
        }
        drop(state);

        let mut state = self.state.borrow_mut();
        let previous_frame_entry = state.previous_frame.wrapped_lines.remove_entry(key);
        if let Some((key, layout)) = previous_frame_entry {
            state
                .current_frame
                .wrapped_lines
                .insert(key.clone(), layout.clone());
            state.current_frame.used_wrapped_lines.push(key);
            layout
        } else {
            drop(state);
            let text = SharedString::from(text);
            let unwrapped_layout = self.layout_line::<&SharedString>(&text, font_size, runs, None);
            let wrap_boundaries = if let Some(wrap_width) = wrap_width {
                unwrapped_layout.compute_wrap_boundaries(
                    text.as_ref(),
                    wrap_width,
                    max_lines,
                    &mut self.wrap_scratch.borrow_mut(),
                )
            } else {
                SmallVec::new()
            };
            let layout = Arc::new(WrappedLineLayout {
                unwrapped_layout,
                wrap_boundaries,
                wrap_width,
            });
            let key = Arc::new(CacheKey {
                text,
                font_size,
                runs: SmallVec::from(runs),
                wrap_width,
                max_lines,
                force_width: None,
            });

            let mut state = self.state.borrow_mut();
            state
                .current_frame
                .wrapped_lines
                .insert(key.clone(), layout.clone());
            state.current_frame.used_wrapped_lines.push(key);

            layout
        }
    }

    pub fn layout_line<Text>(
        &self,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        force_width: Option<Pixels>,
    ) -> Arc<LineLayout>
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        let _font_generation = self.clear_if_font_generation_changed();
        let key = &CacheKeyRef {
            text: text.as_ref(),
            font_size,
            runs,
            wrap_width: None,
            max_lines: None,
            force_width,
        } as &dyn AsCacheKeyRef;

        let state = self.state.borrow();
        if let Some(layout) = state.current_frame.lines.get(key) {
            return layout.clone();
        }
        drop(state);

        let mut state = self.state.borrow_mut();
        let LineLayoutCacheState {
            previous_frame,
            current_frame,
            retired_lines,
            ..
        } = &mut *state;
        let kept = match previous_frame.lines.remove_entry(key) {
            Some(entry) => Some(entry),
            None => retired_lines.take(key),
        };
        if let Some((key, layout)) = kept {
            current_frame.lines.insert(key.clone(), layout.clone());
            current_frame.used_lines.push(key);
            layout
        } else {
            let text = SharedString::from(text);
            let mut layout = self
                .platform_text_system
                .layout_line(&text, font_size, runs);
            if let Some(force_width) = force_width {
                apply_force_width_to_layout(&mut layout, force_width);
            }
            apply_letter_spacing(&mut layout, runs);

            let key = Arc::new(CacheKey {
                text,
                font_size,
                runs: SmallVec::from(runs),
                wrap_width: None,
                max_lines: None,
                force_width,
            });
            let layout = Arc::new(layout);
            current_frame.lines.insert(key.clone(), layout.clone());
            current_frame.used_lines.push(key);
            layout
        }
    }

    fn clear_if_font_generation_changed(&self) -> usize {
        let font_generation = self.font_generation.load(Ordering::Acquire);
        if self.cached_font_generation.load(Ordering::Acquire) == font_generation {
            return font_generation;
        }

        let mut state = self.state.borrow_mut();
        if self.cached_font_generation.load(Ordering::Acquire) == font_generation {
            return font_generation;
        }

        *state = LineLayoutCacheState::default();
        self.cached_font_generation
            .store(font_generation, Ordering::Release);
        font_generation
    }
}

// Combining marks (e.g. Thai vowel signs, Arabic diacritics) are shaped by
// HarfBuzz at the same x position as their base character. The force-width
// loop must not advance the cell counter for these zero-advance glyphs,
// otherwise they get displaced into the next cell. We detect them by checking
// whether shaped x has advanced by at least half a cell beyond the last base.
fn apply_force_width_to_layout(layout: &mut LineLayout, force_width: Pixels) {
    let mut glyph_pos: usize = 0;
    // NEG_INFINITY ensures the first glyph is always classified as a base.
    let mut last_base_shaped_x = px(f32::NEG_INFINITY);
    let mut last_base_actual_x = px(0.);

    for run in layout.runs.iter_mut() {
        for position in run.glyphs.positions_mut() {
            let shaped_x = position.x;

            if shaped_x > last_base_shaped_x + force_width * 0.5 {
                let forced_x = glyph_pos * force_width;
                if (shaped_x - forced_x).abs() > px(1.) {
                    position.x = forced_x;
                }
                last_base_shaped_x = shaped_x;
                last_base_actual_x = position.x;
                glyph_pos += 1;
            } else {
                position.x = last_base_actual_x + (shaped_x - last_base_shaped_x);
            }
        }
    }
}

/// A run of text with a single font.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[expect(missing_docs)]
pub struct FontRun {
    pub len: usize,
    pub font_id: FontId,
    pub letter_spacing: LetterSpacing,
}

/// Moves each glyph along by the letter spacing of the characters drawn to its left, and
/// widens the line by all of it. It walks the line in visual order, so right-to-left text
/// spreads apart as left-to-right text does. A cluster shaped into one glyph is spaced once.
fn apply_letter_spacing(layout: &mut LineLayout, runs: &[FontRun]) {
    if runs.iter().all(|run| run.letter_spacing.0 == 0.) {
        return;
    }
    let mut ends = Vec::with_capacity(runs.len());
    let mut end = 0;
    for run in runs {
        end += run.len;
        ends.push((end, layout.font_size * run.letter_spacing.0));
    }
    let spacing_at = |index: usize| {
        ends.iter()
            .find(|(end, _)| index < *end)
            .map_or(Pixels::ZERO, |(_, spacing)| *spacing)
    };
    // Where each cluster starts on screen, so the glyphs of one cluster stay together even
    // when a mark is drawn a little left of its base.
    let mut cluster_x = FxHashMap::<usize, Pixels>::default();
    for glyph in layout.runs.iter().flat_map(|run| &run.glyphs) {
        cluster_x
            .entry(glyph.index)
            .and_modify(|x| *x = (*x).min(glyph.position.x))
            .or_insert(glyph.position.x);
    }
    let mut glyphs: Vec<(usize, &mut Point<Pixels>)> = layout
        .runs
        .iter_mut()
        .flat_map(|run| run.glyphs.indexed_positions_mut())
        .collect();
    glyphs.sort_by(|(a, _), (b, _)| {
        cluster_x[a]
            .partial_cmp(&cluster_x[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    });
    let mut offset = Pixels::ZERO;
    let mut previous = None;
    for (glyph_index, position) in glyphs {
        if previous != Some(glyph_index) {
            if let Some(index) = previous {
                offset += spacing_at(index);
            }
            previous = Some(glyph_index);
        }
        position.x += offset;
    }
    if let Some(index) = previous {
        offset += spacing_at(index);
    }
    layout.width += offset;
}

trait AsCacheKeyRef {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_>;
}

#[derive(Clone, Debug, Eq)]
struct CacheKey {
    text: SharedString,
    font_size: Pixels,
    runs: SmallVec<[FontRun; 1]>,
    wrap_width: Option<Pixels>,
    max_lines: Option<usize>,
    force_width: Option<Pixels>,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash)]
struct CacheKeyRef<'a> {
    text: &'a str,
    font_size: Pixels,
    runs: &'a [FontRun],
    wrap_width: Option<Pixels>,
    max_lines: Option<usize>,
    force_width: Option<Pixels>,
}

impl PartialEq for dyn AsCacheKeyRef + '_ {
    fn eq(&self, other: &dyn AsCacheKeyRef) -> bool {
        self.as_cache_key_ref() == other.as_cache_key_ref()
    }
}

impl Eq for dyn AsCacheKeyRef + '_ {}

impl Hash for dyn AsCacheKeyRef + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_cache_key_ref().hash(state)
    }
}

impl AsCacheKeyRef for CacheKey {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_> {
        CacheKeyRef {
            text: &self.text,
            font_size: self.font_size,
            runs: self.runs.as_slice(),
            wrap_width: self.wrap_width,
            max_lines: self.max_lines,
            force_width: self.force_width,
        }
    }
}

impl PartialEq for CacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.as_cache_key_ref().eq(&other.as_cache_key_ref())
    }
}

impl Hash for CacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_cache_key_ref().hash(state);
    }
}

impl<'a> Borrow<dyn AsCacheKeyRef + 'a> for Arc<CacheKey> {
    fn borrow(&self) -> &(dyn AsCacheKeyRef + 'a) {
        self.as_ref() as &dyn AsCacheKeyRef
    }
}

impl AsCacheKeyRef for CacheKeyRef<'_> {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_> {
        *self
    }
}

/// The clusters among `range` of `lines`, in reading order, each with the side it is read from.
fn clusters(layout: &LineLayout, lines: &BidiLines, range: Range<usize>) -> Vec<Cluster> {
    let mut clusters: Vec<Cluster> = Vec::new();
    for flat in range {
        let (run_ix, glyph_ix) = lines.glyphs[flat];
        let index = layout.runs[run_ix].glyphs[glyph_ix].index;
        let left = lines.x[flat];
        let right = left + lines.advance[flat];
        match clusters.last_mut() {
            Some(last) if last.index == index => {
                last.left = last.left.min(left);
                last.right = last.right.max(right);
            }
            _ => clusters.push(Cluster {
                index,
                left,
                right,
                rtl: false,
            }),
        }
    }

    // a cluster reads right to left when what is read after it sits to its left, or what is read
    // before it sits to its right
    let lefts = clusters
        .iter()
        .map(|cluster| cluster.left)
        .collect::<Vec<_>>();
    for (at, cluster) in clusters.iter_mut().enumerate() {
        let next = lefts.get(at + 1).is_some_and(|&next| next < cluster.left);
        let previous = at
            .checked_sub(1)
            .is_some_and(|before| lefts[before] > cluster.left);
        cluster.rtl = next || previous;
    }
    clusters
}

/// Where the caret before byte `index` sits among `clusters`: on the edge of the cluster it comes
/// before that is read first, or past the last cluster on its far side.
fn caret_x(clusters: &[Cluster], index: usize, end: Pixels) -> Pixels {
    let edge = |cluster: &Cluster, before: bool| match cluster.rtl == before {
        true => cluster.right,
        false => cluster.left,
    };
    match clusters.iter().find(|cluster| cluster.index >= index) {
        Some(cluster) => edge(cluster, true),
        None => clusters.last().map_or(end, |last| edge(last, false)),
    }
}

/// The byte index of the caret position nearest `x`. Each cluster offers the caret before it and
/// the one after it, on its two edges.
fn closest_caret(clusters: &[Cluster], x: Pixels, len: usize) -> usize {
    let mut closest = (len, Pixels::MAX);
    for (at, cluster) in clusters.iter().enumerate() {
        let after = clusters.get(at + 1).map_or(len, |next| next.index);
        let (before_x, after_x) = match cluster.rtl {
            true => (cluster.right, cluster.left),
            false => (cluster.left, cluster.right),
        };
        for (index, edge) in [(cluster.index, before_x), (after, after_x)] {
            let distance = (edge - x).abs();
            if distance < closest.1 {
                closest = (index, distance);
            }
        }
    }
    closest.0
}

/// The byte index of the cluster under `x`, or of the nearest one when `x` falls between them.
fn cluster_at(clusters: &[Cluster], x: Pixels) -> usize {
    clusters
        .iter()
        .find(|cluster| cluster.left <= x && x < cluster.right)
        .or_else(|| {
            clusters
                .iter()
                .min_by_key(|cluster| (cluster.left - x).abs().min((cluster.right - x).abs()))
        })
        .map_or(0, |cluster| cluster.index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GlyphId, NoopTextSystem, TextRun, TextSystem, WindowTextSystem, font};

    #[test]
    fn shape_line_shares_its_text_with_the_layout_cache() {
        let text_system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        // Long enough to be stored on the heap rather than inline.
        let text = SharedString::from("let value = compute_something(argument_one, argument_two);");
        let runs = [TextRun {
            len: text.len(),
            font: font(".ZedMono"),
            ..Default::default()
        }];

        text_system.shape_line(text.clone(), px(14.), &runs, None);
        let state = text_system.line_layout_cache.state.borrow();
        let (key, _) = state.current_frame.lines.iter().next().unwrap();
        assert_eq!(key.text.as_ptr(), text.as_ptr());
    }

    #[test]
    fn layouts_held_outside_the_cache_outlive_frames_that_dont_use_them() {
        let text_system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        let shape = |text: &'static str| {
            let runs = [TextRun {
                len: text.len(),
                font: font(".ZedMono"),
                ..Default::default()
            }];
            text_system
                .shape_text(text.into(), px(14.), &runs, Some(px(100.)), None)
                .unwrap()
                .remove(0)
                .layout
        };

        let held = shape("held");
        let dropped = Arc::downgrade(&shape("dropped").unwrapped_layout);
        for _ in 0..3 {
            text_system.finish_frame();
        }

        assert!(Arc::ptr_eq(&shape("held"), &held));
        assert!(dropped.upgrade().is_some(), "an unused layout is retired");
        // Every other text retires after it, so it is among the oldest when the store overflows.
        for ix in 0..RETIRED_LINES {
            let runs = [TextRun {
                len: 1,
                font: font(".ZedMono"),
                ..Default::default()
            }];
            let text =
                SharedString::from(format!("{}", char::from_u32(0x4e00 + ix as u32).unwrap()));
            text_system
                .shape_text(text, px(14.), &runs, None, None)
                .unwrap();
            text_system.finish_frame();
            text_system.finish_frame();
        }
        assert!(dropped.upgrade().is_none());
    }

    #[test]
    fn text_no_frame_used_lately_comes_back_without_shaping_again() {
        let text_system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        let shape = |text: &'static str| {
            let runs = [TextRun {
                len: text.len(),
                font: font(".ZedMono"),
                ..Default::default()
            }];
            text_system.shape_line(text.into(), px(14.), &runs, None)
        };

        let first = Arc::downgrade(&shape("a row scrolled away").layout);
        for _ in 0..5 {
            text_system.finish_frame();
        }

        let again = shape("a row scrolled away");
        assert!(
            first
                .upgrade()
                .is_some_and(|first| Arc::ptr_eq(&first, &again.layout)),
            "the line is not shaped again"
        );
    }

    fn glyph_at(x: f32, index: usize) -> ShapedGlyph {
        ShapedGlyph {
            id: GlyphId(0),
            position: point(px(x), px(0.)),
            index,
            is_emoji: false,
        }
    }

    #[test]
    fn split_preserves_glyph_order_across_run_joins() {
        for indices in [
            [1, 1, 1, 1],
            [0, 0, 2, 3],
            [3, 1, 1, 0],
            [1, 3, 0, 2],
            [0, 2, 1, 0],
        ] {
            let source: Vec<_> = indices
                .iter()
                .enumerate()
                .map(|(x, &index)| glyph_at(x as f32, index))
                .collect();
            for join in 0..=source.len() {
                let mut glyphs = ShapedGlyphs::from_vec(source[..join].to_vec());
                let mut suffix = source[join..].iter().cloned().collect();
                glyphs.append(&mut suffix);
                assert_eq!(glyphs.order, ShapedGlyphs::from_vec(source.clone()).order);
                assert_eq!(suffix.order, GlyphIndexOrder::Constant);
                for split in 0..=4 {
                    let (left, right) = glyphs.split_at_index(split, px(10.));
                    for (half, is_right) in [(left, false), (right, true)] {
                        assert_eq!(half.order, ShapedGlyphs::from_vec(half.to_vec()).order);
                        let actual = half.iter().map(|g| (g.index, g.position.x));
                        let expected = source
                            .iter()
                            .filter(|g| (g.index >= split) == is_right)
                            .map(|g| {
                                if is_right {
                                    (g.index - split, g.position.x - px(10.))
                                } else {
                                    (g.index, g.position.x)
                                }
                            });
                        assert!(
                            actual.eq(expected),
                            "indices={indices:?}, join={join}, split={split}"
                        );
                    }
                }
            }
        }
    }

    fn make_layout(glyphs: Vec<ShapedGlyph>) -> LineLayout {
        LineLayout {
            font_size: px(16.),
            width: px(100.),
            ascent: px(12.),
            descent: px(4.),
            runs: vec![ShapedRun {
                font_id: FontId(0),
                glyphs: ShapedGlyphs::from_vec(glyphs),
            }],
            len: 0,
        }
    }

    fn glyph_x_positions(layout: &LineLayout) -> Vec<f32> {
        layout.runs[0]
            .glyphs
            .iter()
            .map(|g| f32::from(g.position.x))
            .collect()
    }

    #[test]
    fn test_wrap_preserves_shaped_clusters() {
        let mut layout = make_layout(vec![
            glyph_at(0., 0),
            glyph_at(5., 0),
            glyph_at(10., 3),
            glyph_at(15., 3),
        ]);
        layout.width = px(20.);
        layout.len = "你好".len();
        assert_eq!(
            layout
                .compute_wrap_boundaries("你好", px(15.), None, &mut WrapScratch::default())
                .as_slice(),
            &[WrapBoundary {
                run_ix: 0,
                glyph_ix: 2
            }],
        );

        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(10., 0)]);
        layout.width = px(20.);
        layout.len = 1;
        assert!(
            layout
                .compute_wrap_boundaries("a", px(10.), None, &mut WrapScratch::default())
                .is_empty()
        );
    }

    #[test]
    fn test_wrap_right_to_left_text() {
        // Right-to-left text wraps in reading order, so a right-to-left line keeps its first word
        // on the first line, and each boundary names the glyph its line starts with in reading
        // order.
        for (text, indices, expected_boundaries) in [
            ("אבג דהו", vec![11, 9, 7, 6, 4, 2, 0], vec![2]),
            ("a אבג b", vec![0, 1, 6, 4, 2, 8, 9], vec![4, 6]),
        ] {
            let mut layout = make_layout(
                indices
                    .iter()
                    .enumerate()
                    .map(|(position, index)| glyph_at(position as f32 * 10., *index))
                    .collect(),
            );
            layout.width = px(indices.len() as f32 * 10.);
            layout.len = text.len();
            assert_eq!(
                layout.compute_wrap_boundaries(text, px(40.), None, &mut WrapScratch::default()),
                expected_boundaries
                    .into_iter()
                    .map(|glyph_ix| WrapBoundary {
                        run_ix: 0,
                        glyph_ix
                    })
                    .collect::<SmallVec<[WrapBoundary; 1]>>(),
                "{text:?}",
            );
        }
    }

    #[test]
    fn test_wrap_ignores_breaks_inside_shaped_clusters() {
        let text = "x a-bcde";
        let mut layout = make_layout(
            [0, 1, 2, 5, 6, 7]
                .into_iter()
                .map(|index| glyph_at(index as f32 * 10., index))
                .collect(),
        );
        layout.width = px(80.);
        layout.len = text.len();
        assert_eq!(
            layout
                .compute_wrap_boundaries(text, px(60.), None, &mut WrapScratch::default())
                .as_slice(),
            &[WrapBoundary {
                run_ix: 0,
                glyph_ix: 2
            }],
        );
    }

    #[test]
    fn test_force_width_latin_unchanged() {
        let cell_width = px(8.);
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(8., 1), glyph_at(16., 2)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 8., 16.]);
    }

    #[test]
    fn test_force_width_combining_marks_not_advanced() {
        let cell_width = px(8.);
        // Simulates Thai "กี" — base consonant at x=0, combining vowel also at x=0
        let mut layout = make_layout(vec![
            glyph_at(0., 0), // ก (base)
            glyph_at(0., 3), // ี (combining mark, same x)
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0.]);
    }

    #[test]
    fn test_force_width_base_after_combining_mark() {
        let cell_width = px(8.);
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(0., 3), glyph_at(8., 6)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0., 8.]);
    }

    #[test]
    fn test_force_width_multiple_combining_marks() {
        let cell_width = px(8.);
        // Simulates "ก้" — base + vowel + tone mark (two combining marks stacked)
        let mut layout = make_layout(vec![
            glyph_at(0., 0), // ก (base)
            glyph_at(0., 3), // vowel (combining)
            glyph_at(0., 6), // tone mark (combining)
            glyph_at(8., 9), // next base
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0., 0., 8.]);
    }

    #[test]
    fn test_force_width_corrects_drifted_base_positions() {
        let cell_width = px(8.);
        // Font metrics don't perfectly match cell grid — glyphs drift >1px from cell boundary
        let mut layout = make_layout(vec![
            glyph_at(0.5, 0),  // within 1px tolerance, kept as-is
            glyph_at(10.2, 1), // >1px off from 8.0, corrected
            glyph_at(19.8, 2), // >1px off from 16.0, corrected
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0.5, 8., 16.]);
    }

    #[test]
    fn test_force_width_combining_mark_after_within_tolerance_base() {
        let cell_width = px(8.);
        // Base glyph is within 1px of grid so it keeps its shaped position.
        // The combining mark must align to the base's actual position, not the grid slot.
        let mut layout = make_layout(vec![glyph_at(0.5, 0), glyph_at(0.5, 3)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0.5, 0.5]);
    }

    /// Four two-byte letters read right to left, each 10px wide, placed the way DirectWrite
    /// places them: the first letter read sits at the right.
    fn right_to_left() -> LineLayout {
        LineLayout {
            width: px(40.),
            len: 8,
            ..make_layout(vec![
                glyph_at(30., 0),
                glyph_at(20., 2),
                glyph_at(10., 4),
                glyph_at(0., 6),
            ])
        }
    }

    fn run(len: usize, ems: f32) -> FontRun {
        FontRun {
            len,
            font_id: FontId(0),
            letter_spacing: LetterSpacing(ems),
        }
    }

    #[test]
    fn left_to_right_text_keeps_its_own_measures() {
        let layout = make_layout(vec![glyph_at(0., 0), glyph_at(8., 1), glyph_at(16., 2)]);
        assert!(layout.reads_left_to_right());
        assert_eq!(layout.x_for_index(1), px(8.));
    }

    #[test]
    fn right_to_left_carets_sit_on_the_right_of_what_follows_them() {
        let layout = right_to_left();
        assert!(!layout.reads_left_to_right());

        assert_eq!(layout.x_for_index(0), px(40.));
        assert_eq!(layout.x_for_index(2), px(30.));
        assert_eq!(layout.x_for_index(8), px(0.));

        assert_eq!(layout.closest_index_for_x(px(39.)), 0);
        assert_eq!(layout.closest_index_for_x(px(21.)), 4);
        assert_eq!(layout.closest_index_for_x(px(1.)), 8);

        assert_eq!(layout.index_for_x(px(35.)), Some(0));
        assert_eq!(layout.index_for_x(px(5.)), Some(6));
    }

    #[test]
    fn a_caret_among_right_to_left_letters_inside_left_to_right_text() {
        // two right-to-left letters, a space and two latin ones: the two letters sit swapped
        let layout = LineLayout {
            width: px(50.),
            len: 7,
            ..make_layout(vec![
                glyph_at(10., 0),
                glyph_at(0., 2),
                glyph_at(20., 4),
                glyph_at(30., 5),
                glyph_at(40., 6),
            ])
        };

        assert_eq!(layout.x_for_index(0), px(20.));
        assert_eq!(layout.x_for_index(2), px(10.));
        assert_eq!(layout.x_for_index(5), px(30.));
        assert_eq!(layout.x_for_index(7), px(50.));
    }

    #[test]
    fn wrapped_right_to_left_lines_keep_reading_from_the_right() {
        let layout = right_to_left();
        let lines = layout.bidi_lines(&[WrapBoundary {
            run_ix: 0,
            glyph_ix: 2,
        }]);

        assert_eq!(lines.lines, vec![(0..2, px(20.)), (2..4, px(20.))]);
        // the first letter read on each line sits at that line's right
        assert_eq!(lines.x, vec![px(10.), px(0.), px(10.), px(0.)]);
    }

    #[test]
    fn right_to_left_text_wraps_between_its_words() {
        // "אב גד": two Hebrew words, each letter 10px, read from the right
        let layout = LineLayout {
            width: px(50.),
            len: 9,
            ..make_layout(vec![
                glyph_at(40., 0),
                glyph_at(30., 2),
                glyph_at(20., 4),
                glyph_at(10., 5),
                glyph_at(0., 7),
            ])
        };

        let boundaries =
            layout.compute_wrap_boundaries("אב גד", px(35.), None, &mut WrapScratch::default());
        assert_eq!(
            boundaries.as_slice(),
            &[WrapBoundary {
                run_ix: 0,
                glyph_ix: 3
            }]
        );
    }

    #[test]
    fn test_letter_spacing_follows_each_character_in_its_run() {
        // 16px text, the first two characters spaced 0.25em (4px), the third not.
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(8., 1), glyph_at(16., 2)]);

        apply_letter_spacing(&mut layout, &[run(2, 0.25), run(1, 0.)]);

        assert_eq!(glyph_x_positions(&layout), vec![0., 12., 24.]);
        assert_eq!(layout.width, px(108.));
    }

    #[test]
    fn test_letter_spacing_spreads_right_to_left_text() {
        // Right-to-left: the first character is drawn rightmost. 0.5em is 8px.
        let mut layout = make_layout(vec![glyph_at(16., 0), glyph_at(8., 1), glyph_at(0., 2)]);

        apply_letter_spacing(&mut layout, &[run(3, 0.5)]);

        assert_eq!(glyph_x_positions(&layout), vec![32., 16., 0.]);
        assert_eq!(layout.width, px(124.));
    }

    #[test]
    fn test_letter_spacing_spaces_a_cluster_once() {
        // A base and its combining mark share an index and move together.
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(0., 0), glyph_at(8., 3)]);

        apply_letter_spacing(&mut layout, &[run(4, 0.5)]);

        assert_eq!(glyph_x_positions(&layout), vec![0., 0., 16.]);
        assert_eq!(layout.width, px(116.));
    }

    #[test]
    fn test_wrap_ignores_the_sign_of_a_zero_wrap_width_in_the_cache() {
        let runs = [FontRun {
            len: 2,
            font_id: FontId(1),
            letter_spacing: LetterSpacing::default(),
        }];

        let cold_cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());
        let cold = cold_cache.layout_wrapped_line("ab", px(0.), &runs, Some(px(0.)), None);

        let warm_cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());
        warm_cache.layout_wrapped_line("ab", px(0.), &runs, Some(-px(0.)), None);
        let warm = warm_cache.layout_wrapped_line("ab", px(0.), &runs, Some(px(0.)), None);

        assert_eq!(warm.wrap_boundaries, cold.wrap_boundaries);
    }

    #[test]
    fn test_wrap_cache_distinguishes_max_lines() {
        let text = "one two three four five six";
        let runs = [FontRun {
            len: text.len(),
            font_id: FontId(1),
            letter_spacing: LetterSpacing::default(),
        }];
        let cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());

        let unclamped = cache.layout_wrapped_line(text, px(14.), &runs, Some(px(50.)), None);
        assert!(unclamped.wrap_boundaries.len() > 1);

        let clamped = cache.layout_wrapped_line(text, px(14.), &runs, Some(px(50.)), Some(1));
        assert!(clamped.wrap_boundaries.is_empty());
    }
}
