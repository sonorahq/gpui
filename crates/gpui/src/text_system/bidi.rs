//! Right-to-left and mixed lines, whose glyphs do not sit left to right in the order they are
//! read. [`LineLayout`] and [`PlacedLine`] hand such a line over to the methods here, which measure
//! it by where its glyphs sit rather than by the order they come in.

use super::line_layout::{
    LineLayout, PlacedLine, ShapedGlyph, ShapedGlyphs, ShapedRun, WrapAffinity, WrapBoundary,
    WrapScratch,
};
use super::{DecorationRun, underline_y_offset};
use crate::{
    Bounds, Hsla, Pixels, Point, Result, StrikethroughStyle, TextAlign, UnderlineStyle, Window,
    black, fill, point, size,
};
use smallvec::SmallVec;
use std::{cell::RefCell, ops::Range};

/// Where the glyphs of a layout fall once it is wrapped, for a layout whose glyphs do not sit left
/// to right in reading order. Glyphs are numbered in reading order across all runs.
pub(super) struct BidiLines {
    /// Each glyph's run and its place in that run.
    pub(super) glyphs: Vec<(usize, usize)>,
    /// Each glyph's left edge, from the left edge of the wrapped line it falls on.
    pub(super) x: Vec<Pixels>,
    /// How much of the line each glyph covers.
    pub(super) advance: Vec<Pixels>,
    /// The glyphs on each wrapped line, and how wide that line is.
    pub(super) lines: Vec<(Range<usize>, Pixels)>,
}

impl BidiLines {
    /// The byte range of the characters the glyph at `flat` draws.
    fn source_range(&self, layout: &LineLayout, flat: usize) -> Range<usize> {
        let index =
            |&(run_ix, glyph_ix): &(usize, usize)| layout.runs[run_ix].glyphs[glyph_ix].index;
        let start = index(&self.glyphs[flat]);
        let end = self.glyphs[flat..]
            .iter()
            .map(index)
            .find(|&next| next > start);
        start..end.unwrap_or(layout.len)
    }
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
    /// Whether each glyph draws a character at or after the one drawn by the glyph before it.
    /// Shapers hand glyphs over from left to right, so right-to-left text breaks that order, and
    /// the layout is then wrapped and measured in reading order instead.
    pub fn reads_left_to_right(&self) -> bool {
        self.is_byte_ordered()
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
    pub(super) fn bidi_lines(&self, boundaries: &[WrapBoundary]) -> BidiLines {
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

    /// The byte index of the character under `x` in this layout as it sits unwrapped.
    pub(super) fn bidi_index_for_x(&self, x: Pixels) -> usize {
        cluster_at(&self.reading_clusters(), x)
    }

    /// The caret position nearest `x` in this layout as it sits unwrapped.
    pub(super) fn bidi_closest_index_for_x(&self, x: Pixels) -> usize {
        closest_caret(&self.reading_clusters(), x, self.len)
    }

    /// Where the caret before byte `index` sits in this layout unwrapped.
    pub(super) fn bidi_x_for_index(&self, index: usize) -> Pixels {
        caret_x(&self.reading_clusters(), index, self.width)
    }

    /// Wraps the line in reading order, each glyph measured by how much of the line it covers.
    /// A boundary names the glyph its row starts with in that order.
    pub(super) fn wrap_reading_order(
        &self,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
        scratch: &RefCell<WrapScratch>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        let lines = self.bidi_lines(&[]);
        let mut width = Pixels::ZERO;
        let mut glyphs = Vec::with_capacity(lines.glyphs.len());
        for (&(run_ix, glyph_ix), &advance) in lines.glyphs.iter().zip(&lines.advance) {
            let glyph = &self.runs[run_ix].glyphs[glyph_ix];
            glyphs.push(ShapedGlyph {
                position: point(width, glyph.position.y),
                ..glyph.clone()
            });
            width += advance;
        }
        let Some(first) = self.runs.first() else {
            return SmallVec::new();
        };
        let reading = LineLayout {
            width,
            runs: vec![ShapedRun {
                font_id: first.font_id,
                glyphs: ShapedGlyphs::from_vec(glyphs),
            }],
            len: self.len,
            ..LineLayout::default()
        };
        let plan = reading.wrap_plan(text, &mut scratch.borrow_mut());
        reading
            .wrap(&plan, wrap_width, max_lines)
            .into_iter()
            .map(|at| {
                let (run_ix, glyph_ix) = lines.glyphs[at.glyph_ix];
                WrapBoundary { run_ix, glyph_ix }
            })
            .collect()
    }
}

/// One row of a wrapped line, with the clusters on it.
struct BidiRow {
    origin: Point<Pixels>,
    width: Pixels,
    clusters: Vec<Cluster>,
    /// The byte index the row ends before.
    end: usize,
}

impl PlacedLine<'_> {
    fn bidi_row(&self, lines: &BidiLines, ix: usize) -> Option<BidiRow> {
        let (range, width) = lines.lines.get(ix)?;
        let left = aligned_x(self.origin.x, self.available_width, *width, &self.align);
        let end = lines
            .lines
            .get(ix + 1)
            .map_or(self.layout.len, |(next, _)| {
                let (run_ix, glyph_ix) = lines.glyphs[next.start];
                self.layout.runs[run_ix].glyphs[glyph_ix].index
            });
        Some(BidiRow {
            origin: point(left, self.row_y(ix)),
            width: *width,
            clusters: clusters(self.layout, lines, range.clone()),
            end,
        })
    }

    /// The index `lookup` finds under `position`, or the nearest caret when the point lies
    /// outside the text.
    pub(super) fn bidi_index_for_position(
        &self,
        position: Point<Pixels>,
        closest: bool,
    ) -> Result<usize, usize> {
        if position.y < self.origin.y {
            return Err(0);
        }
        let lines = self.layout.bidi_lines(self.boundaries);
        let ix = ((position.y - self.origin.y) / self.line_height) as usize;
        let row = self.bidi_row(&lines, ix).ok_or(self.layout.len)?;
        let x = position.x - row.origin.x;
        let caret = closest_caret(&row.clusters, x, row.end);
        match (x < Pixels::ZERO || x >= row.width, closest) {
            (true, _) => Err(caret),
            (false, true) => Ok(caret),
            (false, false) => Ok(cluster_at(&row.clusters, x)),
        }
    }

    /// Where the caret before byte `index` sits, on the requested side of a soft wrap.
    pub(super) fn bidi_position_for_index(
        &self,
        index: usize,
        affinity: WrapAffinity,
    ) -> Option<Point<Pixels>> {
        let lines = self.layout.bidi_lines(self.boundaries);
        let ix = lines.lines.iter().skip(1).take_while(|(range, _)| {
            let (run_ix, glyph_ix) = lines.glyphs[range.start];
            let start = self.layout.runs[run_ix].glyphs[glyph_ix].index;
            match affinity {
                WrapAffinity::Upstream => start < index,
                WrapAffinity::Downstream => start <= index,
            }
        });
        let row = self.bidi_row(&lines, ix.count())?;
        let x = caret_x(&row.clusters, index, row.width);
        Some(point(row.origin.x + x, row.origin.y))
    }
}

/// The left edge of a row `width` wide, aligned within `available_width` from `left`.
pub(super) fn aligned_x(
    left: Pixels,
    available_width: Pixels,
    width: Pixels,
    align: &TextAlign,
) -> Pixels {
    match align {
        TextAlign::Left => left,
        TextAlign::Center => left + (available_width - width) / 2.,
        TextAlign::Right => left + available_width - width,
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

    // a cluster reads the way of the neighbour it touches, since where the direction turns only one
    // of them does, and by which side they sit on when that settles nothing
    let edges = clusters
        .iter()
        .map(|cluster| (cluster.left, cluster.right))
        .collect::<Vec<_>>();
    for (at, cluster) in clusters.iter_mut().enumerate() {
        let next = edges.get(at + 1);
        let previous = at.checked_sub(1).map(|before| edges[before]);
        let onward = next.is_some_and(|next| next.0 == cluster.right)
            || previous.is_some_and(|previous| previous.1 == cluster.left);
        let backward = next.is_some_and(|next| next.1 == cluster.left)
            || previous.is_some_and(|previous| previous.0 == cluster.right);
        cluster.rtl = match onward == backward {
            true => {
                next.is_some_and(|next| next.0 < cluster.left)
                    || previous.is_some_and(|previous| previous.0 > cluster.left)
            }
            false => backward,
        };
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

/// Paints a layout that does not read left to right, such as one holding Arabic or Hebrew. Each
/// glyph goes where [`LineLayout::bidi_lines`] puts it on its wrapped line, and an underline or
/// strikethrough reaches across the glyphs it covers on each line.
pub(super) fn paint_bidi_line(
    line: PlacedLine<'_>,
    decoration_runs: &[DecorationRun],
    tint: Option<Hsla>,
    window: &mut Window,
    paint_underline: &mut dyn FnMut(
        Range<usize>,
        Point<Pixels>,
        Pixels,
        &UnderlineStyle,
        &mut Window,
    ),
) -> Result<()> {
    let layout = line.layout;
    let line_height = line.line_height;
    let lines = layout.bidi_lines(line.boundaries);
    window.paint_layer(|window| {
        let baseline = layout.baseline_offset(line_height);
        let mut glyph_state = window.glyph_paint_state();
        for (line_ix, (glyphs, width)) in lines.lines.iter().enumerate() {
            let left = aligned_x(line.origin.x, line.available_width, *width, &line.align);
            let top = line.row_y(line_ix);
            let underline_y = top + underline_y_offset(line_height, layout.ascent, layout.descent);
            let strikethrough_y = top + (layout.ascent * 0.5 + baseline) * 0.5;
            let mut underline = None;
            let mut underlined = 0..0;
            let mut strikethrough = None;
            for flat in glyphs.clone() {
                let (run_ix, glyph_ix) = lines.glyphs[flat];
                let run = &layout.runs[run_ix];
                let glyph = &run.glyphs[glyph_ix];
                let x = left + lines.x[flat];
                let right = x + lines.advance[flat];
                let decoration = decoration_at(decoration_runs, glyph.index);
                let color = tint.unwrap_or(decoration.map_or(black(), |run| run.color));

                let wanted = decoration.and_then(|run| {
                    run.underline.map(|style| UnderlineStyle {
                        color: Some(tint.or(style.color).unwrap_or(run.color)),
                        ..style
                    })
                });
                let closed = extend_span(&mut underline, wanted, x, right);
                if let Some((from, to, style)) = closed {
                    paint_underline(
                        underlined.clone(),
                        point(from, underline_y),
                        to - from,
                        &style,
                        window,
                    );
                }
                let source = lines.source_range(layout, flat);
                underlined = match (closed.is_some() || underlined.is_empty(), wanted) {
                    (_, None) => 0..0,
                    (true, Some(_)) => source,
                    (false, Some(_)) => {
                        underlined.start.min(source.start)..underlined.end.max(source.end)
                    }
                };
                let wanted = decoration.and_then(|run| {
                    run.strikethrough.map(|style| StrikethroughStyle {
                        color: Some(tint.or(style.color).unwrap_or(run.color)),
                        ..style
                    })
                });
                if let Some((from, to, style)) = extend_span(&mut strikethrough, wanted, x, right) {
                    window.paint_strikethrough(point(from, strikethrough_y), to - from, &style);
                }

                let at = point(x, top + baseline + glyph.position.y);
                match glyph.is_emoji {
                    true if tint.is_some() => {}
                    true => window.paint_emoji_with_state(
                        &glyph_state,
                        at,
                        run.font_id,
                        glyph.id,
                        layout.font_size,
                    )?,
                    false => {
                        let prepared = window.prepare_glyph_run(
                            &mut glyph_state,
                            run.font_id,
                            layout.font_size,
                            color,
                        );
                        window.paint_glyph_with_state(&prepared, at, glyph.id)?;
                    }
                }
            }
            if let Some((from, to, style)) = underline {
                paint_underline(
                    underlined,
                    point(from, underline_y),
                    to - from,
                    &style,
                    window,
                );
            }
            if let Some((from, to, style)) = strikethrough {
                window.paint_strikethrough(point(from, strikethrough_y), to - from, &style);
            }
        }
        Ok(())
    })
}

/// Paints the backgrounds of a layout that does not read left to right, each reaching across the
/// glyphs it covers on each wrapped line.
pub(super) fn paint_bidi_background(
    line: PlacedLine<'_>,
    decoration_runs: &[DecorationRun],
    window: &mut Window,
) -> Result<()> {
    let layout = line.layout;
    let line_height = line.line_height;
    let lines = layout.bidi_lines(line.boundaries);
    window.paint_layer(|window| {
        for (line_ix, (glyphs, width)) in lines.lines.iter().enumerate() {
            let left = aligned_x(line.origin.x, line.available_width, *width, &line.align);
            let top = line.row_y(line_ix);
            let mut background = None;
            let mut spans = Vec::new();
            for flat in glyphs.clone() {
                let (run_ix, glyph_ix) = lines.glyphs[flat];
                let index = layout.runs[run_ix].glyphs[glyph_ix].index;
                let wanted =
                    decoration_at(decoration_runs, index).and_then(|run| run.background_color);
                let x = left + lines.x[flat];
                spans.extend(extend_span(
                    &mut background,
                    wanted,
                    x,
                    x + lines.advance[flat],
                ));
            }
            spans.extend(background);
            for (from, to, color) in spans {
                window.paint_quad(fill(
                    Bounds {
                        origin: point(from, top),
                        size: size(to - from, line_height),
                    },
                    color,
                ));
            }
        }
        Ok(())
    })
}

/// The decoration run that covers byte `index`, or the last one past their end.
fn decoration_at(runs: &[DecorationRun], index: usize) -> Option<&DecorationRun> {
    let mut end = 0;
    runs.iter()
        .find(|run| {
            end += run.len as usize;
            index < end
        })
        .or(runs.last())
}

/// Grows the open decoration span over a glyph from `left` to `right` when the glyph wants the
/// same decoration, or opens the one it wants and hands back the span that closes.
fn extend_span<S: Copy + PartialEq>(
    span: &mut Option<(Pixels, Pixels, S)>,
    wanted: Option<S>,
    left: Pixels,
    right: Pixels,
) -> Option<(Pixels, Pixels, S)> {
    if let (Some((from, to, style)), Some(want)) = (span.as_mut(), wanted)
        && *style == want
    {
        *from = (*from).min(left);
        *to = (*to).max(right);
        return None;
    }
    let closed = span.take();
    *span = wanted.map(|style| (left, right, style));
    closed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FontId, GlyphId, px};

    fn glyph_at(x: f32, index: usize) -> ShapedGlyph {
        ShapedGlyph {
            id: GlyphId(0),
            position: point(px(x), px(0.)),
            index,
            is_emoji: false,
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
            len: 3,
        }
    }

    /// Four two-byte letters read right to left, each 10px wide, placed the way DirectWrite
    /// places them: the first letter read sits at the right.
    fn right_to_left() -> LineLayout {
        LineLayout {
            width: px(40.),
            len: 8,
            ..make_layout(vec![
                glyph_at(0., 6),
                glyph_at(10., 4),
                glyph_at(20., 2),
                glyph_at(30., 0),
            ])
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
                glyph_at(0., 2),
                glyph_at(10., 0),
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
    fn a_caret_around_latin_letters_inside_right_to_left_text() {
        // "אב cd א" read from the right: the latin letters keep their own order
        let layout = LineLayout {
            width: px(70.),
            len: 10,
            ..make_layout(vec![
                glyph_at(0., 8),
                glyph_at(10., 7),
                glyph_at(20., 5),
                glyph_at(30., 6),
                glyph_at(40., 4),
                glyph_at(50., 2),
                glyph_at(60., 0),
            ])
        };

        assert_eq!(layout.x_for_index(4), px(50.));
        assert_eq!(layout.x_for_index(5), px(20.));
        assert_eq!(layout.x_for_index(6), px(30.));
        assert_eq!(layout.x_for_index(7), px(20.));
        assert_eq!(layout.closest_index_for_x(px(21.)), 5);
        assert_eq!(layout.closest_index_for_x(px(31.)), 6);
    }

    #[test]
    fn wrapped_right_to_left_lines_keep_reading_from_the_right() {
        let layout = right_to_left();
        let lines = layout.bidi_lines(&[WrapBoundary {
            run_ix: 0,
            glyph_ix: 1,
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

        let boundaries = layout.wrap_reading_order("אב גד", px(35.), None, &RefCell::default());
        assert_eq!(
            boundaries.as_slice(),
            &[WrapBoundary {
                run_ix: 0,
                glyph_ix: 3
            }]
        );
    }

    #[test]
    fn a_wrapped_right_to_left_line_places_its_carets_on_every_row() {
        let layout = right_to_left();
        let boundaries = [WrapBoundary {
            run_ix: 0,
            glyph_ix: 1,
        }];
        let line = PlacedLine::new(&layout, &boundaries, px(10.), TextAlign::Right, px(100.));

        // each row is 20px wide and ends at the right of the 100px it is aligned in
        let caret = |index, affinity| line.position_for_index(index, affinity);
        assert_eq!(
            caret(0, WrapAffinity::Upstream),
            Some(point(px(100.), px(0.)))
        );
        assert_eq!(
            caret(4, WrapAffinity::Upstream),
            Some(point(px(80.), px(0.)))
        );
        assert_eq!(
            caret(4, WrapAffinity::Downstream),
            Some(point(px(100.), px(10.)))
        );
        assert_eq!(line.index_for_position(point(px(95.), px(15.))), Ok(4));
        assert_eq!(line.index_for_position(point(px(85.), px(15.))), Ok(6));
        assert_eq!(line.index_for_position(point(px(5.), px(15.))), Err(8));
    }
}
