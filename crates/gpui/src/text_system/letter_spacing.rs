//! CSS-like letter spacing, applied to a line once the platform has shaped it.

use super::{FontRun, line_layout::LineLayout};
use crate::{Pixels, Point};
use gpui_util::collections::FxHashMap;
use smallvec::SmallVec;

/// The runs as the platform knows them, with the letter spacing taken out of their font ids.
pub(super) fn plain_runs(runs: &[FontRun]) -> SmallVec<[FontRun; 1]> {
    runs.iter()
        .map(|run| FontRun {
            font_id: run.font_id.plain(),
            ..*run
        })
        .collect()
}

/// Moves each glyph along by the letter spacing of the characters drawn to its left, and
/// widens the line by all of it. It walks the line in visual order, so right-to-left text
/// spreads apart as left-to-right text does. A cluster shaped into one glyph is spaced once.
pub(super) fn apply_letter_spacing(layout: &mut LineLayout, runs: &[FontRun]) {
    if runs.iter().all(|run| run.font_id.letter_spacing().0 == 0.) {
        return;
    }
    let mut ends = Vec::with_capacity(runs.len());
    let mut end = 0;
    for run in runs {
        end += run.len;
        ends.push((end, layout.font_size * run.font_id.letter_spacing().0));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        FontId, GlyphId, LetterSpacing, point, px,
        text_system::line_layout::{ShapedGlyph, ShapedGlyphs, ShapedRun},
    };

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

    fn glyph_x_positions(layout: &LineLayout) -> Vec<f32> {
        layout.runs[0]
            .glyphs
            .iter()
            .map(|glyph| f32::from(glyph.position.x))
            .collect()
    }

    fn run(len: usize, ems: f32) -> FontRun {
        FontRun {
            len,
            font_id: FontId(7).spaced(LetterSpacing(ems)),
        }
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
    fn spacing_rides_in_the_font_id_and_leaves_it_plain() {
        let spaced = FontId(7).spaced(LetterSpacing(-0.05));
        assert_ne!(spaced, FontId(7));
        assert_eq!(spaced.plain(), FontId(7));
        assert_eq!(spaced.letter_spacing(), LetterSpacing(-0.05));
        assert_eq!(FontId(7).spaced(LetterSpacing(0.)), FontId(7));
    }
}
