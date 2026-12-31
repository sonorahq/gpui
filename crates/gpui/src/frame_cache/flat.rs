//! Works out which pixels of a layer's composite need none of its mask, so a renderer can draw
//! them with a cheaper shader.

use super::Texels;
use crate::{Bounds, LayerEffect, ScaledPixels};

/// The pixels of a layer without rounded corners which nothing fades, as they land in the frame.
/// They show source pixels inside both areas of `within`, and `fade` is the area the layer's edges
/// fade along. For a layer that is neither scaled nor moved each shows one texel of the layer, and
/// for any other a bilinear tap. `None` when there are no such pixels or the layer shrinks below
/// half its size, where a pixel takes more than one tap.
pub fn flat_part(
    layer: &LayerEffect,
    within: [Bounds<ScaledPixels>; 2],
    fade: Bounds<ScaledPixels>,
) -> Option<Texels> {
    let filter = &layer.filter;
    if filter.rounds() || filter.scale < 0.5 {
        return None;
    }
    let source = within[0].intersect(&within[1]);
    let (around, moved) = (layer.transform_origin, filter.translate);
    let (left, right) = flat_span(
        [source.left(), source.right()],
        [fade.left(), fade.right()],
        [filter.fade_left, filter.fade_right],
        |at| around.x + (at - around.x) * filter.scale + moved.x,
        filter.transforms(),
    )?;
    let (top, bottom) = flat_span(
        [source.top(), source.bottom()],
        [fade.top(), fade.bottom()],
        [filter.fade_top, filter.fade_bottom],
        |at| around.y + (at - around.y) * filter.scale + moved.y,
        filter.transforms(),
    )?;
    Some(Texels::new(left, top, right - left, bottom - top))
}

/// The whole pixels of the frame between the `source` edges, clear of what fades in from the
/// `fade` edges by as much as `fades`. Those of a layer that is `transformed` are where `land` puts
/// them, kept clear of the texels a bilinear tap past an edge would read.
fn flat_span(
    source: [ScaledPixels; 2],
    fade: [ScaledPixels; 2],
    fades: [f32; 2],
    land: impl Fn(ScaledPixels) -> ScaledPixels,
    transformed: bool,
) -> Option<(u32, u32)> {
    let [mut start, mut end] = source;
    if fades[0] > 0. {
        start = start.max(fade[0] + ScaledPixels(fades[0]));
    }
    if fades[1] > 0. {
        end = end.min(fade[1] - ScaledPixels(fades[1]));
    }
    if transformed {
        const TAP: ScaledPixels = ScaledPixels(1.);
        start = land(start + TAP) + TAP;
        end = land(end - TAP) - TAP;
    }
    let (start, end) = (start.0.ceil().max(0.) as u32, end.0.floor().max(0.) as u32);
    (start < end).then_some((start, end))
}
