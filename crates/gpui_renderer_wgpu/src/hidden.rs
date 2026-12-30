//! Finds the parts of large quads that an opaque quad drawn later covers, which need not be drawn,
//! and the parts an opaque quad fills with its colour alone, which need no blending.
//! A window lays its ground, its chrome and its page over one another, each about as large as the
//! window. Nothing here draws or knows a graphics API.

use gpui::{Bounds, PrimitiveBatch, Quad, ScaledPixels, Scene};
use smallvec::{SmallVec, smallvec};

/// The smallest share of the frame a quad fills for its hidden parts to be worth a look, or for it
/// to count as a cover.
const LEAST_SHARE: u32 = 24;
/// The most pieces a quad is drawn in. A cover that would leave more is passed over.
const MOST_PARTS: usize = 6;
/// The most covers kept at a time.
const MOST_COVERS: usize = 16;
/// How much further along its edges a fully smoothed corner reaches than a round one of the same
/// radius, as in `corner_shape` of the shaders, rounded up.
const SMOOTH_REACH: f32 = 0.53;

/// A rectangle of whole device pixels, by its left, top, right and bottom edges.
type Edges = [u32; 4];
/// A rectangle of whole device pixels: left, top, width and height.
pub(crate) type Part = [u32; 4];

/// A large quad that is drawn in parts.
#[derive(Debug, PartialEq)]
pub(crate) struct Covered {
    /// The index of the quad in the scene.
    pub quad: usize,
    /// The parts of the frame it shows its colour in and nothing else, neither edge nor what lies
    /// under it.
    pub filled: SmallVec<[Part; 4]>,
    /// The other parts it still shows in. No two parts share a pixel, and a quad that is hidden
    /// altogether has none of either.
    pub parts: SmallVec<[Part; 4]>,
}

/// Lists the large quads of a frame of `size` that opaque ones drawn after them cover, or that are
/// opaque themselves, by their index, into `covered`. A backdrop reads what lies under it when it
/// is drawn, so only quads drawn before the next backdrop count as covers. What a layer holds is
/// drawn elsewhere and neither covers nor is covered.
pub(crate) fn find(
    scene: &Scene,
    batches: &[PrimitiveBatch],
    size: (u32, u32),
    covered: &mut Vec<Covered>,
) {
    covered.clear();
    let least = size.0 * size.1 / LEAST_SHARE;
    let mut covers: SmallVec<[Edges; MOST_COVERS]> = SmallVec::new();
    for batch in batches.iter().rev() {
        let range = match batch {
            PrimitiveBatch::Backdrops(_) => {
                covers.clear();
                continue;
            }
            PrimitiveBatch::Quads(range) => range.clone(),
            _ => continue,
        };
        if scene.filtered(scene.batch_order(batch)).is_some() {
            continue;
        }
        for index in range.rev() {
            let quad = &scene.quads[index];
            let shown = quad.bounds.intersect(&quad.content_mask.bounds);
            // Nearly every quad of a frame is small, so this one comparison is all it costs.
            if shown.size.width.0 * shown.size.height.0 < least as f32 {
                continue;
            }
            let whole = outward(&shown, size);
            let mut parts: SmallVec<[Edges; 8]> = smallvec![whole];
            for cover in &covers {
                let left: SmallVec<[Edges; 8]> =
                    parts.iter().flat_map(|part| cut(*part, *cover)).collect();
                if left.len() <= MOST_PARTS {
                    parts = left;
                }
            }
            let solid = opaque(quad, size);
            let fill = match area(solid[0]) >= area(solid[1]) {
                true => solid[0],
                false => solid[1],
            };
            let mut filled = SmallVec::new();
            if area(fill) >= least {
                filled = parts
                    .iter()
                    .map(|part| shared(*part, fill))
                    .filter(|part| area(*part) > 0)
                    .map(sized)
                    .collect();
                parts = parts.iter().flat_map(|part| cut(*part, fill)).collect();
            }
            if parts[..] != [whole] {
                covered.push(Covered {
                    quad: index,
                    filled,
                    parts: parts.into_iter().map(sized).collect(),
                });
            }
            for cover in solid {
                if area(cover) >= least && covers.len() < MOST_COVERS {
                    covers.push(cover);
                }
            }
        }
    }
    covered.reverse();
}

/// The rectangles `quad` hides everything under: all of it when it is square, and otherwise a
/// band across it and one down it that keep clear of its corners. Both are empty for a quad that
/// can be seen through.
fn opaque(quad: &Quad, size: (u32, u32)) -> [Edges; 2] {
    const NONE: [Edges; 2] = [[0; 4]; 2];
    if quad.background.as_solid().is_none_or(|color| color.a < 1.) {
        return NONE;
    }
    // A border is drawn over the background and can be anything, so it is left out.
    let widths = quad.border_widths;
    let border = widths
        .top
        .0
        .max(widths.right.0)
        .max(widths.bottom.0)
        .max(widths.left.0);
    let radii = quad.corner_radii;
    let reach = |a: ScaledPixels, b: ScaledPixels| {
        let radius = a.0.max(b.0);
        let corner = match radius > 0. {
            true => radius * (1. + SMOOTH_REACH * quad.corner_smoothing) + 1.,
            false => 0.,
        };
        corner.max(border)
    };
    let (top, bottom) = (
        reach(radii.top_left, radii.top_right),
        reach(radii.bottom_left, radii.bottom_right),
    );
    let (left, right) = (
        reach(radii.top_left, radii.bottom_left),
        reach(radii.top_right, radii.bottom_right),
    );
    let inset = |left: f32, top: f32, right: f32, bottom: f32| {
        let (at, to) = (quad.bounds.origin, quad.bounds.bottom_right());
        let mask = quad.content_mask.bounds;
        inward(
            [
                (at.x.0 + left).max(mask.origin.x.0),
                (at.y.0 + top).max(mask.origin.y.0),
                (to.x.0 - right).min(mask.right().0),
                (to.y.0 - bottom).min(mask.bottom().0),
            ],
            size,
        )
    };
    [
        inset(border, top, border, bottom),
        inset(left, border, right, border),
    ]
}

/// The whole pixels that lie fully within the edges, empty as all zeros.
fn inward([left, top, right, bottom]: [f32; 4], size: (u32, u32)) -> Edges {
    let edges = [
        left.ceil().clamp(0., size.0 as f32) as u32,
        top.ceil().clamp(0., size.1 as f32) as u32,
        right.floor().clamp(0., size.0 as f32) as u32,
        bottom.floor().clamp(0., size.1 as f32) as u32,
    ];
    match area(edges) {
        0 => [0; 4],
        _ => edges,
    }
}

/// The whole pixels `bounds` reaches into.
fn outward(bounds: &Bounds<ScaledPixels>, size: (u32, u32)) -> Edges {
    [
        bounds.origin.x.0.floor().clamp(0., size.0 as f32) as u32,
        bounds.origin.y.0.floor().clamp(0., size.1 as f32) as u32,
        bounds.right().0.ceil().clamp(0., size.0 as f32) as u32,
        bounds.bottom().0.ceil().clamp(0., size.1 as f32) as u32,
    ]
}

fn area([left, top, right, bottom]: Edges) -> u32 {
    right.saturating_sub(left) * bottom.saturating_sub(top)
}

/// The rectangle two share, whose area is zero when they share none.
fn shared(part: Edges, other: Edges) -> Edges {
    [
        part[0].max(other[0]),
        part[1].max(other[1]),
        part[2].min(other[2]),
        part[3].min(other[3]),
    ]
}

fn sized([left, top, right, bottom]: Edges) -> Part {
    [left, top, right - left, bottom - top]
}

/// What is left of `part` without `cover`: a strip above and below it, and what lies beside it
/// between those.
fn cut(part: Edges, cover: Edges) -> SmallVec<[Edges; 4]> {
    let [left, top, right, bottom] = part;
    let shared = shared(part, cover);
    if area(shared) == 0 {
        return smallvec![part];
    }
    [
        [left, top, right, shared[1]],
        [left, shared[1], shared[0], shared[3]],
        [shared[2], shared[1], right, shared[3]],
        [left, shared[3], right, bottom],
    ]
    .into_iter()
    .filter(|edges| area(*edges) > 0)
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Corners, point, size};

    const FRAME: (u32, u32) = (400, 300);

    fn quad(x: f32, y: f32, width: f32, height: f32, color: gpui::Hsla) -> Quad {
        let bounds = Bounds::new(
            point(ScaledPixels(x), ScaledPixels(y)),
            size(ScaledPixels(width), ScaledPixels(height)),
        );
        Quad {
            bounds,
            content_mask: gpui::ContentMask { bounds },
            background: color.into(),
            ..Default::default()
        }
    }

    fn found(quads: impl IntoIterator<Item = Quad>, backdrop_after: Option<usize>) -> Vec<Covered> {
        let mut scene = Scene::default();
        for (index, quad) in quads.into_iter().enumerate() {
            scene.insert_primitive(quad);
            if backdrop_after == Some(index) {
                scene.insert_primitive(gpui::Backdrop {
                    blur: 4.,
                    opacity: 1.,
                    bounds: quad.bounds,
                    content_mask: quad.content_mask,
                    ..Default::default()
                });
            }
        }
        scene.finish();
        let batches: Vec<_> = scene.batches().collect();
        let mut covered = Vec::new();
        find(&scene, &batches, FRAME, &mut covered);
        covered
    }

    #[test]
    fn a_quad_shows_only_beside_the_opaque_ones_over_it() {
        let ground = quad(0., 0., 400., 300., gpui::white());
        let page = quad(100., 40.5, 300., 259.5, gpui::black());
        let side = quad(0., 40., 100., 260., gpui::red());
        let covered = found([ground, side, page], None);
        assert_eq!(covered.len(), 3);
        // The page covers its first row of pixels only in part.
        assert_eq!(covered[0].quad, 0);
        assert_eq!(covered[0].filled[..], [[0, 0, 400, 40], [100, 40, 300, 1]]);
        assert!(covered[0].parts.is_empty());
        assert_eq!(covered[2].filled[..], [[100, 41, 300, 259]]);
        assert_eq!(covered[2].parts[..], [[100, 40, 300, 1]]);
    }

    #[test]
    fn corners_borders_and_clear_quads_cover_nothing_they_let_through() {
        let ground = quad(0., 0., 400., 300., gpui::white());
        let clear = quad(0., 0., 400., 300., gpui::white().opacity(0.99));
        let covered = found([ground, clear], None);
        assert_eq!(covered.len(), 1);
        assert_eq!(covered[0].filled[..], [[0, 0, 400, 300]]);

        let mut round = quad(0., 0., 400., 300., gpui::black());
        round.corner_radii = Corners::all(ScaledPixels(20.));
        round.corner_smoothing = 1.;
        let covered = found([ground, round], None);
        let corner = 32;
        assert_eq!(
            covered[0].filled[..],
            [
                [0, 0, corner, corner],
                [400 - corner, 0, corner, corner],
                [0, 300 - corner, corner, corner],
                [400 - corner, 300 - corner, corner, corner],
            ]
        );
        assert_eq!(covered[1].filled[..], [[corner, 0, 400 - 2 * corner, 300]]);
        assert_eq!(
            covered[1].parts[..],
            [[0, 0, corner, 300], [400 - corner, 0, corner, 300]]
        );

        let mut framed = quad(0., 0., 400., 300., gpui::black());
        framed.border_widths = gpui::Edges::all(ScaledPixels(2.));
        let covered = found([ground, framed], None);
        assert_eq!(covered[0].filled.len(), 4);
        assert_eq!(covered[1].filled[..], [[2, 2, 396, 296]]);
    }

    #[test]
    fn a_backdrop_still_finds_what_it_blurs() {
        let ground = quad(0., 0., 400., 300., gpui::white());
        let page = quad(0., 0., 400., 300., gpui::black());
        let shown = found([ground, page], Some(0));
        assert_eq!(shown[0].filled[..], [[0, 0, 400, 300]]);
        let hidden = found([ground, page], Some(1));
        assert!(hidden[0].filled.is_empty() && hidden[0].parts.is_empty());
    }
}
