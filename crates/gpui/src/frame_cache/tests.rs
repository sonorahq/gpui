use super::*;
use crate::{
    Backdrop, ContentMask, Filter, Hsla, PrimitiveBatch, Quad, black, point, red, size, white,
};
use std::time::Instant;

const FRAME: (u32, u32) = (640, 480);

fn bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
    Bounds::new(
        point(ScaledPixels(x), ScaledPixels(y)),
        size(ScaledPixels(width), ScaledPixels(height)),
    )
}

/// A renderer that draws nothing. Its atlas holds no texture.
struct NoGpu;

impl Backend for NoGpu {
    fn generation(&self, _: AtlasTextureId) -> Option<u64> {
        None
    }

    fn stacks(&self) -> bool {
        true
    }
}

fn quad(bounds: Bounds<ScaledPixels>, color: Hsla) -> Quad {
    Quad {
        bounds,
        content_mask: ContentMask { bounds },
        background: color.into(),
        ..Default::default()
    }
}

/// Fills `area` of a layer that does `filter` with whatever `contents` paint.
fn layer(
    scene: &mut Scene,
    area: Bounds<ScaledPixels>,
    filter: Filter,
    contents: impl FnOnce(&mut Scene),
) {
    let frame = Bounds::new(Default::default(), extent(FRAME));
    scene.push_filter(area, area.center(), frame, filter);
    contents(scene);
    scene.pop_filter();
}

fn blur(sigma: f32) -> Filter {
    Filter {
        blur: sigma,
        ..Default::default()
    }
}

/// A page with one blurred square whose top edge lies at `top`.
fn blurred_square(top: f32) -> Scene {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(bounds(0., 0., 640., 480.), white()));
    let square = bounds(200., top, 40., 40.);
    layer(&mut scene, square, blur(2.), |scene| {
        scene.insert_primitive(quad(square, red()));
    });
    scene.finish();
    scene
}

/// The window's kept layers and backdrops, each kept under a number of its own, and the turns a
/// frame takes.
#[derive(Default)]
struct Frames {
    walk: LayerWalk,
    layers: KeptLayers<u32>,
    backdrops: KeptBackdrops<u32>,
    drawn: u32,
}

/// What a frame did with a layer or a run of backdrops.
#[derive(Debug, PartialEq)]
enum Did {
    Drew,
    /// Blurred this many runs of backdrops as one.
    Stacked(usize),
    Kept(u32),
    Reused(u32),
    Nothing,
}

impl Frames {
    fn plan(&mut self, scene: &Scene) -> Vec<PrimitiveBatch> {
        let batches: Vec<_> = scene.batches().collect();
        self.drawn += 1;
        self.walk.plan(scene, &batches, 8, FRAME);
        self.layers.plan(scene, &mut self.walk, &NoGpu, FRAME);
        self.backdrops.plan(scene, &batches, &NoGpu, FRAME);
        batches
    }

    /// Draws a frame and tells what it did with each group of layers it closes, in order.
    fn layers(&mut self, scene: &Scene) -> Vec<Did> {
        let batches = self.plan(scene);
        let mut did = Vec::new();
        for index in 0..=batches.len() {
            for step in self.walk.steps(index) {
                did.push(match step {
                    LayerStep::Open(_) => continue,
                    LayerStep::Place(group) => {
                        Did::Reused(*self.layers.kept(group).expect("a copy").texture)
                    }
                    LayerStep::Close(group) => match self.layers.record(group) {
                        Some(record) => {
                            self.layers.keep(record, self.drawn);
                            Did::Kept(self.drawn)
                        }
                        None => Did::Drew,
                    },
                });
            }
        }
        self.layers.finish();
        did
    }

    /// Draws a frame and tells what it did with each run of backdrops, in order. Copies fail when
    /// `copies` is false.
    fn backdrops(&mut self, scene: &Scene, copies: bool) -> Vec<Did> {
        let now = Instant::now();
        let mut did = Vec::new();
        for batch in self.plan(scene) {
            let PrimitiveBatch::Backdrops(range) = batch else {
                continue;
            };
            let turn = match self.backdrops.turn(range.start, now) {
                RunTurn::Skip => Did::Nothing,
                RunTurn::Reuse(kept) => Did::Reused(kept.texture),
                RunTurn::Blur => Did::Drew,
                RunTurn::BlurStack(stack) => Did::Stacked(stack.runs.len()),
            };
            did.push(match self.backdrops.record(range.start) {
                Some(record) if copies => {
                    self.backdrops.keep(record, self.drawn, now);
                    Did::Kept(self.drawn)
                }
                _ => turn,
            });
        }
        did
    }
}

#[test]
fn a_layer_is_kept_once_a_second_frame_draws_it_unchanged() {
    let mut frames = Frames::default();
    let still = blurred_square(100.);
    assert_eq!(frames.layers(&still), [Did::Drew]);
    assert_eq!(frames.layers(&still), [Did::Kept(2)]);
    assert_eq!(frames.layers(&still), [Did::Reused(2)]);
    assert_eq!(frames.layers(&still), [Did::Reused(2)]);
}

#[test]
fn a_kept_layer_follows_whole_pixels_up_and_down() {
    let mut frames = Frames::default();
    for _ in 0..2 {
        frames.layers(&blurred_square(100.));
    }
    assert_eq!(frames.layers(&blurred_square(117.)), [Did::Reused(2)]);
    let kept = frames.layers.kept(0).expect("the copy is in use");
    assert!((100..117).contains(&kept.region.top), "{:?}", kept.region);
    assert_eq!(frames.layers(&blurred_square(117.5)), [Did::Drew]);
}

#[test]
fn a_layer_with_a_backdrop_in_it_is_never_kept() {
    let area = bounds(200., 100., 40., 40.);
    let mut scene = Scene::default();
    layer(&mut scene, area, blur(2.), |scene| {
        scene.insert_primitive(quad(area, red()));
        scene.insert_primitive(glass(area));
    });
    scene.finish();
    let mut frames = Frames::default();
    for _ in 0..4 {
        assert_eq!(frames.layers(&scene), [Did::Drew]);
    }
}

fn glass(area: Bounds<ScaledPixels>) -> Backdrop {
    Backdrop {
        blur: 2.,
        opacity: 1.,
        bounds: area,
        content_mask: ContentMask { bounds: area },
        saturation: 1.,
        ..Default::default()
    }
}

/// A page with a sheet of glass at the bottom, a square under it that starts at `under` and one
/// far above that starts at `above`.
fn frosted(under: f32, above: f32) -> Scene {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(bounds(0., 0., 640., 480.), white()));
    scene.insert_primitive(quad(bounds(under, 420., 20., 20.), red()));
    scene.insert_primitive(quad(bounds(above, 20., 20., 20.), black()));
    scene.insert_primitive(glass(bounds(0., 400., 640., 80.)));
    scene.finish();
    scene
}

#[test]
fn a_blur_is_kept_until_something_under_it_changes() {
    let mut frames = Frames::default();
    assert_eq!(frames.backdrops(&frosted(100., 100.), true), [Did::Drew]);
    assert_eq!(frames.backdrops(&frosted(100., 100.), true), [Did::Kept(2)]);
    assert_eq!(
        frames.backdrops(&frosted(100., 300.), true),
        [Did::Reused(2)],
        "a change elsewhere leaves the blur as it was"
    );
    assert_eq!(frames.backdrops(&frosted(101., 300.), true), [Did::Drew]);
    assert_eq!(frames.backdrops(&frosted(101., 300.), true), [Did::Kept(5)]);
}

#[test]
fn a_copy_that_was_never_made_is_asked_for_again() {
    let mut frames = Frames::default();
    let still = frosted(100., 100.);
    for _ in 0..4 {
        assert_eq!(frames.backdrops(&still, false), [Did::Drew]);
    }
    assert_eq!(frames.backdrops(&still, true), [Did::Kept(5)]);
    assert_eq!(frames.backdrops(&still, true), [Did::Reused(5)]);
}

#[test]
fn glass_that_shows_nothing_blurs_nothing() {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(bounds(0., 0., 640., 480.), white()));
    scene.insert_primitive(glass(bounds(0., 500., 640., 80.)));
    scene.finish();
    let mut frames = Frames::default();
    assert_eq!(frames.backdrops(&scene, true), [Did::Nothing]);
    assert!(!frames.backdrops.blurs());
}

/// A band of three runs of backdrops over one another at the top of a page, over a square that
/// starts at `under`, with a scrollbar's thumb beside it whose top edge lies at `thumb`.
fn band(under: f32, thumb: f32) -> Scene {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(bounds(0., 0., 640., 480.), white()));
    scene.insert_primitive(quad(bounds(under, 20., 20., 20.), red()));
    for (height, sigma) in [(120., 3.125), (80., 6.25), (60., 12.5)] {
        scene.insert_primitive(Backdrop {
            blur: sigma,
            ..glass(bounds(0., 0., 640., height))
        });
    }
    scene.insert_primitive(quad(bounds(620., thumb, 8., 60.), black()));
    scene.finish();
    scene
}

/// The thumb touches only the lightest run, or all of them, and is drawn after them either way.
#[test]
fn runs_over_one_another_blur_as_a_stack() {
    for thumb in [100., 40.] {
        let mut frames = Frames::default();
        assert_eq!(
            frames.backdrops(&band(100., thumb), false),
            [Did::Stacked(3), Did::Nothing, Did::Nothing],
            "the thumb at {thumb}"
        );
    }
}

#[test]
fn a_still_stack_is_kept_run_by_run() {
    let mut frames = Frames::default();
    frames.backdrops(&band(100., 100.), true);
    let kept = [2, 2, 2].map(Did::Kept);
    assert_eq!(frames.backdrops(&band(100., 100.), true), kept);
    let reused = [2, 2, 2].map(Did::Reused);
    assert_eq!(frames.backdrops(&band(100., 100.), true), reused);
    assert_eq!(
        frames.backdrops(&band(101., 100.), true),
        [Did::Stacked(3), Did::Nothing, Did::Nothing],
        "one change under the band blurs all of it again"
    );
}

/// The steps of a whole frame, in order.
fn steps(walk: &LayerWalk, batches: usize) -> Vec<LayerStep> {
    (0..=batches).flat_map(|index| walk.steps(index)).collect()
}

#[test]
fn neighbours_with_the_same_filter_share_a_target() {
    let mut scene = Scene::default();
    for row in 0..3 {
        let area = bounds(20., 20. + 40. * row as f32, 200., 30.);
        layer(&mut scene, area, blur(2.), |scene| {
            scene.insert_primitive(quad(area, red()));
        });
    }
    let last = bounds(20., 140., 200., 30.);
    layer(&mut scene, last, blur(3.), |scene| {
        scene.insert_primitive(quad(last, red()));
    });
    scene.finish();
    let batches: Vec<_> = scene.batches().collect();
    let mut walk = LayerWalk::default();
    walk.plan(&scene, &batches, 8, FRAME);
    assert_eq!(walk.groups()[0].layers.as_slice(), [0, 1, 2]);
    assert!(walk.groups()[0].clip.bottom() >= ScaledPixels(130.));
    assert_eq!(
        steps(&walk, batches.len()),
        [
            LayerStep::Open(0),
            LayerStep::Close(0),
            LayerStep::Open(1),
            LayerStep::Close(1)
        ]
    );
}

#[test]
fn placing_a_group_leaves_out_what_it_holds() {
    let (outer, inner) = (bounds(20., 20., 200., 200.), bounds(40., 40., 50., 50.));
    let mut scene = Scene::default();
    scene.insert_primitive(quad(bounds(0., 0., 640., 480.), white()));
    layer(&mut scene, outer, blur(2.), |scene| {
        scene.insert_primitive(quad(outer, red()));
        layer(scene, inner, blur(4.), |scene| {
            scene.insert_primitive(quad(inner, black()));
        });
    });
    scene.finish();
    let batches: Vec<_> = scene.batches().collect();
    let mut walk = LayerWalk::default();
    walk.plan(&scene, &batches, 8, FRAME);
    assert_eq!(
        steps(&walk, batches.len()),
        [
            LayerStep::Open(0),
            LayerStep::Open(1),
            LayerStep::Close(1),
            LayerStep::Close(0)
        ]
    );
    assert!(walk.holds_group(0) && !walk.holds_group(1));

    walk.place(|group| group == 0);
    assert_eq!(steps(&walk, batches.len()), [LayerStep::Place(0)]);
    let left_out: Vec<_> = (0..batches.len())
        .map(|index| walk.leaves_out(index))
        .collect();
    assert_eq!(left_out.first(), Some(&false), "the page is drawn");
    assert!(left_out[1..].iter().all(|left_out| *left_out));
}

#[test]
fn a_layer_nested_too_deep_is_drawn_into_the_one_around_it() {
    let (outer, inner) = (bounds(20., 20., 200., 200.), bounds(40., 40., 50., 50.));
    let mut scene = Scene::default();
    layer(&mut scene, outer, blur(2.), |scene| {
        layer(scene, inner, blur(4.), |scene| {
            scene.insert_primitive(quad(inner, black()));
        });
    });
    scene.finish();
    let batches: Vec<_> = scene.batches().collect();
    let mut walk = LayerWalk::default();
    walk.plan(&scene, &batches, 1, FRAME);
    assert_eq!(walk.inside(0), Some(0));
    assert_eq!(
        steps(&walk, batches.len()),
        [LayerStep::Open(0), LayerStep::Close(0)]
    );
}
