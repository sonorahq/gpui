//! Checks how a renderer blurs backdrops that lie over one another.
//!
//! The render tests of each renderer include this file beside `backdrop_test_fixture.rs` as
//! `render_fixture` and hand [`check`] a closure that draws a scene.

use super::render_fixture::save;
use gpui::{
    Backdrop, Bounds, ContentMask, DevicePixels, Hsla, Quad, ScaledPixels, Scene, Size, point, size,
};

const WIDTH: f32 = 480.;
const HEIGHT: f32 = 400.;
/// How many strips each run of a band is made of, and how high one is.
const STRIPS: usize = 40;
const STRIP: f32 = 5.;

/// What a renderer drew of a scene over several frames.
pub(super) struct Drawn {
    /// The image of every frame, in order.
    pub frames: Vec<image::RgbaImage>,
    /// How many runs of backdrops the last frame drew from a kept blur.
    pub reused: usize,
}

/// Checks that runs of backdrops stacked into a band that blurs ever more look as they do when each
/// blurs the frame on its own, and that nothing moves once the band stands still and is kept.
/// `draw` gets a scene, its size, whether to stack the runs and how many frames to draw.
pub(super) fn check(
    mut draw: impl FnMut(&Scene, Size<DevicePixels>, bool, usize) -> anyhow::Result<Drawn>,
) -> anyhow::Result<()> {
    let frame = size(DevicePixels(WIDTH as i32), DevicePixels(HEIGHT as i32));
    let deepening = |run: usize, across: f32| smooth((across - 0.2 * run as f32) / 0.4);
    let veil = |run: usize, across: f32| match run {
        0 => steep(across * 3.),
        _ => steep(across),
    };
    // The band under a page's pinned head and the one under controls over a picture.
    let bands = [
        ("deepening", band(&[3.125, 6.25, 12.5, 25.], deepening), 4),
        ("veil", band(&[5., 15.], veil), 2),
    ];
    for (name, scene, runs) in bands {
        let apart = draw(&scene, frame, false, 1)?.frames.remove(0);
        let Drawn { frames, reused } = draw(&scene, frame, true, 4)?;
        save(&format!("stack_{name}_apart"), &apart)?;
        save(&format!("stack_{name}"), &frames[0])?;

        let widest = widest_difference(&apart, &frames[0]);
        anyhow::ensure!(widest > 0, "{name}: blurred run by run");
        // Stripes of full contrast right at the sharp edge of the band are the worst case.
        anyhow::ensure!(widest <= 20, "{name}: {widest}/255 off");

        // The first frame draws into blur targets nothing has used yet, and an AMD adapter puts a
        // pixel of it a step from where every later frame does.
        let first = widest_difference(&frames[0], &frames[1]);
        anyhow::ensure!(first <= 1, "{name}: a still stack moves by {first}");
        for (index, image) in frames.iter().enumerate().skip(2) {
            anyhow::ensure!(*image == frames[1], "{name}: frame {index} differs");
        }
        anyhow::ensure!(reused == runs, "{name}: {reused} runs of {runs} are kept");
    }
    Ok(())
}

/// A striped page under runs of backdrops with the blurs `sigmas`. `strength` gives the opacity of a
/// strip by its run and by how far up the band it lies, from 0 at the bottom to 1 at the top.
fn band(sigmas: &[f32], strength: impl Fn(usize, f32) -> f32) -> Scene {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(rect(0., 0., WIDTH, HEIGHT), gpui::white()));
    for (index, x) in (0..WIDTH as usize).step_by(30).enumerate() {
        let color = [gpui::red(), gpui::blue(), gpui::green()][index % 3];
        scene.insert_primitive(quad(rect(x as f32, 60., 15., 280.), color));
        scene.insert_primitive(quad(rect(x as f32, 100., 26., 4.), gpui::black()));
    }
    for (run, sigma) in sigmas.iter().enumerate() {
        for strip in 0..STRIPS {
            let opacity = strength(run, 1. - (strip as f32 + 0.5) / STRIPS as f32);
            if opacity > 0. {
                let bounds = rect(0., 40. + STRIP * strip as f32, WIDTH, STRIP);
                scene.insert_primitive(Backdrop {
                    blur: *sigma,
                    opacity,
                    bounds,
                    content_mask: ContentMask { bounds },
                    saturation: 1.,
                    ..Default::default()
                });
            }
        }
    }
    scene.finish();
    scene
}

/// Eases from 0 to 1.
fn smooth(at: f32) -> f32 {
    let at = at.clamp(0., 1.);
    at * at * (3. - 2. * at)
}

/// Rises from 0 to 1, most of it at the start.
fn steep(at: f32) -> f32 {
    1. - (1. - at.clamp(0., 1.)).powf(2.5)
}

/// The most any channel of any pixel differs between two images of one size.
fn widest_difference(a: &image::RgbaImage, b: &image::RgbaImage) -> u8 {
    let channels = a.as_raw().iter().zip(b.as_raw());
    channels.map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0)
}

fn quad(bounds: Bounds<ScaledPixels>, color: Hsla) -> Quad {
    Quad {
        bounds,
        content_mask: ContentMask { bounds },
        background: color.into(),
        ..Default::default()
    }
}

fn rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
    Bounds {
        origin: point(ScaledPixels(x), ScaledPixels(y)),
        size: size(ScaledPixels(width), ScaledPixels(height)),
    }
}
