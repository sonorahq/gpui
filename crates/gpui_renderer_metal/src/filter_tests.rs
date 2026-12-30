//! Tests of the blurs and layers that are kept, stacked or drawn in part. All of them need a Metal
//! device.

use super::{
    MetalHeadlessRenderer, MetalRenderer, render_fixture,
    render_fixture::rgba,
    tests::{video_frame, video_frame_in},
};
use anyhow::Result;
use gpui::{
    Backdrop, Bounds, ContentMask, Corners, DevicePixels, Filter, Hsla, PaintSurface, Quad,
    ScaledPixels, Scene, Size, point, rgb, size,
};
use objc2_core_video::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;

const FULL: Size<DevicePixels> = Size {
    width: DevicePixels(160),
    height: DevicePixels(160),
};

fn rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
    Bounds::new(
        point(ScaledPixels(x), ScaledPixels(y)),
        size(ScaledPixels(width), ScaledPixels(height)),
    )
}

fn quad(bounds: Bounds<ScaledPixels>, color: impl Into<Hsla>) -> Quad {
    let color = color.into();
    Quad {
        bounds,
        content_mask: ContentMask { bounds },
        background: color.into(),
        ..Quad::default()
    }
}

fn backdrop(bounds: Bounds<ScaledPixels>, blur: f32, opacity: f32) -> Backdrop {
    Backdrop {
        blur,
        opacity,
        bounds,
        content_mask: ContentMask { bounds },
        saturation: 1.,
        ..Backdrop::default()
    }
}

fn scene(
    under: impl IntoIterator<Item = Quad>,
    backdrops: impl IntoIterator<Item = Backdrop>,
) -> Scene {
    let mut scene = Scene::default();
    for quad in under {
        scene.insert_primitive(quad);
    }
    for backdrop in backdrops {
        scene.insert_primitive(backdrop);
    }
    scene.finish();
    scene
}

/// Draws `scenes` one after another with one renderer and returns what `ask` said after each frame
/// next to its image. `prepare` runs after an empty frame of the same size, since the first frame of
/// a size resets what decides about kept blurs.
fn draw<T>(
    prepare: impl FnOnce(&mut MetalRenderer),
    scenes: impl IntoIterator<Item = Scene>,
    size: Size<DevicePixels>,
    ask: impl Fn(&MetalRenderer) -> T,
) -> Result<Vec<(image::RgbaImage, T)>> {
    let mut headless = MetalHeadlessRenderer::new()?;
    let renderer = &mut headless.renderer;
    renderer.render_scene_to_image(&scene([], []), size)?;
    prepare(renderer);
    scenes
        .into_iter()
        .map(|scene| {
            let image = renderer.render_scene_to_image(&scene, size)?;
            Ok((rgba(image), ask(renderer)))
        })
        .collect()
}

/// The image a renderer that has kept nothing draws of `scene`.
fn fresh(scene: Scene) -> Result<image::RgbaImage> {
    Ok(draw(|_| (), [scene], FULL, |_| ())?.remove(0).0)
}

/// The largest difference between two images in one channel.
fn widest(a: &image::RgbaImage, b: &image::RgbaImage) -> u8 {
    let pairs = a.as_raw().iter().zip(b.as_raw());
    pairs.map(|(a, b)| a.abs_diff(*b)).max().unwrap_or_default()
}

#[test]
fn kept_blurs_draw_what_a_fresh_blur_would() -> Result<()> {
    // A narrow blur, a wide one stacked on it and a separate one, over a ground that moves.
    let stacked = |shift: f32| {
        let under = [
            quad(rect(0., 0., 160., 160.), rgb(0x204060)),
            quad(rect(8. + shift, 10., 20., 12.), rgb(0xffc040)),
            quad(rect(40., 74., 8., 12.), rgb(0x40ff80)),
        ];
        let backdrops = [
            backdrop(rect(0., 0., 64., 30.), 2., 0.7),
            backdrop(rect(0., 0., 64., 20.), 9., 0.8),
            backdrop(rect(30., 70., 30., 20.), 4., 1.),
        ];
        scene(under, backdrops)
    };
    let shifts = [0., 0., 0., 0., 5., 5., 5.];
    let frames = draw(
        |_| (),
        shifts.map(stacked),
        FULL,
        |renderer| renderer.kept_backdrops.blurs(),
    )?;
    let blurred: Vec<bool> = frames.iter().map(|(_, blurred)| *blurred).collect();
    assert_eq!(blurred, [true, true, false, false, true, true, false]);
    for (shift, (image, _)) in shifts.into_iter().zip(&frames) {
        let differs = widest(image, &fresh(stacked(shift))?);
        assert_eq!(differs, 0, "a kept blur differs at shift {shift}");
    }
    Ok(())
}

/// The page under the bands of the stack tests, striped in full contrast, and the strips of a band
/// that blurs by `sigmas` over it, each run as strong as `strength` says for its place across.
fn band(sigmas: &[f32], strength: &dyn Fn(usize, f32) -> f32) -> Scene {
    const STRIPS: usize = 40;
    let ground = quad(rect(0., 0., 480., 400.), rgb(0xffffff));
    let stripes = (0..480).step_by(30).enumerate().flat_map(|(index, x)| {
        let color = [rgb(0xff0000), rgb(0x0000ff), rgb(0x00ff00)][index % 3];
        [
            quad(rect(x as f32, 60., 15., 280.), color),
            quad(rect(x as f32, 100., 26., 4.), rgb(0x000000)),
        ]
    });
    let mut strips = Vec::new();
    for (run, sigma) in sigmas.iter().enumerate() {
        for strip in 0..STRIPS {
            let across = 1. - (strip as f32 + 0.5) / STRIPS as f32;
            let opacity = strength(run, across);
            if opacity > 0. {
                let bounds = rect(0., 40. + 5. * strip as f32, 480., 5.);
                strips.push(backdrop(bounds, *sigma, opacity));
            }
        }
    }
    scene(std::iter::once(ground).chain(stripes), strips)
}

/// Runs of backdrops stacked into a band that blurs ever more look as they do when each run blurs
/// the frame on its own, and as they did once the band stands still and is kept.
#[test]
fn stacked_backdrops_look_like_runs_blurred_apart() -> Result<()> {
    let step = |at: f32| at.clamp(0., 1.).powi(2) * (3. - 2. * at.clamp(0., 1.));
    let deepening = move |depth: usize, across: f32| step((across - 0.2 * depth as f32) / 0.4);
    let steep = |across: f32| 1. - (1. - across.clamp(0., 1.)).powf(2.5);
    // The band under a page's pinned head and the one under the fullscreen controls.
    let bands: [(&[f32], &dyn Fn(usize, f32) -> f32); 2] = [
        (&[3.125, 6.25, 12.5, 25.], &deepening),
        (&[5., 15.], &move |run, across| match run {
            0 => steep(across * 3.),
            _ => steep(across),
        }),
    ];
    let frame = size(DevicePixels(480), DevicePixels(400));
    let blurs = |renderer: &MetalRenderer| renderer.kept_backdrops.blurs();
    for (sigmas, strength) in bands {
        let apart = draw(
            |renderer| renderer.kept_backdrops.unstacked = true,
            [band(sigmas, strength)],
            frame,
            blurs,
        )?;
        let still = (0..4).map(|_| band(sigmas, strength));
        let frames = draw(|_| (), still, frame, blurs)?;
        let runs = sigmas.len();
        render_fixture::save(&format!("band_{runs}_apart"), &apart[0].0)?;
        render_fixture::save(&format!("band_{runs}_stacked"), &frames[0].0)?;
        let differs = widest(&apart[0].0, &frames[0].0);
        assert!(differs > 0, "the stack was blurred run by run");
        // Stripes of full contrast right at the sharp edge of the band are the worst case.
        assert!(differs <= 20, "{runs} stacked runs differ by {differs}/255");
        for (index, (image, _)) in frames.iter().enumerate().skip(1) {
            let moved = widest(&frames[0].0, image);
            assert!(
                moved <= 1,
                "frame {index} of a still stack moved by {moved}"
            );
        }
        assert!(!frames[3].1, "a still stack is kept");
    }
    Ok(())
}

/// The pixels of a layer that skip the mask come out as the mask would draw them, up to its faded
/// edges and rounded corners.
#[test]
fn flat_parts_of_layers_draw_what_the_mask_does() -> Result<()> {
    let full = rect(0., 0., 160., 160.);
    let layers = || {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(full, rgb(0x203040)));
        let fades = Filter {
            fade_top: 9.5,
            fade_bottom: 14.,
            fade_right: 6.,
            opacity: 0.7,
            ..Filter::default()
        };
        let blurs = Filter {
            blur: 3.,
            fade_left: 12.,
            ..Filter::default()
        };
        let rounds = Filter {
            clip: rect(20., 100., 60., 40.),
            corners: Corners::all(ScaledPixels(10.)),
            ..Filter::default()
        };
        for (bounds, filter) in [
            (rect(6.5, 6., 90., 70.25), fades),
            (rect(90., 60., 70., 60.), blurs),
            (rect(20., 100., 60., 40.), rounds),
        ] {
            scene.push_filter(bounds, bounds.center(), full, filter);
            for row in 0..10 {
                let color = [rgb(0xffffff), rgb(0xff8040), rgb(0x40c0ff)][row % 3];
                let top = bounds.top().0 + row as f32 * 7.;
                scene.insert_primitive(quad(rect(bounds.left().0, top, 88., 4.), color));
            }
            scene.pop_filter();
        }
        scene.finish();
        scene
    };
    let masked = draw(
        |renderer| renderer.masks_all = true,
        [layers()],
        FULL,
        |_| (),
    )?;
    let differs = widest(&masked[0].0, &fresh(layers())?);
    assert_eq!(differs, 0, "a flat part differs");
    Ok(())
}

#[test]
fn kept_layers_draw_what_a_fresh_blur_would() -> Result<()> {
    let full = rect(0., 0., 160., 160.);
    // Two rows that share a blur, a wider blur, and a layer that only fades and never blurs.
    let rows = |shift: f32| {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(full, rgb(0x203040)));
        let blurred = |blur| Filter {
            blur,
            ..Filter::default()
        };
        let fades = Filter {
            fade_top: 6.,
            ..Filter::default()
        };
        for (bounds, color, filter) in [
            (rect(6., 20. + shift, 24., 6.), 0xffffff, blurred(2.)),
            (rect(6., 30. + shift, 30., 6.), 0xff8040, blurred(2.)),
            (rect(40., 24., 16., 16.), 0x40c0ff, blurred(7.)),
            (rect(4., 50., 40., 10.), 0xc0ff40, fades),
        ] {
            scene.push_filter(full, full.center(), full, filter);
            scene.insert_primitive(quad(bounds, rgb(color)));
            scene.pop_filter();
        }
        scene.finish();
        scene
    };
    let shifts = [0., 0., 0., 1., 3., 3., 3.5, 3.5, 3.5];
    let frames = draw(
        |_| (),
        shifts.map(rows),
        FULL,
        |renderer| {
            (0..4)
                .filter(|group| renderer.kept_layers.reuses(*group))
                .count()
        },
    )?;
    let reused: Vec<usize> = frames.iter().map(|(_, reused)| *reused).collect();
    assert_eq!(reused[..2], [0, 0], "nothing is kept before it stood still");
    assert_eq!(reused[2], 2, "both blurs are kept once they stood still");
    for (shift, (image, _)) in shifts.into_iter().zip(&frames) {
        let differs = widest(image, &fresh(rows(shift))?);
        assert_eq!(differs, 0, "a kept layer differs at shift {shift}");
    }
    Ok(())
}

/// A video draws a new picture without the scene changing, so a blur over one is never kept.
#[test]
fn a_blur_over_a_video_runs_on_every_frame() -> Result<()> {
    let video = video_frame(128);
    let watched = || {
        let bounds = rect(0., 0., 160., 160.);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(bounds, rgb(0x204060)));
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds: rect(20., 20., 100., 100.),
            content_mask: ContentMask { bounds },
            image_buffer: video.clone(),
        });
        scene.insert_primitive(backdrop(rect(40., 40., 60., 60.), 4., 1.));
        scene.finish();
        scene
    };
    let frames = draw(
        |_| (),
        [(); 4].map(|_| watched()),
        FULL,
        |renderer| renderer.kept_backdrops.blurs(),
    )?;
    assert!(
        frames.iter().all(|(_, blurred)| *blurred),
        "a kept blur stood over a video"
    );
    Ok(())
}

/// A frame that fails is never sent to the GPU, so the next one draws from nothing it meant to keep.
#[test]
fn a_failed_frame_keeps_no_blur() -> Result<()> {
    let page = |fails: bool| {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0., 0., 160., 160.), rgb(0x204060)));
        scene.insert_primitive(quad(rect(20., 20., 20., 20.), rgb(0xffc040)));
        scene.insert_primitive(backdrop(rect(10., 10., 60., 60.), 4., 1.));
        if fails {
            // Over the backdrop, so the frame fails after it drew the blur.
            let bounds = rect(30., 30., 16., 16.);
            scene.insert_primitive(PaintSurface {
                order: 0,
                bounds,
                content_mask: ContentMask { bounds },
                image_buffer: video_frame_in(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, 128),
            });
        }
        scene.finish();
        scene
    };
    let mut headless = MetalHeadlessRenderer::new()?;
    let renderer = &mut headless.renderer;
    let first = rgba(renderer.render_scene_to_image(&page(false), FULL)?);
    assert!(renderer.render_scene_to_image(&page(true), FULL).is_err());
    let after = rgba(renderer.render_scene_to_image(&page(false), FULL)?);
    assert!(
        renderer.kept_backdrops.blurs(),
        "a blur came from a failed frame"
    );
    assert_eq!(widest(&first, &after), 0, "the frame after it differs");
    Ok(())
}

/// Prints how long the GPU takes for a page with blurs and layers, with what the renderer saves on
/// them and without. It checks nothing, since a shared machine's times vary.
#[test]
#[ignore = "prints GPU times and checks nothing"]
fn gpu_times() -> Result<()> {
    use objc2_metal::MTLCommandBuffer as _;

    const FRAMES: usize = 60;
    let frame = size(DevicePixels(2560), DevicePixels(1600));
    let full = rect(0., 0., 2560., 1600.);
    let ground = |shift: f32| {
        let rows = (0..40).map(move |row| {
            let color = [rgb(0xff8040), rgb(0x40c0ff), rgb(0x80ff80)][row % 3];
            quad(rect(100. + shift, row as f32 * 40., 1800., 24.), color)
        });
        std::iter::once(quad(full, rgb(0x203040))).chain(rows)
    };
    // Four runs over the top of the page, as under a pinned head.
    let head = |shift: f32| {
        let strips = [3., 6., 12., 25.]
            .into_iter()
            .enumerate()
            .flat_map(|(run, sigma)| {
                (0..20 - 4 * run)
                    .map(move |at| backdrop(rect(0., at as f32 * 12., 2560., 12.), sigma, 0.8))
            });
        scene(ground(shift), strips)
    };
    // A page in a layer that fades at its top, and rows that are blurred as layers.
    let layers = |shift: f32| {
        let mut scene = Scene::default();
        let fades = Filter {
            fade_top: 80.,
            ..Filter::default()
        };
        scene.push_filter(full, full.center(), full, fades);
        for row in ground(shift) {
            scene.insert_primitive(row);
        }
        scene.pop_filter();
        for row in 0..6 {
            let blurs = Filter {
                blur: 2. + row as f32,
                ..Filter::default()
            };
            scene.push_filter(full, full.center(), full, blurs);
            let place = rect(200. + shift, 300. + row as f32 * 120., 1200., 60.);
            scene.insert_primitive(quad(place, rgb(0xffffff)));
            scene.pop_filter();
        }
        scene.finish();
        scene
    };
    let time = |plain: bool, moves: bool, page: &dyn Fn(f32) -> Scene| -> Result<f64> {
        let mut headless = MetalHeadlessRenderer::new()?;
        let renderer = &mut headless.renderer;
        let mut times = Vec::new();
        for index in 0..FRAMES + 10 {
            if index == 1 {
                renderer.kept_backdrops.unstacked = plain;
                renderer.masks_all = plain;
            }
            let shift = match moves {
                true => index as f32,
                false => 0.,
            };
            let command_buffer = renderer.render_scene(&page(shift), frame)?;
            command_buffer.waitUntilCompleted();
            if index >= 10 {
                times.push((command_buffer.GPUEndTime() - command_buffer.GPUStartTime()) * 1000.);
            }
        }
        times.sort_by(f64::total_cmp);
        Ok(times[FRAMES / 2])
    };
    for round in 0..3 {
        for (name, page) in [
            ("head", &head as &dyn Fn(f32) -> Scene),
            ("layers", &layers as &dyn Fn(f32) -> Scene),
        ] {
            println!(
                "round {round} {name}: plain {:.2} ms, moving {:.2} ms, still {:.2} ms",
                time(true, true, page)?,
                time(false, true, page)?,
                time(false, false, page)?,
            );
        }
    }
    Ok(())
}
