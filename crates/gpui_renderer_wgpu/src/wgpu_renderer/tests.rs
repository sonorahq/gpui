use super::*;
use gpui::{
    BorderStyle, ColorSpace, ContentMask, Corners, Edges, Hsla, MonochromeSprite, PathCurve,
    PathPaint, PathTile, Point, PolychromeSprite, Quad, Shadow, Size, SubpixelSprite, Underline,
    linear_color_stop, linear_gradient,
};
#[cfg(target_os = "linux")]
use gpui::{DevicePixels, PlatformHeadlessRenderer, Scene, point};
#[cfg(target_os = "linux")]
use render_fixture::rgba;

#[cfg(target_os = "linux")]
#[path = "../../../gpui/src/backdrop_test_fixture.rs"]
mod render_fixture;

#[cfg(target_os = "linux")]
#[path = "../../../gpui/src/frame_cache/stacks_test_fixture.rs"]
mod stack_fixture;

#[cfg(target_os = "linux")]
fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
    Size {
        width: DevicePixels(width),
        height: DevicePixels(height),
    }
}

#[cfg(target_os = "linux")]
fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
    let bounds = Bounds {
        origin: Point {
            x: x.into(),
            y: y.into(),
        },
        size: Size {
            width: width.into(),
            height: height.into(),
        },
    };
    Quad {
        order: 0,
        border_style: BorderStyle::Solid,
        bounds,
        content_mask: ContentMask { bounds },
        background: color.into(),
        border_color: color,
        corner_radii: Corners::default(),
        border_widths: Edges::default(),
        corner_smoothing: 0.0,
        pad: 0,
    }
}

/// Channels are compared with a small tolerance so the assertions hold across
/// drivers without pinning exact rasterizer output.
#[cfg(target_os = "linux")]
fn assert_pixel(image: &image::RgbaImage, x: u32, y: u32, expected: [u8; 4]) {
    let actual = image.get_pixel(x, y).0;
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(actual, expected)| actual.abs_diff(expected) <= 3),
        "pixel ({x}, {y}) was {actual:?}, expected {expected:?}"
    );
}

#[cfg(target_os = "linux")]
const RED: [u8; 4] = [255, 0, 0, 255];
#[cfg(target_os = "linux")]
const BLUE: [u8; 4] = [0, 0, 255, 255];

#[cfg(all(target_os = "linux", feature = "bench-support"))]
#[test]
fn headless_renderer_measures_each_rendered_frame_on_the_gpu() -> anyhow::Result<()> {
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let Some(profiler) = &renderer.gpu_frame_profiler else {
        assert!(renderer.take_gpu_stats().is_err());
        return Ok(());
    };
    let has_timestamps = profiler.timestamps.is_some();
    let has_pass_statistics = profiler.pass_statistics.is_some();

    let mut quad_scene = Scene::default();
    quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
    quad_scene.finish();

    let mut builder = gpui::PathBuilder::fill();
    builder.move_to(gpui::point(gpui::px(0.), gpui::px(0.)));
    builder.line_to(gpui::point(gpui::px(16.), gpui::px(0.)));
    builder.line_to(gpui::point(gpui::px(16.), gpui::px(16.)));
    builder.close();
    let path = builder.build()?;
    let content_mask = ContentMask {
        bounds: gpui::Bounds {
            origin: gpui::point(gpui::px(0.), gpui::px(0.)),
            size: gpui::size(gpui::px(32.), gpui::px(32.)),
        },
    };
    let mut path_scene = Scene::default();
    path_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
    path_scene.insert_primitive(PaintedPath::new(
        path,
        1.,
        content_mask,
        gpui::blue().into(),
    ));
    path_scene.finish();

    // More frames than one query set holds, to cover adding query sets.
    let frame_count = QueryPool::QUERIES_PER_SET as usize + 3;
    for frame in 0..frame_count {
        let scene = if frame % 2 == 0 {
            &quad_scene
        } else {
            &path_scene
        };
        renderer.render_scene(scene, device_size(32, 32))?;
    }
    renderer.render_scene_to_image(&quad_scene, device_size(32, 32))?;

    let stats = renderer.take_gpu_stats()?;
    let expected_frames = |supported: bool| if supported { frame_count } else { 0 };
    assert_eq!(stats.frame_times.len(), expected_frames(has_timestamps));
    assert_eq!(
        stats.fragment_shader_invocations.len(),
        expected_frames(has_pass_statistics)
    );
    // Invocations are deterministic, and adding a path draws more fragments.
    for (frame, invocations) in stats.fragment_shader_invocations.iter().enumerate() {
        assert_eq!(invocations, &stats.fragment_shader_invocations[frame % 2]);
    }
    if let [quad_frame, path_frame, ..] = stats.fragment_shader_invocations.as_slice() {
        assert!(path_frame > quad_frame && *quad_frame > 0);
    }

    assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_draws_custom_shaders_between_quads() -> anyhow::Result<()> {
    let shader = gpui::Shader::new(gpui::ShaderSource::new(
        "flat",
        "fn shade(input: ShaderInput) -> vec4<f32> { return input.colors[1]; }",
    ))?;
    let bounds = Bounds {
        origin: Point {
            x: 0.0.into(),
            y: 0.0.into(),
        },
        size: Size {
            width: 32.0.into(),
            height: 32.0.into(),
        },
    };
    let instance = |shader: gpui::ShaderId| gpui::ShaderQuad {
        order: 0,
        shader,
        opacity: 1.0,
        time: 0.0,
        bounds,
        content_mask: ContentMask { bounds },
        corner_radii: Corners::all(16.0.into()),
        scale_factor: 1.0,
        pad: [0; 3],
        params: [0.0; 16],
        colors: [[0.0; 4], [0.0, 0.0, 1.0, 1.0], [0.0; 4], [0.0; 4]],
    };

    let mut renderer = WgpuHeadlessRenderer::new()?;
    // Compiled on another thread, the way a window prepares its shaders.
    let custom = &mut renderer.core.resources.pipelines.custom;
    let work = custom.prepare(shader.id()).context("the shader is new")?;
    std::thread::spawn(work)
        .join()
        .map_err(|_| anyhow::anyhow!("preparing the shader panicked"))?;
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 32.0, gpui::red()));
    scene.insert_primitive(instance(shader.id()));
    scene.insert_primitive(solid_quad(24.0, 0.0, 40.0, 32.0, gpui::red()));
    let mut unknown = instance(gpui::ShaderId(u32::MAX));
    unknown.bounds.origin.x = 40.0.into();
    unknown.content_mask.bounds.origin.x = 40.0.into();
    scene.insert_primitive(unknown);
    scene.finish();

    let image = rgba(renderer.render_scene_to_image(&scene, device_size(64, 32))?);
    assert_pixel(&image, 12, 16, BLUE);
    assert_pixel(&image, 1, 1, RED);
    assert_pixel(&image, 28, 16, RED);
    assert_pixel(&image, 56, 16, RED);
    Ok(())
}

/// A scaled layer that holds a custom shader is kept while the shader's time stands still,
/// drawn again once it moves, and looks the same either way.
#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_keeps_layers_of_still_shaders() -> anyhow::Result<()> {
    let shader = gpui::Shader::new(gpui::ShaderSource::new(
        "still",
        "fn shade(input: ShaderInput) -> vec4<f32> {
             return vec4<f32>(input.uv, fract(input.time), 1.0);
         }",
    ))?;
    let area = |x: f32, y: f32, width: f32, height: f32| Bounds {
        origin: point(ScaledPixels(x), ScaledPixels(y)),
        size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
    };
    let frame = area(0., 0., 240., 200.);
    let scene = |time: f32| {
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 240., 200., gpui::white()));
        for (bounds, scale) in [
            (area(20., 10., 40., 30.), 3.),
            (area(180., 150., 30., 30.), 1.),
        ] {
            let filter = gpui::Filter {
                scale,
                fade_top: 4.,
                ..Default::default()
            };
            scene.push_filter(bounds, bounds.center(), frame, filter);
            scene.insert_primitive(gpui::ShaderQuad {
                order: 0,
                shader: shader.id(),
                opacity: 1.,
                time,
                bounds,
                content_mask: ContentMask { bounds },
                corner_radii: Corners::all(ScaledPixels(6.)),
                scale_factor: 1.,
                pad: [0; 3],
                params: [0.; 16],
                colors: [[0.; 4]; 4],
            });
            scene.pop_filter();
        }
        scene.finish();
        scene
    };
    let size = device_size(240, 200);
    for unlifted in [false, true] {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        renderer.core.test.unlifted = unlifted;
        for (time, kept) in [(0.2, 0), (0.2, 0), (0.2, 2), (0.6, 0)] {
            let image = renderer.render_scene_to_image(&scene(time), size)?;
            let fresh = WgpuHeadlessRenderer::new()?.render_scene_to_image(&scene(time), size)?;
            let reused = renderer.core.resources.kept_layers.reused();
            assert_eq!(reused, kept, "unlifted {unlifted}, time {time}");
            assert!(
                image == fresh,
                "unlifted {unlifted}, time {time}: looks the same"
            );
        }
    }
    Ok(())
}

/// A custom shader reads its own globals, so a translucent one blends the same in either
/// alpha mode with a path in the frame moving the renderer's own globals.
#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_blends_translucent_custom_shaders_in_both_alpha_modes() -> anyhow::Result<()> {
    let shader = gpui::Shader::new(gpui::ShaderSource::new(
        "veil",
        "fn shade(input: ShaderInput) -> vec4<f32> { return input.colors[1]; }",
    ))?;
    let bounds = Bounds {
        origin: Point {
            x: 0.0.into(),
            y: 0.0.into(),
        },
        size: Size {
            width: 32.0.into(),
            height: 32.0.into(),
        },
    };
    let mut path = gpui::PathBuilder::fill();
    path.move_to(gpui::point(gpui::px(40.), gpui::px(0.)));
    path.line_to(gpui::point(gpui::px(64.), gpui::px(0.)));
    path.line_to(gpui::point(gpui::px(64.), gpui::px(32.)));
    path.close();
    let path = path.build()?;
    let mask = ContentMask {
        bounds: gpui::Bounds::new(
            gpui::point(gpui::px(0.), gpui::px(0.)),
            gpui::size(gpui::px(64.), gpui::px(32.)),
        ),
    };

    for mut renderer in [
        WgpuHeadlessRenderer::new()?,
        WgpuHeadlessRenderer::new_premultiplied()?,
    ] {
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 32.0, gpui::blue()));
        scene.insert_primitive(gpui::PaintedPath::new(
            path.clone(),
            1.0,
            mask,
            gpui::red().into(),
        ));
        scene.insert_primitive(gpui::ShaderQuad {
            order: 0,
            shader: shader.id(),
            opacity: 1.0,
            time: 0.0,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Corners::default(),
            scale_factor: 1.0,
            pad: [0; 3],
            params: [0.0; 16],
            colors: [[0.0; 4], [1.0, 1.0, 1.0, 0.5], [0.0; 4], [0.0; 4]],
        });
        scene.finish();

        let image = rgba(renderer.render_scene_to_image(&scene, device_size(64, 32))?);
        assert_pixel(&image, 16, 16, [128, 128, 255, 255]);
        assert_pixel(&image, 60, 4, RED);
    }
    Ok(())
}

/// A scene of a white frame with a red square in a layer the composite finishes blurring, at
/// `red` and translated by `drift`, and a blue one in a layer wide enough for a pyramid, at
/// `blue`.
#[cfg(target_os = "linux")]
fn blurred_squares(red: Point<f32>, drift: Point<f32>, blue: Point<f32>) -> Scene {
    let frame = Bounds {
        origin: point(ScaledPixels(0.), ScaledPixels(0.)),
        size: gpui::size(ScaledPixels(96.), ScaledPixels(64.)),
    };
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0.0, 0.0, 96.0, 64.0, gpui::white()));
    for (at, translate, blur, color) in [
        (red, drift, 2.0, gpui::red()),
        (blue, Point::default(), 9.0, gpui::blue()),
    ] {
        let square = Bounds {
            origin: point(ScaledPixels(at.x), ScaledPixels(at.y)),
            size: gpui::size(ScaledPixels(24.), ScaledPixels(24.)),
        };
        let source = square.dilate(ScaledPixels(blur * 3.));
        let filter = gpui::Filter {
            blur,
            translate: point(ScaledPixels(translate.x), ScaledPixels(translate.y)),
            ..Default::default()
        };
        scene.push_filter(source, source.center(), frame, filter);
        scene.insert_primitive(solid_quad(at.x, at.y, 24.0, 24.0, color));
        scene.pop_filter();
    }
    scene.finish();
    scene
}

/// A frame that composites blurred layers from the copies earlier frames kept matches the
/// frame that drew and blurred them, and a layer whose contents moved is drawn again next to
/// one still reused.
#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_reuses_unchanged_blurred_layers() -> anyhow::Result<()> {
    let size = device_size(96, 64);
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let still = blurred_squares(point(12., 20.), Point::default(), point(52., 20.));
    let drawn = renderer.render_scene_to_image(&still, size)?;
    let kept = renderer.render_scene_to_image(&still, size)?;
    assert_eq!(renderer.core.resources.kept_layers.len(), 2);
    let reused = renderer.render_scene_to_image(&still, size)?;
    assert!(
        kept == drawn,
        "a frame that keeps its layers draws them as before"
    );
    assert!(
        reused == drawn,
        "a frame that reuses its layers draws them as before"
    );

    let moved = blurred_squares(point(12., 20.), Point::default(), point(52., 23.));
    let drawn = renderer.render_scene_to_image(&moved, size)?;
    let fresh = WgpuHeadlessRenderer::new()?.render_scene_to_image(&moved, size)?;
    assert!(
        drawn == fresh,
        "a moved layer is drawn again beside a reused one"
    );
    assert_eq!(renderer.core.resources.kept_layers.len(), 1);
    Ok(())
}

/// A blurred layer a clip cuts, whose blur stops at the clip, is drawn the same when a frame
/// composites it from the copy an earlier frame kept.
#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_reuses_a_blurred_layer_a_clip_cuts() -> anyhow::Result<()> {
    let size = device_size(96, 64);
    let clip = Bounds {
        origin: point(ScaledPixels(8.), ScaledPixels(10.)),
        size: gpui::size(ScaledPixels(40.), ScaledPixels(30.)),
    };
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0.0, 0.0, 96.0, 64.0, gpui::white()));
    let square = Bounds {
        origin: point(ScaledPixels(12.), ScaledPixels(14.)),
        size: gpui::size(ScaledPixels(30.), ScaledPixels(30.)),
    };
    let source = square.dilate(ScaledPixels(18.));
    let filter = gpui::Filter {
        blur: 6.0,
        ..Default::default()
    };
    scene.push_filter(source, source.center(), clip, filter);
    scene.insert_primitive(solid_quad(12.0, 14.0, 30.0, 30.0, gpui::red()));
    scene.pop_filter();
    scene.finish();

    let fresh = WgpuHeadlessRenderer::new()?.render_scene_to_image(&scene, size)?;
    let mut renderer = WgpuHeadlessRenderer::new()?;
    for frame in 0..3 {
        let drawn = renderer.render_scene_to_image(&scene, size)?;
        assert!(
            drawn == fresh,
            "frame {frame} draws the cut blur as a fresh one"
        );
    }
    assert_eq!(renderer.core.resources.kept_layers.len(), 1);
    Ok(())
}

/// A layer the composite finishes blurring, moved up or down by whole pixels or translated by
/// a fraction of one, is composited from the copy kept where it stood, exactly as a renderer
/// that never saw it draws it.
#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_reuses_blurred_layers_that_rise() -> anyhow::Result<()> {
    let size = device_size(96, 64);
    let blue = point(52., 20.);
    let mut renderer = WgpuHeadlessRenderer::new()?;
    for scene in [
        blurred_squares(point(12., 20.), point(0., 0.4), blue),
        blurred_squares(point(12., 20.), point(0., 0.7), blue),
    ] {
        renderer.render_scene_to_image(&scene, size)?;
    }
    assert_eq!(renderer.core.resources.kept_layers.len(), 2);
    for (red, drift) in [
        (point(12., 20.), point(0., -0.3)),
        (point(12., 23.), point(0., 0.25)),
        (point(12., 17.), point(0., 0.5)),
    ] {
        let scene = blurred_squares(red, drift, blue);
        let reused = renderer.render_scene_to_image(&scene, size)?;
        let fresh = WgpuHeadlessRenderer::new()?.render_scene_to_image(&scene, size)?;
        assert_eq!(renderer.core.resources.kept_layers.len(), 2);
        assert!(
            reused == fresh,
            "a layer at {red:?} translated by {drift:?} is composited from the kept copy as drawn"
        );
    }
    Ok(())
}

/// A scene of a white frame with a red square at height `top` in a layer blurred by a
/// pyramid that halves twice, clipped at `left`.
#[cfg(target_os = "linux")]
fn pyramid_square(top: f32, left: f32) -> Scene {
    let clip = Bounds {
        origin: point(ScaledPixels(left), ScaledPixels(0.)),
        size: gpui::size(ScaledPixels(320. - left), ScaledPixels(320.)),
    };
    let square = Bounds {
        origin: point(ScaledPixels(140.), ScaledPixels(top)),
        size: gpui::size(ScaledPixels(40.), ScaledPixels(24.)),
    };
    let source = square.dilate(ScaledPixels(27.));
    let filter = gpui::Filter {
        blur: 9.0,
        ..Default::default()
    };
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0.0, 0.0, 320.0, 320.0, gpui::white()));
    scene.push_filter(source, source.center(), clip, filter);
    scene.insert_primitive(solid_quad(140.0, top, 40.0, 24.0, gpui::red()));
    scene.pop_filter();
    scene.finish();
    scene
}

/// A layer blurred by a pyramid is composited from a kept copy once it moves by whole texels
/// of the pyramid's deepest level, and each place it takes on that grid keeps a copy for a
/// few frames, exactly as a renderer that never saw it draws it. A clip that stops the blur
/// at a side changes nothing about that.
#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_reuses_pyramid_blurred_layers_moved_by_whole_texels() -> anyhow::Result<()> {
    let size = device_size(320, 320);
    let reused = |renderer: &WgpuHeadlessRenderer| renderer.core.resources.kept_layers.reused() > 0;
    for left in [0., 150.] {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        // Two places half a texel of the deepest level apart, visited in turn.
        for top in [148., 150., 152., 154.] {
            renderer.render_scene_to_image(&pyramid_square(top, left), size)?;
        }
        assert_eq!(renderer.core.resources.kept_layers.len(), 2);
        for (top, kept) in [(156., true), (162., true), (165., false), (140., true)] {
            let scene = pyramid_square(top, left);
            let drawn = renderer.render_scene_to_image(&scene, size)?;
            let fresh = WgpuHeadlessRenderer::new()?.render_scene_to_image(&scene, size)?;
            assert_eq!(
                reused(&renderer),
                kept,
                "a layer at {top} clipped at {left} reuses a copy only on its grid"
            );
            assert!(
                drawn == fresh,
                "a layer at {top} clipped at {left} is drawn as a fresh renderer draws it"
            );
        }
    }
    Ok(())
}

/// A scene of coloured squares under a frosted bar along the bottom and a frosted panel at
/// the left, with a faded layer reaching under the bar, and a square at `far` well away from
/// both. `inside` moves a square under the bar.
#[cfg(target_os = "linux")]
fn frosted(far: Point<f32>, inside: f32, extra: bool) -> Scene {
    let frame = Bounds {
        origin: point(ScaledPixels(0.), ScaledPixels(0.)),
        size: gpui::size(ScaledPixels(240.), ScaledPixels(200.)),
    };
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0.0, 0.0, 240.0, 200.0, gpui::white()));
    if extra {
        scene.insert_primitive(solid_quad(230.0, 0.0, 4.0, 4.0, gpui::black()));
    }
    scene.insert_primitive(solid_quad(inside, 172.0, 24.0, 20.0, gpui::red()));
    scene.insert_primitive(solid_quad(4.0, 10.0, 20.0, 60.0, gpui::blue()));
    let source = Bounds {
        origin: point(ScaledPixels(60.), ScaledPixels(110.)),
        size: gpui::size(ScaledPixels(60.), ScaledPixels(80.)),
    };
    let fade = gpui::Filter {
        fade_bottom: 20.,
        ..Default::default()
    };
    scene.push_filter(source, source.center(), frame, fade);
    scene.insert_primitive(solid_quad(64.0, 114.0, 40.0, 70.0, gpui::green()));
    scene.pop_filter();
    scene.insert_primitive(solid_quad(far.x, far.y, 16.0, 16.0, gpui::blue()));
    for (bounds, blur) in [
        (
            Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                size: gpui::size(ScaledPixels(40.), ScaledPixels(84.)),
            },
            3.,
        ),
        (
            Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(168.)),
                size: gpui::size(ScaledPixels(240.), ScaledPixels(32.)),
            },
            7.,
        ),
    ] {
        scene.insert_primitive(gpui::Backdrop {
            blur,
            opacity: 1.,
            bounds,
            content_mask: ContentMask { bounds: frame },
            saturation: 1.,
            ..Default::default()
        });
        scene.insert_primitive(solid_quad(
            bounds.origin.x.0 + 4.,
            bounds.origin.y.0 + 4.,
            8.,
            8.,
            gpui::black(),
        ));
    }
    scene.finish();
    scene
}

/// A frame that asks for coarse backdrops blurs a wide backdrop a level shallower on a hardware
/// adapter's path, and the glass still looks like the full blur.
#[cfg(target_os = "linux")]
#[test]
fn coarse_backdrops_blur_a_level_shallower_and_look_alike() -> anyhow::Result<()> {
    const SIGMA: f32 = 24.;
    // High-contrast stripes under the glass differ by 7/255 at most, where Sonora's glass
    // over real rows differs by 2/255.
    let size = device_size(240, 200);
    let bar = Bounds {
        origin: point(ScaledPixels(0.), ScaledPixels(120.)),
        size: gpui::size(ScaledPixels(240.), ScaledPixels(80.)),
    };
    let scene = |coarse: bool| {
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 240.0, 200.0, gpui::white()));
        for (index, x) in (0..240).step_by(30).enumerate() {
            let color = match index % 3 {
                0 => gpui::red(),
                1 => gpui::blue(),
                _ => gpui::green(),
            };
            scene.insert_primitive(solid_quad(x as f32, 100.0, 15.0, 100.0, color));
        }
        scene.insert_primitive(gpui::Backdrop {
            blur: SIGMA,
            opacity: 1.,
            bounds: bar,
            content_mask: ContentMask { bounds: bar },
            saturation: 1.,
            ..Default::default()
        });
        scene.coarse_backdrops = coarse;
        scene.finish();
        scene
    };
    let draw = |coarse: bool| -> anyhow::Result<(image::RgbaImage, bool)> {
        let mut renderer =
            WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, false)?;
        let image = rgba(renderer.render_scene_to_image(&scene(coarse), size)?);
        let blurred = &renderer.core.resources.filter_targets.levels[0];
        Ok((image, blurred.is_some()))
    };
    let (exact, exact_goes_up) = draw(false)?;
    let (coarse, coarse_goes_up) = draw(true)?;
    let (full, shallow) = (SoftBlur::for_sigma(SIGMA), SoftBlur::coarse(SIGMA));
    let levels = |blur: Option<SoftBlur>| blur.map_or(0, |blur| blur.levels);
    assert_eq!(levels(shallow) + 1, levels(full));
    assert!(exact_goes_up, "the full blur passes back up to full size");
    assert!(
        !coarse_goes_up,
        "the coarse blur stops at its deepest level"
    );
    let widest = (0..240)
        .flat_map(|x| (124..196).map(move |y| (x, y)))
        .map(|(x, y)| {
            let (a, b) = (exact.get_pixel(x, y).0, coarse.get_pixel(x, y).0);
            a.iter()
                .zip(b)
                .map(|(a, b)| a.abs_diff(b))
                .max()
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0);
    assert!(
        widest <= 10,
        "coarse glass differs from the full blur by {widest}/255"
    );
    Ok(())
}

/// Leaving out what opaque quads cover changes no pixel, beside their smoothed corners, their
/// edges off the grid and a backdrop that reads what they cover afterwards.
#[cfg(target_os = "linux")]
#[test]
fn hidden_parts_of_quads_leave_no_trace() -> anyhow::Result<()> {
    let size = device_size(400, 300);
    for backdrop in [false, true] {
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 400., 300., gpui::red()));
        scene.insert_primitive(solid_quad(0., 30., 400., 270., gpui::blue()));
        if backdrop {
            let bounds = solid_quad(0., 100., 400., 60., gpui::red()).bounds;
            scene.insert_primitive(gpui::Backdrop {
                blur: 6.,
                opacity: 0.5,
                bounds,
                content_mask: ContentMask { bounds },
                saturation: 1.,
                ..Default::default()
            });
        }
        let mut page = solid_quad(60.5, 30.25, 339.5, 269.75, gpui::green());
        page.corner_radii = Corners::all(ScaledPixels(18.));
        page.corner_smoothing = 1.;
        scene.insert_primitive(page);
        scene.insert_primitive(solid_quad(0., 40., 60.5, 260., gpui::white().opacity(0.5)));
        scene.finish();
        let mut uncut = WgpuHeadlessRenderer::new()?;
        uncut.core.test.uncut = true;
        let mut cut = WgpuHeadlessRenderer::new()?;
        let expected = uncut.render_scene_to_image(&scene, size)?;
        let actual = cut.render_scene_to_image(&scene, size)?;
        assert!(!cut.core.covered.is_empty(), "the ground is covered");
        assert!(
            actual == expected,
            "backdrop {backdrop}: a hidden part showed"
        );
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn stacked_backdrops_look_like_runs_blurred_apart() -> anyhow::Result<()> {
    stack_fixture::check(|scene, size, stacked, frames| {
        let mut renderer =
            WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, false)?;
        renderer.core.test.unstacked = !stacked;
        let frames = (0..frames)
            .map(|_| Ok(rgba(renderer.render_scene_to_image(scene, size)?)))
            .collect::<anyhow::Result<_>>()?;
        let reused = renderer.core.resources.kept_backdrops.reused();
        Ok(stack_fixture::Drawn { frames, reused })
    })
}

/// A scrollbar's thumb that touches only the lightest strips of a band is drawn between its
/// runs, and is whole on top of the band although the band is blurred and drawn as one.
#[cfg(target_os = "linux")]
#[test]
fn a_quad_between_the_runs_of_a_stack_stays_whole() -> anyhow::Result<()> {
    let area = |x: f32, y: f32, width: f32, height: f32| Bounds {
        origin: point(ScaledPixels(x), ScaledPixels(y)),
        size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
    };
    // One is beside every run but the lightest, the other lies over all of them.
    for thumb in [100., 40.] {
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 240., 200., gpui::white()));
        scene.insert_primitive(solid_quad(0., 0., 120., 200., gpui::blue()));
        for (height, blur) in [(120., 3.125), (80., 6.25), (60., 12.5)] {
            let bounds = area(0., 0., 240., height);
            scene.insert_primitive(gpui::Backdrop {
                blur,
                opacity: 1.,
                bounds,
                content_mask: ContentMask { bounds },
                saturation: 1.,
                ..Default::default()
            });
        }
        scene.insert_primitive(solid_quad(220., thumb, 8., 60., gpui::red()));
        scene.finish();
        let mut renderer =
            WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, false)?;
        let image = rgba(renderer.render_scene_to_image(&scene, device_size(240, 200))?);
        for y in [thumb as u32 + 1, thumb as u32 + 58] {
            assert_pixel(&image, 224, y, RED);
        }
    }
    Ok(())
}

/// Targets that hold only the part of the frame their filters need draw what targets of the
/// whole frame draw, for layers that are lifted, drawn in place or scaled, and for backdrops
/// blurred alone, coarsely and over one another.
#[cfg(target_os = "linux")]
#[test]
fn small_targets_draw_what_whole_ones_do() -> anyhow::Result<()> {
    let veiled = |coarse: bool, scale: f32| {
        let mut scene = Scene::default();
        let area = |x: f32, y: f32, width: f32, height: f32| Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
        };
        let frame = area(0., 0., 520., 400.);
        scene.insert_primitive(solid_quad(0., 0., 520., 400., gpui::white()));
        for x in (0..520).step_by(40) {
            scene.insert_primitive(solid_quad(x as f32, 30., 17., 360., gpui::blue()));
        }
        let layer = area(301., 211., 120., 90.);
        let filter = gpui::Filter {
            scale,
            blur: 2.,
            ..Default::default()
        };
        scene.push_filter(layer, layer.center(), frame, filter);
        scene.insert_primitive(solid_quad(311., 221., 60., 50., gpui::red()));
        scene.pop_filter();
        for (bounds, blur) in [
            (area(200., 100., 260., 120.), 5.),
            (area(230., 110., 200., 60.), 15.),
            (area(20., 300., 90., 70.), 24.),
            (area(130., 300., 90., 70.), 3.),
        ] {
            scene.insert_primitive(gpui::Backdrop {
                blur,
                opacity: 0.9,
                bounds,
                content_mask: ContentMask { bounds },
                saturation: 1.2,
                ..Default::default()
            });
        }
        scene.coarse_backdrops = coarse;
        scene.finish();
        scene
    };
    // Layers that fade, round and dim, in the frame or, when `nested`, in a layer around them.
    let edged = |scale: f32, nested: bool| {
        let mut scene = Scene::default();
        let area = |x: f32, y: f32, width: f32, height: f32| Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
        };
        scene.insert_primitive(solid_quad(0., 0., 520., 400., gpui::white()));
        let frame = area(0., 0., 520., 400.);
        if nested {
            let filter = gpui::Filter {
                opacity: 0.8,
                ..Default::default()
            };
            scene.push_filter(frame, frame.center(), frame, filter);
        }
        let faded = gpui::Filter {
            scale,
            opacity: 0.7,
            fade_top: 23.5,
            fade_bottom: 11.,
            fade_right: 40.,
            ..Default::default()
        };
        let rounded = gpui::Filter {
            scale,
            opacity: 0.9,
            clip: area(300., 40., 150., 120.),
            corners: gpui::Corners::all(ScaledPixels(30.)),
            ..Default::default()
        };
        let dimmed = gpui::Filter {
            scale,
            opacity: 0.35,
            ..Default::default()
        };
        for (bounds, clip, filter) in [
            (area(20., 30., 200., 220.), area(0., 0., 520., 400.), faded),
            (
                area(300., 40., 150., 120.),
                area(0., 0., 520., 400.),
                rounded,
            ),
            (
                area(240., 200., 400., 300.),
                area(250.4, 190.3, 201.3, 150.9),
                dimmed,
            ),
        ] {
            scene.push_filter(bounds, bounds.center(), clip, filter);
            for x in (0..520).step_by(24) {
                scene.insert_primitive(solid_quad(x as f32, 0., 13., 400., gpui::blue()));
                scene.insert_primitive(solid_quad(0., x as f32, 520., 5., gpui::red()));
            }
            scene.pop_filter();
        }
        if nested {
            scene.pop_filter();
        }
        scene.finish();
        scene
    };
    let size = device_size(520, 400);
    let scenes = [
        edged(1., false),
        edged(0.9, false),
        edged(2.5, false),
        edged(0.6, true),
        liftable(),
        veiled(false, 1.),
        veiled(false, 1.3),
        veiled(true, 0.8),
        frosted(point(200., 8.), 48., false),
    ];
    for software in [false, true] {
        for unlifted in [false, true] {
            let renderer =
                || WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software);
            let (mut whole, mut small) = (renderer()?, renderer()?);
            whole.core.test.whole = true;
            whole.core.test.unlifted = true;
            small.core.test.unlifted = unlifted;
            for (index, scene) in scenes.iter().enumerate() {
                // The third time a scene is drawn, its layers and backdrops are kept ones.
                for frame in 0..3 {
                    let expected = rgba(whole.render_scene_to_image(scene, size)?);
                    let actual = rgba(small.render_scene_to_image(scene, size)?);
                    let apart = expected.iter().zip(actual.iter());
                    let widest = apart.map(|(a, b)| a.abs_diff(*b)).max();
                    assert!(
                        widest == Some(0),
                        "software {software}, unlifted {unlifted}, scene {index}, \
                         frame {frame}: {widest:?}/255 apart"
                    );
                }
            }
        }
    }
    Ok(())
}

/// An image drawn scaled at a fractional offset keeps its edge, where the linear sampler
/// would otherwise blend in the image the atlas packed next to it.
#[cfg(target_os = "linux")]
#[test]
fn a_moving_image_never_samples_its_neighbour() -> anyhow::Result<()> {
    use gpui::{AtlasKey, AtlasTile, ImageId, RenderImageParams};
    use std::borrow::Cow;

    const SIDE: i32 = 16;
    let mut renderer = WgpuHeadlessRenderer::with_alpha_mode(wgpu::CompositeAlphaMode::Opaque)?;
    let atlas = renderer.sprite_atlas();
    let insert = |id: usize, texel: u8| -> anyhow::Result<AtlasTile> {
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(id),
            frame_index: 0,
        });
        let bytes = vec![texel; (SIDE * SIDE * 4) as usize];
        atlas
            .get_or_insert_with(key, &mut || {
                Ok(Some((device_size(SIDE, SIDE), Cow::Owned(bytes.clone()))))
            })?
            .context("the image gets a tile")
    };
    // The atlas packs the white image first, so the black one lies right beside it.
    insert(1, 0xff)?;
    let black = insert(2, 0x00)?;

    let bounds = Bounds {
        origin: point(ScaledPixels(10.4), ScaledPixels(10.6)),
        size: gpui::size(ScaledPixels(40.), ScaledPixels(40.)),
    };
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 64.0, gpui::black()));
    scene.insert_primitive(PolychromeSprite {
        order: 0,
        corner_smoothing: 0.,
        tile: black,
        grayscale: false.into(),
        opacity: 1.,
        bounds,
        content_mask: ContentMask { bounds },
        corner_radii: Corners::default(),
    });
    scene.finish();
    let image = rgba(renderer.render_scene_to_image(&scene, device_size(64, 64))?);

    let brightest = image
        .pixels()
        .map(|pixel| pixel.0[..3].iter().copied().max().unwrap_or(0))
        .max()
        .unwrap_or(0);
    assert!(
        brightest <= 2,
        "the black image's edge picked up {brightest}/255 from its neighbour"
    );
    Ok(())
}

/// A frame that fails is never sent to the GPU, so the next one draws from nothing it meant
/// to keep.
#[cfg(target_os = "linux")]
#[test]
fn a_failed_frame_keeps_no_blur() -> anyhow::Result<()> {
    let size = device_size(240, 200);
    let mut renderer =
        WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, false)?;
    let page = frosted(point(200., 8.), 48., false);
    let first = renderer.render_scene_to_image(&page, size)?;
    renderer.core.test.fail_frame = true;
    assert!(renderer.render_scene_to_image(&page, size).is_err());
    assert!(renderer.render_scene_to_image(&page, size)? == first);
    Ok(())
}

/// Backdrops over content that did not change sample the blur an earlier frame kept, and
/// match a renderer that blurs it, on the software adapter's blur and the pyramid alike. A
/// change elsewhere keeps the kept blurs, and a change under a backdrop blurs again.
#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_reuses_backdrop_blurs() -> anyhow::Result<()> {
    let size = device_size(240, 200);
    for software in [false, true] {
        let fresh = |scene: &Scene| -> anyhow::Result<gpui::BgraImage> {
            WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?
                .render_scene_to_image(scene, size)
        };
        let mut renderer =
            WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
        let still = frosted(point(200., 8.), 48., false);
        let drawn = renderer.render_scene_to_image(&still, size)?;
        let kept = renderer.render_scene_to_image(&still, size)?;
        let reused = renderer.render_scene_to_image(&still, size)?;
        assert_eq!(renderer.core.resources.kept_backdrops.reused(), 2);
        assert!(drawn == fresh(&still)?, "software {software}: drawn");
        assert!(kept == drawn, "software {software}: kept");
        assert!(reused == drawn, "software {software}: reused");

        let elsewhere = frosted(point(204., 10.), 48., true);
        let reused = renderer.render_scene_to_image(&elsewhere, size)?;
        assert_eq!(renderer.core.resources.kept_backdrops.reused(), 2);
        assert!(
            reused == fresh(&elsewhere)?,
            "software {software}: a change away from the backdrops keeps their blurs"
        );

        let under = frosted(point(204., 10.), 52., true);
        let drawn = renderer.render_scene_to_image(&under, size)?;
        assert_eq!(
            renderer.core.resources.kept_backdrops.reused(),
            1,
            "software {software}: only the panel away from the change keeps its blur"
        );
        assert!(
            drawn == fresh(&under)?,
            "software {software}: a change under the bar blurs it again"
        );
    }
    Ok(())
}

/// A scene of layers that can be lifted: faded and narrowly blurred layers side by side,
/// siblings that merge, a translated blur, and a faded layer holding a blurred and a faded
/// one, with a wide blur that is never lifted beside them.
#[cfg(target_os = "linux")]
fn liftable() -> Scene {
    let frame = Bounds {
        origin: point(ScaledPixels(0.), ScaledPixels(0.)),
        size: gpui::size(ScaledPixels(520.), ScaledPixels(200.)),
    };
    let square = |x: f32, y: f32| Bounds {
        origin: point(ScaledPixels(x), ScaledPixels(y)),
        size: gpui::size(ScaledPixels(20.), ScaledPixels(20.)),
    };
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0.0, 0.0, 520.0, 200.0, gpui::white()));
    let layer = |scene: &mut Scene, at: Bounds<ScaledPixels>, filter: gpui::Filter, color| {
        let source = at.dilate(ScaledPixels(filter.blur * 3. + 1.));
        scene.push_filter(source, source.center(), frame, filter);
        scene.insert_primitive(solid_quad(
            at.origin.x.0,
            at.origin.y.0,
            at.size.width.0,
            at.size.height.0,
            color,
        ));
        scene.pop_filter();
    };
    let blur = |blur: f32| gpui::Filter {
        blur,
        ..Default::default()
    };
    let fade = gpui::Filter {
        fade_top: 6.,
        fade_right: 5.,
        ..Default::default()
    };
    layer(&mut scene, square(8., 8.), fade, gpui::red());
    layer(&mut scene, square(70., 8.), blur(2.), gpui::blue());
    layer(&mut scene, square(140., 8.), blur(1.5), gpui::green());
    layer(&mut scene, square(175., 8.), blur(1.5), gpui::red());
    layer(
        &mut scene,
        square(250., 8.),
        gpui::Filter {
            blur: 2.5,
            translate: point(ScaledPixels(0.), ScaledPixels(0.4)),
            ..Default::default()
        },
        gpui::black(),
    );
    layer(&mut scene, square(440., 8.), blur(9.), gpui::blue());
    let outer = Bounds {
        origin: point(ScaledPixels(10.), ScaledPixels(90.)),
        size: gpui::size(ScaledPixels(140.), ScaledPixels(100.)),
    };
    scene.push_filter(outer, outer.center(), frame, fade);
    scene.insert_primitive(solid_quad(12.0, 92.0, 100.0, 10.0, gpui::green()));
    layer(&mut scene, square(20., 110.), blur(3.), gpui::red());
    layer(&mut scene, square(100., 110.), fade, gpui::blue());
    layer(&mut scene, square(106., 116.), blur(2.), gpui::black());
    scene.insert_primitive(solid_quad(90.0, 150.0, 20.0, 20.0, gpui::red()));
    scene.pop_filter();
    scene.finish();
    scene
}

/// Layers drawn ahead of the frame's passes into the lift target composite exactly as layers
/// drawn in place, both the first time and once the layer cache keeps them.
#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_lifts_layers_exactly() -> anyhow::Result<()> {
    let size = device_size(520, 200);
    let scene = liftable();
    for software in [false, true] {
        let mut drawn =
            WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
        drawn.core.test.unlifted = true;
        let mut lifted =
            WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
        for frame in 0..3 {
            let expected = drawn.render_scene_to_image(&scene, size)?;
            let actual = lifted.render_scene_to_image(&scene, size)?;
            // Once the layer cache keeps the blurred groups, only the plain ones are lifted.
            // The blur over the faded square in the second row goes into the second slot.
            let lifts = &lifted.core.lifts;
            let count = lifts.lifted.len();
            assert!(
                frame > 0 || (count == 8 && lifts.in_slot(1).count() == 1),
                "software {software}: the leaf layers are lifted, {count} of them"
            );
            assert!(
                actual == expected,
                "software {software}, frame {frame}: lifted layers draw as drawn ones"
            );
        }
    }
    Ok(())
}

/// Wide blurs lifted together each stop at their own reach, so one a clip cuts and one it
/// does not draw as they do in place.
#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_lifts_blurs_a_clip_cuts() -> anyhow::Result<()> {
    let size = device_size(360, 120);
    let frame = Bounds {
        origin: point(ScaledPixels(0.), ScaledPixels(0.)),
        size: gpui::size(ScaledPixels(360.), ScaledPixels(120.)),
    };
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0.0, 0.0, 360.0, 120.0, gpui::white()));
    // Two wide blurs, one cut, and a narrow one cut, which cannot fold its pass down.
    for (x, cut, blur) in [(30.0, true, 12.0), (150.0, false, 12.0), (290.0, true, 2.0)] {
        let square = Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(40.)),
            size: gpui::size(ScaledPixels(40.), ScaledPixels(40.)),
        };
        let source = square.dilate(ScaledPixels(blur * 3.));
        let mask = match cut {
            true => square.dilate(ScaledPixels(blur / 2.)),
            false => frame,
        };
        let filter = gpui::Filter {
            blur,
            ..Default::default()
        };
        scene.push_filter(source, source.center(), mask, filter);
        scene.insert_primitive(solid_quad(x, 40.0, 40.0, 40.0, gpui::blue()));
        scene.pop_filter();
    }
    scene.finish();
    for software in [false, true] {
        let mut drawn =
            WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
        drawn.core.test.unlifted = true;
        let mut lifted =
            WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
        let expected = drawn.render_scene_to_image(&scene, size)?;
        let actual = lifted.render_scene_to_image(&scene, size)?;
        assert_eq!(lifted.core.lifts.lifted.len(), 3);
        assert!(
            actual == expected,
            "software {software}: lifted blurs stop where drawn ones do"
        );
    }
    Ok(())
}

/// Wide blurs of different depths share their passes over the blur levels and still draw as
/// each does alone.
#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_lifts_blurs_of_every_depth() -> anyhow::Result<()> {
    let size = device_size(1600, 400);
    let frame = Bounds {
        origin: point(ScaledPixels(0.), ScaledPixels(0.)),
        size: gpui::size(ScaledPixels(1600.), ScaledPixels(400.)),
    };
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0.0, 0.0, 1600.0, 400.0, gpui::white()));
    for (x, blur) in [(80.0, 5.0), (400.0, 10.0), (1000.0, 17.0)] {
        let square = Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(180.)),
            size: gpui::size(ScaledPixels(40.), ScaledPixels(40.)),
        };
        let source = square.dilate(ScaledPixels(blur * 3.));
        let filter = gpui::Filter {
            blur,
            ..Default::default()
        };
        scene.push_filter(source, source.center(), frame, filter);
        scene.insert_primitive(solid_quad(x, 180.0, 40.0, 40.0, gpui::blue()));
        scene.pop_filter();
    }
    scene.finish();
    for software in [false, true] {
        let mut drawn =
            WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
        drawn.core.test.unlifted = true;
        let mut lifted =
            WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
        let expected = drawn.render_scene_to_image(&scene, size)?;
        let actual = lifted.render_scene_to_image(&scene, size)?;
        let mut depths: Vec<usize> = lifted
            .core
            .lifts
            .in_slot(0)
            .filter_map(|lifted| match lifted.lift {
                Lift::Pyramid(pyramid) => Some(pyramid.levels),
                _ => None,
            })
            .collect();
        depths.sort_unstable();
        depths.dedup();
        assert!(
            depths.len() > 1,
            "software {software}: blurs of different depths share a slot, {depths:?}"
        );
        assert!(
            actual == expected,
            "software {software}: lifted blurs draw as drawn ones"
        );
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn headless_renderer_reuses_target_for_same_size() -> anyhow::Result<()> {
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let target_texture = |renderer: &WgpuHeadlessRenderer| {
        renderer
            .render_target
            .as_ref()
            .map(|target| target.texture.clone())
    };

    renderer.render_scene(&Scene::default(), device_size(16, 16))?;
    let first = target_texture(&renderer);
    assert!(first.is_some());

    renderer.render_scene(&Scene::default(), device_size(16, 16))?;
    assert_eq!(target_texture(&renderer), first);

    renderer.render_scene(&Scene::default(), device_size(16, 17))?;
    assert_ne!(target_texture(&renderer), first);
    Ok(())
}

#[test]
fn webgl_shader_is_valid_wgsl_without_storage_buffers() {
    assert!(!WEBGL_SHADERS.contains("var<storage"));
    validate_wgsl(WEBGL_SHADERS, naga::valid::Capabilities::empty());
}

#[test]
fn storage_buffer_shader_is_valid_wgsl() {
    validate_wgsl(STORAGE_BUFFER_SHADERS, naga::valid::Capabilities::empty());
}

#[test]
fn custom_shader_webgl_transport_is_valid_wgsl() {
    let source = format!(
        "{}\n{}\nfn shade(input: ShaderInput) -> vec4<f32> {{ return input.colors[0]; }}",
        gpui::SHADER_PRELUDE,
        include_str!("../custom_shader_webgl.wgsl"),
    );
    assert!(!source.contains("var<storage"));
    validate_wgsl(&source, naga::valid::Capabilities::empty());
    assert_eq!(std::mem::size_of::<gpui::ShaderQuad>(), 13 * 16);
}

#[test]
fn subpixel_storage_buffer_shader_is_valid_wgsl() {
    validate_wgsl(
        SUBPIXEL_STORAGE_BUFFER_SHADERS,
        naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
    );
}

#[test]
fn subpixel_webgl_shader_is_valid_wgsl_without_storage_buffers() {
    assert!(!SUBPIXEL_WEBGL_SHADERS.contains("var<storage"));
    validate_wgsl(
        SUBPIXEL_WEBGL_SHADERS,
        naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
    );
}

fn validate_wgsl(source: &str, capabilities: naga::valid::Capabilities) {
    let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
        .validate(&module)
        .expect("shader should validate");
}

#[test]
fn webgl_record_sizes_match_shader_word_strides() {
    assert_eq!(std::mem::size_of::<Quad>(), 42 * 4);
    assert_eq!(std::mem::size_of::<Shadow>(), 36 * 4);
    assert_eq!(std::mem::size_of::<PathTile>(), 14 * 4);
    assert_eq!(std::mem::size_of::<PathCurve>(), 10 * 4);
    assert_eq!(std::mem::size_of::<PathPaint>(), 28 * 4);
    assert_eq!(std::mem::size_of::<Underline>(), 16 * 4);
    assert_eq!(std::mem::size_of::<MonochromeSprite>(), 28 * 4);
    assert_eq!(std::mem::size_of::<SubpixelSprite>(), 28 * 4);
    assert_eq!(std::mem::size_of::<PolychromeSprite>(), 24 * 4);
    assert_eq!(std::mem::size_of::<MaskParams>(), 32 * 4);
    assert_eq!(std::mem::align_of::<MaskParams>(), 8);
    assert_eq!(std::mem::offset_of!(MaskParams, source_bounds), 0);
    assert_eq!(std::mem::offset_of!(MaskParams, fade_bounds), 16);
    assert_eq!(std::mem::offset_of!(MaskParams, transform_origin), 32);
    assert_eq!(std::mem::offset_of!(MaskParams, translation), 40);
    assert_eq!(std::mem::offset_of!(MaskParams, scale), 48);
    assert_eq!(std::mem::offset_of!(MaskParams, fade_top), 52);
    assert_eq!(std::mem::offset_of!(MaskParams, fade_bottom), 56);
    assert_eq!(std::mem::offset_of!(MaskParams, fade_left), 60);
    assert_eq!(std::mem::offset_of!(MaskParams, fade_right), 64);
    assert_eq!(std::mem::offset_of!(MaskParams, fold_sigma), 68);
    assert_eq!(std::mem::offset_of!(MaskParams, clip), 72);
    assert_eq!(std::mem::offset_of!(MaskParams, corners), 88);
    assert_eq!(std::mem::offset_of!(MaskParams, corner_smoothing), 104);
    assert_eq!(std::mem::offset_of!(MaskParams, dim), 108);
    assert_eq!(std::mem::offset_of!(MaskParams, texture_origin), 112);
    assert_eq!(std::mem::offset_of!(MaskParams, texture_size), 120);
}

#[test]
fn webgl_quad_layout_matches_fixed_decoder() {
    let quad = Quad {
        order: 41,
        border_style: BorderStyle::Dashed,
        bounds: Bounds {
            origin: Point {
                x: 1.0.into(),
                y: 2.0.into(),
            },
            size: Size {
                width: 3.0.into(),
                height: 4.0.into(),
            },
        },
        content_mask: ContentMask {
            bounds: Bounds {
                origin: Point {
                    x: 5.0.into(),
                    y: 6.0.into(),
                },
                size: Size {
                    width: 7.0.into(),
                    height: 8.0.into(),
                },
            },
        },
        background: linear_gradient(
            11.0,
            linear_color_stop(
                Hsla {
                    h: 12.0,
                    s: 13.0,
                    l: 14.0,
                    a: 15.0,
                },
                16.0,
            ),
            linear_color_stop(
                Hsla {
                    h: 17.0,
                    s: 18.0,
                    l: 19.0,
                    a: 20.0,
                },
                21.0,
            ),
        )
        .color_space(ColorSpace::Oklab),
        border_color: Hsla {
            h: 22.0,
            s: 23.0,
            l: 24.0,
            a: 25.0,
        },
        corner_radii: Corners {
            top_left: 26.0.into(),
            top_right: 27.0.into(),
            bottom_right: 28.0.into(),
            bottom_left: 29.0.into(),
        },
        border_widths: Edges {
            top: 30.0.into(),
            right: 31.0.into(),
            bottom: 32.0.into(),
            left: 33.0.into(),
        },
        corner_smoothing: 34.0,
        pad: 0,
    };

    let bytes = unsafe { WgpuRendererCore::instance_bytes(std::slice::from_ref(&quad)) };
    let words: &[u32] = bytemuck::cast_slice(bytes);
    assert_eq!(
        words,
        &[
            41,
            1,
            1.0_f32.to_bits(),
            2.0_f32.to_bits(),
            3.0_f32.to_bits(),
            4.0_f32.to_bits(),
            5.0_f32.to_bits(),
            6.0_f32.to_bits(),
            7.0_f32.to_bits(),
            8.0_f32.to_bits(),
            1,
            1,
            0,
            0,
            0,
            0,
            11.0_f32.to_bits(),
            12.0_f32.to_bits(),
            13.0_f32.to_bits(),
            14.0_f32.to_bits(),
            15.0_f32.to_bits(),
            16.0_f32.to_bits(),
            17.0_f32.to_bits(),
            18.0_f32.to_bits(),
            19.0_f32.to_bits(),
            20.0_f32.to_bits(),
            21.0_f32.to_bits(),
            0,
            22.0_f32.to_bits(),
            23.0_f32.to_bits(),
            24.0_f32.to_bits(),
            25.0_f32.to_bits(),
            26.0_f32.to_bits(),
            27.0_f32.to_bits(),
            28.0_f32.to_bits(),
            29.0_f32.to_bits(),
            30.0_f32.to_bits(),
            31.0_f32.to_bits(),
            32.0_f32.to_bits(),
            33.0_f32.to_bits(),
            34.0_f32.to_bits(),
            0,
        ]
    );
}

#[test]
fn surface_formats_prefer_8_bit_non_srgb_formats() {
    use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgb10a2Unorm, Rgba8Unorm};

    let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgb10a2Unorm, Rgba8Unorm], true);
    assert_eq!(
        chosen,
        Some(SurfaceFormats {
            texture: Rgba8Unorm,
            view: Rgba8Unorm,
        })
    );
    let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgb10a2Unorm], true);
    assert_eq!(
        chosen,
        Some(SurfaceFormats {
            texture: Rgb10a2Unorm,
            view: Rgb10a2Unorm,
        })
    );
    let chosen = SurfaceFormats::choose(&[Bgra8Unorm], false);
    assert_eq!(chosen.map(SurfaceFormats::view_formats), Some(Vec::new()));
    assert_eq!(SurfaceFormats::choose(&[], true), None);
}

#[test]
fn surface_formats_draw_to_srgb_only_surfaces_through_a_non_srgb_view() {
    use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgba8UnormSrgb};

    let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgba8UnormSrgb], true);
    let expected = SurfaceFormats {
        texture: Bgra8UnormSrgb,
        view: Bgra8Unorm,
    };
    assert_eq!(chosen, Some(expected));

    let config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format: expected.texture,
        color_space: wgpu::SurfaceColorSpace::Auto,
        width: 1,
        height: 1,
        present_mode: wgpu::PresentMode::Fifo,
        desired_maximum_frame_latency: 2,
        alpha_mode: wgpu::CompositeAlphaMode::Opaque,
        view_formats: expected.view_formats(),
    };
    assert_eq!(SurfaceFormats::of(&config), expected);

    let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb], false);
    assert_eq!(
        chosen,
        Some(SurfaceFormats {
            texture: Bgra8UnormSrgb,
            view: Bgra8UnormSrgb,
        })
    );
}

#[cfg(target_os = "linux")]
#[test]
fn render_fixture_cases() -> anyhow::Result<()> {
    use gpui::PlatformHeadlessRenderer as _;
    // A software adapter blurs wide backdrops and shows a mirrored frame its own way, so each
    // case runs both ways whichever adapter the tests get.
    for (alpha_mode, suffix) in [
        (wgpu::CompositeAlphaMode::Opaque, ""),
        (wgpu::CompositeAlphaMode::PreMultiplied, ".premultiplied"),
    ] {
        for (software, variant) in [(false, ""), (true, ".software")] {
            let mut renderer = crate::WgpuHeadlessRenderer::with_software(alpha_mode, software)?;
            // llvmpipe blends into an 8-bit target one rounded product at a time, so even a
            // single dual-source mix leaves a veil over a light page a level off in places.
            let adapter = renderer.context.adapter.get_info();
            let known_failures: &[&str] = match adapter.name.contains("llvmpipe") {
                true => &["flat_veil_light"],
                false => &[],
            };
            render_fixture::run(
                &format!("{suffix}{variant}"),
                known_failures,
                |scene, size| renderer.render_scene_to_image(scene, size),
            )?;
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn collapsed_inset_shadow_hole_fills_element() -> anyhow::Result<()> {
    use gpui::{
        Bounds, ContentMask, Corners, DevicePixels, Hsla, PlatformHeadlessRenderer as _,
        ScaledPixels, Scene, Shadow, Size, point, size,
    };

    let mut renderer = crate::WgpuHeadlessRenderer::new()?;
    let viewport = Size::new(DevicePixels(64), DevicePixels(64));
    let full = Bounds::new(
        point(ScaledPixels(0.0), ScaledPixels(0.0)),
        size(ScaledPixels(64.0), ScaledPixels(64.0)),
    );
    let element = Bounds::new(
        point(ScaledPixels(8.0), ScaledPixels(8.0)),
        size(ScaledPixels(48.0), ScaledPixels(48.0)),
    );
    let collapsed_hole = Bounds::new(
        point(ScaledPixels(32.5), ScaledPixels(32.5)),
        size(ScaledPixels(0.0), ScaledPixels(0.0)),
    );
    for blur_radius in [8.0, 0.0] {
        let mut scene = Scene::default();
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(blur_radius),
            bounds: element,
            content_mask: ContentMask { bounds: full },
            corner_radii: Corners::default(),
            color: Hsla {
                h: 0.0,
                s: 1.0,
                l: 0.5,
                a: 1.0,
            },
            shape_bounds: collapsed_hole,
            shape_corner_radii: Corners::default(),
            inset: true.into(),
            element_corner_smoothing: 0.0,
            element_bounds: element,
            element_corner_radii: Corners::default(),
        });
        scene.finish();
        let image = render_fixture::rgba(renderer.render_scene_to_image(&scene, viewport)?);
        for (x, y) in [(32, 32), (20, 20), (44, 44)] {
            let pixel = image.get_pixel(x, y).0;
            assert_eq!(
                pixel,
                [255, 0, 0, 255],
                "collapsed inset shadow (blur={blur_radius}) at ({x},{y}) must fill element"
            );
        }
    }
    Ok(())
}

/// A kept layer or blur that shows an image is drawn again once the image is gone and another
/// one took its place in the atlas.
#[cfg(target_os = "linux")]
#[test]
fn an_image_in_the_place_of_a_removed_one_is_drawn_anew() -> anyhow::Result<()> {
    use gpui::{AtlasKey, AtlasTile, ImageId, RenderImageParams};
    use std::borrow::Cow;

    const SIDE: i32 = 32;
    let size = device_size(96, 96);
    let area = |start: f32, side: f32| Bounds {
        origin: point(ScaledPixels(start), ScaledPixels(start)),
        size: gpui::size(ScaledPixels(side), ScaledPixels(side)),
    };
    let key = |id: usize| {
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(id),
            frame_index: 0,
        })
    };
    for layered in [false, true] {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let atlas = renderer.sprite_atlas();
        let insert = |id: usize, texel: [u8; 4]| -> anyhow::Result<AtlasTile> {
            let bytes = texel.repeat((SIDE * SIDE) as usize);
            atlas
                .get_or_insert_with(key(id), &mut || {
                    Ok(Some((device_size(SIDE, SIDE), Cow::Owned(bytes.clone()))))
                })?
                .context("the image gets a tile")
        };
        let scene = |tile: AtlasTile| {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0.0, 0.0, 96.0, 96.0, gpui::white()));
            let image = PolychromeSprite {
                order: 0,
                corner_smoothing: 0.,
                tile,
                grayscale: false.into(),
                opacity: 1.,
                bounds: area(16., 64.),
                content_mask: ContentMask {
                    bounds: area(16., 64.),
                },
                corner_radii: Corners::default(),
            };
            if layered {
                let filter = gpui::Filter {
                    blur: 2.,
                    ..Default::default()
                };
                let layer = area(8., 80.);
                scene.push_filter(layer, layer.center(), area(0., 96.), filter);
                scene.insert_primitive(image);
                scene.pop_filter();
            } else {
                scene.insert_primitive(image);
                scene.insert_primitive(gpui::Backdrop {
                    blur: 2.,
                    opacity: 1.,
                    bounds: area(16., 64.),
                    content_mask: ContentMask {
                        bounds: area(0., 96.),
                    },
                    saturation: 1.,
                    ..Default::default()
                });
            }
            scene.finish();
            scene
        };
        // Another image keeps the texture alive once the first one is gone.
        insert(1, [0, 0, 0, 255])?;
        let red = scene(insert(2, [0, 0, 255, 255])?);
        for _ in 0..3 {
            let image = rgba(renderer.render_scene_to_image(&red, size)?);
            assert_pixel(&image, 48, 48, RED);
        }
        atlas.remove(&key(2));
        let blue = scene(insert(3, [255, 0, 0, 255])?);
        let image = rgba(renderer.render_scene_to_image(&blue, size)?);
        assert_pixel(&image, 48, 48, BLUE);
    }
    Ok(())
}
