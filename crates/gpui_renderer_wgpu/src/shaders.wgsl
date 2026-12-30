/* Functions useful for debugging:

// A heat map color for debugging (blue -> cyan -> green -> yellow -> red).
fn heat_map_color(value: f32, minValue: f32, maxValue: f32, position: vec2<f32>) -> vec4<f32> {
    // Normalize value to 0-1 range
    let t = clamp((value - minValue) / (maxValue - minValue), 0.0, 1.0);

    // Heat map color calculation
    let r = t * t;
    let g = 4.0 * t * (1.0 - t);
    let b = (1.0 - t) * (1.0 - t);
    let heat_color = vec3<f32>(r, g, b);

    // Create a checkerboard pattern (black and white)
    let sum = floor(position.x / 3) + floor(position.y / 3);
    let is_odd = fract(sum * 0.5); // 0.0 for even, 0.5 for odd
    let checker_value = is_odd * 2.0; // 0.0 for even, 1.0 for odd
    let checker_color = vec3<f32>(checker_value);

    // Determine if value is in range (1.0 if in range, 0.0 if out of range)
    let in_range = step(minValue, value) * step(value, maxValue);

    // Mix checkerboard and heat map based on whether value is in range
    let final_color = mix(checker_color, heat_color, in_range);

    return vec4<f32>(final_color, 1.0);
}

*/

// Contrast and gamma correction adapted from https://github.com/microsoft/terminal/blob/1283c0f5b99a2961673249fa77c6b986efb5086c/src/renderer/atlas/dwrite.hlsl
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.
fn color_brightness(color: vec3<f32>) -> f32 {
    // REC. 601 luminance coefficients for perceived brightness
    return dot(color, vec3<f32>(0.30, 0.59, 0.11));
}

fn light_on_dark_contrast(enhancedContrast: f32, color: vec3<f32>) -> f32 {
    let brightness = color_brightness(color);
    let multiplier = saturate(4.0 * (0.75 - brightness));
    return enhancedContrast * multiplier;
}

fn enhance_contrast(alpha: f32, k: f32) -> f32 {
    return alpha * (k + 1.0) / (alpha * k + 1.0);
}

fn enhance_contrast3(alpha: vec3<f32>, k: f32) -> vec3<f32> {
    return alpha * (k + 1.0) / (alpha * k + 1.0);
}

fn apply_alpha_correction(a: f32, b: f32, g: vec4<f32>) -> f32 {
    let brightness_adjustment = g.x * b + g.y;
    let correction = brightness_adjustment * a + (g.z * b + g.w);
    return a + a * (1.0 - a) * correction;
}

fn apply_alpha_correction3(a: vec3<f32>, b: vec3<f32>, g: vec4<f32>) -> vec3<f32> {
    let brightness_adjustment = g.x * b + g.y;
    let correction = brightness_adjustment * a + (g.z * b + g.w);
    return a + a * (1.0 - a) * correction;
}

fn apply_contrast_and_gamma_correction(sample: f32, color: vec3<f32>, enhanced_contrast_factor: f32, gamma_ratios: vec4<f32>) -> f32 {
    let enhanced_contrast = light_on_dark_contrast(enhanced_contrast_factor, color);
    let brightness = color_brightness(color);

    let contrasted = enhance_contrast(sample, enhanced_contrast);
    return apply_alpha_correction(contrasted, brightness, gamma_ratios);
}

fn apply_contrast_and_gamma_correction3(sample: vec3<f32>, color: vec3<f32>, enhanced_contrast_factor: f32, gamma_ratios: vec4<f32>) -> vec3<f32> {
    let enhanced_contrast = light_on_dark_contrast(enhanced_contrast_factor, color);

    let contrasted = enhance_contrast3(sample, enhanced_contrast);
    return apply_alpha_correction3(contrasted, color, gamma_ratios);
}

struct GlobalParams {
    viewport_size: vec2<f32>,
    path_paint_base: u32,
    path_curve_base: u32,
    depth_scale: f32,
    quad_count: u32,
    premultiplied_alpha: u32,
    // How many times smaller than the frame the sampled texture is.
    source_shrink: f32,
    // The texel of the frame the target's first texel holds, and the one the sampled texture's
    // does, each in texels of its own.
    origin: vec2<f32>,
    source_origin: vec2<f32>,
}

struct GammaParams {
    gamma_ratios: vec4<f32>,
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> globals: GlobalParams;
@group(0) @binding(1) var<uniform> gamma_params: GammaParams;
@group(2) @binding(0) var t_sprite: texture_2d<f32>;
@group(2) @binding(1) var s_sprite: sampler;

const M_PI_F: f32 = 3.1415926;
// How much further along each edge a fully smoothed corner starts than a round one, as a share
// of its radius. The same as `SQUIRCLE_REACH` in gpui.
const SQUIRCLE_REACH: f32 = 0.528665;
const GRAYSCALE_FACTORS: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

const SIMPLE_PRIMITIVE_FLAG: u32 = 0x80000000u;

struct Bounds {
    origin: vec2<f32>,
    size: vec2<f32>,
}

struct Corners {
    top_left: f32,
    top_right: f32,
    bottom_right: f32,
    bottom_left: f32,
}

fn corners_to_vec4(corners: Corners) -> vec4<f32> {
    return vec4<f32>(corners.top_left, corners.top_right, corners.bottom_right,
        corners.bottom_left);
}

fn vec4_to_corners(corners: vec4<f32>) -> Corners {
    return Corners(corners.x, corners.y, corners.z, corners.w);
}

struct Edges {
    top: f32,
    right: f32,
    bottom: f32,
    left: f32,
}

struct Hsla {
    h: f32,
    s: f32,
    l: f32,
    a: f32,
}

struct LinearColorStop {
    color: Hsla,
    percentage: f32,
}

struct Background {
    // 0u is Solid
    // 1u is LinearGradient
    // 2u is PatternSlash
    // 3u is Checkerboard
    tag: u32,
    // 0u is sRGB color
    // 1u is Oklab color
    color_space: u32,
    solid: Hsla,
    gradient_angle_or_pattern_height: f32,
    colors: array<LinearColorStop, 2>,
    pad: u32,
}

struct AtlasTextureId {
    index: u32,
    kind: u32,
}

struct AtlasBounds {
    origin: vec2<i32>,
    size: vec2<i32>,
}

struct AtlasTile {
    texture_id: AtlasTextureId,
    tile_id: u32,
    padding: u32,
    bounds: AtlasBounds,
}

struct TransformationMatrix {
    rotation_scale: mat2x2<f32>,
    translation: vec2<f32>,
}

// Where a pixel of the target lies in the frame, in the target's own texels. A target can hold
// only part of the frame.
fn frame_point(position: vec4<f32>) -> vec2<f32> {
    return position.xy + globals.origin;
}

fn to_device_position_impl(position: vec2<f32>) -> vec4<f32> {
    let device_position = position / globals.viewport_size * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    return vec4<f32>(device_position, 0.0, 1.0);
}

fn to_device_position(unit_vertex: vec2<f32>, bounds: Bounds) -> vec4<f32> {
    let position = unit_vertex * vec2<f32>(bounds.size) + bounds.origin;
    return to_device_position_impl(position);
}

fn to_device_position_transformed(unit_vertex: vec2<f32>, bounds: Bounds, transform: TransformationMatrix) -> vec4<f32> {
    let position = unit_vertex * vec2<f32>(bounds.size) + bounds.origin;
    //Note: Rust side stores it as row-major, so transposing here
    let transformed = transpose(transform.rotation_scale) * position + transform.translation;
    return to_device_position_impl(transformed);
}

fn to_tile_position(unit_vertex: vec2<f32>, tile: AtlasTile) -> vec2<f32> {
  let atlas_size = vec2<f32>(textureDimensions(t_sprite, 0));
  return (vec2<f32>(tile.bounds.origin) + unit_vertex * vec2<f32>(tile.bounds.size)) / atlas_size;
}

fn distance_from_clip_rect_impl(position: vec2<f32>, clip_bounds: Bounds) -> vec4<f32> {
    let tl = position - clip_bounds.origin;
    let br = clip_bounds.origin + clip_bounds.size - position;
    return vec4<f32>(tl.x, br.x, tl.y, br.y);
}

// The device pixels `bounds` reach into: the bounds grown out to whole pixels, so an edge that
// falls between pixels still draws the pixel it partly covers. Bounds on the pixel grid stay as
// they are.
fn pixel_cover(bounds: Bounds) -> Bounds {
    var cover: Bounds;
    cover.origin = floor(bounds.origin);
    cover.size = ceil(bounds.origin + bounds.size) - cover.origin;
    return cover;
}

// How much of the pixel centred on `position` the bounds cover: 1 inside them, and the share
// left where an edge falls through the pixel.
fn pixel_coverage(position: vec2<f32>, bounds: Bounds) -> f32 {
    let near = max(position - 0.5, bounds.origin);
    let far = min(position + 0.5, bounds.origin + bounds.size);
    let overlap = clamp(far - near, vec2<f32>(0.0), vec2<f32>(1.0));
    return overlap.x * overlap.y;
}

fn distance_from_clip_rect_transformed(unit_vertex: vec2<f32>, bounds: Bounds, clip_bounds: Bounds, transform: TransformationMatrix) -> vec4<f32> {
    let position = unit_vertex * vec2<f32>(bounds.size) + bounds.origin;
    let transformed = transpose(transform.rotation_scale) * position + transform.translation;
    return distance_from_clip_rect_impl(transformed, clip_bounds);
}

struct ClippedVertex {
    position: vec2<f32>,
    // The corner as a fraction of the original bounds.
    unit_vertex: vec2<f32>,
}

fn clip_to_mask(unit_vertex: vec2<f32>, bounds: Bounds, mask: Bounds) -> ClippedVertex {
    let origin = max(bounds.origin, mask.origin);
    let corner = min(bounds.origin + bounds.size, mask.origin + mask.size);
    let size = max(corner - origin, vec2<f32>(0.0));

    var result: ClippedVertex;
    result.position = origin + unit_vertex * size;
    result.unit_vertex = (result.position - bounds.origin) / bounds.size;
    return result;
}

// https://gamedev.stackexchange.com/questions/92015/optimized-linear-to-srgb-glsl
fn srgb_to_linear(srgb: vec3<f32>) -> vec3<f32> {
    let cutoff = srgb < vec3<f32>(0.04045);
    let higher = pow((srgb + vec3<f32>(0.055)) / vec3<f32>(1.055), vec3<f32>(2.4));
    let lower = srgb / vec3<f32>(12.92);
    return select(higher, lower, cutoff);
}

fn srgb_to_linear_component(a: f32) -> f32 {
    let cutoff = a < 0.04045;
    let higher = pow((a + 0.055) / 1.055, 2.4);
    let lower = a / 12.92;
    return select(higher, lower, cutoff);
}

fn linear_to_srgb(linear: vec3<f32>) -> vec3<f32> {
    let cutoff = linear < vec3<f32>(0.0031308);
    let higher = vec3<f32>(1.055) * pow(linear, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    let lower = linear * vec3<f32>(12.92);
    return select(higher, lower, cutoff);
}

/// Convert a linear color to sRGBA space.
fn linear_to_srgba(color: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(linear_to_srgb(color.rgb), color.a);
}

/// Convert a sRGBA color to linear space.
fn srgba_to_linear(color: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(srgb_to_linear(color.rgb), color.a);
}

/// Hsla to sRGBA conversion.
fn hsla_to_rgba(hsla: Hsla) -> vec4<f32> {
    let h = hsla.h * 6.0; // Now, it's an angle but scaled in [0, 6) range
    let s = hsla.s;
    let l = hsla.l;
    let a = hsla.a;

    let c = (1.0 - abs(2.0 * l - 1.0)) * s;
    let x = c * (1.0 - abs(h % 2.0 - 1.0));
    let m = l - c / 2.0;
    var color = vec3<f32>(m);

    if (h >= 0.0 && h < 1.0) {
        color.r += c;
        color.g += x;
    } else if (h >= 1.0 && h < 2.0) {
        color.r += x;
        color.g += c;
    } else if (h >= 2.0 && h < 3.0) {
        color.g += c;
        color.b += x;
    } else if (h >= 3.0 && h < 4.0) {
        color.g += x;
        color.b += c;
    } else if (h >= 4.0 && h < 5.0) {
        color.r += x;
        color.b += c;
    } else {
        color.r += c;
        color.b += x;
    }

    return vec4<f32>(color, a);
}

/// Convert a linear sRGB to Oklab space.
/// Reference: https://bottosson.github.io/posts/oklab/#converting-from-linear-srgb-to-oklab
fn linear_srgb_to_oklab(color: vec4<f32>) -> vec4<f32> {
	let l = 0.4122214708 * color.r + 0.5363325363 * color.g + 0.0514459929 * color.b;
	let m = 0.2119034982 * color.r + 0.6806995451 * color.g + 0.1073969566 * color.b;
	let s = 0.0883024619 * color.r + 0.2817188376 * color.g + 0.6299787005 * color.b;

	let l_ = pow(l, 1.0 / 3.0);
	let m_ = pow(m, 1.0 / 3.0);
	let s_ = pow(s, 1.0 / 3.0);

	return vec4<f32>(
		0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
		1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
		0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
		color.a
	);
}

/// Convert an Oklab color to linear sRGB space.
fn oklab_to_linear_srgb(color: vec4<f32>) -> vec4<f32> {
	let l_ = color.r + 0.3963377774 * color.g + 0.2158037573 * color.b;
	let m_ = color.r - 0.1055613458 * color.g - 0.0638541728 * color.b;
	let s_ = color.r - 0.0894841775 * color.g - 1.2914855480 * color.b;

	let l = l_ * l_ * l_;
	let m = m_ * m_ * m_;
	let s = s_ * s_ * s_;

	return vec4<f32>(
		4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
		-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
		-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
		color.a
	);
}

fn over(below: vec4<f32>, above: vec4<f32>) -> vec4<f32> {
    let alpha = above.a + below.a * (1.0 - above.a);
    let premultiplied = above.rgb * above.a + below.rgb * below.a * (1.0 - above.a);
    return vec4<f32>(premultiplied / select(alpha, 1.0, alpha == 0.0), alpha);
}

// Selects corner radius based on quadrant.
fn pick_corner_radius(center_to_point: vec2<f32>, radii: Corners) -> f32 {
    if (center_to_point.x < 0.0) {
        if (center_to_point.y < 0.0) {
            return radii.top_left;
        } else {
            return radii.bottom_left;
        }
    } else {
        if (center_to_point.y < 0.0) {
            return radii.top_right;
        } else {
            return radii.bottom_right;
        }
    }
}

// Signed distance of the point to the quad's border - positive outside the
// border, and negative inside.
//
// See comments on similar code using `quad_sdf_impl` in `fs_quad` for
// explanation.
fn quad_sdf(point: vec2<f32>, bounds: Bounds, corner_radii: Corners, corner_smoothing: f32) -> f32 {
    let half_size = bounds.size / 2.0;
    let center = bounds.origin + half_size;
    let center_to_point = point - center;
    let corner = corner_shape(pick_corner_radius(center_to_point, corner_radii), corner_smoothing,
        half_size);
    let corner_to_point = abs(center_to_point) - half_size;
    let corner_center_to_point = corner_to_point + corner.x;
    return quad_sdf_impl(corner_center_to_point, corner.x, corner.y);
}

// The shape of a corner of `radius` smoothed by `smoothing`: how far along each edge it starts,
// and the exponent of the superellipse it follows, 2 for a circular arc. The exponent is picked
// so that the corner crosses its diagonal where a round corner of `radius` would, which keeps
// it the same size to the eye. A corner with no room to reach further stays round.
fn corner_shape(radius: f32, smoothing: f32, half_size: vec2<f32>) -> vec2<f32> {
    if (smoothing <= 0.0 || radius <= 0.0) {
        return vec2<f32>(radius, 2.0);
    }
    let room = min(half_size.x, half_size.y);
    let extent = max(radius, min(radius * (1.0 + SQUIRCLE_REACH * smoothing), room));
    let inset = (1.0 - sqrt(0.5)) * radius / extent;
    return vec2<f32>(extent, -1.0 / log2(1.0 - inset));
}

fn quad_sdf_impl(corner_center_to_point: vec2<f32>, corner_radius: f32, corner_exponent: f32) -> f32 {
    if (corner_radius == 0.0) {
        // Fast path for unrounded corners.
        return max(corner_center_to_point.x, corner_center_to_point.y);
    } else {
        // 0 inside the quad inset by corner_radius, and positive outside.
        let outside = max(vec2<f32>(0.0), corner_center_to_point);
        // 0 outside the inset quad, and negative inside.
        let inside = min(0.0, max(corner_center_to_point.x, corner_center_to_point.y));
        if (corner_exponent == 2.0) {
            return length(outside) + inside - corner_radius;
        }
        return superellipse_sdf(outside, corner_radius, corner_exponent) + inside;
    }
}

// Signed distance from a point, measured from a corner's center, to a superellipse corner of
// `radius` and `exponent`. The superellipse's norm divided by the length of its gradient is a
// true distance near the curve, which is where antialiasing reads it.
fn superellipse_sdf(point: vec2<f32>, radius: f32, exponent: f32) -> f32 {
    let norm = pow(pow(point.x, exponent) + pow(point.y, exponent), 1.0 / exponent);
    if (norm <= 0.0) {
        return -radius;
    }
    let slope = length(pow(point / norm, vec2<f32>(exponent - 1.0)));
    return (norm - radius) / slope;
}

// Abstract away the final color transformation based on the
// target alpha compositing mode.
fn blend_color(color: vec4<f32>, alpha_factor: f32) -> vec4<f32> {
    let alpha = color.a * alpha_factor;
    let multiplier = select(1.0, alpha, globals.premultiplied_alpha != 0u);
    return vec4<f32>(color.rgb * multiplier, alpha);
}


struct PreparedBackground {
    color0: vec4<f32>,
    color1: vec4<f32>,
    tag: u32,
}

fn prepare_background(background: Background) -> PreparedBackground {
    var result: PreparedBackground;
    result.tag = background.tag;
    result.color1 = vec4<f32>(0.0);

    if (background.tag == 1u) {
        // `hsla_to_rgba` returns sRGB, which `ColorSpace::Srgb` mixes as it is.
        // Converting the endpoints to Oklab once avoids converting at every
        // stop evaluation.
        result.color0 = hsla_to_rgba(background.colors[0].color);
        result.color1 = hsla_to_rgba(background.colors[1].color);
        if (background.color_space == 1u) {
            result.color0 = linear_srgb_to_oklab(srgba_to_linear(result.color0));
            result.color1 = linear_srgb_to_oklab(srgba_to_linear(result.color1));
        }
    } else {
        result.color0 = hsla_to_rgba(background.solid);
    }

    return result;
}

// Ordered (Bayer 4x4) dither threshold, remapped to [-1, +1].
fn dither_offset(position: vec2<f32>) -> f32 {
    let cell = vec2<u32>(position) & vec2<u32>(3u);
    let z = cell.x ^ cell.y;
    let threshold = ((z & 1u) << 3u)
        | ((cell.y & 1u) << 2u)
        | (z & 2u)
        | ((cell.y & 2u) >> 1u);
    return (f32(threshold) + 0.5) * (1.0 / 8.0) - 1.0;
}

fn background_color(prepared: PreparedBackground, background: Background, bounds: Bounds,
    position: vec2<f32>) -> vec4<f32> {
    var color = prepared.color0;
    if (prepared.tag == 0u) {
        return color;
    }

    switch (prepared.tag) {
        case 1u: {
            // -90 degrees to match the CSS gradient angle.
            let radians = (background.gradient_angle_or_pattern_height % 360.0 - 90.0)
                * (M_PI_F / 180.0);
            let direction = vec2<f32>(cos(radians), sin(radians));
            let extent = dot(abs(direction), bounds.size);
            var t = 0.0;
            if (extent > 0.0) {
                let center = bounds.origin + bounds.size * 0.5;
                let progress = 0.5 + dot(position - center, direction) / extent;
                let start = background.colors[0].percentage;
                let end = background.colors[1].percentage;
                if (end > start) {
                    t = saturate((progress - start) / (end - start));
                } else {
                    t = step(start, progress);
                }
            }
            color = mix(prepared.color0, prepared.color1, t);
            if (background.color_space == 1u) {
                color = linear_to_srgba(oklab_to_linear_srgb(color));
            }

            // Dither to reduce banding in gradients (especially dark/alpha).
            let dither = dither_offset(position);
            color = vec4<f32>(color.rgb + dither * 1.0 / 255.0, color.a + dither * 1.5 / 255.0);
        }
        case 2u: {
            // pattern slash
            let pattern_height_encoded = background.gradient_angle_or_pattern_height;
            let pattern_width = (pattern_height_encoded / 65535.0) / 255.0;
            let pattern_interval = (pattern_height_encoded % 65535.0) / 255.0;
            let pattern_height = pattern_width + pattern_interval;
            // Only the rotated x coordinate is used, and multiplying by the
            // rotation reduces it to dot(v, vec2(cos a, sin a)).
            let stripe_angle = M_PI_F / 4.0;
            let stripe_direction = vec2<f32>(cos(stripe_angle), sin(stripe_angle));
            let pattern_period = pattern_height * sin(stripe_angle);
            let threshold = pattern_period * (pattern_width / pattern_height) / 2.0;
            let pattern = dot(position - bounds.origin, stripe_direction) % pattern_period;
            let distance = min(pattern, pattern_period - pattern) - threshold;
            color.a *= saturate(0.5 - distance);
        }
        case 3u: {
            // checkerboard
            let cell_size = background.gradient_angle_or_pattern_height;
            let relative_position = position - bounds.origin;
            let x_index = floor(relative_position.x / cell_size);
            let y_index = floor(relative_position.y / cell_size);
            color.a *= saturate((x_index + y_index) % 2.0);
        }
        default: {}
    }

    return color;
}

// --- quads --- //

struct Quad {
    order: u32,
    border_style: u32,
    bounds: Bounds,
    content_mask: Bounds,
    background: Background,
    border_color: Hsla,
    corner_radii: Corners,
    border_widths: Edges,
    corner_smoothing: f32,
    pad: u32,
}

fn has_rounded_corners(corner_radii: Corners) -> bool {
    return corner_radii.top_left != 0.0
        || corner_radii.top_right != 0.0
        || corner_radii.bottom_right != 0.0
        || corner_radii.bottom_left != 0.0;
}

fn has_border(border_widths: Edges) -> bool {
    return border_widths.top != 0.0
        || border_widths.right != 0.0
        || border_widths.bottom != 0.0
        || border_widths.left != 0.0;
}

fn is_shaped(quad: Quad) -> bool {
    return has_rounded_corners(quad.corner_radii) || has_border(quad.border_widths);
}

const CULLED_POSITION: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 1.0);

fn quad_depth(quad_id: u32) -> f32 {
    return saturate(f32(quad_id + 1u) * globals.depth_scale);
}

// Opaque rectangles are drawn by the opaque pass instead of the quad pass. The fork draws no
// opaque pass (`DEPTH_PREPASS` in scene.rs), so the quad pass keeps every quad. Upstream's test is
// a solid opaque background with neither rounded corners nor a border.
fn is_opaque_rectangle(quad: Quad) -> bool {
    return false;
}

struct QuadVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) border_color: vec4<f32>,
    @location(1) @interpolate(flat) quad_id: u32,
    // Inter-stage values can't be structs, so `PreparedBackground` is flattened.
    @location(2) @interpolate(flat) background_color0: vec4<f32>,
    @location(3) @interpolate(flat) background_color1: vec4<f32>,
    @location(4) @interpolate(flat) background_tag: u32,
    // What the fragment stage needs of the instance, so that it doesn't read the
    // instance again for every pixel: where instances travel in a texture, that is a
    // dozen texel fetches a pixel, the costliest thing a frame does on a mobile GPU.
    @location(5) @interpolate(flat) bounds: vec4<f32>,
    @location(6) @interpolate(flat) corner_radii: vec4<f32>,
    @location(7) @interpolate(flat) border_widths: vec4<f32>,
    // The gradient angle or pattern height, the two color stops' percentages and how far the
    // corners are smoothed.
    @location(8) @interpolate(flat) background_params: vec4<f32>,
    // The background's color space and the border style.
    @location(9) @interpolate(flat) styles: vec2<u32>,
}

@vertex
fn vs_quad(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> QuadVarying {
    let quad = load_quad(instance_id);
    let cover = pixel_cover(quad.bounds);

    var out = QuadVarying();
    if (is_opaque_rectangle(quad)) {
        out.position = CULLED_POSITION;
        return out;
    }

    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let clipped = clip_to_mask(unit_vertex, cover, quad.content_mask);
    out.position = to_device_position_impl(clipped.position);
    out.position.z = quad_depth(instance_id);

    out.border_color = hsla_to_rgba(quad.border_color);
    // A quad off the pixel grid partly covers the pixels its edges fall through, so only one on
    // the grid fills every pixel it draws.
    let on_grid = all(cover.origin == quad.bounds.origin) && all(cover.size == quad.bounds.size);
    let simple = !is_shaped(quad) && quad.background.tag == 0u && on_grid;
    out.quad_id = instance_id | select(0u, SIMPLE_PRIMITIVE_FLAG, simple);
    let background = prepare_background(quad.background);
    out.background_color0 = background.color0;
    out.background_color1 = background.color1;
    out.background_tag = background.tag;
    out.bounds = vec4<f32>(quad.bounds.origin, quad.bounds.size);
    out.corner_radii = corners_to_vec4(quad.corner_radii);
    out.border_widths = vec4<f32>(quad.border_widths.top, quad.border_widths.right,
        quad.border_widths.bottom, quad.border_widths.left);
    out.background_params = vec4<f32>(quad.background.gradient_angle_or_pattern_height,
        quad.background.colors[0].percentage, quad.background.colors[1].percentage,
        quad.corner_smoothing);
    out.styles = vec2<u32>(quad.background.color_space, quad.border_style);
    return out;
}

@fragment
fn fs_quad(input: QuadVarying) -> @location(0) vec4<f32> {
    if ((input.quad_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return blend_color(input.background_color0, 1.0);
    }

    var quad: Quad;
    quad.bounds = Bounds(input.bounds.xy, input.bounds.zw);
    quad.corner_radii = vec4_to_corners(input.corner_radii);
    quad.border_widths = Edges(input.border_widths.x, input.border_widths.y,
        input.border_widths.z, input.border_widths.w);
    quad.border_style = input.styles.y;
    quad.corner_smoothing = input.background_params.w;
    quad.background.tag = input.background_tag;
    quad.background.color_space = input.styles.x;
    quad.background.gradient_angle_or_pattern_height = input.background_params.x;
    quad.background.colors[0].percentage = input.background_params.y;
    quad.background.colors[1].percentage = input.background_params.z;
    let prepared = PreparedBackground(input.background_color0, input.background_color1,
        input.background_tag);
    let background = background_color(prepared, quad.background, quad.bounds, frame_point(input.position));
    let unrounded = !has_rounded_corners(quad.corner_radii);

    // A quad off the pixel grid partly covers the pixels its edges fall through. On the grid
    // this is 1 for every pixel drawn.
    let coverage = pixel_coverage(frame_point(input.position), quad.bounds);
    if (!is_shaped(quad)) {
        return blend_color(background, coverage);
    }

    let size = quad.bounds.size;
    let half_size = size / 2.0;
    let point = frame_point(input.position) - quad.bounds.origin;
    let center_to_point = point - half_size;

    // Signed distance field threshold for inclusion of pixels. 0.5 is the
    // minimum distance between the center of the pixel and the edge.
    let antialias_threshold = 0.5;

    // How far along the edges the nearest corner reaches, and the exponent of its curve
    let corner = corner_shape(pick_corner_radius(center_to_point, quad.corner_radii),
        quad.corner_smoothing, half_size);
    let corner_radius = corner.x;

    // Width of the nearest borders
    let border = vec2<f32>(
        select(
            quad.border_widths.right,
            quad.border_widths.left,
            center_to_point.x < 0.0),
        select(
            quad.border_widths.bottom,
            quad.border_widths.top,
            center_to_point.y < 0.0));

    // 0-width borders are reduced so that `inner_sdf >= antialias_threshold`.
    // The purpose of this is to not draw antialiasing pixels in this case.
    let reduced_border =
        vec2<f32>(select(border.x, -antialias_threshold, border.x == 0.0),
                  select(border.y, -antialias_threshold, border.y == 0.0));

    // Vector from the corner of the quad bounds to the point, after mirroring
    // the point into the bottom right quadrant. Both components are <= 0.
    let corner_to_point = abs(center_to_point) - half_size;

    // Vector from the point to the center of the rounded corner's circle, also
    // mirrored into bottom right quadrant.
    let corner_center_to_point = corner_to_point + corner_radius;

    // Whether the nearest point on the border is rounded
    let is_near_rounded_corner =
            corner_center_to_point.x >= 0 &&
            corner_center_to_point.y >= 0;

    // Vector from straight border inner corner to point.
    let straight_border_inner_corner_to_point = corner_to_point + reduced_border;

    // Whether the point is beyond the inner edge of the straight border.
    let is_beyond_inner_straight_border =
            straight_border_inner_corner_to_point.x > 0 ||
            straight_border_inner_corner_to_point.y > 0;

    // Whether the point is far enough inside the quad, such that the pixels are
    // not affected by the straight border.
    let is_within_inner_straight_border =
        straight_border_inner_corner_to_point.x < -antialias_threshold &&
        straight_border_inner_corner_to_point.y < -antialias_threshold;

    // Fast path for points that must be part of the background.
    //
    // This could be optimized further for large rounded corners by including
    // points in an inscribed rectangle, or some other quick linear check.
    // However, that might negatively impact performance in the case of
    // reasonable sizes for rounded corners.
    if (is_within_inner_straight_border && !is_near_rounded_corner) {
        return blend_color(background, coverage);
    }

    // Signed distance of the point to the outside edge of the quad's border. It
    // is positive outside this edge, and negative inside.
    let outer_sdf = quad_sdf_impl(corner_center_to_point, corner_radius, corner.y);

    // Approximate signed distance of the point to the inside edge of the quad's
    // border. It is negative outside this edge (within the border), and
    // positive inside.
    //
    // This is not always an accurate signed distance:
    // * The rounded portions with varying border width use an approximation of
    //   nearest-point-on-ellipse.
    // * When it is quickly known to be outside the edge, -1.0 is used.
    var inner_sdf = 0.0;
    if (corner_center_to_point.x <= 0 || corner_center_to_point.y <= 0) {
        // Fast paths for straight borders.
        inner_sdf = -max(straight_border_inner_corner_to_point.x,
                         straight_border_inner_corner_to_point.y);
    } else if (is_beyond_inner_straight_border) {
        // Fast path for points that must be outside the inner edge.
        inner_sdf = -1.0;
    } else if (reduced_border.x == reduced_border.y || corner.y != 2.0) {
        // Fast path for circular inner edge. A smoothed corner offsets its outer edge by the
        // wider border, since its inner edge has no exact form either way.
        inner_sdf = -(outer_sdf + max(reduced_border.x, reduced_border.y));
    } else {
        let ellipse_radii = max(vec2<f32>(0.0), corner_radius - reduced_border);
        inner_sdf = quarter_ellipse_sdf(corner_center_to_point, ellipse_radii);
    }

    // Negative when inside the border
    let border_sdf = max(inner_sdf, outer_sdf);

    var color = background;
    if (border_sdf < antialias_threshold) {
        var border_color = input.border_color;

        // Dashed border logic when border_style == 1
        if (quad.border_style == 1) {
            // Position along the perimeter in "dash space", where each dash
            // period has length 1
            var t = 0.0;

            // Total number of dash periods, so that the dash spacing can be
            // adjusted to evenly divide it
            var max_t = 0.0;

            // Border width is proportional to dash size. This is the behavior
            // used by browsers, but also avoids dashes from different segments
            // overlapping when dash size is smaller than the border width.
            //
            // Dash pattern: (2 * border width) dash, (1 * border width) gap
            let dash_length_per_width = 2.0;
            let dash_gap_per_width = 1.0;
            let dash_period_per_width = dash_length_per_width + dash_gap_per_width;

            // Since the dash size is determined by border width, the density of
            // dashes varies. Multiplying a pixel distance by this returns a
            // position in dash space - it has units (dash period / pixels). So
            // a dash velocity of (1 / 10) is 1 dash every 10 pixels.
            var dash_velocity = 0.0;

            // Dividing this by the border width gives the dash velocity
            let dv_numerator = 1.0 / dash_period_per_width;

            if (unrounded) {
                // When corners aren't rounded, the dashes are separately laid
                // out on each straight line, rather than around the whole
                // perimeter. This way each line starts and ends with a dash.
                let is_horizontal =
                        corner_center_to_point.x <
                        corner_center_to_point.y;

                // When applying dashed borders to just some, not all, the sides.
                // The way we chose border widths above sometimes comes with a 0 width value.
                // So we choose again to avoid division by zero.
                // TODO: A better solution exists taking a look at the whole file.
                // this does not fix single dashed borders at the corners
                let dashed_border = vec2<f32>(
                        max(
                            quad.border_widths.bottom,
                            quad.border_widths.top,
                        ),
                        max(
                            quad.border_widths.right,
                            quad.border_widths.left,
                        )
                   );

                let border_width = select(dashed_border.y, dashed_border.x, is_horizontal);
                dash_velocity = dv_numerator / border_width;
                t = select(point.y, point.x, is_horizontal) * dash_velocity;
                max_t = select(size.y, size.x, is_horizontal) * dash_velocity;
            } else {
                // When corners are rounded, the dashes are laid out clockwise
                // around the whole perimeter.

                let r_tr = quad.corner_radii.top_right;
                let r_br = quad.corner_radii.bottom_right;
                let r_bl = quad.corner_radii.bottom_left;
                let r_tl = quad.corner_radii.top_left;

                let w_t = quad.border_widths.top;
                let w_r = quad.border_widths.right;
                let w_b = quad.border_widths.bottom;
                let w_l = quad.border_widths.left;

                // Straight side dash velocities
                let dv_t = select(dv_numerator / w_t, 0.0, w_t <= 0.0);
                let dv_r = select(dv_numerator / w_r, 0.0, w_r <= 0.0);
                let dv_b = select(dv_numerator / w_b, 0.0, w_b <= 0.0);
                let dv_l = select(dv_numerator / w_l, 0.0, w_l <= 0.0);

                // Straight side lengths in dash space
                let s_t = (size.x - r_tl - r_tr) * dv_t;
                let s_r = (size.y - r_tr - r_br) * dv_r;
                let s_b = (size.x - r_br - r_bl) * dv_b;
                let s_l = (size.y - r_bl - r_tl) * dv_l;

                let corner_dash_velocity_tr = corner_dash_velocity(dv_t, dv_r);
                let corner_dash_velocity_br = corner_dash_velocity(dv_b, dv_r);
                let corner_dash_velocity_bl = corner_dash_velocity(dv_b, dv_l);
                let corner_dash_velocity_tl = corner_dash_velocity(dv_t, dv_l);

                // Corner lengths in dash space
                let c_tr = r_tr * (M_PI_F / 2.0) * corner_dash_velocity_tr;
                let c_br = r_br * (M_PI_F / 2.0) * corner_dash_velocity_br;
                let c_bl = r_bl * (M_PI_F / 2.0) * corner_dash_velocity_bl;
                let c_tl = r_tl * (M_PI_F / 2.0) * corner_dash_velocity_tl;

                // Cumulative dash space upto each segment
                let upto_tr = s_t;
                let upto_r = upto_tr + c_tr;
                let upto_br = upto_r + s_r;
                let upto_b = upto_br + c_br;
                let upto_bl = upto_b + s_b;
                let upto_l = upto_bl + c_bl;
                let upto_tl = upto_l + s_l;
                max_t = upto_tl + c_tl;

                if (is_near_rounded_corner) {
                    let radians = atan2(corner_center_to_point.y,
                                        corner_center_to_point.x);
                    let corner_t = radians * corner_radius;

                    if (center_to_point.x >= 0.0) {
                        if (center_to_point.y < 0.0) {
                            dash_velocity = corner_dash_velocity_tr;
                            // Subtracted because radians is pi/2 to 0 when
                            // going clockwise around the top right corner,
                            // since the y axis has been flipped
                            t = upto_r - corner_t * dash_velocity;
                        } else {
                            dash_velocity = corner_dash_velocity_br;
                            // Added because radians is 0 to pi/2 when going
                            // clockwise around the bottom-right corner
                            t = upto_br + corner_t * dash_velocity;
                        }
                    } else {
                        if (center_to_point.y >= 0.0) {
                            dash_velocity = corner_dash_velocity_bl;
                            // Subtracted because radians is pi/2 to 0 when
                            // going clockwise around the bottom-left corner,
                            // since the x axis has been flipped
                            t = upto_l - corner_t * dash_velocity;
                        } else {
                            dash_velocity = corner_dash_velocity_tl;
                            // Added because radians is 0 to pi/2 when going
                            // clockwise around the top-left corner, since both
                            // axis were flipped
                            t = upto_tl + corner_t * dash_velocity;
                        }
                    }
                } else {
                    // Straight borders
                    let is_horizontal =
                            corner_center_to_point.x <
                            corner_center_to_point.y;
                    if (is_horizontal) {
                        if (center_to_point.y < 0.0) {
                            dash_velocity = dv_t;
                            t = (point.x - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_b;
                            t = upto_bl - (point.x - r_bl) * dash_velocity;
                        }
                    } else {
                        if (center_to_point.x < 0.0) {
                            dash_velocity = dv_l;
                            t = upto_tl - (point.y - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_r;
                            t = upto_r + (point.y - r_tr) * dash_velocity;
                        }
                    }
                }
            }

            let dash_length = dash_length_per_width / dash_period_per_width;
            let desired_dash_gap = dash_gap_per_width / dash_period_per_width;

            // Straight borders should start and end with a dash, so max_t is
            // reduced to cause this.
            max_t -= select(0.0, dash_length, unrounded);
            if (max_t >= 1.0) {
                // Adjust dash gap to evenly divide max_t.
                let dash_count = floor(max_t);
                let dash_period = max_t / dash_count;
                border_color.a *= dash_alpha(
                    t,
                    dash_period,
                    dash_length,
                    dash_velocity,
                    antialias_threshold);
            } else if (unrounded) {
                // When there isn't enough space for the full gap between the
                // two start / end dashes of a straight border, reduce gap to
                // make them fit.
                let dash_gap = max_t - dash_length;
                if (dash_gap > 0.0) {
                    let dash_period = dash_length + dash_gap;
                    border_color.a *= dash_alpha(
                        t,
                        dash_period,
                        dash_length,
                        dash_velocity,
                        antialias_threshold);
                }
            }
        }

        border_color.a *= saturate(antialias_threshold - inner_sdf);
        color = over(background, border_color);
    }

    // The distance field knows nothing of how much of the pixel the quad covers, so a quad
    // thinner than a pixel would come out stronger than the share of the pixel it fills.
    return blend_color(color, min(coverage, saturate(antialias_threshold - outer_sdf)));
}

// Returns the dash velocity of a corner given the dash velocity of the two
// sides, by returning the slower velocity (larger dashes).
//
// Since 0 is used for dash velocity when the border width is 0 (instead of
// +inf), this returns the other dash velocity in that case.
//
// An alternative to this might be to appropriately interpolate the dash
// velocity around the corner, but that seems overcomplicated.
fn corner_dash_velocity(dv1: f32, dv2: f32) -> f32 {
    if (dv1 == 0.0) {
        return dv2;
    } else if (dv2 == 0.0) {
        return dv1;
    } else {
        return min(dv1, dv2);
    }
}

// Returns alpha used to render antialiased dashes.
// `t` is within the dash when `fmod(t, period) < length`.
fn dash_alpha(t: f32, period: f32, length: f32, dash_velocity: f32, antialias_threshold: f32) -> f32 {
    let half_period = period / 2;
    let half_length = length / 2;
    // Value in [-half_period, half_period].
    // The dash is in [-half_length, half_length].
    let centered = fmod(t + half_period - half_length, period) - half_period;
    // Signed distance for the dash, negative values are inside the dash.
    let signed_distance = abs(centered) - half_length;
    // Antialiased alpha based on the signed distance.
    return saturate(antialias_threshold - signed_distance / dash_velocity);
}

// This approximates distance to the nearest point to a quarter ellipse in a way
// that is sufficient for anti-aliasing when the ellipse is not very eccentric.
// The components of `point` are expected to be positive.
//
// Negative on the outside and positive on the inside.
fn quarter_ellipse_sdf(point: vec2<f32>, radii: vec2<f32>) -> f32 {
    // Scale the space to treat the ellipse like a unit circle.
    let circle_vec = point / radii;
    let unit_circle_sdf = length(circle_vec) - 1.0;
    // Approximate up-scaling of the length by using the average of the radii.
    //
    // TODO: A better solution would be to use the gradient of the implicit
    // function for an ellipse to approximate a scaling factor.
    return unit_circle_sdf * (radii.x + radii.y) * -0.5;
}

// Modulus that has the same sign as `a`.
fn fmod(a: f32, b: f32) -> f32 {
    return a - b * trunc(a / b);
}

// --- opaque quads --- //

struct OpaqueQuadVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
}

@vertex
fn vs_opaque_quad(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> OpaqueQuadVarying {
    let quad_id = globals.quad_count - 1u - instance_id;
    let quad = load_quad(quad_id);

    var out = OpaqueQuadVarying();
    if (!is_opaque_rectangle(quad)) {
        out.position = CULLED_POSITION;
        return out;
    }

    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let clipped = clip_to_mask(unit_vertex, quad.bounds, quad.content_mask);
    out.position = to_device_position_impl(clipped.position);
    out.position.z = quad_depth(quad_id);
    out.color = blend_color(hsla_to_rgba(quad.background.solid), 1.0);
    return out;
}

@fragment
fn fs_opaque_quad(input: OpaqueQuadVarying) -> @location(0) vec4<f32> {
    return input.color;
}

// Covers the whole target with an opaque quad's colour, for the scissor to keep to the pixels the
// quad fills. Those take the colour as it is, so the pipeline neither shades nor blends them.
@vertex
fn vs_fill(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> OpaqueQuadVarying {
    let quad = load_quad(instance_id);
    var out = OpaqueQuadVarying();
    out.position = target_corner(vertex_id);
    out.color = blend_color(hsla_to_rgba(quad.background.solid), 1.0);
    return out;
}

// --- shadows --- //

struct Shadow {
    order: u32,
    blur_radius: f32,
    // The area the shadow paints: the blurred extent of a drop shadow, or the element
    // that an inset shadow is clipped to.
    bounds: Bounds,
    corner_radii: Corners,
    content_mask: Bounds,
    color: Hsla,
    // The shape that is blurred: the silhouette of a drop shadow, or the hole of an
    // inset shadow.
    shape_bounds: Bounds,
    shape_corner_radii: Corners,
    // 0 = drop shadow, 1 = inset shadow.
    inset: u32,
    element_corner_smoothing: f32,
    // The element that clips the shadow: a drop shadow is drawn only outside it, an inset one
    // only inside it.
    element_bounds: Bounds,
    element_corner_radii: Corners,
}

struct ShadowVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
    @location(1) @interpolate(flat) shadow_id: u32,
    @location(2) @interpolate(flat) blur_shape: vec4<f32>,
    @location(3) @interpolate(flat) blur_r1: vec4<f32>,
    @location(4) @interpolate(flat) blur_exponent: vec4<f32>,
    @location(5) @interpolate(flat) blur_scale: vec4<f32>,
    // What the fragment stage needs of the instance, so that it doesn't read the
    // instance again for every pixel: where instances travel in a texture, that is a
    // dozen texel fetches a pixel, the costliest thing a frame does on a mobile GPU.
    @location(6) @interpolate(flat) element_bounds: vec4<f32>,
    @location(7) @interpolate(flat) element_corner_radii: vec4<f32>,
    @location(8) @interpolate(flat) shape_bounds: vec4<f32>,
    @location(9) @interpolate(flat) shape_corner_radii: vec4<f32>,
    // The blur radius, whether the shadow is inset, and the element's corner smoothing.
    @location(10) @interpolate(flat) blur_radius_inset_smoothing: vec3<f32>,
}

struct PreparedBlurredRoundedRect {
    shape: vec4<f32>,
    r1: vec4<f32>,
    exponent: vec4<f32>,
    scale: vec4<f32>,
}

fn erf7(input: f32) -> f32 {
    let x = clamp(input, -10.0, 10.0) * (2.0 / sqrt(M_PI_F));
    let xx = x * x;
    let y = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
    return y / sqrt(1.0 + y * y);
}

// Raph Levien's blurred rounded rectangle approximation, whose blur s is sigma * sqrt(2):
// https://raphlinus.github.io/graphics/2020/04/21/blurred-rounded-rects.html
fn prepare_blurred_rounded_rect(size: vec2<f32>, corner_radii: Corners, sigma: f32) -> PreparedBlurredRoundedRect {
    let min_edge = min(size.x, size.y);
    if (min_edge <= 0.0) {
        var empty: PreparedBlurredRoundedRect;
        empty.shape = vec4<f32>(0.0);
        empty.r1 = vec4<f32>(0.0);
        empty.exponent = vec4<f32>(2.0);
        empty.scale = vec4<f32>(0.0);
        return empty;
    }
    let s = max(sigma * sqrt(2.0), 1e-6);
    let s_inv = 1.0 / s;
    let r_max = 0.5 * min_edge;
    let radii = vec4<f32>(corner_radii.top_left, corner_radii.top_right,
                          corner_radii.bottom_right, corner_radii.bottom_left);
    let r0 = min(sqrt(radii * radii + 1.15 * 1.15 * s * s), vec4<f32>(r_max));
    let r1 = min(sqrt(radii * radii + 4.0 * s * s), vec4<f32>(r_max));

    let half_extent = 0.5 * s_inv * size;
    let delta = 1.25 * s * (exp(-half_extent.x * half_extent.x) - exp(-half_extent.y * half_extent.y));
    let adjusted_size = vec2<f32>(size.x + min(delta, 0.0), size.y - max(delta, 0.0));
    let peak = s_inv * 0.5 * (max(adjusted_size.x, adjusted_size.y) - 0.5 * radii);

    var output: PreparedBlurredRoundedRect;
    output.shape = vec4<f32>(0.5 * adjusted_size, s_inv, min_edge);
    output.r1 = r1;
    output.exponent = 2.0 * r1 / r0;
    output.scale = 0.5 * vec4<f32>(erf7(peak.x), erf7(peak.y), erf7(peak.z), erf7(peak.w));
    return output;
}

fn pick_corner(center_to_point: vec2<f32>, values: vec4<f32>) -> f32 {
    return pick_corner_radius(center_to_point, Corners(values.x, values.y, values.z, values.w));
}

fn blurred_rounded_rect(center_to_point: vec2<f32>, prepared: PreparedBlurredRoundedRect) -> f32 {
    let r1 = pick_corner(center_to_point, prepared.r1);
    let exponent = pick_corner(center_to_point, prepared.exponent);
    let scale = pick_corner(center_to_point, prepared.scale);
    let s_inv = prepared.shape.z;
    let min_edge = prepared.shape.w;

    let p0 = abs(center_to_point) - (prepared.shape.xy - r1);
    let p1 = max(p0, vec2<f32>(0.0));
    var d_pos: f32;
    if (p1.x > 0.0 && p1.y > 0.0) {
        d_pos = pow(pow(p1.x, exponent) + pow(p1.y, exponent), 1.0 / exponent);
    } else {
        d_pos = p1.x + p1.y;
    }

    let d_neg = min(max(p0.x, p0.y), 0.0);
    let d = d_pos + d_neg - r1;
    return scale * (erf7(s_inv * (min_edge + d)) - erf7(s_inv * d));
}

@vertex
fn vs_shadow(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> ShadowVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    var shadow = load_shadow(instance_id);

    var out = ShadowVarying();
    let clipped = clip_to_mask(unit_vertex, shadow.bounds, shadow.content_mask);
    out.position = to_device_position_impl(clipped.position);
    out.color = hsla_to_rgba(shadow.color);
    out.shadow_id = instance_id;
    let blur = prepare_blurred_rounded_rect(shadow.shape_bounds.size, shadow.shape_corner_radii,
                                            shadow.blur_radius);
    out.blur_shape = blur.shape;
    out.blur_r1 = blur.r1;
    out.blur_exponent = blur.exponent;
    out.blur_scale = blur.scale;
    out.element_bounds = vec4<f32>(shadow.element_bounds.origin, shadow.element_bounds.size);
    out.element_corner_radii = corners_to_vec4(shadow.element_corner_radii);
    out.shape_bounds = vec4<f32>(shadow.shape_bounds.origin, shadow.shape_bounds.size);
    out.shape_corner_radii = corners_to_vec4(shadow.shape_corner_radii);
    out.blur_radius_inset_smoothing =
        vec3<f32>(shadow.blur_radius, f32(shadow.inset), shadow.element_corner_smoothing);
    return out;
}

@fragment
fn fs_shadow(input: ShadowVarying) -> @location(0) vec4<f32> {
    var shadow: Shadow;
    shadow.blur_radius = input.blur_radius_inset_smoothing.x;
    shadow.inset = u32(input.blur_radius_inset_smoothing.y);
    shadow.element_corner_smoothing = input.blur_radius_inset_smoothing.z;
    shadow.element_bounds = Bounds(input.element_bounds.xy, input.element_bounds.zw);
    shadow.element_corner_radii = vec4_to_corners(input.element_corner_radii);
    shadow.shape_bounds = Bounds(input.shape_bounds.xy, input.shape_bounds.zw);
    shadow.shape_corner_radii = vec4_to_corners(input.shape_corner_radii);

    var alpha: f32;
    if (shadow.shape_bounds.size.x <= 0.0 || shadow.shape_bounds.size.y <= 0.0) {
        alpha = 0.0;
    } else if (shadow.blur_radius == 0.0) {
        let distance = quad_sdf(frame_point(input.position), shadow.shape_bounds, shadow.shape_corner_radii,
            shadow.element_corner_smoothing);
        alpha = saturate(0.5 - distance);
    } else {
        let center = shadow.shape_bounds.origin + shadow.shape_bounds.size / 2.0;
        let blur = PreparedBlurredRoundedRect(input.blur_shape, input.blur_r1,
                                              input.blur_exponent, input.blur_scale);
        alpha = blurred_rounded_rect(frame_point(input.position) - center, blur);
    }

    if (shadow.inset != 0u) {
        // The inset shadow is the complement of the (blurred) hole rect, clipped to the element.
        // `saturate(0.5 - d)` gives a 1-pixel antialiased edge: d <= -0.5 -> 1, d >= 0.5 -> 0.
        alpha = 1.0 - alpha;
        let element_distance = quad_sdf(frame_point(input.position), shadow.element_bounds,
                                        shadow.element_corner_radii, shadow.element_corner_smoothing);
        alpha *= saturate(0.5 - element_distance);
    } else {
        // A drop shadow is clipped to outside the element, the way CSS draws one, so an
        // element with a translucent fill never shows its own shadow through it.
        let element_distance = quad_sdf(frame_point(input.position), shadow.element_bounds,
                                        shadow.element_corner_radii, shadow.element_corner_smoothing);
        alpha *= saturate(0.5 + element_distance);
    }

    return blend_color(input.color, alpha);
}

// --- path tiles --- //

struct PathTile {
    paint: u32,
    curve_start: u32,
    curve_count: u32,
    backdrop: i32,
    top_left: vec2<f32>,
    bottom_right: vec2<f32>,
    reference: vec2<f32>,
    curves_top_left: vec2<f32>,
    curves_bottom_right: vec2<f32>,
}

struct PathCurve {
    p0: vec2<f32>,
    p1: vec2<f32>,
    a: vec2<f32>,
    b: vec2<f32>,
    sign: f32,
    pad: u32,
}

struct PathPaint {
    bounds: Bounds,
    content_mask: Bounds,
    color: Background,
    even_odd: u32,
    pad: u32,
}

struct PathTileVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) tile_id: u32,
    // Inter-stage values can't be structs, so `PreparedBackground` is flattened.
    @location(1) @interpolate(flat) background_color0: vec4<f32>,
    @location(2) @interpolate(flat) background_color1: vec4<f32>,
    @location(3) @interpolate(flat) background_tag: u32,
    @location(4) @interpolate(flat) curve_box: vec4<f32>,
}

@vertex
fn vs_path_tile(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> PathTileVarying {
    let tile = load_path_tile(instance_id);
    let paint = load_path_paint(tile.paint);

    let mask_top_left = paint.content_mask.origin;
    let mask_bottom_right = paint.content_mask.origin + paint.content_mask.size;
    let top_left = clamp(tile.top_left, mask_top_left, mask_bottom_right);
    let bottom_right = clamp(tile.bottom_right, top_left, mask_bottom_right);
    let position = vec2<f32>(
        select(top_left.x, bottom_right.x, (vertex_id & 1u) != 0u),
        select(top_left.y, bottom_right.y, (vertex_id & 2u) != 0u),
    );

    var out = PathTileVarying();
    out.position = to_device_position_impl(position);
    out.tile_id = instance_id;
    out.curve_box = vec4<f32>(tile.curves_top_left, tile.curves_bottom_right);
    let background = prepare_background(paint.color);
    out.background_color0 = background.color0;
    out.background_color1 = background.color1;
    out.background_tag = background.tag;
    return out;
}

// Solves a*t^2 + b*t + c = 0 for the root in [0, 1] on a monotone piece.
fn monotone_quadratic_root(a: f32, b: f32, c: f32, direction: f32) -> f32 {
    let discriminant = max(b * b - 4.0 * a * c, 0.0);
    let denominator = b + direction * sqrt(discriminant);
    if (denominator == 0.0) {
        return 0.0;
    }
    return saturate(-2.0 * c / denominator);
}

// Coverage estimate adapted from https://github.com/EricLengyel/Slug/blob/be3c13eb7d63f9e8aa5c583e42d92c374cb91d98/SlugPixelShader.hlsl
// Copyright (c) 2017 Eric Lengyel.
// Licensed under the MIT license.

// Accumulates the curve's winding along the pixel's leftward and upward rays. Like Slug, a crossing
// within half a pixel of the center counts fractionally.
fn add_curve_winding(curve: PathCurve, center: vec2<f32>, winding: ptr<function, vec2<f32>>,
    weight: ptr<function, vec2<f32>>) {
    let min_x = min(curve.p0.x, curve.p1.x);
    let max_x = max(curve.p0.x, curve.p1.x);

    if (curve.p0.y <= center.y && center.y < curve.p1.y) {
        if (max_x <= center.x - 0.5) {
            (*winding).x += curve.sign;
        } else {
            let t = monotone_quadratic_root(curve.a.y, curve.b.y, curve.p0.y - center.y, 1.0);
            let x = (curve.a.x * t + curve.b.x) * t + curve.p0.x;
            let distance = center.x - x;
            (*winding).x += curve.sign * saturate(distance + 0.5);
            (*weight).x = max((*weight).x, saturate(1.0 - 2.0 * abs(distance)));
        }
    }

    if (min_x <= center.x && center.x < max_x) {
        let direction = select(-1.0, 1.0, curve.p1.x > curve.p0.x);
        if (curve.p1.y <= center.y - 0.5) {
            (*winding).y -= curve.sign * direction;
        } else if (curve.p0.y < center.y + 0.5) {
            let t = monotone_quadratic_root(curve.a.x, curve.b.x, curve.p0.x - center.x, direction);
            let y = (curve.a.y * t + curve.b.y) * t + curve.p0.y;
            let distance = center.y - y;
            (*winding).y -= curve.sign * direction * saturate(distance + 0.5);
            (*weight).y = max((*weight).y, saturate(1.0 - 2.0 * abs(distance)));
        }
    }
}

// The backdrop gives the unlisted curves' winding along a leftward ray from the tile's reference
// corner. We need it at the current pixel, along both leftward and upward rays. Because paths are
// closed, chains of unlisted curves can only begin or end where a listed curve does. So, we can
// compute the winding at the current pixel by correcting the backdrop for each listed endpoint
// between its ray and the pixel.
fn correct_for_endpoint(endpoint: vec2<f32>, step: f32, reference: vec2<f32>, center: vec2<f32>,
    winding: ptr<function, vec2<f32>>) {
    if (endpoint.x <= reference.x) {
        (*winding).x -= step * (f32(endpoint.y <= center.y) - f32(endpoint.y <= reference.y));
    }
    if (endpoint.y <= reference.y && endpoint.x <= center.x) {
        (*winding).y += step;
    }
}

@fragment
fn fs_path_tile(input: PathTileVarying) -> @location(0) vec4<f32> {
    let center = floor(frame_point(input.position)) + 0.5;
    if (input.background_tag == 0u
        && (any(center < input.curve_box.xy) || any(center > input.curve_box.zw))) {
        return blend_color(input.background_color0, 1.0);
    }
    let tile = load_path_tile(input.tile_id);
    let paint = load_path_paint(tile.paint);

    var winding = vec2<f32>(f32(tile.backdrop));
    var weight = vec2<f32>(0.0);
    for (var i = 0u; i < tile.curve_count; i++) {
        let curve = load_path_curve(tile.curve_start + i);
        if (min(curve.p0.x, curve.p1.x) >= center.x + 0.5) {
            break;
        }
        if (curve.p0.y < center.y + 0.5) {
            add_curve_winding(curve, center, &winding, &weight);
            correct_for_endpoint(curve.p0, curve.sign, tile.reference, center, &winding);
            correct_for_endpoint(curve.p1, -curve.sign, tile.reference, center, &winding);
        }
    }

    // Weight the winding computed by each ray by its nearest crossing's distance from the pixel center,
    // using Slug's technique.
    var coverage = max(
        abs(dot(winding, weight)) / max(weight.x + weight.y, 1.0 / 65536.0),
        min(abs(winding.x), abs(winding.y)));
    if (paint.even_odd != 0u) {
        coverage = 1.0 - abs(1.0 - fract(coverage * 0.5) * 2.0);
    } else {
        coverage = saturate(coverage);
    }

    if (coverage == 0.0) {
        return vec4<f32>(0.0);
    }

    let prepared = PreparedBackground(input.background_color0, input.background_color1,
        input.background_tag);
    let color = background_color(prepared, paint.color, paint.bounds, frame_point(input.position));
    return blend_color(color, coverage);
}

// --- underlines --- //

struct Underline {
    order: u32,
    wave_thickness: f32,
    bounds: Bounds,
    content_mask: Bounds,
    color: Hsla,
    thickness: f32,
    wavy: u32,
}


struct UnderlineVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
    @location(1) @interpolate(flat) underline_id: u32,
    // What the fragment stage needs of the instance, so that it doesn't read the
    // instance again for every pixel: where instances travel in a texture, that is a
    // dozen texel fetches a pixel, the costliest thing a frame does on a mobile GPU.
    @location(2) @interpolate(flat) bounds: vec4<f32>,
    // The thickness, and the wave's thickness in device pixels.
    @location(3) @interpolate(flat) thicknesses: vec2<f32>,
}

@vertex
fn vs_underline(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> UnderlineVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let underline = load_underline(instance_id);

    var out = UnderlineVarying();
    let clipped = clip_to_mask(unit_vertex, underline.bounds, underline.content_mask);
    out.position = to_device_position_impl(clipped.position);
    out.color = hsla_to_rgba(underline.color);
    out.underline_id = instance_id | select(0u, SIMPLE_PRIMITIVE_FLAG, underline.wavy == 0u);
    out.bounds = vec4<f32>(underline.bounds.origin, underline.bounds.size);
    out.thicknesses = vec2<f32>(underline.thickness, underline.wave_thickness);
    return out;
}

@fragment
fn fs_underline(input: UnderlineVarying) -> @location(0) vec4<f32> {
    const WAVE_FREQUENCY: f32 = 2.0;
    const WAVE_HEIGHT_RATIO: f32 = 0.8;

    if ((input.underline_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return blend_color(input.color, input.color.a);
    }

    var underline: Underline;
    underline.bounds = Bounds(input.bounds.xy, input.bounds.zw);
    underline.thickness = input.thicknesses.x;
    underline.wave_thickness = input.thicknesses.y;
    let half_thickness = underline.thickness * 0.5;

    let st = (frame_point(input.position) - underline.bounds.origin) / underline.bounds.size.y - vec2<f32>(0.0, 0.5);
    let frequency = M_PI_F * WAVE_FREQUENCY * underline.wave_thickness / underline.bounds.size.y;
    let amplitude = (underline.wave_thickness * WAVE_HEIGHT_RATIO) / underline.bounds.size.y;

    let sine = sin(st.x * frequency) * amplitude;
    let dSine = cos(st.x * frequency) * amplitude * frequency;
    let distance = (st.y - sine) / sqrt(1.0 + dSine * dSine);
    let distance_in_pixels = distance * underline.bounds.size.y;
    let distance_from_top_border = distance_in_pixels - half_thickness;
    let distance_from_bottom_border = distance_in_pixels + half_thickness;
    let alpha = saturate(0.5 - max(-distance_from_bottom_border, distance_from_top_border));
    return blend_color(input.color, alpha * input.color.a);
}

// --- monochrome sprites --- //

struct MonochromeSprite {
    order: u32,
    pad: u32,
    tile: AtlasTile,
    bounds: Bounds,
    content_mask: Bounds,
    color: Hsla,
    transformation: TransformationMatrix,
}


struct MonoSpriteVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) tile_position: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) tile_texel_centers: vec4<f32>,
    @location(3) clip_distances: vec4<f32>,
}

@vertex
fn vs_mono_sprite(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> MonoSpriteVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let sprite = load_mono_sprite(instance_id);

    var out = MonoSpriteVarying();
    out.position = to_device_position_transformed(unit_vertex, sprite.bounds, sprite.transformation);

    out.tile_position = to_tile_position(unit_vertex, sprite.tile);
    out.color = hsla_to_rgba(sprite.color);
    out.clip_distances = distance_from_clip_rect_transformed(unit_vertex, sprite.bounds, sprite.content_mask, sprite.transformation);
    out.tile_texel_centers = tile_texel_centers(sprite.tile);
    return out;
}

@fragment
fn fs_mono_sprite(input: MonoSpriteVarying) -> @location(0) vec4<f32> {
    // A sprite drawn bigger than its tile, or rotated, samples past its outermost texel centers.
    let tile_position = clamp(
        input.tile_position, input.tile_texel_centers.xy, input.tile_texel_centers.zw);
    let sample = textureSample(t_sprite, s_sprite, tile_position).r;
    let alpha_corrected = apply_contrast_and_gamma_correction(sample, input.color.rgb, gamma_params.grayscale_enhanced_contrast, gamma_params.gamma_ratios);

    // Alpha clip after using the derivatives.
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    return blend_color(input.color, alpha_corrected);
}

// --- polychrome sprites --- //

struct PolychromeSprite {
    order: u32,
    corner_smoothing: f32,
    tile: AtlasTile,
    grayscale: u32,
    opacity: f32,
    bounds: Bounds,
    content_mask: Bounds,
    corner_radii: Corners,
}


struct PolySpriteVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) tile_position: vec2<f32>,
    @location(1) @interpolate(flat) sprite_id: u32,
    @location(2) @interpolate(flat) opacity: f32,
    @location(3) @interpolate(flat) tile_texel_centers: vec4<f32>,
    // What the fragment stage needs of the instance, so that it doesn't read the
    // instance again for every pixel: where instances travel in a texture, that is a
    // dozen texel fetches a pixel, the costliest thing a frame does on a mobile GPU.
    @location(4) @interpolate(flat) bounds: vec4<f32>,
    @location(5) @interpolate(flat) corner_radii: vec4<f32>,
    @location(6) @interpolate(flat) grayscale: u32,
    @location(7) @interpolate(flat) corner_smoothing: f32,
}

// The texture coordinates of the centers of a tile's first and last texels. Sampling between
// them never reaches past the tile, so filtering doesn't blend in what's next to it in the atlas.
fn tile_texel_centers(tile: AtlasTile) -> vec4<f32> {
    let atlas_size = vec2<f32>(textureDimensions(t_sprite, 0));
    let first = vec2<f32>(tile.bounds.origin) + 0.5;
    let last = vec2<f32>(tile.bounds.origin) + vec2<f32>(tile.bounds.size) - 0.5;
    return vec4<f32>(first, last) / atlas_size.xyxy;
}

@vertex
fn vs_poly_sprite(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> PolySpriteVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let sprite = load_poly_sprite(instance_id);

    var out = PolySpriteVarying();
    let clipped = clip_to_mask(unit_vertex, sprite.bounds, sprite.content_mask);
    out.position = to_device_position_impl(clipped.position);
    out.tile_position = to_tile_position(clipped.unit_vertex, sprite.tile);
    let simple = !has_rounded_corners(sprite.corner_radii) && sprite.grayscale == 0u;
    out.sprite_id = instance_id | select(0u, SIMPLE_PRIMITIVE_FLAG, simple);
    out.opacity = sprite.opacity;
    out.tile_texel_centers = tile_texel_centers(sprite.tile);
    out.bounds = vec4<f32>(sprite.bounds.origin, sprite.bounds.size);
    out.corner_radii = corners_to_vec4(sprite.corner_radii);
    out.corner_smoothing = sprite.corner_smoothing;
    out.grayscale = sprite.grayscale;
    return out;
}

@fragment
fn fs_poly_sprite(input: PolySpriteVarying) -> @location(0) vec4<f32> {
    // An image drawn bigger than it is samples past its outermost texel centers.
    let tile_position = clamp(
        input.tile_position, input.tile_texel_centers.xy, input.tile_texel_centers.zw);
    var color = textureSample(t_sprite, s_sprite, tile_position);
    if ((input.sprite_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return blend_color(color, input.opacity);
    }

    if (input.grayscale != 0u) {
        color = vec4<f32>(vec3<f32>(dot(color.rgb, GRAYSCALE_FACTORS)), color.a);
    }
    let distance = quad_sdf(frame_point(input.position), Bounds(input.bounds.xy, input.bounds.zw),
        vec4_to_corners(input.corner_radii), input.corner_smoothing);
    return blend_color(color, input.opacity * saturate(0.5 - distance));
}

// --- surfaces --- //

struct SurfaceParams {
    bounds: Bounds,
    content_mask: Bounds,
}

@group(1) @binding(0) var<uniform> surface_locals: SurfaceParams;
@group(1) @binding(1) var t_y: texture_2d<f32>;
@group(1) @binding(2) var t_cb_cr: texture_2d<f32>;
@group(1) @binding(3) var s_surface: sampler;

const ycbcr_to_RGB = mat4x4<f32>(
    vec4<f32>( 1.0000f,  1.0000f,  1.0000f, 0.0),
    vec4<f32>( 0.0000f, -0.3441f,  1.7720f, 0.0),
    vec4<f32>( 1.4020f, -0.7141f,  0.0000f, 0.0),
    vec4<f32>(-0.7010f,  0.5291f, -0.8860f, 1.0),
);

struct SurfaceVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) texture_position: vec2<f32>,
}

@vertex
fn vs_surface(@builtin(vertex_index) vertex_id: u32) -> SurfaceVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));

    var out = SurfaceVarying();
    let clipped = clip_to_mask(unit_vertex, surface_locals.bounds, surface_locals.content_mask);
    out.position = to_device_position_impl(clipped.position);
    // The whole texture is copied, so sample at the vertex's position within the unclipped bounds.
    out.texture_position = clipped.unit_vertex;
    return out;
}

@fragment
fn fs_surface(input: SurfaceVarying) -> @location(0) vec4<f32> {
    let y_cb_cr = vec4<f32>(
        textureSampleLevel(t_y, s_surface, input.texture_position, 0.0).r,
        textureSampleLevel(t_cb_cr, s_surface, input.texture_position, 0.0).rg,
        1.0);

    return ycbcr_to_RGB * y_cb_cr;
}


// --- backdrops --- //

struct Backdrop {
    order: u32,
    corner_smoothing: f32,
    blur: f32,
    opacity: f32,
    bounds: Bounds,
    content_mask: Bounds,
    corner_radii: Corners,
    tint: Hsla,
    tint_amount: f32,
    saturation: f32,
}

struct BackdropVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) backdrop_id: u32,
    // The tint, premultiplied.
    @location(1) @interpolate(flat) tint: vec4<f32>,
    // The saturation, the amount of the tint, the opacity, and 1 for square corners.
    @location(2) @interpolate(flat) look: vec4<f32>,
    // The origin and the size of the bounds.
    @location(3) @interpolate(flat) bounds: vec4<f32>,
}

@vertex
fn vs_backdrop(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> BackdropVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let backdrop = load_backdrop(instance_id);

    var out = BackdropVarying();
    let clipped = clip_to_mask(unit_vertex, backdrop.bounds, backdrop.content_mask);
    out.position = to_device_position_impl(clipped.position);
    out.backdrop_id = instance_id;
    // What every pixel of a backdrop shares is worked out here once.
    let tint = hsla_to_rgba(backdrop.tint);
    let radii = backdrop.corner_radii;
    let square = all(vec4<f32>(radii.top_left, radii.top_right, radii.bottom_right, radii.bottom_left)
        == vec4<f32>(0.0));
    out.tint = vec4<f32>(tint.rgb * tint.a, tint.a);
    out.look = vec4<f32>(backdrop.saturation, backdrop.tint_amount, backdrop.opacity, f32(square));
    out.bounds = vec4<f32>(backdrop.bounds.origin, backdrop.bounds.size);
    return out;
}

// A backdrop replaces what it covers with the blurred copy of it rather than laying that copy
// on top: `dst = mix(dst, blurred, k)`, where k is the coverage times the instance's opacity.
// Over an opaque frame the two are the same picture, since a copy of alpha one hides whatever
// it is laid over. Over a see-through window they are not: a copy of alpha `a` laid over the
// same `a` leaves `a + a(1 - a)`, so every frosted surface came out denser than the window
// around it, at its worst exactly halfway down the transparency slider. With dual-source
// blending the mix is one draw, `fs_backdrop_mix`. Without it the mix takes two draws over one
// instance buffer, `fs_backdrop_punch` for `dst *= (1 - k)` and this one, drawn additively, for
// `dst += blurred * k`, since a single blend cannot carry both k and the sample's own alpha out
// of one fragment.
//
// The tint mixes the copy towards its colour by its amount, alpha and all, so a surface whose
// tint carries the window's own alpha comes out as see-through as the window over whatever it
// covers. The frame holds premultiplied colour, so the tint is premultiplied before the mix.
// Saturation scales the copy's colour away from its grey at the same luma. The scale is linear,
// so it applies to premultiplied colour as it stands, clamped to what the alpha can hold.
@fragment
fn fs_backdrop(input: BackdropVarying) -> @location(0) vec4<f32> {
    let sampled = textureSample(t_sprite, s_sprite, source_uv(frame_point(input.position)));
    return backdrop_shade(input, sampled);
}

// The blurred copy `sampled`, tinted, saturated and scaled by the mix amount for
// the additive half of the mix.
fn backdrop_shade(input: BackdropVarying, sampled: vec4<f32>) -> vec4<f32> {
    return backdrop_tinted(input, sampled) * backdrop_amount(input);
}

// The blurred copy `sampled`, saturated and tinted.
fn backdrop_tinted(input: BackdropVarying, sampled: vec4<f32>) -> vec4<f32> {
    let luma = dot(sampled.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let vivid = clamp(mix(vec3<f32>(luma), sampled.rgb, input.look.x), vec3<f32>(0.0), vec3<f32>(sampled.a));
    return mix(vec4<f32>(vivid, sampled.a), input.tint, input.look.y);
}

// The mix amount k of a pixel: the backdrop's coverage there times its opacity. Square corners take
// the short way through `quad_sdf`, which needs nothing but the bounds.
fn backdrop_amount(input: BackdropVarying) -> f32 {
    let position = frame_point(input.position);
    let half_size = input.bounds.zw / 2.0;
    let to_edge = abs(position - (input.bounds.xy + half_size)) - half_size;
    var distance = max(to_edge.x, to_edge.y);
    if (input.look.w == 0.0) {
        let backdrop = load_backdrop(input.backdrop_id);
        distance = quad_sdf(position, backdrop.bounds, backdrop.corner_radii, backdrop.corner_smoothing);
    }
    return saturate(saturate(0.5 - distance) * input.look.z);
}

/// The hole the blurred copy lands in: alpha alone, blended so the destination keeps `1 - k`
/// of itself, colour and alpha together.
@fragment
fn fs_backdrop_punch(input: BackdropVarying) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, backdrop_amount(input));
}

// --- blur --- //

// A narrow blur runs `fs_gaussian` across and then down at full resolution, with `radius` as
// its standard deviation. A wide one runs a pyramid: `fs_pyramid_down` halves the image level by
// level, `fs_gaussian` blurs the deepest level, and `fs_pyramid_up` grows it back level by level
// to full size. Every pass takes `level` as how many times the texture it reads is halved.
//
// A pass works in texels of the frame at the level it reads. The target and the texture it reads
// can each hold only part of the frame, which `globals` places.
//
// Nothing lies past the frame's edges, so every pass weighs its taps by how much of each falls
// inside the frame and divides by the weight it kept. A blur against an edge then averages what
// is there instead of stretching the border row across the kernel, which made every row that
// scrolled out under the edge flash through the blur on its way. A layer a clip cuts holds
// nothing past the cut either, so its blur stops there the same way: `reach` is the part of the
// frame a pass reads, as left, top, right and bottom in frame pixels.
struct Blur {
    direction: vec2<f32>,
    radius: f32,
    level: u32,
    reach: vec4<f32>,
}

struct BlurVarying {
    @builtin(position) position: vec4<f32>,
}

// The corner of the target a vertex of a strip that covers all of it lies at.
fn target_corner(vertex_id: u32) -> vec4<f32> {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    return vec4<f32>(unit_vertex.x * 2.0 - 1.0, 1.0 - unit_vertex.y * 2.0, 0.0, 1.0);
}

@vertex
fn vs_blur(@builtin(vertex_index) vertex_id: u32) -> BlurVarying {
    var out = BlurVarying();
    out.position = target_corner(vertex_id);
    return out;
}

// Where a point of the frame, in texels of the sampled texture's level, lies in that texture.
fn source_uv(at: vec2<f32>) -> vec2<f32> {
    return (at - globals.source_origin) / vec2<f32>(textureDimensions(t_sprite));
}

// The texels of a texture halved `blur.level` times that a pass reads, as the corners of the
// blur's reach within the frame, grown out to whole texels. A texel the reach only partly covers
// already holds what lies inside it, as a level is made from taps that stay inside, so it counts
// whole, and a reach narrower than a texel still keeps the texel it lies in. A level rounds its
// size up, so its last texel can hang past the frame's edge.
fn blur_extent(blur: Blur) -> vec4<f32> {
    let shrink = f32(1u << blur.level);
    let start = max(blur.reach.xy, vec2<f32>(0.0));
    let end = max(start, min(blur.reach.zw, globals.viewport_size));
    let low = floor(start / shrink);
    return vec4<f32>(low, max(low + 1.0, ceil(end / shrink)));
}

// Where a bilinear fetch at `at`, in texels, lands so it blends only texels within `extent`. A
// tap that straddles the extent's edge reads the edge texel alone, as the sampler's clamp does
// at the edge of the texture.
fn blur_fetch(at: vec2<f32>, extent: vec4<f32>) -> vec2<f32> {
    return clamp(at, extent.xy + 0.5, extent.zw - 0.5);
}

// How much of a texel wide footprint centred at `at`, in texels, lies within `extent` on both
// axes.
fn blur_inside(at: vec2<f32>, extent: vec4<f32>) -> f32 {
    let span = saturate(min(at + 0.5, extent.zw) - max(at - 0.5, extent.xy));
    return span.x * span.y;
}

// How much of a texel wide span centred at `at`, in texels, lies within `start..end` along one
// axis. A gaussian pass reads along one axis only, so a texel's coverage across it is the same
// for every tap and must not weigh the taps against the centre.
fn blur_along(at: f32, start: f32, end: f32) -> f32 {
    return saturate(min(at + 0.5, end) - max(at - 0.5, start));
}

// Pairs neighbouring taps into one bilinear fetch placed between them by their weights, which
// halves the fetches of a plain gaussian. It relies on sampling a texture of the same size as the
// target, so every pair lands between two texel centres along the axis.
@fragment
fn fs_gaussian(input: BlurVarying) -> @location(0) vec4<f32> {
    let blur = load_blur(0u);
    return gaussian_pass(frame_point(input.position), blur.direction, blur.radius, blur_extent(blur));
}

// One gaussian pass along `direction` at `at`, with `radius` as its standard deviation. Every
// tap, the centre too, counts by how much of it lies within `extent` along `direction`: a tap
// past it drops out of the pair it belongs to, and the pass divides by what is left.
fn gaussian_pass(at: vec2<f32>, direction: vec2<f32>, radius: f32, extent: vec4<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(t_sprite));
    let texel = direction / size;
    let uv = source_uv(at);
    let axis = dot(at, direction);
    let start = dot(extent.xy, direction);
    let end = dot(extent.zw, direction);
    let sigma = max(radius, 0.0001);
    let reach = min(ceil(sigma * 3.0), 24.0);
    let spread = 2.0 * sigma * sigma;

    let own = blur_along(axis, start, end);
    var total = own * textureSample(t_sprite, s_sprite, uv);
    var weight = own;
    var inner = 1.0;
    while (inner <= reach) {
        let outer = inner + 1.0;
        let inner_weight = exp(-inner * inner / spread);
        let outer_weight = select(0.0, exp(-outer * outer / spread), outer <= reach);
        for (var side = -1.0; side <= 1.0; side += 2.0) {
            let inner_tap = inner_weight * blur_along(axis + inner * side, start, end);
            let outer_tap = outer_weight * blur_along(axis + outer * side, start, end);
            let pair = inner_tap + outer_tap;
            let shift = texel * (side * (inner * inner_tap + outer * outer_tap) / max(pair, 0.0001));
            total += pair * textureSample(t_sprite, s_sprite, uv + shift);
            weight += pair;
        }
        inner += 2.0;
    }

    return total / max(weight, 0.0001);
}

// Four taps at `centre` plus each of `offsets` and their mirror images, in texels of the texture
// read, each weighed by how much of it falls within `extent`.
fn pyramid_taps(centre: vec2<f32>, offset: vec2<f32>, extent: vec4<f32>) -> vec4<f32> {
    var total = vec4<f32>(0.0);
    var weight = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<f32>(select(-1.0, 1.0, (i & 1u) != 0u), select(-1.0, 1.0, (i & 2u) != 0u));
        let at = centre + offset * corner;
        let tap = blur_inside(at, extent);
        total += tap * textureSample(t_sprite, s_sprite, source_uv(blur_fetch(at, extent)));
        weight += tap;
    }
    return total / max(weight, 0.0001);
}

// Halves the level it reads. A target texel sits over the corner of four source texels, and a
// bilinear tap on each of the four corners around that one averages the four by four texels
// under it.
@fragment
fn fs_pyramid_down(input: BlurVarying) -> @location(0) vec4<f32> {
    let blur = load_blur(0u);
    return pyramid_taps(frame_point(input.position) * 2.0, vec2<f32>(1.0), blur_extent(blur));
}

// Doubles the level it reads, back towards full size. Four bilinear taps half a texel out on
// each diagonal lay a box of one texel over the bilinear tent, which rounds off the corners a
// tent alone leaves at every texel of the level below and keeps its grid from showing.
@fragment
fn fs_pyramid_up(input: BlurVarying) -> @location(0) vec4<f32> {
    let blur = load_blur(0u);
    return pyramid_taps(frame_point(input.position) * 0.5, vec2<f32>(0.5), blur_extent(blur));
}

// A software rasteriser blurs a wide backdrop without a pyramid's passes back up: it runs the
// passes down and the gaussian, and `fs_backdrop_soft` samples the deepest level with a cubic
// B-spline. The passes up write the most texels of the blur into the frame's largest targets,
// and the B-spline at the composite reads that level only under the backdrop itself.

// Samples the texture at `at`, in texels of its level of the frame, through a cubic B-spline: four bilinear taps placed
// so their weights add up to the spline's sixteen. A bilinear tap alone draws a tent between
// texel centres, whose kinks show a shallow level's texels as a grid of soft squares; the spline
// runs smoothly through them.
fn sample_bspline(at: vec2<f32>) -> vec4<f32> {
    let shifted = at - 0.5;
    let base = floor(shifted);
    let f = shifted - base;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let near = w0 + w1;
    let far = w2 + w3;
    let near_at = source_uv(base - 0.5 + w1 / near);
    let far_at = source_uv(base + 1.5 + w3 / far);
    return near.x * near.y * textureSample(t_sprite, s_sprite, near_at)
        + far.x * near.y * textureSample(t_sprite, s_sprite, vec2<f32>(far_at.x, near_at.y))
        + near.x * far.y * textureSample(t_sprite, s_sprite, vec2<f32>(near_at.x, far_at.y))
        + far.x * far.y * textureSample(t_sprite, s_sprite, far_at);
}

// `fs_backdrop` over the deepest level of a blur that never grew back to full size, sampled
// through the B-spline.
@fragment
fn fs_backdrop_soft(input: BackdropVarying) -> @location(0) vec4<f32> {
    let sampled = sample_bspline(frame_point(input.position) / globals.source_shrink);
    return backdrop_shade(input, sampled);
}

// Copies the frame into the window texel for texel. The frame can be larger than the window by
// the overscan past its right and bottom edges, which the copy leaves behind.
@fragment
fn fs_blit(input: BlurVarying) -> @location(0) vec4<f32> {
    return textureLoad(t_sprite, vec2<i32>(input.position.xy), 0);
}

// --- layer masks --- //

// The most taps a side `mask_sample` takes across one pixel of a shrunk layer.
const MASK_TAPS: f32 = 8.0;

struct Mask {
    source_bounds: Bounds,
    fade_bounds: Bounds,
    transform_origin: vec2<f32>,
    translation: vec2<f32>,
    scale: f32,
    fade_top: f32,
    fade_bottom: f32,
    fade_left: f32,
    fade_right: f32,
    pad: f32,
    // The bounds the layer is clipped to in source coordinates, rounded by `corners`.
    clip: Bounds,
    corners: Corners,
    corner_smoothing: f32,
    // How much of the layer its opacity takes away.
    dim: f32,
    // Where the sampled texture starts in the frame, and its size in texels. A layer's own target
    // holds the whole frame, a kept copy of a blurred layer only the part its composite reads.
    texture_origin: vec2<f32>,
    texture_size: vec2<f32>,
}

struct LayerVarying {
    @builtin(position) position: vec4<f32>,
    // Where the sampled texture starts in the frame.
    @location(0) @interpolate(flat) origin: vec2<i32>,
    // How much of the layer its opacity keeps.
    @location(1) @interpolate(flat) keep: f32,
}

@vertex
fn vs_layer(@builtin(vertex_index) vertex_id: u32) -> LayerVarying {
    let mask = load_mask(0u);
    var out = LayerVarying();
    out.position = target_corner(vertex_id);
    out.origin = vec2<i32>(mask.texture_origin);
    out.keep = 1.0 - mask.dim;
    return out;
}

// `fs_mask` for the pixels nothing scales, fades or rounds, which each show one texel of the
// layer. Most of a frame's composites are such pixels and the mask costs several times the load.
@fragment
fn fs_layer(input: LayerVarying) -> @location(0) vec4<f32> {
    return layer_texel(input);
}

// `fs_layer` laid over opaque black, which changes nothing but its alpha.
@fragment
fn fs_layer_on_black(input: LayerVarying) -> @location(0) vec4<f32> {
    return vec4<f32>(layer_texel(input).rgb, 1.0);
}

struct StretchVarying {
    @builtin(position) position: vec4<f32>,
    // The point of the frame the layer is scaled around, and how far it is moved.
    @location(0) @interpolate(flat) transform_origin: vec2<f32>,
    @location(1) @interpolate(flat) translation: vec2<f32>,
    // Where the sampled texture starts in the frame, and its size in texels.
    @location(2) @interpolate(flat) texture_origin: vec2<f32>,
    @location(3) @interpolate(flat) texture_size: vec2<f32>,
    // The layer's scale, and how much of it its opacity keeps.
    @location(4) @interpolate(flat) look: vec2<f32>,
}

@vertex
fn vs_stretch(@builtin(vertex_index) vertex_id: u32) -> StretchVarying {
    let mask = load_mask(0u);
    var out = StretchVarying();
    out.position = target_corner(vertex_id);
    out.transform_origin = mask.transform_origin;
    out.translation = mask.translation;
    out.texture_origin = mask.texture_origin;
    out.texture_size = mask.texture_size;
    out.look = vec2<f32>(mask.scale, 1.0 - mask.dim);
    return out;
}

// `fs_mask` for the inside of a scaled or moved layer, where nothing fades or rounds it and one
// tap reads no texel past its edge. It follows `mask_source` and `mask_uv`.
@fragment
fn fs_stretch(input: StretchVarying) -> @location(0) vec4<f32> {
    let source_point = input.transform_origin
        + (frame_point(input.position) - input.translation - input.transform_origin) / input.look.x;
    let uv = (source_point - input.texture_origin) / input.texture_size;
    return textureSampleLevel(t_sprite, s_sprite, uv, 0.0) * input.look.y;
}

fn layer_texel(input: LayerVarying) -> vec4<f32> {
    let texel = vec2<i32>(frame_point(input.position)) - input.origin;
    return textureLoad(t_sprite, texel, 0) * input.keep;
}

@fragment
fn fs_mask(input: BlurVarying) -> @location(0) vec4<f32> {
    let mask = load_mask(0u);
    let source_point = mask_source(mask, frame_point(input.position));
    let coverage = mask_coverage(mask, frame_point(input.position), source_point);
    if (coverage <= 0.0) {
        return vec4<f32>(0.0);
    }
    return mask_sample(mask, source_point) * coverage;
}

// `fs_mask` for a layer the gaussian has only blurred across, which runs the pass down on the
// way into the frame with `pad` as its standard deviation. It takes one tap per texel rather
// than pairing them, so a source point between texel centres, as a transformed layer has, gets
// the bilinear sample of what the pass down would have stored.
@fragment
fn fs_mask_gaussian(input: BlurVarying) -> @location(0) vec4<f32> {
    let mask = load_mask(0u);
    let source_point = mask_source(mask, frame_point(input.position));
    let coverage = mask_coverage(mask, frame_point(input.position), source_point);
    if (coverage <= 0.0) {
        return vec4<f32>(0.0);
    }
    let size = vec2<f32>(textureDimensions(t_sprite));
    let centre = mask_texel(mask, source_point);
    let uv = mask_uv(mask, centre);
    let texel = vec2<f32>(0.0, 1.0) / size;
    let sigma = max(mask.pad, 0.0001);
    let reach = min(ceil(sigma * 3.0), 24.0);
    let spread = 2.0 * sigma * sigma;

    // the taps past the frame's edge drop out, as in `gaussian_pass`
    let limit = globals.viewport_size.y;
    let own = blur_along(centre.y, 0.0, limit);
    var total = own * textureSample(t_sprite, s_sprite, uv);
    var weight = own;
    var tap = 1.0;
    while (tap <= reach) {
        let tap_weight = exp(-tap * tap / spread);
        let below = tap_weight * blur_along(centre.y + tap, 0.0, limit);
        let above = tap_weight * blur_along(centre.y - tap, 0.0, limit);
        total += below * textureSample(t_sprite, s_sprite, uv + texel * tap);
        total += above * textureSample(t_sprite, s_sprite, uv - texel * tap);
        weight += below + above;
        tap += 1.0;
    }
    return total / max(weight, 0.0001) * coverage;
}

// Where a destination pixel of a layer reads its source, undoing the layer's transform.
fn mask_source(mask: Mask, destination_point: vec2<f32>) -> vec2<f32> {
    return mask.transform_origin
        + (destination_point - mask.translation - mask.transform_origin) / mask.scale;
}

// Where a point of a layer's source lands in the frame, applying the layer's transform.
fn mask_destination(mask: Mask, source_point: vec2<f32>) -> vec2<f32> {
    return mask.transform_origin + (source_point - mask.transform_origin) * mask.scale
        + mask.translation;
}

// Where a point of the frame lies in the texture a composite samples.
fn mask_uv(mask: Mask, frame_point: vec2<f32>) -> vec2<f32> {
    return (frame_point - mask.texture_origin) / mask.texture_size;
}

// Where a layer's source is sampled for a source point: held half a texel inside the texels the
// layer covers and inside the frame, so a stretched edge repeats the layer's last texels rather
// than blending them with whatever lies past it. A pixel centre of an untransformed layer is
// already inside, so its sample does not move.
fn mask_texel(mask: Mask, source_point: vec2<f32>) -> vec2<f32> {
    let low = max(floor(mask.source_bounds.origin), vec2<f32>(0.0)) + 0.5;
    let high = min(
        ceil(mask.source_bounds.origin + mask.source_bounds.size),
        globals.viewport_size,
    ) - 0.5;
    return clamp(source_point, low, max(low, high));
}

// A layer's source averaged over what one destination pixel covers of it. A layer drawn at less
// than half its size covers more than the two by two texels one bilinear tap reads, so it takes a
// grid of taps at most two texels apart, as a mipmap level would, rather than skip most of the
// picture and shimmer as it shrinks. Past `MASK_TAPS` a side the taps spread further apart.
fn mask_sample(mask: Mask, source_point: vec2<f32>) -> vec4<f32> {
    let footprint = 1.0 / mask.scale;
    let taps = clamp(ceil(footprint * 0.5), 1.0, MASK_TAPS);
    if (taps <= 1.0) {
        let uv = mask_uv(mask, mask_texel(mask, source_point));
        return textureSampleLevel(t_sprite, s_sprite, uv, 0.0);
    }
    let spacing = footprint / taps;
    var total = vec4<f32>(0.0);
    for (var row = 0.0; row < taps; row += 1.0) {
        for (var column = 0.0; column < taps; column += 1.0) {
            let offset = (vec2<f32>(column, row) + 0.5 - taps * 0.5) * spacing;
            let uv = mask_uv(mask, mask_texel(mask, source_point + offset));
            total += textureSampleLevel(t_sprite, s_sprite, uv, 0.0);
        }
    }
    return total / (taps * taps);
}

// How much of a destination pixel a layer covers, counting only the part of its source inside
// the frame. An untransformed layer keeps the frame's pixel grid, so a pixel is in or out. A
// transformed one covers each pixel as far as its transformed bounds overlap it, which smooths
// the edge `mask_texel` leaves hard.
fn mask_edge(mask: Mask, destination_point: vec2<f32>, source_point: vec2<f32>) -> f32 {
    let source_start = max(mask.source_bounds.origin, vec2<f32>(0.0));
    let source_end = min(
        mask.source_bounds.origin + mask.source_bounds.size,
        globals.viewport_size,
    );
    if (mask.scale == 1.0 && all(mask.translation == vec2<f32>(0.0))) {
        if (any(source_point < source_start) || any(source_point >= source_end)) {
            return 0.0;
        }
        return 1.0;
    }
    let start = mask_destination(mask, source_start);
    let end = mask_destination(mask, source_end);
    let overlap = clamp(
        min(destination_point + 0.5, end) - max(destination_point - 0.5, start),
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );
    return overlap.x * overlap.y;
}

// How much of a layer reaches a destination pixel: nothing outside the source or the frame, a
// share of the pixel along a transformed edge, and that share faded by the edge fades and the
// layer's opacity.
fn mask_coverage(mask: Mask, destination_point: vec2<f32>, source_point: vec2<f32>) -> f32 {
    let coverage = mask_edge(mask, destination_point, source_point);
    if (coverage <= 0.0) {
        return 0.0;
    }

    let top = source_point.y - mask.fade_bounds.origin.y;
    let bottom = mask.fade_bounds.origin.y + mask.fade_bounds.size.y - source_point.y;

    var fade = 1.0;
    if (mask.fade_top > 0.0) {
        fade = min(fade, smoothstep(0.0, mask.fade_top, top));
    }
    if (mask.fade_bottom > 0.0) {
        fade = min(fade, smoothstep(0.0, mask.fade_bottom, bottom));
    }
    if (mask.fade_left > 0.0) {
        let left = source_point.x - mask.fade_bounds.origin.x;
        fade = min(fade, smoothstep(0.0, mask.fade_left, left));
    }
    if (mask.fade_right > 0.0) {
        let right = mask.fade_bounds.origin.x + mask.fade_bounds.size.x - source_point.x;
        fade = min(fade, smoothstep(0.0, mask.fade_right, right));
    }
    // A layer clipped to rounded corners covers each pixel as far as it lies inside them,
    // measured in frame pixels so the curve antialiases over one pixel at any scale.
    let corners = mask.corners;
    if (corners.top_left > 0.0 || corners.top_right > 0.0 || corners.bottom_right > 0.0
        || corners.bottom_left > 0.0) {
        let outside = quad_sdf(source_point, mask.clip, corners, mask.corner_smoothing);
        fade *= saturate(0.5 - outside * mask.scale);
    }

    return coverage * fade * (1.0 - mask.dim);
}
