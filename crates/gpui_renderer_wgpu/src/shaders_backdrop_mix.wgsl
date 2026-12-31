
// --- backdrops mixed in one blend --- //

// With dual-source blending a backdrop mixes into what it covers in one draw,
// `dst = src0 + dst * (1 - src1.a)`, colour and alpha alike, so the target rounds the mix once.
// `fs_backdrop_punch` followed by `fs_backdrop` rounded twice and left lines across a flat colour.
struct BackdropMix {
    @location(0) @blend_src(0) color: vec4<f32>,
    @location(0) @blend_src(1) amount: vec4<f32>,
}

@fragment
fn fs_backdrop_mix(input: BackdropVarying) -> BackdropMix {
    let backdrop = load_backdrop(input.backdrop_id);
    let position = frame_point(input.position);
    let sampled = textureSample(t_sprite, s_sprite, source_uv(position));
    let amount = backdrop_amount(backdrop, position);
    return BackdropMix(backdrop_tinted(backdrop, sampled) * amount, vec4<f32>(amount));
}

@fragment
fn fs_backdrop_soft_mix(input: BackdropVarying) -> BackdropMix {
    let backdrop = load_backdrop(input.backdrop_id);
    let sampled = sample_bspline(frame_point(input.position) / globals.source_shrink);
    let amount = backdrop_amount(backdrop, frame_point(input.position));
    return BackdropMix(backdrop_tinted(backdrop, sampled) * amount, vec4<f32>(amount));
}
