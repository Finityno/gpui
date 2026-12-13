// --- subpixel sprites --- //

// `SpriteEffect` and `sprite_effect_intensity` come from `shaders.wgsl`: this
// file is only ever compiled appended to that module, so redeclaring them here
// is a WGSL redefinition error.

struct SubpixelSprite {
    order: u32,
    pad: u32,
    tile: AtlasTile,
    bounds: Bounds,
    content_mask: Bounds,
    color: Hsla,
    effect: SpriteEffect,
    transformation: TransformationMatrix,
    rounded_clip: u32,
    clip_padding: u32,
}
@group(1) @binding(0) var<storage, read> b_subpixel_sprites: array<SubpixelSprite>;

struct SubpixelSpriteOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) tile_position: vec2<f32>,
    @location(7) @interpolate(flat) tile_texel_centers: vec4<f32>,
    @location(1) local_position: vec2<f32>,
    @location(2) @interpolate(flat) color: vec4<f32>,
    @location(3) @interpolate(flat) sprite_id: u32,
    @location(4) clip_distances: vec4<f32>,
    @location(5) @interpolate(flat) effect_kind: u32,
    @location(6) @interpolate(flat) rounded_clip: u32,
}

struct SubpixelSpriteFragmentOutput {
    @location(0) @blend_src(0) foreground: vec4<f32>,
    @location(0) @blend_src(1) alpha: vec4<f32>,
}

@vertex
fn vs_subpixel_sprite(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> SubpixelSpriteOutput {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let sprite = b_subpixel_sprites[instance_id];

    var out = SubpixelSpriteOutput();
    out.position = to_device_position_transformed(unit_vertex, sprite.bounds, sprite.transformation);
    out.tile_texel_centers = tile_texel_centers(sprite.tile);
    out.tile_position = to_tile_position(unit_vertex, sprite.tile);
    out.local_position = sprite.bounds.origin + unit_vertex * sprite.bounds.size;
    out.color = hsla_to_rgba(sprite.color);
    out.sprite_id = instance_id;
    out.clip_distances = distance_from_clip_rect_transformed(unit_vertex, sprite.bounds, sprite.content_mask, sprite.transformation);
    out.effect_kind = sprite.effect.kind;
    out.rounded_clip = sprite.rounded_clip;
    return out;
}

@fragment
fn fs_subpixel_sprite(input: SubpixelSpriteOutput) -> SubpixelSpriteFragmentOutput {
    let base_color = input.color;
    var sample = textureSample(t_sprite, s_sprite, clamp(input.tile_position, input.tile_texel_centers.xy, input.tile_texel_centers.zw)).rgb;
    if (gamma_params.is_bgr != 0u) {
        sample = sample.bgr;
    }
    let base_alpha_corrected = apply_contrast_and_gamma_correction3(
        sample,
        base_color.rgb,
        gamma_params.subpixel_enhanced_contrast,
        gamma_params.gamma_ratios,
    );

    // Alpha clip after using the derivatives.
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return rounded_subpixel_clip(SubpixelSpriteFragmentOutput(vec4<f32>(0.0), vec4<f32>(0.0)), rounded_clip_coverage(input.rounded_clip, input.position.xy));
    }

    // Unshimmered text is the overwhelmingly common case, and the shimmer path
    // below costs it a second full `apply_contrast_and_gamma_correction3` pass
    // (per subpixel channel) plus a storage-buffer read per fragment. Bail out
    // before any of it.
    if (input.effect_kind != SPRITE_EFFECT_SHIMMER) {
        var plain = SubpixelSpriteFragmentOutput();
        plain.foreground = vec4<f32>(base_color.rgb, 1.0);
        plain.alpha = vec4<f32>(base_color.a * base_alpha_corrected, 1.0);
        return rounded_subpixel_clip(plain, rounded_clip_coverage(input.rounded_clip, input.position.xy));
    }

    let sprite = b_subpixel_sprites[input.sprite_id];
    let highlight_color = hsla_to_rgba(sprite.effect.highlight_color);
    let intensity = sprite_effect_intensity(sprite.effect, input.local_position);
    let highlight_alpha_corrected = apply_contrast_and_gamma_correction3(
        sample,
        highlight_color.rgb,
        gamma_params.subpixel_enhanced_contrast,
        gamma_params.gamma_ratios,
    );
    let base_alpha = base_color.a * base_alpha_corrected;
    let overlay_alpha = highlight_color.a * intensity * highlight_alpha_corrected;
    let combined_alpha = overlay_alpha + base_alpha * (vec3<f32>(1.0) - overlay_alpha);
    var combined_rgb = base_color.rgb;
    if (any(combined_alpha > vec3<f32>(0.0))) {
        combined_rgb =
            (highlight_color.rgb * overlay_alpha +
             base_color.rgb * base_alpha * (vec3<f32>(1.0) - overlay_alpha)) /
            combined_alpha;
    }

    var out = SubpixelSpriteFragmentOutput();
    out.foreground = vec4<f32>(combined_rgb, 1.0);
    out.alpha = vec4<f32>(combined_alpha, 1.0);
    return rounded_subpixel_clip(out, rounded_clip_coverage(input.rounded_clip, input.position.xy));
}

fn rounded_subpixel_clip(value: SubpixelSpriteFragmentOutput, coverage: f32) -> SubpixelSpriteFragmentOutput {
    return SubpixelSpriteFragmentOutput(vec4<f32>(value.foreground.rgb, value.foreground.a * coverage), value.alpha * coverage);
}
