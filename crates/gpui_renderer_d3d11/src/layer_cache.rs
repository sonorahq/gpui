//! Keeps the rendered/blurred result of filtered layers that a frame draws identically across
//! consecutive frames, so static blurred lyrics lines, steady sheets, and slow-ticking shaders
//! are composited from their cached copy instead of being redrawn and re-blurred every frame.

use std::hash::Hasher as _;

use gpui::{
    AtlasTextureId, Bounds, DrawOrder, LayerEffect, MonochromeSprite, PolychromeSprite,
    PrimitiveBatch, Quad, ScaledPixels, Scene, ShaderQuad, Shadow, Size, SpriteAnimationId,
    SubpixelSprite, Underline, point,
};
use gpui_util::collections::{FxHashMap, FxHashSet, FxHasher};
use smallvec::{SmallVec, smallvec};
use windows::Win32::Graphics::Direct3D11::ID3D11ShaderResourceView;

/// How many frames the copy of a group that rises on a grid coarser than a pixel outlives the
/// last frame that used it.
const LINGER_FRAMES: u32 = 8;

/// Minimum non-blur, non-shader primitives in a masked/opaque layer to justify caching it.
const MIN_MASKED_PRIMITIVES: usize = 4;

/// The layers a frame composites through one target, as effect indices in the order the frame
/// opens them: a layer and the siblings with the same filter that merge into it.
pub(crate) type Group = SmallVec<[usize; 2]>;

/// What a frame does with one group of layers.
pub(crate) enum Plan {
    /// Draws and blurs the group as usual.
    Draw,
    /// Draws and blurs the group, then keeps a copy of `region` under this key.
    Record {
        hash: u64,
        key: Vec<u8>,
        region: [u32; 4],
    },
    /// Skips drawing and blurring the group and composites the copy kept under this key, placed
    /// with its top-left corner at `origin`.
    Reuse { hash: u64, origin: [u32; 2] },
}

/// The cached D3D11 texture copy of one layer group's pre-composite output.
struct Entry {
    /// Full serialized inputs backing this texture so hash collisions never alias.
    key: Vec<u8>,
    view: Option<ID3D11ShaderResourceView>,
    region: [u32; 4],
    used: bool,
    lingers: bool,
    idle: u32,
}

/// Kept layer copies between frames, keyed by the groups planned in each scene.
#[derive(Default)]
pub(crate) struct LayerCache {
    entries: FxHashMap<u64, Entry>,
    seen: FxHashMap<u64, u32>,
    frame: u32,
    lingering: FxHashSet<u64>,
    last: Vec<(Vec<u8>, u64)>,
    held_px: u64,
}

impl LayerCache {
    /// Advances the frame counter and clears per-frame usage marks.
    pub(crate) fn begin(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        let frame = self.frame;
        self.seen
            .retain(|_, seen| frame.wrapping_sub(*seen) <= LINGER_FRAMES);
        self.lingering.clear();
        for entry in self.entries.values_mut() {
            entry.used = false;
        }
    }

    /// Decides whether group `index` with key `key` and copy region `region` should be drawn,
    /// drawn and recorded into cache, or composited directly from cache.
    pub(crate) fn plan(
        &mut self,
        index: usize,
        key: &[u8],
        region: [u32; 4],
        rises: bool,
        lingers: bool,
        budget_px: u64,
    ) -> Plan {
        if self.last.len() <= index {
            self.last.resize_with(index + 1, Default::default);
        }
        let last = &mut self.last[index];
        if last.0 != key {
            last.0.clear();
            last.0.extend_from_slice(key);
            last.1 = hash(key);
        }
        let hash = last.1;
        let frame = self.frame;
        let window = match lingers {
            true => LINGER_FRAMES,
            false => 1,
        };
        let seen = self
            .seen
            .insert(hash, frame)
            .is_some_and(|seen| seen != frame && frame.wrapping_sub(seen) <= window);
        if let Some(entry) = self.entries.get_mut(&hash)
            && entry.key == key
            && same_place(entry.region, region, rises)
        {
            entry.used = true;
            return Plan::Reuse {
                hash,
                origin: [region[0], region[1]],
            };
        }
        let area = region[2] as u64 * region[3] as u64;
        match seen && area > 0 && self.held_px + area <= budget_px {
            true => {
                if lingers {
                    self.lingering.insert(hash);
                }
                Plan::Record {
                    hash,
                    key: key.to_vec(),
                    region,
                }
            }
            false => Plan::Draw,
        }
    }

    /// Returns the SRV and pixel dimensions `[width, height]` of a cached layer copy.
    pub(crate) fn entry(&self, hash: u64) -> Option<(Option<ID3D11ShaderResourceView>, [u32; 2])> {
        self.entries
            .get(&hash)
            .map(|entry| (entry.view.clone(), [entry.region[2], entry.region[3]]))
    }

    /// Inserts a newly recorded GPU texture copy into the cache.
    pub(crate) fn insert(
        &mut self,
        hash: u64,
        key: Vec<u8>,
        view: Option<ID3D11ShaderResourceView>,
        region: [u32; 4],
    ) {
        self.held_px += region[2] as u64 * region[3] as u64;
        if let Some(old) = self.entries.insert(
            hash,
            Entry {
                key,
                view,
                region,
                used: true,
                lingers: self.lingering.remove(&hash),
                idle: 0,
            },
        ) {
            self.held_px -= old.region[2] as u64 * old.region[3] as u64;
        }
    }

    /// Drops entries not reused in the finished frame unless they linger within `LINGER_FRAMES`.
    pub(crate) fn finish(&mut self) {
        let held_px = &mut self.held_px;
        self.entries.retain(|_, entry| {
            entry.idle = match entry.used {
                true => 0,
                false => entry.idle + 1,
            };
            let kept = entry.used || (entry.lingers && entry.idle <= LINGER_FRAMES);
            if !kept {
                *held_px -= entry.region[2] as u64 * entry.region[3] as u64;
            }
            kept
        });
    }

    /// Drops all cached textures, such as on resize, device loss, or extended idle.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.seen.clear();
        self.lingering.clear();
        self.last.clear();
        self.held_px = 0;
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Computes the exact sequence of layer groups a frame opens and merges in `batches`.
pub(crate) fn plan_groups(
    scene: &Scene,
    batches: &[PrimitiveBatch],
    depth: usize,
    extent: Size<ScaledPixels>,
    groups: &mut Vec<Group>,
) {
    groups.clear();
    let mut stack: SmallVec<[(usize, usize, Bounds<ScaledPixels>); 8]> = SmallVec::new();
    let mut wanted: SmallVec<[usize; 8]> = SmallVec::new();
    for batch in batches {
        wanted.clear();
        if let Some(index) = scene.filtered(scene.batch_order(batch)) {
            filter_chain(scene, index, &mut wanted);
        }
        let shared = stack
            .iter()
            .zip(wanted.iter())
            .take_while(|((open, _, _), next)| open == *next)
            .count();
        let mut merged = false;
        while stack.len() > shared {
            if stack.len() == shared + 1
                && wanted.len() == stack.len()
                && let Some((open, group, reach)) = stack.last_mut()
                && scene.effects[*open].can_merge_with(&scene.effects[wanted[shared]])
                && *reach == scene.effects[wanted[shared]].blur_reach(extent)
            {
                *open = wanted[shared];
                groups[*group].push(wanted[shared]);
                merged = true;
                break;
            }
            stack.pop();
        }
        for index in wanted.iter().skip(shared + usize::from(merged)) {
            if stack.len() >= depth {
                break;
            }
            let reach = scene.effects[*index].blur_reach(extent);
            stack.push((*index, groups.len(), reach));
            groups.push(smallvec![*index]);
        }
    }
}

/// Fills `chain` with layer `index` and every enclosing layer, outermost first.
pub(crate) fn filter_chain(scene: &Scene, index: usize, chain: &mut SmallVec<[usize; 8]>) {
    chain.clear();
    let mut walk = Some(index);
    while let Some(layer) = walk {
        chain.push(layer);
        walk = scene.effects[layer].parent;
    }
    chain.reverse();
}

/// Returns the combined destination clip across all sibling layers merged in `group`.
pub(crate) fn group_clip(scene: &Scene, group: &[usize]) -> Bounds<ScaledPixels> {
    let mut members = group.iter().map(|index| scene.effects[*index]);
    let first = members.next().map(|layer| layer.destination_clip());
    members.fold(first.unwrap_or_default(), |span, layer| {
        span.union(&layer.destination_clip())
    })
}

/// Serializes all scene inputs that determine a group's pre-composite texture output.
///
/// Covers blurred layers (unless scaled), steady custom shader layers (such as scaled `Ambient`),
/// and multi-primitive masked/opaque layers (such as `LyricsSheet` `fade_edges` or `layer_opacity`
/// connected-script text rows). Returns `false` if the group reads behind itself or uses unsupported
/// primitives (`Backdrops`, `Paths`, `Surfaces`, `NativeViews`).
pub(crate) fn write_key(
    scene: &Scene,
    group: &[usize],
    blurred: Bounds<ScaledPixels>,
    rise: f32,
    textures: &mut SmallVec<[AtlasTextureId; 4]>,
    key: &mut Vec<u8>,
) -> bool {
    key.clear();
    textures.clear();
    let (Some(first), Some(last)) = (group.first(), group.last()) else {
        return false;
    };
    let first = scene.effects[*first];
    let (start, end) = (first.start, scene.effects[*last].end);
    if end <= start || (first.filter.blurs() && first.filter.scales()) {
        return false;
    }
    let within = |order: DrawOrder| (start..end).contains(&order);
    let shaders = within_range(&scene.shaders, |item| item.order, start, end);
    if !(within_range(&scene.backdrops, |item| item.order, start, end).is_empty()
        && within_range(&scene.paths, |item| item.order(), start, end).is_empty()
        && within_range(&scene.surfaces, |item| item.order, start, end).is_empty()
        && within_range(&scene.native_views, |item| item.order, start, end).is_empty())
    {
        return false;
    }

    let shadows = within_range(&scene.shadows, |item| item.order, start, end);
    let quads = within_range(&scene.quads, |item| item.order, start, end);
    let underlines = within_range(&scene.underlines, |item| item.order, start, end);
    let mono_sprites = within_range(&scene.monochrome_sprites, |item| item.order, start, end);
    let subpixel_sprites = within_range(&scene.subpixel_sprites, |item| item.order, start, end);
    let poly_sprites = within_range(&scene.polychrome_sprites, |item| item.order, start, end);

    let layers = scene.effects.partition_point(|layer| layer.start < start);
    let has_nested = scene.effects[layers..]
        .iter()
        .enumerate()
        .take_while(|(_, layer)| within(layer.start))
        .any(|(offset, _)| !group.contains(&(layers + offset)));

    if !first.filter.blurs() && shaders.is_empty() && !has_nested {
        let count = shadows.len()
            + quads.len()
            + underlines.len()
            + mono_sprites.len()
            + subpixel_sprites.len()
            + poly_sprites.len();
        if !first.filter.masks() || count < MIN_MASKED_PRIMITIVES {
            return false;
        }
    }

    let lift = |bounds: Bounds<ScaledPixels>| Bounds {
        origin: point(bounds.origin.x, ScaledPixels(bounds.origin.y.0 - rise)),
        size: bounds.size,
    };
    push_bounds(key, lift(blurred));
    push(key, &first.filter.blur.to_bits());
    push(key, &(group.len() as u32));

    for (index, layer) in scene.effects[layers..]
        .iter()
        .enumerate()
        .take_while(|(_, layer)| within(layer.start))
    {
        match group.contains(&(layers + index)) {
            true => {
                push(key, &(layer.start - start));
                push(key, &(layer.end.saturating_sub(start)));
            }
            false => push_layer(key, layer, start, rise),
        }
    }

    push(key, &(shadows.len() as u32));
    for shadow in shadows {
        let mut plain: Shadow = *shadow;
        plain.order -= start;
        plain.bounds = Bounds::default();
        plain.content_mask = Default::default();
        plain.shape_bounds = Bounds::default();
        plain.element_bounds = Bounds::default();
        push(key, &plain);
        push_bounds(key, lift(shadow.bounds));
        push_mask(key, lift(shadow.content_mask.bounds), lift(shadow.bounds));
        push_bounds(key, lift(shadow.shape_bounds));
        push_bounds(key, lift(shadow.element_bounds));
    }

    push(key, &(quads.len() as u32));
    for quad in quads {
        let mut plain: Quad = *quad;
        plain.order -= start;
        plain.bounds = Bounds::default();
        plain.content_mask = Default::default();
        push(key, &plain);
        push_bounds(key, lift(quad.bounds));
        push_mask(key, lift(quad.content_mask.bounds), lift(quad.bounds));
    }

    push(key, &(shaders.len() as u32));
    for shader in shaders {
        let mut plain: ShaderQuad = *shader;
        plain.order -= start;
        plain.bounds = Bounds::default();
        plain.content_mask = Default::default();
        push(key, &plain);
        push_bounds(key, lift(shader.bounds));
        push_mask(key, lift(shader.content_mask.bounds), lift(shader.bounds));
    }

    push(key, &(underlines.len() as u32));
    for underline in underlines {
        let mut plain: Underline = *underline;
        plain.order -= start;
        plain.bounds = Bounds::default();
        plain.content_mask = Default::default();
        push(key, &plain);
        push_bounds(key, lift(underline.bounds));
        push_mask(
            key,
            lift(underline.content_mask.bounds),
            lift(underline.bounds),
        );
    }

    push(key, &(mono_sprites.len() as u32));
    for sprite in mono_sprites {
        let mut plain: MonochromeSprite = *sprite;
        plain.order -= start;
        plain.animation = SpriteAnimationId::NONE;
        plain.bounds = Bounds::default();
        plain.content_mask = Default::default();
        push(key, &plain);
        push_bounds(key, lift(sprite.bounds));
        push_mask(key, lift(sprite.content_mask.bounds), lift(sprite.bounds));
        note_texture(textures, sprite.tile.texture_id);
    }

    push(key, &(subpixel_sprites.len() as u32));
    for sprite in subpixel_sprites {
        let mut plain: SubpixelSprite = *sprite;
        plain.order -= start;
        plain.bounds = Bounds::default();
        plain.content_mask = Default::default();
        push(key, &plain);
        push_bounds(key, lift(sprite.bounds));
        push_mask(key, lift(sprite.content_mask.bounds), lift(sprite.bounds));
        note_texture(textures, sprite.tile.texture_id);
    }

    push(key, &(poly_sprites.len() as u32));
    for sprite in poly_sprites {
        let mut plain: PolychromeSprite = *sprite;
        plain.order -= start;
        plain.bounds = Bounds::default();
        plain.content_mask = Default::default();
        push(key, &plain);
        push_bounds(key, lift(sprite.bounds));
        push_mask(key, lift(sprite.content_mask.bounds), lift(sprite.bounds));
        note_texture(textures, sprite.tile.texture_id);
    }

    true
}

/// Whether `group`'s contents render identically when shifted vertically by whole grid steps.
pub(crate) fn rises(scene: &Scene, group: &[usize]) -> bool {
    let (Some(first), Some(last)) = (group.first(), group.last()) else {
        return false;
    };
    let first = scene.effects[*first];
    if first.filter.transforms() {
        return false;
    }
    let (start, end) = (first.start, scene.effects[*last].end);
    let layers = scene.effects.partition_point(|layer| layer.start < start);
    let nested = scene.effects[layers..]
        .iter()
        .enumerate()
        .take_while(|(_, layer)| (start..end).contains(&layer.start))
        .any(|(index, _)| !group.contains(&(layers + index)));
    !nested
        && within_range(&scene.shaders, |item| item.order, start, end).is_empty()
        && within_range(&scene.shadows, |item| item.order, start, end).is_empty()
        && within_range(&scene.underlines, |item| item.order, start, end).is_empty()
        && within_range(&scene.polychrome_sprites, |item| item.order, start, end).is_empty()
        && within_range(&scene.quads, |item| item.order, start, end)
            .iter()
            .all(|quad| quad.background.as_solid().is_some())
        && within_range(&scene.monochrome_sprites, |item| item.order, start, end)
            .iter()
            .all(|sprite| sprite.transformation == Default::default())
        && within_range(&scene.subpixel_sprites, |item| item.order, start, end)
            .iter()
            .all(|sprite| sprite.transformation == Default::default())
}

fn same_place(kept: [u32; 4], region: [u32; 4], rises: bool) -> bool {
    match rises {
        true => kept[0] == region[0] && kept[2] == region[2] && kept[3] == region[3],
        false => kept == region,
    }
}

pub(crate) fn push<T: Copy>(key: &mut Vec<u8>, value: &T) {
    // SAFETY: `Scene` primitives are `repr(C)` plain data uploaded byte-for-byte to D3D11 buffers.
    let bytes =
        unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) };
    key.extend_from_slice(bytes);
}

fn hash(key: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(key);
    hasher.finish()
}

fn push_layer(key: &mut Vec<u8>, layer: &LayerEffect, start: DrawOrder, rise: f32) {
    push(key, &(layer.start - start));
    push(key, &(layer.end.saturating_sub(start)));
    push_layer_look(key, layer, rise);
}

pub(crate) fn push_layer_look(key: &mut Vec<u8>, layer: &LayerEffect, rise: f32) {
    for bounds in [
        layer.source_bounds,
        layer.destination_bounds,
        layer.content_mask,
        layer.filter.clip,
    ] {
        push_bounds(
            key,
            Bounds {
                origin: point(bounds.origin.x, ScaledPixels(bounds.origin.y.0 - rise)),
                size: bounds.size,
            },
        );
    }
    let filter = layer.filter;
    for value in [
        layer.transform_origin.x.0,
        layer.transform_origin.y.0 - rise,
        filter.blur,
        filter.fade_top,
        filter.fade_bottom,
        filter.fade_left,
        filter.fade_right,
        filter.scale,
        filter.translate.x.0,
        filter.translate.y.0,
        filter.corners.top_left.0,
        filter.corners.top_right.0,
        filter.corners.bottom_right.0,
        filter.corners.bottom_left.0,
        filter.corner_smoothing,
    ] {
        push(key, &value.to_bits());
    }
}

pub(crate) fn push_bounds(key: &mut Vec<u8>, bounds: Bounds<ScaledPixels>) {
    for value in [
        bounds.origin.x.0,
        bounds.origin.y.0,
        bounds.size.width.0,
        bounds.size.height.0,
    ] {
        push(key, &value.to_bits());
    }
}

fn push_mask(key: &mut Vec<u8>, mask: Bounds<ScaledPixels>, bounds: Bounds<ScaledPixels>) {
    let holds = mask.origin.x <= bounds.origin.x
        && mask.origin.y <= bounds.origin.y
        && mask.bottom_right().x >= bounds.bottom_right().x
        && mask.bottom_right().y >= bounds.bottom_right().y;
    push(key, &u32::from(holds));
    if !holds {
        push_bounds(key, mask);
    }
}

fn within_range<T>(
    items: &[T],
    order: impl Fn(&T) -> DrawOrder,
    start: DrawOrder,
    end: DrawOrder,
) -> &[T] {
    let first = items.partition_point(|item| order(item) < start);
    let last = first + items[first..].partition_point(|item| order(item) < end);
    &items[first..last]
}

fn note_texture(textures: &mut SmallVec<[AtlasTextureId; 4]>, id: AtlasTextureId) {
    if !textures.contains(&id) {
        textures.push(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unused_non_lingering_entry_is_evicted_after_finish() {
        let mut cache = LayerCache::default();
        let region = [0, 0, 128, 64];
        let key = vec![1, 2, 3, 4];
        let h = hash(&key);

        cache.begin();
        cache.insert(h, key, None, region);
        cache.finish();
        assert_eq!(cache.len(), 1);

        cache.begin();
        cache.finish();
        assert_eq!(cache.len(), 0);
    }
}
