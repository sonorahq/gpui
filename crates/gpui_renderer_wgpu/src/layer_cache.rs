//! Keeps the blurred result of filtered layers that a frame draws exactly as the frame before, so
//! a layer that stands still is composited from its copy instead of being drawn and blurred again.

use gpui::{
    AtlasTextureId, Bounds, DrawOrder, LayerEffect, MonochromeSprite, PolychromeSprite,
    PrimitiveBatch, Quad, ScaledPixels, Scene, Shadow, Size, SpriteAnimationId, SubpixelSprite,
    Underline, point,
};
use gpui_util::collections::{FxHashMap, FxHashSet, FxHasher};
use smallvec::{SmallVec, smallvec};
use std::hash::Hasher as _;

/// How many frames the copy of a group that rises on a grid coarser than a pixel outlives the last
/// frame that used it. A pyramid blur repeats only after a move by a whole number of its deepest
/// texels, so a layer scrolling by a few pixels a frame comes back to each copy every few frames.
const LINGER_FRAMES: u32 = 8;

/// The layers a frame composites through one target, as effect indices in the order the frame
/// opens them: a layer and the siblings with the same filter that merge into it.
pub(crate) type Group = SmallVec<[usize; 2]>;

/// What a frame does with one group of layers.
pub(crate) enum Plan {
    /// Draws and blurs the group as usual.
    Draw,
    /// Draws and blurs the group, then keeps a copy of `region`, the part of the frame its
    /// composite reads, under this key.
    Record {
        hash: u64,
        key: Vec<u8>,
        region: [u32; 4],
    },
    /// Skips drawing and blurring the group and composites the copy kept under this key, which
    /// this frame places with its top left corner at `origin`.
    Reuse { hash: u64, origin: [u32; 2] },
}

/// The copy of one group's blurred result.
pub(crate) struct Entry {
    /// Everything the group's pixels follow from. An entry is reused only for equal bytes, so a
    /// colliding hash never shows the wrong layer.
    key: Vec<u8>,
    /// Holds the copy. Kept alive by `bind_group` too, which samples it.
    _texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    /// The part of the frame the copy holds: left, top, width and height in device pixels.
    region: [u32; 4],
    /// Whether the frame being recorded reused or recorded the entry. Entries no frame used are
    /// dropped once it is submitted, unless they linger.
    used: bool,
    /// Whether the entry outlives frames that do not use it, for up to `LINGER_FRAMES`.
    lingers: bool,
    /// How many frames in a row have not used the entry.
    idle: u32,
}

/// The copies kept between frames, with the keys of the groups the last frame drew.
#[derive(Default)]
pub(crate) struct LayerCache {
    entries: FxHashMap<u64, Entry>,
    /// The frame each key a group could have kept was last planned in. A group is copied only
    /// once a second frame draws it unchanged, the frame right after for most groups and within
    /// `LINGER_FRAMES` for one that lingers, so layers that change every frame cost no copies.
    seen: FxHashMap<u64, u32>,
    /// Counts the frames planned, for `seen`.
    frame: u32,
    /// The keys this frame records for groups that linger, until their copies come in.
    lingering: FxHashSet<u64>,
    /// The key and hash each group had the last time a frame planned it, by the group's place in
    /// the frame, so a group that did not change is not hashed again.
    last: Vec<(Vec<u8>, u64)>,
    /// The pixels every entry holds together.
    held_px: u64,
}

impl LayerCache {
    /// Starts a frame: no entry is used yet.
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

    /// Decides what the frame does with the `index`th group of the frame, whose key is `key`, its
    /// composite reading `region` of the frame. A copy is kept only while all copies together hold no more than
    /// `budget_px` pixels. A group whose key `rises` holds its vertical places relative to its
    /// region, so its copy serves it moved up or down by whole pixels as well. A group that
    /// `lingers` keeps its copy through frames that do not use it, since its key holds where it
    /// stands on a grid and it comes back to that place every few frames.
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

    /// How many copies are kept.
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// The bind group that samples the copy kept under `hash`, and the size of the part of the
    /// frame it holds.
    pub(crate) fn entry(&self, hash: u64) -> Option<(&wgpu::BindGroup, [u32; 2])> {
        self.entries
            .get(&hash)
            .map(|entry| (&entry.bind_group, [entry.region[2], entry.region[3]]))
    }

    /// Keeps `texture` as the copy of the group recorded under `hash`.
    pub(crate) fn insert(
        &mut self,
        hash: u64,
        key: Vec<u8>,
        texture: wgpu::Texture,
        bind_group: wgpu::BindGroup,
        region: [u32; 4],
    ) {
        self.held_px += region[2] as u64 * region[3] as u64;
        if let Some(old) = self.entries.insert(
            hash,
            Entry {
                key,
                _texture: texture,
                bind_group,
                region,
                used: true,
                lingers: self.lingering.remove(&hash),
                idle: 0,
            },
        ) {
            self.held_px -= old.region[2] as u64 * old.region[3] as u64;
        }
    }

    /// Ends a frame: drops every entry it neither reused nor recorded, except one that lingers
    /// and has not been idle for longer than `LINGER_FRAMES`.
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

    /// Drops every entry, as when the frame changes size or the window goes idle.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.seen.clear();
        self.lingering.clear();
        self.last.clear();
        self.held_px = 0;
    }
}

/// Works out which layers a frame opens and which siblings merge into them, walking the batches
/// the way `record_frame` does, so a group's contents are known before it opens. `depth` is how
/// deeply layers can nest, `extent` the size of the frame their blurs read within.
pub(crate) fn plan_groups(
    scene: &Scene,
    batches: &[PrimitiveBatch],
    depth: usize,
    extent: Size<ScaledPixels>,
    groups: &mut Vec<Group>,
) {
    groups.clear();
    // The effect on top of each open entry, the group it opened and how far that group's blur
    // reads.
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

/// Fills `chain` with the layer `index` and every layer that encloses it, outermost first, as
/// [`Scene::filter_chain`] lists them, without allocating for each batch.
pub(crate) fn filter_chain(scene: &Scene, index: usize, chain: &mut SmallVec<[usize; 8]>) {
    chain.clear();
    let mut walk = Some(index);
    while let Some(layer) = walk {
        chain.push(layer);
        walk = scene.effects[layer].parent;
    }
    chain.reverse();
}

/// The span a group composites through: the union of its layers' `clips`, as `record_frame` grows
/// it while siblings merge.
pub(crate) fn group_clip(clips: &[Bounds<ScaledPixels>], group: &[usize]) -> Bounds<ScaledPixels> {
    group
        .iter()
        .map(|index| clips[*index])
        .filter(|clip| !clip.is_empty())
        .reduce(|span, clip| span.union(&clip))
        .unwrap_or_default()
}

/// Writes into `key` everything a group's blurred result follows from: the area `blurred` the
/// blur covers, the blur and orders of the group's layers, every layer nested in them in full,
/// and every primitive they hold, with orders taken from where the group starts. What only its
/// composite uses, such as an edge fade, rounded corners or a translation, is left out, since the
/// composite runs every frame. Every vertical place is written less `rise`, so a group the caller
/// lets rise is keyed apart from where it stands. Collects the atlas textures its sprites sample
/// into `textures`, whose generations the caller adds. Returns false for a group that cannot be
/// kept: one that does not blur, unless it holds a custom shader, which can cost as much to draw as
/// a blur, one that is scaled and blurs, or one that holds something drawn from more than its
/// instance data (backdrops, paths, surfaces and native views).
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
    let shaders = within_range(&scene.shaders, |item| item.order, start, end);
    let costly = match first.filter.blurs() {
        true => !first.filter.scales(),
        false => !shaders.is_empty(),
    };
    if !costly || end <= start {
        return false;
    }
    let within = |order: DrawOrder| (start..end).contains(&order);
    if !(within_range(&scene.backdrops, |item| item.order, start, end).is_empty()
        && within_range(&scene.paths, |item| item.order(), start, end).is_empty()
        && within_range(&scene.surfaces, |item| item.order, start, end).is_empty()
        && within_range(&scene.native_views, |item| item.order, start, end).is_empty())
    {
        return false;
    }

    let lift = |bounds: Bounds<ScaledPixels>| Bounds {
        origin: point(bounds.origin.x, ScaledPixels(bounds.origin.y.0 - rise)),
        size: bounds.size,
    };
    push_bounds(key, lift(blurred));
    push(key, &first.filter.blur.to_bits());
    push(key, &(group.len() as u32));
    let layers = scene.effects.partition_point(|layer| layer.start < start);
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

    push(key, &(shaders.len() as u32));
    for shader in shaders {
        let mut plain = *shader;
        plain.order -= start;
        push(key, &plain);
    }
    let shadows = within_range(&scene.shadows, |item| item.order, start, end);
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
    let quads = within_range(&scene.quads, |item| item.order, start, end);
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
    let underlines = within_range(&scene.underlines, |item| item.order, start, end);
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
    let sprites = within_range(&scene.monochrome_sprites, |item| item.order, start, end);
    push(key, &(sprites.len() as u32));
    for sprite in sprites {
        let mut plain: MonochromeSprite = *sprite;
        plain.order -= start;
        // Which animation of the scene moves the sprite says nothing about where it is drawn.
        plain.animation = SpriteAnimationId::NONE;
        plain.bounds = Bounds::default();
        plain.content_mask = Default::default();
        push(key, &plain);
        push_bounds(key, lift(sprite.bounds));
        push_mask(key, lift(sprite.content_mask.bounds), lift(sprite.bounds));
        note_texture(textures, sprite.tile.texture_id);
    }
    let sprites = within_range(&scene.subpixel_sprites, |item| item.order, start, end);
    push(key, &(sprites.len() as u32));
    for sprite in sprites {
        let mut plain: SubpixelSprite = *sprite;
        plain.order -= start;
        plain.bounds = Bounds::default();
        plain.content_mask = Default::default();
        push(key, &plain);
        push_bounds(key, lift(sprite.bounds));
        push_mask(key, lift(sprite.content_mask.bounds), lift(sprite.bounds));
        note_texture(textures, sprite.tile.texture_id);
    }
    let sprites = within_range(&scene.polychrome_sprites, |item| item.order, start, end);
    push(key, &(sprites.len() as u32));
    for sprite in sprites {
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

/// Whether a group's contents draw the same wherever they land on the frame: a group that holds
/// no other layer and only glyphs and plain quads, none of which reads where it lands. Whether
/// its blurred result moves with them is up to the caller, which knows its blur.
pub(crate) fn rises(scene: &Scene, group: &[usize]) -> bool {
    let (Some(first), Some(last)) = (group.first(), group.last()) else {
        return false;
    };
    let (start, end) = (scene.effects[*first].start, scene.effects[*last].end);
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

/// Whether a copy kept of `kept` serves a group reading `region`: the same part of the frame, or
/// for a group that `rises`, the same columns and size at any height.
fn same_place(kept: [u32; 4], region: [u32; 4], rises: bool) -> bool {
    match rises {
        true => kept[0] == region[0] && kept[2] == region[2] && kept[3] == region[3],
        false => kept == region,
    }
}

/// Appends a value of the scene's plain data to a key as its bytes.
pub(crate) fn push<T: Copy>(key: &mut Vec<u8>, value: &T) {
    // SAFETY: the scene's primitives are `repr(C)` plain data that the renderer already uploads
    // byte for byte, and the other values pushed are integers.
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

/// Appends what a layer does to its contents on the way back, its orders left out, with every
/// vertical place less `rise`.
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
        filter.opacity,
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

/// Appends the mask a primitive drawn within `bounds` is clipped to. A mask that holds all of it
/// clips nothing, so it counts the same as any other such mask.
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

/// The run of a slice sorted by order that lies in `start..end`.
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

/// Finds the innermost layer that holds each of a run of draw orders that only grow, in one sweep
/// over the scene's layers, which are sorted by where they open. `Scene::filtered` answers the
/// same for one order by walking back over every layer before it.
#[derive(Default)]
pub(crate) struct Innermost {
    /// The layers open at the last order asked about, outermost first.
    open: SmallVec<[usize; 8]>,
    /// The first layer not opened yet.
    next: usize,
}

impl Innermost {
    /// The innermost layer holding `order`, which is at least the order asked about last.
    pub(crate) fn at(&mut self, scene: &Scene, order: DrawOrder) -> Option<usize> {
        while let Some(layer) = scene.effects.get(self.next)
            && layer.start <= order
        {
            while self
                .open
                .last()
                .is_some_and(|open| scene.effects[*open].end <= layer.start)
            {
                self.open.pop();
            }
            self.open.push(self.next);
            self.next += 1;
        }
        while self
            .open
            .last()
            .is_some_and(|open| scene.effects[*open].end <= order)
        {
            self.open.pop();
        }
        self.open.last().copied()
    }
}
