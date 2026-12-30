//! Keeps the blurred image a run of backdrops samples when nothing under it changed, so a frame
//! whose frosted surfaces stand over still content draws them from that copy instead of
//! blurring the frame again and breaking its pass around the blur.

use gpui::{AtlasTextureId, Bounds, DrawOrder, LayerEffect, PaintedPath, ScaledPixels, Scene};
use gpui_util::collections::{FxHashMap, FxHasher};
use smallvec::SmallVec;
use std::hash::Hasher as _;

use super::{Innermost, push, push_bounds, push_layer_look, unit};

/// What a frame does with one run of backdrops.
#[derive(Clone)]
pub enum Plan {
    /// Blurs what lies under the run as usual.
    Draw,
    /// Blurs as usual, then copies the part of the result the run samples into the kept target
    /// and keeps it under this key.
    Record { hash: u64, key: Vec<u8> },
    /// Samples the kept target, which holds the blur an earlier frame made of the same content.
    Reuse,
}

/// One kept blur: which part of the frame its run's kept target holds and what it was made from.
struct Entry {
    /// Everything the blur follows from. An entry is reused only for equal bytes, so a colliding
    /// hash never shows the wrong surface.
    key: Vec<u8>,
    /// The run of backdrops whose kept target holds the copy.
    run: usize,
    /// How many times smaller than the frame the kept target is, as a power of two.
    level: usize,
    /// The texels of the frame at that level the copy holds: left, top, width and height.
    region: [u32; 4],
    /// Whether the frame being recorded reused or recorded the entry.
    used: bool,
}

/// The kept blurs, with what each run of backdrops was keyed with last.
#[derive(Default)]
pub struct BackdropCache {
    entries: FxHashMap<u64, Entry>,
    /// The runs of backdrops by their place in the frame.
    runs: Vec<Run>,
    /// Counts frames, to key runs that keep changing only now and then.
    frame: u32,
}

/// What a run of backdrops was keyed with the last time it was.
#[derive(Default)]
struct Run {
    key: Vec<u8>,
    hash: u64,
    /// How many times in a row its key changed.
    changes: u32,
    /// Whether the entry kept under `hash` is known to hold `key`, because the key has not
    /// changed since that entry was recorded or last compared.
    matches: bool,
}

/// A run whose key changed this many times in a row is keyed only every `RESAMPLE` frames, which
/// spares a frame that scrolls what lies under it from building a key it cannot use.
const SETTLING: u32 = 2;
const RESAMPLE: u32 = 8;

/// How much of a layer's contents can reach the pixels a backdrop blurs.
#[derive(Clone, Copy)]
enum Reach {
    /// None of it: the layer's composite lands nowhere near.
    Out,
    /// What lies within this area of the layer's own target.
    Within(Bounds<ScaledPixels>),
    /// All of it, since the layer is moved or scaled on its way back.
    All,
}

/// A primitive kind, as written into a key and sorted among the others by draw order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum Item {
    LayerClose,
    LayerOpen,
    Shadow,
    Quad,
    Shader,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Backdrop,
}

/// Scratch space for building keys, kept between frames for its allocations.
#[derive(Default)]
pub struct KeyScratch {
    reach: Vec<Reach>,
    items: Vec<(DrawOrder, Item, u32)>,
    /// The atlas textures the sprites under the run last keyed sample.
    pub textures: SmallVec<[AtlasTextureId; 4]>,
}

impl BackdropCache {
    /// Starts a frame: no entry is used yet.
    pub fn begin(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        for entry in self.entries.values_mut() {
            entry.used = false;
        }
    }

    /// Whether the frame keys the `run`th run of backdrops. A run whose key keeps changing is
    /// keyed only every few frames.
    pub fn keys(&self, run: usize) -> bool {
        self.runs
            .get(run)
            .is_none_or(|run| run.changes < SETTLING || self.frame.is_multiple_of(RESAMPLE))
    }

    /// Decides what the frame does with the `run`th run of backdrops, whose key is `key`, its blur
    /// read within `region` of the target `level` times smaller than the frame, and returns the
    /// key's hash with it. A run is copied only once its key held since it was last keyed, so
    /// backdrops over moving content cost no copies.
    pub fn plan(&mut self, run: usize, key: &[u8], level: usize, region: [u32; 4]) -> (Plan, u64) {
        if self.runs.len() <= run {
            self.runs.resize_with(run + 1, Run::default);
        }
        let last = &mut self.runs[run];
        let held = last.key == key;
        if !held {
            last.key.clear();
            last.key.extend_from_slice(key);
            last.hash = hash(key);
            last.matches = false;
        }
        last.changes = match held {
            true => 0,
            false => last.changes.saturating_add(1),
        };
        let hash = last.hash;
        if let Some(entry) = self.entries.get_mut(&hash)
            && entry.run == run
            && entry.level == level
            && entry.region == region
            && (last.matches || entry.key == key)
        {
            entry.used = true;
            last.matches = true;
            return (Plan::Reuse, hash);
        }
        last.matches = false;
        let plan = match held && region[2] > 0 && region[3] > 0 {
            true => Plan::Record {
                hash,
                key: key.to_vec(),
            },
            false => Plan::Draw,
        };
        (plan, hash)
    }

    /// Counts a frame that did not key the `run`th run.
    pub fn skip(&mut self, run: usize) {
        if let Some(run) = self.runs.get_mut(run) {
            run.changes = run.changes.saturating_add(1);
        }
    }

    /// Keeps the copy just made of `region` of blur level `level` in the kept target of the `run`th
    /// run of backdrops, dropping the entry the copy wrote over.
    pub fn insert(&mut self, run: usize, hash: u64, key: Vec<u8>, level: usize, region: [u32; 4]) {
        if let Some(run) = self.runs.get_mut(run) {
            run.matches = run.hash == hash;
        }
        self.entries.retain(|_, entry| entry.run != run);
        self.entries.insert(
            hash,
            Entry {
                key,
                run,
                level,
                region,
                used: true,
            },
        );
    }

    /// How many blurs are kept.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Ends a frame: drops every entry it neither reused nor recorded.
    pub fn finish(&mut self) {
        self.entries.retain(|_, entry| entry.used);
    }

    /// Drops the entry of the `run`th run of backdrops, whose kept target is being released.
    pub fn forget(&mut self, run: usize) {
        self.entries.retain(|_, entry| entry.run != run);
        if let Some(run) = self.runs.get_mut(run) {
            run.matches = false;
        }
    }

    /// Drops every entry, as when every kept target is released or the frame changes size.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.runs.clear();
    }
}

/// Whether two rectangles share a texel.
pub fn overlaps(a: [u32; 4], b: [u32; 4]) -> bool {
    a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]
}

/// Writes into `key` everything the frame holds within `region` before `order`, where a run of
/// backdrops starting at `order` blurs it: every primitive drawn there, in draw order, and every
/// layer whose composite lands there with as much of its contents as can reach it. A layer that
/// blurs adds what lies within its blur's reach, a moved or scaled one all of its contents.
/// Orders themselves are left out, since only the order of what is drawn there matters, so the
/// key holds while anything elsewhere in the frame comes and goes. `earlier` gives the key hash
/// of each earlier run of backdrops by the order its run starts at, `None` for one that had none.
/// Collects the atlas textures its sprites sample into `scratch.textures`, whose generations the
/// caller adds. Returns false when the run cannot be kept: it lies inside a layer, or what it
/// covers includes a path, a surface, a native view or an earlier run without a key.
pub fn write_key(
    scene: &Scene,
    order: DrawOrder,
    region: Bounds<ScaledPixels>,
    earlier: &[(DrawOrder, Option<u64>)],
    scratch: &mut KeyScratch,
    key: &mut Vec<u8>,
) -> bool {
    key.clear();
    scratch.textures.clear();
    scratch.items.clear();
    if scene.filtered(order).is_some() {
        return false;
    }
    push_bounds(key, region);

    // Every layer before the run, outermost first, has closed by the time the run draws.
    let reach = &mut scratch.reach;
    reach.clear();
    for (index, layer) in scene.effects.iter().enumerate() {
        if layer.start >= order {
            break;
        }
        let outer = match layer.parent {
            Some(parent) if parent < index => reach[parent],
            Some(_) => return false,
            None => Reach::Within(region),
        };
        reach.push(layer_reach(layer, outer));
    }
    let reach = &scratch.reach;
    let items = &mut scratch.items;
    // Everything any primitive has to reach to count, so most of the frame is passed over
    // without finding the layer that holds it.
    let mut cover = region;
    let mut anywhere = false;
    for area in reach.iter() {
        match area {
            Reach::Out => {}
            Reach::Within(area) => cover = cover.union(area),
            Reach::All => anywhere = true,
        }
    }
    let touches =
        |reach: Reach, bounds: Bounds<ScaledPixels>, mask: Bounds<ScaledPixels>| match reach {
            Reach::Out => false,
            Reach::All => true,
            Reach::Within(area) => meets(&bounds, &mask, &area),
        };

    for (index, layer) in scene.effects.iter().enumerate() {
        if layer.start >= order {
            break;
        }
        if !matches!(reach[index], Reach::Out) {
            items.push((layer.start, Item::LayerOpen, index as u32));
            items.push((layer.end, Item::LayerClose, u32::MAX - index as u32));
        }
    }
    // Each list is sorted by order, so one sweep over it finds the innermost layer of every
    // primitive. A primitive whose bounds keep clear of everything that counts is passed over
    // first, which is most of the frame. A transformed sprite lands wherever its matrix puts it,
    // so it counts wherever it is.
    macro_rules! gather {
        ($list:expr, $item:expr, $transformed:expr) => {
            let mut innermost = Innermost::default();
            let (mut held, mut until) = (Reach::Out, 0);
            for (index, primitive) in $list.iter().enumerate() {
                if primitive.order >= order {
                    break;
                }
                let transformed: bool = ($transformed)(primitive);
                if !anywhere && !transformed && !near(&primitive.bounds, &cover) {
                    continue;
                }
                if primitive.order >= until {
                    held = match innermost.at(scene, primitive.order) {
                        Some(layer) => reach.get(layer).copied().unwrap_or(Reach::All),
                        None => Reach::Within(region),
                    };
                    until = innermost.until(scene);
                }
                let counts = match transformed {
                    true => !matches!(held, Reach::Out),
                    false => touches(held, primitive.bounds, primitive.content_mask.bounds),
                };
                if counts {
                    items.push((primitive.order, $item, index as u32));
                }
            }
        };
    }
    gather!(scene.shadows, Item::Shadow, |_| false);
    gather!(scene.quads, Item::Quad, |_| false);
    gather!(scene.shaders, Item::Shader, |_| false);
    gather!(scene.underlines, Item::Underline, |_| false);
    gather!(
        scene.monochrome_sprites,
        Item::MonochromeSprite,
        |p: &gpui::MonochromeSprite| !unit(&p.transformation)
    );
    gather!(
        scene.subpixel_sprites,
        Item::SubpixelSprite,
        |p: &gpui::SubpixelSprite| !unit(&p.transformation)
    );
    gather!(scene.polychrome_sprites, Item::PolychromeSprite, |_| false);
    gather!(scene.backdrops, Item::Backdrop, |_| false);
    let paths = scene.paths.partition_point(|path| path.order() < order);
    if scene.paths[..paths].iter().any(|path: &PaintedPath| {
        let reach = match scene.filtered(path.order()) {
            Some(layer) => reach.get(layer).copied().unwrap_or(Reach::All),
            None => Reach::Within(region),
        };
        touches(reach, path.bounds(), path.bounds())
    }) {
        return false;
    }
    let shows = |order: DrawOrder, bounds, mask| {
        let reach = match scene.filtered(order) {
            Some(layer) => reach.get(layer).copied().unwrap_or(Reach::All),
            None => Reach::Within(region),
        };
        touches(reach, bounds, mask)
    };
    let surfaces = scene.surfaces.partition_point(|item| item.order < order);
    let views = scene
        .native_views
        .partition_point(|item| item.order < order);
    if scene.surfaces[..surfaces]
        .iter()
        .any(|item| shows(item.order, item.bounds, item.content_mask.bounds))
        || scene.native_views[..views]
            .iter()
            .any(|item| shows(item.order, item.bounds, item.content_mask.bounds))
    {
        return false;
    }

    // Each kind's items are in order already, which a stable sort merges in a few passes.
    items.sort();
    push(key, &(items.len() as u32));
    for &(_, item, index) in items.iter() {
        push(key, &(item as u8));
        match item {
            Item::LayerOpen => push_layer_look(key, &scene.effects[index as usize], 0.),
            Item::LayerClose => {}
            Item::Shadow => {
                let mut plain = scene.shadows[index as usize];
                plain.order = 0;
                push(key, &plain);
            }
            Item::Quad => {
                let mut plain = scene.quads[index as usize];
                plain.order = 0;
                push(key, &plain);
            }
            Item::Shader => {
                let mut plain = scene.shaders[index as usize];
                plain.order = 0;
                push(key, &plain);
            }
            Item::Underline => {
                let mut plain = scene.underlines[index as usize];
                plain.order = 0;
                push(key, &plain);
            }
            Item::MonochromeSprite => {
                let mut plain = scene.monochrome_sprites[index as usize];
                plain.order = 0;
                plain.animation = gpui::SpriteAnimationId::NONE;
                note_texture(&mut scratch.textures, plain.tile.texture_id);
                push(key, &plain);
            }
            Item::SubpixelSprite => {
                let mut plain = scene.subpixel_sprites[index as usize];
                plain.order = 0;
                note_texture(&mut scratch.textures, plain.tile.texture_id);
                push(key, &plain);
            }
            Item::PolychromeSprite => {
                let mut plain = scene.polychrome_sprites[index as usize];
                plain.order = 0;
                note_texture(&mut scratch.textures, plain.tile.texture_id);
                push(key, &plain);
            }
            Item::Backdrop => {
                let mut plain = scene.backdrops[index as usize];
                // What an earlier run shows follows from what lies under it, which its own key
                // holds.
                let run = earlier.partition_point(|(start, _)| *start <= plain.order);
                let Some(Some(hash)) = run.checked_sub(1).map(|run| earlier[run].1) else {
                    return false;
                };
                push(key, &hash);
                plain.order = 0;
                push(key, &plain);
            }
        }
    }
    true
}

/// How much of `layer`'s contents can reach the area its parent's contents are read within.
fn layer_reach(layer: &LayerEffect, outer: Reach) -> Reach {
    let area = match outer {
        Reach::Out => return Reach::Out,
        Reach::All => return Reach::All,
        Reach::Within(area) => area,
    };
    let margin = ScaledPixels(match layer.filter.blurs() {
        true => {
            gpui::BlurPasses::for_sigma(layer.filter.blur)
                .source_margin()
                .0
                + 2.
        }
        false => 2.,
    });
    let footprint = layer
        .destination_scissor_bounds(layer.destination_clip())
        .dilate(margin);
    if !footprint.intersects(&area) {
        return Reach::Out;
    }
    match layer.filter.transforms() {
        true => Reach::All,
        false => Reach::Within(area.dilate(margin)),
    }
}

/// Whether `bounds`, grown by a pixel for rounding, reaches into `area`.
#[inline]
fn near(bounds: &Bounds<ScaledPixels>, area: &Bounds<ScaledPixels>) -> bool {
    bounds.origin.x.0 - 1. < area.origin.x.0 + area.size.width.0
        && bounds.origin.x.0 + bounds.size.width.0 + 1. > area.origin.x.0
        && bounds.origin.y.0 - 1. < area.origin.y.0 + area.size.height.0
        && bounds.origin.y.0 + bounds.size.height.0 + 1. > area.origin.y.0
}

/// Whether what a primitive drawn within `bounds`, grown by a pixel for rounding, and clipped to
/// `mask` lands on can reach into `area`.
#[inline]
fn meets(
    bounds: &Bounds<ScaledPixels>,
    mask: &Bounds<ScaledPixels>,
    area: &Bounds<ScaledPixels>,
) -> bool {
    let left = (bounds.origin.x.0 - 1.)
        .max(mask.origin.x.0)
        .max(area.origin.x.0);
    let top = (bounds.origin.y.0 - 1.)
        .max(mask.origin.y.0)
        .max(area.origin.y.0);
    let right = (bounds.origin.x.0 + bounds.size.width.0 + 1.)
        .min(mask.origin.x.0 + mask.size.width.0)
        .min(area.origin.x.0 + area.size.width.0);
    let bottom = (bounds.origin.y.0 + bounds.size.height.0 + 1.)
        .min(mask.origin.y.0 + mask.size.height.0)
        .min(area.origin.y.0 + area.size.height.0);
    left < right && top < bottom
}

fn note_texture(textures: &mut SmallVec<[AtlasTextureId; 4]>, id: AtlasTextureId) {
    if !textures.contains(&id) {
        textures.push(id);
    }
}

/// The hash a key is kept under.
pub fn hash(key: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(key);
    hasher.finish()
}
