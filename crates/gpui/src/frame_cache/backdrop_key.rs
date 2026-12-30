//! Writes what the blur under a run of backdrops follows from.

use super::{
    Innermost,
    items::{ItemKind, ListVisitor, SceneItem},
    keys::KeyWriter,
};
use crate::{Backdrop, BlurPasses, Bounds, DrawOrder, LayerEffect, ScaledPixels, Scene};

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

impl Reach {
    /// Whether `item` can land in it. A turned sprite lands wherever its matrix puts it.
    #[inline]
    fn holds(&self, item: &impl SceneItem) -> bool {
        match self {
            Self::Out => false,
            Self::All => true,
            Self::Within(area) => item.turned() || meets(&item.bounds(), &item.mask(), area),
        }
    }
}

/// What a key holds of the frame, sorted by draw order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Part {
    /// The end of a layer, the innermost first.
    Closes(std::cmp::Reverse<usize>),
    Opens(usize),
    Item(ItemKind, usize),
}

/// Scratch space for writing keys, kept between frames for its allocations.
#[derive(Default)]
pub(super) struct Scratch {
    reach: Vec<Reach>,
    parts: Vec<(DrawOrder, Part)>,
}

/// The key hash of each run of backdrops drawn so far, by the order the run starts at. `None` for
/// one whose blur nothing is known of.
pub(super) type Earlier = Vec<(DrawOrder, Option<u64>)>;

/// Writes into `key` everything the frame holds within `region` before `order`, where a run of
/// backdrops starting at `order` blurs it: every primitive drawn there, in draw order, and every
/// layer whose composite lands there with as much of its contents as can reach it. A layer that
/// blurs adds what lies within its blur's reach, a moved or scaled one all of its contents.
/// Orders themselves are left out, since only the order of what is drawn there matters, so the
/// key holds while anything elsewhere in the frame comes and goes. Returns false when the run
/// cannot be kept: it lies inside a layer, or what it covers includes an earlier run without a key
/// or something drawn from more than its own data.
pub(super) fn write_key(
    scene: &Scene,
    order: DrawOrder,
    region: Bounds<ScaledPixels>,
    earlier: &Earlier,
    scratch: &mut Scratch,
    key: &mut KeyWriter,
) -> bool {
    if scene.filtered(order).is_some() {
        return false;
    }
    let Scratch { reach, parts } = scratch;
    parts.clear();
    reach.clear();
    // Every layer before the run, outermost first, has closed by the time the run draws.
    let layers = scene.effects.iter().take_while(|layer| layer.start < order);
    for (index, layer) in layers.enumerate() {
        let outer = match layer.parent {
            Some(parent) if parent < index => reach[parent],
            Some(_) => return false,
            None => Reach::Within(region),
        };
        let inner = layer_reach(layer, outer);
        reach.push(inner);
        if !matches!(inner, Reach::Out) {
            parts.push((layer.start, Part::Opens(index)));
            parts.push((layer.end, Part::Closes(std::cmp::Reverse(index))));
        }
    }
    let mut cover = region;
    let mut anywhere = false;
    for area in reach.iter() {
        match area {
            Reach::Out => {}
            Reach::Within(area) => cover = cover.union(area),
            Reach::All => anywhere = true,
        }
    }
    let mut gather = Gather {
        scene,
        order,
        region: Reach::Within(region),
        reach,
        cover: (!anywhere).then_some(cover),
        parts,
    };
    scene.each_list(&mut gather);
    // Each kind's items are in order already, which a stable sort merges in a few passes.
    parts.sort();

    key.start(0.);
    key.bounds(region);
    key.push(&(parts.len() as u32));
    parts.iter().all(|(_, part)| {
        key.push(&match *part {
            Part::Closes(_) => 0,
            Part::Opens(_) => 1,
            Part::Item(kind, _) => 2 + kind as u8,
        });
        match *part {
            Part::Closes(_) => true,
            Part::Opens(index) => {
                key.layer(&scene.effects[index], None);
                true
            }
            Part::Item(ItemKind::Backdrop, index) => {
                let backdrop = scene.backdrops[index];
                // What an earlier run shows follows from what lies under it, which its own key
                // holds.
                let run = earlier.partition_point(|(start, _)| *start <= backdrop.order);
                let hash = run.checked_sub(1).and_then(|run| earlier[run].1);
                key.push(&Backdrop {
                    order: 0,
                    ..backdrop
                });
                hash.map(|hash| key.push(&hash)).is_some()
            }
            Part::Item(kind, index) => write_item(scene, kind, index, key),
        }
    })
}

/// Writes the primitive at `index` in the list of its kind.
fn write_item(scene: &Scene, kind: ItemKind, index: usize, key: &mut KeyWriter) -> bool {
    match kind {
        ItemKind::Shadow => scene.shadows[index].write(key),
        ItemKind::Quad => scene.quads[index].write(key),
        ItemKind::Shader => scene.shaders[index].write(key),
        ItemKind::Path => scene.paths[index].write(key),
        ItemKind::Underline => scene.underlines[index].write(key),
        ItemKind::MonochromeSprite => scene.monochrome_sprites[index].write(key),
        ItemKind::SubpixelSprite => scene.subpixel_sprites[index].write(key),
        ItemKind::PolychromeSprite => scene.polychrome_sprites[index].write(key),
        ItemKind::Backdrop => scene.backdrops[index].write(key),
        ItemKind::Surface => scene.surfaces[index].write(key),
        ItemKind::NativeView => scene.native_views[index].write(key),
    }
}

/// Finds what of each list can reach the blur.
struct Gather<'a> {
    scene: &'a Scene,
    order: DrawOrder,
    /// What the blur reads of the frame itself.
    region: Reach,
    /// What it reads of each layer.
    reach: &'a [Reach],
    /// The area any primitive has to reach to count, so most of the frame is passed over without
    /// finding the layer that holds it. `None` when a moved layer may bring one in from anywhere.
    cover: Option<Bounds<ScaledPixels>>,
    parts: &'a mut Vec<(DrawOrder, Part)>,
}

impl ListVisitor for Gather<'_> {
    fn list<T: SceneItem>(&mut self, items: &[T]) {
        // Each list is sorted by order, so one sweep finds the innermost layer of every primitive.
        let mut innermost = Innermost::default();
        let (mut held, mut until) = (Reach::Out, 0);
        let items = items.iter().take_while(|item| item.order() < self.order);
        for (index, item) in items.enumerate() {
            let order = item.order();
            if !item.turned()
                && self
                    .cover
                    .is_some_and(|cover| !near(&item.bounds(), &cover))
            {
                continue;
            }
            if order >= until {
                held = match innermost.at(self.scene, order) {
                    Some(layer) => self.reach[layer],
                    None => self.region,
                };
                until = innermost.until(self.scene);
            }
            if held.holds(item) {
                self.parts.push((order, Part::Item(T::KIND, index)));
            }
        }
    }
}

/// How much of `layer`'s contents can reach the area its parent's contents are read within.
fn layer_reach(layer: &LayerEffect, outer: Reach) -> Reach {
    let area = match outer {
        Reach::Out => return Reach::Out,
        Reach::All => return Reach::All,
        Reach::Within(area) => area,
    };
    let margin = ScaledPixels(match layer.filter.blurs() {
        true => BlurPasses::for_sigma(layer.filter.blur).source_margin().0 + 2.,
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
