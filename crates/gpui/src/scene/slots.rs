//! Slots: what one record painted, in a range of draw orders of its own, so that a frame in which
//! only that record changed takes the new paint in its place rather than being put together anew.

use super::*;
use crate::frame_cache::SceneItem;
use std::iter;

/// How many orders a slot leaves free above what it holds, for what it paints later to grow into.
/// A slot that runs out of them costs one scene put together anew and orders cost nothing, so this
/// only has to be more than a view stacks up from one frame to the next.
const SPARE_ORDERS: DrawOrder = 64;

/// Names a slot by the record that painted it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotId(pub(crate) u64);

/// The part of the scene one record painted.
#[derive(Clone, Copy, Debug)]
pub(super) struct Slot {
    id: SlotId,
    /// The orders of everything in the slot lie between these two, and nothing else's does.
    start: DrawOrder,
    end: DrawOrder,
    /// Where the slot may paint. What was painted later over this area stands above it.
    room: Bounds<ScaledPixels>,
    /// Where it did.
    painted: Bounds<ScaledPixels>,
    /// The filtered layer the slot lies in.
    layer: Option<usize>,
    /// Whether everything in it can be taken out and put in again on its own.
    plain: bool,
}

/// A primitive that can be taken out of a slot and put into one on its own.
trait SlotItem: SceneItem {
    fn set_order(&mut self, order: DrawOrder);

    /// Where the primitive draws, with what its mask cuts off left out.
    fn landing(&self) -> Bounds<ScaledPixels>;
}

/// Where an item lands: where it says it is drawn, or its mask over the `$bounds` given for it.
macro_rules! landing {
    ($this:ident) => {
        $this.drawn()
    };
    ($this:ident, $item:ident, $bounds:expr) => {{
        let $item = $this;
        $bounds.intersect(&$item.mask())
    }};
}

/// Says for each of the lists of [`Scene`] a slot can hold what is in it, and where that lands for
/// a kind a matrix may put somewhere else than its bounds say. Everything that has to be done to
/// every list follows from it.
macro_rules! slot_items {
    ($($list:ident: $kind:ty $(=> |$item:ident| $bounds:expr)?;)*) => {
        $(impl SlotItem for $kind {
            fn set_order(&mut self, order: DrawOrder) {
                self.order = order;
            }

            fn landing(&self) -> Bounds<ScaledPixels> {
                landing!(self $(, $item, $bounds)?)
            }
        })*

        /// How much of each kind the scene held as a slot opened.
        #[derive(Clone, Copy, Default)]
        struct Counts {
            $($list: usize,)*
            effects: usize,
            /// What a slot that can be painted again on its own does not hold: backdrops, whose
            /// reach what comes later was ordered by, and what the scene keeps a list of elsewhere.
            fixed: usize,
        }

        impl Scene {
            /// Where each primitive painted since `from` lands.
            fn landings(&self, from: Counts) -> impl Iterator<Item = Bounds<ScaledPixels>> {
                iter::empty()$(.chain(self.$list[from.$list..].iter().map(SlotItem::landing)))*
            }

            /// Puts the primitives of `patch` in place of those with orders inside `slot`.
            fn swap_items(&mut self, slot: &Slot, patch: &mut Scene) {
                $(slot.swap(&mut self.$list, &mut patch.$list);)*
            }

            /// Every primitive a slot can hold.
            #[cfg(test)]
            fn slot_items(&self) -> impl Iterator<Item = (DrawOrder, Primitive)> {
                iter::empty()
                    $(.chain(self.$list.iter().map(|item| (item.order, item.clone().into()))))*
            }
        }
    };
}

slot_items! {
    shadows: Shadow;
    quads: Quad;
    shaders: ShaderQuad;
    paths: PaintedPath;
    underlines: Underline;
    monochrome_sprites: MonochromeSprite => |sprite|
        sprite.transformation.transform_bounds(sprite.bounds);
    subpixel_sprites: SubpixelSprite => |sprite|
        sprite.transformation.transform_bounds(sprite.bounds);
    polychrome_sprites: PolychromeSprite;
}

/// Where the filtered layers of a slot stood in the list of the scene, and how many took their
/// place.
struct LayerSwap {
    replaced: Range<usize>,
    put: usize,
    /// The layer the slot lies in.
    around: Option<usize>,
}

/// A slot being painted.
pub(crate) struct OpenSlot {
    index: usize,
    counts: Counts,
}

impl Slot {
    /// Puts the items of `new` in place of those of `kept` that lie in the slot. Both lists are in
    /// drawing order, and the orders of `new` count from the start of the slot.
    fn swap<T: SlotItem>(&self, kept: &mut Vec<T>, new: &mut Vec<T>) {
        let replaced = self.find(kept);
        for item in new.iter_mut() {
            item.set_order(self.start + item.order());
        }
        kept.splice(replaced, new.drain(..));
    }

    /// Where the items of the slot stand in `kept`, which is in drawing order.
    fn find<T: SlotItem>(&self, kept: &[T]) -> Range<usize> {
        kept.partition_point(|item| item.order() <= self.start)
            ..kept.partition_point(|item| item.order() < self.end)
    }
}

impl LayerSwap {
    /// The place of a layer from outside of the slot once those in it were replaced.
    fn moved(&self, layer: Option<usize>) -> Option<usize> {
        layer.map(|layer| match layer >= self.replaced.end {
            true => layer - self.replaced.len() + self.put,
            false => layer,
        })
    }

    /// The place in the scene of a layer of the new paint, which counts from its own first one.
    fn placed(&self, layer: Option<usize>) -> Option<usize> {
        match layer {
            Some(layer) => Some(self.replaced.start + layer),
            None => self.around,
        }
    }
}

impl Scene {
    /// Counts what the scene holds. It names every field, so that one added to [`Scene`] stops the
    /// build until somebody says whether a slot can hold it.
    fn counts(&self) -> Counts {
        let Scene {
            shadows,
            quads,
            shaders,
            paths,
            underlines,
            monochrome_sprites,
            subpixel_sprites,
            polychrome_sprites,
            effects,
            backdrops,
            surfaces,
            native_views,
            animations,
            layer_primitives: _,
            primitive_bounds: _,
            layer_stack: _,
            layers: _,
            native_view_paint_order: _,
            effect_stack: _,
            overscan: _,
            coarse_backdrops: _,
            spans: _,
            slots: _,
            patch: _,
            sort_keys: _,
        } = self;
        Counts {
            shadows: shadows.len(),
            quads: quads.len(),
            shaders: shaders.len(),
            paths: paths.len(),
            underlines: underlines.len(),
            monochrome_sprites: monochrome_sprites.len(),
            subpixel_sprites: subpixel_sprites.len(),
            polychrome_sprites: polychrome_sprites.len(),
            effects: effects.len(),
            fixed: backdrops.len() + surfaces.len() + native_views.len() + animations.len(),
        }
    }

    /// Where everything painted since `from` lands, the layers it opened included.
    fn painted_since(&self, from: Counts) -> Bounds<ScaledPixels> {
        let layers = self.effects[from.effects..].iter();
        self.landings(from)
            .chain(layers.map(|layer| layer.destination_scissor_bounds(layer.destination_clip())))
            .filter(|bounds| !bounds.is_empty())
            .reduce(|all, bounds| all.union(&bounds))
            .unwrap_or_default()
    }

    /// Opens a slot for what the record `id` paints next, which may land anywhere in `room` later
    /// on. Answers `None` where the paint around it needs to see each piece.
    pub(crate) fn open_slot(&mut self, id: SlotId, room: Bounds<ScaledPixels>) -> Option<OpenSlot> {
        if !self.layer_stack.is_empty() || self.spans.is_open() {
            return None;
        }
        let start = self.primitive_bounds.open();
        let index = self.slots.len();
        self.slots.push(Slot {
            id,
            start,
            end: DrawOrder::MAX,
            room,
            painted: Bounds::default(),
            layer: self.effect_stack.last().copied(),
            plain: false,
        });
        Some(OpenSlot {
            index,
            counts: self.counts(),
        })
    }

    pub(crate) fn close_slot(&mut self, open: OpenSlot) {
        let painted = self.painted_since(open.counts);
        let plain = self.counts().fixed == open.counts.fixed;
        let (slot, inner) = self.slots[open.index..]
            .split_first_mut()
            .expect("an open slot is listed");
        slot.painted = painted;
        slot.plain = plain;
        // What a slot inside this one may paint later has to stay below what comes over this one.
        let rooms = inner.iter().map(|inner| inner.room).chain([painted]);
        for area in rooms.filter(|area| !area.is_empty()) {
            slot.room = match slot.room.is_empty() {
                true => area,
                false => slot.room.union(&area),
            };
        }
        slot.end = self
            .primitive_bounds
            .close_with_room(slot.room, SPARE_ORDERS);
    }

    /// Whether the scene holds nothing that has to be put together anew with every frame.
    pub(crate) fn can_stand(&self) -> bool {
        self.spans.is_empty() && self.native_views.is_empty() && self.surfaces.is_empty()
    }

    /// Takes what `paint` paints in place of what the slot `old` holds, and names the slot `new`.
    /// Answers false where the new paint does not fit the slot, and the scene has to be put
    /// together anew then.
    pub(crate) fn repaint_slot(
        &mut self,
        old: SlotId,
        new: SlotId,
        paint: impl FnOnce(&mut Scene),
    ) -> bool {
        let Some(index) = self.slots.iter().position(|slot| slot.id == old) else {
            return false;
        };
        if !self.slots[index].plain {
            return false;
        }
        let mut patch = self.patch.take().unwrap_or_default();
        patch.clear();
        paint(&mut patch);
        let fits = self.take_patch(index, new, &mut patch);
        self.patch = Some(patch);
        fits
    }

    fn take_patch(&mut self, index: usize, id: SlotId, patch: &mut Scene) -> bool {
        let slot = self.slots[index];
        let painted = patch.painted_since(Counts::default());
        if !patch.fits(&slot, painted) {
            return false;
        }
        patch.finish();

        let sprites = slot.find(&self.monochrome_sprites);
        let put = patch.monochrome_sprites.len();
        for animation in &mut self.animations {
            if animation.sprite_index >= sprites.end {
                animation.sprite_index = animation.sprite_index - sprites.len() + put;
            }
        }
        self.swap_items(&slot, patch);
        let layers = self.swap_layers(&slot, patch);
        self.swap_slots(index, &layers, patch);
        self.slots[index] = Slot {
            id,
            painted,
            ..slot
        };
        for around in &mut self.slots[..index] {
            if around.end > slot.start && !painted.is_empty() {
                around.painted = around.painted.union(&painted);
            }
        }
        true
    }

    /// Whether what this scene holds, which landed on `painted`, can go into `slot`.
    fn fits(&self, slot: &Slot, painted: Bounds<ScaledPixels>) -> bool {
        let holds =
            |area: Bounds<ScaledPixels>| area.is_empty() || slot.room.union(&area) == slot.room;
        self.counts().fixed == 0
            && self.spans.is_empty()
            && slot.start + self.primitive_bounds.top() < slot.end
            && holds(painted)
            && self.slots.iter().all(|inner| holds(inner.room))
    }

    /// Puts the filtered layers of `patch` in place of those in `slot`.
    fn swap_layers(&mut self, slot: &Slot, patch: &mut Scene) -> LayerSwap {
        let before = |order| move |layer: &LayerEffect| layer.start < order;
        let swap = LayerSwap {
            replaced: self.effects.partition_point(before(slot.start + 1))
                ..self.effects.partition_point(before(slot.end)),
            put: patch.effects.len(),
            around: slot.layer,
        };
        for layer in &mut patch.effects {
            layer.start += slot.start;
            layer.end += slot.start;
            layer.parent = swap.placed(layer.parent);
        }
        for layer in &mut self.effects[swap.replaced.end..] {
            layer.parent = swap.moved(layer.parent);
        }
        self.effects
            .splice(swap.replaced.clone(), patch.effects.drain(..));
        swap
    }

    /// Puts the slots of `patch` in place of those inside the slot at `index`.
    fn swap_slots(&mut self, index: usize, layers: &LayerSwap, patch: &mut Scene) {
        let slot = self.slots[index];
        let inside = |inner: &&Slot| slot.start < inner.start && inner.start < slot.end;
        let count = self.slots[index + 1..].iter().take_while(inside).count();
        let replaced = index + 1..index + 1 + count;
        for later in &mut self.slots[replaced.end..] {
            later.layer = layers.moved(later.layer);
        }
        for inner in &mut patch.slots {
            inner.start += slot.start;
            inner.end += slot.start;
            inner.layer = layers.placed(inner.layer);
        }
        self.slots.splice(replaced, patch.slots.drain(..));
    }
}

#[cfg(test)]
impl Scene {
    /// Everything the scene draws, by its place in the drawing order, with where it lands and
    /// the primitive itself but for its order.
    fn drawn_items(&self) -> Vec<((DrawOrder, PrimitiveKind), Bounds<ScaledPixels>, String)> {
        let mut items = Vec::new();
        let mut note = |order: DrawOrder, primitive: Primitive| {
            let text = format!("{primitive:?}").replacen(&format!("order: {order}"), "", 1);
            items.push((
                (order, primitive.kind()),
                primitive.clipped_bounds(),
                format!(
                    "{text} in {:?}",
                    self.filtered(order).map(|at| {
                        let layer = self.effects[at];
                        (layer.source_bounds, layer.filter)
                    })
                ),
            ));
        };
        let backdrops = self.backdrops.iter();
        self.slot_items()
            .chain(backdrops.map(|item| (item.order, (*item).into())))
            .for_each(|(order, primitive)| note(order, primitive));
        items
    }

    /// Asserts that both scenes hold the same, with everything that overlaps in the same order.
    pub(crate) fn assert_draws_like(&self, other: &Scene) {
        let (mut ours, mut theirs) = (self.drawn_items(), other.drawn_items());
        ours.sort_by(|a, b| (&a.2, a.0).cmp(&(&b.2, b.0)));
        theirs.sort_by(|a, b| (&a.2, a.0).cmp(&(&b.2, b.0)));
        let texts = |items: &[(_, _, String)]| -> Vec<String> {
            items
                .iter()
                .map(|item: &((DrawOrder, PrimitiveKind), _, String)| item.2.clone())
                .collect()
        };
        assert_eq!(texts(&ours), texts(&theirs));
        for (at, (one, theirs_one)) in ours.iter().zip(&theirs).enumerate() {
            for (two, theirs_two) in ours.iter().zip(&theirs).skip(at + 1) {
                if one.1.intersects(&two.1) && one.2 != two.2 {
                    assert_eq!(
                        one.0.cmp(&two.0),
                        theirs_one.0.cmp(&theirs_two.0),
                        "{} and {} change places",
                        one.2,
                        two.2
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Background, point, size};

    fn bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels(x), ScaledPixels(y)),
            size(ScaledPixels(width), ScaledPixels(height)),
        )
    }

    fn quad(at: Bounds<ScaledPixels>) -> Quad {
        Quad {
            bounds: at,
            content_mask: ContentMask {
                bounds: bounds(0., 0., 400., 400.),
            },
            background: Background::from(crate::hsla(0., 0., 0., 1.)),
            ..Quad::default()
        }
    }

    fn layer(scene: &mut Scene, at: Bounds<ScaledPixels>) {
        scene.push_filter(
            at,
            at.center(),
            bounds(0., 0., 400., 400.),
            Filter {
                blur: 2.,
                ..Filter::default()
            },
        );
        scene.insert_primitive(quad(at));
        scene.pop_filter();
    }

    /// Paints a page with a slot between what lies under it and what lies over it.
    fn page(scene: &mut Scene, slot: impl FnOnce(&mut Scene)) {
        scene.insert_primitive(quad(bounds(0., 0., 400., 400.)));
        layer(scene, bounds(10., 300., 50., 20.));
        let open = scene
            .open_slot(SlotId(1), bounds(0., 0., 100., 100.))
            .unwrap();
        slot(scene);
        scene.close_slot(open);
        scene.insert_primitive(quad(bounds(50., 50., 100., 100.)));
        layer(scene, bounds(60., 60., 20., 20.));
        scene.insert_primitive(quad(bounds(60., 60., 5., 5.)));
    }

    /// The bounds of the quads in drawing order, each with the layer it is drawn in.
    fn drawn(scene: &Scene) -> Vec<(Bounds<ScaledPixels>, Option<Bounds<ScaledPixels>>)> {
        let layer = |order| {
            scene
                .filtered(order)
                .map(|at| scene.effects[at].source_bounds)
        };
        scene
            .quads
            .iter()
            .map(|quad| (quad.bounds, layer(quad.order)))
            .collect()
    }

    #[test]
    fn a_repainted_slot_is_drawn_as_if_the_whole_frame_was() {
        let before = |scene: &mut Scene| scene.insert_primitive(quad(bounds(5., 5., 60., 60.)));
        let after = |scene: &mut Scene| {
            scene.insert_primitive(quad(bounds(5., 5., 70., 70.)));
            layer(scene, bounds(20., 20., 40., 40.));
            scene.insert_primitive(quad(bounds(30., 30., 40., 40.)));
        };
        let (mut patched, mut whole) = (Scene::default(), Scene::default());
        page(&mut patched, before);
        patched.finish();
        page(&mut whole, after);
        whole.finish();
        assert!(patched.repaint_slot(SlotId(1), SlotId(2), after));
        assert_eq!(drawn(&patched), drawn(&whole));
        assert!(patched.quads.is_sorted_by_key(|quad| quad.order));
        assert!(patched.effects.is_sorted_by_key(|layer| layer.start));

        assert!(patched.repaint_slot(SlotId(2), SlotId(3), before));
        assert_eq!(patched.effects.len(), 2);
        assert_eq!(patched.quads.len(), 6);
    }

    #[test]
    fn paint_past_the_room_of_a_slot_is_refused() {
        let mut scene = Scene::default();
        page(&mut scene, |scene| {
            scene.insert_primitive(quad(bounds(5., 5., 60., 60.)))
        });
        scene.finish();
        assert!(!scene.repaint_slot(SlotId(1), SlotId(2), |scene| {
            scene.insert_primitive(quad(bounds(90., 90., 60., 60.)))
        }));
    }

    #[test]
    fn paint_past_the_orders_of_a_slot_is_refused() {
        let stack = |count: DrawOrder| {
            move |scene: &mut Scene| {
                for _ in 0..count {
                    scene.insert_primitive(quad(bounds(5., 5., 60., 60.)));
                    layer(scene, bounds(5., 5., 60., 60.));
                }
            }
        };
        let mut scene = Scene::default();
        page(&mut scene, stack(1));
        scene.finish();
        assert!(!scene.repaint_slot(SlotId(1), SlotId(2), stack(SPARE_ORDERS)));
        assert!(scene.repaint_slot(SlotId(1), SlotId(2), stack(2)));
    }
}
