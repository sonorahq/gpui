//! Finds how much of the frame each filtered layer has anything to show in, so a layer that
//! covers the window but holds a few lines of text is drawn, blurred and composited only around
//! those lines. Whatever lies outside is transparent, so leaving it out changes no pixel.

use super::{
    Innermost,
    items::{ListVisitor, SceneItem, within},
};
use crate::{BlurPasses, Bounds, DrawOrder, LayerEffect, ScaledPixels, Scene, point};
use std::ops::Range;

/// Fills `clips` with the part of the frame each of the scene's layers lands in, by its index: its
/// [`LayerEffect::destination_clip`] cut down to what its contents and its blur reach.
pub(super) fn find(scene: &Scene, clips: &mut Vec<Bounds<ScaledPixels>>) {
    clips.clear();
    let (Some(first), Some(end)) = (
        scene.effects.first().map(|layer| layer.start),
        scene.effects.iter().map(|layer| layer.end).max(),
    ) else {
        return;
    };
    let mut contents = Contents {
        scene,
        orders: first..end,
        held: vec![Held::NOTHING; scene.effects.len()],
    };
    scene.each_list(&mut contents);
    let mut held = contents.held;

    clips.resize(scene.effects.len(), Bounds::default());
    // A layer opens after the one around it, so walking back finds what each holds before it
    // counts towards its parent.
    for (index, layer) in scene.effects.iter().enumerate().rev() {
        clips[index] = held[index].clip(layer);
        if let Some(parent) = layer.parent {
            held[parent].add(Some(layer.destination_scissor_bounds(clips[index])));
        }
    }
}

/// What each layer of a scene holds, gathered list by list.
struct Contents<'a> {
    scene: &'a Scene,
    /// The orders any layer holds.
    orders: Range<DrawOrder>,
    held: Vec<Held>,
}

impl ListVisitor for Contents<'_> {
    fn list<T: SceneItem>(&mut self, items: &[T]) {
        let mut innermost = Innermost::default();
        let (mut layer, mut until) = (None, 0);
        for item in within(items, self.orders.clone()) {
            let order = item.order();
            if order >= until {
                // A moved or scaled layer keeps its whole clip, whatever it holds.
                layer = innermost
                    .at(self.scene, order)
                    .filter(|layer| !self.scene.effects[*layer].filter.transforms());
                until = innermost.until(self.scene);
            }
            if let Some(layer) = layer {
                // A turned sprite lands wherever its matrix puts it.
                let area = (!item.turned()).then(|| item.bounds().intersect(&item.mask()));
                self.held[layer].add(area);
            }
        }
    }
}

/// The area a layer's contents cover, as left, top, right and bottom.
#[derive(Clone, Copy)]
struct Held([f32; 4]);

impl Held {
    const NOTHING: Self = Self([f32::MAX, f32::MAX, f32::MIN, f32::MIN]);

    /// Adds an area, or everything for `None`.
    fn add(&mut self, area: Option<Bounds<ScaledPixels>>) {
        let Self([left, top, right, bottom]) = *self;
        self.0 = match area {
            Some(area) if area.size.width.0 <= 0. || area.size.height.0 <= 0. => return,
            Some(area) => [
                left.min(area.left().0),
                top.min(area.top().0),
                right.max(area.right().0),
                bottom.max(area.bottom().0),
            ],
            None => [f32::MIN, f32::MIN, f32::MAX, f32::MAX],
        };
    }

    /// What `layer` shows of these contents. A moved or scaled layer keeps its whole clip.
    fn clip(self, layer: &LayerEffect) -> Bounds<ScaledPixels> {
        let clip = layer.destination_clip();
        if layer.filter.transforms() {
            return clip;
        }
        // A pixel to spare for edges that fall between pixels.
        let reach = 1.
            + match layer.filter.blurs() {
                true => BlurPasses::for_sigma(layer.filter.blur).source_margin().0,
                false => 0.,
            };
        let Self([left, top, right, bottom]) = self;
        let (low, high) = (clip.origin, clip.bottom_right());
        // Cut to whole pixels, so what the layer still covers keeps its place on the grid.
        let left = (left - reach).floor().max(low.x.0);
        let top = (top - reach).floor().max(low.y.0);
        let right = (right + reach).ceil().min(high.x.0).max(left);
        let bottom = (bottom + reach).ceil().min(high.y.0).max(top);
        Bounds::from_corners(
            point(
                ScaledPixels(left.min(high.x.0)),
                ScaledPixels(top.min(high.y.0)),
            ),
            point(
                ScaledPixels(right.min(high.x.0)),
                ScaledPixels(bottom.min(high.y.0)),
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::Held;
    use crate::{Bounds, Filter, LayerEffect, ScaledPixels, point, size};

    fn bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels(x), ScaledPixels(y)),
            size(ScaledPixels(width), ScaledPixels(height)),
        )
    }

    fn layer(filter: Filter) -> LayerEffect {
        let window = bounds(0., 0., 1000., 800.);
        LayerEffect {
            start: 0,
            end: 1,
            source_bounds: window,
            transform_origin: window.center(),
            destination_bounds: window,
            content_mask: window,
            filter,
            parent: None,
        }
    }

    #[test]
    fn a_layer_shows_only_what_its_contents_reach() {
        let mut held = Held::NOTHING;
        held.add(Some(bounds(100.5, 200., 50., 20.)));
        held.add(Some(bounds(300., 0., 0., 0.)));
        let plain = held.clip(&layer(Filter::default()));
        assert_eq!(plain, bounds(99., 199., 53., 22.));

        let blurred = held.clip(&layer(Filter {
            blur: 2.,
            ..Filter::default()
        }));
        assert!(blurred.left() < plain.left() && blurred.bottom() > plain.bottom());

        let scaled = held.clip(&layer(Filter {
            scale: 2.,
            ..Filter::default()
        }));
        assert_eq!(scaled, bounds(0., 0., 1000., 800.));

        held.add(None);
        assert_eq!(
            held.clip(&layer(Filter::default())),
            bounds(0., 0., 1000., 800.)
        );
        let empty = Held::NOTHING.clip(&layer(Filter::default()));
        assert!(empty.size.width.0 == 0. && empty.size.height.0 == 0.);
    }
}
