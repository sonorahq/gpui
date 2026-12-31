//! Placing what a replayed view painted in the drawing order as one, not primitive by primitive.

use super::*;
use std::cell::{Cell, OnceCell};

/// What a view painted, with its [`Run`], which is worked out once the view is replayed.
pub(crate) struct Painted<C> {
    operations: Vec<PaintOperation<C>>,
    /// Whether the operations have been painted before.
    before: Cell<bool>,
    run: OnceCell<Option<Run>>,
}

impl<C> Default for Painted<C> {
    fn default() -> Self {
        Self {
            operations: Vec::new(),
            before: Cell::new(false),
            run: OnceCell::new(),
        }
    }
}

impl<C> std::ops::Deref for Painted<C> {
    type Target = [PaintOperation<C>];

    fn deref(&self) -> &Self::Target {
        &self.operations
    }
}

impl<C> Painted<C> {
    /// The operations to change, which counts as painting them anew.
    pub(crate) fn edit(&mut self) -> &mut Vec<PaintOperation<C>> {
        self.before = Cell::new(false);
        self.run = OnceCell::new();
        &mut self.operations
    }

    /// The run of the operations. Answers `None` where they have to be painted piece by piece,
    /// and the first time around unless they `moved`, since most of what a view paints anew is
    /// never painted again.
    pub(crate) fn run(&self, moved: bool) -> Option<&Run> {
        if !self.before.replace(true) && !moved {
            return None;
        }
        self.run.get_or_init(|| Run::of(&self.operations)).as_ref()
    }
}

/// The drawing order inside what a view painted, worked out once and kept while the view is
/// replayed. It holds for a view that is not cut by the mask around it.
#[derive(Debug)]
pub(crate) struct Run {
    /// The order of each primitive the view painted, counted from 1, or 0 for one its own masks
    /// cut away whole.
    orders: Vec<u16>,
    /// What the primitives cover, where they were painted.
    bounds: Bounds<ScaledPixels>,
    /// How many orders they take up.
    depth: u32,
    /// The kind drawn last in the highest of them.
    max_kind: PrimitiveKind,
    /// The highest kind under the run that its lowest order can share the order of.
    max_shared_kind: PrimitiveKind,
    /// What the backdrops in the run read of the frame, and the order of the highest of them.
    reach: Option<(Bounds<ScaledPixels>, DrawOrder)>,
}

impl Run {
    /// The run of a view that painted `operations`, or `None` when it holds more than plain
    /// primitives and layers of them.
    pub(crate) fn of<C>(operations: &[PaintOperation<C>]) -> Option<Self> {
        let mut tree = BoundsTree::default();
        let mut run = Self {
            orders: Vec::new(),
            bounds: Bounds::default(),
            depth: 0,
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            reach: None,
        };
        let mut operations = operations.iter();
        while let Some(operation) = operations.next() {
            match operation {
                PaintOperation::Primitive(primitive) => {
                    let bounds = primitive.clipped_bounds();
                    if bounds.is_empty() {
                        run.orders.push(0);
                        continue;
                    }
                    if primitive.is_fixed() {
                        return None;
                    }
                    let kind = primitive.kind();
                    let shared = kind.max_shared_kind();
                    let order = match primitive.reach(bounds) {
                        Some(reach) => {
                            let order = tree.insert_reaching(
                                bounds,
                                reach,
                                kind,
                                shared,
                                PrimitiveKind::Backdrop,
                            );
                            run.reach = Some(match run.reach {
                                Some((all, highest)) => (all.join(&reach), highest.max(order)),
                                None => (reach, order),
                            });
                            order
                        }
                        None => tree.insert(bounds, kind, shared),
                    };
                    run.note(order, bounds, kind, shared);
                    run.orders.push(u16::try_from(order).ok()?);
                }
                PaintOperation::FlatLayer(header) => {
                    let body = operations.by_ref().take(header.len as usize);
                    let order = (header.len > 0).then(|| {
                        tree.insert(header.bounds, header.max_kind, header.max_shared_kind)
                    });
                    for operation in body {
                        let PaintOperation::Primitive(primitive) = operation else {
                            return None;
                        };
                        let bounds = primitive.clipped_bounds();
                        if primitive.is_fixed() || primitive.reach(bounds).is_some() {
                            return None;
                        }
                        run.orders.push(match bounds.is_empty() {
                            true => 0,
                            false => u16::try_from(order?).ok()?,
                        });
                    }
                    if let Some(order) = order {
                        run.note(
                            order,
                            header.bounds,
                            header.max_kind,
                            header.max_shared_kind,
                        );
                    }
                    let Some(PaintOperation::EndLayer) = operations.next() else {
                        return None;
                    };
                }
                _ => return None,
            }
        }
        (run.depth > 0).then_some(run)
    }

    fn note(
        &mut self,
        order: DrawOrder,
        bounds: Bounds<ScaledPixels>,
        kind: PrimitiveKind,
        max_shared_kind: PrimitiveKind,
    ) {
        self.bounds = match self.depth {
            0 => bounds,
            _ => self.bounds.join(&bounds),
        };
        match order.cmp(&self.depth) {
            std::cmp::Ordering::Greater => (self.depth, self.max_kind) = (order, kind),
            std::cmp::Ordering::Equal => self.max_kind = self.max_kind.max(kind),
            std::cmp::Ordering::Less => {}
        }
        if order == 1 {
            self.max_shared_kind = self.max_shared_kind.min(max_shared_kind);
        }
    }
}

impl Scene {
    /// Paints `operations`, which `run` was worked out from, carried along by `shift` when the
    /// view is a movable one. Answers false and paints nothing where the mask around the view cuts
    /// into them, or where a layer or a span being drawn has to see each of them.
    pub(crate) fn replay_run<C>(
        &mut self,
        operations: &[PaintOperation<C>],
        run: &Run,
        shift: Option<&shift::Shift>,
    ) -> bool {
        if !self.layer_stack.is_empty() || self.spans.is_open() {
            return false;
        }
        let moved = |bounds| shift.map_or(bounds, |shift| shift.bounds(bounds));
        let bounds = moved(run.bounds);
        if shift.is_some_and(|shift| bounds.intersect(&shift.clip) != bounds) {
            return false;
        }
        let reach = run.reach.map(|(reach, highest)| (moved(reach), highest));
        let first = self.primitive_bounds.insert_run(
            bounds,
            reach,
            run.depth,
            run.max_kind,
            run.max_shared_kind,
        );
        let mut orders = run.orders.iter();
        for operation in operations {
            let PaintOperation::Primitive(primitive) = operation else {
                continue;
            };
            let order = orders.next().copied();
            debug_assert!(order.is_some(), "a primitive the run does not know");
            let Some(order) = order.filter(|&order| order > 0) else {
                continue;
            };
            let order = first + DrawOrder::from(order) - 1;
            match shift {
                Some(shift) => self.push_primitive(&shift.primitive(primitive), order),
                None => self.push_primitive(primitive, order),
            }
        }
        debug_assert!(orders.next().is_none(), "the run knows more primitives");
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Background, hsla, point, size};

    fn bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels(x), ScaledPixels(y)),
            size(ScaledPixels(width), ScaledPixels(height)),
        )
    }

    fn quad(at: Bounds<ScaledPixels>) -> PaintOperation {
        PaintOperation::Primitive(Primitive::Quad(Quad {
            bounds: at,
            content_mask: ContentMask {
                bounds: bounds(0., 0., 100., 100.),
            },
            background: Background::from(hsla(0., 0., 0., 1.)),
            ..Quad::default()
        }))
    }

    /// A shadow, which cannot share the order of a quad under it.
    fn shadow(at: Bounds<ScaledPixels>) -> PaintOperation {
        PaintOperation::Primitive(Primitive::Shadow(Shadow {
            order: 0,
            blur_radius: ScaledPixels(0.),
            bounds: at,
            corner_radii: Corners::default(),
            content_mask: ContentMask {
                bounds: bounds(0., 0., 100., 100.),
            },
            color: hsla(0., 0., 0., 1.),
            shape_bounds: at,
            shape_corner_radii: Corners::default(),
            inset: false.into(),
            element_corner_smoothing: 0.,
            element_bounds: at,
            element_corner_radii: Corners::default(),
        }))
    }

    fn shift(y: f32) -> shift::Shift {
        shift::Shift {
            logical: Point::default(),
            device: point(ScaledPixels(0.), ScaledPixels(y)),
            clip: bounds(0., 0., 100., 100.),
        }
    }

    #[test]
    fn a_run_keeps_its_own_order_over_what_it_lands_on() {
        let operations = [
            quad(bounds(0., 0., 20., 10.)),
            shadow(bounds(2., 2., 4., 4.)),
            quad(bounds(200., 0., 4., 4.)),
        ];
        let run = Run::of(&operations).unwrap();
        let mut scene = Scene::default();
        scene.push_layer();
        scene.pop_layer();
        let PaintOperation::Primitive(under) = quad(bounds(0., 40., 100., 60.)) else {
            unreachable!()
        };
        scene.insert_primitive(under);
        assert!(scene.replay_run(&operations, &run, Some(&shift(20.))));
        assert!(scene.replay_run(&operations, &run, Some(&shift(50.))));
        let quads: Vec<_> = scene.quads.iter().map(|quad| quad.order).collect();
        let shadows: Vec<_> = scene.shadows.iter().map(|shadow| shadow.order).collect();
        let [under, free, landed] = quads[..] else {
            panic!("the piece outside the mask should not be painted: {quads:?}");
        };
        assert_eq!(
            (free, shadows[0]),
            (1, 2),
            "a run on nothing starts at the bottom"
        );
        assert!(landed >= under);
        assert_eq!(shadows[1], landed + 1);
        // What is painted over a run afterwards stands above all of it.
        let PaintOperation::Primitive(over) = quad(bounds(3., 23., 2., 2.)) else {
            unreachable!()
        };
        scene.insert_primitive(over);
        assert!(scene.quads.last().unwrap().order >= shadows[0]);
    }

    #[test]
    fn a_run_cut_by_the_mask_around_it_is_painted_piece_by_piece() {
        let operations = [quad(bounds(0., 0., 20., 10.))];
        let run = Run::of(&operations).unwrap();
        let mut scene = Scene::default();
        assert!(!scene.replay_run(&operations, &run, Some(&shift(95.))));
        assert_eq!(scene.len(), 0);
    }

    /// A backdrop that blurs two pixels around it.
    fn backdrop(at: Bounds<ScaledPixels>) -> PaintOperation {
        PaintOperation::Primitive(Primitive::Backdrop(Backdrop {
            bounds: at,
            content_mask: ContentMask {
                bounds: bounds(0., 0., 100., 100.),
            },
            blur: 2.,
            ..Backdrop::default()
        }))
    }

    #[test]
    fn a_run_of_backdrops_stands_between_what_it_blurs_and_what_comes_after() {
        let operations = [
            backdrop(bounds(0., 20., 50., 4.)),
            backdrop(bounds(0., 24., 50., 4.)),
            quad(bounds(0., 20., 50., 8.)),
        ];
        let mut painted = Painted::default();
        painted.edit().extend(operations);
        assert!(painted.run(false).is_none(), "painted once");
        let run = painted.run(false).expect("painted again");
        let mut scene = Scene::default();
        let insert = |scene: &mut Scene, operation| {
            let PaintOperation::Primitive(primitive) = operation else {
                unreachable!()
            };
            scene.insert_primitive(primitive);
        };
        // Neither quad touches a backdrop, but both lie in what they read.
        insert(&mut scene, quad(bounds(0., 18.5, 50., 1.)));
        assert!(scene.replay_run(&painted, run, None));
        insert(&mut scene, quad(bounds(0., 28.5, 50., 1.)));
        let [read, tint, after] = [0, 1, 2].map(|ix| scene.quads[ix].order);
        let [first, second] = [0, 1].map(|ix| scene.backdrops[ix].order);
        assert_eq!(first, second, "the backdrops blur in one batch");
        assert!(read < first, "what they read is drawn before them");
        assert!(tint >= first && after >= first, "the rest is drawn after");
    }

    #[test]
    fn a_run_orders_a_mixed_scene_as_painting_it_piece_by_piece_does() {
        let layer = |body: Vec<PaintOperation>| {
            let mut operations = vec![PaintOperation::StartLayer];
            let mut layer = OpenLayer::new(0);
            for operation in body {
                let PaintOperation::Primitive(primitive) = &operation else {
                    unreachable!()
                };
                layer.record_primitive(primitive, primitive.clipped_bounds());
                operations.push(operation);
            }
            layer.finish(&mut operations);
            operations.push(PaintOperation::EndLayer);
            operations
        };
        let operations: Vec<_> = [
            vec![
                quad(bounds(0., 0., 60., 60.)),
                shadow(bounds(4., 4., 20., 20.)),
                quad(bounds(4., 4., 20., 20.)),
                // Cut away whole by its own mask.
                quad(bounds(200., 0., 4., 4.)),
                backdrop(bounds(0., 40., 50., 6.)),
            ],
            layer(vec![
                quad(bounds(0., 40., 50., 6.)),
                shadow(bounds(2., 41., 4., 4.)),
            ]),
            vec![
                backdrop(bounds(10., 10., 8., 8.)),
                quad(bounds(70., 70., 8., 8.)),
            ],
        ]
        .into_iter()
        .flatten()
        .collect();
        let run = Run::of(&operations).unwrap();
        let orders = |scene: &Scene| {
            let quads: Vec<_> = scene.quads.iter().map(|quad| quad.order).collect();
            let shadows: Vec<_> = scene.shadows.iter().map(|shadow| shadow.order).collect();
            let backdrops: Vec<_> = scene.backdrops.iter().map(|blur| blur.order).collect();
            (quads, shadows, backdrops)
        };
        let mut whole = Scene::default();
        assert!(whole.replay_run(&operations, &run, None));
        let mut pieces = Scene::default();
        pieces.replay_operations(&operations, &mut |_, ()| {});
        assert_eq!(orders(&whole), orders(&pieces));
        assert_eq!(whole.quads.len(), 4);
    }
}
