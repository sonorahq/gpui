//! Named stretches of paint a later frame can paint again once their element is gone.

use super::*;
use gpui_util::collections::FxHashMap;

/// Names a stretch of paint, see [`Window::with_paint_span`](crate::Window::with_paint_span).
pub type SpanId = u64;

/// What one span painted, flat and where it stood in the window.
pub(crate) struct PaintSpan {
    pub(crate) bounds: Bounds<Pixels>,
    pub(crate) operations: Vec<PaintOperation>,
}

/// The spans of the frame being painted and of the one before it.
#[derive(Default)]
pub(super) struct Spans {
    painted: FxHashMap<SpanId, PaintSpan>,
    last: FxHashMap<SpanId, PaintSpan>,
    /// The spans being painted now, innermost last. Everything that goes into the scene goes into
    /// each of them.
    open: SmallVec<[(SpanId, PaintSpan); 1]>,
}

impl Spans {
    /// Starts a frame, whose spans are looked up in the one that ends.
    pub(super) fn begin_frame(&mut self) {
        self.open.clear();
        std::mem::swap(&mut self.painted, &mut self.last);
        self.painted.clear();
    }

    /// Whether neither this frame nor the last painted a span.
    pub(super) fn is_empty(&self) -> bool {
        self.open.is_empty() && self.painted.is_empty() && self.last.is_empty()
    }

    pub(super) fn is_open(&self) -> bool {
        !self.open.is_empty()
    }

    #[inline]
    pub(super) fn note(&mut self, operation: impl Fn() -> PaintOperation) {
        for (_, span) in &mut self.open {
            span.operations.push(operation());
        }
    }
}

impl Scene {
    /// Starts a span: what is painted until [`Scene::pop_span`] can be painted again by the next
    /// frame.
    pub(crate) fn push_span(&mut self, id: SpanId, bounds: Bounds<Pixels>) {
        let span = PaintSpan {
            bounds,
            operations: Vec::new(),
        };
        self.spans.open.push((id, span));
    }

    pub(crate) fn pop_span(&mut self) {
        if let Some((id, span)) = self.spans.open.pop() {
            self.spans.painted.insert(id, span);
        }
    }

    /// The span `id` as this frame has painted it so far.
    pub(crate) fn painted_span(&self, id: SpanId) -> Option<&PaintSpan> {
        self.spans.painted.get(&id)
    }

    /// The span `id` as the frame before this one painted it.
    pub(crate) fn last_span(&self, id: SpanId) -> Option<&PaintSpan> {
        self.spans.last.get(&id)
    }
}

impl PaintSpan {
    /// What the span painted, with the alpha of every colour scaled by `fade` and every layer
    /// and filter closed. A span pushed by hand can open one it does not close, or close one it
    /// did not open.
    pub(crate) fn faded(&self, fade: f32) -> Vec<PaintOperation> {
        let mut open = Vec::new();
        let mut faded = Vec::with_capacity(self.operations.len());
        for operation in &self.operations {
            faded.push(match operation {
                PaintOperation::Primitive(primitive) => {
                    PaintOperation::Primitive(primitive.clone().faded(fade))
                }
                PaintOperation::AnimatedSprite(animated) => {
                    let (sprite, animation) = &**animated;
                    let sprite = MonochromeSprite {
                        color: sprite.color.opacity(fade),
                        ..*sprite
                    };
                    PaintOperation::AnimatedSprite(Box::new((sprite, *animation)))
                }
                PaintOperation::StartLayer | PaintOperation::StartFilter(_) => {
                    open.push(match operation {
                        PaintOperation::StartLayer => PaintOperation::EndLayer,
                        _ => PaintOperation::EndFilter,
                    });
                    operation.clone()
                }
                PaintOperation::EndLayer | PaintOperation::EndFilter => match open.pop() {
                    Some(end) => end,
                    None => continue,
                },
                PaintOperation::FlatLayer(_)
                | PaintOperation::StartSpan(..)
                | PaintOperation::EndSpan
                | PaintOperation::Child(()) => continue,
            });
        }
        faded.extend(open.into_iter().rev());
        faded
    }
}
