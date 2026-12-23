//! What a cached view that is reused adds to the accessibility tree again.
//!
//! The tree is built anew each frame, so a view that does not render keeps its share of it. The
//! nodes its elements finished are added again under the node now on top of the stack, moved along
//! when the view moved, and its action listeners are attached again. Focus may have moved since, so
//! it is reported for whichever node holds it now.

#[cfg(debug_assertions)]
use super::debug;
use super::{A11y, A11yActionListener};
use crate::{Bounds, FocusId, Pixels, scene::shift::Shift};
use accesskit::{Action, NodeId};
use smallvec::SmallVec;
use std::{cell::RefCell, rc::Rc};

pub(crate) type SharedActionListener = Rc<RefCell<A11yActionListener>>;

/// A call an element made while it was drawn, apart from adding its node.
#[derive(Clone)]
pub(super) enum A11yCall {
    Focusable(NodeId, FocusId),
    /// A claim of the active descendant, with the nodes around the one that claims it.
    ActiveDescendant(NodeId, SmallVec<[NodeId; 16]>),
    Listen(NodeId, Action, SharedActionListener),
}

/// A finished node, with the logical bounds of the element it stands for.
struct RecordedNode {
    id: NodeId,
    node: accesskit::Node,
    bounds: Option<Bounds<Pixels>>,
    #[cfg(debug_assertions)]
    info: Option<debug::NodeDebugInfo>,
}

/// The share of the tree one cached view added.
#[derive(Default)]
pub(crate) struct A11yRecording {
    nodes: Vec<RecordedNode>,
    /// The outermost of its nodes, which the node around the view lists as children.
    roots: Vec<NodeId>,
    prepaint_calls: Vec<A11yCall>,
    paint_calls: Vec<A11yCall>,
}

/// How far the tree had come when a view began to draw.
#[derive(Clone, Copy)]
pub(crate) struct A11yMark {
    nodes: usize,
    siblings: usize,
    calls: usize,
}

impl A11y {
    /// Where the tree stands now, or `None` while none is built.
    pub(crate) fn mark(&self) -> Option<A11yMark> {
        self.is_active().then(|| A11yMark {
            nodes: self.nodes.all_nodes.len(),
            siblings: self
                .nodes
                .nodes_stack
                .last()
                .map_or(0, |parent| parent.children().len()),
            calls: self.calls.len(),
        })
    }

    /// What a view prepainted since `mark` added.
    pub(crate) fn record_prepaint(&self, mark: Option<A11yMark>) -> Option<A11yRecording> {
        let mark = mark?;
        let nodes = &self.nodes;
        Some(A11yRecording {
            nodes: nodes.all_nodes[mark.nodes..]
                .iter()
                .map(|(id, node)| RecordedNode {
                    id: *id,
                    node: node.clone(),
                    bounds: self.node_bounds.get(id).copied(),
                    #[cfg(debug_assertions)]
                    info: nodes.node_info.get(id).cloned(),
                })
                .collect(),
            roots: nodes.nodes_stack.last().map_or(Vec::new(), |parent| {
                parent.children()[mark.siblings..].to_vec()
            }),
            prepaint_calls: self.calls[mark.calls..].to_vec(),
            paint_calls: Vec::new(),
        })
    }

    /// Adds what the view painted since `mark` to its `recording`.
    pub(crate) fn record_paint(
        &self,
        mark: Option<A11yMark>,
        recording: &mut Option<A11yRecording>,
    ) {
        if let (Some(mark), Some(recording)) = (mark, recording) {
            recording.paint_calls = self.calls[mark.calls..].to_vec();
        }
    }

    /// Adds again what a reused view added as it prepainted, its nodes moved by `shift`.
    pub(crate) fn replay_prepaint(
        &mut self,
        recording: &A11yRecording,
        shift: Option<&Shift>,
        focused: Option<FocusId>,
    ) {
        for recorded in &recording.nodes {
            if !self.nodes.can_push(recorded.id) {
                continue;
            }
            let mut node = recorded.node.clone();
            let mut bounds = recorded.bounds;
            // The node's own rectangle moves rather than being made anew from the element's
            // bounds, since an element may have set it to something else as it wrote its node.
            if let Some(shift) = shift {
                if let Some(bounds) = bounds.as_mut() {
                    bounds.origin += shift.logical;
                }
                if let Some(rect) = node.bounds() {
                    let by = accesskit::Vec2::new(
                        f64::from(shift.device.x.0),
                        f64::from(shift.device.y.0),
                    );
                    node.set_bounds(rect + by);
                }
            }
            if let Some(bounds) = bounds {
                self.node_bounds.insert(recorded.id, bounds);
            }
            #[cfg(debug_assertions)]
            if let Some(info) = &recorded.info {
                self.nodes.record_node_info(recorded.id, info.clone());
            }
            self.nodes.all_nodes.push((recorded.id, node));
        }
        if let Some(parent) = self.nodes.nodes_stack.last_mut() {
            for &root in &recording.roots {
                parent.push_child(root);
            }
        }
        self.replay_calls(&recording.prepaint_calls, focused);
    }

    /// Makes the calls again that a reused view made as it painted.
    pub(crate) fn replay_paint(&mut self, recording: &A11yRecording, focused: Option<FocusId>) {
        self.replay_calls(&recording.paint_calls, focused);
    }

    fn replay_calls(&mut self, calls: &[A11yCall], focused: Option<FocusId>) {
        for call in calls {
            match call {
                A11yCall::Focusable(node, focus) => {
                    self.set_focusable(*node, *focus);
                    if focused == Some(*focus) {
                        self.set_focus(*node);
                    }
                }
                A11yCall::ActiveDescendant(node, around) => {
                    self.claim_active_descendant(*node, around.clone());
                }
                A11yCall::Listen(node, action, listener) => {
                    self.share_action_listener(*node, *action, listener.clone());
                }
            }
        }
    }
}
