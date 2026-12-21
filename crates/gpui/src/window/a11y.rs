//! Accessibility support, provided by [AccessKit][accesskit].
//!
//! For a guide to making your app accessible, see the
//! [Accessibility chapter](https://gpui.rs/docs/app/accessibility/) of the GPUI
//! documentation.
//!
//! ## Architecture
//!
//! ```text
//!                              ┌────────────────────────────────┐   ┌─────────────────────┐
//!                           ┌─▶│ AccessKit Adapter (MacOS)      │◀─▶│ MacOS System APIs   │
//!                           │  └────────────────────────────────┘   └─────────────────────┘
//!                           │
//! ┌──────┐   ┌───────────┐  │  ┌────────────────────────────────┐   ┌─────────────────────┐
//! │ GPUI │◀─▶│ AccessKit │◀─┼─▶│ AccessKit Adapter (Windows)    │◀─▶│ Windows System APIs │
//! └──────┘   └───────────┘  │  └────────────────────────────────┘   └─────────────────────┘
//!                           │
//!                           │  ┌────────────────────────────────┐   ┌─────────────────────┐
//!                           └─▶│ AccessKit Adapter (Linux)      │◀─▶│ dbus                │
//!                              └────────────────────────────────┘   └─────────────────────┘
//! ```
//!
//! In order for GPUI apps to be usable for people using assistive technology,
//! we must do a few things:
//! - Inform the system when the UI changes meaningfully. This includes:
//!   - Reporting new/removed/changed UI elements
//!   - *Not* reporting irrelevant UI changes, e.g. an invisible `div()` being
//!     added.
//!   - Reporting the appearance and capabilities of each UI element. For example:
//!     - What does this piece of text say?
//!     - How far along is this progress bar?
//!     - Can this node be focused?
//!     - Can this node have a value directly assigned? (e.g. a slider)
//! - Allowing the system to interact with the UI by dispatching actions to
//!   nodes. Note that AccessKit has its own [`Action`] type, which is not the
//!   [`crate::Action`] trait.
//! - Activate and deactivate accessibility features when requested by the
//!   system.
//!
//! Activating and deactivating at the right time is trivial, so I won't go into
//! detail here. The other two are almost orthogonal in implementation.
//!
//! The state for both lives in the [`A11y`] struct in this module.
//!
//! ### Reporting UI changes
//!
//! Every frame, we build a [`TreeUpdate`] and send it to the platform-specific
//! adapter. A [`TreeUpdate`] is a representation of a subset of the UI tree.
//! When the adapter receives the update, it diffs it against the previous
//! update, and calls platform-specific APIs to inform screen readers about the
//! changes. Nodes may have been created, destroyed, or updated.
//!
//! Each node has an ID, and this ID *should* be stable across frames. If a
//! node's ID changes, then, from AccessKit's point of view, it is a different
//! node.
//!
//! We derive the node ID from the [`GlobalElementId`] in
//! [`GlobalElementId::accesskit_node_id`]. Nodes without [`GlobalElementId`]s
//! cannot produce an AccessKit [`NodeId`], and so are not included in the
//! accessibility tree. We try to warn when using accessibility APIs on
//! [`div()`] without setting an ID.
//!
//! This all happens in [`Drawable::prepaint`]. The [`A11y`] struct maintains a
//! stack of nodes during prepainting, which we can use to calculate the
//! [`NodeId`]s, and record parent-child relationships. Once all [`Element`]s in
//! a frame have been prepainted, we send the resulting [`TreeUpdate`] object to
//! the adapter and the screen reader can announce the changes.
//!
//! #### Synthetic children
//!
//! Additionally, some nodes can register "synthetic children" using
//! [`Element::a11y_synthetic_children`]. Normally, one accesskit node is pushed
//! for every [`Element`] with a role and id. However, sometimes a single
//! element may want to produce many accesskit nodes. These extra nodes are
//! referred to as "synthetic children" of the element providing a non-default
//! [`Element::a11y_synthetic_children`] implementation.
//!
//! The user is provided a builder-style API using [`A11ySubtreeBuilder`], which
//! allows them to create push nodes that are children of the current node, as
//! well as modify the current node itself.
//!
//! GPUI calls this callback *after* prepainting (and just before popping the
//! corresponding element), since this step may need prepaint information to be
//! available. In the future, we may want to add prepaint information more
//! generally to [`Element::write_a11y_info`], but for now that's not necessary.
//!
//! ### Responding to actions
//!
//! On adapter creation, we provide a callback to the adapter, which can be used
//! to dispatch actions. This callback forwards to [`A11y::action_listeners`], a
//! mapping from [`NodeId`]s to action handlers (basically just `Box<dyn
//! Fn()>`).
//!
//! This is populated in:
//! - [`Window::on_a11y_action`], which is called by:
//! - [`Interactivity::paint`], which is called by:
//! - [`StatefulInteractiveElement::on_a11y_action`], which is a public-facing API
//!
//! The listeners live in the frame, like mouse listeners, and are re-populated
//! during painting.
//!
//! ### Cached views
//!
//! A cached view that replays last frame's output instead of rendering also
//! replays its share of the tree. Everything a view's elements add while they
//! prepaint lands in one contiguous run of [`A11yFrame::nodes`] and
//! [`A11yFrame::focus`], which [`A11y::end_frame`] keeps in the frame. A replay
//! clones that run, attaches its outermost nodes to the node now on top of the
//! stack, moves bounds along when the view moved, and records the focus calls
//! again, so the tree comes out as a fresh render would build it.
//!
//! [`NodeId`]: accesskit::NodeId

use crate::*;

pub(crate) mod debug;

use crate::scene::Shift;
use crate::{App, Bounds, FocusId, Pixels, SharedString, Window};
use accesskit::{Action, NodeId, TreeUpdate};
use gpui_util::collections::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// The fixed AccessKit node ID used for the root of every window's a11y tree.
pub(crate) const ROOT_NODE_ID: NodeId = NodeId(0);

/// A listener for an accessibility action on a specific node.
pub(crate) type A11yActionListener =
    Box<dyn FnMut(Option<&accesskit::ActionData>, &mut Window, &mut App) + 'static>;

/// A node finished this frame, with what a cached view needs to replay it.
struct BuiltNode {
    id: NodeId,
    node: accesskit::Node,
    /// How many nodes enclose it. The root's children sit at 1.
    depth: u32,
    /// The logical bounds of the element that pushed it, `None` for the root and for synthetic
    /// children.
    bounds: Option<Bounds<Pixels>>,
}

/// A focus call an element made while it prepainted, kept so a cached view can make it again.
#[derive(Clone, Copy)]
enum FocusRecord {
    Focusable(NodeId, FocusId),
    Focus(NodeId),
    /// A claim of the active descendant, with the stack position of the focused node when that
    /// node enclosed the claiming one.
    ActiveDescendant {
        node: NodeId,
        focused_ancestor: Option<u32>,
    },
}

/// What one frame's accessibility tree took from its elements, kept with the frame so that a
/// cached view replaying it can add its share to the next tree.
#[derive(Default)]
pub(crate) struct A11yFrame {
    /// Whether the frame built a tree. A frame drawn without an active client holds nothing a
    /// replay could add, so a view recorded on it renders.
    pub(crate) built: bool,
    /// Every node in the order it was finished, so each view's nodes form one run.
    nodes: Vec<BuiltNode>,
    focus: Vec<FocusRecord>,
    /// Action listeners in the order elements registered them. A listener is taken out while it
    /// runs and when a replay moves it to the next frame.
    pub(crate) action_listeners: Vec<(NodeId, Action, Option<A11yActionListener>)>,
    #[cfg(debug_assertions)]
    node_info: FxHashMap<NodeId, debug::NodeDebugInfo>,
}

impl A11yFrame {
    pub(crate) fn clear(&mut self) {
        self.built = false;
        self.nodes.clear();
        self.focus.clear();
        self.action_listeners.clear();
        #[cfg(debug_assertions)]
        self.node_info.clear();
    }
}

/// Where an element at logical `bounds` stands in device pixels, as AccessKit takes it.
pub(crate) fn device_rect(bounds: Bounds<Pixels>, scale: f32) -> accesskit::Rect {
    accesskit::Rect {
        x0: (bounds.origin.x.0 * scale) as f64,
        y0: (bounds.origin.y.0 * scale) as f64,
        x1: ((bounds.origin.x.0 + bounds.size.width.0) * scale) as f64,
        y1: ((bounds.origin.y.0 + bounds.size.height.0) * scale) as f64,
    }
}

/// Computes the root window's visible geometry in device pixels, excluding client-side
/// decoration insets on untiled edges.
pub(crate) fn root_bounds(
    viewport_size: Size<Pixels>,
    decorations: Decorations,
    client_inset: Option<Pixels>,
    scale_factor: f32,
) -> accesskit::Rect {
    let mut bounds = Bounds::new(Point::default(), viewport_size);
    if let (Decorations::Client { tiling }, Some(inset)) = (decorations, client_inset) {
        let left = if tiling.left { px(0.) } else { inset };
        let right = if tiling.right { px(0.) } else { inset };
        let top = if tiling.top { px(0.) } else { inset };
        let bottom = if tiling.bottom { px(0.) } else { inset };
        bounds = Bounds::new(
            point(left, top),
            size(
                (bounds.size.width - left - right).max(px(0.)),
                (bounds.size.height - top - bottom).max(px(0.)),
            ),
        );
    }
    device_rect(bounds, scale_factor)
}

/// Per-window accessibility state.
///
/// Manages the AccessKit tree that is built each frame and the mappings
/// needed to dispatch incoming action requests back to the right elements.
pub(crate) struct A11y {
    /// Whether accessibility has been [forcibly disabled] for this window.
    ///
    /// [forcibly disabled]: crate::Application::new_inaccessible
    force_disabled: bool,
    /// Whether a11y features have been requested by the system.
    ///
    /// Updated by AccessKit using callbacks provided to the adapter. Can change
    /// halfway through a frame.
    active_flag: Arc<AtomicBool>,
    /// Whether a11y features are active for *this specific frame*.
    ///
    /// At the start of each frame, we load [`Self::active_flag`] (using
    /// [`Self::sync_active_flag`]) and use this to determine whether we
    /// should construct a [`TreeUpdate`] for this frame. It's important that
    /// this value is stable within a frame, because the builder API exposed by
    /// this type maintains a stack of nodes and each must be pushed and popped
    /// exactly once.
    ///
    /// At the end of the frame, we re-call [`Self::sync_active_flag`] to
    /// determine whether we should actually send the finished [`TreeUpdate`].
    active_this_frame: bool,
    pub(crate) nodes: A11yNodeBuilder,
    pub(crate) focus_ids: FxHashMap<NodeId, FocusId>,
    pub(crate) node_bounds: FxHashMap<NodeId, Bounds<Pixels>>,
    /// The focus calls of this frame in order, handed to the frame by [`Self::end_frame`].
    focus_log: Vec<FocusRecord>,
    /// The window's title, used to label the root node so assistive
    /// technology can tell windows apart.
    window_title: Option<SharedString>,
    /// The focus id we most recently reported as having no accessibility node,
    /// used to log at most once per focus change rather than every frame.
    last_focus_without_node: Option<FocusId>,
    /// Retains the last tree update (and, in debug builds, per-node provenance)
    /// so it can be dumped via [`crate::Window::debug_a11y_tree_json`].
    debug: debug::A11yDebug,
    /// Maps a view's [`EntityId`] to its `Render` type name
    #[cfg(debug_assertions)]
    pub(crate) view_type_names: FxHashMap<EntityId, &'static str>,
}

impl A11y {
    pub(crate) fn new(
        active_flag: Arc<AtomicBool>,
        force_disabled: bool,
        window_title: Option<SharedString>,
    ) -> Self {
        Self {
            force_disabled,
            active_flag,
            active_this_frame: false,
            nodes: A11yNodeBuilder::new(),
            focus_ids: FxHashMap::default(),
            node_bounds: FxHashMap::default(),
            focus_log: Vec::new(),
            window_title,
            last_focus_without_node: None,
            debug: debug::A11yDebug::default(),
            #[cfg(debug_assertions)]
            view_type_names: FxHashMap::default(),
        }
    }

    /// Logs (once per focus change) that the focused element is not exposed to
    /// assistive technology because it has no accessibility node. When this
    /// happens, screen readers fall back to announcing the whole window instead
    /// of the focused element. The fix is to give the element both an
    /// `.id(...)` and a `.role(...)`.
    pub(crate) fn note_focus_without_node(&mut self, focus_id: FocusId, reason: &str) {
        if self.last_focus_without_node != Some(focus_id) {
            self.last_focus_without_node = Some(focus_id);
            log::info!(
                "a11y: focused element ({focus_id:?}) has no accessibility node \
                 ({reason}); assistive technology will announce the whole window \
                 instead. Give it both an `.id(...)` and a `.role(...)` to expose it."
            );
        }
    }

    pub(crate) fn set_window_title(&mut self, title: impl Into<SharedString>) {
        self.window_title = Some(title.into());
    }

    /// Ensures that [`Self::is_active`] returns up to date information.
    ///
    /// See the docs for [`Self::active_flag`] and [`Self::active_this_frame`]
    /// for more commentary.
    pub(crate) fn sync_active_flag(&mut self) {
        self.active_this_frame = self.is_enabled() && self.active_flag.load(Ordering::SeqCst);
    }

    pub(crate) fn is_enabled(&self) -> bool {
        !self.force_disabled
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active_this_frame
    }

    pub(crate) fn set_focusable(&mut self, node_id: NodeId, focus_id: FocusId) {
        self.focus_log
            .push(FocusRecord::Focusable(node_id, focus_id));
        self.focus_ids.insert(node_id, focus_id);
    }

    /// How many nodes this frame has finished so far, where the next one a view adds will go.
    pub(crate) fn node_index(&self) -> usize {
        self.nodes.all_nodes.len()
    }

    /// How many focus calls this frame has recorded so far.
    pub(crate) fn focus_index(&self) -> usize {
        self.focus_log.len()
    }

    /// Report `node_id` as the currently-focused node, if it is present in the
    /// tree.
    ///
    /// Must only be called once per frame.
    pub(crate) fn set_focus(&mut self, node_id: NodeId) {
        self.focus_log.push(FocusRecord::Focus(node_id));
        // A focused node must have been registered as focusable this frame.
        if !self.focus_ids.contains_key(&node_id) {
            if cfg!(debug_assertions) {
                panic!("set_focus called for a node that was not registered with set_focusable");
            } else {
                log::warn!(
                    "a11y: set_focus called for a node that was not registered with \
                     set_focusable ({node_id:?})"
                );
            }
        }
        if self.nodes.has_node(node_id) {
            // The focused element is properly exposed; reset the dedup so a
            // later focus on a node-less element logs again.
            self.last_focus_without_node = None;
            self.nodes.set_focus(node_id);
        } else {
            // The element registered a focus handle and an id, but never got a
            // node because it has no role.
            if let Some(focus_id) = self.focus_ids.get(&node_id).copied() {
                self.note_focus_without_node(focus_id, "it has an id but no role");
            }
        }
    }

    pub(crate) fn set_active_descendant(&mut self, node_id: NodeId) {
        let stack = &self.nodes.ids_stack;
        let focused_ancestor = self
            .nodes
            .focus_position(&stack[..stack.len().saturating_sub(1)]);
        self.claim_active_descendant(node_id, focused_ancestor);
    }

    /// Makes `node_id` the active descendant if `focused_ancestor`, the stack position of the
    /// focused node, says a focused node encloses it.
    fn claim_active_descendant(&mut self, node_id: NodeId, focused_ancestor: Option<u32>) {
        self.focus_log.push(FocusRecord::ActiveDescendant {
            node: node_id,
            focused_ancestor,
        });
        // The active descendant must be a descendant of the focused container,
        // not the focused node itself.
        if self.nodes.node_is_focused(node_id) {
            if cfg!(debug_assertions) {
                panic!("set_active_descendant called on the focused node");
            } else {
                log::warn!("a11y: set_active_descendant called on the focused node ({node_id:?})");
            }
            return;
        }
        if self.nodes.has_node(node_id) && focused_ancestor.is_some() {
            self.nodes.set_active_descendant(node_id);
        }
    }

    /// Adds again what a cached view added to the tree last frame: the run `nodes` of
    /// `rendered`'s nodes, attached to the node now on top of the stack, and the run `focus` of
    /// its focus calls. When the view moved, `shift` moves every node's bounds along.
    pub(crate) fn replay(
        &mut self,
        rendered: &A11yFrame,
        nodes: Range<usize>,
        focus: Range<usize>,
        shift: Option<&Shift>,
    ) {
        let records = &rendered.nodes[nodes];
        // A view's last node is one of its outermost, since a node finishes after everything
        // inside it, so its depth is how deep the stack stood when the view prepainted.
        let was_base = records.last().map(|record| record.depth);
        let base = self.nodes.ids_stack.len() as u32;
        for record in records {
            if !self.nodes.can_push(record.id) {
                continue;
            }
            let mut node = record.node.clone();
            let mut bounds = record.bounds;
            // The node's own rectangle moves rather than being made anew from the element's
            // bounds, since an element may have set it to something else as it wrote its node.
            if let Some(shift) = shift {
                if let Some(bounds) = bounds.as_mut() {
                    bounds.origin += shift.logical;
                }
                if let Some(rect) = node.bounds() {
                    let (dx, dy) = (shift.device.x.0 as f64, shift.device.y.0 as f64);
                    node.set_bounds(accesskit::Rect {
                        x0: rect.x0 + dx,
                        y0: rect.y0 + dy,
                        x1: rect.x1 + dx,
                        y1: rect.y1 + dy,
                    });
                }
            }
            if let Some(bounds) = bounds {
                self.node_bounds.insert(record.id, bounds);
            }
            if Some(record.depth) == was_base
                && let Some((parent, _)) = self.nodes.nodes_stack.last_mut()
            {
                parent.push_child(record.id);
            }
            #[cfg(debug_assertions)]
            if let Some(info) = rendered.node_info.get(&record.id) {
                self.nodes.record_node_info(record.id, info.clone());
            }
            self.nodes.all_nodes.push(BuiltNode {
                id: record.id,
                node,
                depth: record.depth - was_base.unwrap_or(base) + base,
                bounds,
            });
        }

        for record in &rendered.focus[focus] {
            match *record {
                FocusRecord::Focusable(node, focus_id) => self.set_focusable(node, focus_id),
                FocusRecord::Focus(node) => self.set_focus(node),
                FocusRecord::ActiveDescendant {
                    node,
                    focused_ancestor,
                } => {
                    // A focused node inside the view moves down the stack with it. Outside it,
                    // the stack holds only the view's ancestors now, so look there.
                    let focused_ancestor = match (focused_ancestor, was_base) {
                        (Some(position), Some(was_base)) if position >= was_base => {
                            Some(position - was_base + base)
                        }
                        _ => self.nodes.focus_position(&self.nodes.ids_stack),
                    };
                    self.claim_active_descendant(node, focused_ancestor);
                }
            }
        }
    }

    /// Clear per-frame state and push the root node to start a new frame.
    pub(crate) fn begin_frame(&mut self) {
        self.focus_ids.clear();
        self.node_bounds.clear();
        self.focus_log.clear();
        self.nodes.begin_frame(self.window_title.as_ref());
    }

    /// Finalize the tree and produce a [`TreeUpdate`] for the platform adapter. The nodes and
    /// focus calls the frame recorded move into `next_frame`, where cached views replay them from
    /// on the frame after.
    pub(crate) fn end_frame(
        &mut self,
        root_bounds: accesskit::Rect,
        frame: debug::FrameDebugInfo,
        next_frame: &mut A11yFrame,
    ) -> TreeUpdate {
        self.nodes.set_root_bounds(root_bounds);
        let update = self.nodes.finalize();
        self.debug.capture(
            &update,
            self.nodes.focus,
            self.nodes.active_descendant,
            self.window_title.as_ref(),
            frame,
        );
        #[cfg(debug_assertions)]
        {
            self.debug.capture_node_info(&self.nodes.node_info);
            std::mem::swap(&mut self.nodes.node_info, &mut next_frame.node_info);
        }
        std::mem::swap(&mut self.nodes.all_nodes, &mut next_frame.nodes);
        std::mem::swap(&mut self.focus_log, &mut next_frame.focus);
        next_frame.built = true;
        update
    }

    /// Makes `active` the activation the platform reports, for tests that need a tree built.
    #[cfg(test)]
    pub(crate) fn set_active_for_test(&self, active: bool) {
        self.active_flag.store(active, Ordering::SeqCst);
    }

    /// The tree update the last frame sent to the platform.
    #[cfg(test)]
    pub(crate) fn last_tree_update(&self) -> Option<&TreeUpdate> {
        self.debug.last_tree_update()
    }

    pub(crate) fn debug_tree_json(&self) -> Option<String> {
        self.debug.to_json()
    }
}

/// Builder API for synthetic children. See the docs for
/// [`Element::a11y_synthetic_children`].
pub struct A11ySubtreeBuilder<'a> {
    parent_id: NodeId,
    nodes: &'a mut A11yNodeBuilder,
    /// Provenance of the real element whose `a11y_synthetic_children` is
    /// running.
    #[cfg(debug_assertions)]
    creator: debug::NodeCreator,
}

impl<'a> A11ySubtreeBuilder<'a> {
    pub(crate) fn new(parent_id: NodeId, nodes: &'a mut A11yNodeBuilder) -> Self {
        Self {
            parent_id,
            nodes,
            #[cfg(debug_assertions)]
            creator: debug::NodeCreator::default(),
        }
    }

    #[cfg(debug_assertions)]
    pub(crate) fn with_creator(mut self, creator: debug::NodeCreator) -> Self {
        self.creator = creator;
        self
    }

    /// Derive a [`NodeId`] for a synthetic child.
    ///
    /// The generated ID is based on the hash of `key`, as well as the parent's
    /// ID. This means that `key`s must be unique within the same
    /// [`Element::a11y_synthetic_children`] call, but may be duplicated across
    /// different calls.
    pub fn synthetic_node_id(&self, key: impl Hash) -> NodeId {
        let mut hasher = std::hash::DefaultHasher::default();
        self.parent_id.0.hash(&mut hasher);
        key.hash(&mut hasher);
        NodeId(hasher.finish())
    }

    /// Append a synthetic leaf node as a child of this element's node.
    ///
    /// Returns `false` if a node with this id is already present in the tree,
    /// in which case the node is discarded.
    pub fn push_child(&mut self, id: NodeId, node: accesskit::Node) -> bool {
        let pushed = self.nodes.push_leaf(id, node);
        #[cfg(debug_assertions)]
        if pushed {
            self.nodes.record_node_info(
                id,
                debug::NodeDebugInfo {
                    synthetic: true,
                    view: self.creator.view,
                    element_id: self.creator.element_id.clone(),
                    source_location: self.creator.source_location,
                },
            );
        }
        pushed
    }

    /// A mutable reference to the parent node.
    pub fn parent_node(&mut self) -> &mut accesskit::Node {
        self.nodes
            .current_node_mut()
            .expect("A11ySubtreeBuilder exists only while its element's node is on the stack")
    }
}

pub(crate) struct A11yNodeBuilder {
    ids_stack: SmallVec<[NodeId; 16]>,
    /// The open nodes with the logical bounds of the elements that pushed them.
    nodes_stack: SmallVec<[(accesskit::Node, Option<Bounds<Pixels>>); 16]>,
    /// The finished nodes in the order they finished, which [`Self::finalize`] copies into the
    /// update and the frame keeps for replays.
    all_nodes: Vec<BuiltNode>,
    seen_ids: FxHashSet<NodeId>,
    /// The node that GPUI considers focused. Note that this may be different to
    /// what is reported to accesskit - see [`Self::active_descendant`]
    focus: Option<NodeId>,
    /// If a node calls `.aria_active_descendant()`, AND an ancestor is focused,
    /// override it as the focused node. This supports the "active descendant"
    /// pattern, which allows a focused container to act as if a descendant is
    /// focused.
    active_descendant: Option<NodeId>,
    #[cfg(debug_assertions)]
    node_info: FxHashMap<NodeId, debug::NodeDebugInfo>,
}

impl A11yNodeBuilder {
    fn new() -> Self {
        Self {
            ids_stack: SmallVec::new(),
            nodes_stack: SmallVec::new(),
            all_nodes: Vec::new(),
            seen_ids: FxHashSet::default(),
            focus: None,
            active_descendant: None,
            #[cfg(debug_assertions)]
            node_info: FxHashMap::default(),
        }
    }

    /// Records provenance for a node already pushed this frame. Debug builds only.
    #[cfg(debug_assertions)]
    pub(crate) fn record_node_info(&mut self, id: NodeId, info: debug::NodeDebugInfo) {
        self.node_info.insert(id, info);
    }

    #[must_use]
    fn can_push(&mut self, id: NodeId) -> bool {
        debug_assert!(!self.ids_stack.is_empty(), "node pushed before push_root");

        if !self.seen_ids.insert(id) {
            debug_assert!(
                false,
                "Duplicate a11y node id: {id:?}. In a release build, this node would be silently discarded from the a11y tree."
            );
            return false;
        }

        true
    }

    /// Push a new node onto the stack. It becomes a child of the current
    /// top-of-stack node. `bounds` are the logical bounds of the element
    /// pushing it.
    ///
    /// Returns `true` if the node was successfully pushed.
    pub(crate) fn push(
        &mut self,
        id: NodeId,
        node: accesskit::Node,
        bounds: Option<Bounds<Pixels>>,
    ) -> bool {
        if !self.can_push(id) {
            return false;
        }

        if let Some((parent, _)) = self.nodes_stack.last_mut() {
            parent.push_child(id);
        }
        self.ids_stack.push(id);
        self.nodes_stack.push((node, bounds));
        true
    }

    /// Add a leaf node as a child of the current top-of-stack node, without
    /// pushing it onto the stack. Semantically equivalent to a [`Self::push`]
    /// followed by a [`Self::pop`].
    ///
    /// Returns `true` if the node was successfully pushed.
    pub(crate) fn push_leaf(&mut self, id: NodeId, node: accesskit::Node) -> bool {
        if !self.can_push(id) {
            return false;
        }

        if let Some((parent, _)) = self.nodes_stack.last_mut() {
            parent.push_child(id);
        }
        self.all_nodes.push(BuiltNode {
            id,
            node,
            depth: self.ids_stack.len() as u32,
            bounds: None,
        });
        true
    }

    pub(crate) fn current_node_mut(&mut self) -> Option<&mut accesskit::Node> {
        self.nodes_stack.last_mut().map(|(node, _)| node)
    }

    /// Pop the current node off the stack and finalize it into the all_nodes
    /// list.
    pub(crate) fn pop(&mut self) {
        debug_assert!(self.ids_stack.len() > 1, "pop would remove the root node");

        if let (Some(id), Some((node, bounds))) = (self.ids_stack.pop(), self.nodes_stack.pop()) {
            self.all_nodes.push(BuiltNode {
                id,
                node,
                depth: self.ids_stack.len() as u32,
                bounds,
            });
        }
    }

    /// Push the root node to start a new frame.
    fn begin_frame(&mut self, window_title: Option<&SharedString>) {
        self.all_nodes.clear();
        self.ids_stack.clear();
        self.nodes_stack.clear();
        self.seen_ids.clear();
        #[cfg(debug_assertions)]
        self.node_info.clear();
        let mut root_node = accesskit::Node::new(accesskit::Role::Window);
        if let Some(title) = window_title {
            root_node.set_label(title.to_string());
        }

        self.ids_stack.push(ROOT_NODE_ID);
        self.nodes_stack.push((root_node, None));
        self.focus = None;
        self.active_descendant = None;
    }

    /// Sets the root node's device-pixel bounds before [`Self::finalize`] pops it.
    fn set_root_bounds(&mut self, root_bounds: accesskit::Rect) {
        if let Some((root, _)) = self.nodes_stack.first_mut() {
            root.set_bounds(root_bounds);
        }
    }

    /// Returns whether a node with the given ID has been pushed in this frame.
    pub(crate) fn has_node(&self, id: NodeId) -> bool {
        id == ROOT_NODE_ID || self.seen_ids.contains(&id)
    }

    /// Returns whether `id` is the node currently reported as focused.
    pub(crate) fn node_is_focused(&self, id: NodeId) -> bool {
        self.focus == Some(id)
    }

    #[cfg(test)]
    pub(crate) fn focus_is_ancestor_of_current(&self) -> bool {
        // The current node is on top of the stack; everything below it is an
        // ancestor.
        let ancestor_count = self.ids_stack.len().saturating_sub(1);
        self.focus_position(&self.ids_stack[..ancestor_count])
            .is_some()
    }

    /// Where the focused node stands in `stack`, if it is there.
    fn focus_position(&self, stack: &[NodeId]) -> Option<u32> {
        let focus = self.focus?;
        stack
            .iter()
            .position(|id| *id == focus)
            .map(|position| position as u32)
    }

    pub(crate) fn set_active_descendant(&mut self, id: NodeId) {
        if self
            .active_descendant
            .is_some_and(|existing| existing != id)
        {
            if cfg!(debug_assertions) {
                panic!("active descendant claimed by multiple nodes in one frame");
            } else {
                log::warn!(
                    "a11y: multiple nodes claimed the active descendant this frame; \
                     using last-wins ({id:?})"
                );
            }
        }
        self.active_descendant = Some(id);
    }

    pub(crate) fn set_focus(&mut self, id: NodeId) {
        if self.focus.is_some() {
            if cfg!(debug_assertions) {
                panic!("set_focus called more than once in a single frame");
            } else {
                log::warn!(
                    "a11y: set_focus called more than once in a single frame; \
                     using last-wins ({id:?})"
                );
            }
        }
        self.focus = Some(id);
    }

    fn finalize(&mut self) -> TreeUpdate {
        // Stack should contain only the root node
        debug_assert_eq!(self.ids_stack.len(), 1);
        debug_assert_eq!(self.ids_stack[0], ROOT_NODE_ID);

        if self.ids_stack.len() != 1 {
            log::error!(
                "a11y: Stack imbalance at end of frame: expected 1 (root), got {}. \
                 Some elements may have pushed without popping.",
                self.ids_stack.len()
            );
        }

        // Pop remaining nodes (should just be the root).
        while !self.ids_stack.is_empty() {
            if let (Some(id), Some((node, bounds))) = (self.ids_stack.pop(), self.nodes_stack.pop())
            {
                self.all_nodes.push(BuiltNode {
                    id,
                    node,
                    depth: self.ids_stack.len() as u32,
                    bounds,
                });
            }
        }

        let focus = match self.active_descendant {
            Some(id) if self.has_node(id) => id,
            Some(id) => {
                if cfg!(debug_assertions) {
                    panic!("active_descendant set to {id:?}, which is not in the tree");
                } else {
                    log::warn!("active_descendant set to {id:?}, which is not in the tree");
                    self.focus.unwrap_or(ROOT_NODE_ID)
                }
            }

            _ => self.focus.unwrap_or(ROOT_NODE_ID),
        };

        let nodes = self
            .all_nodes
            .iter()
            .map(|built| (built.id, built.node.clone()))
            .collect();
        let update = TreeUpdate {
            nodes,
            tree: Some(accesskit::Tree::new(ROOT_NODE_ID)),
            tree_id: accesskit::TreeId::ROOT,
            focus,
        };

        Self::repair_tree_update(update)
    }

    /// Accesskit panics on invalid [`TreeUpdate`]s. This function defensively
    /// checks invariants that accesskit panics on, and tries to fix them.
    fn repair_tree_update(mut update: TreeUpdate) -> TreeUpdate {
        let node_ids: FxHashSet<NodeId> = update.nodes.iter().map(|(id, _)| *id).collect();

        // Focus must point to a node in the tree.
        if !node_ids.contains(&update.focus) {
            log::error!(
                "a11y: Focused node {:?} is not in the tree ({} nodes). \
                 Falling back to root. This is a bug in the a11y tree builder.",
                update.focus,
                update.nodes.len()
            );
            update.focus = ROOT_NODE_ID;
        }

        // Every child reference must point to a node in the update.
        for (id, node) in &mut update.nodes {
            let has_invalid_child = node
                .children()
                .iter()
                .any(|child_id| !node_ids.contains(child_id));
            if has_invalid_child {
                let children = node.children();
                let invalid_count = children
                    .iter()
                    .filter(|child_id| !node_ids.contains(child_id))
                    .count();
                log::error!(
                    "a11y: Node {:?} references {} children not present in the tree. \
                     Stripping invalid child references.",
                    id,
                    invalid_count
                );
                let valid: Vec<NodeId> = children
                    .iter()
                    .copied()
                    .filter(|child_id| node_ids.contains(child_id))
                    .collect();
                node.set_children(valid);
            }
        }

        update
    }
}

#[cfg(test)]
mod tests {
    // Import specific items rather than glob-importing `super`, which would pull
    // in gpui's own `test` attribute macro and shadow the standard one.
    use super::{A11y, A11yNodeBuilder, ROOT_NODE_ID};
    use crate::FocusId;
    use accesskit::{NodeId, Role};
    use std::sync::{Arc, atomic::AtomicBool};

    fn test_node() -> accesskit::Node {
        accesskit::Node::new(Role::GenericContainer)
    }

    fn new_builder() -> A11yNodeBuilder {
        let mut builder = A11yNodeBuilder::new();
        builder.begin_frame(None);
        builder
    }

    fn new_a11y() -> A11y {
        let mut a11y = A11y::new(Arc::new(AtomicBool::new(true)), false, None);
        a11y.begin_frame();
        a11y
    }

    #[test]
    fn root_node_carries_frame_bounds() {
        let bounds = accesskit::Rect::new(12.0, 12.0, 954.0, 1036.0);
        let mut a11y = new_a11y();

        let update = a11y.end_frame(bounds, Default::default(), &mut Default::default());
        let root = update
            .nodes
            .iter()
            .find_map(|(id, node)| (*id == ROOT_NODE_ID).then_some(node))
            .expect("root node missing from update");
        assert_eq!(root.bounds(), Some(bounds));
    }

    #[test]
    fn root_bounds_applies_client_inset_and_tiling() {
        use super::root_bounds;
        use crate::{Decorations, Tiling, px, size};

        let viewport = size(px(1000.), px(800.));

        // Server decorations ignore client_inset.
        assert_eq!(
            root_bounds(viewport, Decorations::Server, Some(px(12.)), 2.0),
            accesskit::Rect::new(0.0, 0.0, 2000.0, 1600.0)
        );

        // Floating client decorations inset all four edges and scale to device pixels.
        assert_eq!(
            root_bounds(
                viewport,
                Decorations::Client {
                    tiling: Tiling::default(),
                },
                Some(px(12.)),
                2.0,
            ),
            accesskit::Rect::new(24.0, 24.0, 1976.0, 1576.0)
        );

        // Tiled edges keep zero inset while untiled edges keep client_inset.
        let tiling = Tiling {
            left: true,
            top: true,
            right: false,
            bottom: false,
        };
        assert_eq!(
            root_bounds(viewport, Decorations::Client { tiling }, Some(px(10.)), 1.5),
            accesskit::Rect::new(0.0, 0.0, 1485.0, 1185.0)
        );

        // Oversized insets clamp width and height to zero rather than going negative.
        assert_eq!(
            root_bounds(
                size(px(10.), px(8.)),
                Decorations::Client {
                    tiling: Tiling::default(),
                },
                Some(px(20.)),
                1.0,
            ),
            accesskit::Rect::new(20.0, 20.0, 20.0, 20.0)
        );
    }

    #[test]
    fn accessibility_enabled_is_independent_of_activation() {
        for force_disabled in [false, true] {
            for active in [false, true] {
                let mut a11y = A11y::new(Arc::new(AtomicBool::new(active)), force_disabled, None);
                a11y.sync_active_flag();

                assert_eq!(a11y.is_enabled(), !force_disabled);
                assert_eq!(a11y.is_active(), !force_disabled && active);
            }
        }
    }

    #[test]
    fn active_descendant_honored_when_container_focused() {
        let mut builder = new_builder();
        let container = NodeId(1);
        let item = NodeId(2);

        assert!(builder.push(container, test_node(), None));
        builder.set_focus(container);
        assert!(builder.push(item, test_node(), None));

        // The item is on top of the stack; the focused container is its
        // ancestor, so the claim is honored.
        assert!(builder.focus_is_ancestor_of_current());
        builder.set_active_descendant(item);

        builder.pop(); // item
        builder.pop(); // container
        let update = builder.finalize();
        assert_eq!(update.focus, item);
    }

    #[test]
    fn active_descendant_honored_for_deep_descendant() {
        let mut builder = new_builder();
        let container = NodeId(1);
        let group = NodeId(2);
        let item = NodeId(3);

        assert!(builder.push(container, test_node(), None));
        builder.set_focus(container);
        assert!(builder.push(group, test_node(), None));
        assert!(builder.push(item, test_node(), None));

        // The item is a grandchild of the focused container; depth doesn't
        // matter, the focused ancestor is still on the stack.
        assert!(builder.focus_is_ancestor_of_current());
        builder.set_active_descendant(item);

        builder.pop(); // item
        builder.pop(); // group
        builder.pop(); // container
        let update = builder.finalize();
        assert_eq!(update.focus, item);
    }

    #[test]
    fn active_descendant_ignored_when_focus_in_other_subtree() {
        let mut builder = new_builder();
        let focused_container = NodeId(1);
        let focused_leaf = NodeId(2);
        let other_container = NodeId(3);
        let other_item = NodeId(4);

        // First subtree holds real focus.
        assert!(builder.push(focused_container, test_node(), None));
        assert!(builder.push(focused_leaf, test_node(), None));
        builder.set_focus(focused_leaf);
        builder.pop(); // focused_leaf
        builder.pop(); // focused_container

        // Second subtree: its item would claim the active descendant, but the
        // focus is not on any of its ancestors, so the gate rejects it.
        assert!(builder.push(other_container, test_node(), None));
        assert!(builder.push(other_item, test_node(), None));
        assert!(!builder.focus_is_ancestor_of_current());
        builder.pop(); // other_item
        builder.pop(); // other_container

        let update = builder.finalize();
        assert_eq!(update.focus, focused_leaf);
    }

    #[test]
    fn active_descendant_ignored_when_nothing_focused() {
        let mut builder = new_builder();
        let container = NodeId(1);
        let item = NodeId(2);

        assert!(builder.push(container, test_node(), None));
        assert!(builder.push(item, test_node(), None));

        // Nothing is focused (focus defaults to the root window node), so the
        // gate rejects the claim.
        assert!(!builder.focus_is_ancestor_of_current());
        builder.pop();
        builder.pop();

        let update = builder.finalize();
        assert_eq!(update.focus, ROOT_NODE_ID);
    }

    #[test]
    fn regular_focus_used_when_no_active_descendant() {
        let mut builder = new_builder();
        let focused = NodeId(1);

        assert!(builder.push(focused, test_node(), None));
        builder.set_focus(focused);
        builder.pop();

        let update = builder.finalize();
        assert_eq!(update.focus, focused);
    }

    #[test]
    fn focus_is_ancestor_excludes_self_and_non_ancestors() {
        let mut builder = new_builder();
        let container = NodeId(1);
        let item = NodeId(2);

        assert!(builder.push(container, test_node(), None));
        builder.set_focus(container);

        // With the focused container itself on top, it is not its own (strict)
        // ancestor, so the gate is false.
        assert!(!builder.focus_is_ancestor_of_current());

        assert!(builder.push(item, test_node(), None));
        // Now the focused container is a strict ancestor of the item on top.
        assert!(builder.focus_is_ancestor_of_current());

        builder.pop();
        builder.pop();
    }

    // The double-claim guard panics only in debug builds; in release it falls
    // back to last-wins with a warning.
    #[test]
    #[cfg_attr(
        debug_assertions,
        should_panic(expected = "active descendant claimed by multiple nodes")
    )]
    fn multiple_active_descendant_claims_panic_in_debug() {
        let mut builder = new_builder();
        builder.set_active_descendant(NodeId(1));
        builder.set_active_descendant(NodeId(2));
    }

    // Setting focus twice in one frame means two elements both claimed window
    // focus; that panics in debug and falls back to last-wins in release.
    #[test]
    #[cfg_attr(
        debug_assertions,
        should_panic(expected = "set_focus called more than once")
    )]
    fn setting_focus_twice_panics_in_debug() {
        let mut builder = new_builder();
        builder.set_focus(NodeId(1));
        builder.set_focus(NodeId(2));
    }

    // Focusing a node that was never registered as focusable is a bug: panic in
    // debug, warn in release.
    #[test]
    #[cfg_attr(
        debug_assertions,
        should_panic(expected = "was not registered with set_focusable")
    )]
    fn set_focus_without_set_focusable() {
        let mut a11y = new_a11y();
        let node = NodeId(1);
        assert!(a11y.nodes.push(node, test_node(), None));
        // set_focusable was never called for `node`.
        a11y.set_focus(node);
    }

    // The focused node cannot also be its own active descendant: panic in
    // debug, warn in release.
    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "on the focused node"))]
    fn set_active_descendant_on_focused_node() {
        let mut a11y = new_a11y();
        let node = NodeId(1);
        assert!(a11y.nodes.push(node, test_node(), None));
        a11y.set_focusable(node, FocusId::default());
        a11y.set_focus(node);
        a11y.set_active_descendant(node);
    }

    // Two sibling children of a focused container both claim the active
    // descendant (both pass the focus gate). The second claim is a bug: panic
    // in debug, last-wins + warn in release.
    #[test]
    #[cfg_attr(
        debug_assertions,
        should_panic(expected = "active descendant claimed by multiple nodes")
    )]
    fn two_siblings_claiming_active_descendant() {
        let mut a11y = new_a11y();
        let container = NodeId(1);
        let first = NodeId(2);
        let second = NodeId(3);

        assert!(a11y.nodes.push(container, test_node(), None));
        a11y.set_focusable(container, FocusId::default());
        a11y.set_focus(container);

        assert!(a11y.nodes.push(first, test_node(), None));
        a11y.set_active_descendant(first);
        a11y.nodes.pop(); // first

        assert!(a11y.nodes.push(second, test_node(), None));
        a11y.set_active_descendant(second);
        a11y.nodes.pop(); // second

        a11y.nodes.pop(); // container
    }

    // Node A is focused; node C (a child of the unfocused node B) claims the
    // active descendant. The final tree must still report A as focused.
    #[test]
    fn active_descendant_in_unfocused_subtree_keeps_real_focus() {
        let mut a11y = new_a11y();
        let a = NodeId(1);
        let b = NodeId(2);
        let c = NodeId(3);

        assert!(a11y.nodes.push(a, test_node(), None));
        a11y.set_focusable(a, FocusId::default());
        a11y.set_focus(a);
        a11y.nodes.pop(); // a

        assert!(a11y.nodes.push(b, test_node(), None));
        assert!(a11y.nodes.push(c, test_node(), None));
        a11y.set_active_descendant(c);
        a11y.nodes.pop(); // c
        a11y.nodes.pop(); // b

        let update = a11y.end_frame(
            accesskit::Rect::default(),
            Default::default(),
            &mut Default::default(),
        );
        assert_eq!(update.focus, a);
    }
}
