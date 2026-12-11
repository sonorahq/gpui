use crate::{
    AnyElement, AnyEntity, AnyWeakEntity, App, AvailableSpace, Bounds, ContentMask, Context,
    Element, ElementId, Entity, EntityId, GlobalElementId, InspectorElementId, IntoElement,
    LayoutId, PaintIndex, Pixels, PrepaintStateIndex, Render, RenderOnce, Size, Style,
    StyleRefinement, TextStyle, WeakEntity,
};
use crate::{
    Empty, Window,
    key_dispatch::SplicedReuse,
    scene::{Culled, Footprint, Shift, Shown},
    taffy::{ScopeRun, Unrounded},
};
use anyhow::Result;
use gpui_util::collections::FxHashSet;
use refineable::Refineable;
use std::{
    any::{TypeId, type_name},
    fmt,
    ops::Range,
};

pub(crate) mod island;

pub(crate) use island::IslandRecord;

/// A dynamically-typed view handle that can be downcast to a specific `Entity<V>`.
///
/// This is the type-erased counterpart to [`ViewElement`]: it holds an entity plus
/// a function pointer to its render, and is itself a [`View`], so embedding it as an
/// element goes through the same [`ViewElement`] machinery as any other view.
#[derive(Clone, Debug)]
pub struct AnyView {
    entity: AnyEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
    view_type_name: &'static str,
}

impl<V: Render> From<Entity<V>> for AnyView {
    fn from(value: Entity<V>) -> Self {
        AnyView {
            entity: value.into_any(),
            render: any_view::render::<V>,
            view_type_name: type_name::<V>(),
        }
    }
}

impl AnyView {
    /// Embed this view as a cached [`ViewElement`] laid out at `style`.
    ///
    /// The rendered subtree is recycled from the previous frame unless
    /// [Context::notify] was called on the backing entity since it was rendered
    /// (or [Window::refresh] is called, which ignores caching).
    pub fn cached(self, style: StyleRefinement) -> ViewElement<AnyView> {
        self.into_element().cached(style)
    }

    /// Convert this to a weak handle.
    pub fn downgrade(&self) -> AnyWeakView {
        AnyWeakView {
            entity: self.entity.downgrade(),
            render: self.render,
            view_type_name: self.view_type_name,
        }
    }

    /// Convert this to a [Entity] of a specific type.
    /// If this handle does not contain a view of the specified type, returns itself in an `Err` variant.
    pub fn downcast<T: 'static>(self) -> Result<Entity<T>, Self> {
        match self.entity.downcast() {
            Ok(entity) => Ok(entity),
            Err(entity) => Err(Self {
                entity,
                render: self.render,
                view_type_name: self.view_type_name,
            }),
        }
    }

    /// Gets the [TypeId] of the underlying view.
    pub fn entity_type(&self) -> TypeId {
        self.entity.entity_type
    }

    /// The [`EntityId`] of this view.
    pub fn entity_id(&self) -> EntityId {
        self.entity.entity_id()
    }
}

impl PartialEq for AnyView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl Eq for AnyView {}

/// `AnyView` is the type-erased [`View`]: its `render` is a function pointer rather
/// than a concrete type, but it participates in the reactive graph exactly like any
/// other view via [`ViewElement`].
impl View for AnyView {
    fn entity_id(&self) -> Option<EntityId> {
        Some(self.entity.entity_id())
    }

    #[cfg(not(gpui_hot_reload))]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        (self.render)(&self, window, cx)
    }

    // The stored function pointer was captured from the original binary, so it must be looked up
    // in the jump table to reach the patched render.
    #[cfg(gpui_hot_reload)]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        subsecond::HotFn::current(self.render).call((&self, window, cx))
    }
}

impl<V: 'static + Render> IntoElement for Entity<V> {
    type Element = ViewElement<Entity<V>>;

    fn into_element(self) -> Self::Element {
        ViewElement::with_type_name(self, type_name::<V>())
    }

    #[inline(never)]
    fn into_any_element(self) -> AnyElement {
        self.into_element().into_any()
    }
}

impl IntoElement for AnyView {
    type Element = ViewElement<AnyView>;

    fn into_element(self) -> Self::Element {
        let view_type_name = self.view_type_name;
        ViewElement::with_type_name(self, view_type_name)
    }
}

/// A weak, dynamically-typed view handle.
pub struct AnyWeakView {
    entity: AnyWeakEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
    view_type_name: &'static str,
}

impl AnyWeakView {
    /// Upgrade to a strong `AnyView` handle, if the view is still alive.
    pub fn upgrade(&self) -> Option<AnyView> {
        let entity = self.entity.upgrade()?;
        Some(AnyView {
            entity,
            render: self.render,
            view_type_name: self.view_type_name,
        })
    }
}

impl<V: 'static + Render> From<WeakEntity<V>> for AnyWeakView {
    fn from(view: WeakEntity<V>) -> Self {
        AnyWeakView {
            entity: view.into(),
            render: any_view::render::<V>,
            view_type_name: type_name::<V>(),
        }
    }
}

impl PartialEq for AnyWeakView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl std::fmt::Debug for AnyWeakView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnyWeakView")
            .field("entity_id", &self.entity.entity_id)
            .finish_non_exhaustive()
    }
}

mod any_view {
    use crate::{AnyElement, AnyView, App, IntoElement, Render, Window};

    pub(crate) fn render<V: 'static + Render>(
        view: &AnyView,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyElement {
        let view = view.clone().downcast::<V>().unwrap();
        // Record the view's Render type name so the accessibility debug dump can
        // attribute nodes to the view that produced them.
        #[cfg(debug_assertions)]
        window
            .a11y
            .view_type_names
            .insert(view.entity_id(), std::any::type_name::<V>());
        view.update(cx, |view, cx| view.render(window, cx).into_any_element())
    }
}

/// A renderable that participates in GPUI's reactive graph — the unifying model
/// behind [`Render`] and [`RenderOnce`].
///
/// When `entity_id()` returns `Some`, that id becomes the view's identity: it gets
/// a unique element-id space (so internal `use_state` / `.id(..)` never collide
/// across siblings) and `cx.notify()` on that entity re-renders only this view's
/// subtree. `None` behaves like a stateless component.
///
/// You rarely implement `View` directly. `Entity<T: Render>` and any `T: RenderOnce`
/// get a blanket impl below; implement it by hand only when a component needs both
/// parent-supplied props *and* a backing entity for identity.
pub trait View: 'static + Sized {
    /// This view's identity, if it has one. A view typically holds the backing
    /// entity as a field and returns its [`EntityId`] here.
    ///
    /// The id becomes this view's [`ElementId`], so two views keyed on the same
    /// entity must not be rendered at the same position in the element tree
    /// (e.g. as siblings under the same parent): their internal element state
    /// (`use_state`, scroll offsets, etc.) would silently collide. Nesting is
    /// fine — the id is scoped by the parent path.
    fn entity_id(&self) -> Option<EntityId>;

    /// Render this view into an element tree, consuming `self`.
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement;
}

/// A stateless component (`RenderOnce`) is a `View` with no identity.
impl<T: RenderOnce> View for T {
    fn entity_id(&self) -> Option<EntityId> {
        None
    }

    #[inline]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        RenderOnce::render(self, window, cx)
    }
}

/// An entity that renders itself (`Render`) is a `View` keyed on its own id.
impl<T: Render> View for Entity<T> {
    fn entity_id(&self) -> Option<EntityId> {
        Some(Entity::entity_id(self))
    }

    #[inline]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        self.update(cx, |this, cx| {
            Render::render(this, window, cx).into_any_element()
        })
    }
}

impl<T: Render> Entity<T> {
    /// Embed this entity as a cached [`ViewElement`] laid out at `style`.
    ///
    /// The rendered subtree is reused until the entity is notified (or the
    /// cached bounds / text style change). Caching requires a definite size:
    /// a cached view is laid out from `style` and is *not* measured from its
    /// contents. Use [`ViewElement::new`] (or `.child(entity)`) for the
    /// uncached case.
    #[track_caller]
    pub fn cached(self, style: StyleRefinement) -> ViewElement<Entity<T>> {
        ViewElement::with_type_name(self, type_name::<T>()).cached(style)
    }
}

/// The element type for [`View`] implementations. Wraps a `View` and hooks it
/// into layout, prepaint, and paint. Constructed via [`ViewElement::new`].
#[doc(hidden)]
pub struct ViewElement<V: View> {
    view: Option<V>,
    entity_id: Option<EntityId>,
    cached_style: Option<StyleRefinement>,
    /// Whether the cache may replay the view moved, see [`ViewElement::movable`].
    movable: bool,
    /// The view as an island, see [`ViewElement::island`].
    island: Option<AnyView>,
    /// Whether the view renders this frame though nothing notified it, see
    /// [`ViewElement::stale`].
    stale: bool,
    /// The node the view took in its parent's layout, from [`Element::request_layout`].
    layout_id: Option<LayoutId>,
    #[cfg(feature = "profiler")]
    view_type_name: &'static str,
    #[cfg(debug_assertions)]
    source: &'static core::panic::Location<'static>,
}

impl<V: View> ViewElement<V> {
    /// Wrap a [`View`] as an element.
    #[track_caller]
    pub fn new(view: V) -> Self {
        Self::with_type_name(view, type_name::<V>())
    }

    /// Wraps a view whose draw time profiling attributes to `view_type_name`,
    /// such as an entity's type rather than [`Entity`]'s.
    #[track_caller]
    #[cfg_attr(not(feature = "profiler"), expect(unused_variables))]
    pub(crate) fn with_type_name(view: V, view_type_name: &'static str) -> Self {
        let entity_id = view.entity_id();
        ViewElement {
            entity_id,
            cached_style: None,
            movable: false,
            island: None,
            stale: false,
            layout_id: None,
            #[cfg(feature = "profiler")]
            view_type_name,
            view: Some(view),
            #[cfg(debug_assertions)]
            source: core::panic::Location::caller(),
        }
    }

    /// Enable caching of this view's rendered subtree, laid out at `style`.
    /// The composer supplies the layout style because caching skips rendering
    /// the contents to measure them.
    ///
    /// Crate-private on purpose: caching is only sound for entity-backed views,
    /// where [`Context::notify`] is the contract that busts the cache. A stateless
    /// view has no such contract, so a frozen subtree could never be invalidated.
    /// Reach this through [`Entity::cached`] or [`AnyView::cached`], which are
    /// entity-backed by construction.
    pub(crate) fn cached(mut self, style: StyleRefinement) -> Self {
        self.cached_style = Some(style);
        self
    }

    /// Lets a cached view that only moved since last frame, as rows of a scrolled list do,
    /// replay last frame's output moved along instead of rendering again. It still renders
    /// whenever a render could come out differently, such as under the pointer or where its
    /// clip left something out, see [`Window::view_shift`].
    ///
    /// The view promises that nothing it renders decides what to draw from where it stands,
    /// as a virtual list does from its clip, and that nothing keeps its bounds past the frame
    /// other than through gpui's elements. An `Rc` a canvas fills with its bounds, or a
    /// listener that measures against bounds it captured, still holds where the view rendered
    /// until the pointer reaches the view and it renders again. gpui's own listeners measure
    /// against [`Window::hitbox_bounds`] instead.
    pub fn movable(mut self) -> Self {
        self.movable = true;
        self
    }

    /// Has a cached view render this frame though nothing notified it, when `stale`. A view
    /// whose owner hands it what to draw each frame, as a list hands its rows, says so when
    /// that changed rather than notifying the view in the middle of drawing. It is still laid
    /// out from its style, so what it draws changes nothing around it.
    pub fn stale(mut self, stale: bool) -> Self {
        self.stale = stale;
        self
    }
}

impl<T: Render> ViewElement<Entity<T>> {
    /// Lets this cached view draw alone when it is notified. The cached views around it are not
    /// dirtied by it: they replay what they drew last frame with this view rendered again in
    /// its place, and render only where that cannot work, such as on the first frame after
    /// they replayed whole or while an accessibility client is active.
    ///
    /// The views around it promise that nothing they draw comes from this view's state, since
    /// they do not render when it changes. One that does read it, as a button reading whether
    /// the island scrolled away, has to be notified itself when that changes. An island inside
    /// a movable view or a deferred draw is drawn as any cached view is.
    pub fn island(mut self) -> Self {
        self.island = self.view.clone().map(AnyView::from);
        self
    }
}

impl ViewElement<AnyView> {
    /// See [`ViewElement::<Entity<T>>::island`].
    pub fn island(mut self) -> Self {
        self.island = self.view.clone();
        self
    }
}

struct ViewElementState {
    prepaint_range: Range<PrepaintStateIndex>,
    paint_range: Range<PaintIndex>,
    /// The frame the ranges were recorded on, from [`Window::drawn_frames`]. They index the
    /// frame drawn last only when that frame recorded them. A view whose cached ancestor was
    /// replayed whole last frame was not visited then, so its ranges are older and it renders.
    frame: u64,
    /// The frame `paint_range` was recorded on, `None` before the view first paints. A view can
    /// prepaint on a frame that does not paint it, which leaves its paint range older than its
    /// prepaint range, so a replay needs both from the frame drawn last.
    painted: Option<u64>,
    cache_key: ViewElementCacheKey,
    /// The entities the view accessed while it was last drawn, in any phase,
    /// restored when its prepaint is reused so the window stays subscribed.
    accessed_entities: FxHashSet<EntityId>,
    /// What a replay that moves the view has to know about what it painted, `None` unless the
    /// view is movable and painted.
    footprint: Option<Footprint>,
    /// What the view's paint left out whole because it lay outside its clip, which a replay
    /// leaves out too and has to note again for the views around it.
    culled: Vec<Culled>,
    /// How far the glyphs the view's paint drew reach, which a replay notes again for the
    /// views around it.
    shown: Vec<Shown>,
    /// Whether the view was replayed somewhere other than where it last rendered, so its
    /// listeners hold places it no longer stands at.
    moved: bool,
    /// The move prepaint replayed the view with, which its paint replays with too.
    shift: Option<Shift>,
    /// The layout scopes the view's last render requested, kept while it replays so a render
    /// after it lays out from what it left.
    layout_scopes: Vec<ScopeRun>,
    /// How prepaint replayed the view around the dirty islands inside it, which its paint
    /// replays the same way.
    splice: Option<island::Splice>,
}

struct ViewElementCacheKey {
    bounds: Bounds<Pixels>,
    content_mask: ContentMask<Pixels>,
    text_style: TextStyle,
    /// What a rem is inside the view, which a parent can change without moving its bounds.
    rem_size: Pixels,
    opacity: f32,
    /// Where the view sat in its parent's layout before rounding, which moves the edges inside it
    /// without always moving its bounds.
    unrounded: Option<Unrounded>,
}

#[cfg(not(gpui_hot_reload))]
#[inline]
fn render_view<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
    view.render(window, cx).into_any_element()
}

/// Every view and component render passes through this hot-patchable boundary, so the
/// patched code for that render and everything it calls runs on the next frame.
#[cfg(gpui_hot_reload)]
fn render_view<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
    #[inline(never)]
    fn render_view_impl<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
        view.render(window, cx).into_any_element()
    }

    subsecond::HotFn::current(render_view_impl::<V>).call((view, window, cx))
}

impl<V: View> Element for ViewElement<V> {
    type RequestLayoutState = Option<AnyElement>;
    type PrepaintState = Option<AnyElement>;

    fn id(&self) -> Option<ElementId> {
        self.entity_id.map(ElementId::View)
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        #[cfg(debug_assertions)]
        return Some(self.source);

        #[cfg(not(debug_assertions))]
        return None;
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        if let Some(entity_id) = self.entity_id {
            // Stateful path: create a reactive boundary.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            let view = &mut self.view;
            let layout = request_layout_view(
                entity_id,
                self.cached_style.as_ref(),
                window,
                cx,
                &mut |window, cx| render_view(view.take().unwrap(), window, cx),
            );
            self.layout_id = Some(layout.0);
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::RequestLayout,
            );
            layout
        } else {
            // Stateless path: isolate subtree via type name (no entity identity).
            request_layout_component(type_name::<V>(), window, cx, &mut |window, cx| {
                render_view(self.view.take().unwrap(), window, cx)
            })
        }
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        element: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<AnyElement> {
        if let Some(entity_id) = self.entity_id {
            // Stateful path.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            let prepainted = prepaint_view(
                entity_id,
                self.movable,
                self.stale,
                self.island.as_ref(),
                global_id,
                self.layout_id
                    .expect("a view requests its layout before it prepaints"),
                bounds,
                element,
                window,
                cx,
                &mut |window, cx| render_view(self.view.take().unwrap(), window, cx),
            );
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::Prepaint,
            );
            prepainted
        } else {
            // Stateless path: just prepaint the element.
            prepaint_component(type_name::<V>(), element, window, cx)
        }
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        element: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        if let Some(entity_id) = self.entity_id {
            // Stateful path.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            paint_view(
                entity_id,
                self.cached_style.is_some(),
                self.movable,
                self.island.is_some(),
                global_id,
                element,
                window,
                cx,
            );
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::Paint,
            );
        } else {
            // Stateless path: just paint the element.
            paint_component(std::any::type_name::<V>(), element, window, cx);
        }
    }
}

/// A view that renders nothing
pub struct EmptyView;

impl Render for EmptyView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        Empty
    }
}

#[inline(never)]
fn request_layout_view(
    entity_id: EntityId,
    cached_style: Option<&StyleRefinement>,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> (LayoutId, Option<AnyElement>) {
    window.with_rendered_view(entity_id, |window| {
        let caching_disabled = window.is_inspector_picking(cx);
        match cached_style {
            Some(style) if !caching_disabled => {
                let mut root_style = Style::default();
                root_style.refine(style);
                let layout_id = window.request_layout(root_style, None, cx);
                (layout_id, None)
            }
            _ => {
                let mut element = render(window, cx);
                let layout_id = element.request_layout(window, cx);
                (layout_id, Some(element))
            }
        }
    })
}

#[inline(never)]
fn request_layout_component(
    name: &'static str,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> (LayoutId, Option<AnyElement>) {
    window.with_id(ElementId::from(name), |window| {
        let mut element = render(window, cx);
        let layout_id = element.request_layout(window, cx);
        (layout_id, Some(element))
    })
}

#[inline(never)]
fn prepaint_view(
    entity_id: EntityId,
    movable: bool,
    stale: bool,
    island: Option<&AnyView>,
    global_id: Option<&GlobalElementId>,
    layout_id: LayoutId,
    bounds: Bounds<Pixels>,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> Option<AnyElement> {
    window.set_view_id(entity_id);
    window.with_rendered_view(entity_id, |window| {
        if let Some(mut element) = element.take() {
            window.note_notified(entity_id, bounds);
            element.prepaint(window, cx);
            return Some(element);
        }

        window.with_element_state::<ViewElementState, _>(
            global_id.unwrap(),
            |element_state, window| {
                let content_mask = window.content_mask();
                let text_style = window.text_style();
                let rem_size = window.rem_size();
                let opacity = window.element_opacity();
                let unrounded = window.layout_unrounded(layout_id);
                let last_frame = |frame: u64| frame + 1 == window.drawn_frames;

                // Opacity is compared by bits so that a NaN opacity still matches itself and the
                // view keeps using its cache.
                let replay = match element_state {
                    Some(element_state)
                        if element_state.cache_key.text_style == text_style
                            && element_state.cache_key.rem_size == rem_size
                            && element_state.cache_key.opacity.to_bits() == opacity.to_bits()
                            && lands_alike(element_state.cache_key.unrounded, unrounded)
                            && !stale
                            && !window.dirty_views.contains(&entity_id)
                            && !window.refreshing
                            && window.can_replay_a11y()
                            && last_frame(element_state.frame)
                            && element_state.painted.is_some_and(last_frame) =>
                    {
                        let shift = match element_state.cache_key.bounds == bounds {
                            true => (element_state.cache_key.content_mask == content_mask)
                                .then_some(None),
                            false => element_state
                                .footprint
                                .filter(|_| movable)
                                .and_then(|footprint| {
                                    window.view_shift(
                                        element_state.cache_key.bounds,
                                        &element_state.cache_key.content_mask,
                                        bounds,
                                        &element_state.prepaint_range,
                                        &element_state.paint_range,
                                        &footprint,
                                        &element_state.shown,
                                    )
                                })
                                .map(Some),
                        };
                        shift.map(|shift| (element_state, shift))
                    }
                    _ => None,
                };
                // A view holding a dirty island replays around it, or renders where it cannot.
                let replay = replay.and_then(|(element_state, shift)| {
                    match window.holding_views.contains(&entity_id) {
                        false => Some((element_state, shift, None)),
                        true if shift.is_some() || movable => None,
                        true => island::plan(
                            window,
                            entity_id,
                            &element_state.prepaint_range,
                            &element_state.paint_range,
                        )
                        .map(|splice| (element_state, None, Some(splice))),
                    }
                });
                if let Some((mut element_state, shift, splice)) = replay {
                    if let Some(island) = island {
                        island::record_prepaint(window, island, global_id.unwrap(), layout_id);
                    }
                    let prepaint_start = window.prepaint_index();
                    window.note_view_cache(true);
                    let recorded = element_state.prepaint_range.clone();
                    match splice {
                        Some(splice) => {
                            // The islands lay themselves out again from the nodes they had,
                            // so the replay keeps every other node of the view around them.
                            let scopes_start = window.layout_scope_mark();
                            let islands = island::layout_scopes(window, &splice);
                            let pending = window
                                .keep_layout_scopes_around(&element_state.layout_scopes, &islands);
                            let mut reuse = SplicedReuse::default();
                            island::splice_prepaint(window, cx, &recorded, &splice, &mut reuse);
                            window.next_frame.dispatch_tree.finish_reuse(&mut reuse);
                            if reuse.contains_focus() {
                                window.next_frame.focus = window.focus;
                            }
                            window.keep_layout_scopes(&pending);
                            element_state.layout_scopes = window.layout_scopes_since(scopes_start);
                            element_state.splice = Some(splice);
                        }
                        None => {
                            window.reuse_prepaint(recorded.clone(), shift.as_ref());
                            window.keep_layout_scopes(&element_state.layout_scopes);
                            if shift.is_none() && island::on_chain(window, entity_id) {
                                island::carry_prepaint(window, &recorded, &prepaint_start);
                            }
                            element_state.splice = None;
                        }
                    }
                    cx.entities
                        .extend_accessed(element_state.accessed_entities.iter().copied());
                    let prepaint_end = window.prepaint_index();
                    element_state.prepaint_range = prepaint_start..prepaint_end;
                    element_state.frame = window.drawn_frames;
                    element_state.cache_key.unrounded = unrounded;
                    if shift.is_some() {
                        element_state.cache_key.bounds = bounds;
                        element_state.cache_key.content_mask = content_mask;
                        element_state.moved = true;
                    }
                    element_state.shift = shift;
                    if element_state.moved {
                        window.next_frame.moved_views.push((entity_id, bounds));
                    }

                    return (None, element_state);
                }

                // A cached view nested in this one replays what it recorded last frame, which
                // its frame stamp vouches for, so rendering this view leaves the others alone.
                window.note_view_cache(false);
                window.note_notified(entity_id, bounds);
                window.note_repaint(entity_id, bounds);
                if let Some(island) = island {
                    island::record_prepaint(window, island, global_id.unwrap(), layout_id);
                }
                // An island inside a movable view could not be drawn alone where it moved to.
                window.island_blocked += usize::from(movable);
                window
                    .island_path
                    .push((entity_id, global_id.unwrap().clone()));
                let prepaint_start = window.prepaint_index();
                let scopes_start = window.layout_scope_mark();
                let (element, accessed_entities) = cx.detect_accessed_entities(|cx| {
                    let mut element = render(window, cx);
                    // Laid out in place of the view's own node, the subtree rounds every edge
                    // where it would round drawn inline. Its layout then already holds the
                    // node's place, so it is offset only as far as the parent was.
                    let root = element.request_layout(window, cx);
                    window.stand_in(root, layout_id);
                    element.layout_as_root(Size::<AvailableSpace>::from(bounds.size), window, cx);
                    element.prepaint_at(window.element_offset(), window, cx);
                    element
                });
                window.island_path.pop();
                window.island_blocked -= usize::from(movable);

                let prepaint_end = window.prepaint_index();

                (
                    Some(element),
                    ViewElementState {
                        accessed_entities,
                        prepaint_range: prepaint_start..prepaint_end,
                        paint_range: PaintIndex::default()..PaintIndex::default(),
                        frame: window.drawn_frames,
                        painted: None,
                        footprint: None,
                        culled: Vec::new(),
                        shown: Vec::new(),
                        moved: false,
                        shift: None,
                        layout_scopes: window.layout_scopes_since(scopes_start),
                        splice: None,
                        cache_key: ViewElementCacheKey {
                            bounds,
                            content_mask,
                            text_style,
                            rem_size,
                            opacity,
                            unrounded,
                        },
                    },
                )
            },
        )
    })
}

/// Whether a view laid out at `was` before rounding comes out as it did when laid out at `now`.
/// See [`Unrounded::lands_alike`].
fn lands_alike(was: Option<Unrounded>, now: Option<Unrounded>) -> bool {
    match (was, now) {
        (Some(was), Some(now)) => was.lands_alike(&now),
        (None, None) => true,
        _ => false,
    }
}

#[inline(never)]
fn prepaint_component(
    name: &'static str,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) -> Option<AnyElement> {
    window.with_id(ElementId::from(name), |window| {
        element.as_mut().unwrap().prepaint(window, cx);
    });
    Some(element.take().unwrap())
}

#[inline(never)]
fn paint_view(
    entity_id: EntityId,
    cached: bool,
    movable: bool,
    island: bool,
    global_id: Option<&GlobalElementId>,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) {
    window.with_rendered_view(entity_id, |window| {
        let caching_disabled = window.is_inspector_picking(cx);
        if cached && !caching_disabled {
            window.with_element_state::<ViewElementState, _>(
                global_id.unwrap(),
                |element_state, window| {
                    let mut element_state = element_state.unwrap();
                    if island {
                        island::record_paint(window, entity_id);
                    }
                    // What a movable view's clip leaves out stays as dormant paint operations,
                    // so a replay that moves it into view shows it instead of rendering.
                    if movable {
                        window.next_frame.scene.set_keeping_dormant(true);
                    }

                    let paint_start = window.paint_index();
                    let opacity = window.element_opacity();
                    let culled_start = window.next_frame.scene.clipped_away();
                    let shown_start = window.next_frame.scene.shown_count();

                    // Prepaint can only predict the opacity paint applies: an ancestor's
                    // hover or drag-over style depends on this frame's hit test, which
                    // isn't known until prepaint finishes. The key records what was
                    // actually painted, and output replayed under a different opacity is
                    // redrawn on the next frame.
                    let rendered = element.is_some();
                    let splice = element_state.splice.take();
                    let spliced = splice.is_some();
                    if let Some(splice) = splice {
                        // The islands inside note what they leave out as they paint. What the
                        // rest left out stays recorded as it was, since no movable view holds an
                        // island and so none reads it.
                        let recorded = element_state.paint_range.clone();
                        island::splice_paint(window, cx, &recorded, &splice);
                        if element_state.cache_key.opacity.to_bits() != opacity.to_bits() {
                            window.request_animation_frame();
                        }
                    } else if let Some(element) = element {
                        let ((), accessed_entities) =
                            cx.detect_accessed_entities(|cx| match island {
                                true => window.paint_group(|window| element.paint(window, cx)),
                                false => element.paint(window, cx),
                            });
                        element_state.accessed_entities.extend(accessed_entities);
                        element_state.cache_key.opacity = opacity;
                    } else {
                        let shift = element_state.shift.take();
                        // What the view left out stays out, moved along with it, and goes
                        // first so whatever the replay itself leaves out follows it.
                        for culled in &element_state.culled {
                            let culled = match shift {
                                Some(shift) => Culled {
                                    bounds: shift.bounds(culled.bounds),
                                    mask: shift.mask(culled.mask),
                                    ..*culled
                                },
                                None => *culled,
                            };
                            window.next_frame.scene.note_clipped_away(culled);
                        }
                        for shown in &element_state.shown {
                            let shown = match shift {
                                Some(shift) => shown.moved(&shift),
                                None => *shown,
                            };
                            window.next_frame.scene.note_shown(shown);
                        }
                        let kept = element_state.culled.len();
                        let recorded = element_state.paint_range.clone();
                        window.reuse_paint(recorded.clone(), shift.as_ref());
                        if shift.is_none() && island::on_chain(window, entity_id) {
                            island::carry_paint(window, &recorded, &paint_start);
                        }
                        if let Some(shift) = shift {
                            let outer = window.primitive_mask();
                            element_state.footprint = element_state.footprint.map(|footprint| {
                                let mut footprint = footprint.moved(shift.device);
                                for culled in
                                    window.next_frame.scene.culled_since(culled_start + kept)
                                {
                                    footprint.cull(culled, outer);
                                }
                                footprint
                            });
                        }
                        if element_state.cache_key.opacity.to_bits() != opacity.to_bits() {
                            window.request_animation_frame();
                        }
                    }

                    let paint_end = window.paint_index();
                    if !spliced {
                        let culled = window.next_frame.scene.culled_since(culled_start);
                        let shown = window.next_frame.scene.shown_since(shown_start);
                        if movable && rendered {
                            element_state.footprint = Some(window.next_frame.scene.footprint(
                                paint_start.scene_index..paint_end.scene_index,
                                culled,
                                window.primitive_mask(),
                                window.device_viewport(),
                            ));
                        }
                        element_state.culled.clear();
                        element_state.culled.extend_from_slice(culled);
                        element_state.shown.clear();
                        element_state.shown.extend_from_slice(shown);
                    }
                    element_state.paint_range = paint_start..paint_end;
                    element_state.painted = Some(window.drawn_frames);
                    if movable {
                        window.next_frame.scene.set_keeping_dormant(false);
                    }

                    ((), element_state)
                },
            )
        } else {
            element.as_mut().unwrap().paint(window, cx);
        }
    });
}

#[inline(never)]
fn paint_component(
    name: &'static str,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) {
    window.with_id(ElementId::from(name), |window| {
        element.as_mut().unwrap().paint(window, cx);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AnyWindowHandle, AppContext as _, Hsla, InspectorElementId, InteractiveElement as _,
        ParentElement as _, SharedString, StatefulInteractiveElement as _, Styled as _,
        TestAppContext, WindowHandle, blue, div, green, px, red, relative, rems, size,
        util::FluentBuilder as _,
    };
    use std::{cell::Cell, rc::Rc};

    /// A box of one colour that counts how often it renders.
    struct Leaf {
        color: Hsla,
        /// Draws a second box, which moves everything recorded after this view.
        extra: bool,
        renders: Rc<Cell<usize>>,
    }

    impl Render for Leaf {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            div()
                .size_full()
                .bg(self.color)
                .child(div().w(rems(1.)).h(px(2.)).bg(red()))
                .when(self.extra, |this| this.child(div().size(px(5.)).bg(red())))
        }
    }

    /// Lays its child out and prepaints it under `rem_size`, and paints it only while not
    /// `hidden`, as an element that measures what it may not show does.
    struct Veil {
        child: AnyElement,
        hidden: bool,
        rem_size: Option<Pixels>,
    }

    impl Element for Veil {
        type RequestLayoutState = ();
        type PrepaintState = ();

        fn id(&self) -> Option<ElementId> {
            None
        }

        fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
            None
        }

        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            cx: &mut App,
        ) -> (LayoutId, ()) {
            let child = &mut self.child;
            let layout_id =
                window.with_rem_size(self.rem_size, |window| child.request_layout(window, cx));
            (layout_id, ())
        }

        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            let child = &mut self.child;
            window.with_rem_size(self.rem_size, |window| child.prepaint(window, cx));
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            if self.hidden {
                return;
            }
            let child = &mut self.child;
            window.with_rem_size(self.rem_size, |window| child.paint(window, cx));
        }
    }

    fn leaf(color: Hsla, cx: &mut App) -> Entity<Leaf> {
        cx.new(|_| Leaf {
            color,
            extra: false,
            renders: Rc::default(),
        })
    }

    fn cached_box(width: f32) -> StyleRefinement {
        StyleRefinement::default().w(px(width)).h(px(50.))
    }

    /// A cached view holding two cached leaves, as a screen holds its cards.
    struct Pane {
        leaves: [Entity<Leaf>; 2],
        renders: usize,
    }

    impl Render for Pane {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            div().size_full().flex().children(
                self.leaves
                    .iter()
                    .map(|leaf| leaf.clone().cached(cached_box(50.))),
            )
        }
    }

    /// The window root: a cached sibling drawn before the pane, and the pane under an opacity.
    struct Shell {
        before: Entity<Leaf>,
        pane: Entity<Pane>,
        opacity: f32,
        /// Prepaints the pane without painting it.
        hidden: bool,
        rem_size: Option<Pixels>,
    }

    impl Render for Shell {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let pane = div()
                .opacity(self.opacity)
                .child(self.pane.clone().cached(cached_box(100.)));
            div()
                .size_full()
                .flex()
                .child(self.before.clone().cached(cached_box(50.)))
                .child(Veil {
                    child: pane.into_any_element(),
                    hidden: self.hidden,
                    rem_size: self.rem_size,
                })
        }
    }

    struct Drawn {
        window: WindowHandle<Shell>,
        shell: Entity<Shell>,
        leaves: [Entity<Leaf>; 2],
    }

    impl Drawn {
        fn open(cx: &mut TestAppContext) -> Self {
            let window = cx.open_window(size(px(200.), px(50.)), |_, cx| {
                let leaves = [leaf(blue(), cx), leaf(green(), cx)];
                Shell {
                    before: leaf(red(), cx),
                    pane: cx.new(|_| Pane { leaves, renders: 0 }),
                    opacity: 1.,
                    hidden: false,
                    rem_size: None,
                }
            });
            let shell = window.root(cx).expect("the window has a root");
            let leaves = shell.read_with(cx, |shell, cx| shell.pane.read(cx).leaves.clone());
            Self {
                window,
                shell,
                leaves,
            }
        }

        /// Where every quad of the frame drawn last lands, and in what colour. The test
        /// platform draws a window as soon as a notify dirties it, as the real one does on its
        /// next frame, so the frames a test makes are the ones its notifies ask for.
        fn shown(&self, cx: &mut TestAppContext) -> Vec<String> {
            cx.update_window(self.window.into(), |_, window, _| {
                window
                    .rendered_frame
                    .scene
                    .quads
                    .iter()
                    .map(|quad| format!("{:?} {:?}", quad.bounds, quad.background))
                    .collect()
            })
            .expect("the window is open")
        }

        /// What the window shows once every view renders, which any frame has to match.
        fn refreshed(&self, cx: &mut TestAppContext) -> Vec<String> {
            cx.update_window(self.window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            })
            .expect("the window is open");
            self.shown(cx)
        }

        fn renders(&self, cx: &mut TestAppContext) -> [usize; 2] {
            self.leaves
                .each_ref()
                .map(|leaf| leaf.read_with(cx, |leaf, _| leaf.renders.get()))
        }
    }

    #[crate::test]
    fn a_rendered_cached_view_replays_the_cached_views_in_it(cx: &mut TestAppContext) {
        let drawn = Drawn::open(cx);
        for _ in 0..3 {
            let before = drawn.renders(cx);
            drawn.leaves[0].update(cx, |_, cx| cx.notify());
            assert_eq!(
                drawn.renders(cx),
                [before[0] + 1, before[1]],
                "only the leaf that notified renders, though the pane around both does"
            );
            assert_eq!(drawn.shown(cx), drawn.refreshed(cx));
        }
    }

    #[crate::test]
    fn a_cached_view_not_visited_last_frame_renders(cx: &mut TestAppContext) {
        let drawn = Drawn::open(cx);

        // The pane replays whole behind a sibling that now records more, so what the leaves
        // recorded two frames ago no longer lines up with the frame drawn last.
        let before = drawn.shell.read_with(cx, |shell, _| shell.before.clone());
        before.update(cx, |leaf, cx| {
            leaf.extra = true;
            cx.notify();
        });
        let replayed = drawn.renders(cx);

        drawn.leaves[0].update(cx, |_, cx| cx.notify());
        assert_eq!(drawn.renders(cx), [replayed[0] + 1, replayed[1] + 1]);
        assert_eq!(drawn.shown(cx), drawn.refreshed(cx));
    }

    #[crate::test]
    fn a_cached_view_replayed_under_a_new_opacity_renders_on_the_next_frame(
        cx: &mut TestAppContext,
    ) {
        let drawn = Drawn::open(cx);
        let pane = drawn.shell.read_with(cx, |shell, _| shell.pane.clone());
        let pane_renders = |cx: &mut TestAppContext| pane.read_with(cx, |pane, _| pane.renders);
        let before = pane_renders(cx);

        drawn.shell.update(cx, |shell, cx| {
            shell.opacity = 0.5;
            cx.notify();
        });
        // The pane replays on the frame the shell renders in, and asks for the next one.
        cx.run_until_parked();
        cx.update_window(drawn.window.into(), |_, window, cx| {
            if window.invalidator.is_dirty() {
                window.draw(cx).clear(cx);
            }
        })
        .expect("the window is open");
        assert_eq!(
            pane_renders(cx),
            before + 1,
            "the pane renders under the new opacity"
        );
        assert_eq!(drawn.shown(cx), drawn.refreshed(cx));
    }

    #[crate::test]
    fn a_cached_view_prepainted_without_painting_renders_when_shown_again(cx: &mut TestAppContext) {
        let drawn = Drawn::open(cx);
        let veil = |hidden: bool, cx: &mut TestAppContext| {
            drawn.shell.update(cx, |shell, cx| {
                shell.hidden = hidden;
                cx.notify();
            });
        };
        // The pane prepaints on the hidden frame, so its prepaint range is new, but its paint
        // range is still the one the frame before recorded.
        veil(true, cx);
        veil(false, cx);
        assert_eq!(drawn.shown(cx), drawn.refreshed(cx));
    }

    #[crate::test]
    fn a_cached_view_under_a_new_rem_size_renders(cx: &mut TestAppContext) {
        let drawn = Drawn::open(cx);
        let shown = drawn.shown(cx);
        drawn.shell.update(cx, |shell, cx| {
            shell.rem_size = Some(px(32.));
            cx.notify();
        });
        let resized = drawn.shown(cx);
        assert_ne!(resized, shown, "a rem wide box inside the pane grows");
        assert_eq!(resized, drawn.refreshed(cx));
    }

    /// Four quads on a four-track grid, whose fractional track edges round differently by
    /// where the grid starts, and a bar standing out 4 px to the left of it, whose edges round
    /// on the other side of zero. Off the grid it keeps every edge where layout put it, shifted
    /// as one by what the nearest box spanning whole pixels around it needs.
    struct Tracks {
        off_grid: bool,
        renders: usize,
    }

    impl Render for Tracks {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            div()
                .size_full()
                .when(self.off_grid, |this| this.pixel_snap(false))
                .grid()
                .grid_cols(4)
                .gap(px(10.))
                .children([red(), green(), blue(), red()].map(|color| div().h_full().bg(color)))
                .child(
                    div()
                        .absolute()
                        .left(px(-4.))
                        .w(px(2.))
                        .h_full()
                        .bg(green()),
                )
        }
    }

    /// A 301 px column holding the tracks inline or cached, `lead` of the window's width from
    /// its left edge, or centred while there is none. Tracks off the grid get a column 300.5 px
    /// wide, which spans no whole number of pixels.
    struct Column {
        tracks: Entity<Tracks>,
        cached: bool,
        lead: Option<f32>,
        off_grid: bool,
    }

    impl Render for Column {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let tracks = match self.cached {
                true => self
                    .tracks
                    .clone()
                    .cached(StyleRefinement::default().size_full())
                    .into_any_element(),
                false => self.tracks.clone().into_any_element(),
            };
            div()
                .size_full()
                .flex()
                .when_none(&self.lead, |this| this.justify_center())
                .when_some(self.lead, |this, lead| {
                    this.child(div().flex_none().w(relative(lead)))
                })
                .child(
                    div()
                        .flex_none()
                        .map(|this| match self.off_grid {
                            true => this.w(relative(0.3005)),
                            false => this.w(px(301.)),
                        })
                        .h(px(20.))
                        .child(tracks),
                )
        }
    }

    /// A window at scale 1 showing a [`Column`].
    fn column(
        cached: bool,
        lead: Option<f32>,
        off_grid: bool,
        cx: &mut TestAppContext,
    ) -> WindowHandle<Column> {
        let window = cx.open_window(size(px(1000.), px(20.)), |_, cx| Column {
            tracks: cx.new(|_| Tracks {
                off_grid,
                renders: 0,
            }),
            cached,
            lead,
            off_grid,
        });
        cx.simulate_window_scale_factor_change(window.into(), 1.);
        window
    }

    /// Where every quad of a frame drawn now lands, and in what colour.
    fn painted(window: AnyWindowHandle, cx: &mut TestAppContext) -> Vec<String> {
        cx.update_window(window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window
                .rendered_frame
                .scene
                .quads
                .iter()
                .map(|quad| format!("{:?} {:?}", quad.bounds, quad.background))
                .collect()
        })
        .expect("the window is open")
    }

    #[crate::test]
    fn a_cached_view_renders_again_from_the_layout_it_kept_while_replaying(
        cx: &mut TestAppContext,
    ) {
        let window = cx.open_window(size(px(200.), px(200.)), |_, cx| Slot {
            content: leaf(blue(), cx),
            cached: true,
            lead: None,
            width: px(100.),
            off_grid: false,
        });
        let root = window.root(cx).expect("the window has a root");
        let content = root.read_with(cx, |slot, _| slot.content.clone());
        let renders = content.read_with(cx, |leaf, _| leaf.renders.clone());
        let fresh = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, _| window.fresh_layout_nodes())
                .expect("the window is open")
        };

        painted(window.into(), cx);
        for _ in 0..2 {
            root.update(cx, |_, cx| cx.notify());
            painted(window.into(), cx);
        }
        assert_eq!(renders.get(), 1, "the leaf replays while its slot renders");
        let before = fresh(cx);
        content.update(cx, |_, cx| cx.notify());
        painted(window.into(), cx);
        assert_eq!(renders.get(), 2, "the leaf renders once notified");
        assert_eq!(
            fresh(cx),
            before,
            "the leaf finds every layout node it had before it replayed"
        );
    }

    #[crate::test]
    fn a_cached_view_rounds_its_edges_where_it_would_inline(cx: &mut TestAppContext) {
        for off_grid in [false, true] {
            let inline = column(false, None, off_grid, cx);
            let cached = column(true, None, off_grid, cx);
            for scale_factor in [1., 1.25, 2.] {
                for window in [inline, cached] {
                    cx.simulate_window_scale_factor_change(window.into(), scale_factor);
                }
                assert_eq!(
                    painted(cached.into(), cx),
                    painted(inline.into(), cx),
                    "a column centred off the grid at scale {scale_factor}, tracks off the grid: \
                     {off_grid}"
                );
            }
        }
    }

    #[crate::test]
    fn a_cached_view_moved_less_than_a_pixel_renders(cx: &mut TestAppContext) {
        let window = column(true, Some(0.0001), false, cx);
        let root = window.root(cx).expect("the window has a root");
        let tracks = root.read_with(cx, |column, _| column.tracks.clone());
        let renders = |cx: &mut TestAppContext| tracks.read_with(cx, |tracks, _| tracks.renders);
        painted(window.into(), cx);
        let before = renders(cx);

        // From 0.1 to 0.35 px the column keeps its rounded bounds, while the last track's
        // start, 233.25 px into it, crosses a half pixel.
        root.update(cx, |column, cx| {
            column.lead = Some(0.00035);
            cx.notify();
        });
        let shown = painted(window.into(), cx);
        assert_eq!(renders(cx), before + 1);

        let inline = column(false, Some(0.00035), false, cx);
        assert_eq!(shown, painted(inline.into(), cx));
    }

    /// A cached leaf that keeps its place in the window while its place in the layout follows
    /// the scroll, as a table head stuck to the top of a scrolled page does.
    struct Stuck {
        leaf: Entity<Leaf>,
        scroll: crate::ScrollHandle,
        top: f32,
    }

    impl Render for Stuck {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .id("page")
                .size_full()
                .overflow_y_scroll()
                .track_scroll(&self.scroll)
                .child(
                    div().relative().w_full().h(px(1000.)).child(
                        div()
                            .absolute()
                            .top(px(self.top))
                            .left_0()
                            .w(px(100.))
                            .h(px(20.))
                            .child(
                                self.leaf
                                    .clone()
                                    .cached(StyleRefinement::default().size_full()),
                            ),
                    ),
                )
        }
    }

    #[crate::test]
    fn a_cached_view_laid_out_whole_pixels_away_in_the_same_place_replays(cx: &mut TestAppContext) {
        let window = cx.open_window(size(px(200.), px(200.)), |_, cx| Stuck {
            leaf: leaf(blue(), cx),
            scroll: crate::ScrollHandle::new(),
            top: 0.,
        });
        let root = window.root(cx).expect("the window has a root");
        let renders = root.read_with(cx, |stuck, cx| stuck.leaf.read(cx).renders.clone());
        let stick = |at: f32, cx: &mut TestAppContext| {
            root.update(cx, |stuck, cx| {
                stuck.scroll.set_offset(crate::point(px(0.), px(-at)));
                stuck.top = at;
                cx.notify();
            });
            painted(window.into(), cx)
        };
        let refreshed = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            })
            .expect("the window is open");
            painted(window.into(), cx)
        };

        stick(0., cx);
        for at in [7., 30., 31.] {
            let before = renders.get();
            let shown = stick(at, cx);
            assert_eq!(renders.get(), before, "the leaf replays at {at}");
            assert_eq!(shown, refreshed(cx), "the leaf shows as rendered at {at}");
        }
        // Half a pixel on, the layout snaps the leaf back onto the grid, whatever it does.
        let shown = stick(31.5, cx);
        assert_eq!(
            shown,
            refreshed(cx),
            "the leaf shows as rendered half a pixel on"
        );
    }

    /// Two rows in a uniform list, which lays one row out as a root while it requests its layout.
    struct Rows;

    impl Render for Rows {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().child(
                crate::uniform_list("rows", 2, |range, _, _| {
                    range
                        .map(|_| div().w_full().h(px(5.)).bg(red()))
                        .collect::<Vec<_>>()
                })
                .size_full(),
            )
        }
    }

    /// A box `width` wide and 20 px tall holding `content` inline or cached, behind a spacer
    /// `lead` wide, or centred while there is none. Off the grid the box is 30.05 percent of the
    /// window wide and keeps its fractional edges.
    struct Slot<V: 'static> {
        content: Entity<V>,
        cached: bool,
        lead: Option<Pixels>,
        width: Pixels,
        off_grid: bool,
    }

    impl<V: Render> Render for Slot<V> {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let content = match self.cached {
                true => self
                    .content
                    .clone()
                    .cached(StyleRefinement::default().size_full())
                    .into_any_element(),
                false => self.content.clone().into_any_element(),
            };
            div()
                .size_full()
                .flex()
                .when_none(&self.lead, |this| this.justify_center())
                .when_some(self.lead, |this, lead| {
                    this.child(div().flex_none().w(lead))
                })
                .child(
                    div()
                        .flex_none()
                        .when(self.off_grid, |this| {
                            this.pixel_snap(false).w(relative(0.3005))
                        })
                        .when(!self.off_grid, |this| this.w(self.width))
                        .h(px(20.))
                        .child(content),
                )
        }
    }

    /// A view that fills its box with one quad.
    struct Fill;

    impl Render for Fill {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().bg(red())
        }
    }

    /// A view whose root element is another view, cached or inline.
    struct Wrapper {
        inner: Entity<Tracks>,
        cached: bool,
    }

    impl Render for Wrapper {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            match self.cached {
                true => self
                    .inner
                    .clone()
                    .cached(StyleRefinement::default().size_full())
                    .into_any_element(),
                false => self.inner.clone().into_any_element(),
            }
        }
    }

    #[crate::test]
    fn a_cached_view_holding_a_uniform_list_paints_where_it_would_inline(cx: &mut TestAppContext) {
        let open = |cached: bool, cx: &mut TestAppContext| {
            let window = cx.open_window(size(px(1000.), px(20.)), |_, cx| Slot {
                content: cx.new(|_| Rows),
                cached,
                lead: Some(px(250.)),
                width: px(300.),
                off_grid: false,
            });
            cx.simulate_window_scale_factor_change(window.into(), 1.);
            window
        };
        let inline = open(false, cx);
        let cached = open(true, cx);
        assert_eq!(painted(cached.into(), cx), painted(inline.into(), cx));
    }

    #[crate::test]
    fn a_cached_view_at_scale_1_1_is_as_wide_as_inline(cx: &mut TestAppContext) {
        let open = |cached: bool, cx: &mut TestAppContext| {
            let window = cx.open_window(size(px(800.), px(20.)), |_, cx| Slot {
                content: cx.new(|_| Fill),
                cached,
                lead: None,
                width: px(525.),
                off_grid: false,
            });
            cx.simulate_window_scale_factor_change(window.into(), 1.1);
            window
        };
        let inline = open(false, cx);
        let cached = open(true, cx);
        let mut differing = Vec::new();
        for width in 100..700 {
            for window in [inline, cached] {
                window
                    .update(cx, |slot, _, cx| {
                        slot.width = px(width as f32);
                        cx.notify();
                    })
                    .unwrap();
            }
            let (cached, inline) = (painted(cached.into(), cx), painted(inline.into(), cx));
            if cached != inline {
                differing.push((width, cached, inline));
            }
        }
        assert!(
            differing.is_empty(),
            "{} of 600 widths differ, first: {:?}",
            differing.len(),
            differing.first()
        );
    }

    #[crate::test]
    fn a_cached_view_inside_a_cached_view_keeps_its_shift_off_the_grid(cx: &mut TestAppContext) {
        let open = |outer: bool, inner: bool, cx: &mut TestAppContext| {
            let window = cx.open_window(size(px(1000.), px(20.)), |_, cx| {
                let tracks = cx.new(|_| Tracks {
                    off_grid: false,
                    renders: 0,
                });
                Slot {
                    content: cx.new(|_| Wrapper {
                        inner: tracks,
                        cached: inner,
                    }),
                    cached: outer,
                    lead: Some(px(100.25)),
                    width: px(300.),
                    off_grid: true,
                }
            });
            cx.simulate_window_scale_factor_change(window.into(), 1.);
            window
        };
        let inline = painted(open(false, false, cx).into(), cx);
        assert_eq!(
            painted(open(true, false, cx).into(), cx),
            inline,
            "outer cached"
        );
        assert_eq!(
            painted(open(false, true, cx).into(), cx),
            inline,
            "inner cached"
        );
        assert_eq!(
            painted(open(true, true, cx).into(), cx),
            inline,
            "both cached"
        );
    }

    /// A row of a scrolled list: a box with a hitbox, a stripe along its top, which the list's
    /// clip cuts away whole while part of the box still shows, and a bar clipped by a box of
    /// its own, whose mask moves with the row. A row clipped `across` also holds a cell that
    /// clips only its width, as truncated text does, with a hitbox, a bar it cuts short and a
    /// bar it leaves out whole, so its mask takes the list's clip along y.
    struct Row {
        color: Hsla,
        across: bool,
        renders: usize,
    }

    impl Render for Row {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            div()
                .id("row")
                .size_full()
                .bg(self.color)
                .on_mouse_down(crate::MouseButton::Left, |_, _, _| {})
                .child(div().w(px(10.)).h(px(2.)).bg(red()))
                .child(
                    div()
                        .id("clip")
                        .mt(px(6.))
                        .w(px(40.))
                        .h(px(10.))
                        .overflow_hidden()
                        .on_mouse_down(crate::MouseButton::Left, |_, _, _| {})
                        .child(div().w(px(60.)).h(px(4.)).bg(blue())),
                )
                .when(self.across, |this| {
                    this.child(
                        div()
                            .id("across")
                            .ml(px(50.))
                            .w(px(40.))
                            .h(px(10.))
                            .flex()
                            .overflow_x_hidden()
                            .on_mouse_down(crate::MouseButton::Left, |_, _, _| {})
                            .child(div().flex_none().w(px(60.)).h(px(4.)).bg(green()))
                            .child(div().flex_none().w(px(20.)).h(px(4.)).bg(red())),
                    )
                })
        }
    }

    /// Six 30 px movable rows in a list 100 px tall, 20 px below the window's top, scrolled by
    /// its handle. A `wrapped` row is 150 px wide, in a box as wide as the list that clips to
    /// it, as a virtual list lays out a row of cards. The mask around such a row moves with it
    /// while the list's clip leaves the box whole, and the list's clip cuts it at its edges.
    struct List {
        rows: Vec<Entity<Row>>,
        scroll: crate::ScrollHandle,
        wrapped: bool,
    }

    impl Render for List {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().pt(px(20.)).child(
                div()
                    .id("list")
                    .h(px(100.))
                    .w_full()
                    .flex()
                    .flex_col()
                    .overflow_y_scroll()
                    .track_scroll(&self.scroll)
                    .children(self.rows.iter().map(|row| {
                        match self.wrapped {
                            true => div()
                                .flex_none()
                                .w_full()
                                .h(px(30.))
                                .overflow_hidden()
                                .child(
                                    row.clone()
                                        .cached(StyleRefinement::default().w(px(150.)).h_full())
                                        .movable(),
                                )
                                .into_any_element(),
                            false => row
                                .clone()
                                .cached(StyleRefinement::default().w_full().h(px(30.)).flex_none())
                                .movable()
                                .into_any_element(),
                        }
                    })),
            )
        }
    }

    #[crate::test]
    fn a_movable_cached_view_replays_what_its_clip_left_out_as_it_comes_into_view(
        cx: &mut TestAppContext,
    ) {
        let window = cx.open_window(size(px(200.), px(200.)), |_, cx| List {
            rows: [red(), green(), blue(), red(), green(), blue()]
                .into_iter()
                .map(|color| {
                    cx.new(|_| Row {
                        color,
                        across: true,
                        renders: 0,
                    })
                })
                .collect(),
            scroll: crate::ScrollHandle::new(),
            wrapped: false,
        });
        let list = window.root(cx).expect("the window has a root");
        let rows = list.read_with(cx, |list, _| list.rows.clone());
        let renders = |cx: &mut TestAppContext| -> Vec<usize> {
            rows.iter()
                .map(|row| row.read_with(cx, |row, _| row.renders))
                .collect()
        };
        let scroll = |offset: f32, cx: &mut TestAppContext| {
            list.update(cx, |list, cx| {
                list.scroll.set_offset(crate::point(px(0.), px(offset)));
                cx.notify();
            });
        };
        // Every quad of the frame drawn last, with its mask.
        let drawn = |cx: &mut TestAppContext| -> Vec<String> {
            cx.update_window(window.into(), |_, window, _| {
                window
                    .rendered_frame
                    .scene
                    .quads
                    .iter()
                    .map(|quad| format!("{:?} {:?}", quad.bounds, quad.content_mask))
                    .collect()
            })
            .expect("the window is open")
        };
        let refreshed = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            })
            .expect("the window is open");
            drawn(cx)
        };

        // The first row stands 3 px above the clip, which cuts its stripe away whole. It comes
        // back into view by replaying the stripe it left out, as a render would draw it.
        scroll(-3., cx);
        let left_out = renders(cx);
        refreshed(cx);
        let before = renders(cx);
        assert!(before[0] > left_out[0], "the refresh renders every row");
        scroll(0., cx);
        assert_eq!(renders(cx)[0], before[0], "the first row replays into view");
        let moved = drawn(cx);
        assert_eq!(moved, refreshed(cx));
    }

    #[crate::test]
    fn a_movable_cached_view_replays_moved_as_it_would_render(cx: &mut TestAppContext) {
        scroll_a_list(false, false, cx);
    }

    #[crate::test]
    fn a_movable_cached_view_replays_moved_with_the_clip_around_it(cx: &mut TestAppContext) {
        scroll_a_list(true, false, cx);
    }

    #[crate::test]
    fn a_movable_cached_view_replays_moved_with_a_clip_across_it(cx: &mut TestAppContext) {
        scroll_a_list(false, true, cx);
    }

    /// Scrolls a [`List`] of rows clipped `across` or not through pairs of moves and checks
    /// every frame against a render.
    fn scroll_a_list(wrapped: bool, across: bool, cx: &mut TestAppContext) {
        let window = cx.open_window(size(px(200.), px(200.)), |_, cx| List {
            rows: [red(), green(), blue(), red(), green(), blue()]
                .into_iter()
                .map(|color| {
                    cx.new(|_| Row {
                        color,
                        across,
                        renders: 0,
                    })
                })
                .collect(),
            scroll: crate::ScrollHandle::new(),
            wrapped,
        });
        let list = window.root(cx).expect("the window has a root");
        let rows = list.read_with(cx, |list, _| list.rows.clone());
        let renders = |cx: &mut TestAppContext| -> Vec<usize> {
            rows.iter()
                .map(|row| row.read_with(cx, |row, _| row.renders))
                .collect()
        };
        let scroll = |offset: f32, cx: &mut TestAppContext| {
            list.update(cx, |list, cx| {
                list.scroll.set_offset(crate::point(px(0.), px(offset)));
                cx.notify();
            });
        };
        // Every quad and hitbox of the frame drawn last, in the order they were recorded.
        let drawn = |cx: &mut TestAppContext| -> Vec<String> {
            cx.update_window(window.into(), |_, window, _| {
                let frame = &window.rendered_frame;
                frame
                    .scene
                    .quads
                    .iter()
                    .map(|quad| {
                        format!(
                            "{:?} {:?} {:?}",
                            quad.bounds, quad.content_mask, quad.background
                        )
                    })
                    .chain(
                        frame
                            .hitboxes
                            .iter()
                            .map(|hitbox| format!("{:?} {:?}", hitbox.bounds, hitbox.content_mask)),
                    )
                    .collect()
            })
            .expect("the window is open")
        };
        let refreshed = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            })
            .expect("the window is open");
            drawn(cx)
        };

        // Each pair of moves replays twice in a row before a render to compare with, and the
        // row named with it stays inside the clip from where the last pair left it through
        // both, or moves further out past the clip that cut its stripe away. A row standing
        // out above the clip cut its stripe away, and has to render to show it again.
        for (first, second, inside) in [
            (-7., -15., 1),
            (-40., -3., 2),
            (0., -11., 1),
            (-50., -30., 2),
            (-33., -36., 1),
        ] {
            let before = renders(cx);
            scroll(first, cx);
            scroll(second, cx);
            assert_eq!(
                renders(cx)[inside],
                before[inside],
                "row {inside} replays through moves {first} and {second}"
            );
            let moved = drawn(cx);
            assert_eq!(moved, refreshed(cx), "moves {first} and {second}");
        }
    }

    /// A row that lights up under the pointer, with a dot in it that lights up too.
    struct HoverRow {
        renders: usize,
    }

    impl Render for HoverRow {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            div()
                .id("row")
                .size_full()
                .bg(red())
                .hover(|style| style.bg(green()))
                .child(
                    div()
                        .id("dot")
                        .ml(px(100.))
                        .mt(px(10.))
                        .w(px(20.))
                        .h(px(10.))
                        .bg(blue())
                        .hover(|style| style.bg(red())),
                )
        }
    }

    /// Six 30 px movable [`HoverRow`]s in a list 100 px tall, 20 px below the window's top.
    struct HoverList {
        rows: Vec<Entity<HoverRow>>,
        scroll: crate::ScrollHandle,
    }

    impl Render for HoverList {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().pt(px(20.)).child(
                div()
                    .id("list")
                    .h(px(100.))
                    .w_full()
                    .flex()
                    .flex_col()
                    .overflow_y_scroll()
                    .track_scroll(&self.scroll)
                    .children(self.rows.iter().map(|row| {
                        row.clone()
                            .cached(StyleRefinement::default().w_full().h(px(30.)).flex_none())
                            .movable()
                    })),
            )
        }
    }

    #[crate::test]
    fn a_movable_cached_view_replays_while_the_pointer_stays_over_the_same_hitboxes(
        cx: &mut TestAppContext,
    ) {
        let window = cx.open_window(size(px(200.), px(200.)), |_, cx| HoverList {
            rows: (0..6)
                .map(|_| cx.new(|_| HoverRow { renders: 0 }))
                .collect(),
            scroll: crate::ScrollHandle::new(),
        });
        let list = window.root(cx).expect("the window has a root");
        let rows = list.read_with(cx, |list, _| list.rows.clone());
        let renders = |cx: &mut TestAppContext| -> Vec<usize> {
            rows.iter()
                .map(|row| row.read_with(cx, |row, _| row.renders))
                .collect()
        };
        let drawn = |cx: &mut TestAppContext| -> Vec<String> {
            cx.update_window(window.into(), |_, window, _| {
                let frame = &window.rendered_frame;
                frame
                    .scene
                    .quads
                    .iter()
                    .map(|quad| format!("{:?} {:?}", quad.bounds, quad.background))
                    .chain(
                        frame
                            .hitboxes
                            .iter()
                            .map(|hitbox| format!("{:?} {:?}", hitbox.bounds, hitbox.content_mask)),
                    )
                    .collect()
            })
            .expect("the window is open")
        };
        let refreshed = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            })
            .expect("the window is open");
            drawn(cx)
        };
        let point_at = |x: f32, y: f32, cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| {
                window.simulate_mouse_move(crate::point(px(x), px(y)), cx);
            })
            .expect("the window is open");
            refreshed(cx);
        };
        let scroll = |offset: f32, cx: &mut TestAppContext| {
            list.update(cx, |list, cx| {
                list.scroll.set_offset(crate::point(px(0.), px(offset)));
                cx.notify();
            });
            cx.run_until_parked();
        };

        // The pointer rests on the first row, clear of its dot, and the row lights up.
        point_at(20., 40., cx);
        let before = renders(cx);
        scroll(-3., cx);
        scroll(-6., cx);
        assert_eq!(
            renders(cx)[0],
            before[0],
            "the row under the pointer replays"
        );
        let moved = drawn(cx);
        assert_eq!(
            moved,
            refreshed(cx),
            "the replayed row still shows the hover"
        );

        // Moved on until the pointer reaches the second row, both render.
        let before = renders(cx);
        scroll(-12., cx);
        let after = renders(cx);
        assert!(after[0] > before[0], "the row the pointer left renders");
        assert!(after[1] > before[1], "the row the pointer reached renders");
        let moved = drawn(cx);
        assert_eq!(moved, refreshed(cx), "the hover moved to the second row");

        // On the first row's dot, the row replays while the dot stays under the pointer and
        // renders once it slides off.
        scroll(0., cx);
        point_at(110., 35., cx);
        let before = renders(cx);
        scroll(-2., cx);
        scroll(-4., cx);
        assert_eq!(
            renders(cx)[0],
            before[0],
            "the row replays while its dot stays hovered"
        );
        let moved = drawn(cx);
        assert_eq!(moved, refreshed(cx), "the dot still shows the hover");
        let before = renders(cx);
        scroll(-6., cx);
        assert!(
            renders(cx)[0] > before[0],
            "the row renders once its dot slides off"
        );
        let moved = drawn(cx);
        assert_eq!(moved, refreshed(cx), "the dot lost the hover");
    }

    /// Eight movable [`Row`]s `height` tall in a list that runs from 20 px below the window's
    /// top to its bottom edge, under a frosted bar along that edge, which draws the frame on
    /// past it.
    struct EdgeList {
        rows: Vec<Entity<Row>>,
        scroll: crate::ScrollHandle,
        height: f32,
    }

    impl Render for EdgeList {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .relative()
                .child(
                    div()
                        .id("list")
                        .absolute()
                        .top(px(20.))
                        .left_0()
                        .right_0()
                        .bottom_0()
                        .flex()
                        .flex_col()
                        .overflow_y_scroll()
                        .track_scroll(&self.scroll)
                        .children(self.rows.iter().map(|row| {
                            row.clone()
                                .cached(
                                    StyleRefinement::default()
                                        .w_full()
                                        .h(px(self.height))
                                        .flex_none(),
                                )
                                .movable()
                        })),
                )
                .child(
                    div()
                        .absolute()
                        .left_0()
                        .right_0()
                        .bottom_0()
                        .h(px(20.))
                        .backdrop_blur(px(12.)),
                )
        }
    }

    #[crate::test]
    fn a_movable_cached_view_replays_moved_across_the_edge_of_the_overscan(
        cx: &mut TestAppContext,
    ) {
        scroll_past_the_edge(30., true, cx);
    }

    #[crate::test]
    fn a_movable_cached_view_as_tall_as_the_overscan_renders_at_the_edge(cx: &mut TestAppContext) {
        scroll_past_the_edge(70., false, cx);
    }

    /// Scrolls an [`EdgeList`] so the row standing on the bottom edge moves off it and back,
    /// checking every frame against a render. A solid row shallower than the overscan gets no
    /// strips past the edge and replays, and one as tall as it renders where a strip could
    /// come or go.
    fn scroll_past_the_edge(height: f32, replays: bool, cx: &mut TestAppContext) {
        let window = cx.open_window(size(px(200.), px(200.)), |_, cx| EdgeList {
            rows: [
                red(),
                green(),
                blue(),
                red(),
                green(),
                blue(),
                red(),
                green(),
            ]
            .into_iter()
            .map(|color| {
                cx.new(|_| Row {
                    color,
                    across: false,
                    renders: 0,
                })
            })
            .collect(),
            scroll: crate::ScrollHandle::new(),
            height,
        });
        let list = window.root(cx).expect("the window has a root");
        let rows = list.read_with(cx, |list, _| list.rows.clone());
        let renders = |cx: &mut TestAppContext| -> Vec<usize> {
            rows.iter()
                .map(|row| row.read_with(cx, |row, _| row.renders))
                .collect()
        };
        let scroll = |offset: f32, cx: &mut TestAppContext| {
            list.update(cx, |list, cx| {
                list.scroll.set_offset(crate::point(px(0.), px(offset)));
                cx.notify();
            });
        };
        let drawn = |cx: &mut TestAppContext| -> Vec<String> {
            cx.update_window(window.into(), |_, window, _| {
                window
                    .rendered_frame
                    .scene
                    .quads
                    .iter()
                    .map(|quad| format!("{:?} {:?}", quad.bounds, quad.content_mask))
                    .collect()
            })
            .expect("the window is open")
        };
        let refreshed = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            })
            .expect("the window is open");
            drawn(cx)
        };
        // The first frame finds the backdrop and the next one draws with the overscan.
        refreshed(cx);
        refreshed(cx);
        let overscan = cx
            .update_window(window.into(), |_, window, _| {
                window.backdrop_overscan_pixels().height.0 * window.scale_factor()
            })
            .expect("the window is open");
        assert!(overscan > 0. && overscan < 70. * 2., "overscan {overscan}");

        // The row standing on the edge leaves it and comes back to it.
        let edge = ((200. - 20.) / height).ceil() as usize - 1;
        for offset in [-4., -10., -6., 0.] {
            let before = renders(cx);
            scroll(offset, cx);
            let moved = drawn(cx);
            assert_eq!(
                renders(cx)[edge] == before[edge],
                replays,
                "row {edge} at offset {offset}"
            );
            assert_eq!(moved, refreshed(cx), "offset {offset}");
        }
    }

    /// A list row as a screen reader sees it: a labelled list item that can take focus, with a
    /// labelled cell, an action of its own, a click handler and a synthetic child. The `chosen`
    /// row claims the active descendant, on its cell while it holds focus itself and on the row
    /// otherwise, so the claim needs a focused list around it.
    struct A11yRow {
        label: SharedString,
        focus: crate::FocusHandle,
        chosen: bool,
        renders: usize,
        expanded: Rc<Cell<usize>>,
        clicked: Rc<Cell<usize>>,
    }

    impl Render for A11yRow {
        fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            let expanded = self.expanded.clone();
            let clicked = self.clicked.clone();
            let focused = self.focus.is_focused(window);
            div()
                .id("row")
                .size_full()
                .role(accesskit::Role::ListItem)
                .aria_label(self.label.clone())
                .track_focus(&self.focus)
                .when(self.chosen && !focused, |this| {
                    this.aria_active_descendant()
                })
                .on_a11y_action(accesskit::Action::Expand, move |_, _, _| {
                    expanded.set(expanded.get() + 1)
                })
                .on_click(move |_, _, _| clicked.set(clicked.get() + 1))
                .a11y_synthetic_children(|builder| {
                    let id = builder.synthetic_node_id("run");
                    builder.push_child(id, accesskit::Node::new(accesskit::Role::TextRun));
                })
                .child(
                    div()
                        .id("cell")
                        .mt(px(6.))
                        .w(px(40.))
                        .h(px(10.))
                        .role(accesskit::Role::Label)
                        .aria_label(format!("{} cell", self.label))
                        .when(self.chosen && focused, |this| this.aria_active_descendant()),
                )
        }
    }

    /// Six 30 px movable [`A11yRow`]s in a focusable list 100 px tall, 20 px below the
    /// window's top, scrolled by its handle.
    struct A11yList {
        rows: Vec<Entity<A11yRow>>,
        focus: crate::FocusHandle,
        scroll: crate::ScrollHandle,
    }

    impl Render for A11yList {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().pt(px(20.)).child(
                div()
                    .id("list")
                    .role(accesskit::Role::List)
                    .aria_label("list")
                    .track_focus(&self.focus)
                    .h(px(100.))
                    .w_full()
                    .flex()
                    .flex_col()
                    .overflow_y_scroll()
                    .track_scroll(&self.scroll)
                    .children(self.rows.iter().map(|row| {
                        row.clone()
                            .cached(StyleRefinement::default().w_full().h(px(30.)).flex_none())
                            .movable()
                    })),
            )
        }
    }

    #[crate::test]
    fn a_cached_view_replays_its_accessibility_nodes_as_it_would_render(cx: &mut TestAppContext) {
        accessible_list(false, cx);
    }

    #[crate::test]
    fn a_cached_view_holding_focus_replays_its_accessibility_nodes(cx: &mut TestAppContext) {
        accessible_list(true, cx);
    }

    /// Replays an [`A11yList`] in place and moved with a screen reader active, and checks every
    /// tree against the one a render builds. With `row_focused` the chosen row holds focus,
    /// otherwise the list does.
    fn accessible_list(row_focused: bool, cx: &mut TestAppContext) {
        let chosen = 2;
        let window = cx.open_window(size(px(200.), px(200.)), |_, cx| A11yList {
            rows: (0..6)
                .map(|ix| {
                    cx.new(|cx| A11yRow {
                        label: format!("row {ix}").into(),
                        focus: cx.focus_handle(),
                        chosen: ix == chosen,
                        renders: 0,
                        expanded: Rc::default(),
                        clicked: Rc::default(),
                    })
                })
                .collect(),
            focus: cx.focus_handle(),
            scroll: crate::ScrollHandle::new(),
        });
        let list = window.root(cx).expect("the window has a root");
        let rows = list.read_with(cx, |list, _| list.rows.clone());
        let focus = match row_focused {
            true => rows[chosen].read_with(cx, |row, _| row.focus.clone()),
            false => list.read_with(cx, |list, _| list.focus.clone()),
        };
        cx.update_window(window.into(), |_, window, cx| {
            window.a11y.set_active_for_test(true);
            window.focus(&focus, cx);
            window.refresh();
            window.draw(cx).clear(cx);
        })
        .expect("the window is open");

        let renders = |cx: &mut TestAppContext| -> Vec<usize> {
            rows.iter()
                .map(|row| row.read_with(cx, |row, _| row.renders))
                .collect()
        };
        let scroll = |offset: f32, cx: &mut TestAppContext| {
            list.update(cx, |list, cx| {
                list.scroll.set_offset(crate::point(px(0.), px(offset)));
                cx.notify();
            });
        };
        // The tree the frame drawn last sent, with what an action on it reaches: the bounds a
        // click lands in, the focus handles and the action listeners of every node.
        let tree = |cx: &mut TestAppContext| -> Vec<String> {
            cx.update_window(window.into(), |_, window, _| {
                let update = window
                    .a11y
                    .last_tree_update()
                    .expect("a screen reader is active");
                let mut tree = update
                    .nodes
                    .iter()
                    .map(|(id, node)| format!("{id:?} {node:?}"))
                    .chain(
                        window
                            .a11y
                            .node_bounds
                            .iter()
                            .map(|(id, bounds)| format!("{id:?} at {bounds:?}")),
                    )
                    .chain(
                        window
                            .a11y
                            .focus_ids
                            .iter()
                            .map(|(id, focus)| format!("{id:?} focuses {focus:?}")),
                    )
                    .chain(
                        window
                            .rendered_frame
                            .a11y
                            .action_listeners
                            .iter()
                            .filter(|(_, _, listener)| listener.is_some())
                            .map(|(id, action, _)| format!("{id:?} listens for {action:?}")),
                    )
                    .collect::<Vec<_>>();
                tree.sort();
                tree.push(format!("focus {:?}", update.focus));
                tree
            })
            .expect("the window is open")
        };
        let refreshed = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            })
            .expect("the window is open");
            tree(cx)
        };
        let node_of = |label: &str, cx: &mut TestAppContext| -> accesskit::NodeId {
            cx.update_window(window.into(), |_, window, _| {
                let update = window
                    .a11y
                    .last_tree_update()
                    .expect("a screen reader is active");
                update
                    .nodes
                    .iter()
                    .find(|(_, node)| node.label() == Some(label))
                    .map(|(id, _)| *id)
                    .expect("the row is in the tree")
            })
            .expect("the window is open")
        };
        let act = |action: accesskit::Action, label: &str, cx: &mut TestAppContext| {
            let target_node = node_of(label, cx);
            cx.update_window(window.into(), |_, window, cx| {
                window.handle_a11y_action(
                    accesskit::ActionRequest {
                        action,
                        target_tree: accesskit::TreeId::ROOT,
                        target_node,
                        data: None,
                    },
                    cx,
                )
            })
            .expect("the window is open");
        };

        let claimed = match row_focused {
            true => "row 2 cell",
            false => "row 2",
        };
        let claimed = node_of(claimed, cx);
        let focus = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, _| {
                window.a11y.last_tree_update().map(|update| update.focus)
            })
            .expect("the window is open")
        };
        assert_eq!(focus(cx), Some(claimed), "the chosen row's claim holds");

        let fresh = tree(cx);
        let before = renders(cx);
        list.update(cx, |_, cx| cx.notify());
        assert_eq!(renders(cx), before, "every row replays in place");
        assert_eq!(tree(cx), fresh, "in place");

        // As in `scroll_a_list`, the row named with each pair of moves replays through both.
        for (first, second, inside) in [
            (-7., -15., 1),
            (-40., -3., 2),
            (0., -11., 1),
            (-50., -30., 2),
        ] {
            let before = renders(cx);
            scroll(first, cx);
            scroll(second, cx);
            assert_eq!(
                renders(cx)[inside],
                before[inside],
                "row {inside} replays through moves {first} and {second}"
            );
            let moved = tree(cx);
            assert_eq!(focus(cx), Some(claimed), "the claim holds after a replay");
            let label = format!("row {inside}");
            let expanded = rows[inside].read_with(cx, |row, _| row.expanded.clone());
            act(accesskit::Action::Expand, &label, cx);
            assert_eq!(expanded.get(), 1, "{label} hears its action after a replay");
            expanded.set(0);
            assert_eq!(moved, refreshed(cx), "moves {first} and {second}");
        }

        // A click on a row that replayed moved lands where the row stands now, not where it
        // rendered, which was over the row above.
        let before = renders(cx);
        scroll(0., cx);
        assert_eq!(
            renders(cx)[chosen],
            before[chosen],
            "row {chosen} replays moved"
        );
        act(accesskit::Action::Click, &format!("row {chosen}"), cx);
        let clicked = rows
            .iter()
            .map(|row| row.read_with(cx, |row, _| row.clicked.get()))
            .collect::<Vec<_>>();
        let mut expected = vec![0; rows.len()];
        expected[chosen] = 1;
        assert_eq!(clicked, expected);
    }

    /// A box that renders a stripe whose height and offset change with `step`, so each render
    /// records a different amount and places its edges off the pixel grid.
    struct Isle {
        step: usize,
        renders: Rc<Cell<usize>>,
        clicked: Rc<Cell<usize>>,
    }

    impl Render for Isle {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            let step = self.step as f32;
            let clicked = self.clicked.clone();
            div()
                .id("isle")
                .size_full()
                .bg(blue())
                .on_click(move |_, _, _| clicked.set(clicked.get() + 1))
                .child(
                    div()
                        .ml(px(0.3 * step))
                        .w(px(4.25))
                        .h(px(1. + step % 3.))
                        .bg(red()),
                )
                .children((0..self.step % 3).map(|_| div().size(px(2.5)).bg(green())))
        }
    }

    /// A cached view holding an island, then a cached leaf and a box of its own after it, so a
    /// replay around the island has output on both sides of it.
    struct Coast {
        isle: Entity<Isle>,
        leaf: Entity<Leaf>,
        renders: usize,
        clicked: Rc<Cell<usize>>,
    }

    impl Render for Coast {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            let clicked = self.clicked.clone();
            div()
                .size_full()
                .flex()
                .pixel_snap(false)
                .pl(px(10.4))
                .child(div().w(px(3.)).h(px(4.)).bg(green()))
                .child(self.isle.clone().cached(cached_box(30.3)).island())
                .child(self.leaf.clone().cached(cached_box(20.)))
                .child(
                    div()
                        .id("tail")
                        .w(px(7.))
                        .h(px(9.))
                        .bg(red())
                        .on_click(move |_, _, _| clicked.set(clicked.get() + 1)),
                )
        }
    }

    /// The window root: a cached view holding the coast and a second island beside it.
    struct Sea {
        bay: Entity<Bay>,
    }

    impl Render for Sea {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().child(
                self.bay
                    .clone()
                    .cached(StyleRefinement::default().size_full()),
            )
        }
    }

    /// A cached view holding the coast, itself cached, and an island of its own.
    struct Bay {
        coast: Entity<Coast>,
        isle: Entity<Isle>,
        renders: usize,
    }

    impl Render for Bay {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            div()
                .size_full()
                .flex()
                .child(self.isle.clone().cached(cached_box(15.5)).island())
                .child(self.coast.clone().cached(cached_box(120.)))
                .child(div().w(px(5.)).h(px(5.)).bg(blue()))
        }
    }

    #[crate::test]
    fn a_notified_island_renders_alone_and_paints_as_a_full_render(cx: &mut TestAppContext) {
        let window = cx.open_window(size(px(300.), px(50.)), |_, cx| {
            let isle = |cx: &mut App| {
                cx.new(|_| Isle {
                    step: 0,
                    renders: Rc::default(),
                    clicked: Rc::default(),
                })
            };
            let coast = Coast {
                isle: isle(cx),
                leaf: leaf(green(), cx),
                renders: 0,
                clicked: Rc::default(),
            };
            let bay = Bay {
                coast: cx.new(|_| coast),
                isle: isle(cx),
                renders: 0,
            };
            Sea {
                bay: cx.new(|_| bay),
            }
        });
        cx.simulate_window_scale_factor_change(window.into(), 1.25);
        let sea = window.root(cx).expect("the window has a root");
        let (bay, coast, near, far) = sea.read_with(cx, |sea, cx| {
            let bay = sea.bay.read(cx);
            (
                sea.bay.clone(),
                bay.coast.clone(),
                bay.isle.clone(),
                bay.coast.read(cx).isle.clone(),
            )
        });
        let shown = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, _| {
                window
                    .rendered_frame
                    .scene
                    .quads
                    .iter()
                    .map(|quad| format!("{:?} {:?}", quad.bounds, quad.background))
                    .collect::<Vec<_>>()
            })
            .expect("the window is open")
        };
        let refreshed = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            })
            .expect("the window is open");
            shown(cx)
        };
        let renders = |cx: &mut TestAppContext| {
            (
                bay.read_with(cx, |bay, _| bay.renders),
                coast.read_with(cx, |coast, _| coast.renders),
                near.read_with(cx, |isle, _| isle.renders.get()),
                far.read_with(cx, |isle, _| isle.renders.get()),
            )
        };
        // Each island notifies alone and both together, every one rendering a different amount.
        let steps: [&[&Entity<Isle>]; 6] = [
            &[&far],
            &[&far],
            &[&near],
            &[&far, &near],
            &[&near],
            &[&far],
        ];
        for (index, notified) in steps.into_iter().enumerate() {
            let before = renders(cx);
            for isle in notified {
                isle.update(cx, |isle, cx| {
                    isle.step += 1;
                    cx.notify();
                });
            }
            cx.run_until_parked();
            let after = renders(cx);
            let rendered = |isle: &Entity<Isle>| notified.contains(&isle);
            assert_eq!(
                after,
                (
                    before.0,
                    before.1,
                    before.2 + usize::from(rendered(&near)),
                    before.3 + usize::from(rendered(&far)),
                ),
                "step {index}: only the notified islands render"
            );
            let frame = shown(cx);
            assert_eq!(
                frame,
                refreshed(cx),
                "step {index}: as a full render paints"
            );
        }

        // A click reaches the island and the view replayed around it after a frame drawn alone.
        far.update(cx, |isle, cx| {
            isle.step += 1;
            cx.notify();
        });
        cx.run_until_parked();
        assert_eq!(coast.read_with(cx, |coast, _| coast.renders), renders(cx).1);
        let click = |x: f32, y: f32, cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| {
                let position = crate::point(px(x), px(y));
                window.dispatch_event(
                    crate::PlatformInput::MouseDown(crate::MouseDownEvent {
                        position,
                        modifiers: crate::Modifiers::default(),
                        button: crate::MouseButton::Left,
                        click_count: 1,
                        first_mouse: false,
                    }),
                    cx,
                );
                window.dispatch_event(
                    crate::PlatformInput::MouseUp(crate::MouseUpEvent {
                        position,
                        modifiers: crate::Modifiers::default(),
                        button: crate::MouseButton::Left,
                        click_count: 1,
                    }),
                    cx,
                );
            })
            .expect("the window is open");
        };
        let clicks = |cx: &mut TestAppContext| {
            (
                far.read_with(cx, |isle, _| isle.clicked.get()),
                coast.read_with(cx, |coast, _| coast.clicked.get()),
            )
        };
        click(40., 30., cx);
        assert_eq!(clicks(cx), (1, 0), "the island hears a click on it");
        click(80., 3., cx);
        assert_eq!(
            clicks(cx),
            (1, 1),
            "the view around it hears a click past it"
        );
    }

    #[crate::test]
    fn the_views_around_a_notified_island_render_when_one_of_them_is_notified(
        cx: &mut TestAppContext,
    ) {
        let window = cx.open_window(size(px(300.), px(50.)), |_, cx| {
            let coast = Coast {
                isle: cx.new(|_| Isle {
                    step: 0,
                    renders: Rc::default(),
                    clicked: Rc::default(),
                }),
                leaf: leaf(green(), cx),
                renders: 0,
                clicked: Rc::default(),
            };
            let bay = Bay {
                coast: cx.new(|_| coast),
                isle: cx.new(|_| Isle {
                    step: 0,
                    renders: Rc::default(),
                    clicked: Rc::default(),
                }),
                renders: 0,
            };
            Sea {
                bay: cx.new(|_| bay),
            }
        });
        let sea = window.root(cx).expect("the window has a root");
        let (coast, isle) = sea.read_with(cx, |sea, cx| {
            let coast = sea.bay.read(cx).coast.clone();
            let isle = coast.read(cx).isle.clone();
            (coast, isle)
        });
        let before = coast.read_with(cx, |coast, _| coast.renders);
        coast.update(cx, |_, cx| cx.notify());
        isle.update(cx, |isle, cx| {
            isle.step += 1;
            cx.notify();
        });
        cx.run_until_parked();
        assert_eq!(coast.read_with(cx, |coast, _| coast.renders), before + 1);
    }

    #[crate::test]
    fn the_views_around_a_spliced_island_keep_their_layout_and_it_keeps_its_own(
        cx: &mut TestAppContext,
    ) {
        let isle = |cx: &mut App| {
            cx.new(|_| Isle {
                step: 0,
                renders: Rc::default(),
                clicked: Rc::default(),
            })
        };
        let window = cx.open_window(size(px(300.), px(50.)), |_, cx| {
            let coast = Coast {
                isle: isle(cx),
                leaf: leaf(green(), cx),
                renders: 0,
                clicked: Rc::default(),
            };
            let bay = Bay {
                coast: cx.new(|_| coast),
                isle: isle(cx),
                renders: 0,
            };
            Sea {
                bay: cx.new(|_| bay),
            }
        });
        let sea = window.root(cx).expect("the window has a root");
        let (bay, coast, near, far) = sea.read_with(cx, |sea, cx| {
            let bay = sea.bay.read(cx);
            (
                sea.bay.clone(),
                bay.coast.clone(),
                bay.isle.clone(),
                bay.coast.read(cx).isle.clone(),
            )
        });
        let layout = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, _| {
                (window.fresh_layout_nodes(), window.layout_node_count())
            })
            .expect("the window is open")
        };
        let renders = |cx: &mut TestAppContext| {
            (
                bay.read_with(cx, |bay, _| bay.renders),
                coast.read_with(cx, |coast, _| coast.renders),
            )
        };
        // Three steps leave an island with the same elements, so it needs no new nodes.
        let step = |isle: &Entity<Isle>, cx: &mut TestAppContext| {
            isle.update(cx, |isle, cx| {
                isle.step += 3;
                cx.notify();
            });
            cx.run_until_parked();
        };
        step(&far, cx);
        step(&near, cx);
        let (fresh, nodes) = layout(cx);
        let around = renders(cx);
        for _ in 0..3 {
            step(&far, cx);
            step(&near, cx);
        }
        assert_eq!(renders(cx), around, "the views around the islands replay");
        assert_eq!(
            layout(cx),
            (fresh, nodes),
            "each island lays out again from its own nodes"
        );

        coast.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
        assert_eq!(renders(cx), (around.0 + 1, around.1 + 1));
        assert_eq!(
            layout(cx).0,
            fresh,
            "the views around the islands find the nodes they kept while splicing"
        );
    }

    /// A window root that renders around a cached coast, and changes what the island in it draws
    /// while it renders when `bump` says so.
    struct Tide {
        coast: Entity<Coast>,
        bump: bool,
    }

    impl Render for Tide {
        fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            if std::mem::take(&mut self.bump) {
                let isle = self.coast.read(cx).isle.clone();
                isle.update(cx, |isle, _| isle.step += 1);
                assert!(window.redraw_island_now(isle.entity_id()));
            }
            div().size_full().child(
                self.coast
                    .clone()
                    .cached(StyleRefinement::default().size_full()),
            )
        }
    }

    #[crate::test]
    fn an_island_redrawn_from_a_render_draws_alone_inside_the_cached_view_around_it(
        cx: &mut TestAppContext,
    ) {
        let window = cx.open_window(size(px(300.), px(50.)), |_, cx| {
            let coast = Coast {
                isle: cx.new(|_| Isle {
                    step: 0,
                    renders: Rc::default(),
                    clicked: Rc::default(),
                }),
                leaf: leaf(green(), cx),
                renders: 0,
                clicked: Rc::default(),
            };
            Tide {
                coast: cx.new(|_| coast),
                bump: false,
            }
        });
        cx.simulate_window_scale_factor_change(window.into(), 1.25);
        let tide = window.root(cx).expect("the window has a root");
        let (coast, isle) = tide.read_with(cx, |tide, cx| {
            (tide.coast.clone(), tide.coast.read(cx).isle.clone())
        });
        let shown = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, _| {
                window
                    .rendered_frame
                    .scene
                    .quads
                    .iter()
                    .map(|quad| format!("{:?} {:?}", quad.bounds, quad.background))
                    .collect::<Vec<_>>()
            })
            .expect("the window is open")
        };
        for step in 0..3 {
            let coasts = coast.read_with(cx, |coast, _| coast.renders);
            let isles = isle.read_with(cx, |isle, _| isle.renders.get());
            tide.update(cx, |tide, cx| {
                tide.bump = true;
                cx.notify();
            });
            cx.run_until_parked();
            assert_eq!(
                coast.read_with(cx, |coast, _| coast.renders),
                coasts,
                "step {step}: the coast replays"
            );
            assert_eq!(isle.read_with(cx, |isle, _| isle.renders.get()), isles + 1);
            let frame = shown(cx);
            cx.update_window(window.into(), |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            })
            .expect("the window is open");
            assert_eq!(frame, shown(cx), "step {step}: as a full render paints");
        }
    }
}
