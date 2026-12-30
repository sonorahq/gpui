#[cfg(feature = "profiler")]
use crate::DebugFrameOverlayMode;
#[cfg(any(feature = "inspector", debug_assertions))]
use crate::Inspector;
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
use crate::WindowDecorations;
#[cfg(feature = "profiler")]
use crate::profiler;
use crate::subscription::SingleSubscriberSet;
use crate::taffy::{LeafMeasurement, TaffyLayoutEngine};
use crate::{
    Action, AnyElement, AnyImageCache, AnyTooltip, AnyView, App, AppContext, Asset,
    AsyncWindowContext, AtlasKey, AtlasTile, AvailableSpace, Background, BorderStyle, Bounds,
    BoxShadow, Capslock, ContentMask, Context, Corners, CursorHideMode, CursorStyle, DEPTH_PREPASS,
    Decorations, DevicePixels, DisplayId, Edges, Entity, EntityId, EventEmitter, FileDropEvent,
    FocusHandle, FocusId, FontId, Global, GlobalElementId, GlyphId, GpuSpecs, HitboxId, Hsla,
    InputHandler, InputPreference, IsZero, KeyBinding, KeyContext, KeyDownEvent, KeyEvent,
    Keystroke, LayoutId, Modifiers, ModifiersChangedEvent, MonochromeSprite, MouseButton,
    MouseDownEvent, MouseEvent, MouseMoveEvent, MouseUpEvent, NativeViewId, PaintedPath, Path,
    Pixels, PlatformAtlas, PlatformDisplay, PlatformInput, PlatformInputHandler, PlatformWindow,
    Point, PolychromeSprite, Priority, PromptButton, PromptLevel, Quad, Rems, Render,
    RenderGlyphParams, RenderImage, RenderSvgParams, ResizeEdge, SMOOTH_SVG_SCALE_FACTOR,
    SUBPIXEL_VARIANTS_X, SUBPIXEL_VARIANTS_Y, ScaledPixels, Scene, ScrollEvent, Shadow,
    SharedString, Size, SpriteAnimationId, StrikethroughStyle, Style, SubpixelSprite, Subscription,
    Task, TextInputConfiguration, TextInputStateChange, TextRenderingMode, TextStyle,
    TextStyleRefinement, ThermalState, TransformationMatrix, Underline, UnderlineStyle,
    WindowAppearance, WindowBackgroundAppearance, WindowBounds, WindowControls, WindowInsets,
    WindowOptions, WindowParams, WindowTextSystem, WindowVisibility,
    app::Effect,
    arena::Arena,
    element::PathHash,
    key_dispatch::{DispatchNodeId, DispatchTree, Replay},
    point,
    prelude::*,
    px, rems,
    scene::{PaintOperation, SpriteAnimation},
    size,
    svg_renderer::SvgContent,
    text_system::LineLayoutIndex,
    transparent_black,
};
#[cfg(target_os = "macos")]
use crate::{SystemWindowTab, SystemWindowTabController};

use crate::gestures::{GestureTuning, RecognizedTouchGesture, ScrollCoast, TouchGestureRecognizer};
use crate::interactive::TouchEvent;
use anyhow::{Context as _, Result, anyhow};
use derive_more::{Deref, DerefMut};
use futures::channel::oneshot;
use gpui_scheduler::Instant;
use gpui_util::{
    ResultExt,
    collections::{FxHashMap, FxHashSet},
    measure, post_inc,
};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_foundation::CFRetained;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_video::CVPixelBuffer;
use raw_window_handle::{HandleError, HasDisplayHandle, HasWindowHandle};
use refineable::Refineable;
use slotmap::SlotMap;
use smallvec::SmallVec;
use std::{
    any::{Any, TypeId},
    borrow::Cow,
    cell::{Cell, RefCell},
    cmp,
    fmt::{Debug, Display},
    hash::{Hash, Hasher},
    iter,
    marker::PhantomData,
    mem,
    ops::{ControlFlow, Range},
    rc::Rc,
    sync::{Arc, atomic::AtomicBool},
    thread::AccessError,
    time::Duration,
};
use uuid::Uuid;

pub(crate) mod a11y;
mod compact;
mod dispatch;
mod effects;
mod focus;
mod frame_records;
mod heard;
mod image_atlas;
mod island;
mod movable;
mod native_view;
mod overlay;
mod pacing;
mod pointer;
mod prompts;
mod replay;
mod root;
mod scrolled;
mod snapping;
mod style;
mod tab_stop;
mod zoom;

pub use a11y::A11ySubtreeBuilder;
use focus::AnyWindowFocusListener;
pub(crate) use focus::FocusGeneration;
pub use focus::{FocusOutEvent, Focusable};
use frame_records::{
    CheckoutSlot, DeferredDrawId, ElementStateId, FrameRecordId, FrameRecords,
    FrameRecordsCheckpoint, FreedRecords,
};
use heard::Heard;
use image_atlas::{ImageTileKey, MAX_INACTIVE_IMAGE_ATLAS_BYTES, WindowImageAtlasCache};
pub use native_view::NativeView;
use native_view::NativeViewState;
pub(crate) use replay::{CachedViewOptions, Stand};
use root::RootReplay;
#[cfg(debug_assertions)]
pub use style::DebugBelow;
use tab_stop::TabStopMap;

use self::a11y::A11y;
#[cfg(not(target_family = "wasm"))]
use self::a11y::ROOT_NODE_ID;
use crate::util::{
    ceil_to_device_pixel, floor_to_device_pixel, round_half_toward_zero,
    round_half_toward_zero_f64, round_stroke_to_device_pixel, round_to_device_pixel,
};
pub use prompts::*;

/// How much further along each edge a fully smoothed corner starts than a round one, as a share
/// of its radius. The shaders shape a corner over this length so that it meets the round corner of
/// the same radius at its middle, the way the continuous corners of iOS do.
pub(crate) const SQUIRCLE_REACH: f32 = 0.528_665;

/// Default window size used when no explicit size is provided.
pub const DEFAULT_WINDOW_SIZE: Size<Pixels> = size(px(1536.), px(1095.));

impl Rems {
    /// Convert from pixels to Rem
    pub fn from_pixels(length: Pixels, window: &Window) -> Self {
        Self(length / window.rem_size())
    }
}

/// Represents the two different phases when dispatching events.
#[derive(Default, Copy, Clone, Debug, Eq, PartialEq)]
pub enum DispatchPhase {
    /// After the capture phase comes the bubble phase, in which mouse event listeners are
    /// invoked front to back and keyboard event listeners are invoked from the focused element
    /// to the root of the element tree. This is the phase you'll most commonly want to use when
    /// registering event listeners.
    #[default]
    Bubble,
    /// During the initial capture phase, mouse event listeners are invoked back to front, and keyboard
    /// listeners are invoked from the root of the tree downward toward the focused element. This phase
    /// is used for special purposes such as clearing the "pressed" state for click events. If
    /// you stop event propagation during this phase, you need to know what you're doing. Handlers
    /// outside of the immediate region may rely on detecting non-local events during this phase.
    Capture,
}

impl DispatchPhase {
    /// Returns true if this represents the "bubble" phase.
    #[inline]
    pub fn bubble(self) -> bool {
        self == DispatchPhase::Bubble
    }

    /// Returns true if this represents the "capture" phase.
    #[inline]
    pub fn capture(self) -> bool {
        self == DispatchPhase::Capture
    }
}

struct WindowInvalidatorInner {
    #[cfg(feature = "profiler")]
    window_id: WindowId,
    dirty: bool,
    draw_phase: DrawPhase,
    dirty_views: FxHashSet<EntityId>,
    /// The `dirty_views` that only scrolled.
    scrolled_views: FxHashSet<EntityId>,
    update_count: usize,
    #[cfg(feature = "profiler")]
    frame_dirty: FrameDirtyAccumulator,
    platform_waker: Option<Rc<dyn Fn()>>,
}

/// Per-frame invalidation bookkeeping, drained at draw time and emitted to the
/// frame profiler. Tracks when the current frame first became dirty and how
/// many invalidations were coalesced into it, whenever the profiler is
/// compiled in. Retention of the resulting per-frame records is what
/// `profiler::trace_enabled()` controls, not this measurement.
#[cfg(feature = "profiler")]
#[derive(Default)]
struct FrameDirtyAccumulator {
    dirty_at: Option<Instant>,
    invalidations: u64,
}

#[derive(Clone)]
pub(crate) struct WindowInvalidator {
    inner: Rc<RefCell<WindowInvalidatorInner>>,
}

impl WindowInvalidator {
    pub(crate) fn new(#[allow(unused_variables)] window_id: WindowId) -> Self {
        WindowInvalidator {
            inner: Rc::new(RefCell::new(WindowInvalidatorInner {
                #[cfg(feature = "profiler")]
                window_id,
                dirty: true,
                draw_phase: DrawPhase::None,
                dirty_views: FxHashSet::default(),
                scrolled_views: FxHashSet::default(),
                update_count: 0,
                #[cfg(feature = "profiler")]
                frame_dirty: FrameDirtyAccumulator::default(),
                platform_waker: None,
            })),
        }
    }

    pub(crate) fn invalidate_view(&self, entity: EntityId, cx: &mut App) -> bool {
        let mut inner = self.inner.borrow_mut();
        inner.update_count += 1;
        inner.dirty_views.insert(entity);
        inner.scrolled_views.remove(&entity);
        if inner.draw_phase == DrawPhase::None {
            #[cfg(feature = "profiler")]
            let dirty_at = Self::record_frame_dirty(&mut inner, || cx.background_executor().now());
            let became_dirty = !inner.dirty;
            inner.dirty = true;
            let waker = became_dirty.then(|| inner.platform_waker.clone()).flatten();
            #[cfg(feature = "profiler")]
            let window_id = inner.window_id;
            drop(inner);
            #[cfg(feature = "profiler")]
            if became_dirty {
                profiler::journal::record_frame_pending(window_id, dirty_at);
            }
            cx.push_effect(Effect::Notify { emitter: entity });
            if let Some(waker) = waker {
                waker();
            }
            true
        } else {
            false
        }
    }

    pub(crate) fn is_dirty(&self) -> bool {
        self.inner.borrow().dirty
    }

    /// Marks the window dirty or clean. `now` reads the clock of the window's
    /// app scheduler, for timestamping when the frame became dirty.
    pub(crate) fn set_dirty(
        &self,
        dirty: bool,
        #[cfg(feature = "profiler")] now: impl FnOnce() -> Instant,
    ) {
        let mut inner = self.inner.borrow_mut();
        let became_dirty = dirty && !inner.dirty;
        inner.dirty = dirty;
        if dirty {
            inner.update_count += 1;
        }
        #[cfg(feature = "profiler")]
        let dirty_at = dirty.then(|| Self::record_frame_dirty(&mut inner, now));
        let waker = became_dirty.then(|| inner.platform_waker.clone()).flatten();
        #[cfg(feature = "profiler")]
        let window_id = inner.window_id;
        drop(inner);
        #[cfg(feature = "profiler")]
        if became_dirty && let Some(dirty_at) = dirty_at {
            profiler::journal::record_frame_pending(window_id, dirty_at);
        }
        if let Some(waker) = waker {
            waker();
        }
    }

    pub(crate) fn set_platform_waker(&self, waker: Option<Rc<dyn Fn()>>) {
        let mut inner = self.inner.borrow_mut();
        inner.platform_waker = waker;
        let waker = inner.dirty.then(|| inner.platform_waker.clone()).flatten();
        drop(inner);
        if let Some(waker) = waker {
            waker();
        }
    }

    /// Wakes the platform's frame-request source so a frame request is
    /// delivered even if the platform stops requesting frames for idle
    /// windows. No-op on platforms without a frame waker.
    pub(crate) fn wake_platform(&self) {
        let waker = self.inner.borrow().platform_waker.clone();
        if let Some(waker) = waker {
            waker();
        }
    }

    pub(crate) fn set_phase(&self, phase: DrawPhase) {
        self.inner.borrow_mut().draw_phase = phase
    }

    pub(crate) fn update_count(&self) -> usize {
        self.inner.borrow().update_count
    }

    #[cfg(feature = "profiler")]
    fn record_frame_dirty(
        inner: &mut WindowInvalidatorInner,
        now: impl FnOnce() -> Instant,
    ) -> Instant {
        let dirty_at = *inner.frame_dirty.dirty_at.get_or_insert_with(now);
        inner.frame_dirty.invalidations += 1;
        dirty_at
    }

    #[cfg(feature = "profiler")]
    fn take_frame_dirty(&self) -> FrameDirtyAccumulator {
        mem::take(&mut self.inner.borrow_mut().frame_dirty)
    }

    pub(crate) fn take_views(&self) -> FxHashSet<EntityId> {
        mem::take(&mut self.inner.borrow_mut().dirty_views)
    }

    /// Has `view` draw on the next frame. The caller marks the window dirty.
    pub(crate) fn insert_view(&self, view: EntityId) {
        self.inner.borrow_mut().dirty_views.insert(view);
    }

    pub(crate) fn replace_views(&self, views: FxHashSet<EntityId>) {
        let mut inner = self.inner.borrow_mut();
        inner.scrolled_views.clear();
        inner.dirty_views = views;
    }

    pub(crate) fn not_drawing(&self) -> bool {
        self.inner.borrow().draw_phase == DrawPhase::None
    }

    pub(crate) fn is_paint(&self) -> bool {
        matches!(self.inner.borrow().draw_phase, DrawPhase::Paint)
    }

    #[track_caller]
    pub(crate) fn debug_assert_paint(&self) {
        debug_assert!(
            matches!(self.inner.borrow().draw_phase, DrawPhase::Paint),
            "this method can only be called during paint"
        );
    }

    #[track_caller]
    pub(crate) fn debug_assert_prepaint(&self) {
        debug_assert!(
            matches!(self.inner.borrow().draw_phase, DrawPhase::Prepaint),
            "this method can only be called during request_layout, or prepaint"
        );
    }

    #[track_caller]
    pub(crate) fn debug_assert_paint_or_prepaint(&self) {
        debug_assert!(
            matches!(
                self.inner.borrow().draw_phase,
                DrawPhase::Paint | DrawPhase::Prepaint
            ),
            "this method can only be called during request_layout, prepaint, or paint"
        );
    }
}

type AnyObserver = Box<dyn FnMut(&mut Window, &mut App) -> bool + 'static>;

thread_local! {
    /// Fallback arena used when no app-specific arena is active.
    /// In production, each window draw sets CURRENT_ELEMENT_ARENA to the app's arena.
    pub(crate) static ELEMENT_ARENA: RefCell<Arena> = RefCell::new(Arena::new(1024 * 1024));

    /// Points to the current App's element arena during draw operations.
    /// This allows multiple test Apps to have isolated arenas, preventing
    /// cross-session corruption when the scheduler interleaves their tasks.
    static CURRENT_ELEMENT_ARENA: Cell<Option<*const RefCell<Arena>>> = const { Cell::new(None) };
}

/// Whether a window draw is currently in progress on this thread.
///
/// This holds exactly while an `ElementArenaScope` is active: nested scopes
/// restore the previous (still set) arena pointer, so `CURRENT_ELEMENT_ARENA`
/// is `Some` from the outermost draw's start to its end.
///
/// The `on_request_frame` callback uses this to defer draw requests that
/// arrive re-entrantly while a draw is already on the stack (e.g. via nested
/// message pumping in the Windows window procedure), instead of running a
/// nested draw or panicking on the already-borrowed App.
pub(crate) fn draw_in_progress() -> bool {
    CURRENT_ELEMENT_ARENA.with(|current| current.get().is_some())
}

/// Allocates an element in the current arena. Uses the app-specific arena if one
/// is active (during draw), otherwise falls back to the thread-local ELEMENT_ARENA.
#[inline(always)]
pub(crate) fn with_element_arena<R>(callback: impl FnOnce(&mut Arena) -> R) -> R {
    let mut callback = Some(callback);
    let mut result = None;
    let access = with_element_arena_erased(&mut |arena| {
        result = Some(callback.take().expect("arena callback runs once")(arena));
    });
    drop(callback);
    access.expect("cannot access a Thread Local Storage value during or after destruction");
    result.expect("arena callback produces a result")
}

/// Scope guard that sets CURRENT_ELEMENT_ARENA for the duration of a draw
/// operation and tracks the arena's scope depth, so that a nested draw's
/// `ArenaClearNeeded::clear` is deferred rather than freeing memory the outer
/// draw still references (see `Arena::clear`).
///
/// Call [`ElementArenaScope::exit`] with the same arena that was entered to
/// obtain the [`ArenaClearNeeded`] token the draw now owes; requiring `exit`
/// makes it impossible to request a clear before the scope has ended. The
/// scope's teardown — restoring the thread-local and balancing `begin_scope`
/// with `end_scope` — happens in `Drop`, so the arena's scope depth stays
/// balanced on every path, including when a panic unwinds a draw before `exit`
/// is reached. (If teardown lived only in `exit`, such a panic would leave the
/// scope depth permanently elevated and defer every future clear, leaking
/// memory unboundedly.)
pub(crate) struct ElementArenaScope {
    /// The entered arena: compared against the argument in `exit`, and
    /// dereferenced in `Drop` to end its scope (see the SAFETY note there).
    entered: *const RefCell<Arena>,
    previous: Option<*const RefCell<Arena>>,
    exited: bool,
}

impl ElementArenaScope {
    /// Enter a scope where element allocations use the given arena.
    pub(crate) fn enter(arena: &RefCell<Arena>) -> Self {
        arena.borrow_mut().begin_scope();
        let previous = CURRENT_ELEMENT_ARENA.with(|current| {
            let prev = current.get();
            current.set(Some(arena as *const RefCell<Arena>));
            prev
        });
        Self {
            entered: arena as *const RefCell<Arena>,
            previous,
            exited: false,
        }
    }

    /// End the scope: restores the previously-current arena and ends the
    /// arena's clear-deferral scope. Returns the token for the arena clear the
    /// draw now owes; producing it here makes it impossible to request a clear
    /// before the scope has ended (which would be silently deferred forever).
    ///
    /// Panics if passed a different arena than was entered: ending the scope
    /// of the wrong arena would unbalance two arenas' scope depths, allowing
    /// one of them to clear while a draw still references its memory.
    pub(crate) fn exit(mut self, arena: &RefCell<Arena>) -> ArenaClearNeeded {
        assert!(
            std::ptr::eq(self.entered, arena),
            "ElementArenaScope::exit called with a different arena than was entered"
        );
        self.exited = true;
        // Teardown (restoring the thread-local and ending the arena's
        // clear-deferral scope) runs in `Drop`, which fires both here — `self`
        // is dropped as `exit` returns, before the token reaches the caller —
        // and when a panic unwinds the draw before `exit` is reached.
        ArenaClearNeeded::new(arena)
    }
}

impl Drop for ElementArenaScope {
    fn drop(&mut self) {
        // Teardown lives here (rather than in `exit`) so it runs exactly once on
        // every path: `exit` consumes and drops the guard on the normal path,
        // and unwinding drops it on the panic path. Balancing `begin_scope` here
        // keeps the arena's scope depth correct even when a draw panics; if this
        // only happened in `exit`, a panic between `enter` and `exit` would leave
        // the depth elevated and defer every future clear.
        CURRENT_ELEMENT_ARENA.with(|current| {
            current.set(self.previous);
        });
        // SAFETY: `entered` came from a `&RefCell<Arena>` in `enter`, and the
        // arena (owned by the `App` being drawn) outlives this guard on both the
        // normal and unwinding paths, since the guard is a local of the draw.
        unsafe { &*self.entered }.borrow_mut().end_scope();
        if !self.exited && !std::thread::panicking() {
            debug_assert!(false, "ElementArenaScope dropped without calling exit()");
            log::error!(
                "ElementArenaScope dropped without calling exit(); \
                 the arena clear for this draw was never requested"
            );
        }
    }
}

/// Returned when the element arena has been used and so must be cleared before the next draw.
#[must_use]
pub struct ArenaClearNeeded {
    /// Identity of the arena that was drawn into. Only ever compared against
    /// another pointer in `clear`; never dereferenced.
    arena: *const RefCell<Arena>,
}

impl ArenaClearNeeded {
    /// Create a new ArenaClearNeeded token for the App whose arena was drawn
    /// into. Private: the only way to obtain one is [`ElementArenaScope::exit`].
    fn new(arena: &RefCell<Arena>) -> Self {
        Self {
            arena: arena as *const RefCell<Arena>,
        }
    }

    /// Clear the element arena of the App the draw ran against. If an enclosing
    /// draw is still in progress (this draw was nested inside it), the clear is
    /// deferred to the enclosing draw's own `ArenaClearNeeded` so that its live
    /// allocations aren't freed.
    ///
    /// Panics if passed a different App than the draw ran against, since
    /// clearing another App's arena could free memory its draws still
    /// reference.
    pub fn clear(self, cx: &mut App) {
        assert!(
            std::ptr::eq(self.arena, &*cx.element_arena),
            "ArenaClearNeeded::clear called with a different App than the draw ran against"
        );
        RefCell::borrow_mut(&cx.element_arena).clear();
    }
}

/// ManagedView is a view (like a Modal, Popover, Menu, etc.)
/// where the lifecycle of the view is handled by another view.
pub trait ManagedView: Focusable + EventEmitter<DismissEvent> + Render {}

impl<M: Focusable + EventEmitter<DismissEvent> + Render> ManagedView for M {}

/// Emitted by implementers of [`ManagedView`] to indicate the view should be dismissed, such as when a view is presented as a modal.
pub struct DismissEvent;

type FrameCallback = Box<dyn FnOnce(&mut Window, &mut App)>;

pub(crate) enum AnyMouseListener {
    Window(Box<dyn FnMut(&dyn Any, DispatchPhase, &mut Window, &mut App)>),
    Element(Box<ElementMouseListener>),
}

/// Keep the hitbox in the callback's allocation. It becomes available at paint,
/// when the listener moves from the element into the rendered frame.
pub(crate) struct ElementMouseListener<
    F: ?Sized = dyn Fn(&dyn Any, DispatchPhase, &Hitbox, &mut Window, &mut App),
> {
    hitbox: Option<Hitbox>,
    /// The type of the event the callback hears.
    event: TypeId,
    callback: F,
}

impl ElementMouseListener {
    pub(crate) fn new<E: MouseEvent>(
        listener: impl Fn(&E, DispatchPhase, &Hitbox, &mut Window, &mut App) + 'static,
    ) -> Box<Self> {
        Box::new(ElementMouseListener {
            hitbox: None,
            event: TypeId::of::<E>(),
            callback: move |event: &dyn Any,
                            phase,
                            hitbox: &Hitbox,
                            window: &mut Window,
                            cx: &mut App| {
                if let Some(event) = event.downcast_ref() {
                    listener(event, phase, hitbox, window, cx);
                }
            },
        })
    }
}

impl AnyMouseListener {
    fn dispatch(
        &mut self,
        event: &dyn Any,
        phase: DispatchPhase,
        window: &mut Window,
        cx: &mut App,
    ) {
        match self {
            Self::Window(listener) => listener(event, phase, window, cx),
            Self::Element(listener) => {
                let hitbox = listener
                    .hitbox
                    .as_ref()
                    .expect("listener registered without a hitbox");
                (listener.callback)(event, phase, hitbox, window, cx);
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct CursorStyleRequest {
    pub(crate) hitbox_id: Option<HitboxId>,
    pub(crate) style: CursorStyle,
}

#[derive(Default, Eq, PartialEq)]
pub(crate) struct HitTest {
    pub(crate) ids: SmallVec<[HitboxId; 8]>,
    pub(crate) hover_hitbox_count: usize,
}

/// A type of window control area that corresponds to the platform window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WindowControlArea {
    /// An area that allows dragging of the platform window.
    Drag,
    /// An area that allows closing of the platform window.
    Close,
    /// An area that allows maximizing of the platform window.
    Max,
    /// An area that allows minimizing of the platform window.
    Min,
}

impl HitboxId {
    /// Checks if the hitbox with this ID is currently hovered. Returns `false` during keyboard
    /// input modality so that keyboard navigation suppresses hover highlights. Except when handling
    /// `ScrollEvent`, this is typically what you want when determining whether to handle mouse
    /// events or paint hover styles.
    ///
    /// See [`Hitbox::is_hovered`] for details.
    pub fn is_hovered(self, window: &Window) -> bool {
        // If this hitbox has captured the pointer, it's always considered hovered
        if window.captured_hitbox == Some(self) {
            return true;
        }
        if window.last_input_was_keyboard() {
            return false;
        }
        self.hit_test(window)
    }

    /// Checks if the hitbox with this ID is currently hovered, regardless of the last
    /// input modality used.
    ///
    /// See [`HitboxId::is_hovered`] for more details.
    pub(crate) fn is_hovered_ignoring_last_input(self, window: &Window) -> bool {
        // If this hitbox has captured the pointer, it's always considered hovered
        if window.captured_hitbox == Some(self) {
            return true;
        }
        self.hit_test(window)
    }

    fn hit_test(self, window: &Window) -> bool {
        let hit_test = &window.mouse_hit_test;
        for id in hit_test.ids.iter().take(hit_test.hover_hitbox_count) {
            if self == *id {
                return true;
            }
        }
        false
    }

    /// Checks if the hitbox with this ID contains the mouse and should handle scroll events.
    /// Typically this should only be used when handling `ScrollEvent`, and otherwise
    /// `is_hovered` should be used. See the documentation of `Hitbox::is_hovered` for details about
    /// this distinction.
    pub fn should_handle_scroll(self, window: &Window) -> bool {
        window.mouse_hit_test.ids.contains(&self)
    }
}

/// A rectangular region that can block hitboxes behind it.
/// See [Window::insert_hitbox] for more details.
#[derive(Clone, Debug, Deref)]
pub struct Hitbox {
    /// A unique identifier for the hitbox.
    pub id: HitboxId,
    /// The bounds of the hitbox.
    #[deref]
    pub bounds: Bounds<Pixels>,
    /// The content mask when the hitbox was inserted.
    pub content_mask: ContentMask<Pixels>,
    /// The part of `content_mask` that lies inside the movable view the hitbox is in, which moves
    /// with the view.
    pub(crate) own_mask: ContentMask<Pixels>,
    /// Flags that specify hitbox behavior.
    pub behavior: HitboxBehavior,
}

impl Hitbox {
    /// Checks if the hitbox is currently hovered. Returns `false` during keyboard input modality
    /// so that keyboard navigation suppresses hover highlights. Except when handling
    /// `ScrollEvent`, this is typically what you want when determining whether to handle mouse
    /// events or paint hover styles.
    ///
    /// This can return `false` even when the hitbox contains the mouse, if a hitbox in front of
    /// this sets `HitboxBehavior::BlockMouse` (`InteractiveElement::occlude`) or
    /// `HitboxBehavior::BlockMouseExceptScroll` (`InteractiveElement::block_mouse_except_scroll`),
    /// or if the current input modality is keyboard (see [`Window::last_input_was_keyboard`]).
    ///
    /// Handling of `ScrollEvent` should typically use `should_handle_scroll` instead.
    /// Concretely, this is due to use-cases like overlays that cause the elements under to be
    /// non-interactive while still allowing scrolling. More abstractly, this is because
    /// `is_hovered` is about element interactions directly under the mouse - mouse moves, clicks,
    /// hover styling, etc. In contrast, scrolling is about finding the current outer scrollable
    /// container.
    pub fn is_hovered(&self, window: &Window) -> bool {
        self.id.is_hovered(window)
    }

    /// Checks whether this hitbox would be hovered at `position`, regardless of the current input
    /// modality or mouse position.
    pub fn is_hovered_at(&self, position: Point<Pixels>, window: &Window) -> bool {
        let hit_test = window.rendered_frame.hit_test(position);
        hit_test
            .ids
            .iter()
            .take(hit_test.hover_hitbox_count)
            .any(|id| self.id == *id)
    }

    /// Checks if the hitbox contains the mouse and should handle scroll events. Typically this
    /// should only be used when handling `ScrollEvent`, and otherwise `is_hovered` should be
    /// used. See the documentation of `Hitbox::is_hovered` for details about this distinction.
    ///
    /// This can return `false` even when the hitbox contains the mouse, if a hitbox in front of
    /// this sets `HitboxBehavior::BlockMouse` (`InteractiveElement::occlude`).
    pub fn should_handle_scroll(&self, window: &Window) -> bool {
        self.id.should_handle_scroll(window)
    }
}

/// How the hitbox affects mouse behavior.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HitboxBehavior {
    /// Normal hitbox mouse behavior, doesn't affect mouse handling for other hitboxes.
    #[default]
    Normal,

    /// All hitboxes behind this hitbox will be ignored and so will have `hitbox.is_hovered() ==
    /// false` and `hitbox.should_handle_scroll() == false`. Typically for elements this causes
    /// skipping of all mouse events, hover styles, and tooltips. This flag is set by
    /// [`InteractiveElement::occlude`].
    ///
    /// For mouse handlers that check those hitboxes, this behaves the same as registering a
    /// bubble-phase handler for every mouse event type:
    ///
    /// ```ignore
    /// window.on_mouse_event(move |_: &EveryMouseEventTypeHere, phase, window, cx| {
    ///     if phase == DispatchPhase::Capture && hitbox.is_hovered(window) {
    ///         cx.stop_propagation();
    ///     }
    /// })
    /// ```
    ///
    /// This has effects beyond event handling - any use of hitbox checking, such as hover
    /// styles and tooltips. These other behaviors are the main point of this mechanism. An
    /// alternative might be to not affect mouse event handling - but this would allow
    /// inconsistent UI where clicks and moves interact with elements that are not considered to
    /// be hovered.
    BlockMouse,

    /// All hitboxes behind this hitbox will have `hitbox.is_hovered() == false`, even when
    /// `hitbox.should_handle_scroll() == true`. Typically for elements this causes all mouse
    /// interaction except scroll events to be ignored - see the documentation of
    /// [`Hitbox::is_hovered`] for details. This flag is set by
    /// [`InteractiveElement::block_mouse_except_scroll`].
    ///
    /// For mouse handlers that check those hitboxes, this behaves the same as registering a
    /// bubble-phase handler for every mouse event type **except** `ScrollEvent`:
    ///
    /// ```ignore
    /// window.on_mouse_event(move |_: &EveryMouseEventTypeExceptScroll, phase, window, cx| {
    ///     if phase == DispatchPhase::Bubble && hitbox.should_handle_scroll(window) {
    ///         cx.stop_propagation();
    ///     }
    /// })
    /// ```
    ///
    /// See the documentation of [`Hitbox::is_hovered`] for details of why `ScrollEvent` is
    /// handled differently than other mouse events. If also blocking these scroll events is
    /// desired, then a `cx.stop_propagation()` handler like the one above can be used.
    ///
    /// This has effects beyond event handling - this affects any use of `is_hovered`, such as
    /// hover styles and tooltips. These other behaviors are the main point of this mechanism.
    /// An alternative might be to not affect mouse event handling - but this would allow
    /// inconsistent UI where clicks and moves interact with elements that are not considered to
    /// be hovered.
    BlockMouseExceptScroll,
}

/// An identifier for a tooltip.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TooltipId(usize);

impl TooltipId {
    /// Checks if the tooltip is currently hovered.
    pub fn is_hovered(&self, window: &Window) -> bool {
        window
            .tooltip_bounds
            .as_ref()
            .is_some_and(|tooltip_bounds| {
                tooltip_bounds.id == *self
                    && tooltip_bounds.bounds.contains(&window.mouse_position())
            })
    }
}

pub(crate) struct TooltipBounds {
    id: TooltipId,
    bounds: Bounds<Pixels>,
}

#[derive(Clone)]
pub(crate) struct TooltipRequest {
    id: TooltipId,
    tooltip: AnyTooltip,
}

/// The ids of the elements being drawn, root first, with the hash of every
/// prefix alongside: a [`GlobalElementId`] for the current element is then
/// the ids cloned out and the hash on top of the stack, without walking the
/// path — the ids of every ancestor, string names byte by byte — for each
/// element on every frame.
#[derive(Clone, Default)]
pub(crate) struct ElementIdStack {
    ids: SmallVec<[ElementId; 32]>,
    hashes: SmallVec<[PathHash; 32]>,
}

impl ElementIdStack {
    pub(crate) fn push(&mut self, id: ElementId) {
        self.hashes.push(self.hash().extend(&id));
        self.ids.push(id);
    }

    pub(crate) fn pop(&mut self) -> Option<ElementId> {
        self.hashes.pop();
        self.ids.pop()
    }

    pub(crate) fn clear(&mut self) {
        self.ids.clear();
        self.hashes.clear();
    }

    /// The hash of the whole path on the stack.
    fn hash(&self) -> PathHash {
        self.hashes.last().copied().unwrap_or(PathHash::EMPTY)
    }

    pub(crate) fn global_id(&self) -> GlobalElementId {
        GlobalElementId::with_hash(&self.ids, self.hash())
    }
}

impl std::ops::Deref for ElementIdStack {
    type Target = [ElementId];

    fn deref(&self) -> &Self::Target {
        &self.ids
    }
}

pub(crate) struct DeferredDraw {
    current_view: EntityId,
    priority: usize,
    parent_node: DispatchNodeId,
    element_id_stack: ElementIdStack,
    text_style_stack: Vec<TextStyleRefinement>,
    content_mask: Option<ContentMask<Pixels>>,
    rem_size: Pixels,
    element: Option<AnyElement>,
    absolute_offset: Point<Pixels>,
    record: Option<FrameRecordId>,
    prepaint_layouts: (u64, Range<LineLayoutIndex>),
    paint_layouts: (u64, Range<LineLayoutIndex>),
    /// The entities the deferred element accessed while it was last drawn, in
    /// any phase, restored when its prepaint is reused.
    accessed_entities: FxHashSet<EntityId>,
    a11y: Option<a11y::A11yRecording>,
}

pub(crate) struct ElementStateSlot {
    pub(crate) key: (GlobalElementId, TypeId),
    value: CheckoutSlot<ElementStateBox>,
    owner: FrameRecordId,
}

enum ElementStateHandle {
    Existing(ElementStateId),
    New((GlobalElementId, TypeId)),
}

pub(crate) struct Frame {
    focus: Option<FocusId>,
    window_active: bool,
    pub(crate) element_states: SlotMap<ElementStateId, ElementStateSlot>,
    element_state_ids: FxHashMap<GlobalElementId, SmallVec<[(TypeId, ElementStateId); 1]>>,
    pub(crate) records: FrameRecords,
    dispatch_tree: DispatchTree,
    pub(crate) scene: Scene,
    window_control_hitboxes: Vec<(WindowControlArea, HitboxId)>,
    pub(crate) deferred_draws: SlotMap<DeferredDrawId, DeferredDraw>,
    active_deferred_draws: Vec<DeferredDrawId>,
    painted_images: Vec<ImageTileKey>,
    #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
    pub(crate) debug_bounds: FxHashMap<String, Bounds<Pixels>>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    next_inspector_instance_ids: FxHashMap<Rc<crate::InspectorElementPath>, usize>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    inspector_hitboxes: FxHashMap<HitboxId, crate::InspectorElementId>,
    tab_stops: TabStopMap,
}

#[cfg(test)]
#[derive(Debug, PartialEq)]
pub(crate) struct FrameOracleSnapshot {
    pub(crate) dispatch: Vec<crate::key_dispatch::DispatchSnapshot>,
    pub(crate) tabs: Vec<tab_stop::TabStopSnapshot>,
    pub(crate) focus: Option<usize>,
    pub(crate) cursor_styles: Vec<(Option<usize>, CursorStyle)>,
    pub(crate) tooltips: Vec<bool>,
    pub(crate) input_handlers: Vec<bool>,
    pub(crate) images: Vec<(crate::ImageId, usize)>,
    pub(crate) mouse_listeners: usize,
}

/// Snapshot of prepaint progress for [`Window::transact`] rollback.
struct PrepaintCheckpoint {
    records: FrameRecordsCheckpoint,
    dispatch_updates: usize,
    active_deferred_draws: usize,
    focus: Option<FocusId>,
    line_layout_index: LineLayoutIndex,
    a11y: Option<a11y::A11yCheckpoint>,
}

impl PrepaintCheckpoint {
    fn begin(window: &mut Window) -> Self {
        Self {
            records: window.rendered_frame.records.checkpoint(),
            dispatch_updates: window.rendered_frame.dispatch_tree.pending_updates_len(),
            active_deferred_draws: window.rendered_frame.active_deferred_draws.len(),
            focus: window.rendered_frame.focus,
            line_layout_index: window.text_system.layout_index(),
            a11y: window
                .a11y
                .is_active()
                .then(|| window.a11y.begin_transaction()),
        }
    }

    fn finish<T, E>(self, window: &mut Window, result: &Result<T, E>) {
        let Self {
            records,
            dispatch_updates,
            active_deferred_draws,
            focus,
            line_layout_index,
            a11y,
        } = self;
        if let Some(checkpoint) = a11y {
            if result.is_err() {
                window.a11y.rollback(checkpoint);
            }
            window.a11y.end_transaction();
        }
        if result.is_ok() {
            window.rendered_frame.records.commit_checkpoint();
            return;
        }

        let freed = window.rendered_frame.records.rollback_checkpoint(records);
        window
            .rendered_frame
            .dispatch_tree
            .truncate_pending_updates(dispatch_updates);
        window
            .rendered_frame
            .dispatch_tree
            .free_nodes(freed.dispatch_nodes);
        for dd_id in freed.deferred_draws {
            window.rendered_frame.deferred_draws.remove(dd_id);
        }
        window
            .rendered_frame
            .records
            .extend_layout_scopes(freed.layout_scopes);
        for (state_id, prev_owner) in freed.rolled_back_element_states.into_iter().rev() {
            if let Some(slot) = window.rendered_frame.element_states.get_mut(state_id) {
                slot.owner = prev_owner;
            }
        }
        window
            .freed_records
            .element_states
            .extend(freed.element_states);
        window
            .rendered_frame
            .active_deferred_draws
            .truncate(active_deferred_draws);
        window.rendered_frame.focus = focus;
        window.text_system.truncate_layouts(line_layout_index);
    }
}

impl Frame {
    #[inline]
    pub(crate) fn push_layer(&mut self) {
        if self.records.is_at_root() {
            self.scene.push_layer();
        } else {
            self.records.push_layer();
        }
    }

    #[inline]
    pub(crate) fn pop_layer(&mut self) {
        if self.records.is_at_root() {
            self.scene.pop_layer();
        } else {
            self.records.pop_layer();
        }
    }

    #[inline]
    pub(crate) fn insert_primitive(&mut self, primitive: impl Into<crate::scene::Primitive>) {
        if self.records.is_at_root() {
            self.scene.insert_primitive(primitive);
        } else {
            self.records.insert_primitive(primitive);
        }
    }

    #[inline]
    pub(crate) fn insert_animated_sprite(
        &mut self,
        sprite: MonochromeSprite,
        animation: SpriteAnimation,
    ) {
        if self.records.is_at_root() {
            self.scene.insert_animated_sprite(sprite, animation);
        } else {
            self.records.insert_animated_sprite(sprite, animation);
        }
    }

    #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
    pub(crate) fn record_debug_bounds(&mut self, selector: String, bounds: Bounds<Pixels>) {
        self.records.push_debug_bounds(selector, bounds);
    }

    pub(crate) fn new(dispatch_tree: DispatchTree) -> Self {
        Frame {
            focus: None,
            window_active: false,
            element_states: SlotMap::with_key(),
            element_state_ids: FxHashMap::default(),
            records: FrameRecords::default(),
            dispatch_tree,
            scene: Scene::default(),
            window_control_hitboxes: Vec::new(),
            deferred_draws: SlotMap::with_key(),
            active_deferred_draws: Vec::new(),
            painted_images: Vec::new(),

            #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
            debug_bounds: FxHashMap::default(),

            #[cfg(any(feature = "inspector", debug_assertions))]
            next_inspector_instance_ids: FxHashMap::default(),

            #[cfg(any(feature = "inspector", debug_assertions))]
            inspector_hitboxes: FxHashMap::default(),
            tab_stops: TabStopMap::default(),
        }
    }

    pub(crate) fn cursor_style(&self, window: &Window) -> Option<CursorStyle> {
        let mut style = None;
        self.records
            .cursor_styles_rev(|request| match request.hitbox_id {
                None => {
                    style = Some(request.style);
                    ControlFlow::Break(())
                }
                Some(hitbox_id) => {
                    if style.is_none() && hitbox_id.is_hovered_ignoring_last_input(window) {
                        style = Some(request.style);
                    }
                    ControlFlow::Continue(())
                }
            });
        style
    }

    /// Snapshot private frame state for cross-window oracle comparisons.
    #[cfg(test)]
    pub(crate) fn oracle_snapshot(&self) -> FrameOracleSnapshot {
        let hitboxes = self.records.hitboxes();
        let hitbox_indices: FxHashMap<_, _> = hitboxes
            .iter()
            .enumerate()
            .map(|(ix, hitbox)| (hitbox.id, ix))
            .collect();
        let live_dispatch = self.records.live_dispatch_nodes();
        let (dispatch, dispatch_indices) = self.dispatch_tree.snapshot_live_nodes(&live_dispatch);
        let focus_index = |id| {
            self.dispatch_tree
                .focusable_node_id(id)
                .and_then(|node| dispatch_indices.get(&node).copied())
        };
        FrameOracleSnapshot {
            dispatch,
            tabs: self.tab_stops.snapshot(focus_index),
            focus: self
                .focus
                .map(|id| focus_index(id).expect("focused node missing")),
            cursor_styles: self
                .records
                .cursor_styles_in_order()
                .into_iter()
                .map(|request| {
                    (
                        request.hitbox_id.map(|id| hitbox_indices[&id]),
                        request.style,
                    )
                })
                .collect(),
            tooltips: self.records.tooltip_presence_in_order(),
            input_handlers: self.records.input_handler_presence_in_order(),
            images: self
                .painted_images
                .iter()
                .map(|image| image.frame_id())
                .collect(),
            mouse_listeners: self.records.count_mouse_listeners(),
        }
    }

    pub(crate) fn hit_test(&self, position: Point<Pixels>) -> HitTest {
        let mut set_hover_hitbox_count = false;
        let mut hit_test = HitTest::default();
        self.records.hitboxes_rev(|hitbox| {
            let bounds = hitbox.bounds.intersect(&hitbox.content_mask.bounds);
            if bounds.contains(&position) {
                hit_test.ids.push(hitbox.id);
                if !set_hover_hitbox_count
                    && hitbox.behavior == HitboxBehavior::BlockMouseExceptScroll
                {
                    hit_test.hover_hitbox_count = hit_test.ids.len();
                    set_hover_hitbox_count = true;
                }
                if hitbox.behavior == HitboxBehavior::BlockMouse {
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        });
        if !set_hover_hitbox_count {
            hit_test.hover_hitbox_count = hit_test.ids.len();
        }
        hit_test
    }

    pub(crate) fn focus_path(&self) -> SmallVec<[FocusId; 8]> {
        self.focus
            .map(|focus_id| self.dispatch_tree.focus_path(focus_id))
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd)]
enum InputModality {
    Mouse,
    Keyboard,
    Touch,
}

/// What painting a glyph needs from the window.
pub(crate) struct GlyphPaintState {
    content_mask: ContentMask<ScaledPixels>,
    resolved_font: Option<(FontId, Pixels)>,
    subpixel_rendering: bool,
    raw_color: Option<Hsla>,
    color: Hsla,
    dilation: u8,
}

/// The resolved rendering parameters shared by a span of glyphs with one font and color.
pub(crate) struct PreparedGlyphRun {
    content_mask: ContentMask<ScaledPixels>,
    font_id: FontId,
    font_size: Pixels,
    subpixel_rendering: bool,
    color: Hsla,
    dilation: u8,
}

/// Subpixel text needs both platform support and an opaque background to blend against.
fn can_use_subpixel_rendering(platform_window: &dyn PlatformWindow) -> bool {
    platform_window.is_subpixel_rendering_supported()
        && platform_window.background_appearance() == WindowBackgroundAppearance::Opaque
}

const MAX_GLYPH_CACHE_ENTRIES: usize = 16_384;

#[derive(Clone, Copy)]
struct CachedGlyph {
    raster_bounds: Bounds<DevicePixels>,
    tile: Option<AtlasTile>,
}

/// Foreground-only cache for glyph raster bounds and atlas tiles.
///
/// Every entry in the cache is valid; the window clears it on scale-factor
/// changes or when [`PlatformAtlas::take_glyphs_invalidated`] reports that the
/// atlas was cleared or glyph tiles were removed.
struct WindowGlyphCache {
    entries: FxHashMap<RenderGlyphParams, CachedGlyph>,
}

impl WindowGlyphCache {
    fn new() -> Self {
        Self {
            entries: FxHashMap::default(),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    /// Resolve visible ink at the snapped baseline. Before the tile exists, allow
    /// one extra pixel on each fractional axis for subpixel rasterization.
    #[inline]
    fn resolve_glyph(
        &mut self,
        params: RenderGlyphParams,
        origin: Point<ScaledPixels>,
        mask: Bounds<ScaledPixels>,
        text_system: &WindowTextSystem,
        sprite_atlas: &dyn PlatformAtlas,
    ) -> Result<Option<(Bounds<ScaledPixels>, AtlasTile)>> {
        let entry = match self.entries.get_mut(&params) {
            Some(entry) => entry,
            None => {
                if self.entries.len() >= MAX_GLYPH_CACHE_ENTRIES {
                    self.entries.clear();
                }
                self.entries.entry(params.clone()).or_insert(CachedGlyph {
                    raster_bounds: text_system.raster_bounds(&params)?,
                    tile: None,
                })
            }
        };
        let raster_bounds = entry.raster_bounds;
        let origin = origin + raster_bounds.origin.map(Into::into);
        if let Some(tile) = entry.tile {
            let bounds = Bounds::new(origin, tile.bounds.size.map(Into::into));
            return Ok(bounds.intersects(&mask).then_some((bounds, tile)));
        }

        if raster_bounds.is_zero() {
            return Ok(None);
        }
        let mut size = raster_bounds.size.map(ScaledPixels::from);
        size.width += ScaledPixels(f32::from(params.subpixel_variant.x != 0));
        size.height += ScaledPixels(f32::from(params.subpixel_variant.y != 0));
        if !Bounds::new(origin, size).intersects(&mask) {
            return Ok(None);
        }
        let tile = sprite_atlas
            .get_or_insert_with(params.clone().into(), &mut || {
                let (size, bytes) =
                    text_system.rasterize_glyph_with_bounds(&params, raster_bounds)?;
                Ok(Some((size, Cow::Owned(bytes))))
            })?
            .context("missing atlas tile for glyph")?;
        entry.tile = Some(tile);
        Ok(Some((
            Bounds::new(origin, tile.bounds.size.map(Into::into)),
            tile,
        )))
    }
}

/// Holds the state for a specific window.
pub struct Window {
    pub(crate) handle: AnyWindowHandle,
    pub(crate) invalidator: WindowInvalidator,
    pub(crate) removed: bool,
    pub(crate) platform_window: Box<dyn PlatformWindow>,
    pub(crate) display_id: Option<DisplayId>,
    pub(crate) display_observers: SingleSubscriberSet<AnyObserver>,
    is_resizable: bool,
    is_minimizable: bool,
    sprite_atlas: Rc<dyn PlatformAtlas>,
    image_atlas_cache: WindowImageAtlasCache,
    last_atlas_scale_factor: f32,
    text_system: Rc<WindowTextSystem>,
    glyph_cache: WindowGlyphCache,
    text_rendering_mode: Rc<Cell<TextRenderingMode>>,
    /// Whether the platform window can show subpixel text, read once per frame because some
    /// platforms borrow or lock the window to answer.
    can_use_subpixel_rendering: bool,
    rem_size: Pixels,
    /// The stack of override values for the window's rem size.
    ///
    /// This is used by `with_rem_size` to allow rendering an element tree with
    /// a given rem size.
    rem_size_override_stack: SmallVec<[Pixels; 8]>,
    viewport_size: Size<Pixels>,
    zoom: zoom::Zoom,
    snapping: snapping::Snapping,
    backdrops: effects::Backdrops,
    /// The mask around the movable view being drawn, which what it draws is not clipped to.
    movable_clip: Option<ContentMask<Pixels>>,
    islands: island::Islands,
    layout_engine: Option<TaffyLayoutEngine>,
    prepaint_layout_id: Option<LayoutId>,
    pub(crate) root: Option<AnyView>,
    root_replay: RootReplay,
    pub(crate) element_id_stack: ElementIdStack,
    text_style_stack: Vec<TextStyleRefinement>,
    rendered_entity_stack: Vec<EntityId>,
    element_offset_stack: Vec<Point<Pixels>>,
    element_opacity: f32,
    pub(crate) prepaint_group_hover: SmallVec<[(SharedString, u32, bool); 2]>,
    content_mask_stack: Vec<ContentMask<Pixels>>,
    requested_autoscroll: Option<Bounds<Pixels>>,
    /// The [`TextInputConfiguration`] most recently forwarded to the platform
    /// window, so that only actual changes are forwarded (reconfiguring a live
    /// input session can restart the IME connection).
    last_text_input_configuration: Option<TextInputConfiguration>,
    focused_text_input: Option<FocusId>,
    image_cache_stack: Vec<AnyImageCache>,
    pub(crate) rendered_frame: Frame,
    freed_records: FreedRecords,
    next_hitbox_id: HitboxId,
    native_views: Vec<std::rc::Weak<NativeViewState>>,
    next_native_view_id: NativeViewId,
    next_tooltip_id: TooltipId,
    tooltip_bounds: Option<TooltipBounds>,
    pub(crate) next_frame_callbacks: Rc<RefCell<Vec<FrameCallback>>>,
    dirty_views: FxHashSet<EntityId>,
    /// The views notified for something other than a scroll since the last frame.
    asked_views: FxHashSet<EntityId>,
    /// Whether the view being drawn has more to draw than what scrolled in it.
    asked_draw: bool,
    /// Whether something the last frame read but that is no view was notified, which any view may
    /// draw from.
    models_changed: bool,
    focus_listeners: SingleSubscriberSet<AnyWindowFocusListener>,
    focus_lost_listeners: SingleSubscriberSet<AnyObserver>,
    focus_lost_path: SmallVec<[FocusId; 8]>,
    default_prevented: bool,
    mouse_position: Point<Pixels>,
    mouse_hit_test: HitTest,
    /// Whether the pointer has left the window since `mouse_position` was last set.
    pointer_left: bool,
    /// When the last scroll event arrived, while the scroll it belongs to is under way.
    scrolled_at: Option<Instant>,
    modifiers: Modifiers,
    capslock: Capslock,
    scale_factor: f32,
    pub(crate) bounds_observers: SingleSubscriberSet<AnyObserver>,
    appearance: WindowAppearance,
    pub(crate) appearance_observers: SingleSubscriberSet<AnyObserver>,
    pub(crate) button_layout_observers: SingleSubscriberSet<AnyObserver>,
    active: Rc<Cell<bool>>,
    visibility: WindowVisibility,
    pub(crate) visibility_observers:
        SingleSubscriberSet<Box<dyn FnMut(WindowVisibility, &mut Window, &mut App) -> bool>>,
    hovered: Rc<Cell<bool>>,
    pub(crate) needs_present: Rc<Cell<bool>>,
    idle_gpu_release: pacing::IdleGpuRelease,
    /// The rendered scene's [`Scene::animation_frame_interval`]. While it is
    /// `Some`, the scene must keep being presented even when nothing is redrawn.
    scene_animation_interval: Rc<Cell<Option<Duration>>>,
    /// Tracks recent input event timestamps to determine if input is arriving at a high rate.
    /// Used to selectively enable VRR optimization only when input rate exceeds 60fps.
    input_rate_tracker: Rc<RefCell<InputRateTracker>>,
    #[cfg(feature = "profiler")]
    window_profiler: profiler::WindowProfiler,
    /// A present the backend holds, whose time it tells once it happens.
    #[cfg(feature = "profiler")]
    pending_present: Option<profiler::PendingPresent>,
    last_input_modality: InputModality,
    touch_gestures: TouchGestureRecognizer,
    /// Coasts touchpad scrolls on platforms that send no momentum of their own.
    scroll_coast: Option<ScrollCoast>,
    touch_prediction_enabled: bool,
    long_press_timer: Option<Task<()>>,
    long_press_capture: Option<EntityId>,
    refreshing: bool,
    pub(crate) activation_observers: SingleSubscriberSet<AnyObserver>,
    focus: Option<FocusId>,
    focus_enabled: bool,
    /// Incremented every time focus moves. Used to invalidate a
    /// pending keyboard activation state when focus changes.
    focus_generation: FocusGeneration,
    pending_input: Option<PendingInput>,
    pending_modifier: ModifierState,
    pub(crate) pending_input_observers: SingleSubscriberSet<AnyObserver>,
    prompt: Option<RenderablePromptHandle>,
    pub(crate) client_inset: Option<Pixels>,
    /// The hitbox that has captured the pointer, if any.
    /// While captured, mouse events route to this hitbox regardless of hit testing.
    captured_hitbox: Option<HitboxId>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    inspector: Option<Entity<Inspector>>,
    #[cfg(feature = "profiler")]
    debug_frame_overlay: crate::debug_overlay::DebugFrameOverlay,
    pub(crate) a11y: A11y,
}

#[derive(Clone, Debug, Default)]
struct ModifierState {
    modifiers: Modifiers,
    saw_other_input: bool,
}

impl ModifierState {
    fn reset(&mut self, modifiers: Modifiers) {
        self.modifiers = modifiers;
        self.saw_other_input = true;
    }
}

/// Tracks input event timestamps to determine if input is arriving at a high rate.
/// Used for selective VRR (Variable Refresh Rate) optimization.
#[derive(Clone, Debug)]
struct InputRateTracker {
    timestamps: Vec<Instant>,
    window: Duration,
    inputs_per_second: u32,
    sustain_until: Instant,
    sustain_duration: Duration,
}

const FRAME_INTERVAL_TOLERANCE: Duration = Duration::from_millis(1);

/// Keeps throttled frames on a stable cadence despite callback delivery jitter.
#[derive(Default)]
struct FramePacer {
    last_frame: Option<Instant>,
}

impl FramePacer {
    fn should_defer(&mut self, now: Instant, minimum_interval: Option<Duration>) -> bool {
        if let Some(interval) = minimum_interval
            && let Some(last_frame) = self.last_frame
        {
            let deadline = last_frame + interval;
            if now + FRAME_INTERVAL_TOLERANCE < deadline {
                return true;
            }
            // Correct small dispatch delays without shifting subsequent deadlines,
            // but bound the correction to a quarter interval. Larger delays restart
            // the cadence so recovery cannot produce closely spaced catch-up frames.
            self.last_frame = Some(if now.saturating_duration_since(deadline) <= interval / 4 {
                deadline
            } else {
                now
            });
        } else {
            self.last_frame = Some(now);
        }
        false
    }
}

fn minimum_frame_interval(
    should_throttle: bool,
    inactive_without_high_rate_input: bool,
    inactive_frame_interval: Option<Duration>,
    low_power_frame_interval: Option<Duration>,
    thermal_frame_interval: Option<Duration>,
    thermal_state: ThermalState,
    power_mode: crate::PowerMode,
) -> Option<Duration> {
    if !should_throttle {
        return None;
    }

    [
        inactive_frame_interval.filter(|_| inactive_without_high_rate_input),
        low_power_frame_interval.filter(|_| power_mode == crate::PowerMode::LowPower),
        thermal_frame_interval.filter(|_| {
            matches!(
                thermal_state,
                ThermalState::Critical | ThermalState::Serious
            )
        }),
    ]
    .into_iter()
    .flatten()
    .max()
}

impl InputRateTracker {
    fn new(now: Instant) -> Self {
        Self {
            timestamps: Vec::new(),
            window: Duration::from_millis(100),
            inputs_per_second: 60,
            sustain_until: now,
            sustain_duration: Duration::from_secs(1),
        }
    }

    fn record_input(&mut self, now: Instant) {
        self.timestamps.push(now);
        self.prune_old_timestamps(now);

        let min_events = self.inputs_per_second as u128 * self.window.as_millis() / 1000;
        if self.timestamps.len() as u128 >= min_events {
            self.sustain_until = now + self.sustain_duration;
        }
    }

    fn is_high_rate(&self, now: Instant) -> bool {
        now < self.sustain_until
    }

    fn prune_old_timestamps(&mut self, now: Instant) {
        self.timestamps
            .retain(|&t| now.duration_since(t) <= self.window);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DrawPhase {
    None,
    Prepaint,
    Paint,
    Focus,
}

pub(crate) const PENDING_INPUT_TIMEOUT: Duration = Duration::from_secs(1);

/// Pending input for a potential multi-stroke key binding.
pub struct PendingInputStatus<'a> {
    keystrokes: &'a [Keystroke],
    timeout: Option<PendingInputTimeoutStatus>,
}

impl<'a> PendingInputStatus<'a> {
    /// Returns the keystrokes entered so far.
    pub fn keystrokes(&self) -> &'a [Keystroke] {
        self.keystrokes
    }

    /// Returns the timeout state for flushing this input, if it needs a timeout.
    pub fn timeout(&self) -> Option<PendingInputTimeoutStatus> {
        self.timeout
    }
}

/// The timeout state for pending input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PendingInputTimeoutStatus {
    duration: Duration,
    remaining: Duration,
    started_at: Option<Instant>,
    paused: bool,
}

impl PendingInputTimeoutStatus {
    /// Returns the full timeout duration.
    pub fn duration(&self) -> Duration {
        self.duration
    }

    /// Returns the duration remaining before pending input is flushed.
    pub fn remaining(&self, cx: &App) -> Duration {
        self.started_at
            .map(|started_at| {
                self.remaining
                    .saturating_sub(cx.background_executor().now() - started_at)
            })
            .unwrap_or(self.remaining)
    }

    /// Returns whether the timeout is paused.
    pub fn is_paused(&self) -> bool {
        self.paused
    }
}

#[derive(Debug)]
struct PendingInputTimeout {
    duration: Duration,
    remaining: Duration,
    state: PendingInputTimeoutState,
}

#[derive(Debug)]
enum PendingInputTimeoutState {
    Running { started_at: Instant, task: Task<()> },
    Paused { pause: PendingInputTimeoutPause },
}

#[derive(Debug)]
struct PendingInputTimeoutPause {
    owner_id: EntityId,
    _release_subscription: Subscription,
}

impl PendingInputTimeout {
    fn is_paused(&self) -> bool {
        matches!(&self.state, PendingInputTimeoutState::Paused { .. })
    }

    fn pause(&mut self, pause: PendingInputTimeoutPause, now: Instant) -> bool {
        match std::mem::replace(&mut self.state, PendingInputTimeoutState::Paused { pause }) {
            PendingInputTimeoutState::Running { started_at, task } => {
                self.remaining = self.remaining.saturating_sub(now - started_at);
                drop(task);
                true
            }
            previous_state @ PendingInputTimeoutState::Paused { .. } => {
                self.state = previous_state;
                false
            }
        }
    }

    fn pause_owner_id(&self) -> Option<EntityId> {
        match &self.state {
            PendingInputTimeoutState::Running { .. } => None,
            PendingInputTimeoutState::Paused { pause } => Some(pause.owner_id),
        }
    }

    fn resume(&mut self, owner_id: EntityId, started_at: Instant, task: Task<()>) -> bool {
        match std::mem::replace(
            &mut self.state,
            PendingInputTimeoutState::Running { started_at, task },
        ) {
            PendingInputTimeoutState::Paused { pause } if pause.owner_id == owner_id => true,
            previous_state @ (PendingInputTimeoutState::Running { .. }
            | PendingInputTimeoutState::Paused { .. }) => {
                self.state = previous_state;
                false
            }
        }
    }

    fn reset_duration(&mut self, duration: Duration) {
        self.duration = duration;
        self.remaining = duration;
    }

    fn status(&self) -> PendingInputTimeoutStatus {
        let (started_at, paused) = match &self.state {
            PendingInputTimeoutState::Running { started_at, .. } => (Some(*started_at), false),
            PendingInputTimeoutState::Paused { .. } => (None, true),
        };
        PendingInputTimeoutStatus {
            duration: self.duration,
            remaining: self.remaining,
            started_at,
            paused,
        }
    }
}

#[derive(Default, Debug)]
struct PendingInput {
    keystrokes: SmallVec<[Keystroke; 1]>,
    focus: Option<FocusId>,
    timeout: Option<PendingInputTimeout>,
}

pub(crate) struct ElementStateBox {
    pub(crate) inner: Box<dyn Any>,
    #[cfg(debug_assertions)]
    pub(crate) type_name: &'static str,
}

fn default_bounds(
    active_window_bounds: Option<WindowBounds>,
    display: Option<&dyn PlatformDisplay>,
) -> WindowBounds {
    const CASCADE_OFFSET: f32 = 25.0;

    let default_placement = || Bounds::new(point(px(0.), px(0.)), DEFAULT_WINDOW_SIZE);

    // Use visible_bounds to exclude taskbar/dock areas
    let display_bounds = display
        .map(|d| d.visible_bounds())
        .unwrap_or_else(default_placement);

    let (
        Bounds {
            origin: base_origin,
            size: base_size,
        },
        window_bounds_ctor,
    ): (_, fn(Bounds<Pixels>) -> WindowBounds) = match active_window_bounds {
        Some(bounds) => match bounds {
            WindowBounds::Windowed(bounds) => (bounds, WindowBounds::Windowed),
            WindowBounds::Maximized(bounds) => (bounds, WindowBounds::Maximized),
            WindowBounds::Fullscreen(bounds) => (bounds, WindowBounds::Fullscreen),
        },
        None => (
            display
                .map(|d| d.default_bounds())
                .unwrap_or_else(default_placement),
            WindowBounds::Windowed,
        ),
    };

    let cascade_offset = point(px(CASCADE_OFFSET), px(CASCADE_OFFSET));
    let proposed_origin = base_origin + cascade_offset;
    let proposed_bounds = Bounds::new(proposed_origin, base_size);

    let display_right = display_bounds.origin.x + display_bounds.size.width;
    let display_bottom = display_bounds.origin.y + display_bounds.size.height;
    let window_right = proposed_bounds.origin.x + proposed_bounds.size.width;
    let window_bottom = proposed_bounds.origin.y + proposed_bounds.size.height;

    let fits_horizontally = window_right <= display_right;
    let fits_vertically = window_bottom <= display_bottom;

    let final_origin = match (fits_horizontally, fits_vertically) {
        (true, true) => proposed_origin,
        (false, true) => point(display_bounds.origin.x, base_origin.y),
        (true, false) => point(base_origin.x, display_bounds.origin.y),
        (false, false) => display_bounds.origin,
    };
    window_bounds_ctor(Bounds::new(final_origin, base_size))
}

impl Window {
    pub(crate) fn new(
        handle: AnyWindowHandle,
        options: WindowOptions,
        cx: &mut App,
    ) -> Result<Self> {
        let WindowOptions {
            window_bounds,
            titlebar,
            focus,
            show,
            kind,
            is_movable,
            app_owns_titlebar_drag,
            frame_interval,
            inactive_frame_interval,
            low_power_frame_interval,
            thermal_frame_interval,
            is_resizable,
            is_minimizable,
            display_id,
            window_background,
            app_id,
            window_min_size,
            #[cfg_attr(
                not(any(target_os = "linux", target_os = "freebsd")),
                allow(unused_variables)
            )]
            window_decorations,
            #[cfg_attr(
                not(any(target_os = "linux", target_os = "freebsd")),
                allow(unused_variables)
            )]
            icon,
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            tabbing_identifier,
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            use_display_p3,
        } = options;

        let initial_window_title = titlebar
            .as_ref()
            .and_then(|titlebar| titlebar.title.clone());

        // Explicit bounds only make sense on the display they were computed for.
        let active_window = cx
            .active_window()
            .filter(|_| window_bounds.is_none())
            .and_then(|handle| cx.windows.get(handle.window_id())?.as_deref());
        let target_display_id = display_id.or_else(|| active_window.and_then(Window::display_id));
        let display = target_display_id
            .and_then(|display_id| cx.find_display(display_id))
            .or_else(|| cx.primary_display());
        let display_id = display
            .as_ref()
            .map(|display| display.id())
            .or(target_display_id);
        let window_bounds = window_bounds.unwrap_or_else(|| {
            let active_window_bounds = active_window
                .filter(|window| window.display_id() == display_id)
                .map(Window::window_bounds);
            default_bounds(active_window_bounds, display.as_deref())
        });
        let mut platform_window = cx.platform.open_window(
            handle,
            WindowParams {
                window_bounds,
                titlebar,
                kind,
                is_movable,
                app_owns_titlebar_drag,
                is_resizable,
                is_minimizable,
                focus,
                show,
                display_id,
                window_min_size,
                app_id: app_id.clone(),
                icon,
                #[cfg(target_os = "macos")]
                tabbing_identifier,
                #[cfg(target_os = "macos")]
                use_display_p3,
            },
        )?;

        #[cfg(target_os = "macos")]
        {
            SystemWindowTabController::init_visible(cx, platform_window.tab_bar_visible());
            if let Some(tabs) = platform_window.tabbed_windows() {
                SystemWindowTabController::add_tab(cx, handle.window_id(), tabs);
            }
        }

        let display_id = platform_window.display().map(|display| display.id());
        let sprite_atlas = platform_window.sprite_atlas();
        let mouse_position = platform_window.mouse_position();
        let modifiers = platform_window.modifiers();
        let capslock = platform_window.capslock();
        let content_size = platform_window.content_size();
        let scale_factor = platform_window.scale_factor();
        let appearance = platform_window.appearance();
        let text_system = Rc::new(WindowTextSystem::new(cx.text_system().clone()));
        #[cfg(feature = "profiler")]
        let clock = cx.background_executor().clock();
        let invalidator = WindowInvalidator::new(handle.window_id());
        let active = Rc::new(Cell::new(platform_window.is_active()));
        let visibility = platform_window.visibility();
        #[cfg(feature = "profiler")]
        profiler::journal::record_window_visibility(handle.window_id(), visibility);
        let hovered = Rc::new(Cell::new(platform_window.is_hovered()));
        let needs_present = Rc::new(Cell::new(false));
        let scene_animation_interval = Rc::new(Cell::new(None::<Duration>));
        let next_frame_callbacks: Rc<RefCell<Vec<FrameCallback>>> = Default::default();
        let input_rate_tracker = Rc::new(RefCell::new(InputRateTracker::new(
            cx.background_executor().now(),
        )));

        #[cfg(any(target_os = "linux", target_os = "freebsd"))]
        platform_window
            .request_decorations(window_decorations.unwrap_or(WindowDecorations::Server));
        platform_window.set_background_appearance(window_background);

        let accessibility_force_disabled = cx.accessibility_force_disabled;
        let can_use_subpixel_rendering = can_use_subpixel_rendering(platform_window.as_ref());
        let a11y_active_flag = Arc::new(AtomicBool::new(false));

        #[cfg(not(target_family = "wasm"))]
        if !accessibility_force_disabled {
            use std::sync::atomic::Ordering::SeqCst;

            let mut initial_root_node = accesskit::Node::new(accesskit::Role::Window);
            if let Some(title) = &initial_window_title {
                initial_root_node.set_label(title.to_string());
            }
            let initial_tree = accesskit::TreeUpdate {
                nodes: vec![(ROOT_NODE_ID, initial_root_node)],
                tree: Some(accesskit::TreeInfo::new(ROOT_NODE_ID)),
                tree_id: accesskit::TreeId::ROOT,
                focus: ROOT_NODE_ID,
            };
            let (activation_sender, activation_receiver) = async_channel::unbounded::<()>();
            let (deactivation_sender, deactivation_receiver) = async_channel::unbounded::<()>();
            let (action_sender, action_receiver) =
                async_channel::unbounded::<accesskit::ActionRequest>();

            platform_window.a11y_init(crate::A11yCallbacks {
                activation: {
                    let active_flag = a11y_active_flag.clone();
                    Box::new(move || {
                        log::info!("Accessibility activated");
                        active_flag.store(true, SeqCst);
                        activation_sender
                            .send_blocking(())
                            .with_context(|| {
                                format!(
                                    "queuing accessibility activation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                        Some(initial_tree.clone())
                    })
                },
                action: Box::new(move |request| {
                    action_sender
                        .send_blocking(request)
                        .with_context(|| {
                            format!(
                                "queuing accessibility action for window {:?}",
                                handle.window_id()
                            )
                        })
                        .log_err();
                }),
                deactivation: {
                    let active_flag = a11y_active_flag.clone();
                    Box::new(move || {
                        log::info!("Accessibility deactivated");
                        active_flag.store(false, SeqCst);
                        deactivation_sender
                            .send_blocking(())
                            .with_context(|| {
                                format!(
                                    "queuing accessibility deactivation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    })
                },
            });
            platform_window.a11y_update_window_bounds();

            // A11y can be activated at any time, and so we cannot compute a
            // correct `TreeUpdate` on-demand. When this happens, we return a
            // default empty `TreeUpdate`.
            //
            // So we force a new frame, which will then send a correct `TreeUpdate`.
            let mut async_cx = cx.to_async();
            cx.foreground_executor()
                .spawn(async move {
                    while activation_receiver.recv().await.is_ok() {
                        handle
                            .update(&mut async_cx, |_, window, _| window.refresh())
                            .with_context(|| {
                                format!(
                                    "handling accessibility activation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    }
                })
                .detach();

            let mut async_cx = cx.to_async();
            cx.foreground_executor()
                .spawn(async move {
                    while deactivation_receiver.recv().await.is_ok() {
                        handle
                            .update(&mut async_cx, |_, window, _| window.refresh())
                            .with_context(|| {
                                format!(
                                    "handling accessibility deactivation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    }
                })
                .detach();

            let mut async_cx = cx.to_async();
            cx.foreground_executor()
                .spawn(async move {
                    while let Ok(request) = action_receiver.recv().await {
                        handle
                            .update(&mut async_cx, |_, window, cx| {
                                window.handle_a11y_action(request, cx);
                            })
                            .with_context(|| {
                                format!(
                                    "handling accessibility action for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    }
                })
                .detach();
        }

        platform_window.on_close(Box::new({
            let window_id = handle.window_id();
            let cx = cx.to_async();
            move || {
                // Native destruction can re-enter while the app is borrowed.
                // Schedule both operations without borrowing the app here.
                cx.spawn(async move |cx| {
                    cx.update(|cx| {
                        // App-driven closure may already have removed the window.
                        if cx.windows.contains_key(window_id) {
                            handle
                                .update(cx, |_, window, _| window.remove_window())
                                .with_context(|| format!("handling close for window {window_id:?}"))
                                .log_err();
                        }
                        #[cfg(target_os = "macos")]
                        SystemWindowTabController::remove_tab(cx, window_id);
                    });
                })
                .detach();
            }
        }));
        let presents_to_hold_refresh_rate = platform_window.presents_to_hold_refresh_rate();
        platform_window.on_request_frame(Box::new({
            let mut cx = cx.to_async();
            let invalidator = invalidator.clone();
            let active = active.clone();
            let needs_present = needs_present.clone();
            let scene_animation_interval = scene_animation_interval.clone();
            let next_frame_callbacks = next_frame_callbacks.clone();
            let input_rate_tracker = input_rate_tracker.clone();
            let mut deferred_force_render = false;
            let mut frame_pacer = FramePacer::default();
            #[cfg(feature = "profiler")]
            let clock = clock.clone();
            move |request_frame_options| {
                let _frame_stats_tick =
                    crate::frame_stats::Tick::begin(request_frame_options.signal_source);
                #[cfg(feature = "profiler")]
                let (_foreground_turn, window_id) = {
                    let foreground_turn = profiler::journal::foreground_turn();
                    let window_id = handle.window_id();
                    profiler::journal::record_platform_signal(profiler::journal::PlatformSignal {
                        window_id,
                        signal_at: request_frame_options.signal_at,
                        handled_at: clock.now(),
                        source: request_frame_options.signal_source,
                    });
                    (foreground_turn, window_id)
                };
                // This must be checked before accessing App: if this request
                // arrived re-entrantly while a draw is on this thread's stack
                // (e.g. via a nested message pump in the Windows window
                // procedure), drawing would nest draws, and even touching the
                // App would panic on its already-mutable borrow. Request another
                // frame without borrowing App: the platform may already have
                // validated the paint region. Preserve force_render so the
                // deferred frame still bypasses the view cache.
                //
                // Returning here skips `complete_frame`, which on Wayland would
                // stall the window's frame callbacks (no `surface.commit()`) —
                // but calling it would hit the App borrow panic above, and this
                // branch is unreachable there in practice: only Windows pumps
                // platform events (and thus requests frames) mid-draw.
                if draw_in_progress() {
                    log::debug!("deferring re-entrant window draw request");
                    deferred_force_render |= request_frame_options.force_render;
                    invalidator.wake_platform();
                    #[cfg(feature = "profiler")]
                    profiler::journal::record_reentrant_frame_skipped(window_id, clock.now());
                    return;
                }
                // Take the deferred flag first: `||` short-circuits, and leaving
                // the flag set when this request already forces a render would
                // force a second, redundant render on the next frame.
                let force_render =
                    mem::take(&mut deferred_force_render) || request_frame_options.force_render;

                let power_state = handle
                    .update(&mut cx, |_, _window, cx| {
                        #[cfg(feature = "profiler")]
                        _window.record_deferred_present();
                        (cx.thermal_state(), cx.power_mode())
                    })
                    .with_context(|| {
                        format!(
                            "reading power state for frame request for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();

                // Keep presenting briefly after high-rate input to prevent display
                // underclocking, but subject to the same power limits as redraws. Only platforms
                // where presenting an unchanged frame holds the refresh rate present for it.
                let now = cx.background_executor().now();
                let high_rate_input = input_rate_tracker.borrow().is_high_rate(now);
                let present_for_input = presents_to_hold_refresh_rate && high_rate_input;
                let has_next_frame_callbacks = !next_frame_callbacks.borrow().is_empty();
                let has_demand_besides_animation = invalidator.is_dirty()
                    || force_render
                    || has_next_frame_callbacks
                    || request_frame_options.require_presentation
                    || needs_present.get()
                    || present_for_input;
                let has_frame_demand =
                    has_demand_besides_animation || scene_animation_interval.get().is_some();

                // A scene already built but not yet presented (for example,
                // deferred while waiting for a drawable) bypasses throttling so
                // it reaches the screen as soon as the platform can present it.
                let should_throttle =
                    !request_frame_options.require_presentation && !needs_present.get();
                let inactive_without_high_rate_input = should_throttle
                    && !request_frame_options.bypass_inactive_throttling
                    && !active.get()
                    && !high_rate_input;
                let (thermal_state, power_mode) =
                    power_state.unwrap_or((ThermalState::Nominal, crate::PowerMode::Unknown));
                let min_frame_interval = minimum_frame_interval(
                    should_throttle,
                    inactive_without_high_rate_input,
                    inactive_frame_interval,
                    low_power_frame_interval,
                    thermal_frame_interval,
                    thermal_state,
                    power_mode,
                )
                .max(frame_interval.filter(|_| should_throttle));
                let animation_frame_interval = scene_animation_interval
                    .get()
                    .filter(|interval| !has_demand_besides_animation && !interval.is_zero());
                let min_frame_interval = min_frame_interval.max(animation_frame_interval);

                // Idle display-link ticks must neither consume a frame slot nor
                // wake a demand-driven frame source.
                if has_frame_demand && frame_pacer.should_defer(now, min_frame_interval) {
                    // Don't lose a pending forced render to throttling.
                    deferred_force_render |= force_render;
                    // Deferred by throttling: ask demand-driven platforms to retry.
                    handle
                        .update(&mut cx, |_, window, _| {
                            // Animation limits only apply without other demand,
                            // so no input or invalidation waits on them.
                            #[cfg(feature = "profiler")]
                            if animation_frame_interval.is_none()
                                || animation_frame_interval != min_frame_interval
                            {
                                window.window_profiler.record_frame_throttled();
                            }
                            window.platform_window.schedule_frame();
                        })
                        .with_context(|| {
                            format!(
                                "rescheduling throttled frame for window {:?}",
                                handle.window_id()
                            )
                        })
                        .log_err();
                    // The demand is still unserved; platforms that stop
                    // requesting frames for idle windows need a wakeup to retry.
                    invalidator.wake_platform();
                    #[cfg(feature = "profiler")]
                    profiler::journal::record_frame_skipped(
                        window_id,
                        clock.now(),
                        if animation_frame_interval.is_some()
                            && animation_frame_interval == min_frame_interval
                        {
                            profiler::journal::FrameSkipReason::AnimationFrameRateLimit
                        } else if frame_interval == min_frame_interval {
                            profiler::journal::FrameSkipReason::FrameRateLimit
                        } else if inactive_without_high_rate_input
                            && inactive_frame_interval == min_frame_interval
                        {
                            profiler::journal::FrameSkipReason::InactiveFrameRateLimit
                        } else if power_mode == crate::PowerMode::LowPower
                            && low_power_frame_interval == min_frame_interval
                        {
                            profiler::journal::FrameSkipReason::LowPowerFrameRateLimit
                        } else {
                            profiler::journal::FrameSkipReason::ThermalFrameRateLimit
                        },
                    );
                    return;
                }

                let pending_next_frame_callbacks = next_frame_callbacks.take();
                if !pending_next_frame_callbacks.is_empty() {
                    let callbacks_start = crate::frame_stats::start();
                    handle
                        .update(&mut cx, |_, window, cx| {
                            for callback in pending_next_frame_callbacks {
                                callback(window, cx);
                            }
                        })
                        .with_context(|| {
                            format!(
                                "running next-frame callbacks for window {:?}",
                                handle.window_id()
                            )
                        })
                        .log_err();
                    crate::frame_stats::record(
                        crate::frame_stats::Phase::Callbacks,
                        callbacks_start,
                    );
                }

                let should_draw = invalidator.is_dirty() || force_render;
                let should_present = request_frame_options.require_presentation
                    || needs_present.get()
                    || scene_animation_interval.get().is_some()
                    || present_for_input;
                let mut draw_outcome = None;
                if should_draw {
                    measure("frame duration", || {
                        handle
                            .update(&mut cx, |_, window, cx| {
                                #[cfg(feature = "profiler")]
                                window
                                    .window_profiler
                                    .record_frame_signal(request_frame_options.signal_at);
                                if force_render {
                                    // Bypass cached view reuse so we don't replay stale
                                    // atlas tile references after a GPU device recovery.
                                    window.refresh();
                                }
                                let draw_start = crate::frame_stats::start();
                                let arena_clear_needed = window.draw(cx);
                                crate::frame_stats::record(
                                    crate::frame_stats::Phase::Draw,
                                    draw_start,
                                );
                                crate::frame_stats::mark_drawn();
                                window.advance_scene_animations(cx);
                                draw_outcome = Some(window.present());
                                window.arm_idle_gpu_release(cx);
                                arena_clear_needed.clear(cx);
                            })
                            .with_context(|| {
                                format!(
                                    "drawing and presenting frame for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    })
                } else if should_present {
                    handle
                        .update(&mut cx, |_, window, cx| {
                            window.advance_scene_animations(cx);
                            draw_outcome = Some(window.present());
                            window.arm_idle_gpu_release(cx);
                        })
                        .with_context(|| {
                            format!("presenting frame for window {:?}", handle.window_id())
                        })
                        .log_err();
                }

                handle
                    .update(&mut cx, |_, window, _| {
                        if window.invalidator.is_dirty()
                            || !window.next_frame_callbacks.borrow().is_empty()
                            || window.scene_animation_interval.get().is_some()
                            || window.needs_present.get()
                        {
                            window.platform_window.schedule_frame();
                        }
                    })
                    .with_context(|| {
                        format!(
                            "scheduling follow-up frame for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();

                // Platforms that stop requesting frames for idle windows only
                // deliver another request after a wakeup. If demand remains
                // after this frame (the window was re-invalidated mid-draw,
                // presentation was deferred, or animations scheduled next-frame
                // callbacks), re-arm the frame source explicitly.
                if invalidator.is_dirty()
                    || !next_frame_callbacks.borrow().is_empty()
                    || scene_animation_interval.get().is_some()
                    || needs_present.get()
                {
                    invalidator.wake_platform();
                }
                #[cfg(feature = "profiler")]
                if !should_draw && !matches!(draw_outcome, Some(crate::DrawOutcome::Deferred)) {
                    profiler::journal::record_frame_skipped(
                        window_id,
                        clock.now(),
                        profiler::journal::FrameSkipReason::NoRenderNeeded,
                    );
                }
                #[cfg(not(feature = "profiler"))]
                let _ = draw_outcome;
            }
        }));
        invalidator.set_platform_waker(platform_window.frame_waker());
        platform_window.on_visual_viewport_changed(Box::new({
            let mut cx = cx.to_async();
            move || {
                handle
                    .update(&mut cx, |_, window, _| window.refresh())
                    .with_context(|| {
                        format!(
                            "handling visual viewport change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_insets_changed(Box::new({
            let mut cx = cx.to_async();
            move |_| {
                handle
                    .update(&mut cx, |_, window, _| window.refresh())
                    .with_context(|| {
                        format!("handling insets change for window {:?}", handle.window_id())
                    })
                    .log_err();
            }
        }));
        platform_window.on_resize(Box::new({
            let mut cx = cx.to_async();
            move |_, _| {
                handle
                    .update(&mut cx, |_, window, cx| window.bounds_changed(cx))
                    .with_context(|| format!("handling resize for window {:?}", handle.window_id()))
                    .log_err();
            }
        }));
        platform_window.on_moved(Box::new({
            let mut cx = cx.to_async();
            move || {
                handle
                    .update(&mut cx, |_, window, cx| window.bounds_changed(cx))
                    .with_context(|| format!("handling move for window {:?}", handle.window_id()))
                    .log_err();
            }
        }));
        platform_window.on_display_changed(Box::new({
            let cx = cx.to_async();
            move || cx.update(|cx| Window::display_changed(handle, cx))
        }));
        platform_window.on_appearance_changed(Box::new({
            let cx = cx.to_async();
            let foreground_executor = cx.foreground_executor().clone();
            move || {
                let mut cx = cx.clone();
                // Defer the update because changing the AppKit appearance may
                // synchronously invoke this callback while App is already borrowed.
                foreground_executor
                    .spawn(async move {
                        handle
                            .update(&mut cx, |_, window, cx| window.appearance_changed(cx))
                            .with_context(|| {
                                format!(
                                    "handling appearance change for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    })
                    .detach();
            }
        }));
        platform_window.on_button_layout_changed(Box::new({
            let mut cx = cx.to_async();
            move || {
                handle
                    .update(&mut cx, |_, window, cx| window.button_layout_changed(cx))
                    .with_context(|| {
                        format!(
                            "handling button layout change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_active_status_change(Box::new({
            let mut cx = cx.to_async();
            move |active| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.active.set(active);
                        #[cfg(target_os = "macos")]
                        if active && let Some(tabs) = window.platform_window.tabbed_windows() {
                            SystemWindowTabController::sync_tab_group(cx, tabs);
                        }
                        window.modifiers = window.platform_window.modifiers();
                        window.capslock = window.platform_window.capslock();
                        window.pending_modifier.reset(window.modifiers);
                        window
                            .activation_observers
                            .clone()
                            .retain(|callback| callback(window, cx));

                        window.bounds_changed(cx);
                        window.refresh();

                        #[cfg(target_os = "macos")]
                        SystemWindowTabController::update_last_active(cx, window.handle.id);
                    })
                    .with_context(|| {
                        format!(
                            "handling active status change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_visibility_change(Box::new({
            let mut cx = cx.to_async();
            move |_| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.refresh_visibility(cx);
                    })
                    .with_context(|| {
                        format!(
                            "handling visibility change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_hover_status_change(Box::new({
            let mut cx = cx.to_async();
            move |active| {
                handle
                    .update(&mut cx, |_, window, _| {
                        window.hovered.set(active);
                        window.refresh();
                    })
                    .with_context(|| {
                        format!(
                            "handling hover status change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_input({
            let mut cx = cx.to_async();
            Box::new(move |event| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        let event = window.unzoomed_input(event);
                        window.dispatch_event(event, cx)
                    })
                    .with_context(|| {
                        format!("dispatching input for window {:?}", handle.window_id())
                    })
                    .log_err()
                    .unwrap_or(DispatchEventResult::default())
            })
        });
        platform_window.on_hit_test_window_control({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, window, _cx| {
                        for (area, hitbox_id) in &window.rendered_frame.window_control_hitboxes {
                            if window.mouse_hit_test.ids.contains(hitbox_id) {
                                return Some(*area);
                            }
                        }
                        None
                    })
                    .with_context(|| {
                        format!(
                            "hit-testing window controls for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err()
                    .unwrap_or(None)
            })
        });
        platform_window.on_hit_test_native_view({
            let mut cx = cx.to_async();
            Box::new(move |position| {
                // The platform can ask while this window is already being
                // updated, in which case the event stays with GPUI.
                handle
                    .update(&mut cx, |_, window, _| {
                        window.hit_test_native_view(position / window.zoom.factor)
                    })
                    .ok()
                    .flatten()
            })
        });
        platform_window.on_key_down_before_native_view({
            let mut cx = cx.to_async();
            Box::new(move |event| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.dispatch_key_down_before_native_view(event, cx)
                    })
                    .unwrap_or(false)
            })
        });
        platform_window.on_native_view_focused({
            let mut cx = cx.to_async();
            Box::new(move |id| {
                handle
                    .update(&mut cx, |_, window, cx| window.focus_native_view(id, cx))
                    .with_context(|| {
                        format!("focusing a native view in window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });
        #[cfg(target_os = "macos")]
        Self::register_tab_callbacks(platform_window.as_ref(), handle, cx);

        if let Some(app_id) = app_id {
            platform_window.set_app_id(&app_id);
        }

        #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "x11"))]
        platform_window.map_window().unwrap();

        Ok(Window {
            handle,
            invalidator,
            removed: false,
            platform_window,
            display_id,
            display_observers: SingleSubscriberSet::new(),
            is_resizable,
            is_minimizable,
            sprite_atlas,
            image_atlas_cache: WindowImageAtlasCache::new(MAX_INACTIVE_IMAGE_ATLAS_BYTES),
            last_atlas_scale_factor: scale_factor,
            text_system,
            glyph_cache: WindowGlyphCache::new(),
            text_rendering_mode: cx.text_rendering_mode.clone(),
            can_use_subpixel_rendering,
            rem_size: px(16.),
            rem_size_override_stack: SmallVec::new(),
            viewport_size: content_size,
            zoom: zoom::Zoom::default(),
            snapping: snapping::Snapping::default(),
            backdrops: effects::Backdrops::default(),
            movable_clip: None,
            islands: island::Islands::default(),
            layout_engine: Some(TaffyLayoutEngine::new()),
            prepaint_layout_id: None,
            root: None,
            root_replay: RootReplay::default(),
            element_id_stack: ElementIdStack::default(),
            text_style_stack: Vec::new(),
            rendered_entity_stack: Vec::new(),
            element_offset_stack: Vec::new(),
            content_mask_stack: Vec::new(),
            element_opacity: 1.0,
            prepaint_group_hover: SmallVec::new(),
            requested_autoscroll: None,
            last_text_input_configuration: None,
            focused_text_input: None,
            rendered_frame: Frame::new(DispatchTree::new(cx.keymap.clone(), cx.actions.clone())),
            freed_records: FreedRecords::default(),
            next_frame_callbacks,
            next_hitbox_id: HitboxId::FIRST,
            native_views: Vec::new(),
            next_native_view_id: NativeViewId::FIRST,
            next_tooltip_id: TooltipId::default(),
            tooltip_bounds: None,
            dirty_views: FxHashSet::default(),
            asked_views: FxHashSet::default(),
            asked_draw: true,
            models_changed: false,
            focus_listeners: SingleSubscriberSet::new(),
            focus_lost_listeners: SingleSubscriberSet::new(),
            focus_lost_path: SmallVec::new(),
            default_prevented: true,
            mouse_position,
            mouse_hit_test: HitTest::default(),
            pointer_left: false,
            scrolled_at: None,
            modifiers,
            capslock,
            scale_factor,
            bounds_observers: SingleSubscriberSet::new(),
            appearance,
            appearance_observers: SingleSubscriberSet::new(),
            button_layout_observers: SingleSubscriberSet::new(),
            active,
            visibility,
            visibility_observers: SingleSubscriberSet::new(),
            hovered,
            needs_present,
            idle_gpu_release: pacing::IdleGpuRelease::new(cx),
            scene_animation_interval,
            input_rate_tracker,
            #[cfg(feature = "profiler")]
            window_profiler: profiler::WindowProfiler::with_clock(handle.window_id(), clock)?,
            #[cfg(feature = "profiler")]
            pending_present: None,
            last_input_modality: InputModality::Mouse,
            touch_gestures: TouchGestureRecognizer::new(
                cx.platform
                    .gestures()
                    .map_or_else(GestureTuning::default, |gestures| gestures.tuning()),
            ),
            scroll_coast: cx.platform.coasts_scrolls().then(ScrollCoast::new),
            touch_prediction_enabled: true,
            long_press_timer: None,
            long_press_capture: None,
            refreshing: false,
            activation_observers: SingleSubscriberSet::new(),
            focus: None,
            focus_enabled: true,
            focus_generation: FocusGeneration::INITIAL,
            pending_input: None,
            pending_modifier: ModifierState::default(),
            pending_input_observers: SingleSubscriberSet::new(),
            prompt: None,
            client_inset: None,
            image_cache_stack: Vec::new(),
            captured_hitbox: None,
            #[cfg(any(feature = "inspector", debug_assertions))]
            inspector: None,
            #[cfg(feature = "profiler")]
            debug_frame_overlay: crate::debug_overlay::DebugFrameOverlay::new(),
            a11y: A11y::new(
                a11y_active_flag,
                accessibility_force_disabled,
                initial_window_title,
            ),
        })
    }

    #[cfg(target_os = "macos")]
    fn register_tab_callbacks(platform: &dyn PlatformWindow, handle: AnyWindowHandle, cx: &App) {
        let callback = |operation: &'static str, action: fn(&mut Window, &mut App)| {
            let cx = cx.to_async();
            Box::new(move || {
                cx.spawn(async move |cx| {
                    handle
                        .update(cx, |_, window, cx| action(window, cx))
                        .with_context(|| format!("{operation} for window {:?}", handle.window_id()))
                        .log_err();
                })
                .detach();
            })
        };
        platform.on_move_tab_to_new_window(callback("moving tab to new window", |window, cx| {
            SystemWindowTabController::move_tab_to_new_window(cx, window.handle.id);
        }));
        platform.on_merge_all_windows(callback("merging all windows", |window, cx| {
            SystemWindowTabController::merge_all_windows(cx, window.handle.id);
        }));
        platform.on_select_next_tab(callback("selecting next tab", |window, cx| {
            SystemWindowTabController::select_next_tab(cx, window.handle.id);
        }));
        platform.on_select_previous_tab(callback("selecting previous tab", |window, cx| {
            SystemWindowTabController::select_previous_tab(cx, window.handle.id);
        }));
        platform.on_toggle_tab_bar(callback("toggling tab bar", |window, cx| {
            SystemWindowTabController::set_visible(cx, window.platform_window.tab_bar_visible());
        }));
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[expect(missing_docs)]
pub struct DispatchEventResult {
    pub propagate: bool,
    pub default_prevented: bool,
}

impl Window {
    pub(crate) fn was_view_rendered(&self, view_id: EntityId) -> bool {
        self.rendered_frame
            .dispatch_tree
            .view_path_reversed(view_id, |_| false)
            .next()
            .is_some()
    }

    fn mark_view_dirty(&mut self, view_id: EntityId) {
        #[cfg(feature = "profiler")]
        self.debug_frame_overlay.note_notified(view_id);
        self.dirty_views.extend(
            self.rendered_frame
                .dispatch_tree
                .view_path_reversed(view_id, |node| self.islands.stand_at(node)),
        );
    }

    pub(crate) fn refresh_visibility(&mut self, cx: &mut App) {
        let visibility = self.platform_window.visibility();
        if self.visibility != visibility {
            self.visibility = visibility;
            #[cfg(feature = "profiler")]
            profiler::journal::record_window_visibility(self.handle.window_id(), visibility);
            self.visibility_observers
                .clone()
                .retain(|callback| callback(visibility, self, cx));
        }
        #[cfg(feature = "profiler")]
        if self.invalidator.is_dirty() || self.needs_present.get() {
            profiler::journal::record_frame_pending(
                self.handle.window_id(),
                self.window_profiler.now(),
            );
        }
    }

    /// This window's part of [`App::debug_state`].
    ///
    /// Values GPUI caches are reported next to what the platform reports now,
    /// so a stale cache shows up as a mismatch.
    pub(crate) fn debug_state(&self) -> serde_json::Value {
        let platform_window = &self.platform_window;
        serde_json::json!({
            "id": self.handle.window_id().as_u64(),
            "title": platform_window.get_title(),
            "bounds": platform_window.bounds(),
            "window_bounds": format!("{:?}", platform_window.window_bounds()),
            "content_size": platform_window.content_size(),
            "viewport_size": self.viewport_size,
            "scale_factor": {
                "cached": self.scale_factor,
                "platform": platform_window.scale_factor(),
            },
            "display_id": {
                "cached": self.display_id.map(u64::from),
                "platform": platform_window.display().map(|display| u64::from(display.id())),
            },
            "active": {
                "cached": self.active.get(),
                "platform": platform_window.is_active(),
            },
            "hovered": {
                "cached": self.hovered.get(),
                "platform": platform_window.is_hovered(),
            },
            "visibility": {
                "cached": format!("{:?}", self.visibility),
                "platform": format!("{:?}", platform_window.visibility()),
            },
            "appearance": {
                "cached": format!("{:?}", self.appearance),
                "platform": format!("{:?}", platform_window.appearance()),
            },
            "is_fullscreen": platform_window.is_fullscreen(),
            "is_maximized": platform_window.is_maximized(),
            "mouse_position": {
                "cached": self.mouse_position,
                "platform": platform_window.mouse_position(),
            },
            "modifiers": {
                "cached": self.modifiers,
                "platform": platform_window.modifiers(),
            },
            "cursor_style": self.rendered_frame.cursor_style(self),
            "frame": {
                "dirty": self.invalidator.is_dirty(),
                "needs_present": self.needs_present.get(),
                "refreshing": self.refreshing,
                "next_frame_callbacks": self.next_frame_callbacks.borrow().len(),
            },
            "gpu": platform_window.gpu_specs(),
            "platform": platform_window.debug_state(),
        })
    }

    /// Whether the platform is presenting this window's frames (see
    /// [`WindowVisibility`]).
    pub fn visibility(&self) -> WindowVisibility {
        self.visibility
    }

    /// Whether frames drawn for this window will be shown.
    ///
    /// This is not the window's shown/hidden state: a shown window that is
    /// fully behind another window, minimized, or on a sleeping display is not
    /// visible here.
    pub fn is_visible(&self) -> bool {
        self.visibility.is_visible()
    }

    /// Registers a callback to be invoked when the window's visibility changes.
    pub fn observe_window_visibility(
        &self,
        mut callback: impl FnMut(WindowVisibility, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.visibility_observers
            .insert(Box::new(move |visibility, window, cx| {
                callback(visibility, window, cx);
                true
            }))
    }

    /// Registers a callback to be invoked when the window appearance changes.
    pub fn observe_window_appearance(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.appearance_observers
            .insert(Box::new(move |window, cx| {
                callback(window, cx);
                true
            }))
    }

    /// Registers a callback to be invoked when the window button layout changes.
    pub fn observe_button_layout_changed(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.button_layout_observers
            .insert(Box::new(move |window, cx| {
                callback(window, cx);
                true
            }))
    }

    /// Replaces the root entity of the window with a new one.
    pub fn replace_root<E>(
        &mut self,
        cx: &mut App,
        build_view: impl FnOnce(&mut Window, &mut Context<E>) -> E,
    ) -> Entity<E>
    where
        E: 'static + Render,
    {
        let view = cx.new(|cx| build_view(self, cx));
        self.root = Some(view.clone().into());
        self.refresh();
        view
    }

    /// Returns the root entity of the window, if it has one.
    pub fn root<E>(&self) -> Option<Option<Entity<E>>>
    where
        E: 'static + Render,
    {
        self.root
            .as_ref()
            .map(|view| view.clone().downcast::<E>().ok())
    }

    /// Obtain a handle to the window that belongs to this context.
    pub fn window_handle(&self) -> AnyWindowHandle {
        self.handle
    }

    /// Mark the window as dirty, scheduling it to be redrawn on the next frame.
    pub fn refresh(&mut self) {
        if self.invalidator.not_drawing() {
            self.invalidate_for_refresh();
        }
    }

    pub(crate) fn invalidate_for_refresh(&mut self) {
        self.refreshing = true;
        self.dirty_window();
    }

    /// How many layout nodes the last frame made rather than found, for tests.
    #[cfg(test)]
    pub(crate) fn fresh_layout_nodes(&self) -> usize {
        self.layout_engine.as_ref().unwrap().fresh_node_count()
    }

    #[cfg(test)]
    pub(crate) fn retired_queue_len(&self) -> usize {
        self.layout_engine.as_ref().unwrap().retired_queue_len()
    }

    #[cfg(test)]
    pub(crate) fn layout_slots(&self) -> usize {
        self.layout_engine.as_ref().unwrap().layout_slots()
    }

    /// Marks the window dirty without forcing cached views to render again.
    fn dirty_window(&self) {
        self.invalidator.set_dirty(
            true,
            #[cfg(feature = "profiler")]
            || self.window_profiler.now(),
        );
    }

    /// Close this window.
    pub fn remove_window(&mut self) {
        self.removed = true;
    }

    /// Accessor for the text system.
    pub fn text_system(&self) -> &Rc<WindowTextSystem> {
        &self.text_system
    }

    /// The current text style. Which is composed of all the style refinements provided to `with_text_style`.
    pub fn text_style(&self) -> TextStyle {
        let mut style = TextStyle::default();
        for refinement in &self.text_style_stack {
            style.refine(refinement);
        }
        style
    }

    /// Check if the platform window is maximized.
    ///
    /// On some platforms (namely Windows) this is different than the bounds being the size of the display
    pub fn is_maximized(&self) -> bool {
        self.platform_window.is_maximized()
    }

    /// Requests a window decoration style on X11 or Wayland.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub fn request_decorations(&self, decorations: WindowDecorations) {
        self.platform_window.request_decorations(decorations);
    }

    /// Set the exclusive zone for a layer-shell surface: how much screen space it
    /// reserves so other surfaces avoid occluding it (e.g. a panel reserving space).
    /// Positive values reserve that distance from the anchored edge, 0 lets the
    /// surface be moved out of others' exclusive zones, and -1 ignores reserved
    /// space and may extend under other surfaces. (Wayland layer-shell windows only)
    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
    pub fn set_exclusive_zone(&self, zone: Pixels) {
        // A negative zone is layer-shell's sign for ignoring other surfaces' zones, not a size.
        let zone = match zone > Pixels::ZERO {
            true => zone * self.zoom.factor,
            false => zone,
        };
        self.platform_window.set_exclusive_zone(zone);
    }

    /// Set which anchored edge a layer-shell surface's exclusive zone applies to.
    /// This is only needed to disambiguate a corner-anchored surface; otherwise the
    /// edge is deduced from the anchor. The edge must be a single edge the surface
    /// is anchored to, or it is ignored. (Wayland layer-shell windows only)
    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
    pub fn set_exclusive_edge(&self, edge: crate::layer_shell::Anchor) {
        self.platform_window.set_exclusive_edge(edge);
    }

    /// Start an interactive window resize operation if this window is resizable.
    pub fn start_window_resize(&self, edge: ResizeEdge) {
        if self.is_resizable {
            self.platform_window.start_window_resize(edge);
        }
    }

    /// Sets the window's input region, the area that receives pointer
    /// and touch input. Events outside it pass through to whatever is below the window.
    /// Supported on Wayland and X11 with the SHAPE input extension.
    ///
    /// - `Some(rects)` restricts input to the union of `rects`, in window coordinates.
    /// - `Some(&[])` is an empty region, so the window receives no pointer or touch input.
    /// - `None` resets the region to the default, so the whole window receives input again.
    pub fn set_input_region(&self, region: Option<&[Bounds<Pixels>]>) {
        match region {
            Some(rects) if self.zoom.factor != 1. => {
                let rects = rects
                    .iter()
                    .map(|rect| self.zoomed_bounds(*rect))
                    .collect::<Vec<_>>();
                self.platform_window.set_input_region(Some(&rects));
            }
            region => self.platform_window.set_input_region(region),
        }
    }

    /// Returns the [`WindowBounds`] to use when reopening this window.
    ///
    /// The bounds use the same terms as [`Self::bounds`]. On Windows, maximized
    /// and fullscreen windows report their restore frame in the logical pixels
    /// of the display they restore to. On macOS, a zoomed window reports its
    /// current frame as [`WindowBounds::Windowed`].
    pub fn window_bounds(&self) -> WindowBounds {
        self.platform_window.window_bounds()
    }

    pub(crate) fn display_id(&self) -> Option<DisplayId> {
        self.display_id
    }

    /// Returns the window bounds excluding client-side decoration insets.
    pub fn inner_window_bounds(&self) -> WindowBounds {
        self.platform_window.inner_window_bounds()
    }

    /// Encode the window's native restorable state into an opaque blob.
    /// Returns `None` on platforms without native state restoration or if encoding fails.
    pub fn native_window_state(&self) -> Option<Vec<u8>> {
        self.platform_window.native_window_state()
    }

    /// Restore the window's native state from a blob previously produced
    /// by [`Window::native_window_state`]. A no-op on platforms without native state restoration.
    pub fn restore_native_window_state(&self, state: &[u8]) {
        self.platform_window.restore_native_window_state(state);
    }

    /// Dispatch the given action on the currently focused element.
    pub fn dispatch_action(&mut self, action: Box<dyn Action>, cx: &mut App) {
        let focus_id = self.focused(cx).map(|handle| handle.id);

        let window = self.handle;
        cx.defer(move |cx| {
            window
                .update(cx, |_, window, cx| {
                    let node_id = window.focus_node_id_in_rendered_frame(focus_id);
                    window.dispatch_action_on_node(node_id, action.as_ref(), cx);
                })
                .with_context(|| format!("dispatching action for window {:?}", window.window_id()))
                .log_err();
        })
    }

    /// Schedules the given function to be run at the end of the current effect cycle, allowing entities
    /// that are currently on the stack to be returned to the app.
    pub fn defer(&self, cx: &mut App, f: impl FnOnce(&mut Window, &mut App) + 'static) {
        let handle = self.handle;
        cx.defer(move |cx| {
            handle.update(cx, |_, window, cx| f(window, cx)).ok();
        });
    }

    /// Subscribe to events emitted by a entity.
    /// The entity to which you're subscribing must implement the [`EventEmitter`] trait.
    /// The callback will be invoked a handle to the emitting entity, the event, and a window context for the current window.
    pub fn observe<T: 'static>(
        &mut self,
        observed: &Entity<T>,
        cx: &mut App,
        mut on_notify: impl FnMut(Entity<T>, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        let entity_id = observed.entity_id();
        let observed = observed.downgrade();
        let window_handle = self.handle;
        cx.new_observer(
            entity_id,
            Box::new(move |cx| {
                window_handle
                    .update(cx, |_, window, cx| {
                        if let Some(handle) = observed.upgrade() {
                            on_notify(handle, window, cx);
                            true
                        } else {
                            false
                        }
                    })
                    .unwrap_or(false)
            }),
        )
    }

    /// Subscribe to events emitted by a entity.
    /// The entity to which you're subscribing must implement the [`EventEmitter`] trait.
    /// The callback will be invoked a handle to the emitting entity, the event, and a window context for the current window.
    pub fn subscribe<Emitter, Evt>(
        &mut self,
        entity: &Entity<Emitter>,
        cx: &mut App,
        mut on_event: impl FnMut(Entity<Emitter>, &Evt, &mut Window, &mut App) + 'static,
    ) -> Subscription
    where
        Emitter: EventEmitter<Evt>,
        Evt: 'static,
    {
        let entity_id = entity.entity_id();
        let handle = entity.downgrade();
        let window_handle = self.handle;
        cx.new_subscription(
            entity_id,
            (
                TypeId::of::<Evt>(),
                Box::new(move |event, cx| {
                    window_handle
                        .update(cx, |_, window, cx| {
                            if let Some(entity) = handle.upgrade() {
                                let event = event.downcast_ref().expect("invalid event type");
                                on_event(entity, event, window, cx);
                                true
                            } else {
                                false
                            }
                        })
                        .unwrap_or(false)
                }),
            ),
        )
    }

    /// Register a callback to be invoked when the given `Entity` is released.
    pub fn observe_release<T>(
        &self,
        entity: &Entity<T>,
        cx: &mut App,
        on_release: impl FnOnce(&mut T, &mut Window, &mut App) + 'static,
    ) -> Subscription
    where
        T: 'static,
    {
        let entity_id = entity.entity_id();
        let window_handle = self.handle;
        cx.release_listeners.insert(
            entity_id,
            Box::new(move |entity, cx| {
                let entity = entity.downcast_mut().expect("invalid entity type");
                let _ = window_handle.update(cx, |_, window, cx| on_release(entity, window, cx));
            }),
        )
    }

    /// Creates an [`AsyncWindowContext`], which has a static lifetime and can be held across
    /// await points in async code.
    pub fn to_async(&self, cx: &App) -> AsyncWindowContext {
        AsyncWindowContext::new_context(cx.to_async(), self.handle)
    }

    /// Schedule the given closure to be run directly after the current frame is rendered.
    pub fn on_next_frame(&self, callback: impl FnOnce(&mut Window, &mut App) + 'static) {
        RefCell::borrow_mut(&self.next_frame_callbacks).push(Box::new(callback));
        self.platform_window.schedule_frame();
        // Next-frame callbacks create frame demand without dirtying the
        // window, so the platform's frame source must be woken explicitly.
        self.invalidator.wake_platform();
    }

    /// Lets one frame of the display go by without drawing. Called from an [`Self::on_next_frame`]
    /// callback that schedules another one, it keeps that one in step with the display, which on
    /// Wayland otherwise only follows a frame that was drawn. A tick that draws ignores it.
    pub fn skip_frame(&self) {
        self.platform_window.skip_frame();
    }

    /// Schedule a frame to be drawn on the next animation frame.
    ///
    /// This is useful for elements that need to animate continuously, such as a video player or an animated GIF.
    /// It will cause the window to redraw on the next frame, even if no other changes have occurred.
    ///
    /// If called from within a view, it will notify that view on the next frame. Otherwise, it will refresh the entire window.
    ///
    /// Callers driving purely decorative animations (spinners, pulses, and the
    /// like) should prefer [`AnimationExt::with_animation`](crate::AnimationExt::with_animation),
    /// which automatically respects [`App::reduce_motion`]. When using this
    /// method directly for decorative motion, check [`App::reduce_motion`]
    /// and skip the frame request when it is set.
    pub fn request_animation_frame(&self) {
        self.note_animation_frame();
        let entity = self.current_view();
        self.on_next_frame(move |_, cx| cx.notify(entity));
    }

    pub(crate) fn advance_scene_animations(&mut self, cx: &App) {
        let elapsed = cx.background_executor().now() - cx.synced_animation_epoch;
        self.rendered_frame.scene.advance_animations(elapsed);
    }

    /// Runs all callbacks scheduled via [`Self::on_next_frame`], returning how many ran.
    ///
    /// This only runs callbacks. Use [`crate::TestAppContext::run_frame`]
    /// to deliver a scheduled platform frame including drawing and presentation.
    #[cfg(any(test, feature = "test-support"))]
    pub fn run_next_frame_callbacks(&mut self, cx: &mut App) -> usize {
        let callbacks = self.next_frame_callbacks.take();
        let count = callbacks.len();
        for callback in callbacks {
            callback(self, cx);
        }
        count
    }

    /// Runs queued callbacks without delivering a platform frame.
    #[cfg(any(test, feature = "test-support"))]
    #[deprecated(
        since = "0.4.0",
        note = "use run_next_frame_callbacks for callbacks only, or TestAppContext::run_frame between updates for scheduled frames"
    )]
    pub fn simulate_next_frame(&mut self, cx: &mut App) -> usize {
        self.run_next_frame_callbacks(cx)
    }

    /// Spawn the future returned by the given closure on the application thread pool.
    /// The closure is provided a handle to the current window and an `AsyncWindowContext` for
    /// use within your future.
    #[track_caller]
    pub fn spawn<AsyncFn, R>(&self, cx: &App, f: AsyncFn) -> Task<R>
    where
        R: 'static,
        AsyncFn: AsyncFnOnce(&mut AsyncWindowContext) -> R + 'static,
    {
        let handle = self.handle;
        cx.spawn(async move |app| {
            let mut async_window_cx = AsyncWindowContext::new_context(app.clone(), handle);
            f(&mut async_window_cx).await
        })
    }

    /// Spawn the future returned by the given closure on the application thread
    /// pool, with the given priority. The closure is provided a handle to the
    /// current window and an `AsyncWindowContext` for use within your future.
    #[track_caller]
    pub fn spawn_with_priority<AsyncFn, R>(
        &self,
        priority: Priority,
        cx: &App,
        f: AsyncFn,
    ) -> Task<R>
    where
        R: 'static,
        AsyncFn: AsyncFnOnce(&mut AsyncWindowContext) -> R + 'static,
    {
        let handle = self.handle;
        cx.spawn_with_priority(priority, async move |app| {
            let mut async_window_cx = AsyncWindowContext::new_context(app.clone(), handle);
            f(&mut async_window_cx).await
        })
    }

    /// Notify the window that its bounds have changed.
    ///
    /// This updates internal state like `viewport_size` and `scale_factor` from
    /// the platform window, then notifies observers. Normally called automatically
    /// by the platform's resize callback, but exposed publicly for test infrastructure.
    pub fn bounds_changed(&mut self, cx: &mut App) {
        let scale_factor = self.platform_window.scale_factor() * self.zoom.factor;
        if self.scale_factor != scale_factor {
            self.scale_factor = scale_factor;
            if let Some(layout_engine) = self.layout_engine.as_mut() {
                layout_engine.clear_layout_cache();
            }
        }
        self.viewport_size = self.platform_window.content_size() / self.zoom.factor;
        self.platform_window.a11y_update_window_bounds();
        cx.sync_window_update_display(self);
        self.mouse_position = self.platform_window.mouse_position() / self.zoom.factor;

        self.refresh();

        self.bounds_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    fn display_changed(handle: AnyWindowHandle, cx: &mut App) {
        let moved_to = handle
            .update(cx, |_, window, _| {
                let display_id = window.platform_window.display().map(|display| display.id());
                let moved = display_id != window.display_id;
                window.display_id = display_id;
                moved.then_some(display_id)
            })
            .with_context(|| {
                format!(
                    "handling display change for window {:?}",
                    handle.window_id()
                )
            })
            .log_err()
            .flatten();
        let Some(display_id) = moved_to else {
            return;
        };
        // The platform's notifications about the window and about displays
        // arrive in no guaranteed order, so make sure App knows the display
        // before the window's observers read its state.
        if let Some(display_id) = display_id
            && !cx.knows_display(display_id)
        {
            cx.displays_changed();
        }
        handle
            .update(cx, |_, window, cx| window.notify_display_observers(cx))
            .with_context(|| {
                format!(
                    "notifying display observers for window {:?}",
                    handle.window_id()
                )
            })
            .log_err();
    }

    pub(crate) fn notify_display_observers(&mut self, cx: &mut App) {
        self.display_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    /// The time between refreshes of the display the window is on, as of the
    /// platform's last display change notification. Variable refresh rate
    /// displays report their maximum rate. Returns `None` when the platform
    /// doesn't report it.
    pub fn refresh_interval(&self, cx: &App) -> Option<Duration> {
        cx.display_refresh_interval(self.display_id?)
    }

    /// Registers a callback invoked when the window moves to another display
    /// or its display's properties change, for example its refresh
    /// interval. [`Self::refresh_interval`] already returns the new value
    /// when the callback runs.
    pub fn observe_window_display(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.display_observers.insert(Box::new(move |window, cx| {
            callback(window, cx);
            true
        }))
    }

    /// Returns the window's bounds as the platform reports them.
    ///
    /// What they cover and which coordinate space they use depends on the
    /// platform:
    /// - macOS: the outer frame, including a native titlebar, relative to the
    ///   window's display.
    /// - Windows: the visible frame, including a native titlebar and the thin
    ///   visible border but not the invisible resize borders, in the scaled
    ///   virtual-desktop coordinates that [`PlatformDisplay::bounds`] also uses.
    /// - X11: the window including client-side decoration insets, in X screen
    ///   coordinates.
    /// - Wayland: the surface. Compositors don't report where they place a
    ///   window, so the origin can be the one requested at creation rather than
    ///   the actual position.
    /// - Web: the canvas, with a zero origin.
    ///
    /// The size can exceed [`Self::viewport_size`] by the window's frame: a
    /// native titlebar on macOS and Windows, and the visible border on Windows.
    pub fn bounds(&self) -> Bounds<Pixels> {
        self.platform_window.bounds()
    }

    /// Returns the regions of this window obscured by system UI and the keyboard.
    pub fn insets(&self) -> WindowInsets {
        let insets = self.platform_window.insets();
        let zoom = self.zoom.factor;
        WindowInsets {
            safe_area: insets.safe_area.map(|edge| *edge / zoom),
            ime: insets.ime.map(|edge| *edge / zoom),
            corner_radii: insets.corner_radii.map(|corner| *corner / zoom),
        }
    }

    /// Renders the current frame's scene to a texture and returns the pixel data as a BGRA image.
    /// This does not present the frame to screen - useful for visual testing where we want
    /// to capture what would be rendered without displaying it or requiring the window to be visible.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&self) -> anyhow::Result<crate::BgraImage> {
        self.platform_window
            .render_to_image(&self.rendered_frame.scene)
    }

    /// Redraws pending changes before capturing the scene of an offscreen window.
    #[cfg(any(test, feature = "test-support"))]
    pub fn capture_screenshot(&mut self, cx: &mut App) -> anyhow::Result<crate::BgraImage> {
        self.draw_if_dirty(cx);
        self.render_to_image()
    }

    /// Borrows the most recently rendered frame's scene, so benchmarks can validate their
    /// output and report batch counts without cloning it.
    #[cfg(feature = "bench-support")]
    pub fn rendered_scene(&self) -> &Scene {
        &self.rendered_frame.scene
    }

    /// Returns the quads in the most recently rendered frame's scene, so tests can assert on
    /// painted output without rasterizing the frame. Quad bounds are in scaled pixels and are
    /// not clipped; each quad carries the content mask it will be clipped to when drawn. Quads
    /// whose bounds don't intersect their content mask are culled at paint time and won't appear.
    #[cfg(any(test, feature = "test-support"))]
    pub fn painted_quads(&self) -> Vec<Quad> {
        self.rendered_frame.scene.quads.clone()
    }

    /// Returns the underlines in the most recently rendered frame's scene.
    #[cfg(any(test, feature = "test-support"))]
    pub fn painted_underlines(&self) -> Vec<Underline> {
        self.rendered_frame.scene.underlines.clone()
    }

    /// Requests a new size for the window's content area without requesting a
    /// move.
    ///
    /// The size has the same meaning as [`Self::viewport_size`]. The platform
    /// or window manager may still move the window. To restore geometry read
    /// from [`Self::bounds`], use [`Self::set_bounds`] instead.
    pub fn resize(&mut self, size: Size<Pixels>) {
        let zoom = self.zoom.factor;
        self.platform_window.resize(size.map(|side| side * zoom));
    }

    /// Requests new bounds (origin and size) for the window.
    ///
    /// `bounds` uses the same terms as [`Self::bounds`], so passing back saved
    /// bounds restores them. The size can therefore differ from the one
    /// [`Self::resize`] takes. How `display_id` is used depends on the platform:
    /// - macOS: `bounds` is relative to that display (the window's current
    ///   display when `None`), so it chooses where the window goes.
    /// - Windows: `bounds` is in virtual-desktop coordinates, so its origin
    ///   chooses where the window goes. `display_id` only selects the scale
    ///   factor used to convert it (the window's current one when `None`).
    /// - X11: ignored. The move is best-effort within the window's X screen.
    ///
    /// Bounds updates are asynchronous on native desktop backends and subject
    /// to platform and window-manager constraints. On backends that honor
    /// `display_id` (macOS, Windows, and `TestWindow`), ignored when an
    /// explicit `Some(display_id)` is not currently connected. Ignored while
    /// the window is fullscreen (and while maximized or minimized on Windows,
    /// or maximized on X11 and `TestWindow`). Platforms that cannot position top-level windows
    /// (such as Wayland, web, and iOS) delegate to [`Self::resize`] when not
    /// fullscreen, which may itself be a no-op (for example on iOS).
    pub fn set_bounds(&mut self, bounds: Bounds<Pixels>, display_id: Option<DisplayId>) {
        self.platform_window.set_bounds(bounds, display_id);
    }

    /// Returns whether or not the window is currently fullscreen
    pub fn is_fullscreen(&self) -> bool {
        self.platform_window.is_fullscreen()
    }

    /// Returns whether the window is currently in simple (borderless) fullscreen,
    /// where it covers the entire screen including the menu bar and notch area.
    /// Always `false` on platforms other than macOS.
    #[cfg(target_os = "macos")]
    pub fn is_simple_fullscreen(&self) -> bool {
        self.platform_window.is_simple_fullscreen()
    }

    pub(crate) fn appearance_changed(&mut self, cx: &mut App) {
        self.appearance = self.platform_window.appearance();

        self.appearance_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    pub(crate) fn button_layout_changed(&mut self, cx: &mut App) {
        self.button_layout_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    /// Returns the appearance of the current window.
    pub fn appearance(&self) -> WindowAppearance {
        self.appearance
    }

    /// Returns the size of the drawable area within the window.
    pub fn viewport_size(&self) -> Size<Pixels> {
        self.viewport_size
    }

    /// Returns the platform's visible viewport in window-local logical pixels.
    ///
    /// Unlike `viewport_size`, this can shrink or move when the keyboard opens.
    /// During drawing this is a consistent frame snapshot. Outside drawing it
    /// reflects the latest platform sample, not a synchronous geometry query.
    pub fn visual_viewport_bounds(&self) -> Bounds<Pixels> {
        let bounds = self.platform_window.visual_viewport_bounds();
        let zoom = self.zoom.factor;
        Bounds::new(bounds.origin / zoom, bounds.size / zoom)
    }

    /// Returns a conservative rectangle avoiding platform-known obscured content.
    ///
    /// Intersects the visual viewport with the full layout area inset by system
    /// safe areas and keyboard occlusion. Unknown overlays cannot be excluded.
    pub fn fully_visible_bounds(&self) -> Bounds<Pixels> {
        let insets = self.insets().effective();
        let viewport = self.viewport_size();
        let left = insets.left.max(Pixels::ZERO).min(viewport.width);
        let top = insets.top.max(Pixels::ZERO).min(viewport.height);
        let right = (viewport.width - insets.right.max(Pixels::ZERO)).max(left);
        let bottom = (viewport.height - insets.bottom.max(Pixels::ZERO)).max(top);
        let safe_bounds = Bounds::from_corners(point(left, top), point(right, bottom));
        let mut visible = safe_bounds.intersect(&self.visual_viewport_bounds());
        visible.size.width = visible.size.width.max(Pixels::ZERO);
        visible.size.height = visible.size.height.max(Pixels::ZERO);
        visible
    }

    /// Requests the virtual keyboard for the currently focused text input.
    ///
    /// Call from a user gesture on platforms that require one. The platform may
    /// decline the request; this does not change focus or the layout viewport.
    pub fn request_virtual_keyboard(&self) {
        self.platform_window.show_soft_keyboard();
    }

    /// Requests dismissal of the virtual keyboard without changing GPUI focus.
    pub fn dismiss_virtual_keyboard(&self) {
        self.platform_window.hide_soft_keyboard();
    }

    /// Returns whether this window is focused by the operating system (receiving key events).
    pub fn is_window_active(&self) -> bool {
        self.active.get()
    }

    /// Returns whether this window is considered to be the window
    /// that currently owns the mouse cursor.
    /// On platforms without window hover tracking, this follows window activation.
    pub fn is_window_hovered(&self) -> bool {
        if cfg!(any(
            target_os = "macos",
            target_os = "windows",
            target_os = "linux",
            target_os = "freebsd"
        )) {
            self.hovered.get()
        } else {
            self.is_window_active()
        }
    }

    /// Toggle zoom on the window.
    pub fn zoom_window(&self) {
        self.platform_window.zoom();
    }

    /// Opens the native window menu at a position relative to the client area on Windows,
    /// Wayland and X11.
    pub fn show_window_menu(&self, position: Point<Pixels>) {
        self.platform_window
            .show_window_menu(position * self.zoom.factor)
    }

    /// Hands an active pointer press to the window system to move the window.
    ///
    /// Events may not be received during a move operation.
    pub fn start_window_move(&self) {
        self.platform_window.start_window_move()
    }

    /// Sets the width of invisible client-side decorations.
    pub fn set_client_inset(&mut self, inset: Pixels) {
        self.client_inset = Some(inset);
        self.platform_window
            .set_client_inset(inset * self.zoom.factor);
    }

    /// Sets the client-drawn corner radii so platform effects can match the window's shape.
    #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland"))]
    pub fn set_client_corner_radii(&mut self, radii: Corners<Pixels>) {
        let zoom = self.zoom.factor;
        self.platform_window
            .set_client_corner_radii(radii.map(|radius| *radius * zoom));
    }

    /// Returns the client_inset value by [`Self::set_client_inset`].
    pub fn client_inset(&self) -> Option<Pixels> {
        self.client_inset
    }

    /// Returns whether the application or the window system draws the decorations.
    pub fn window_decorations(&self) -> Decorations {
        self.platform_window.window_decorations()
    }

    /// Returns whether this window is resizable.
    pub fn is_resizable(&self) -> bool {
        self.is_resizable
    }

    /// Returns whether this window is minimizable.
    pub fn is_minimizable(&self) -> bool {
        self.is_minimizable
    }

    /// Returns the controls supported by the platform.
    pub fn window_controls(&self) -> WindowControls {
        self.platform_window.window_controls()
    }

    /// Updates the window's title at the platform level.
    pub fn set_window_title(&mut self, title: &str) {
        self.platform_window.set_title(title);
        self.a11y.set_window_title(title.to_string());
    }

    /// Sets the position of the macOS traffic light buttons.
    #[cfg(target_os = "macos")]
    pub fn set_traffic_light_position(&self, position: Point<Pixels>) {
        self.platform_window
            .set_traffic_light_position(position * self.zoom.factor);
    }

    /// Shows or hides the native titlebar where supported. Currently only macOS
    /// supports this, and the change includes the traffic light buttons.
    pub fn set_native_titlebar_visibility(&self, visible: bool) {
        self.platform_window.set_native_titlebar_visibility(visible);
    }

    /// Sets the application identifier.
    pub fn set_app_id(&mut self, app_id: &str) {
        self.platform_window.set_app_id(app_id);
    }

    /// Sets the window background appearance.
    ///
    /// Text is drawn with the rendering mode chosen for the appearance at the start of the frame,
    /// so a change made while painting applies to text from the next frame.
    pub fn set_background_appearance(&self, background_appearance: WindowBackgroundAppearance) {
        self.platform_window
            .set_background_appearance(background_appearance);
    }

    /// Mark the window as dirty at the platform level.
    #[cfg(target_os = "macos")]
    pub fn set_window_edited(&mut self, edited: bool) {
        self.platform_window.set_edited(edited);
    }

    /// Set the path of the file this window represents.
    /// On macOS, this sets the window's accessibility document property (AXDocument).
    #[cfg(target_os = "macos")]
    pub fn set_document_path(&self, path: Option<&std::path::Path>) {
        self.platform_window.set_document_path(path);
    }

    /// Returns whether `preview_file` can show a preview in this window.
    pub fn can_preview_files(&self) -> bool {
        self.platform_window.can_preview_files()
    }

    /// Shows the platform's preview of a local file. Does nothing on platforms without one.
    /// Previewing the same file again closes the preview, and so do single-keystroke
    /// bindings for `toggle_action` while the preview has focus.
    /// On macOS, calls made during a key repeat are ignored, so holding the shortcut
    /// doesn't reopen the preview it just closed.
    pub fn preview_file(&self, path: &std::path::Path, toggle_action: &dyn Action) {
        // `Window::bindings_for_action` uses the stack from building the frame, which is
        // empty in an action handler, so look up the focused element's contexts instead.
        let dismiss_keystrokes = self
            .rendered_frame
            .dispatch_tree
            .bindings_for_action(toggle_action, &self.context_stack())
            .into_iter()
            .filter_map(|binding| match binding.keystrokes() {
                [keystroke] => Some(keystroke.clone()),
                _ => None,
            })
            .collect();
        self.platform_window.preview_file(path, dismiss_keystrokes);
    }

    /// Determine the display on which the window is visible.
    pub fn display(&self, cx: &App) -> Option<Rc<dyn PlatformDisplay>> {
        cx.platform
            .displays()
            .into_iter()
            .find(|display| Some(display.id()) == self.display_id)
    }

    /// Show the platform character palette.
    #[cfg(target_os = "macos")]
    pub fn show_character_palette(&self) {
        self.platform_window.show_character_palette();
    }

    /// The scale factor of the display associated with the window. For example, it could
    /// return 2.0 for a "retina" display, indicating that each logical pixel should actually
    /// be rendered as two pixels on screen.
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    /// Overrides the display scale factor for tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_scale_factor(&mut self, scale_factor: f32) {
        if self.scale_factor != scale_factor {
            self.scale_factor = scale_factor;
            if let Some(layout_engine) = self.layout_engine.as_mut() {
                layout_engine.clear_layout_cache();
            }
        }
        self.refresh();
    }

    /// The active size of one rem, including any [`Self::with_rem_size`] override.
    /// Changing an element's text size does not change this value.
    pub fn rem_size(&self) -> Pixels {
        self.rem_size_override_stack
            .last()
            .copied()
            .unwrap_or(self.rem_size)
    }

    /// Sets the window's base rem size, which defaults to 16px.
    pub fn set_rem_size(&mut self, rem_size: impl Into<Pixels>) {
        self.rem_size = rem_size.into();
    }

    /// Acquire a globally unique identifier for the given ElementId.
    /// Only valid for the duration of the provided closure.
    pub fn with_global_id<R>(
        &mut self,
        element_id: ElementId,
        f: impl FnOnce(&GlobalElementId, &mut Self) -> R,
    ) -> R {
        self.with_id(element_id, |this| {
            let global_id = this.element_id_stack.global_id();

            f(&global_id, this)
        })
    }

    /// Calls the provided closure with the element ID pushed on the stack.
    #[inline]
    pub fn with_id<R>(
        &mut self,
        element_id: impl Into<ElementId>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.element_id_stack.push(element_id.into());
        let result = f(self);
        self.element_id_stack.pop();
        result
    }

    /// Executes the provided function with the specified rem size.
    ///
    /// This method must only be called as part of element drawing.
    // This function is called in a highly recursive manner in editor
    // prepainting, make sure its inlined to reduce the stack burden
    #[inline]
    pub fn with_rem_size<F, R>(&mut self, rem_size: Option<impl Into<Pixels>>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        self.invalidator.debug_assert_paint_or_prepaint();

        if let Some(rem_size) = rem_size {
            self.rem_size_override_stack.push(rem_size.into());
            let result = f(self);
            self.rem_size_override_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// The line height associated with the current text style.
    pub fn line_height(&self) -> Pixels {
        self.text_style().line_height_in_pixels(self.rem_size())
    }

    /// Rounds a logical value to the nearest device pixel.
    #[inline]
    pub fn pixel_snap(&self, value: Pixels) -> Pixels {
        px(round_to_device_pixel(value.0, self.scale_factor()) / self.scale_factor())
    }

    /// f64 variant of [`Self::pixel_snap`].
    #[inline]
    pub fn pixel_snap_f64(&self, value: f64) -> f64 {
        let scale_factor = f64::from(self.scale_factor());
        round_half_toward_zero_f64(value * scale_factor) / scale_factor
    }

    /// Snaps a bounds' origin and size to the nearest device pixel.
    #[inline]
    pub fn pixel_snap_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<Pixels> {
        bounds.map(|c| self.pixel_snap(c))
    }

    /// Snaps a point's coordinates to the nearest device pixel.
    #[inline]
    pub fn pixel_snap_point(&self, position: Point<Pixels>) -> Point<Pixels> {
        position.map(|c| self.pixel_snap(c))
    }

    /// Returns the device-space bounds used to paint an underline.
    ///
    /// The origin, the width and a straight underline's height snap to device pixels. A wavy
    /// underline is three times its unrounded thickness tall, so its wave scales with the
    /// requested thickness rather than with the rounded stroke.
    pub fn underline_bounds(
        &self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
    ) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let height = if style.wavy {
            self.wave_thickness(style.thickness) * 3.
        } else {
            self.snap_stroke(style.thickness)
        };
        Bounds {
            origin: origin.map(|c| ScaledPixels(round_to_device_pixel(c.0, scale_factor))),
            size: size(self.snap_stroke(width), height),
        }
    }

    /// Paints an underline excluding absolute device-space horizontal spans.
    pub fn paint_underline_with_exclusions(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
        exclusions: &[Range<ScaledPixels>],
    ) {
        self.invalidator.debug_assert_paint();
        if !self.snapping.on_grid() && !style.wavy {
            self.paint_gliding_underline(origin, width, style, exclusions);
            return;
        }
        let underline = self.underline(origin, width, style);
        if exclusions.is_empty() {
            self.rendered_frame.insert_primitive(underline);
            return;
        }

        let bounds = underline.bounds.intersect(&underline.content_mask.bounds);
        if bounds.is_empty() {
            return;
        }

        let mut exclusions = exclusions
            .iter()
            .filter_map(|span| {
                let start = span.start.max(bounds.left());
                let end = span.end.min(bounds.right());
                (start < end).then_some(start..end)
            })
            .collect::<SmallVec<[_; 4]>>();
        if exclusions.is_empty() {
            self.rendered_frame.insert_primitive(underline);
            return;
        }
        exclusions.sort_unstable_by_key(|span| span.start);

        let mut paint_span = |start, end| {
            self.rendered_frame.insert_primitive(Underline {
                content_mask: ContentMask {
                    bounds: Bounds::from_corners(
                        point(start, bounds.top()),
                        point(end, bounds.bottom()),
                    ),
                },
                ..underline
            });
        };
        let mut start = bounds.left();
        for exclusion in exclusions {
            if start < exclusion.start {
                paint_span(start, exclusion.start);
            }
            start = start.max(exclusion.end);
        }
        if start < bounds.right() {
            paint_span(start, bounds.right());
        }
    }

    fn underline(&self, origin: Point<Pixels>, width: Pixels, style: &UnderlineStyle) -> Underline {
        Underline {
            order: 0,
            wave_thickness: self.wave_thickness(style.thickness),
            bounds: self.underline_bounds(origin, width, style),
            content_mask: self.snapped_content_mask(),
            color: style
                .color
                .unwrap_or_default()
                .opacity(self.element_opacity()),
            thickness: self.snap_stroke(style.thickness),
            wavy: style.wavy.into(),
        }
    }

    #[inline]
    fn snap_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        if !self.snapping.on_grid() {
            return bounds.scale(scale_factor);
        }
        let left = round_to_device_pixel(bounds.left().0, scale_factor);
        let top = round_to_device_pixel(bounds.top().0, scale_factor);
        let right = round_to_device_pixel(bounds.right().0, scale_factor).max(left);
        let bottom = round_to_device_pixel(bounds.bottom().0, scale_factor).max(top);
        Bounds::from_corners(
            point(ScaledPixels(left), ScaledPixels(top)),
            point(ScaledPixels(right), ScaledPixels(bottom)),
        )
    }

    /// Rounds half-to-zero but clamps any non-zero input up to 1 dp so thin strokes do not disappear.
    #[inline]
    fn snap_stroke(&self, value: Pixels) -> ScaledPixels {
        ScaledPixels(round_stroke_to_device_pixel(value.0, self.scale_factor()))
    }

    /// Scales a stroke to device pixels without rounding, for the geometry of a wavy underline.
    #[inline]
    fn wave_thickness(&self, value: Pixels) -> ScaledPixels {
        value.max(px(0.)).scale(self.scale_factor())
    }

    /// Scales `corner_radii` to device pixels. Radii that fit within `size` are clamped to fit
    /// within `snapped_size`, since rounding the edges can make the painted quad smaller. Larger
    /// radii are kept, as `paint_quad` allows radii to exceed the bounds.
    #[inline]
    fn snap_corner_radii(
        &self,
        corner_radii: Corners<Pixels>,
        size: Size<Pixels>,
        snapped_size: Size<ScaledPixels>,
    ) -> Corners<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let max = size.width.min(size.height) / 2.;
        let snapped_max = snapped_size.width.min(snapped_size.height) / 2.;
        corner_radii.map(|radius| {
            let scaled = radius.scale(scale_factor);
            if *radius <= max {
                scaled.min(snapped_max)
            } else {
                scaled
            }
        })
    }

    #[inline]
    fn snap_border_widths(&self, edges: Edges<Pixels>) -> Edges<ScaledPixels> {
        edges.map(|e| self.snap_stroke(*e))
    }

    /// Floors the near edge and ceils the far edge, producing a strict superset of the raw region.
    #[inline]
    fn cover_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let left = floor_to_device_pixel(bounds.left().0, scale_factor);
        let top = floor_to_device_pixel(bounds.top().0, scale_factor);
        // Rounding outward would turn an empty region into a 1px strip at
        // fractional positions, so return a zero size instead. Negative
        // sizes become zero too, because the blurred shadow shader draws a
        // negative-size hole the same as a positive one.
        if bounds.is_empty() {
            return Bounds::new(
                point(ScaledPixels(left), ScaledPixels(top)),
                Size::default(),
            );
        }
        let right = ceil_to_device_pixel(bounds.right().0, scale_factor).max(left);
        let bottom = ceil_to_device_pixel(bounds.bottom().0, scale_factor).max(top);
        Bounds::from_corners(
            point(ScaledPixels(left), ScaledPixels(top)),
            point(ScaledPixels(right), ScaledPixels(bottom)),
        )
    }

    #[inline]
    fn snapped_content_mask(&self) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: self.cover_bounds(self.content_mask().bounds),
        }
    }

    /// Call to prevent the default action of an event. Currently only used to prevent
    /// parent elements from becoming focused on mouse down.
    pub fn prevent_default(&mut self) {
        self.default_prevented = true;
    }

    /// Obtain whether default has been prevented for the event currently being dispatched.
    pub fn default_prevented(&self) -> bool {
        self.default_prevented
    }

    /// Determine whether the given action is available along the dispatch path to the currently
    /// focused element, or is handled by a global action listener.
    pub fn is_action_available(&self, action: &dyn Action, cx: &App) -> bool {
        let node_id =
            self.focus_node_id_in_rendered_frame(self.focused(cx).map(|handle| handle.id));
        self.is_action_available_on_node(action, node_id, cx)
    }

    /// Determine whether the given action is available along the dispatch path to the given
    /// focus_handle, or is handled by a global action listener. Returns false if the focus_handle
    /// was not rendered in the last frame, since actions can't be dispatched to it.
    pub fn is_action_available_in(
        &self,
        action: &dyn Action,
        focus_handle: &FocusHandle,
        cx: &App,
    ) -> bool {
        self.rendered_frame
            .dispatch_tree
            .focusable_node_id(focus_handle.id)
            .is_some_and(|node_id| self.is_action_available_on_node(action, Some(node_id), cx))
    }

    fn is_action_available_on_node(
        &self,
        action: &dyn Action,
        node_id: Option<DispatchNodeId>,
        cx: &App,
    ) -> bool {
        self.rendered_frame
            .dispatch_tree
            .is_action_available(action, node_id)
            || cx.has_global_action_listener(action)
    }

    /// The position of the mouse relative to the window.
    pub fn mouse_position(&self) -> Point<Pixels> {
        self.mouse_position
    }

    /// Captures the pointer for the given hitbox. While captured, all mouse move and mouse up
    /// events will be routed to listeners that check this hitbox's `is_hovered` status,
    /// regardless of actual hit testing. This enables drag operations that continue
    /// even when the pointer moves outside the element's bounds.
    ///
    /// The capture is automatically released on mouse up.
    pub fn capture_pointer(&mut self, hitbox_id: HitboxId) {
        self.captured_hitbox = Some(hitbox_id);
    }

    /// Releases any active pointer capture.
    pub fn release_pointer(&mut self) {
        self.captured_hitbox = None;
    }

    /// Returns the hitbox that has captured the pointer, if any.
    pub fn captured_hitbox(&self) -> Option<HitboxId> {
        self.captured_hitbox
    }

    /// Captures the current long press for the given entity.
    ///
    /// The capture is released when the gesture ends or is cancelled, or when
    /// a replacement touch begins. A listener must also call
    /// [`Self::prevent_default`] on the started event to claim the gesture.
    pub fn capture_long_press<T: 'static>(&mut self, entity: &Entity<T>) {
        self.long_press_capture = Some(entity.entity_id());
    }

    /// Returns whether the given entity has captured the current long press.
    pub fn has_long_press_capture<T: 'static>(&self, entity: &Entity<T>) -> bool {
        self.long_press_capture == Some(entity.entity_id())
    }

    /// The current state of the keyboard's modifiers
    pub fn modifiers(&self) -> Modifiers {
        self.modifiers
    }

    /// Returns true if the last input event was keyboard-based (key press, tab navigation, etc.)
    /// This is used for focus-visible styling to show focus indicators only for keyboard navigation.
    pub fn last_input_was_keyboard(&self) -> bool {
        self.last_input_modality == InputModality::Keyboard
    }

    /// Returns whether the last input event came from a touch screen.
    pub fn last_input_was_touch(&self) -> bool {
        self.last_input_modality == InputModality::Touch
    }

    /// The current state of the keyboard's capslock
    pub fn capslock(&self) -> Capslock {
        self.capslock
    }

    /// Produces a new frame and assigns it to `rendered_frame`. To actually show
    /// the contents of the new [`Scene`], use [`Self::present`].
    #[profiling::function]
    pub fn draw(&mut self, cx: &mut App) -> ArenaClearNeeded {
        // Drain every draw in profiler builds so a previous frame's
        // first-invalidation timestamp can't be attributed to this one.
        #[cfg(feature = "profiler")]
        let frame_dirty = self.invalidator.take_frame_dirty();
        #[cfg(feature = "profiler")]
        self.window_profiler.begin_draw();

        // Set up the per-App arena for element allocation during this draw.
        // This ensures that multiple test Apps have isolated arenas.
        let arena_scope = ElementArenaScope::enter(&cx.element_arena);

        if self.platform_window.prepare_frame() {
            self.refresh();
        }
        self.can_use_subpixel_rendering = can_use_subpixel_rendering(self.platform_window.as_ref());
        self.invalidate_entities();
        cx.clear_accessed_entities();
        debug_assert!(self.rendered_entity_stack.is_empty());
        self.invalidator.set_dirty(
            false,
            #[cfg(feature = "profiler")]
            || self.window_profiler.now(),
        );
        self.requested_autoscroll = None;

        // Restore the previously-used input handler back to its owning record so
        // reusing that record keeps the handler intact.
        if let Some(input_handler) = self.platform_window.take_input_handler() {
            self.rendered_frame
                .records
                .restore_input_handler(input_handler);
        }

        let previous_focus_path = self.rendered_frame.focus_path();
        let previous_window_active = self.rendered_frame.window_active;
        self.rendered_frame.focus = None;

        #[cfg(any(feature = "inspector", debug_assertions))]
        {
            self.rendered_frame.next_inspector_instance_ids.clear();
            self.rendered_frame.inspector_hitboxes.clear();
        }

        self.begin_backdrops();
        let full_refresh = self.refreshing;
        let prev_root = self.rendered_frame.records.begin_frame();
        self.rendered_frame.active_deferred_draws.clear();
        self.freed_records.clear();
        self.rendered_frame.dispatch_tree.deactivate();

        self.layout_engine
            .as_mut()
            .unwrap()
            .clear_if_scale_factor_changed(self.scale_factor);
        self.begin_motion(cx);
        if self.scale_factor != self.last_atlas_scale_factor && full_refresh {
            let scale_factor = self.scale_factor;
            self.sprite_atlas.remove_where(&mut |key| match key {
                AtlasKey::Glyph(params) => params.scale_factor != scale_factor,
                AtlasKey::Svg(_) => true,
                AtlasKey::Image(_) => false,
            });
            self.sprite_atlas.take_glyphs_invalidated();
            self.glyph_cache.clear();
            self.last_atlas_scale_factor = scale_factor;
        } else if self.sprite_atlas.take_glyphs_invalidated() {
            self.glyph_cache.clear();
        }
        self.asked_draw = self.refreshing;
        self.draw_roots(cx);
        self.settle_motion();

        self.sweep_freed_records(prev_root);

        self.dirty_views.clear();
        self.rendered_frame.window_active = self.active.get();

        // Register the last painted input handler with the platform window.
        let focused_text_input =
            if let Some(mut input_handler) = self.rendered_frame.records.take_input_handler() {
                let accepts_text_input = input_handler.accepts_text_input(self, cx);
                self.platform_window.set_input_handler(input_handler);
                self.focus.filter(|_| accepts_text_input)
            } else {
                None
            };
        self.apply_text_input_configuration(cx);
        let previous = mem::replace(&mut self.focused_text_input, focused_text_input);
        if previous.is_some() != focused_text_input.is_some() {
            self.platform_window
                .text_input_state_changed(if focused_text_input.is_some() {
                    TextInputStateChange::FocusGained
                } else {
                    TextInputStateChange::FocusLost
                });
        }

        if full_refresh {
            self.layout_engine.as_mut().unwrap().clear();
        } else {
            self.layout_engine
                .as_mut()
                .unwrap()
                .clear_dropping(&self.freed_records.layout_scopes);
        }
        self.text_system().finish_frame();

        #[cfg(feature = "profiler")]
        {
            let viewport_size = self.viewport_size;
            let scale_factor = self.scale_factor();
            self.debug_frame_overlay.paint(
                &mut self.rendered_frame.scene,
                viewport_size,
                scale_factor,
            );
        }
        self.rendered_frame.scene.finish();
        self.rendered_frame
            .records
            .collect_painted_images(&mut self.rendered_frame.painted_images);
        self.rendered_frame
            .records
            .collect_window_control_hitboxes(&mut self.rendered_frame.window_control_hitboxes);
        #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
        self.rendered_frame
            .records
            .collect_debug_bounds(&mut self.rendered_frame.debug_bounds);

        // Prepaint predicts native-view blocking for hover while painting;
        // after scene finish, the kept scene copy decides event delivery.
        let kept: FxHashSet<_> = self
            .rendered_frame
            .scene
            .native_views
            .iter()
            .map(|p| p.hitbox_id)
            .collect();
        if self
            .rendered_frame
            .records
            .reconcile_native_view_hitboxes(&kept)
        {
            self.mouse_hit_test = self.hit_test_pointer();
        }

        self.redraw_for_overscan();
        self.invalidator.set_phase(DrawPhase::Focus);
        self.scene_animation_interval
            .set(self.rendered_frame.scene.animation_frame_interval());
        self.image_atlas_cache.finish_frame(
            self.sprite_atlas.as_ref(),
            &self.rendered_frame.painted_images,
            cx.background_executor().now(),
        );
        let focus_before_listeners =
            self.dispatch_focus_events(previous_focus_path, previous_window_active, cx);

        debug_assert!(self.rendered_entity_stack.is_empty());
        cx.record_frame_entity_accesses(self.handle, self.invalidator.clone());
        self.reset_cursor_style(cx);
        self.refreshing = false;
        self.invalidator.set_phase(DrawPhase::None);
        #[cfg(feature = "profiler")]
        self.report_frame_work(cx);
        // Focus listeners may move focus (e.g. a dock forwarding focus to its active
        // panel). `Window::focus` suppresses `refresh` while a draw is in progress, so
        // schedule another frame here to render the new focus state and dispatch the
        // resulting focus events.
        if self.focus != focus_before_listeners {
            self.refresh();
        }
        self.needs_present.set(true);

        #[cfg(feature = "profiler")]
        {
            self.window_profiler
                .set_refresh_interval(self.refresh_interval(cx));
            let draw_duration = self
                .window_profiler
                .end_draw(frame_dirty.dirty_at, frame_dirty.invalidations);
            self.debug_frame_overlay.record_frame(draw_duration);
        }

        // Exit the scope to obtain the arena-clear token this draw owes; the
        // scope's teardown itself happens in `ElementArenaScope::drop`.
        arena_scope.exit(&cx.element_arena)
    }

    fn sweep_freed_records(&mut self, prev_root: FrameRecordId) {
        self.rendered_frame
            .records
            .finish_frame(prev_root, &mut self.freed_records);
        self.islands.finish_frame(&self.rendered_frame.records);
        self.rendered_frame
            .dispatch_tree
            .clear_paint_state(self.freed_records.cleared_paint_dispatch_nodes.drain(..));
        self.rendered_frame
            .dispatch_tree
            .free_nodes(self.freed_records.dispatch_nodes.drain(..));
        let root_dispatch = self
            .rendered_frame
            .records
            .first_dispatch_node(self.rendered_frame.records.root());
        self.rendered_frame.dispatch_tree.publish(root_dispatch);
        for dd_id in self.freed_records.deferred_draws.drain(..) {
            self.rendered_frame.deferred_draws.remove(dd_id);
        }
        for id in self.freed_records.element_states.drain(..) {
            if let Some(slot) = self.rendered_frame.element_states.get(id)
                && self.rendered_frame.records.get(slot.owner).is_none()
            {
                let slot = self.rendered_frame.element_states.remove(id).unwrap();
                if let Some(entries) = self.rendered_frame.element_state_ids.get_mut(&slot.key.0) {
                    entries.retain(|&mut (ty, entry_id)| !(ty == slot.key.1 && entry_id == id));
                    if entries.is_empty() {
                        self.rendered_frame.element_state_ids.remove(&slot.key.0);
                    }
                }
            }
        }
    }

    fn invalidate_entities(&mut self) {
        let mut views = self.invalidator.take_views();
        let tree = &self.rendered_frame.dispatch_tree;
        if self.root_replay.has_to_render(&views, tree, &self.islands) {
            self.dirty_views
                .extend(self.root.as_ref().map(|root| root.entity_id()));
        }
        self.models_changed = views.iter().any(|&view| tree.view_nodes(view).is_empty());
        self.asked_views.clear();
        self.asked_views.extend(
            views
                .iter()
                .filter(|&&view| !self.invalidator.only_scrolled(view)),
        );
        for entity in views.drain() {
            self.mark_view_dirty(entity);
        }
        self.invalidator.replace_views(views);
    }

    #[profiling::function]
    fn present(&mut self) -> crate::DrawOutcome {
        #[cfg(feature = "profiler")]
        let _foreground_turn = profiler::journal::foreground_turn();
        #[cfg(feature = "profiler")]
        let present_start = self.window_profiler.now();
        let frame_stats_present = crate::frame_stats::start();
        let outcome = self.platform_window.draw(&self.rendered_frame.scene);
        crate::frame_stats::record(crate::frame_stats::Phase::Present, frame_stats_present);
        match outcome {
            crate::DrawOutcome::Presented => {
                #[cfg(feature = "profiler")]
                self.record_present(present_start);
                self.needs_present.set(false);
                profiling::finish_frame!();
            }
            crate::DrawOutcome::Deferred => {
                #[cfg(feature = "profiler")]
                profiler::journal::record_presentation_deferred(
                    self.handle.id,
                    self.window_profiler.now(),
                );
                self.needs_present.set(true);
            }
        }
        outcome
    }

    /// Presents the most recently drawn frame if it hasn't been presented yet.
    #[cfg(all(test, feature = "profiler"))]
    pub fn present_if_needed(&mut self) {
        if self.needs_present.get() {
            self.present();
        }
    }

    /// Returns a snapshot of the current input-latency histograms.
    #[cfg(feature = "profiler")]
    pub fn input_latency_snapshot(&self) -> profiler::InputLatencySnapshot {
        self.window_profiler.input_latency_snapshot()
    }

    /// Returns a snapshot of the current frame-duration histograms.
    #[cfg(feature = "profiler")]
    pub fn frame_duration_snapshot(&self) -> profiler::FrameDurationSnapshot {
        self.window_profiler.frame_duration_snapshot()
    }

    /// Returns the current mode of the debug frame overlay.
    #[cfg(feature = "profiler")]
    pub fn debug_frame_overlay_mode(&self) -> DebugFrameOverlayMode {
        self.debug_frame_overlay.mode()
    }

    /// Sets the mode of the debug frame overlay and schedules a redraw.
    #[cfg(feature = "profiler")]
    pub fn set_debug_frame_overlay_mode(&mut self, mode: DebugFrameOverlayMode) {
        self.debug_frame_overlay.set_mode(mode);
        self.refresh();
    }

    /// Advances the debug frame overlay through its hidden, frame-time-only,
    /// and detailed modes.
    #[cfg(feature = "profiler")]
    pub fn cycle_debug_frame_overlay_mode(&mut self) {
        self.set_debug_frame_overlay_mode(self.debug_frame_overlay.mode().next());
    }

    /// Clears the debug frame overlay's frame-time statistics, except for the
    /// total frame count, and schedules a redraw.
    #[cfg(feature = "profiler")]
    pub fn reset_debug_frame_overlay_stats(&mut self) {
        self.debug_frame_overlay.reset_stats();
        self.refresh();
    }

    fn draw_roots(&mut self, cx: &mut App) {
        self.invalidator.set_phase(DrawPhase::Prepaint);
        self.tooltip_bounds.take();

        self.a11y.sync_active_flag();
        if self.a11y.is_active() {
            let root_bounds = self.a11y_root_bounds();
            self.a11y.begin_frame(root_bounds);
        }

        let _inspector_width: Pixels = rems(30.0).to_pixels(self.rem_size());
        let root_size = {
            #[cfg(any(feature = "inspector", debug_assertions))]
            {
                if self.inspector.is_some() {
                    let mut size = self.viewport_size;
                    size.width = (size.width - _inspector_width).max(px(0.0));
                    size
                } else {
                    self.viewport_size
                }
            }
            #[cfg(not(any(feature = "inspector", debug_assertions)))]
            {
                self.viewport_size
            }
        };

        // Layout all root elements. Like the root element on the web, which
        // stretches to fill the viewport unless explicitly sized, window roots
        // fill the window when their size is `auto`.
        let scale_factor = self.scale_factor();
        self.begin_frame_work();
        #[cfg(feature = "profiler")]
        let request_layout_start = self.window_profiler.now();
        let frame_stats_render = crate::frame_stats::start();
        let mut root_element = self.root_element();
        let root_layout_id = root_element.request_layout(self, cx);
        crate::frame_stats::record(crate::frame_stats::Phase::Render, frame_stats_render);
        let frame_stats_prepaint = crate::frame_stats::start();
        #[cfg(feature = "profiler")]
        let prepaint_start = self.window_profiler.now();
        self.layout_engine
            .as_mut()
            .unwrap()
            .stretch_auto_size_to_fill(root_layout_id, root_size, scale_factor);
        root_element.prepaint_as_root(Point::default(), root_size.into(), self, cx);

        #[cfg(any(feature = "inspector", debug_assertions))]
        let inspector_element = self.prepaint_inspector(_inspector_width, cx);

        self.prepaint_deferred_draws(0, cx);

        let overlay_deferred_start = self.rendered_frame.active_deferred_draws.len();
        let mut prompt_element = None;
        let mut active_drag_element = None;
        let mut tooltip_element = None;
        if let Some(prompt) = self.prompt.take() {
            let mut element = prompt.view.any_view().into_any_element();
            let prompt_layout_id = element.request_layout(self, cx);
            self.layout_engine
                .as_mut()
                .unwrap()
                .stretch_auto_size_to_fill(prompt_layout_id, root_size, scale_factor);
            element.prepaint_as_root(Point::default(), root_size.into(), self, cx);
            prompt_element = Some(element);
            self.prompt = Some(prompt);
        } else if let Some(element) = cx.prepaint_drag_preview(self) {
            active_drag_element = Some(element);
        } else {
            tooltip_element = self.prepaint_tooltip(cx);
        }
        self.prepaint_deferred_draws(overlay_deferred_start, cx);

        self.rendered_frame.records.prepare_native_view_hitboxes();
        self.mouse_hit_test = self.hit_test_pointer();

        // Now actually paint the elements.
        #[cfg(feature = "profiler")]
        let paint_start = self.window_profiler.now();
        crate::frame_stats::record(crate::frame_stats::Phase::Prepaint, frame_stats_prepaint);
        let frame_stats_paint = crate::frame_stats::start();
        self.invalidator.set_phase(DrawPhase::Paint);
        self.rendered_frame.scene.clear();
        self.set_scene_backdrops();
        root_element.paint(self, cx);

        #[cfg(any(feature = "inspector", debug_assertions))]
        self.paint_inspector(inspector_element, cx);

        self.paint_deferred_draws(0..overlay_deferred_start, cx);

        if let Some(mut prompt_element) = prompt_element {
            prompt_element.paint(self, cx);
        } else if let Some(mut drag_element) = active_drag_element {
            drag_element.paint(self, cx);
        } else if let Some(mut tooltip_element) = tooltip_element {
            tooltip_element.paint(self, cx);
        }
        self.paint_deferred_draws(
            overlay_deferred_start..self.rendered_frame.active_deferred_draws.len(),
            cx,
        );

        #[cfg(any(feature = "inspector", debug_assertions))]
        self.paint_inspector_hitbox(cx);

        crate::frame_stats::record(crate::frame_stats::Phase::Paint, frame_stats_paint);

        self.rendered_frame
            .records
            .replay_tab_stops(&mut self.rendered_frame.tab_stops);

        #[cfg(feature = "profiler")]
        {
            let phases = profiler::DrawPhases {
                request_layout: prepaint_start.duration_since(request_layout_start),
                prepaint: paint_start.duration_since(prepaint_start),
                paint: self.window_profiler.now().duration_since(paint_start),
            };
            self.end_frame_work(&phases);
            self.window_profiler.record_draw_phases(phases);
        }

        // a11y may have been activated/deactivated halfway through the frame
        let a11y_active_start_of_frame = self.a11y.is_active();
        self.a11y.sync_active_flag();
        let a11y_active_end_of_frame = self.a11y.is_active();

        let should_send_a11y_update = a11y_active_start_of_frame && a11y_active_end_of_frame;

        if a11y_active_start_of_frame {
            // Harvest frame metadata for the debug dump while the live window
            // and frame are still in scope.
            let frame_info = crate::window::a11y::debug::FrameDebugInfo {
                viewport_size: self.viewport_size,
                scale_factor: self.scale_factor,
                tab_stop_count: self.rendered_frame.tab_stops.tab_stop_count(),
            };
            // clear the builder state regardless
            let tree_update = self.a11y.end_frame(frame_info);

            if should_send_a11y_update {
                log::debug!(
                    "Sending a11y tree update: {} nodes",
                    tree_update.nodes.len()
                );
                self.platform_window.a11y_tree_update(tree_update);
            }
        }
    }

    fn prepaint_tooltip(&mut self, cx: &mut App) -> Option<AnyElement> {
        let requests = self.rendered_frame.records.tooltip_requests_rev();
        for tooltip_request in requests {
            let mut element = tooltip_request.tooltip.view.clone().into_any_element();
            let mouse_position = tooltip_request.tooltip.mouse_position;
            let tooltip_size = element.layout_as_root(AvailableSpace::min_size(), self, cx);

            let mut tooltip_bounds =
                Bounds::new(mouse_position + point(px(1.), px(1.)), tooltip_size);
            let window_bounds = Bounds {
                origin: Point::default(),
                size: self.viewport_size(),
            };

            if tooltip_bounds.right() > window_bounds.right() {
                let new_x = mouse_position.x - tooltip_bounds.size.width - px(1.);
                if new_x >= Pixels::ZERO {
                    tooltip_bounds.origin.x = new_x;
                } else {
                    tooltip_bounds.origin.x = cmp::max(
                        Pixels::ZERO,
                        tooltip_bounds.origin.x - tooltip_bounds.right() - window_bounds.right(),
                    );
                }
            }

            if tooltip_bounds.bottom() > window_bounds.bottom() {
                let new_y = mouse_position.y - tooltip_bounds.size.height - px(1.);
                if new_y >= Pixels::ZERO {
                    tooltip_bounds.origin.y = new_y;
                } else {
                    tooltip_bounds.origin.y = cmp::max(
                        Pixels::ZERO,
                        tooltip_bounds.origin.y - tooltip_bounds.bottom() - window_bounds.bottom(),
                    );
                }
            }

            // It's possible for an element to have an active tooltip while not being painted (e.g.
            // via the `visible_on_hover` method). Since mouse listeners are not active in this
            // case, instead update the tooltip's visibility here.
            let is_visible =
                (tooltip_request.tooltip.check_visible_and_update)(tooltip_bounds, self, cx);
            if !is_visible {
                continue;
            }

            self.with_absolute_element_offset(tooltip_bounds.origin, |window| {
                element.prepaint(window, cx)
            });

            self.tooltip_bounds = Some(TooltipBounds {
                id: tooltip_request.id,
                bounds: tooltip_bounds,
            });
            return Some(element);
        }
        None
    }

    fn prepaint_deferred_draws(&mut self, start_ix: usize, cx: &mut App) {
        assert_eq!(self.element_id_stack.len(), 0);

        // Process deferred draws in multiple rounds to support nesting.
        // Each round processes all newly discovered active deferred draws, which
        // may register nested deferred draws (either fresh or via reused records).
        // Each deferred draw owns a standalone FrameRecord, which is attached to
        // the root in global priority order once all rounds complete.
        let mut round_start = start_ix;
        let mut depth = 0;
        loop {
            let round_end = self.rendered_frame.active_deferred_draws.len();
            if round_start == round_end {
                break;
            }
            // Limit maximum nesting depth to prevent infinite loops.
            assert!(depth < 10, "Exceeded maximum (10) deferred depth");
            depth += 1;

            let deferred_draws = &self.rendered_frame.deferred_draws;
            self.rendered_frame.active_deferred_draws[round_start..round_end]
                .sort_by_key(|&id| deferred_draws[id].priority);

            for index in round_start..round_end {
                let draw_id = self.rendered_frame.active_deferred_draws[index];
                let element = self.rendered_frame.deferred_draws[draw_id].element.take();
                if let Some(mut element) = element {
                    let (parent_node, current_view, rem_size, absolute_offset, content_mask) = {
                        let deferred_draw = &self.rendered_frame.deferred_draws[draw_id];
                        self.element_id_stack
                            .clone_from(&deferred_draw.element_id_stack);
                        self.text_style_stack
                            .clone_from(&deferred_draw.text_style_stack);
                        (
                            deferred_draw.parent_node,
                            deferred_draw.current_view,
                            deferred_draw.rem_size,
                            deferred_draw.absolute_offset,
                            deferred_draw.content_mask,
                        )
                    };
                    self.rendered_frame
                        .dispatch_tree
                        .set_active_node(parent_node);
                    let layout_start = self.text_system.layout_index();
                    let a11y_mark = self.a11y.mark();
                    let record_id = self.rendered_frame.records.begin_standalone_prepaint();
                    let ((), accessed_entities) = cx.detect_accessed_entities(|cx| {
                        self.with_rendered_view(current_view, |window| {
                            window.with_rem_size(Some(rem_size), |window| {
                                window.with_absolute_element_offset(absolute_offset, |window| {
                                    window.with_content_mask(content_mask, |window| {
                                        window.without_islands(|window| {
                                            element.prepaint(window, cx);
                                        });
                                    });
                                });
                            });
                        });
                    });
                    self.rendered_frame.records.end_record();
                    let prepaint_layouts = (
                        self.rendered_frame.records.generation(),
                        layout_start..self.text_system.layout_index(),
                    );
                    let a11y = self.a11y.record_prepaint(a11y_mark);
                    let deferred_draw = &mut self.rendered_frame.deferred_draws[draw_id];
                    deferred_draw.a11y = a11y;
                    deferred_draw.record = Some(record_id);
                    deferred_draw.prepaint_layouts = prepaint_layouts;
                    deferred_draw.accessed_entities = accessed_entities;
                    deferred_draw.element = Some(element);
                    self.element_id_stack.clear();
                    self.text_style_stack.clear();
                } else {
                    let deferred_draw = &self.rendered_frame.deferred_draws[draw_id];
                    let record_id = deferred_draw
                        .record
                        .expect("reused deferred draw must have a record");
                    let parent_node = deferred_draw.parent_node;
                    cx.replay_accessed_entities(&deferred_draw.accessed_entities);
                    if self.a11y.is_active()
                        && let Some(recording) = &deferred_draw.a11y
                    {
                        self.a11y.replay_prepaint(recording, None, self.focus);
                    }
                    self.rendered_frame.records.mark_used(record_id);
                    self.attach_reused_prepaint_subtree(record_id, Some(parent_node));
                }
            }

            round_start = round_end;
        }

        // Attach this batch's active deferred draw records to the root in priority
        // order so hit-testing, tooltips, and native views respect priority directly.
        let deferred_draws = &self.rendered_frame.deferred_draws;
        self.rendered_frame.active_deferred_draws[start_ix..]
            .sort_by_key(|&id| deferred_draws[id].priority);
        for index in start_ix..self.rendered_frame.active_deferred_draws.len() {
            let draw_id = self.rendered_frame.active_deferred_draws[index];
            let record_id = self.rendered_frame.deferred_draws[draw_id]
                .record
                .expect("prepainted deferred draw must have a record");
            self.rendered_frame.records.attach_prepaint_child(record_id);
        }
    }

    fn paint_deferred_draws(&mut self, range: Range<usize>, cx: &mut App) {
        assert_eq!(self.element_id_stack.len(), 0);

        for index in range {
            let draw_id = self.rendered_frame.active_deferred_draws[index];
            let element = self.rendered_frame.deferred_draws[draw_id].element.take();
            let record_id = self.rendered_frame.deferred_draws[draw_id]
                .record
                .expect("prepainted deferred draw must have a record");

            if let Some(mut element) = element {
                let (parent_node, current_view, content_mask, rem_size) = {
                    let deferred_draw = &self.rendered_frame.deferred_draws[draw_id];
                    self.element_id_stack
                        .clone_from(&deferred_draw.element_id_stack);
                    (
                        deferred_draw.parent_node,
                        deferred_draw.current_view,
                        deferred_draw.content_mask,
                        deferred_draw.rem_size,
                    )
                };
                self.rendered_frame
                    .dispatch_tree
                    .set_active_node(parent_node);
                let layout_start = self.text_system.layout_index();
                let a11y_mark = self.a11y.mark();
                let accessed_entities = self.record_paint(record_id, |window| {
                    let ((), accessed_entities) = cx.detect_accessed_entities(|cx| {
                        window.with_rendered_view(current_view, |window| {
                            window.with_content_mask(content_mask, |window| {
                                window.with_rem_size(Some(rem_size), |window| {
                                    element.paint(window, cx);
                                });
                            });
                        });
                    });
                    accessed_entities
                });
                let paint_layouts = (
                    self.rendered_frame.records.generation(),
                    layout_start..self.text_system.layout_index(),
                );
                let deferred_draw = &mut self.rendered_frame.deferred_draws[draw_id];
                self.a11y.record_paint(a11y_mark, &mut deferred_draw.a11y);
                deferred_draw.accessed_entities.extend(accessed_entities);
                deferred_draw.paint_layouts = paint_layouts;
                self.element_id_stack.clear();
            } else {
                let (mut prepaint_layouts, mut paint_layouts) = {
                    let deferred_draw = &self.rendered_frame.deferred_draws[draw_id];
                    (
                        deferred_draw.prepaint_layouts.clone(),
                        deferred_draw.paint_layouts.clone(),
                    )
                };
                self.reuse_paint_record(record_id, &mut prepaint_layouts, &mut paint_layouts);
                let deferred_draw = &mut self.rendered_frame.deferred_draws[draw_id];
                if self.a11y.is_active()
                    && let Some(recording) = &deferred_draw.a11y
                {
                    self.a11y.replay_paint(recording, self.focus);
                }
                deferred_draw.prepaint_layouts = prepaint_layouts;
                deferred_draw.paint_layouts = paint_layouts;
            }
        }
    }

    #[inline]
    pub(super) fn record_prepaint<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> R,
    ) -> (FrameRecordId, R) {
        let id = self.rendered_frame.records.begin_prepaint();
        let result = f(self);
        self.rendered_frame.records.end_record();
        (id, result)
    }

    #[inline]
    pub(super) fn record_paint<R>(
        &mut self,
        id: FrameRecordId,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.rendered_frame.records.begin_paint(id);
        let result = f(self);
        self.rendered_frame.records.end_record();
        if self.rendered_frame.records.is_at_root() {
            self.rendered_frame
                .records
                .flatten_record(id, &mut self.rendered_frame.scene);
        }
        result
    }

    pub(super) fn reuse_prepaint_record(&mut self, id: FrameRecordId) {
        self.rendered_frame.records.reuse_prepaint(id);
        let parent = self.rendered_frame.dispatch_tree.active_node_id();
        self.attach_reused_prepaint_subtree(id, parent);
    }

    fn attach_reused_prepaint_subtree(
        &mut self,
        id: FrameRecordId,
        parent: Option<DispatchNodeId>,
    ) {
        if let Some(root_dispatch) = self.rendered_frame.records.first_dispatch_node(id) {
            self.rendered_frame
                .dispatch_tree
                .set_parent(root_dispatch, parent);
            if self.rendered_frame.focus.is_none()
                && let Some(focus_id) = self.focus
                && self
                    .rendered_frame
                    .dispatch_tree
                    .focus_is_within(focus_id, root_dispatch)
            {
                self.rendered_frame.focus = Some(focus_id);
            }
        }
        self.rendered_frame
            .records
            .deferred_draws_in(id, &mut self.rendered_frame.active_deferred_draws);
    }

    pub(super) fn outer_groups_match(&self, id: FrameRecordId) -> bool {
        let cur_depth = self.rendered_frame.records.depth() as u32;
        self.rendered_frame.records.outer_groups_match(
            id,
            cur_depth,
            &|hitbox_id| hitbox_id.is_hovered(self),
            &|name| {
                self.prepaint_group_hover
                    .iter()
                    .rev()
                    .find(|(group, _, _)| group == name)
                    .map(|(_, depth, contains_mouse)| (*depth, *contains_mouse))
            },
        )
    }

    pub(super) fn rebind_reused_outer_groups(&mut self, id: FrameRecordId, cx: &App) {
        let cur_depth = self.rendered_frame.records.depth() as u32;
        let mut hover_changed = false;
        let mut min_outer_depth: Option<u32> = None;
        self.rendered_frame.records.rebind_outer_groups(
            id,
            cur_depth,
            &mut |name, cell, was_hovered, push_depth| {
                if push_depth < cur_depth {
                    min_outer_depth =
                        Some(min_outer_depth.map_or(push_depth, |min| min.min(push_depth)));
                }
                if let Some(cell) = cell
                    && let Some(hitbox_id) =
                        crate::elements::GroupHitboxes::current_hitbox(name, cx)
                {
                    cell.set(hitbox_id);
                    if hitbox_id.is_hovered(self) != was_hovered {
                        hover_changed = true;
                    }
                }
            },
        );
        if let Some(depth) = min_outer_depth {
            self.rendered_frame
                .records
                .mark_ancestors_have_outer_groups(depth as usize);
        }
        if hover_changed {
            self.request_animation_frame();
        }
    }

    pub(super) fn reuse_paint_record(
        &mut self,
        id: FrameRecordId,
        prepaint_layouts: &mut (u64, Range<LineLayoutIndex>),
        paint_layouts: &mut (u64, Range<LineLayoutIndex>),
    ) {
        self.rendered_frame.records.reuse_paint(id);
        if self.rendered_frame.records.is_at_root() {
            self.rendered_frame
                .records
                .flatten_record(id, &mut self.rendered_frame.scene);
        }
        self.reuse_line_layouts(prepaint_layouts);
        self.reuse_line_layouts(paint_layouts);
    }

    fn reuse_line_layouts(&mut self, layouts: &mut (u64, Range<LineLayoutIndex>)) {
        let current_gen = self.rendered_frame.records.generation();
        let prev_gen = current_gen.saturating_sub(1);
        if layouts.0 != 0 && layouts.0 == prev_gen {
            let start = self.text_system.layout_index();
            self.text_system.reuse_layouts(layouts.1.clone());
            *layouts = (current_gen, start..self.text_system.layout_index());
        }
    }

    /// Push a text style onto the stack, and call a function with that style active.
    /// Use [`Window::text_style`] to get the current, combined text style. This method
    /// should only be called as part of element drawing.
    pub fn with_text_style<F, R>(&mut self, style: Option<TextStyleRefinement>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        self.invalidator.debug_assert_paint_or_prepaint();
        if let Some(style) = style {
            self.text_style_stack.push(style);
            let result = f(self);
            self.text_style_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// Updates the cursor style at the platform level. This method should only be called
    /// during the paint phase of element drawing.
    pub fn set_cursor_style(&mut self, style: CursorStyle, hitbox: &Hitbox) {
        self.invalidator.debug_assert_paint();
        self.rendered_frame
            .records
            .push_cursor_style(CursorStyleRequest {
                hitbox_id: Some(hitbox.id),
                style,
            });
    }

    /// Updates the cursor style for the entire window at the platform level. A cursor
    /// style using this method will have precedence over any cursor style set using
    /// `set_cursor_style`. This method should only be called during the paint
    /// phase of element drawing.
    pub fn set_window_cursor_style(&mut self, style: CursorStyle) {
        self.invalidator.debug_assert_paint();
        self.rendered_frame
            .records
            .push_cursor_style(CursorStyleRequest {
                hitbox_id: None,
                style,
            });
    }

    /// Sets a tooltip to be rendered for the upcoming frame. This method should only be called
    /// during the paint phase of element drawing.
    pub fn set_tooltip(&mut self, tooltip: AnyTooltip) -> TooltipId {
        self.invalidator.debug_assert_prepaint();
        let id = TooltipId(post_inc(&mut self.next_tooltip_id.0));
        self.rendered_frame
            .records
            .push_tooltip_request(TooltipRequest { id, tooltip });
        id
    }

    /// Invoke the given function with the given content mask after intersecting it
    /// with the current mask. This method should only be called during element drawing.
    // This function is called in a highly recursive manner in editor
    // prepainting, make sure its inlined to reduce the stack burden
    #[inline]
    pub fn with_content_mask<R>(
        &mut self,
        mask: Option<ContentMask<Pixels>>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        if let Some(mask) = mask {
            // A clip that reaches an edge lets its content on past it, into the overscan. A
            // movable view takes the clips inside it along, so there only the one around it does.
            let mask = ContentMask {
                bounds: match self.movable_clip {
                    Some(_) => mask.bounds,
                    None => self.past_edges(mask.bounds),
                },
            }
            .intersect(&self.content_mask());
            self.content_mask_stack.push(mask);
            let result = f(self);
            self.content_mask_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// Updates the global element offset relative to the current offset. This is used to implement
    /// scrolling. This method should only be called during the prepaint phase of element drawing.
    pub fn with_element_offset<R>(
        &mut self,
        offset: Point<Pixels>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();

        if offset.is_zero() {
            return f(self);
        };

        let abs_offset = self.element_offset() + offset;
        self.with_absolute_element_offset(abs_offset, f)
    }

    /// Updates the global element offset based on the given offset. This is used to implement
    /// drag handles and other manual painting of elements. This method should only be called during
    /// the prepaint phase of element drawing.
    pub fn with_absolute_element_offset<R>(
        &mut self,
        offset: Point<Pixels>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();
        self.element_offset_stack.push(offset);
        let result = f(self);
        self.element_offset_stack.pop();
        result
    }

    pub(crate) fn with_element_opacity<R>(
        &mut self,
        opacity: Option<f32>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();

        let Some(opacity) = opacity else {
            return f(self);
        };

        let previous_opacity = self.element_opacity;
        self.element_opacity = previous_opacity * opacity;
        let result = f(self);
        self.element_opacity = previous_opacity;
        result
    }

    /// Perform prepaint on child elements in a "retryable" manner, so that any side effects
    /// of prepaints can be discarded before prepainting again. This is used to support autoscroll
    /// where we need to prepaint children to detect the autoscroll bounds, then adjust the
    /// element offset and prepaint again. See [`crate::List`] for an example. This method should only be
    /// called during the prepaint phase of element drawing.
    pub fn transact<T, U>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, U>) -> Result<T, U> {
        self.invalidator.debug_assert_prepaint();
        let checkpoint = PrepaintCheckpoint::begin(self);
        let result = f(self);
        checkpoint.finish(self, &result);
        result
    }

    /// When you call this method during [`Element::prepaint`], containing elements will attempt to
    /// scroll to cause the specified bounds to become visible. When they decide to autoscroll, they will call
    /// [`Element::prepaint`] again with a new set of bounds. See [`crate::List`] for an example of an element
    /// that supports this method being called on the elements it contains. This method should only be
    /// called during the prepaint phase of element drawing.
    pub fn request_autoscroll(&mut self, bounds: Bounds<Pixels>) {
        self.invalidator.debug_assert_prepaint();
        self.requested_autoscroll = Some(bounds);
    }

    /// This method can be called from a containing element such as [`crate::List`] to support the autoscroll behavior
    /// described in [`Self::request_autoscroll`].
    pub fn take_autoscroll(&mut self) -> Option<Bounds<Pixels>> {
        self.invalidator.debug_assert_prepaint();
        self.requested_autoscroll.take()
    }

    /// Asynchronously load an asset, if the asset hasn't finished loading this will return None.
    /// Your view will be re-drawn once the asset has finished loading.
    ///
    /// Note that the multiple calls to this method will only result in one `Asset::load` call at a
    /// time.
    pub fn use_asset<A: Asset>(&mut self, source: &A::Source, cx: &mut App) -> Option<A::Output> {
        cx.asset_entry::<A>(source).use_by(self.current_view())
    }

    /// Asynchronously load an asset, if the asset hasn't finished loading or doesn't exist this will return None.
    /// Your view will not be re-drawn once the asset has finished loading.
    ///
    /// Note that the multiple calls to this method will only result in one `Asset::load` call at a
    /// time.
    pub fn get_asset<A: Asset>(&mut self, source: &A::Source, cx: &mut App) -> Option<A::Output> {
        cx.fetch_asset::<A>(source)
    }
    /// Obtain the current element offset. This method should only be called during the
    /// prepaint phase of element drawing.
    pub fn element_offset(&self) -> Point<Pixels> {
        self.invalidator.debug_assert_prepaint();
        self.element_offset_stack
            .last()
            .copied()
            .unwrap_or_default()
    }

    /// Obtain the current element opacity. This method should only be called during the
    /// prepaint phase of element drawing.
    #[inline]
    pub(crate) fn element_opacity(&self) -> f32 {
        self.invalidator.debug_assert_paint_or_prepaint();
        self.element_opacity
    }

    /// Obtain the current content mask. This method should only be called during element drawing.
    pub fn content_mask(&self) -> ContentMask<Pixels> {
        self.invalidator.debug_assert_paint_or_prepaint();
        let frame = Bounds {
            origin: Point::default(),
            size: self.viewport_size + self.backdrop_overscan_pixels(),
        };
        match self.content_mask_stack.last() {
            // A mask an ancestor carried past the edges stops at them inside a scaled layer. A
            // movable view keeps what it draws past them, to replay it once it moves into view.
            Some(mask) if self.goes_past_no_edge() && self.movable_clip.is_none() => ContentMask {
                bounds: mask.bounds.intersect(&frame),
            },
            Some(mask) => *mask,
            None => ContentMask { bounds: frame },
        }
    }

    /// Provide elements in the called function with a new namespace in which their identifiers must be unique.
    /// This can be used within a custom element to distinguish multiple sets of child elements.
    pub fn with_element_namespace<R>(
        &mut self,
        element_id: impl Into<ElementId>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.element_id_stack.push(element_id.into());
        let result = f(self);
        self.element_id_stack.pop();
        result
    }

    /// Use a piece of state that exists as long this element is being rendered in consecutive frames.
    pub fn use_keyed_state<S: 'static>(
        &mut self,
        key: impl Into<ElementId>,
        cx: &mut App,
        init: impl FnOnce(&mut Self, &mut Context<S>) -> S,
    ) -> Entity<S> {
        let current_view = self.current_view();
        self.with_global_id(key.into(), |global_id, window| {
            window.with_element_state_mut(global_id, |state, window| {
                state
                    .get_or_insert_with(|| {
                        let state = cx.new(|cx| init(window, cx));
                        Self::observe_keyed_state(&state, current_view, cx);
                        state
                    })
                    .clone()
            })
        })
    }

    /// Use a piece of state that exists as long this element is being rendered in consecutive frames, without needing to specify a key
    ///
    /// NOTE: This method uses the location of the caller to generate an ID for this state.
    ///       If this is not sufficient to identify your state (e.g. you're rendering a list item),
    ///       you can provide a custom ElementID using the `use_keyed_state` method.
    #[track_caller]
    pub fn use_state<S: 'static>(
        &mut self,
        cx: &mut App,
        init: impl FnOnce(&mut Self, &mut Context<S>) -> S,
    ) -> Entity<S> {
        self.use_keyed_state(
            ElementId::CodeLocation(*core::panic::Location::caller()),
            cx,
            init,
        )
    }

    /// Updates or initializes state for an element with the given id that lives across multiple
    /// frames. If an element with this ID existed in the rendered frame, its state will be passed
    /// to the given closure. The state returned by the closure will be stored so it can be referenced
    /// when drawing the next frame. This method should only be called as part of element drawing.
    #[inline(always)]
    pub fn with_element_state<S, R>(
        &mut self,
        global_id: &GlobalElementId,
        f: impl FnOnce(Option<S>, &mut Self) -> (R, S),
    ) -> R
    where
        S: 'static,
    {
        self.with_element_state_mut(global_id, |slot, window| {
            let (result, state) = f(slot.take(), window);
            *slot = Some(state);
            result
        })
    }

    /// Borrows an element's state during drawing without moving it out of storage.
    /// The slot is `None` on first use. Initialize it with [`Option::get_or_insert_with`]
    /// or [`Option::get_or_insert_default`] to reuse the value across frames.
    ///
    /// # Panics
    ///
    /// Panics if the callback leaves the slot empty.
    #[inline(always)]
    pub fn with_element_state_mut<S: 'static, R>(
        &mut self,
        global_id: &GlobalElementId,
        f: impl FnOnce(&mut Option<S>, &mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();

        let (key, state) = self.take_element_state(global_id, TypeId::of::<S>());
        let mut state = state.unwrap_or_else(|| ElementStateBox {
            inner: Box::new(None::<S>),
            #[cfg(debug_assertions)]
            type_name: std::any::type_name::<S>(),
        });
        let slot = state.inner.downcast_mut::<Option<S>>().unwrap_or_else(|| {
            #[cfg(debug_assertions)]
            panic!(
                "invalid element state type for id, requested {:?}, actual: {:?}",
                std::any::type_name::<S>(),
                state.type_name
            );
            #[cfg(not(debug_assertions))]
            panic!(
                "invalid element state type for id, requested {:?}",
                std::any::type_name::<S>()
            );
        });
        let result = f(slot, self);
        assert!(
            slot.is_some(),
            "element state must be initialized before returning"
        );
        self.insert_element_state(key, state);
        result
    }

    /// Borrow default-initialized state for an identified element, or pass `None`
    /// for an anonymous element. Keep ownership out of the drawing callback.
    pub(crate) fn with_optional_state_mut<S: Default + 'static, R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        f: impl FnOnce(Option<&mut S>, &mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        match global_id {
            Some(id) => self.with_element_state_mut(id, |state, window| {
                f(Some(state.get_or_insert_default()), window)
            }),
            None => f(None, self),
        }
    }

    /// A variant of `with_element_state` that allows the element's id to be optional. This is a convenience
    /// method for elements where the element id may or may not be assigned. Prefer using `with_element_state`
    /// when the element is guaranteed to have an id.
    ///
    /// The first option means 'no ID provided'
    /// The second option means 'not yet initialized'
    pub fn with_optional_element_state<S, R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        f: impl FnOnce(Option<Option<S>>, &mut Self) -> (R, Option<S>),
    ) -> R
    where
        S: 'static,
    {
        self.invalidator.debug_assert_paint_or_prepaint();

        if let Some(global_id) = global_id {
            self.with_element_state(global_id, |state, cx| {
                let (result, state) = f(Some(state), cx);
                let state =
                    state.expect("you must return some state when you pass some element id");
                (result, state)
            })
        } else {
            let (result, state) = f(None, self);
            debug_assert!(
                state.is_none(),
                "you must not return an element state when passing None for the global id"
            );
            result
        }
    }

    /// Registers the container before painting its children, inside the optional group,
    /// so advancing from the container enters its group rather than a sibling group.
    pub(crate) fn with_element_tab_group<R>(
        &mut self,
        index: Option<isize>,
        focus_handle: Option<FocusHandle>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.with_tab_group(index, |window| {
            if let Some(focus_handle) = focus_handle {
                window
                    .rendered_frame
                    .records
                    .push_tab_stop(tab_stop::TabStopOperation::Insert(focus_handle));
            }
            f(window)
        })
    }

    /// Executes the given closure within the context of a tab group.
    #[inline]
    pub fn with_tab_group<R>(&mut self, index: Option<isize>, f: impl FnOnce(&mut Self) -> R) -> R {
        if let Some(index) = index {
            self.rendered_frame
                .records
                .push_tab_stop(tab_stop::TabStopOperation::Group(index));
            let result = f(self);
            self.rendered_frame
                .records
                .push_tab_stop(tab_stop::TabStopOperation::GroupEnd);
            result
        } else {
            f(self)
        }
    }

    /// Defers the drawing of the given element, scheduling it to be painted on top of the currently-drawn tree
    /// at a later time. The `priority` parameter determines the drawing order relative to other deferred elements,
    /// with higher values being drawn on top.
    ///
    /// When `content_mask` is provided, the deferred element will be clipped to that region during
    /// both prepaint and paint. When `None`, no additional clipping is applied.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn defer_draw(
        &mut self,
        element: AnyElement,
        absolute_offset: Point<Pixels>,
        priority: usize,
        content_mask: Option<ContentMask<Pixels>>,
    ) {
        self.invalidator.debug_assert_prepaint();
        let content_mask = content_mask.map(|mask| self.clip_around(mask));
        let parent_node = self.rendered_frame.dispatch_tree.active_node_id().unwrap();
        let draw_id = self.rendered_frame.deferred_draws.insert(DeferredDraw {
            current_view: self.current_view(),
            parent_node,
            element_id_stack: self.element_id_stack.clone(),
            text_style_stack: self.text_style_stack.clone(),
            content_mask,
            rem_size: self.rem_size(),
            priority,
            element: Some(element),
            absolute_offset,
            record: None,
            prepaint_layouts: (0, LineLayoutIndex::default()..LineLayoutIndex::default()),
            paint_layouts: (0, LineLayoutIndex::default()..LineLayoutIndex::default()),
            accessed_entities: FxHashSet::default(),
            a11y: None,
        });
        self.rendered_frame.records.push_deferred_draw(draw_id);
        self.rendered_frame.active_deferred_draws.push(draw_id);
    }

    /// Creates a new painting layer. A "layer" is a batch of geometry that are
    /// non-overlapping and have the same draw order. This is typically used
    /// for performance reasons.
    ///
    /// Layers painted inside `f` are drawn above this layer, including above
    /// what `f` paints after them.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_layer<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.invalidator.debug_assert_paint();

        self.rendered_frame.push_layer();
        let result = f(self);
        self.rendered_frame.pop_layer();
        result
    }

    /// Paint the drop (non-inset) shadows from `shadows` into the scene at the current
    /// z-index. Inset shadows are skipped; paint those with [`Self::paint_inset_shadows`]
    /// after the element's background so they layer on top of the fill.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_drop_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_smoothing: f32,
        shadows: &[BoxShadow],
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let content_mask = self.snapped_content_mask();
        let opacity = self.element_opacity();
        // The clip ends on the same device pixels as the element's fill, or a fractional edge
        // leaves a row with neither fill nor shadow.
        let element_bounds = self.snap_bounds(bounds);
        let element_corner_radii = corner_radii.scale(scale_factor);
        for shadow in shadows {
            if shadow.inset {
                continue;
            }
            // The spread grows the rounded corners with the box, as CSS does, so a ring drawn
            // with a spread keeps one width around the corners. A square corner stays square,
            // and a corner rounded less than the spread grows by less, so it does not jump to
            // the full spread.
            let spread = |radius: Pixels| {
                let reach = shadow.spread_radius;
                if radius <= Pixels::ZERO {
                    return radius;
                }
                if reach <= Pixels::ZERO {
                    return (radius + reach).max(Pixels::ZERO);
                }
                let ratio = radius / reach;
                let grow = match ratio < 1. {
                    true => reach * (1. + (ratio - 1.).powi(3)),
                    false => reach,
                };
                radius + grow
            };
            let shadow_corner_radii = Corners {
                top_left: spread(corner_radii.top_left),
                top_right: spread(corner_radii.top_right),
                bottom_right: spread(corner_radii.bottom_right),
                bottom_left: spread(corner_radii.bottom_left),
            };
            let shape_bounds =
                self.cover_bounds((bounds + shadow.offset).dilate(shadow.spread_radius));
            if shape_bounds.is_empty() {
                continue;
            }
            let blur_radius = shadow.blur_radius.scale(scale_factor);
            self.rendered_frame.insert_primitive(Shadow {
                order: 0,
                blur_radius,
                // Leave room for the tail of the blur.
                bounds: shape_bounds.dilate(blur_radius * 3.),
                content_mask,
                corner_radii: Corners::default(),
                color: shadow.color.opacity(opacity),
                shape_bounds,
                shape_corner_radii: shadow_corner_radii.scale(scale_factor),
                inset: false.into(),
                element_corner_smoothing: corner_smoothing,
                element_bounds,
                element_corner_radii,
            });
        }
    }

    /// Paint the inset shadows from `shadows` into the scene at the current z-index. Should
    /// be called after the element's background so the shadow layers on top of the fill.
    /// Drop shadows are skipped; paint those with [`Self::paint_drop_shadows`] before the background.
    pub fn paint_inset_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_smoothing: f32,
        shadows: &[BoxShadow],
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let content_mask = self.snapped_content_mask();
        let opacity = self.element_opacity();
        let element_bounds = self.snap_bounds(bounds);
        let element_corner_radii = corner_radii.scale(scale_factor);
        for shadow in shadows {
            if !shadow.inset {
                continue;
            }
            let hole = (bounds + shadow.offset).dilate(-shadow.spread_radius);
            // Keep an empty hole empty rather than letting cover_bounds expand a fractional
            // collapsed rect into a 1px hole.
            let shape_bounds = if hole.is_empty() {
                Bounds::default()
            } else {
                self.cover_bounds(hole)
            };
            // Clamp at zero so a large spread can't produce negative radii, which would
            // break the SDF in the shader.
            let zero = Pixels::ZERO;
            let hole_corner_radii = Corners {
                top_left: (corner_radii.top_left - shadow.spread_radius).max(zero),
                top_right: (corner_radii.top_right - shadow.spread_radius).max(zero),
                bottom_right: (corner_radii.bottom_right - shadow.spread_radius).max(zero),
                bottom_left: (corner_radii.bottom_left - shadow.spread_radius).max(zero),
            };
            self.rendered_frame.insert_primitive(Shadow {
                order: 0,
                blur_radius: shadow.blur_radius.scale(scale_factor),
                bounds: element_bounds,
                content_mask,
                corner_radii: element_corner_radii,
                color: shadow.color.opacity(opacity),
                shape_bounds,
                shape_corner_radii: hole_corner_radii.scale(scale_factor),
                inset: true.into(),
                element_corner_smoothing: corner_smoothing,
                element_bounds,
                element_corner_radii,
            });
        }
    }

    fn largest_border_interior(quad: &Quad) -> Bounds<ScaledPixels> {
        let size = quad.bounds.size;
        let diagonal = (size.width.0 * size.width.0 + size.height.0 * size.height.0).sqrt();
        if diagonal == 0. {
            return Bounds::default();
        }
        // The interior's corners sit on the corner arcs. Taking the angle along
        // the arc whose tangent is the quad's aspect ratio stays within 1% of
        // the largest interior.
        let cos = size.height.0 / diagonal;
        let sin = size.width.0 / diagonal;

        // A corner's inner border edge is a quarter ellipse around the
        // corner's center, with the border widths taken off its radius.
        // Smoothed corners offset their outer curve by the wider border on
        // both axes in the shader, so use that width for both coordinates
        // inside a rounded corner.
        let smoothed = quad.corner_smoothing > 0.0;
        let corner_inset = |radius: ScaledPixels, width_x: ScaledPixels, width_y: ScaledPixels| {
            if smoothed && radius > ScaledPixels(0.0) {
                let w = width_x.max(width_y);
                let inner = (radius - w).max(ScaledPixels(0.0));
                point(
                    width_x.max(radius - inner * cos),
                    width_y.max(radius - inner * sin),
                )
            } else {
                point(
                    width_x.max(radius - (radius - width_x) * cos),
                    width_y.max(radius - (radius - width_y) * sin),
                )
            }
        };

        // A smoothed corner starts further along each edge than its radius and bulges past the
        // round corner of that reach, so a round corner of the reach bounds it from inside.
        let reach = 1.0 + SQUIRCLE_REACH * quad.corner_smoothing.clamp(0.0, 1.0);
        let radii = &Corners {
            top_left: quad.corner_radii.top_left * reach,
            top_right: quad.corner_radii.top_right * reach,
            bottom_right: quad.corner_radii.bottom_right * reach,
            bottom_left: quad.corner_radii.bottom_left * reach,
        };
        let widths = &quad.border_widths;
        let top_left = corner_inset(radii.top_left, widths.left, widths.top);
        let top_right = corner_inset(radii.top_right, widths.right, widths.top);
        let bottom_right = corner_inset(radii.bottom_right, widths.right, widths.bottom);
        let bottom_left = corner_inset(radii.bottom_left, widths.left, widths.bottom);

        let antialias_inset = point(ScaledPixels(1.0), ScaledPixels(1.0));
        Bounds::from_corners(
            quad.bounds.origin
                + point(top_left.x.max(bottom_left.x), top_left.y.max(top_right.y))
                + antialias_inset,
            quad.bounds.bottom_right()
                - point(
                    top_right.x.max(bottom_right.x),
                    bottom_left.y.max(bottom_right.y),
                )
                - antialias_inset,
        )
    }

    /// Paint one or more quads into the scene for the next frame at the current stacking context.
    /// Quads are colored rectangular regions with an optional background, border, and corner radius.
    /// see [`fill`], [`outline`], and [`quad`] to construct this type.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    ///
    /// Note that the `quad.corner_radii` are allowed to exceed the bounds, creating sharp corners
    /// where the circular arcs meet. This will not display well when combined with dashed borders.
    /// Use `Corners::clamp_radii_for_quad_size` if the radii should fit within the bounds.
    /// Radii that fit within the bounds also fit within the painted quad after its edges are
    /// rounded to device pixels.
    pub fn paint_quad(&mut self, quad: impl Into<SmoothQuad>) {
        self.invalidator.debug_assert_paint();

        let SmoothQuad {
            quad,
            corner_smoothing,
        } = quad.into();

        let opacity = self.element_opacity();
        let snapped_bounds = self.snap_bounds(quad.bounds);
        let snapped_border_widths = self.snap_border_widths(quad.border_widths);
        let corner_radii =
            self.snap_corner_radii(quad.corner_radii, quad.bounds.size, snapped_bounds.size);
        let quad = Quad {
            order: 0,
            bounds: snapped_bounds,
            content_mask: self.snapped_content_mask(),
            background: quad.background.opacity(opacity),
            border_color: quad.border_color.opacity(opacity),
            corner_radii,
            border_widths: snapped_border_widths,
            border_style: quad.border_style,
            corner_smoothing,
            pad: 0,
        };
        self.insert_quad(quad);
    }

    fn insert_quad(&mut self, quad: Quad) {
        let has_background = !quad.background.is_transparent();
        let has_border =
            quad.border_widths != Edges::default() && !quad.border_color.is_transparent();
        if !has_background && !has_border {
            return;
        }

        let is_rectangle =
            quad.border_widths == Edges::default() && quad.corner_radii == Corners::default();
        // Splitting a filled quad only lets the depth pre-pass draw its interior, so without the
        // pre-pass it goes in whole and only a border-only quad is split around its interior.
        if has_background && (is_rectangle || !DEPTH_PREPASS) {
            let strips = self.strips_past_edges(&quad);
            match strips.is_empty() {
                true => self.rendered_frame.insert_primitive(quad),
                // The strips take the quad's order, so a backdrop the quad tints blurs none of
                // them.
                false => self
                    .rendered_frame
                    .insert_as_one(iter::once(quad).chain(strips)),
            }
            return;
        }

        let plain_border = DEPTH_PREPASS
            && quad.corner_radii == Corners::default()
            && quad.border_style == BorderStyle::Solid
            && (!has_background || quad.border_color.is_opaque());

        // Splitting off the interior leaves only the strips around it for the
        // border and corner shading.
        let outer_bounds = quad.bounds;
        let inner_bounds = if plain_border {
            quad.bounds.extend(quad.border_widths.map(|width| -*width))
        } else {
            Self::largest_border_interior(&quad)
        };

        // A plain border's strips can be plain rectangles of the border color.
        // Otherwise, each strip is the whole quad masked to the strip, so the
        // border, corners and gradients are still shaded relative to the full quad.
        let strip_quad = if plain_border {
            Quad {
                background: quad.border_color.into(),
                border_widths: Edges::default(),
                ..quad
            }
        } else {
            quad
        };

        if inner_bounds.is_empty() {
            self.rendered_frame.insert_primitive(strip_quad);
            return;
        }

        if has_background {
            self.rendered_frame.insert_primitive(Quad {
                content_mask: ContentMask {
                    bounds: quad.content_mask.bounds.intersect(&inner_bounds),
                },
                border_widths: Edges::default(),
                corner_radii: Corners::default(),
                ..quad
            });
        }

        let strips = [
            // Top
            Bounds::from_corners(
                outer_bounds.origin,
                point(outer_bounds.right(), inner_bounds.top()),
            ),
            // Bottom
            Bounds::from_corners(
                point(outer_bounds.left(), inner_bounds.bottom()),
                outer_bounds.bottom_right(),
            ),
            // Left
            Bounds::from_corners(
                point(outer_bounds.left(), inner_bounds.top()),
                inner_bounds.bottom_left(),
            ),
            // Right
            Bounds::from_corners(
                inner_bounds.top_right(),
                point(outer_bounds.right(), inner_bounds.bottom()),
            ),
        ];

        for strip in strips {
            self.rendered_frame.insert_primitive(Quad {
                content_mask: ContentMask {
                    bounds: quad.content_mask.bounds.intersect(&strip),
                },
                ..strip_quad
            });
        }
    }

    /// Paint the given `Path` into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_path(&mut self, path: Path, color: impl Into<Background>) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let content_mask = self.content_mask();
        let opacity = self.element_opacity();
        let color: Background = color.into();
        self.rendered_frame.insert_primitive(PaintedPath::new(
            path,
            scale_factor,
            content_mask,
            color.opacity(opacity),
        ));
    }

    /// Paint an underline into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_underline(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
    ) {
        self.invalidator.debug_assert_paint();
        if !self.snapping.on_grid() && !style.wavy {
            self.paint_gliding_underline(origin, width, style, &[]);
            return;
        }
        let underline = self.underline(origin, width, style);
        self.rendered_frame.insert_primitive(underline);
    }

    /// Paint a strikethrough into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_strikethrough(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &StrikethroughStyle,
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let height = style.thickness;
        let bounds = Bounds {
            origin: origin.map(|c| ScaledPixels(round_to_device_pixel(c.0, scale_factor))),
            size: size(self.snap_stroke(width), self.snap_stroke(height)),
        };
        let opacity = self.element_opacity();

        self.rendered_frame.insert_primitive(Underline {
            order: 0,
            wave_thickness: self.wave_thickness(style.thickness),
            bounds,
            content_mask: self.snapped_content_mask(),
            thickness: self.snap_stroke(style.thickness),
            color: style.color.unwrap_or_default().opacity(opacity),
            wavy: false.into(),
        });
    }

    /// Paints a monochrome (non-emoji) glyph into the scene for the next frame at the current z-index.
    ///
    /// The y component of the origin is the baseline of the glyph.
    /// You should generally prefer to use the [`ShapedLine::paint`](crate::ShapedLine::paint) or
    /// [`WrappedLine::paint`](crate::WrappedLine::paint) methods in the [`TextSystem`](crate::TextSystem).
    /// This method is only useful if you need to paint a single glyph that has already been shaped.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_glyph(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
        color: Hsla,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let mut state = self.glyph_paint_state();
        let run = self.prepare_glyph_run(&mut state, font_id, font_size, color);
        self.paint_glyph_with_state(&run, origin, glyph_id)
    }

    /// Captures what painting glyphs needs from the window, so that painting a line computes
    /// it once rather than for every glyph.
    pub(crate) fn glyph_paint_state(&self) -> GlyphPaintState {
        GlyphPaintState {
            content_mask: self.snapped_content_mask(),
            resolved_font: None,
            subpixel_rendering: false,
            raw_color: None,
            color: Hsla::default(),
            dilation: 0,
        }
    }

    pub(crate) fn prepare_glyph_run(
        &self,
        state: &mut GlyphPaintState,
        font_id: FontId,
        font_size: Pixels,
        color: Hsla,
    ) -> PreparedGlyphRun {
        if state.resolved_font != Some((font_id, font_size)) {
            state.resolved_font = Some((font_id, font_size));
            state.subpixel_rendering = self.can_use_subpixel_rendering
                && match self.text_rendering_mode.get() {
                    TextRenderingMode::PlatformDefault => self
                        .text_system()
                        .recommended_rendering_mode(font_id, font_size),
                    mode @ (TextRenderingMode::Subpixel | TextRenderingMode::Grayscale) => mode,
                } == TextRenderingMode::Subpixel;
        }
        if state.raw_color != Some(color) {
            state.raw_color = Some(color);
            state.dilation = self.text_system().glyph_dilation_for_color(color);
            state.color = color.opacity(self.element_opacity);
        }
        PreparedGlyphRun {
            content_mask: state.content_mask,
            font_id,
            font_size,
            subpixel_rendering: state.subpixel_rendering,
            color: state.color,
            dilation: state.dilation,
        }
    }

    pub(crate) fn paint_glyph_with_state(
        &mut self,
        state: &PreparedGlyphRun,
        origin: Point<Pixels>,
        glyph_id: GlyphId,
    ) -> Result<()> {
        if state.color.a <= 0. {
            return Ok(());
        }
        let scale_factor = self.scale_factor;
        let glyph_origin = origin.scale(scale_factor);

        let quantize = |at: Point<ScaledPixels>, variants_x: u8, variants_y: u8| {
            Point::new(
                round_half_toward_zero(at.x.0 * variants_x as f32) / variants_x as f32,
                round_half_toward_zero(at.y.0 * variants_y as f32) / variants_y as f32,
            )
        };
        let quantized_origin = match (self.snapping.snapped, self.snapping.gliding) {
            (true, false) => quantize(glyph_origin, SUBPIXEL_VARIANTS_X / 2, 1),
            // Text an animation moves sits where it sits at rest within the box it belongs to,
            // and that box carries it by the fraction of a pixel it is off the grid.
            (true, true) => {
                let anchor = self.snapping.glide_origin;
                let within = quantize(glyph_origin - anchor, SUBPIXEL_VARIANTS_X / 2, 1);
                let at = point(
                    ScaledPixels(anchor.x.0 + within.x),
                    ScaledPixels(anchor.y.0 + within.y),
                );
                quantize(at, SUBPIXEL_VARIANTS_X, SUBPIXEL_VARIANTS_Y)
            }
            (false, _) => quantize(glyph_origin, SUBPIXEL_VARIANTS_X, SUBPIXEL_VARIANTS_Y),
        };
        // the variant is the distance past the pixel below, so a glyph at a negative fraction keeps
        // its place too
        let subpixel_variant = Point::new(
            ((quantized_origin.x - quantized_origin.x.floor()) * SUBPIXEL_VARIANTS_X as f32).round()
                as u8,
            ((quantized_origin.y - quantized_origin.y.floor()) * SUBPIXEL_VARIANTS_Y as f32).round()
                as u8,
        );
        let integer_origin = quantized_origin.map(|c| ScaledPixels(c.floor()));
        let params = RenderGlyphParams {
            font_id: state.font_id,
            glyph_id,
            font_size: state.font_size,
            subpixel_variant,
            scale_factor,
            is_emoji: false,
            subpixel_rendering: state.subpixel_rendering,
            dilation: state.dilation,
            hinted: self.snapping.snapped,
        };

        if let Some((bounds, tile)) = self.glyph_cache.resolve_glyph(
            params,
            integer_origin,
            state.content_mask.bounds,
            &self.text_system,
            self.sprite_atlas.as_ref(),
        )? {
            if state.subpixel_rendering {
                self.rendered_frame.insert_primitive(SubpixelSprite {
                    order: 0,
                    pad: 0,
                    bounds,
                    content_mask: state.content_mask,
                    color: state.color,
                    tile,
                    transformation: TransformationMatrix::unit(),
                });
            } else {
                self.rendered_frame.insert_primitive(MonochromeSprite {
                    order: 0,
                    animation: SpriteAnimationId::NONE,
                    bounds,
                    content_mask: state.content_mask,
                    color: state.color,
                    tile,
                    transformation: TransformationMatrix::unit(),
                });
            }
        }
        Ok(())
    }

    /// Paints an emoji glyph into the scene for the next frame at the current z-index.
    ///
    /// The y component of the origin is the baseline of the glyph.
    /// You should generally prefer to use the [`ShapedLine::paint`](crate::ShapedLine::paint) or
    /// [`WrappedLine::paint`](crate::WrappedLine::paint) methods in the [`TextSystem`](crate::TextSystem).
    /// This method is only useful if you need to paint a single emoji that has already been shaped.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_emoji(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let state = self.glyph_paint_state();
        self.paint_emoji_with_state(&state, origin, font_id, glyph_id, font_size)
    }

    pub(crate) fn paint_emoji_with_state(
        &mut self,
        state: &GlyphPaintState,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
    ) -> Result<()> {
        let scale_factor = self.scale_factor;
        let glyph_origin = origin.scale(scale_factor);
        let integer_origin = glyph_origin.map(|c| ScaledPixels(round_half_toward_zero(c.0)));
        let params = RenderGlyphParams {
            font_id,
            glyph_id,
            font_size,
            subpixel_variant: Default::default(),
            scale_factor,
            is_emoji: true,
            subpixel_rendering: false,
            dilation: 0,
            hinted: true,
        };

        if let Some((bounds, tile)) = self.glyph_cache.resolve_glyph(
            params,
            integer_origin,
            state.content_mask.bounds,
            &self.text_system,
            self.sprite_atlas.as_ref(),
        )? {
            self.rendered_frame.insert_primitive(PolychromeSprite {
                order: 0,
                corner_smoothing: 0.,
                grayscale: false.into(),
                bounds,
                corner_radii: Default::default(),
                content_mask: state.content_mask,
                tile,
                opacity: self.element_opacity,
            });
        }
        Ok(())
    }

    /// Paint a monochrome SVG into the scene for the next frame at the current stacking context.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_svg(
        &mut self,
        bounds: Bounds<Pixels>,
        path: SharedString,
        data: Option<&[u8]>,
        transformation: TransformationMatrix,
        color: Hsla,
        cx: &App,
    ) -> Result<()> {
        let content = data.map_or(SvgContent::Embedded, SvgContent::Bytes);
        self.paint_animated_svg(bounds, path, content, transformation, None, color, cx)
    }

    /// Like [`Self::paint_svg`], with an `animation` the window applies before every
    /// present, so the view isn't re-rendered to advance it.
    pub(crate) fn paint_animated_svg(
        &mut self,
        bounds: Bounds<Pixels>,
        path: SharedString,
        content: SvgContent<'_>,
        transformation: TransformationMatrix,
        animation: Option<SpriteAnimation>,
        color: Hsla,
        cx: &App,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let element_opacity = self.element_opacity();
        let bounds = self.snap_bounds(bounds);

        let mask_size = bounds
            .size
            .map(|pixels| DevicePixels::from((pixels.0 * SMOOTH_SVG_SCALE_FACTOR).ceil() as i32));
        let key = RenderSvgParams {
            path: content.atlas_path(&path),
            size: mask_size,
        };
        let max_dimension = self.sprite_atlas.max_texture_dimension();
        let Some(entry) = self.sprite_atlas.get_or_insert_svg_with(key, &mut || {
            cx.svg_renderer.with_svg(&path, content, |svg| {
                svg.render_alpha_mask(mask_size, max_dimension)
            })
        })?
        else {
            return Ok(());
        };
        let intrinsic = match entry.svg_size {
            Some(size) => size,
            None => {
                let Some(size) = cx
                    .svg_renderer
                    .with_svg(&path, content, |svg| Ok(svg.intrinsic_size()))?
                else {
                    return Ok(());
                };
                size
            }
        };
        let width = bounds.size.width;
        let height = ScaledPixels(
            (f64::from(width.0) * f64::from(intrinsic.height) / f64::from(intrinsic.width)) as f32,
        );
        let content_mask = self.snapped_content_mask();
        let svg_bounds = Bounds::centered_at(bounds.center(), size(width, height));
        let final_bounds = svg_bounds
            .map_origin(|value| match self.snapping.on_grid() {
                true => ScaledPixels(round_half_toward_zero(value.0)),
                false => value,
            })
            .map_size(|size| size.ceil());

        let sprite = MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            bounds: final_bounds,
            content_mask,
            color: color.opacity(element_opacity),
            tile: entry.tile,
            transformation,
        };
        match animation {
            Some(animation) => self
                .rendered_frame
                .insert_animated_sprite(sprite, animation),
            None => self.rendered_frame.insert_primitive(sprite),
        }

        Ok(())
    }

    /// Paint an image into the scene for the next frame at the current z-index.
    /// This method will panic if the frame_index is not valid
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    /// Paint an image into `bounds`, positioning and scaling it according to `image_bounds`.
    ///
    /// The visible region rendered is `bounds.intersect(&image_bounds)`, with `corner_radii`
    /// applied to `bounds`.
    pub fn paint_image(
        &mut self,
        bounds: Bounds<Pixels>,
        image_bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        data: Arc<RenderImage>,
        frame_index: usize,
        grayscale: bool,
    ) -> Result<()> {
        self.paint_smooth_image(
            bounds,
            image_bounds,
            corner_radii,
            0.,
            data,
            frame_index,
            grayscale,
        )
    }

    /// [`Window::paint_image`] with corners smoothed by `corner_smoothing`, from 0 for circular
    /// arcs to 1 for a squircle. See [`crate::Styled::corner_smoothing`].
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_smooth_image(
        &mut self,
        bounds: Bounds<Pixels>,
        image_bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_smoothing: f32,
        data: Arc<RenderImage>,
        frame_index: usize,
        grayscale: bool,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let visible_bounds = bounds.intersect(&image_bounds);
        if visible_bounds.size.width <= Pixels::ZERO || visible_bounds.size.height <= Pixels::ZERO {
            return Ok(());
        }
        if image_bounds.size.width <= Pixels::ZERO || image_bounds.size.height <= Pixels::ZERO {
            return Ok(());
        }

        let svg_bounds = data.svg.is_some().then(|| self.snap_bounds(image_bounds));
        let visible_bounds_snapped = match svg_bounds {
            Some(svg_bounds) => self.snap_bounds(bounds).intersect(&svg_bounds),
            None => self.snap_bounds(visible_bounds),
        };
        let content_mask = self.snapped_content_mask();
        if visible_bounds_snapped
            .intersect(&content_mask.bounds)
            .is_empty()
        {
            return Ok(());
        }

        let svg_size = svg_bounds.map(|bounds| bounds.size.map(DevicePixels::from));
        let Some(tile) = self.image_tile_for_paint(&data, frame_index, svg_size)? else {
            return Ok(());
        };

        let sub_tile = if visible_bounds == image_bounds {
            tile
        } else if let Some(svg_bounds) = svg_bounds
            && tile.bounds.size == svg_bounds.size.map(DevicePixels::from)
        {
            // Crop at the device-pixel edges the sprite is drawn at, so the raster stays
            // texel for texel instead of stretching by a pixel.
            let offset =
                (visible_bounds_snapped.origin - svg_bounds.origin).map(DevicePixels::from);
            AtlasTile {
                bounds: Bounds {
                    origin: tile.bounds.origin + offset,
                    size: visible_bounds_snapped.size.map(DevicePixels::from),
                },
                ..tile
            }
        } else {
            let x_offset_ratio =
                (visible_bounds.origin.x - image_bounds.origin.x) / image_bounds.size.width;
            let y_offset_ratio =
                (visible_bounds.origin.y - image_bounds.origin.y) / image_bounds.size.height;
            let width_ratio = visible_bounds.size.width / image_bounds.size.width;
            let height_ratio = visible_bounds.size.height / image_bounds.size.height;

            let tile_origin_x = tile.bounds.origin.x.0;
            let tile_origin_y = tile.bounds.origin.y.0;
            let tile_width = tile.bounds.size.width.0;
            let tile_height = tile.bounds.size.height.0;

            let sub_origin_x = tile_origin_x + (x_offset_ratio * tile_width as f32).round() as i32;
            let sub_origin_y = tile_origin_y + (y_offset_ratio * tile_height as f32).round() as i32;
            let sub_width = (width_ratio * tile_width as f32).round() as i32;
            let sub_height = (height_ratio * tile_height as f32).round() as i32;

            let max_x = tile_origin_x + tile_width;
            let max_y = tile_origin_y + tile_height;

            let clamped_origin_x = sub_origin_x.clamp(tile_origin_x, max_x - 1);
            let clamped_origin_y = sub_origin_y.clamp(tile_origin_y, max_y - 1);
            let clamped_width = sub_width.clamp(1, max_x - clamped_origin_x);
            let clamped_height = sub_height.clamp(1, max_y - clamped_origin_y);

            AtlasTile {
                bounds: Bounds {
                    origin: point(
                        DevicePixels(clamped_origin_x),
                        DevicePixels(clamped_origin_y),
                    ),
                    size: size(DevicePixels(clamped_width), DevicePixels(clamped_height)),
                },
                ..tile
            }
        };

        let corner_radii = corner_radii
            .scale(self.scale_factor())
            .clamp_radii_for_quad_size(visible_bounds_snapped.size);
        let opacity = self.element_opacity();

        self.rendered_frame.insert_primitive(PolychromeSprite {
            order: 0,
            corner_smoothing: corner_smoothing.clamp(0., 1.),
            grayscale: grayscale.into(),
            bounds: visible_bounds_snapped,
            content_mask,
            corner_radii,
            tile: sub_tile,
            opacity,
        });
        Ok(())
    }

    /// Paint a surface into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn paint_surface(
        &mut self,
        bounds: Bounds<Pixels>,
        image_buffer: CFRetained<CVPixelBuffer>,
    ) {
        use crate::PaintSurface;

        self.invalidator.debug_assert_paint();

        let bounds = self.snap_bounds(bounds);
        let content_mask = self.snapped_content_mask();
        self.rendered_frame.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask,
            image_buffer,
        });
    }

    /// Add a node to the layout tree for the current frame. Takes the `Style` of the element for which
    /// layout is being requested, along with the layout ids of any children. This method is called during
    /// calls to the [`Element::request_layout`] trait method and enables any element to participate in layout.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    #[must_use]
    pub fn request_layout(
        &mut self,
        style: Style,
        children: impl IntoIterator<Item = LayoutId>,
        cx: &mut App,
    ) -> LayoutId {
        self.invalidator.debug_assert_prepaint();

        cx.layout_id_buffer.clear();
        cx.layout_id_buffer.extend(children);
        let rem_size = self.rem_size();
        let scale_factor = self.scale_factor();

        let scope = self
            .element_id_stack
            .hash()
            .mix_depth(self.rendered_frame.records.depth());
        let layout_engine = self.layout_engine.as_mut().unwrap();
        let scopes_before = layout_engine.requested_scope_count();
        let id = layout_engine.request_layout(
            scope,
            &style,
            rem_size,
            scale_factor,
            self.snapping.snapped,
            &cx.layout_id_buffer,
        );
        if layout_engine.requested_scope_count() > scopes_before {
            self.rendered_frame.records.push_layout_scope(scope);
        }
        id
    }

    /// Add a node to the layout tree for the current frame. Instead of taking a `Style` and children,
    /// this variant takes a function that is invoked during layout so you can use arbitrary logic to
    /// determine the element's size.
    ///
    /// The given closure is invoked at layout time with the known dimensions and available space and
    /// returns a `Size`. It is invoked every frame; see [`Self::request_keyed_measured_layout`] to
    /// keep the measured sizes while what they depend on is unchanged.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    pub fn request_measured_layout<F>(&mut self, style: Style, measure: F) -> LayoutId
    where
        F: Fn(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>
            + 'static,
    {
        self.request_keyed_measure(
            &style,
            (),
            |_, _| false,
            move |_, known_dimensions, available_space, _, window, cx| LeafMeasurement {
                size: measure(known_dimensions, available_space, window, cx),
                first_baseline: None,
            },
        )
    }

    /// Like [`Self::request_measured_layout`], but `key` must describe everything the size depends
    /// on besides the known dimensions and available space: while it equals the key the element's
    /// node was last measured with, the sizes measured then can be used without calling `measure`
    /// again, and the node doesn't need to be laid out again.
    ///
    /// Do not pass a constant key such as `()` unless the measure function's result truly never
    /// changes for a given available space; use [`Self::request_measured_layout`] instead.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    pub fn request_keyed_measured_layout<K, F>(
        &mut self,
        style: Style,
        key: K,
        measure: F,
    ) -> LayoutId
    where
        K: PartialEq + 'static,
        F: Fn(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>
            + 'static,
    {
        self.request_keyed_measure(
            &style,
            key,
            |key, previous| key == previous,
            move |_, known_dimensions, available_space, _, window, cx| LeafMeasurement {
                size: measure(known_dimensions, available_space, window, cx),
                first_baseline: None,
            },
        )
    }

    /// Like [`Self::request_keyed_measured_layout`], but `reuse` decides whether a key measures
    /// the same as the previous one, and `measure` is given the key and whether this is
    /// the node's final measurement rather than a sizing probe, and can report the first
    /// baseline of the content along with its size.
    pub(crate) fn request_keyed_measure<K, F>(
        &mut self,
        style: &Style,
        key: K,
        reuse: fn(&mut K, &mut K) -> bool,
        measure: F,
    ) -> LayoutId
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> LeafMeasurement
            + 'static,
    {
        self.invalidator.debug_assert_prepaint();

        let rem_size = self.rem_size();
        let scale_factor = self.scale_factor();
        let scope = self
            .element_id_stack
            .hash()
            .mix_depth(self.rendered_frame.records.depth());
        let layout_engine = self.layout_engine.as_mut().unwrap();
        let scopes_before = layout_engine.requested_scope_count();
        let id = layout_engine.request_keyed_measure(
            scope,
            style,
            rem_size,
            scale_factor,
            self.snapping.snapped,
            key,
            reuse,
            measure,
        );
        if layout_engine.requested_scope_count() > scopes_before {
            self.rendered_frame.records.push_layout_scope(scope);
        }
        id
    }

    /// Drops the layout nodes kept from earlier frames, so the next frame builds its
    /// layout tree from scratch.
    #[cfg(test)]
    pub(crate) fn clear_layout_cache(&mut self) {
        self.layout_engine.as_mut().unwrap().clear_layout_cache();
    }

    #[cfg(test)]
    pub(crate) fn layout_node_count(&self) -> usize {
        self.layout_engine.as_ref().unwrap().node_count()
    }

    /// Compute the layout for the given id within the given available space.
    /// This method is called for its side effect, typically by the framework prior to painting.
    /// After calling it, you can request the bounds of the given layout node id or any descendant.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn compute_layout(
        &mut self,
        layout_id: LayoutId,
        available_space: Size<AvailableSpace>,
        cx: &mut App,
    ) {
        self.invalidator.debug_assert_prepaint();

        let frame_stats_layout = crate::frame_stats::start();
        let mut layout_engine = self.layout_engine.take().unwrap();
        layout_engine.compute_layout(layout_id, available_space, self, cx);
        crate::frame_stats::record(crate::frame_stats::Phase::Layout, frame_stats_layout);
        self.layout_engine = Some(layout_engine);
    }

    pub(crate) fn element_padding(&mut self) -> Edges<Pixels> {
        let layout_id = self
            .prepaint_layout_id
            .expect("element padding requires prepaint");
        let scale_factor = self.scale_factor();
        self.layout_engine
            .as_mut()
            .unwrap()
            .snapped_padding(layout_id, scale_factor)
    }

    /// Obtain the bounds computed for the given LayoutId relative to the window. This method will usually be invoked by
    /// GPUI itself automatically in order to pass your element its `Bounds` automatically.
    ///
    /// This method should only be called as part of element drawing.
    pub fn layout_bounds(&mut self, layout_id: LayoutId) -> Bounds<Pixels> {
        self.invalidator.debug_assert_prepaint();

        let scale_factor = self.scale_factor();
        let mut bounds = self
            .layout_engine
            .as_mut()
            .unwrap()
            .layout_bounds(layout_id, scale_factor)
            .map(Into::into);
        let offset = self.element_offset();
        bounds.origin += match self.snapping.snapped {
            true => self.pixel_snap_point(offset),
            false => offset,
        };
        bounds
    }

    /// This method should be called during `prepaint`. You can use
    /// the returned [Hitbox] during `paint` or in an event handler
    /// to determine whether the inserted hitbox was the topmost.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn insert_hitbox(&mut self, bounds: Bounds<Pixels>, behavior: HitboxBehavior) -> Hitbox {
        self.invalidator.debug_assert_prepaint();

        // A hitbox answers only where the window shows it, never in the overscan past its edges,
        // which a pointer dragged out of the window could otherwise reach.
        let visible = self.visible_bounds();
        let own_mask = self.content_mask();
        let content_mask = ContentMask {
            bounds: self.clip_around(own_mask).bounds.intersect(&visible),
        };
        let id = self.next_hitbox_id;
        self.next_hitbox_id = self.next_hitbox_id.next();
        let hitbox = Hitbox {
            id,
            bounds,
            content_mask,
            own_mask,
            behavior,
        };
        self.rendered_frame
            .records
            .current()
            .hitboxes
            .push(hitbox.clone());
        hitbox
    }

    /// Registers an existing hitbox as a control area of the platform window.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn insert_window_control_hitbox(&mut self, area: WindowControlArea, hitbox_id: HitboxId) {
        self.invalidator.debug_assert_paint();
        self.rendered_frame
            .records
            .push_window_control_hitbox(area, hitbox_id);
    }

    #[inline]
    pub(crate) fn prepaint_dispatch_node<R>(
        &mut self,
        layout_id: LayoutId,
        prepaint: impl FnOnce(&mut Self) -> R,
    ) -> (DispatchNodeId, R) {
        let node_id = self.rendered_frame.dispatch_tree.push_node();
        self.rendered_frame
            .records
            .current()
            .dispatch_nodes
            .push(node_id);
        let parent = self.prepaint_layout_id.replace(layout_id);
        let result = prepaint(self);
        self.prepaint_layout_id = parent;
        self.rendered_frame.dispatch_tree.pop_node();
        (node_id, result)
    }

    #[inline]
    pub(crate) fn paint_dispatch_node(
        &mut self,
        node_id: DispatchNodeId,
        paint: impl FnOnce(&mut Self),
    ) {
        self.rendered_frame.dispatch_tree.set_active_node(node_id);
        paint(self);
    }

    #[inline]
    pub(crate) fn prepaint_and_find_focus(
        &mut self,
        cx: &mut App,
        prepaint: impl FnOnce(&mut Self, &mut App),
    ) -> Option<FocusHandle> {
        let focus_assigned = self.rendered_frame.focus.is_some();
        prepaint(self, cx);
        if focus_assigned {
            return None;
        }
        cx.focus_handle_for_id(self.rendered_frame.focus?)
    }

    /// Sets the key context for the current element. This context will be used to translate
    /// keybindings into actions.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn set_key_context(&mut self, context: KeyContext) {
        self.invalidator.debug_assert_paint();
        self.rendered_frame.dispatch_tree.set_key_context(context);
    }

    /// Sets the focus handle for the current element. This handle will be used to manage focus state
    /// and keyboard event dispatch for the element.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn set_focus_handle(&mut self, focus_handle: &FocusHandle, _: &App) {
        self.invalidator.debug_assert_prepaint();
        if focus_handle.is_focused(self) {
            self.rendered_frame.focus = Some(focus_handle.id);
        }
        self.rendered_frame
            .dispatch_tree
            .set_focus_id(focus_handle.id);
    }

    /// Sets the view id for the current element, which will be used to manage view caching.
    ///
    /// This method should only be called as part of element prepaint. We plan on removing this
    /// method eventually when we solve some issues that require us to construct editor elements
    /// directly instead of always using editors via views.
    pub fn set_view_id(&mut self, view_id: EntityId) {
        self.invalidator.debug_assert_prepaint();
        self.rendered_frame.dispatch_tree.set_view_id(view_id);
    }

    /// Get the entity ID for the currently rendering view
    pub fn current_view(&self) -> EntityId {
        self.invalidator.debug_assert_paint_or_prepaint();
        self.rendered_entity_stack.last().copied().unwrap()
    }

    #[inline]
    pub(crate) fn with_rendered_view<R>(
        &mut self,
        id: EntityId,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.note_rendered_view();
        self.rendered_entity_stack.push(id);
        let result = f(self);
        self.rendered_entity_stack.pop();
        result
    }

    pub(crate) fn resolve_image_cache(
        &self,
        explicit: Option<&AnyImageCache>,
    ) -> Option<AnyImageCache> {
        explicit.or_else(|| self.image_cache_stack.last()).cloned()
    }

    #[cfg(debug_assertions)]
    pub(crate) fn record_a11y_view_type(&mut self, view_id: EntityId, name: &'static str) {
        self.a11y.view_type_names.insert(view_id, name);
    }

    #[cfg(feature = "profiler")]
    #[inline]
    pub(crate) fn begin_view_profile(&mut self) -> Instant {
        self.window_profiler.begin_view()
    }

    #[cfg(feature = "profiler")]
    #[inline]
    pub(crate) fn end_view_profile(
        &mut self,
        start: Instant,
        name: &'static str,
        phase: profiler::ViewPhase,
    ) {
        self.window_profiler.end_view(start, name, phase);
    }

    /// Executes the provided function with the specified image cache.
    pub fn with_image_cache<F, R>(&mut self, image_cache: Option<AnyImageCache>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        if let Some(image_cache) = image_cache {
            self.image_cache_stack.push(image_cache);
            let result = f(self);
            self.image_cache_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// Sets an input handler, such as [`ElementInputHandler`][element_input_handler], which interfaces with the
    /// platform to receive textual input with proper integration with concerns such
    /// as IME interactions. This handler will be active for the upcoming frame until the following frame is
    /// rendered.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    ///
    /// [element_input_handler]: crate::ElementInputHandler
    pub fn handle_input(
        &mut self,
        focus_handle: &FocusHandle,
        input_handler: impl InputHandler,
        cx: &App,
    ) {
        self.invalidator.debug_assert_paint();

        if focus_handle.is_focused(self) {
            let cx = self.to_async(cx);
            self.rendered_frame.records.push_input_handler(
                PlatformInputHandler::new(cx, Box::new(input_handler)).with_focus(focus_handle.id),
            );
        }
    }

    /// Notifies native text services that the focused component's text changed.
    ///
    /// Text components should call this after application-driven edits, in addition
    /// to notifying GPUI to redraw. Unfocused or unregistered components are ignored.
    pub fn notify_text_input_changed(&self, focus_handle: &FocusHandle) {
        if self.focused_text_input == Some(focus_handle.id) && focus_handle.is_focused(self) {
            self.platform_window
                .text_input_state_changed(TextInputStateChange::ContentChanged);
        }
    }

    /// Notifies native text services that the focused component's selection changed.
    ///
    /// Text components should call this after application-driven selection changes,
    /// in addition to notifying GPUI to redraw.
    pub fn notify_text_selection_changed(&self, focus_handle: &FocusHandle) {
        if self.focused_text_input == Some(focus_handle.id) && focus_handle.is_focused(self) {
            self.platform_window
                .text_input_state_changed(TextInputStateChange::SelectionChanged);
        }
    }

    /// Forwards the focused input handler's [`TextInputConfiguration`] to the
    /// platform window when it differs from the last forwarded value. With no
    /// input handler the default configuration applies, so a field's
    /// preferences don't outlive its focus.
    fn apply_text_input_configuration(&mut self, cx: &mut App) {
        let configuration = match self.platform_window.take_input_handler() {
            Some(mut input_handler) => {
                let configuration = input_handler.text_input_configuration(self, cx);
                self.platform_window.set_input_handler(input_handler);
                configuration
            }
            None => TextInputConfiguration::default(),
        };
        if self.last_text_input_configuration.as_ref() != Some(&configuration) {
            self.platform_window
                .set_text_input_configuration(configuration.clone());
            self.last_text_input_configuration = Some(configuration);
        }
    }

    /// Register a mouse event listener on the window for the next frame. The type of event
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_mouse_event<Event: MouseEvent>(
        &mut self,
        mut listener: impl FnMut(&Event, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.rendered_frame.records.push_mouse_listener(
            TypeId::of::<Event>(),
            AnyMouseListener::Window(Box::new(
                move |event: &dyn Any, phase: DispatchPhase, window: &mut Window, cx: &mut App| {
                    if let Some(event) = event.downcast_ref() {
                        listener(event, phase, window, cx)
                    }
                },
            )),
        );
    }

    pub(crate) fn on_element_mouse_event(
        &mut self,
        hitbox: &Hitbox,
        mut listener: Box<ElementMouseListener>,
    ) {
        self.invalidator.debug_assert_paint();
        listener.hitbox = Some(hitbox.clone());
        self.rendered_frame
            .records
            .push_mouse_listener(listener.event, AnyMouseListener::Element(listener));
    }

    /// Register a key event listener on this node for the next frame. The type of event
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using event handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_key_event<Event: KeyEvent>(
        &mut self,
        listener: impl Fn(&Event, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.rendered_frame.dispatch_tree.on_key_event(Rc::new(
            move |event: &dyn Any, phase, window: &mut Window, cx: &mut App| {
                if let Some(event) = event.downcast_ref::<Event>() {
                    listener(event, phase, window, cx)
                }
            },
        ));
    }

    /// Register a modifiers changed event listener on the window for the next frame.
    ///
    /// This is a fairly low-level method, so prefer using event handlers on elements unless you have
    /// a specific need to register a global listener.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_modifiers_changed(
        &mut self,
        listener: impl Fn(&ModifiersChangedEvent, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.rendered_frame
            .dispatch_tree
            .on_modifiers_changed(Rc::new(
                move |event: &ModifiersChangedEvent, window: &mut Window, cx: &mut App| {
                    listener(event, window, cx)
                },
            ));
    }

    fn reset_cursor_style(&self, cx: &mut App) {
        if self.is_window_hovered() {
            // A drag can start before the next paint records its cursor in the frame.
            let style = cx
                .active_drag_cursor_style()
                .or_else(|| self.rendered_frame.cursor_style(self))
                .unwrap_or(CursorStyle::Arrow);
            cx.platform.set_cursor_style(style);
        }
    }

    /// Dispatch a given keystroke as though the user had typed it.
    /// You can create a keystroke with Keystroke::parse("").
    pub fn dispatch_keystroke(&mut self, keystroke: Keystroke, cx: &mut App) -> bool {
        let keystroke = keystroke.with_simulated_ime();
        let result = self.dispatch_event(
            PlatformInput::KeyDown(KeyDownEvent {
                keystroke: keystroke.clone(),
                is_held: false,
                prefer_character_input: false,
            }),
            cx,
        );
        if !result.propagate {
            return true;
        }

        if let Some(input) = keystroke.key_char
            && let Some(mut input_handler) = self.platform_window.take_input_handler()
        {
            input_handler.dispatch_input(&input, self, cx);
            self.platform_window.set_input_handler(input_handler);
            return true;
        }

        false
    }

    /// Return a key binding string for an action, to display in the UI. Uses the highest precedence
    /// binding for the action (last binding added to the keymap).
    pub fn keystroke_text_for(&self, action: &dyn Action, cx: &App) -> String {
        self.highest_precedence_binding_for_action(action)
            .map(|binding| {
                binding
                    .keystrokes()
                    .iter()
                    .map(|keystroke| keystroke.display(cx.platform_info().os).to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_else(|| action.name().to_string())
    }

    /// Dispatch a mouse, keyboard, or touch event on the window.
    #[profiling::function]
    pub fn dispatch_event(&mut self, event: PlatformInput, cx: &mut App) -> DispatchEventResult {
        #[cfg(feature = "profiler")]
        self.window_profiler.begin_input(event.kind_name());
        let update_count_before = self.invalidator.update_count();
        // Track input modality for focus-visible styling and hover suppression.
        // Hover is suppressed during keyboard modality so that keyboard navigation
        // doesn't show hover highlights on the item under the mouse cursor.
        let old_modality = self.last_input_modality;
        self.last_input_modality = match &event {
            PlatformInput::KeyDown(_) => InputModality::Keyboard,
            // A key pressed or repeating while a mouse button is down must not make the release
            // find nothing hovered, which would drop the click.
            PlatformInput::MouseMove(_)
            | PlatformInput::MouseDown(_)
            | PlatformInput::MouseUp(_) => InputModality::Mouse,
            // The platform reports a file dragged in from another application through these
            // events instead of mouse events, so without this a drop after a key press would
            // find nothing hovered.
            PlatformInput::FileDrop(
                FileDropEvent::Entered { .. }
                | FileDropEvent::Pending { .. }
                | FileDropEvent::Submit { .. },
            ) => InputModality::Mouse,
            PlatformInput::Touch(_) => InputModality::Touch,
            PlatformInput::KeyUp(_)
            | PlatformInput::ModifiersChanged(_)
            | PlatformInput::MousePressure(_)
            | PlatformInput::MouseExited(_)
            | PlatformInput::Scroll(_)
            | PlatformInput::Pinch(_)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_)
            | PlatformInput::FileDrop(FileDropEvent::Exited | FileDropEvent::Ended) => {
                self.last_input_modality
            }
        };
        if self.last_input_modality != old_modality {
            self.refresh();
        }

        self.note_pointer_return(&event);

        cx.propagate();
        // Handlers may set this to true by calling `prevent_default`.
        self.default_prevented = false;

        let event = match event {
            // Track the mouse position with our own state, since accessing the platform
            // API for the mouse position can only occur on the main thread.
            PlatformInput::MouseMove(mouse_move) => {
                self.mouse_position = mouse_move.position;
                self.modifiers = mouse_move.modifiers;
                PlatformInput::MouseMove(mouse_move)
            }
            PlatformInput::MouseDown(mouse_down) => {
                self.mouse_position = mouse_down.position;
                self.modifiers = mouse_down.modifiers;
                self.stop_scroll_coast();
                PlatformInput::MouseDown(mouse_down)
            }
            PlatformInput::MouseUp(mouse_up) => {
                self.mouse_position = mouse_up.position;
                self.modifiers = mouse_up.modifiers;
                PlatformInput::MouseUp(mouse_up)
            }
            PlatformInput::MouseExited(mouse_exited) => {
                self.modifiers = mouse_exited.modifiers;
                PlatformInput::MouseExited(mouse_exited)
            }
            PlatformInput::ModifiersChanged(modifiers_changed) => {
                if self.capslock != modifiers_changed.capslock {
                    self.pending_modifier.reset(modifiers_changed.modifiers);
                }
                self.modifiers = modifiers_changed.modifiers;
                self.capslock = modifiers_changed.capslock;
                PlatformInput::ModifiersChanged(modifiers_changed)
            }
            PlatformInput::Scroll(scroll_wheel) => {
                self.mouse_position = scroll_wheel.position;
                self.modifiers = scroll_wheel.modifiers;
                if let Some(coast) = self.scroll_coast.as_mut() {
                    coast.observe(&scroll_wheel);
                }
                PlatformInput::Scroll(scroll_wheel)
            }
            PlatformInput::Pinch(pinch) => {
                self.mouse_position = pinch.position;
                self.modifiers = pinch.modifiers;
                PlatformInput::Pinch(pinch)
            }
            // Translate dragging and dropping of external files from the operating system
            // to internal drag and drop events.
            PlatformInput::FileDrop(file_drop) => match file_drop {
                FileDropEvent::Entered { position, paths } => {
                    self.mouse_position = position;
                    cx.enter_platform_file_drag(self.handle.window_id(), position, paths);
                    PlatformInput::MouseMove(MouseMoveEvent {
                        position,
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Modifiers::default(),
                    })
                }
                FileDropEvent::Pending { position } => {
                    self.mouse_position = position;
                    PlatformInput::MouseMove(MouseMoveEvent {
                        position,
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Modifiers::default(),
                    })
                }
                FileDropEvent::Submit { position } => {
                    cx.activate(true);
                    self.mouse_position = position;
                    PlatformInput::MouseUp(MouseUpEvent {
                        button: MouseButton::Left,
                        position,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    })
                }
                FileDropEvent::Exited => {
                    cx.exit_platform_file_drag(self.handle.window_id());
                    self.refresh();
                    PlatformInput::FileDrop(FileDropEvent::Exited)
                }
                FileDropEvent::Ended => {
                    cx.end_platform_drag(self.handle.window_id());
                    self.refresh();
                    PlatformInput::FileDrop(FileDropEvent::Ended)
                }
            },
            PlatformInput::LongPress(long_press) => {
                self.mouse_position = if long_press.phase == crate::TouchPhase::Started {
                    long_press.start_position
                } else {
                    long_press.position
                };
                if long_press.phase == crate::TouchPhase::Started {
                    self.long_press_capture = None;
                }
                PlatformInput::LongPress(long_press)
            }
            PlatformInput::TouchDrag(touch_drag) => {
                self.mouse_position = touch_drag.start_position;
                PlatformInput::TouchDrag(touch_drag)
            }
            PlatformInput::BackGesture(back) => {
                self.mouse_position = back.start_position;
                PlatformInput::BackGesture(back)
            }
            PlatformInput::MousePressure(_)
            | PlatformInput::Touch(_)
            | PlatformInput::KeyDown(_)
            | PlatformInput::KeyUp(_) => event,
        };

        self.pending_modifier.saw_other_input |= match &event {
            PlatformInput::MouseMove(event) => event.pressed_button.is_some(),
            PlatformInput::MouseDown(_)
            | PlatformInput::MouseUp(_)
            | PlatformInput::MousePressure(_)
            | PlatformInput::Scroll(_)
            | PlatformInput::Pinch(_)
            | PlatformInput::Touch(_)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_)
            | PlatformInput::KeyDown(_) => true,
            PlatformInput::MouseExited(_)
            | PlatformInput::FileDrop(_)
            | PlatformInput::KeyUp(_)
            | PlatformInput::ModifiersChanged(_) => false,
        };

        if let Some(any_mouse_event) = event.mouse_event() {
            self.dispatch_mouse_event(any_mouse_event, cx);
        } else if let Some(any_key_event) = event.keyboard_event() {
            self.dispatch_key_event(any_key_event, cx);
        } else if let Some(touch_event) = event.touch_event() {
            self.dispatch_touch_event(touch_event, cx);
        }
        self.note_pointer_exit(&event);
        if self
            .scroll_coast
            .as_ref()
            .is_some_and(ScrollCoast::has_momentum)
        {
            self.schedule_scroll_coast_tick();
        }
        if let PlatformInput::LongPress(long_press) = &event {
            match long_press.phase {
                crate::TouchPhase::Started if !self.default_prevented => {
                    self.long_press_capture = None;
                }
                crate::TouchPhase::Ended | crate::TouchPhase::Cancelled => {
                    self.long_press_capture = None;
                }
                crate::TouchPhase::Started | crate::TouchPhase::Moved => {}
            }
        }

        // Must run after the move is dispatched: the platform owns the gesture afterwards, so this
        // is the last chance for drag listeners to see the pointer leave and reset their state.
        self.promote_external_drag_to_platform(&event, cx);

        let caused_invalidation = self.invalidator.update_count() > update_count_before;
        if caused_invalidation {
            self.input_rate_tracker
                .borrow_mut()
                .record_input(cx.background_executor().now());
        }
        #[cfg(feature = "profiler")]
        self.window_profiler.end_input(caused_invalidation);

        DispatchEventResult {
            propagate: cx.is_propagating(),
            default_prevented: self.default_prevented,
        }
    }

    fn promote_external_drag_to_platform(&mut self, event: &PlatformInput, cx: &mut App) {
        let PlatformInput::MouseMove(mouse_move) = event else {
            return;
        };
        if mouse_move.pressed_button != Some(MouseButton::Left) {
            return;
        }
        if Bounds::new(Point::default(), self.viewport_size).contains(&mouse_move.position) {
            return;
        }
        if !self.platform_window.can_start_external_drag() {
            return;
        }
        cx.promote_active_drag(self, |window, payload| {
            window.platform_window.start_external_drag(payload)
        });
    }

    /// Whether recognized touch pans may use the platform's predicted touch
    /// positions ([`TouchEvent::predicted_position`]) to compensate for input
    /// latency. Defaults to true.
    pub fn touch_prediction_enabled(&self) -> bool {
        self.touch_prediction_enabled
    }

    /// Sets whether recognized touch pans may use the platform's predicted
    /// touch positions. Disabling drops [`TouchEvent::predicted_position`]
    /// before gesture recognition, so pans track only raw touch positions.
    pub fn set_touch_prediction_enabled(&mut self, enabled: bool) {
        self.touch_prediction_enabled = enabled;
    }

    /// Runs the portable gesture recognizer over a raw touch event and
    /// dispatches whatever it resolves (scroll steps, synthesized taps)
    /// through the ordinary mouse-event path.
    fn dispatch_touch_event(&mut self, event: &TouchEvent, cx: &mut App) {
        let mut event = event.clone();
        if !self.touch_prediction_enabled {
            event.predicted_position = None;
        }
        let recognized_gestures = self.touch_gestures.handle_event(&event);
        if event.phase == crate::TouchPhase::Started
            && let Some(touch_drag) = self.touch_gestures.offer_touch_drag(event.id)
        {
            self.dispatch_recognized_touch_gesture(touch_drag, cx);
        }
        if event.phase == crate::TouchPhase::Started
            && self.touch_gestures.pending_long_press().is_some()
        {
            self.long_press_capture = None;
        }
        let mut tapped = false;
        for gesture in recognized_gestures {
            tapped |= matches!(gesture, RecognizedTouchGesture::Tap { .. });
            self.dispatch_recognized_touch_gesture(gesture, cx);
        }
        if event.phase == crate::TouchPhase::Started {
            self.schedule_long_press_timer(cx);
        } else if self.touch_gestures.pending_long_press().is_none() {
            self.long_press_timer.take();
        }
        // The platform's touch-release handler may inspect the input handler
        // as soon as this dispatch returns (the web platform decides virtual
        // keyboard visibility there, inside the user gesture). Input handlers
        // are registered during draw, so draw now to make them reflect any
        // focus change the tap just caused.
        if tapped && self.invalidator.is_dirty() {
            self.draw(cx).clear(cx);
        }
        if self.touch_gestures.has_momentum() {
            self.schedule_touch_momentum_tick();
        }
    }

    fn dispatch_recognized_touch_gesture(&mut self, gesture: RecognizedTouchGesture, cx: &mut App) {
        match gesture {
            RecognizedTouchGesture::Scroll(scroll_wheel) => {
                self.mouse_position = scroll_wheel.position;
                cx.propagate();
                self.dispatch_mouse_event(&scroll_wheel, cx);
            }
            RecognizedTouchGesture::Tap { down, up } => {
                self.mouse_position = up.position;
                cx.propagate();
                self.dispatch_mouse_event(&down, cx);
                cx.propagate();
                self.dispatch_mouse_event(&up, cx);
            }
            RecognizedTouchGesture::TouchDrag(touch_drag) => {
                self.mouse_position = touch_drag.start_position;
                cx.propagate();
                self.default_prevented = false;
                let started = touch_drag.phase == crate::TouchPhase::Started;
                self.dispatch_mouse_event(&touch_drag, cx);
                if started {
                    self.touch_gestures
                        .resolve_touch_drag(self.default_prevented);
                }
            }
            RecognizedTouchGesture::LongPress(long_press) => {
                self.mouse_position = if long_press.phase == crate::TouchPhase::Started {
                    long_press.start_position
                } else {
                    long_press.position
                };
                cx.propagate();
                self.default_prevented = false;
                let started = long_press.phase == crate::TouchPhase::Started;
                let ended = matches!(
                    long_press.phase,
                    crate::TouchPhase::Ended | crate::TouchPhase::Cancelled
                );
                self.dispatch_mouse_event(&long_press, cx);
                if started {
                    let claimed = self.default_prevented;
                    self.touch_gestures.resolve_long_press(claimed);
                    if !claimed {
                        self.long_press_capture = None;
                    }
                }
                if ended {
                    self.long_press_capture = None;
                }
            }
        }
    }

    fn schedule_long_press_timer(&mut self, cx: &mut App) {
        self.long_press_timer.take();
        let Some((touch_id, duration)) = self.touch_gestures.pending_long_press() else {
            return;
        };
        self.long_press_timer = Some(self.spawn(cx, async move |cx| {
            cx.background_executor.timer(duration).await;
            cx.update(move |window, cx| {
                window.long_press_timer.take();
                if let Some(gesture) = window.touch_gestures.offer_long_press(touch_id) {
                    window.dispatch_recognized_touch_gesture(gesture, cx);
                }
            })
            .with_context(|| {
                format!(
                    "handling long-press timer for window {:?}",
                    cx.window_handle().window_id()
                )
            })
            .log_err();
        }));
    }

    fn schedule_touch_momentum_tick(&mut self) {
        self.on_next_frame(|window, cx| {
            let scale_factor = window.scale_factor();
            if let Some(gesture) = window.touch_gestures.tick_momentum(scale_factor) {
                window.dispatch_recognized_touch_gesture(gesture, cx);
            }
            if window.touch_gestures.has_momentum() {
                window.schedule_touch_momentum_tick();
            }
        });
    }

    fn dispatch_mouse_event(&mut self, event: &dyn Any, cx: &mut App) {
        if event.is::<MouseDownEvent>() || event.is::<MouseUpEvent>() {
            self.settle_moved_views(cx);
        }
        self.mouse_hit_test = self.hit_test_pointer();
        match event.is::<ScrollEvent>() {
            true => self.notify_moved_views_at_rest(cx),
            false => self.notify_moved_views(cx),
        }

        #[cfg(any(feature = "inspector", debug_assertions))]
        if self.is_inspector_picking(cx) {
            self.reset_cursor_style(cx);
            self.handle_inspector_mouse_event(event, cx);
            // When inspector is picking, all other mouse handling is skipped.
            return;
        }

        let root = self.rendered_frame.records.root();

        // Capture phase, events bubble from back to front. Handlers for this phase are used for
        // special purposes, such as detecting events outside of a given Bounds.
        let kind = Heard::event(event.type_id());
        self.dispatch_mouse_listeners_capture(root, event, kind, cx);

        // Bubble phase, where most normal handlers do their work.
        if cx.is_propagating() {
            self.dispatch_mouse_listeners_bubble(root, event, kind, cx);
        }

        if event.is::<MouseUpEvent>() {
            cx.finish_mouse_drag(self);
        } else if event.is::<MouseMoveEvent>() && cx.has_active_drag() {
            self.refresh();
        }

        // Auto-release pointer capture on mouse up
        if event.is::<MouseUpEvent>() && self.captured_hitbox.is_some() {
            self.captured_hitbox = None;
        }

        // Runs after the listeners so that a drag they start takes effect in this event. Resolving
        // the cursor any earlier would briefly select whatever is under the pointer instead.
        self.reset_cursor_style(cx);
    }

    fn dispatch_mouse_listeners_capture(
        &mut self,
        record_id: FrameRecordId,
        event: &dyn Any,
        kind: Heard,
        cx: &mut App,
    ) {
        if !self.rendered_frame.records.hears(record_id, kind) {
            let mut child_ix = 0;
            while let Some(child) = self.rendered_frame.records.paint_child(record_id, child_ix) {
                self.dispatch_mouse_listeners_capture(child.record, event, kind, cx);
                if !cx.is_propagating() {
                    return;
                }
                child_ix += 1;
            }
            return;
        }
        let Some((mut listeners, child_count)) =
            self.rendered_frame.records.take_mouse_listeners(record_id)
        else {
            return;
        };
        let mut start = 0;
        'dispatch: {
            for child_ix in 0..child_count {
                let Some(child) = self.rendered_frame.records.paint_child(record_id, child_ix)
                else {
                    break 'dispatch;
                };
                let end = (child.offset as usize).min(listeners.len());
                for listener in &mut listeners[start..end] {
                    listener.dispatch(event, DispatchPhase::Capture, self, cx);
                    if !cx.is_propagating() {
                        break 'dispatch;
                    }
                }
                start = end;
                self.dispatch_mouse_listeners_capture(child.record, event, kind, cx);
                if !cx.is_propagating() {
                    break 'dispatch;
                }
            }
            for listener in &mut listeners[start..] {
                listener.dispatch(event, DispatchPhase::Capture, self, cx);
                if !cx.is_propagating() {
                    break;
                }
            }
        }
        self.rendered_frame
            .records
            .restore_mouse_listeners(record_id, listeners);
    }

    fn dispatch_mouse_listeners_bubble(
        &mut self,
        record_id: FrameRecordId,
        event: &dyn Any,
        kind: Heard,
        cx: &mut App,
    ) {
        if !self.rendered_frame.records.hears(record_id, kind) {
            let count = self.rendered_frame.records.paint_child_count(record_id);
            for child_ix in (0..count).rev() {
                let Some(child) = self.rendered_frame.records.paint_child(record_id, child_ix)
                else {
                    return;
                };
                self.dispatch_mouse_listeners_bubble(child.record, event, kind, cx);
                if !cx.is_propagating() {
                    return;
                }
            }
            return;
        }
        let Some((mut listeners, child_count)) =
            self.rendered_frame.records.take_mouse_listeners(record_id)
        else {
            return;
        };
        let mut end = listeners.len();
        'dispatch: {
            for child_ix in (0..child_count).rev() {
                let Some(child) = self.rendered_frame.records.paint_child(record_id, child_ix)
                else {
                    break 'dispatch;
                };
                let start = (child.offset as usize).min(end);
                for listener in listeners[start..end].iter_mut().rev() {
                    listener.dispatch(event, DispatchPhase::Bubble, self, cx);
                    if !cx.is_propagating() {
                        break 'dispatch;
                    }
                }
                end = start;
                self.dispatch_mouse_listeners_bubble(child.record, event, kind, cx);
                if !cx.is_propagating() {
                    break 'dispatch;
                }
            }
            for listener in listeners[..end].iter_mut().rev() {
                listener.dispatch(event, DispatchPhase::Bubble, self, cx);
                if !cx.is_propagating() {
                    break;
                }
            }
        }
        self.rendered_frame
            .records
            .restore_mouse_listeners(record_id, listeners);
    }

    // If modifiers are not excessive (e.g. AltGr), and the input handler is accepting text input,
    // we prefer the text input over bindings.
    fn input_preference(&mut self, event: &dyn Any, cx: &mut App) -> InputPreference {
        let prefer_character_input = event
            .downcast_ref::<KeyDownEvent>()
            .is_some_and(|key_down_event| key_down_event.prefer_character_input);
        if !prefer_character_input {
            return InputPreference::KeyBindings;
        }
        let Some(mut input_handler) = self.platform_window.take_input_handler() else {
            return InputPreference::KeyBindings;
        };
        let accepts_text_input = input_handler.accepts_text_input(self, cx);
        self.platform_window.set_input_handler(input_handler);
        if accepts_text_input {
            InputPreference::CharacterInput
        } else {
            InputPreference::KeyBindings
        }
    }

    pub(crate) fn draw_if_dirty(&mut self, cx: &mut App) {
        if self.invalidator.is_dirty() {
            self.draw(cx).clear(cx);
        }
    }

    fn dispatch_key_event(&mut self, event: &dyn Any, cx: &mut App) {
        self.draw_if_dirty(cx);

        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        let mut keystroke: Option<Keystroke> = None;

        if let Some(event) = event.downcast_ref::<ModifiersChangedEvent>() {
            if !self.active.get() {
                self.pending_modifier.reset(event.modifiers);
            } else {
                if event.modifiers.number_of_modifiers() == 0
                    && self.pending_modifier.modifiers.number_of_modifiers() == 1
                    && !self.pending_modifier.saw_other_input
                {
                    let key = match self.pending_modifier.modifiers {
                        modifiers if modifiers.shift => Some("shift"),
                        modifiers if modifiers.control => Some("control"),
                        modifiers if modifiers.alt => Some("alt"),
                        modifiers if modifiers.platform => Some("platform"),
                        modifiers if modifiers.function => Some("function"),
                        _ => None,
                    };
                    if let Some(key) = key {
                        keystroke = Some(Keystroke {
                            key: key.to_string(),
                            key_char: None,
                            modifiers: Modifiers::default(),
                        });
                        if self.last_input_modality != InputModality::Keyboard {
                            self.last_input_modality = InputModality::Keyboard;
                            self.refresh();
                        }
                    }
                }

                if self.pending_modifier.modifiers.number_of_modifiers() == 0
                    && event.modifiers.number_of_modifiers() == 1
                {
                    self.pending_modifier.saw_other_input = false
                } else if event.modifiers.number_of_modifiers() > 1 {
                    self.pending_modifier.saw_other_input = true
                }
                self.pending_modifier.modifiers = event.modifiers
            }
        } else if let Some(key_down_event) = event.downcast_ref::<KeyDownEvent>() {
            keystroke = Some(key_down_event.keystroke.clone());
            if key_down_event.keystroke.key_char.is_some()
                && CursorHideMode::hides_on_typing(cx.cursor_hide_mode)
            {
                cx.platform.hide_cursor_until_mouse_moves();
            }
        }

        let Some(keystroke) = keystroke else {
            self.finish_dispatch_key_event(
                event,
                None,
                InputPreference::KeyBindings,
                dispatch_path,
                self.context_stack(),
                cx,
            );
            return;
        };

        let input_preference = self.input_preference(event, cx);

        cx.propagate();
        cx.dispatch_keystroke_interceptors(
            &keystroke,
            input_preference,
            self.context_stack(),
            self,
        );
        if !cx.is_propagating() {
            self.finish_dispatch_key_event(
                event,
                Some(&keystroke),
                input_preference,
                dispatch_path,
                self.context_stack(),
                cx,
            );
            return;
        }

        let mut currently_pending = self.pending_input.take().unwrap_or_default();
        if currently_pending.focus.is_some() && currently_pending.focus != self.focus {
            currently_pending = PendingInput::default();
        }

        let match_result = self.rendered_frame.dispatch_tree.dispatch_key(
            currently_pending.keystrokes,
            keystroke.clone(),
            &dispatch_path,
        );

        if !match_result.to_replay.is_empty() {
            self.replay_pending_input(match_result.to_replay, cx);
            cx.propagate();
        }

        if !match_result.pending.is_empty() {
            let previous_timeout = currently_pending.timeout.take();
            currently_pending.keystrokes = match_result.pending;
            currently_pending.focus = self.focus;

            let text_input_requires_timeout = event
                .downcast_ref::<KeyDownEvent>()
                .filter(|key_down| key_down.keystroke.key_char.is_some())
                .and_then(|_| self.platform_window.take_input_handler())
                .map_or(false, |mut input_handler| {
                    let accepts = input_handler.accepts_text_input(self, cx);
                    self.platform_window.set_input_handler(input_handler);
                    accepts
                });

            let standalone_modifier = matches!(currently_pending.keystrokes.as_slice(), [keystroke] if keystroke.is_modifier_key());
            let needs_timeout = previous_timeout.is_some()
                || match_result.pending_has_binding
                || text_input_requires_timeout
                || standalone_modifier;
            currently_pending.timeout = if needs_timeout {
                match previous_timeout {
                    Some(mut timeout) if timeout.is_paused() => {
                        timeout.reset_duration(PENDING_INPUT_TIMEOUT);
                        Some(timeout)
                    }
                    previous_timeout => {
                        drop(previous_timeout);
                        Some(self.new_pending_input_timeout(PENDING_INPUT_TIMEOUT, cx))
                    }
                }
            } else {
                None
            };
            self.pending_input = Some(currently_pending);
            self.pending_input_changed(cx);
            cx.stop_propagation();
            return;
        }

        // Interceptors or replayed actions may have changed whether the input handler accepts text.
        let input_preference = self.input_preference(event, cx);
        if input_preference == InputPreference::KeyBindings {
            for binding in match_result.bindings {
                self.dispatch_action_on_node(node_id, binding.action.as_ref(), cx);
                if !cx.is_propagating() {
                    cx.dispatch_keystroke_observers(
                        &keystroke,
                        input_preference,
                        Some(binding.action.as_ref()),
                        match_result.context_stack,
                        self,
                    );
                    self.pending_input_changed(cx);
                    return;
                }
            }
        }

        self.finish_dispatch_key_event(
            event,
            Some(&keystroke),
            input_preference,
            dispatch_path,
            match_result.context_stack,
            cx,
        );
        self.pending_input_changed(cx);
    }

    fn new_pending_input_timeout(&self, duration: Duration, cx: &App) -> PendingInputTimeout {
        let (started_at, task) = self.start_pending_input_timeout(duration, cx);
        PendingInputTimeout {
            duration,
            remaining: duration,
            state: PendingInputTimeoutState::Running { started_at, task },
        }
    }

    fn start_pending_input_timeout(&self, remaining: Duration, cx: &App) -> (Instant, Task<()>) {
        let started_at = cx.background_executor().now();
        let task = self.spawn(cx, async move |cx| {
            cx.background_executor.timer(remaining).await;
            cx.update(move |window, cx| window.flush_pending_input(cx))
                .with_context(|| {
                    format!(
                        "handling pending input timeout for window {:?}",
                        cx.window_handle().window_id()
                    )
                })
                .log_err();
        });
        (started_at, task)
    }

    /// Ends a pending multi-key binding as its timeout does, dispatching what
    /// the keys pressed so far are bound to on their own.
    fn flush_pending_input(&mut self, cx: &mut App) {
        let Some(currently_pending) = self
            .pending_input
            .take()
            .filter(|pending| pending.focus == self.focus)
        else {
            return;
        };

        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        let to_replay = self
            .rendered_frame
            .dispatch_tree
            .flush_dispatch(currently_pending.keystrokes, &dispatch_path);

        self.pending_input_changed(cx);
        self.replay_pending_input(to_replay, cx)
    }

    fn finish_dispatch_key_event(
        &mut self,
        event: &dyn Any,
        recognized_keystroke: Option<&Keystroke>,
        input_preference: InputPreference,
        dispatch_path: SmallVec<[DispatchNodeId; 32]>,
        context_stack: Vec<KeyContext>,
        cx: &mut App,
    ) {
        self.dispatch_key_down_up_event(event, &dispatch_path, cx);
        if !cx.is_propagating() {
            return;
        }

        self.dispatch_modifiers_changed_event(event, &dispatch_path, cx);
        if !cx.is_propagating() {
            return;
        }

        if let Some(keystroke) = recognized_keystroke {
            cx.dispatch_keystroke_observers(keystroke, input_preference, None, context_stack, self);
        }
    }

    pub(crate) fn pending_input_changed(&mut self, cx: &mut App) {
        self.pending_input_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    fn defer_pending_input_changed(&self, cx: &mut App) {
        // Avoid re-entrant entity updates by deferring observer notifications to the end of the
        // current effect cycle, and only for this window.
        let window_handle = self.handle;
        cx.defer(move |cx| {
            window_handle
                .update(cx, |_, window, cx| {
                    window.pending_input_changed(cx);
                })
                .ok();
        });
    }

    fn dispatch_key_down_up_event(
        &mut self,
        event: &dyn Any,
        dispatch_path: &SmallVec<[DispatchNodeId; 32]>,
        cx: &mut App,
    ) {
        // Capture phase
        for node_id in dispatch_path {
            let node = self.rendered_frame.dispatch_tree.node(*node_id);

            for key_listener in node.key_listeners.clone() {
                key_listener(event, DispatchPhase::Capture, self, cx);
                if !cx.is_propagating() {
                    return;
                }
            }
        }

        // Bubble phase
        for node_id in dispatch_path.iter().rev() {
            // Handle low level key events
            let node = self.rendered_frame.dispatch_tree.node(*node_id);
            for key_listener in node.key_listeners.clone() {
                key_listener(event, DispatchPhase::Bubble, self, cx);
                if !cx.is_propagating() {
                    return;
                }
            }
        }
    }

    fn dispatch_modifiers_changed_event(
        &mut self,
        event: &dyn Any,
        dispatch_path: &SmallVec<[DispatchNodeId; 32]>,
        cx: &mut App,
    ) {
        let Some(event) = event.downcast_ref::<ModifiersChangedEvent>() else {
            return;
        };
        for node_id in dispatch_path.iter().rev() {
            let node = self.rendered_frame.dispatch_tree.node(*node_id);
            for listener in node.modifiers_changed_listeners.clone() {
                listener(event, self, cx);
                if !cx.is_propagating() {
                    return;
                }
            }
        }
    }

    /// Determine whether a potential multi-stroke key binding is in progress on this window.
    pub fn has_pending_keystrokes(&self) -> bool {
        self.pending_input().is_some()
    }

    #[cfg(test)]
    pub(crate) fn pending_input_is_none(&self) -> bool {
        self.pending_input.is_none()
    }

    pub(crate) fn clear_pending_keystrokes(&mut self, cx: &mut App) {
        if self.pending_input.take().is_some() {
            self.defer_pending_input_changed(cx);
        }
    }

    /// Returns pending input that can still complete a multi-stroke key binding. Input left over
    /// from a previous focus can never complete one.
    pub fn pending_input(&self) -> Option<PendingInputStatus<'_>> {
        self.pending_input
            .as_ref()
            .filter(|pending_input| pending_input.focus == self.focus)
            .map(|pending_input| PendingInputStatus {
                keystrokes: pending_input.keystrokes.as_slice(),
                timeout: pending_input
                    .timeout
                    .as_ref()
                    .map(PendingInputTimeout::status),
            })
    }

    /// Pauses or resumes the current pending input timeout on behalf of `owner`.
    ///
    /// A paused timeout resumes automatically if `owner` is released. Returns whether the timeout
    /// state changed. A timeout paused by one owner cannot be resumed by another.
    pub fn set_pending_input_timeout_paused<T: 'static>(
        &mut self,
        owner: &Entity<T>,
        paused: bool,
        cx: &mut App,
    ) -> bool {
        let owner_id = owner.entity_id();
        if !paused {
            return self.resume_pending_input_timeout(owner_id, cx);
        }

        let timeout = self
            .pending_input
            .as_ref()
            .filter(|pending_input| pending_input.focus == self.focus)
            .and_then(|pending_input| pending_input.timeout.as_ref());
        let Some(timeout) = timeout else {
            return false;
        };
        if timeout.is_paused() {
            return false;
        }

        let release_subscription = self.observe_release(owner, cx, move |_, window, cx| {
            window.resume_pending_input_timeout(owner_id, cx);
        });
        let now = cx.background_executor().now();
        let changed = self
            .pending_input
            .as_mut()
            .filter(|pending_input| pending_input.focus == self.focus)
            .and_then(|pending_input| pending_input.timeout.as_mut())
            .is_some_and(|timeout| {
                timeout.pause(
                    PendingInputTimeoutPause {
                        owner_id,
                        _release_subscription: release_subscription,
                    },
                    now,
                )
            });

        if changed {
            self.defer_pending_input_changed(cx);
        }
        changed
    }

    fn resume_pending_input_timeout(&mut self, owner_id: EntityId, cx: &mut App) -> bool {
        let Some(remaining) = self
            .pending_input
            .as_ref()
            .and_then(|pending_input| pending_input.timeout.as_ref())
            .filter(|timeout| timeout.pause_owner_id() == Some(owner_id))
            .map(|timeout| timeout.remaining)
        else {
            return false;
        };

        let (started_at, task) = self.start_pending_input_timeout(remaining, cx);
        let changed = self
            .pending_input
            .as_mut()
            .and_then(|pending_input| pending_input.timeout.as_mut())
            .is_some_and(|timeout| timeout.resume(owner_id, started_at, task));

        if changed {
            self.defer_pending_input_changed(cx);
        }
        changed
    }

    /// Returns the currently pending input keystrokes that might result in a multi-stroke key binding.
    pub fn pending_input_keystrokes(&self) -> Option<&[Keystroke]> {
        self.pending_input()
            .map(|pending_input| pending_input.keystrokes())
    }

    fn replay_pending_input(&mut self, replays: SmallVec<[Replay; 1]>, cx: &mut App) {
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        'replay: for replay in replays {
            let event = KeyDownEvent {
                keystroke: replay.keystroke.clone(),
                is_held: false,
                prefer_character_input: true,
            };

            cx.propagate();
            for binding in replay.bindings {
                self.dispatch_action_on_node(node_id, binding.action.as_ref(), cx);
                if !cx.is_propagating() {
                    cx.dispatch_keystroke_observers(
                        &replay.keystroke,
                        InputPreference::KeyBindings,
                        Some(binding.action.as_ref()),
                        Vec::default(),
                        self,
                    );
                    continue 'replay;
                }
            }

            self.dispatch_key_down_up_event(&event, &dispatch_path, cx);
            if !cx.is_propagating() {
                continue 'replay;
            }
            if let Some(input) = replay.keystroke.key_char.as_ref().cloned()
                && let Some(mut input_handler) = self.platform_window.take_input_handler()
            {
                input_handler.dispatch_input(&input, self, cx);
                self.platform_window.set_input_handler(input_handler)
            }
        }
    }

    fn focus_node_id_in_rendered_frame(&self, focus_id: Option<FocusId>) -> Option<DispatchNodeId> {
        focus_id
            .and_then(|focus_id| {
                self.rendered_frame
                    .dispatch_tree
                    .focusable_node_id(focus_id)
            })
            .or_else(|| self.rendered_frame.dispatch_tree.root_node_id())
    }

    /// Register the given handler to be invoked whenever the global of the given type
    /// is updated.
    pub fn observe_global<G: Global>(
        &mut self,
        cx: &mut App,
        f: impl Fn(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        let window_handle = self.handle;
        let (subscription, activate) = cx.global_observers.insert_pending(
            TypeId::of::<G>(),
            Box::new(move |cx| {
                window_handle
                    .update(cx, |_, window, cx| f(window, cx))
                    .is_ok()
            }),
        );
        cx.defer(move |_| activate());
        subscription
    }

    /// Focus the current window and bring it to the foreground at the platform level.
    pub fn activate_window(&self) {
        self.platform_window.activate();
    }

    /// Requests that the operating system draw attention to this window.
    pub fn request_attention(&self) {
        self.platform_window.request_attention();
    }

    /// Minimize the current window at the platform level.
    pub fn minimize_window(&self) {
        self.platform_window.minimize();
    }

    /// Toggle full screen status on the current window at the platform level.
    pub fn toggle_fullscreen(&self) {
        self.platform_window.toggle_fullscreen();
    }

    /// Toggle simple (borderless) fullscreen, where the window covers the entire
    /// screen including the menu bar and, on notched displays, the area around the
    /// notch. Unlike [`Window::toggle_fullscreen`], this does not move the window
    /// into its own Mission Control space. Only has an effect on macOS.
    #[cfg(target_os = "macos")]
    pub fn toggle_simple_fullscreen(&self) {
        self.platform_window.toggle_simple_fullscreen();
    }

    /// Updates the IME panel position suggestions for languages like japanese, chinese.
    pub fn invalidate_character_coordinates(&self) {
        self.on_next_frame(|window, cx| {
            if let Some(mut input_handler) = window.platform_window.take_input_handler() {
                if let Some(bounds) = input_handler.selected_bounds(window, cx) {
                    let bounds = window.zoomed_bounds(bounds);
                    window.platform_window.update_ime_position(bounds);
                }
                window.platform_window.set_input_handler(input_handler);
            }
        });
    }

    /// Present a platform dialog.
    /// The provided message will be presented, along with buttons for each answer.
    /// When a button is clicked, the returned Receiver will receive the index of the clicked button.
    pub fn prompt<T>(
        &mut self,
        level: PromptLevel,
        message: &str,
        detail: Option<&str>,
        answers: &[T],
        cx: &mut App,
    ) -> oneshot::Receiver<usize>
    where
        T: Clone + Into<PromptButton>,
    {
        let prompt_builder = cx.prompt_builder.take();
        let Some(prompt_builder) = prompt_builder else {
            unreachable!("Re-entrant window prompting is not supported by GPUI");
        };

        let answers = answers
            .iter()
            .map(|answer| answer.clone().into())
            .collect::<Vec<_>>();

        let receiver = match &prompt_builder {
            PromptBuilder::Default => self
                .platform_window
                .prompt(level, message, detail, &answers)
                .unwrap_or_else(|| {
                    self.build_custom_prompt(&prompt_builder, level, message, detail, &answers, cx)
                }),
            PromptBuilder::Custom(_) => {
                self.build_custom_prompt(&prompt_builder, level, message, detail, &answers, cx)
            }
        };

        cx.prompt_builder = Some(prompt_builder);

        receiver
    }

    fn build_custom_prompt(
        &mut self,
        prompt_builder: &PromptBuilder,
        level: PromptLevel,
        message: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
        cx: &mut App,
    ) -> oneshot::Receiver<usize> {
        let (sender, receiver) = oneshot::channel();
        let handle = PromptHandle::new(sender);
        let handle = (prompt_builder)(level, message, detail, answers, handle, self, cx);
        self.prompt = Some(handle);
        receiver
    }

    /// Returns whether a prompt rendered by GPUI is currently active in this window.
    ///
    /// This is only true for prompts rendered in the window (see
    /// [`App::set_prompt_builder`]), not for platform-native prompt dialogs.
    pub fn has_active_prompt(&self) -> bool {
        self.prompt.is_some()
    }

    /// Returns the current context stack.
    pub fn context_stack(&self) -> Vec<KeyContext> {
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree
            .dispatch_path(node_id)
            .iter()
            .filter_map(move |&node_id| dispatch_tree.node(node_id).context.clone())
            .collect()
    }

    /// Returns all available actions for the focused element.
    pub fn available_actions(&self, cx: &App) -> Vec<Box<dyn Action>> {
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let mut actions = self.rendered_frame.dispatch_tree.available_actions(node_id);
        cx.include_global_actions(&mut actions);
        actions
    }

    /// Returns key bindings that invoke an action on the currently focused element. Bindings are
    /// returned in the order they were added. For display, the last binding should take precedence.
    pub fn bindings_for_action(&self, action: &dyn Action) -> Vec<KeyBinding> {
        self.rendered_frame
            .dispatch_tree
            .bindings_for_action(action, &self.context_stack())
    }

    /// Returns the highest precedence key binding that invokes an action on the currently focused
    /// element. This is more efficient than getting the last result of `bindings_for_action`.
    pub fn highest_precedence_binding_for_action(&self, action: &dyn Action) -> Option<KeyBinding> {
        self.rendered_frame
            .dispatch_tree
            .highest_precedence_binding_for_action(action, &self.context_stack())
    }

    /// Returns the key bindings for an action in a context.
    pub fn bindings_for_action_in_context(
        &self,
        action: &dyn Action,
        context: KeyContext,
    ) -> Vec<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree.bindings_for_action(action, &[context])
    }

    /// Returns the highest precedence key binding for an action in a context. This is more
    /// efficient than getting the last result of `bindings_for_action_in_context`.
    pub fn highest_precedence_binding_for_action_in_context(
        &self,
        action: &dyn Action,
        context: KeyContext,
    ) -> Option<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree.highest_precedence_binding_for_action(action, &[context])
    }

    /// Returns any bindings that would invoke an action on the given focus handle if it were
    /// focused. Bindings are returned in the order they were added. For display, the last binding
    /// should take precedence.
    pub fn bindings_for_action_in(
        &self,
        action: &dyn Action,
        focus_handle: &FocusHandle,
    ) -> Vec<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let Some(context_stack) = self.context_stack_for_focus_handle(focus_handle) else {
            return vec![];
        };
        dispatch_tree.bindings_for_action(action, &context_stack)
    }

    /// Returns the highest precedence key binding that would invoke an action on the given focus
    /// handle if it were focused. This is more efficient than getting the last result of
    /// `bindings_for_action_in`.
    pub fn highest_precedence_binding_for_action_in(
        &self,
        action: &dyn Action,
        focus_handle: &FocusHandle,
    ) -> Option<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let context_stack = self.context_stack_for_focus_handle(focus_handle)?;
        dispatch_tree.highest_precedence_binding_for_action(action, &context_stack)
    }

    /// Find the bindings that can follow the current input sequence for the current context stack.
    pub fn possible_bindings_for_input(&self, input: &[Keystroke]) -> Vec<KeyBinding> {
        self.rendered_frame
            .dispatch_tree
            .possible_next_bindings_for_input(input, &self.context_stack())
    }

    fn context_stack_for_focus_handle(
        &self,
        focus_handle: &FocusHandle,
    ) -> Option<Vec<KeyContext>> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let node_id = dispatch_tree.focusable_node_id(focus_handle.id)?;
        let context_stack: Vec<_> = dispatch_tree
            .dispatch_path(Some(node_id))
            .into_iter()
            .filter_map(|node_id| dispatch_tree.node(node_id).context.clone())
            .collect();
        Some(context_stack)
    }

    /// Returns a generic event listener that invokes the given listener with the view and context associated with the given view handle.
    pub fn listener_for<T: 'static, E>(
        &self,
        view: &Entity<T>,
        f: impl Fn(&mut T, &E, &mut Window, &mut Context<T>) + 'static,
    ) -> impl Fn(&E, &mut Window, &mut App) + 'static {
        let view = view.downgrade();
        move |e: &E, window: &mut Window, cx: &mut App| {
            view.update(cx, |view, cx| f(view, e, window, cx)).ok();
        }
    }

    /// Returns a generic handler that invokes the given handler with the view and context associated with the given view handle.
    pub fn handler_for<E: 'static, Callback: Fn(&mut E, &mut Window, &mut Context<E>) + 'static>(
        &self,
        entity: &Entity<E>,
        f: Callback,
    ) -> impl Fn(&mut Window, &mut App) + 'static {
        let entity = entity.downgrade();
        move |window: &mut Window, cx: &mut App| {
            entity.update(cx, |entity, cx| f(entity, window, cx)).ok();
        }
    }

    /// Register a callback that can interrupt the closing of the current window based the returned boolean.
    /// If the callback returns false, the window won't be closed.
    pub fn on_window_should_close(
        &self,
        cx: &App,
        f: impl Fn(&mut Window, &mut App) -> bool + 'static,
    ) {
        let mut cx = self.to_async(cx);
        self.platform_window.on_should_close(Box::new(move || {
            cx.update(|window, cx| f(window, cx)).unwrap_or(true)
        }))
    }

    /// Register an action listener on this node for the next frame. The type of action
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using action handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_action(
        &mut self,
        action_type: TypeId,
        listener: impl Fn(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.rendered_frame
            .dispatch_tree
            .on_action(action_type, Rc::new(listener));
    }

    /// Register a capturing action listener on this node for the next frame if the condition is true.
    /// The type of action is determined by the first parameter of the given listener. When the next
    /// frame is rendered the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using action handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_action_when(
        &mut self,
        condition: bool,
        action_type: TypeId,
        listener: impl Fn(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        if condition {
            self.rendered_frame
                .dispatch_tree
                .on_action(action_type, Rc::new(listener));
        }
    }

    /// Whether a [`WindowBackgroundAppearance::Blurred`] background actually blurs what is
    /// behind the window.
    pub fn is_background_blur_supported(&self) -> bool {
        self.platform_window.is_background_blur_supported()
    }

    /// Read information about the GPU backing this window.
    /// Currently returns None on Mac and Windows.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        self.platform_window.gpu_specs()
    }

    /// Performs the platform's titlebar double-click action where supported.
    pub fn titlebar_double_click(&self) {
        self.platform_window
            .titlebar_double_click(self.is_resizable, self.is_minimizable);
    }

    /// Returns the platform window's title, or an empty string if unavailable.
    pub fn window_title(&self) -> String {
        self.platform_window.get_title()
    }

    /// Returns a list of all tabbed windows and their titles.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn tabbed_windows(&self) -> Option<Vec<SystemWindowTab>> {
        self.platform_window.tabbed_windows()
    }

    /// Returns the tab bar visibility.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn tab_bar_visible(&self) -> bool {
        self.platform_window.tab_bar_visible()
    }

    /// Merges all open windows into a single tabbed window.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn merge_all_windows(&self) {
        self.platform_window.merge_all_windows()
    }

    /// Moves the tab to a new containing window.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn move_tab_to_new_window(&self) {
        self.platform_window.move_tab_to_new_window()
    }

    /// Shows or hides the window tab overview.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn toggle_window_tab_overview(&self) {
        self.platform_window.toggle_window_tab_overview()
    }

    /// Sets the tabbing identifier for the window.
    /// This is macOS specific.
    #[cfg(target_os = "macos")]
    pub fn set_tabbing_identifier(&self, tabbing_identifier: Option<String>) {
        self.platform_window
            .set_tabbing_identifier(tabbing_identifier)
    }

    /// Request the OS to play an alert sound. On some platforms this is associated
    /// with the window, for others it's just a simple global function call.
    pub fn play_system_bell(&self) {
        self.platform_window.play_system_bell()
    }

    /// Returns whether accessibility support is enabled for this window.
    ///
    /// This is false when the app was created with [`crate::Application::new_inaccessible`].
    /// Unlike [`Self::is_a11y_active`], this does not depend on whether assistive
    /// technology is currently connected, so it can be used to gate subscriptions
    /// that are only needed for accessibility.
    pub fn is_a11y_enabled(&self) -> bool {
        self.a11y.is_enabled()
    }

    /// Returns whether accessibility features are active for this frame,
    /// i.e. whether assistive technology (such as a screen reader) is
    /// connected and an accessibility tree is being built.
    ///
    /// Use this to skip computing data during rendering that is only
    /// observable through the accessibility tree. When accessibility is
    /// activated, a redraw is forced, so gated work is recomputed before the
    /// next tree update is sent to the platform.
    ///
    /// See the [accessibility guide](https://gpui.rs/docs/app/accessibility/) for an overview.
    pub fn is_a11y_active(&self) -> bool {
        self.a11y.is_active()
    }

    /// Debug representation of the last frame's accessibility information.
    pub fn debug_a11y_tree_json(&self) -> Option<String> {
        self.a11y.debug_tree_json()
    }

    /// Register a listener for an accessibility action on a specific node.
    /// The listener will be called when a screen reader requests the given
    /// action on the node identified by `node_id`.
    ///
    /// See the [accessibility guide](https://gpui.rs/docs/app/accessibility/) for an overview.
    pub fn on_a11y_action(
        &mut self,
        node_id: accesskit::NodeId,
        action: accesskit::Action,
        listener: impl FnMut(Option<&accesskit::ActionData>, &mut Window, &mut App) + 'static,
    ) {
        self.a11y
            .add_action_listener(node_id, action, Box::new(listener));
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn handle_a11y_action(&mut self, request: accesskit::ActionRequest, cx: &mut App) {
        if let Some(listeners) = self.a11y.action_listeners.get(&request.target_node) {
            let listeners = listeners.clone();
            let extra_data = request.data.as_ref();
            let mut matched = false;
            for (action, listener) in listeners {
                // A listener that causes its own action again is still running.
                if action == request.action
                    && let Ok(mut listener) = listener.try_borrow_mut()
                {
                    listener(extra_data, self, cx);
                    matched = true;
                }
            }
            if matched {
                return;
            }
        }

        // Fall back to built-in action handling.
        match request.action {
            accesskit::Action::Click => {
                if let Some(bounds) = self.a11y.node_bounds.get(&request.target_node).copied() {
                    let center = bounds.center();
                    let mouse_down = PlatformInput::MouseDown(crate::MouseDownEvent {
                        button: MouseButton::Left,
                        position: center,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    });
                    let mouse_up = PlatformInput::MouseUp(MouseUpEvent {
                        button: MouseButton::Left,
                        position: center,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    });
                    self.dispatch_event(mouse_down, cx);
                    self.dispatch_event(mouse_up, cx);
                }
            }
            accesskit::Action::Focus => {
                if let Some(focus_id) = self.a11y.focus_ids.get(&request.target_node).copied()
                    && let Some(handle) = cx.focus_handle_for_id(focus_id)
                {
                    self.focus(&handle, cx);
                }
            }
            accesskit::Action::Blur => {
                self.blur(cx);
            }
            _ => {
                log::debug!(
                    "Unhandled a11y action: {:?} on {:?}",
                    request.action,
                    request.target_node
                );
            }
        }
    }

    /// Toggles the inspector mode on this window.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn toggle_inspector(&mut self, cx: &mut App) {
        self.inspector = match self.inspector {
            None => Some(cx.new(|_| Inspector::new())),
            Some(_) => {
                self.rendered_frame.next_inspector_instance_ids = FxHashMap::default();
                self.rendered_frame.inspector_hitboxes = FxHashMap::default();
                None
            }
        };
        self.refresh();
    }

    /// Returns true if the window is in inspector mode.
    pub fn is_inspector_picking(&self, _cx: &App) -> bool {
        #[cfg(any(feature = "inspector", debug_assertions))]
        {
            if let Some(inspector) = &self.inspector {
                return inspector.read(_cx).is_picking();
            }
        }
        false
    }

    /// Executes the provided function with mutable access to an inspector state.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn with_inspector_state<T: 'static, R>(
        &mut self,
        inspector_id: Option<&crate::InspectorElementId>,
        cx: &mut App,
        f: impl FnOnce(&mut Option<T>, &mut Self) -> R,
    ) -> Option<R> {
        let inspector_id = inspector_id?;
        let inspector = self.inspector.as_ref()?;
        if inspector.read(cx).active_element_id() != Some(inspector_id) {
            return None;
        }
        let inspector = inspector.clone();
        Some(inspector.update(cx, |inspector, _cx| {
            inspector.with_active_element_state(self, f)
        }))
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) fn inspector_enabled(&self) -> bool {
        self.inspector.is_some()
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) fn build_inspector_element_id(
        &mut self,
        path: crate::InspectorElementPath,
    ) -> crate::InspectorElementId {
        self.invalidator.debug_assert_paint_or_prepaint();
        let path = Rc::new(path);
        let next_instance_id = self
            .rendered_frame
            .next_inspector_instance_ids
            .entry(path.clone())
            .or_insert(0);
        let instance_id = *next_instance_id;
        *next_instance_id += 1;
        crate::InspectorElementId { path, instance_id }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn prepaint_inspector(&mut self, inspector_width: Pixels, cx: &mut App) -> Option<AnyElement> {
        if let Some(inspector) = self.inspector.take() {
            let mut inspector_element = AnyView::from(inspector.clone()).into_any_element();
            inspector_element.prepaint_as_root(
                point(self.viewport_size.width - inspector_width, px(0.0)),
                size(inspector_width, self.viewport_size.height).into(),
                self,
                cx,
            );
            self.inspector = Some(inspector);
            Some(inspector_element)
        } else {
            None
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn paint_inspector(&mut self, inspector_element: Option<AnyElement>, cx: &mut App) {
        if let Some(mut inspector_element) = inspector_element {
            inspector_element.paint(self, cx);
        };
    }

    /// Registers a hitbox that can be used for inspector picking mode, allowing users to select and
    /// inspect UI elements by clicking on them.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn insert_inspector_hitbox(
        &mut self,
        hitbox_id: HitboxId,
        inspector_id: Option<&crate::InspectorElementId>,
        cx: &App,
    ) {
        self.invalidator.debug_assert_paint_or_prepaint();
        if !self.is_inspector_picking(cx) {
            return;
        }
        if let Some(inspector_id) = inspector_id {
            self.rendered_frame
                .inspector_hitboxes
                .insert(hitbox_id, inspector_id.clone());
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn paint_inspector_hitbox(&mut self, cx: &App) {
        if let Some(inspector) = self.inspector.as_ref() {
            let inspector = inspector.read(cx);
            if let Some((hitbox_id, _)) =
                self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                && let Some(hitbox) = self.rendered_frame.records.find_hitbox(hitbox_id)
            {
                self.paint_quad(crate::fill(hitbox.bounds, crate::rgba(0x61afef4d)));
            }
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn handle_inspector_mouse_event(&mut self, event: &dyn Any, cx: &mut App) {
        let Some(inspector) = self.inspector.clone() else {
            return;
        };
        if event.downcast_ref::<MouseMoveEvent>().is_some() {
            inspector.update(cx, |inspector, _cx| {
                if let Some((_, inspector_id)) =
                    self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                {
                    inspector.hover(inspector_id, self);
                }
            });
        } else if event.downcast_ref::<crate::MouseDownEvent>().is_some() {
            inspector.update(cx, |inspector, _cx| {
                if let Some((_, inspector_id)) =
                    self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                {
                    inspector.select(inspector_id, self);
                }
            });
        } else if let Some(event) = event.downcast_ref::<crate::ScrollEvent>() {
            // This should be kept in sync with SCROLL_LINES in x11 platform.
            const SCROLL_LINES: f32 = 3.0;
            const SCROLL_PIXELS_PER_LAYER: f32 = 36.0;
            let delta_y = event
                .delta
                .pixel_delta(
                    px(SCROLL_PIXELS_PER_LAYER / SCROLL_LINES),
                    size(px(SCROLL_PIXELS_PER_LAYER), px(SCROLL_PIXELS_PER_LAYER)),
                )
                .y;
            inspector.update(cx, |inspector, _cx| {
                if let Some(depth) = inspector.pick_depth.as_mut() {
                    *depth += f32::from(delta_y) / SCROLL_PIXELS_PER_LAYER;
                    let max_depth = self.mouse_hit_test.ids.len() as f32 - 0.5;
                    if *depth < 0.0 {
                        *depth = 0.0;
                    } else if *depth > max_depth {
                        *depth = max_depth;
                    }
                    if let Some((_, inspector_id)) =
                        self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                    {
                        inspector.set_active_element_id(inspector_id, self);
                    }
                }
            });
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn hovered_inspector_hitbox(
        &self,
        inspector: &Inspector,
        frame: &Frame,
    ) -> Option<(HitboxId, crate::InspectorElementId)> {
        if let Some(pick_depth) = inspector.pick_depth {
            let depth = (pick_depth as i64).try_into().unwrap_or(0);
            let max_skipped = self.mouse_hit_test.ids.len().saturating_sub(1);
            let skip_count = (depth as usize).min(max_skipped);
            for hitbox_id in self.mouse_hit_test.ids.iter().skip(skip_count) {
                if let Some(inspector_id) = frame.inspector_hitboxes.get(hitbox_id) {
                    return Some((*hitbox_id, inspector_id.clone()));
                }
            }
        }
        None
    }

    /// For testing: set the current modifier keys state.
    /// This does not generate any events.
    #[cfg(any(test, feature = "test-support"))]
    #[deprecated(
        since = "0.4.0",
        note = "use `VisualTestContext::simulate_modifiers_change` to deliver a modifier event"
    )]
    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.modifiers = modifiers;
    }

    /// Dispatches a mouse move directly, without changing platform cursor state.
    #[cfg(any(test, feature = "test-support"))]
    #[deprecated(
        since = "0.4.0",
        note = "use `dispatch_mouse_move` for direct dispatch or `VisualTestContext::simulate_mouse_move` for platform input"
    )]
    pub fn simulate_mouse_move(&mut self, position: Point<Pixels>, cx: &mut App) {
        self.dispatch_mouse_move(position, cx);
    }

    /// Dispatches mouse motion inside a window update to exercise hover and tooltip
    /// handlers without changing cursor visibility. For simulated platform input,
    /// use [`crate::VisualTestContext::simulate_mouse_move`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn dispatch_mouse_move(&mut self, position: Point<Pixels>, cx: &mut App) {
        let event = PlatformInput::MouseMove(MouseMoveEvent {
            position,
            modifiers: self.modifiers,
            pressed_button: None,
        });
        let _ = self.dispatch_event(event, cx);
    }

    #[inline(never)]
    fn take_element_state(
        &mut self,
        global_id: &GlobalElementId,
        state_type: TypeId,
    ) -> (ElementStateHandle, Option<ElementStateBox>) {
        if let Some(id) = self
            .rendered_frame
            .element_state_ids
            .get(global_id)
            .and_then(|entries| {
                entries
                    .iter()
                    .find_map(|&(ty, id)| (ty == state_type).then_some(id))
            })
        {
            let current_record = self.rendered_frame.records.current_id();
            let slot = &mut self.rendered_frame.element_states[id];
            let state = slot.value.checkout();
            if slot.owner != current_record {
                let prev_owner = slot.owner;
                slot.owner = current_record;
                self.rendered_frame
                    .records
                    .push_element_state(id, prev_owner);
            }
            return (ElementStateHandle::Existing(id), state);
        }
        (
            ElementStateHandle::New((global_id.clone(), state_type)),
            None,
        )
    }

    #[inline(never)]
    fn insert_element_state(&mut self, handle: ElementStateHandle, state: ElementStateBox) {
        match handle {
            ElementStateHandle::Existing(id) => {
                if let Some(slot) = self.rendered_frame.element_states.get_mut(id) {
                    slot.value.set(state);
                }
            }
            ElementStateHandle::New((global_id, state_type)) => {
                let current_record = self.rendered_frame.records.current_id();
                if let Some(id) = self
                    .rendered_frame
                    .element_state_ids
                    .get(&global_id)
                    .and_then(|entries| {
                        entries
                            .iter()
                            .find_map(|&(ty, id)| (ty == state_type).then_some(id))
                    })
                {
                    let slot = &mut self.rendered_frame.element_states[id];
                    slot.value.set(state);
                    if slot.owner != current_record {
                        let prev_owner = slot.owner;
                        slot.owner = current_record;
                        self.rendered_frame
                            .records
                            .push_element_state(id, prev_owner);
                    }
                    return;
                }
                let id = self.rendered_frame.element_states.insert(ElementStateSlot {
                    key: (global_id.clone(), state_type),
                    value: CheckoutSlot::Present(state),
                    owner: current_record,
                });
                self.rendered_frame
                    .element_state_ids
                    .entry(global_id)
                    .or_default()
                    .push((state_type, id));
                self.rendered_frame
                    .records
                    .push_element_state(id, FrameRecordId::default());
            }
        }
    }

    /// Returns the last painted bounds of an element with this debug selector.
    /// Returns `None` when debug selectors are not recorded.
    #[cfg(any(test, feature = "test-support"))]
    pub fn debug_bounds(&self, selector: &str) -> Option<Bounds<Pixels>> {
        cfg_select! {
            any(test, debug_assertions) => self.rendered_frame.debug_bounds.get(selector).copied(),
            _ => {
                let _ = selector;
                None
            }
        }
    }

    /// Paints an isolated element into the window for input and layout tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn draw_element_for_test<E: Element>(
        &mut self,
        origin: Point<Pixels>,
        space: Size<AvailableSpace>,
        f: impl FnOnce(&mut Window, &mut App) -> E,
        cx: &mut App,
    ) -> (E::RequestLayoutState, E::PrepaintState) {
        let arena_scope = ElementArenaScope::enter(&cx.element_arena);

        let previous_focus_path = self.rendered_frame.focus_path();
        let previous_window_active = self.rendered_frame.window_active;
        self.rendered_frame.focus = None;

        let prev_root = self.rendered_frame.records.begin_frame();
        self.rendered_frame.active_deferred_draws.clear();
        self.freed_records.clear();
        self.rendered_frame.dispatch_tree.deactivate();

        self.invalidator.set_phase(DrawPhase::Prepaint);
        let mut element = crate::Drawable::new(f(self, cx));
        element.layout_as_root(space, self, cx);
        self.with_absolute_element_offset(origin, |window| element.prepaint(window, cx));
        self.prepaint_deferred_draws(0, cx);
        self.rendered_frame.records.prepare_native_view_hitboxes();
        self.mouse_hit_test = self.hit_test_pointer();

        self.invalidator.set_phase(DrawPhase::Paint);
        self.rendered_frame.scene.clear();
        let (request_layout_state, prepaint_state) = element.paint(self, cx);
        self.paint_deferred_draws(0..self.rendered_frame.active_deferred_draws.len(), cx);
        self.rendered_frame
            .records
            .replay_tab_stops(&mut self.rendered_frame.tab_stops);

        self.sweep_freed_records(prev_root);

        self.layout_engine.as_mut().unwrap().clear();
        self.text_system().finish_frame();
        self.rendered_frame.scene.finish();
        self.rendered_frame
            .records
            .collect_painted_images(&mut self.rendered_frame.painted_images);
        self.rendered_frame
            .records
            .collect_window_control_hitboxes(&mut self.rendered_frame.window_control_hitboxes);
        #[cfg(any(test, debug_assertions))]
        self.rendered_frame
            .records
            .collect_debug_bounds(&mut self.rendered_frame.debug_bounds);

        self.rendered_frame.window_active = self.active.get();
        self.invalidator.set_phase(DrawPhase::Focus);
        self.dispatch_focus_events(previous_focus_path, previous_window_active, cx);
        self.invalidator.set_phase(DrawPhase::None);

        drop(element);
        arena_scope.exit(&cx.element_arena).clear(cx);

        (request_layout_state, prepaint_state)
    }

    #[cfg(test)]
    pub(crate) fn clear_painted_scene(&mut self) {
        self.rendered_frame.scene.clear();
    }

    #[cfg(test)]
    pub(crate) fn flatten_painted_scene(&mut self) -> &Scene {
        &self.rendered_frame.scene
    }

    #[inline(never)]
    fn observe_keyed_state<S: 'static>(state: &Entity<S>, current_view: EntityId, cx: &mut App) {
        cx.observe(state, move |_, cx| {
            cx.notify(current_view);
        })
        .detach();
    }
}

// #[derive(Clone, Copy, Eq, PartialEq, Hash)]
slotmap::new_key_type! {
    /// A unique identifier for a window.
    pub struct WindowId;
}

impl WindowId {
    /// Converts this window ID to a `u64`.
    pub fn as_u64(&self) -> u64 {
        self.0.as_ffi()
    }
}

impl From<u64> for WindowId {
    fn from(value: u64) -> Self {
        WindowId(slotmap::KeyData::from_ffi(value))
    }
}

/// A handle to a window with a specific root view type.
/// Note that this does not keep the window alive on its own.
#[derive(Deref, DerefMut)]
pub struct WindowHandle<V> {
    #[deref]
    #[deref_mut]
    pub(crate) any_handle: AnyWindowHandle,
    state_type: PhantomData<fn(V) -> V>,
}

impl<V> Debug for WindowHandle<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowHandle")
            .field("any_handle", &self.any_handle.id.as_u64())
            .finish()
    }
}

impl<V: 'static + Render> WindowHandle<V> {
    /// Creates a new handle from a window ID.
    /// This does not check if the root type of the window is `V`.
    pub fn new(id: WindowId) -> Self {
        WindowHandle {
            any_handle: AnyWindowHandle {
                id,
                state_type: TypeId::of::<V>(),
                root_entity_type_name: std::any::type_name::<V>(),
            },
            state_type: PhantomData,
        }
    }

    /// Compatibility alias for [`Self::entity`]. Prefer `entity` for new code.
    #[cfg(any(test, feature = "test-support"))]
    pub fn root<C>(&self, cx: &mut C) -> Result<Entity<V>>
    where
        C: AppContext,
    {
        self.entity(cx)
    }

    /// Updates the root view of this window.
    ///
    /// This will fail if the window has been closed or if the root view's type does not match
    #[track_caller]
    pub fn update<C, R>(
        &self,
        cx: &mut C,
        update: impl FnOnce(&mut V, &mut Window, &mut Context<V>) -> R,
    ) -> Result<R>
    where
        C: AppContext,
    {
        cx.update_window(self.any_handle, |root_view, window, cx| {
            let view = root_view
                .downcast::<V>()
                .map_err(|_| anyhow!("the type of the window's root view has changed"))?;

            Ok(view.update(cx, |view, cx| update(view, window, cx)))
        })?
    }

    /// Borrows the window's root view without starting an update.
    ///
    /// Returns an error if the window is closed, is already being updated,
    /// or does not have a root view of type `V`.
    pub fn read<'a>(&self, cx: &'a App) -> Result<&'a V> {
        Ok(cx.window_root(self)?.read(cx))
    }

    /// Reads the window's root view with a callback, without starting an update.
    ///
    /// Returns an error if the window is closed, is already being updated,
    /// or does not have a root view of type `V`.
    pub fn read_with<C, R>(&self, cx: &C, read_with: impl FnOnce(&V, &App) -> R) -> Result<R>
    where
        C: AppContext,
    {
        cx.read_window(self, |root_view, cx| read_with(root_view.read(cx), cx))
    }

    /// Gets the window's root entity without starting an update.
    ///
    /// Returns an error if the window is closed, is already being updated,
    /// or does not have a root view of type `V`.
    pub fn entity<C>(&self, cx: &C) -> Result<Entity<V>>
    where
        C: AppContext,
    {
        cx.read_window(self, |root_view, _cx| root_view)
    }

    /// Check if this window is 'active'.
    ///
    /// Will return `None` if the window is closed or currently
    /// borrowed.
    pub fn is_active(&self, cx: &mut App) -> Option<bool> {
        cx.update_window(self.any_handle, |_, window, _| window.is_window_active())
            .ok()
    }
}

impl<V> Copy for WindowHandle<V> {}

impl<V> Clone for WindowHandle<V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> PartialEq for WindowHandle<V> {
    fn eq(&self, other: &Self) -> bool {
        self.any_handle == other.any_handle
    }
}

impl<V> Eq for WindowHandle<V> {}

impl<V> Hash for WindowHandle<V> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.any_handle.hash(state);
    }
}

impl<V: 'static> From<WindowHandle<V>> for AnyWindowHandle {
    fn from(val: WindowHandle<V>) -> Self {
        val.any_handle
    }
}

/// A handle to a window with any root view type, which can be downcast to a window with a specific root view type.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct AnyWindowHandle {
    pub(crate) id: WindowId,
    state_type: TypeId,
    root_entity_type_name: &'static str,
}

impl AnyWindowHandle {
    /// Creates a view in this window. Panics if the window is unavailable.
    #[cfg(any(test, feature = "test-support"))]
    #[track_caller]
    pub fn build_entity<V: Render + 'static>(
        &self,
        cx: &mut impl AppContext,
        build_view: impl FnOnce(&mut Window, &mut Context<V>) -> V,
    ) -> Entity<V> {
        self.update(cx, |_, window, cx| cx.new(|cx| build_view(window, cx)))
            .expect("failed to build entity in test window")
    }

    /// Get the ID of this window.
    pub fn window_id(&self) -> WindowId {
        self.id
    }

    /// Returns the name of the window's declared root entity type.
    pub fn root_entity_type_name(&self) -> &'static str {
        self.root_entity_type_name
    }

    /// Attempt to convert this handle to a window handle with a specific root view type.
    /// If the types do not match, this will return `None`.
    pub fn downcast<T: 'static>(&self) -> Option<WindowHandle<T>> {
        if TypeId::of::<T>() == self.state_type {
            Some(WindowHandle {
                any_handle: *self,
                state_type: PhantomData,
            })
        } else {
            None
        }
    }

    /// Updates the state of the root view of this window.
    ///
    /// This will fail if the window has been closed.
    #[track_caller]
    pub fn update<C, R>(
        self,
        cx: &mut C,
        update: impl FnOnce(AnyView, &mut Window, &mut App) -> R,
    ) -> Result<R>
    where
        C: AppContext,
    {
        cx.update_window(self, update)
    }

    /// Read the state of the root view of this window.
    ///
    /// This will fail if the window has been closed.
    pub fn read<T, C, R>(self, cx: &C, read: impl FnOnce(Entity<T>, &App) -> R) -> Result<R>
    where
        C: AppContext,
        T: 'static,
    {
        let view = self
            .downcast::<T>()
            .context("the type of the window's root view has changed")?;

        cx.read_window(&view, read)
    }
}

impl HasWindowHandle for Window {
    fn window_handle(&self) -> Result<raw_window_handle::WindowHandle<'_>, HandleError> {
        self.platform_window.window_handle()
    }
}

impl HasDisplayHandle for Window {
    fn display_handle(
        &self,
    ) -> std::result::Result<raw_window_handle::DisplayHandle<'_>, HandleError> {
        self.platform_window.display_handle()
    }
}

/// An identifier for an [`Element`].
///
/// Can be constructed with a string, a number, or both, as well
/// as other internal representations.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ElementId {
    /// The ID of a View element
    View(EntityId),
    /// An integer ID.
    Integer(u64),
    /// A string based ID.
    Name(SharedString),
    /// A UUID.
    Uuid(Uuid),
    /// An ID that's equated with a focus handle.
    FocusHandle(FocusId),
    /// A combination of a name and an integer.
    NamedInteger(SharedString, u64),
    /// A path.
    Path(Arc<std::path::Path>),
    /// A code location.
    CodeLocation(core::panic::Location<'static>),
    /// A labeled child of an element.
    NamedChild(Arc<ElementId>, SharedString),
    /// A byte array ID (used for text-anchors)
    OpaqueId([u8; 20]),
}

impl ElementId {
    /// Constructs an `ElementId::NamedInteger` from a name and `usize`.
    pub fn named_usize(name: impl Into<SharedString>, integer: usize) -> ElementId {
        Self::NamedInteger(name.into(), integer as u64)
    }
}

impl Display for ElementId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ElementId::View(entity_id) => write!(f, "view-{}", entity_id)?,
            ElementId::Integer(ix) => write!(f, "{}", ix)?,
            ElementId::Name(name) => write!(f, "{}", name)?,
            ElementId::FocusHandle(_) => write!(f, "FocusHandle")?,
            ElementId::NamedInteger(s, i) => write!(f, "{}-{}", s, i)?,
            ElementId::Uuid(uuid) => write!(f, "{}", uuid)?,
            ElementId::Path(path) => write!(f, "{}", path.display())?,
            ElementId::CodeLocation(location) => write!(f, "{}", location)?,
            ElementId::NamedChild(id, name) => write!(f, "{}-{}", id, name)?,
            ElementId::OpaqueId(opaque_id) => write!(f, "{:x?}", opaque_id)?,
        }

        Ok(())
    }
}

impl TryInto<SharedString> for ElementId {
    type Error = anyhow::Error;

    fn try_into(self) -> anyhow::Result<SharedString> {
        if let ElementId::Name(name) = self {
            Ok(name)
        } else {
            anyhow::bail!("element id is not string")
        }
    }
}

impl From<u64> for ElementId {
    fn from(id: u64) -> Self {
        ElementId::Integer(id)
    }
}

impl From<usize> for ElementId {
    fn from(id: usize) -> Self {
        ElementId::Integer(id as u64)
    }
}

impl From<i32> for ElementId {
    fn from(id: i32) -> Self {
        Self::Integer(id as u64)
    }
}

impl From<SharedString> for ElementId {
    fn from(name: SharedString) -> Self {
        ElementId::Name(name)
    }
}

impl From<String> for ElementId {
    fn from(name: String) -> Self {
        ElementId::Name(name.into())
    }
}

impl From<Arc<str>> for ElementId {
    fn from(name: Arc<str>) -> Self {
        ElementId::Name(name.into())
    }
}

impl From<Arc<std::path::Path>> for ElementId {
    fn from(path: Arc<std::path::Path>) -> Self {
        ElementId::Path(path)
    }
}

impl From<&'static str> for ElementId {
    fn from(name: &'static str) -> Self {
        ElementId::Name(SharedString::new_static(name))
    }
}

impl<'a> From<&'a FocusHandle> for ElementId {
    fn from(handle: &'a FocusHandle) -> Self {
        ElementId::FocusHandle(handle.id)
    }
}

impl From<(&'static str, EntityId)> for ElementId {
    fn from((name, id): (&'static str, EntityId)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id.as_u64())
    }
}

impl From<(&'static str, usize)> for ElementId {
    fn from((name, id): (&'static str, usize)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id as u64)
    }
}

impl From<(SharedString, usize)> for ElementId {
    fn from((name, id): (SharedString, usize)) -> Self {
        ElementId::NamedInteger(name, id as u64)
    }
}

impl From<(&'static str, u64)> for ElementId {
    fn from((name, id): (&'static str, u64)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id)
    }
}

impl From<Uuid> for ElementId {
    fn from(value: Uuid) -> Self {
        Self::Uuid(value)
    }
}

impl From<(&'static str, u32)> for ElementId {
    fn from((name, id): (&'static str, u32)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), u64::from(id))
    }
}

impl<T: Into<SharedString>> From<(ElementId, T)> for ElementId {
    fn from((id, name): (ElementId, T)) -> Self {
        ElementId::NamedChild(Arc::new(id), name.into())
    }
}

impl From<&'static core::panic::Location<'static>> for ElementId {
    fn from(location: &'static core::panic::Location<'static>) -> Self {
        ElementId::CodeLocation(*location)
    }
}

impl From<[u8; 20]> for ElementId {
    fn from(opaque_id: [u8; 20]) -> Self {
        ElementId::OpaqueId(opaque_id)
    }
}

/// A rectangle to be rendered in the window at the given position and size.
/// Passed as an argument [`Window::paint_quad`].
#[derive(Clone)]
pub struct PaintQuad {
    /// The bounds of the quad within the window.
    pub bounds: Bounds<Pixels>,
    /// The radii of the quad's corners.
    pub corner_radii: Corners<Pixels>,
    /// The background color of the quad.
    pub background: Background,
    /// The widths of the quad's borders.
    pub border_widths: Edges<Pixels>,
    /// The color of the quad's borders.
    pub border_color: Hsla,
    /// The style of the quad's borders.
    pub border_style: BorderStyle,
}

/// A quad whose corners are smoothed from circular arcs towards a squircle. Kept apart from
/// [`PaintQuad`] so code that builds a `PaintQuad` for upstream GPUI builds against this one.
#[derive(Clone)]
pub struct SmoothQuad {
    /// The quad to paint.
    pub quad: PaintQuad,
    /// How far its corners are smoothed, from 0 to 1. See [`crate::Styled::corner_smoothing`].
    pub corner_smoothing: f32,
}

impl From<PaintQuad> for SmoothQuad {
    fn from(quad: PaintQuad) -> Self {
        SmoothQuad {
            quad,
            corner_smoothing: 0.,
        }
    }
}

impl PaintQuad {
    /// Sets how far the quad's corners are smoothed towards a squircle, from 0 to 1.
    pub fn corner_smoothing(self, corner_smoothing: f32) -> SmoothQuad {
        SmoothQuad {
            quad: self,
            corner_smoothing: corner_smoothing.clamp(0.0, 1.0),
        }
    }

    /// Sets the corner radii of the quad.
    pub fn corner_radii(self, corner_radii: impl Into<Corners<Pixels>>) -> Self {
        PaintQuad {
            corner_radii: corner_radii.into(),
            ..self
        }
    }

    /// Sets the border widths of the quad.
    pub fn border_widths(self, border_widths: impl Into<Edges<Pixels>>) -> Self {
        PaintQuad {
            border_widths: border_widths.into(),
            ..self
        }
    }

    /// Sets the border color of the quad.
    pub fn border_color(self, border_color: impl Into<Hsla>) -> Self {
        PaintQuad {
            border_color: border_color.into(),
            ..self
        }
    }

    /// Sets the background color of the quad.
    pub fn background(self, background: impl Into<Background>) -> Self {
        PaintQuad {
            background: background.into(),
            ..self
        }
    }
}

/// Creates a quad with the given parameters.
pub fn quad(
    bounds: Bounds<Pixels>,
    corner_radii: impl Into<Corners<Pixels>>,
    background: impl Into<Background>,
    border_widths: impl Into<Edges<Pixels>>,
    border_color: impl Into<Hsla>,
    border_style: BorderStyle,
) -> PaintQuad {
    PaintQuad {
        bounds,
        corner_radii: corner_radii.into(),
        background: background.into(),
        border_widths: border_widths.into(),
        border_color: border_color.into(),
        border_style,
    }
}

/// Creates a filled quad with the given bounds and background color.
pub fn fill(bounds: impl Into<Bounds<Pixels>>, background: impl Into<Background>) -> PaintQuad {
    PaintQuad {
        bounds: bounds.into(),
        corner_radii: (0.).into(),
        background: background.into(),
        border_widths: (0.).into(),
        border_color: transparent_black(),
        border_style: BorderStyle::default(),
    }
}

/// Creates a rectangle outline with the given bounds, border color, and a 1px border width
pub fn outline(
    bounds: impl Into<Bounds<Pixels>>,
    border_color: impl Into<Hsla>,
    border_style: BorderStyle,
) -> PaintQuad {
    PaintQuad {
        bounds: bounds.into(),
        corner_radii: (0.).into(),
        background: transparent_black().into(),
        border_widths: (1.).into(),
        border_color: border_color.into(),
        border_style,
    }
}

#[inline(never)]
fn with_element_arena_erased(callback: &mut dyn FnMut(&mut Arena)) -> Result<(), AccessError> {
    if let Some(arena_pointer) = CURRENT_ELEMENT_ARENA.try_with(Cell::get)? {
        // SAFETY: The pointer is valid for the duration of the draw operation
        // that set it, and we're being called during that same draw.
        let arena_cell = unsafe { &*arena_pointer };
        callback(&mut arena_cell.borrow_mut());
        Ok(())
    } else {
        ELEMENT_ARENA.try_with(|arena| callback(&mut arena.borrow_mut()))
    }
}

#[cfg(test)]
mod tests {
    use crate::TestBackgroundExecutorExt as _;
    use std::{
        cell::{Cell, RefCell},
        path::PathBuf,
        rc::Rc,
        time::Duration,
    };

    use crate::executor::TaskExt as _;
    use crate::{
        AnyWindowHandle, AppContext as _, BackGestureEvent, BackGesturePhase, Bounds, ContentMask,
        Context, Corners, CursorStyle, DispatchPhase, DragMoveEvent, Empty, Entity,
        ExternalDragPayload, ExternalPaths, FileDragPaths, FileDropEvent, FocusHandle,
        InputEvent as _, InteractiveElement as _, IntoElement, KeyDownEvent, Keystroke,
        LongPressEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement,
        Pixels, PlatformInput, Point, Render, RequestFrameOptions, ScaledPixels,
        StatefulInteractiveElement as _, Styled, TestAppContext, ThermalState, TouchDragEvent,
        TouchEvent, TouchId, TouchPhase, Underline, UnderlineStyle, Window, WindowAppearance,
        WindowBounds, WindowOptions, canvas, div, hsla, point, prelude::FluentBuilder as _, px,
        size,
    };

    #[gpui::test]
    fn borrowed_and_owned_element_state_share_a_slot(cx: &mut TestAppContext) {
        struct Counter(usize);

        cx.add_empty_window()
            .draw(Point::default(), size(px(10.), px(10.)), |_, _| {
                canvas(
                    |_, window, _| {
                        window.with_global_id("counter".into(), |id, window| {
                            window.with_element_state_mut(id, |slot, _| {
                                assert!(slot.is_none());
                                *slot = Some(Counter(1));
                            });
                        });
                    },
                    |_, _, window, _| {
                        window.with_global_id("counter".into(), |id, window| {
                            window.with_element_state::<Counter, _>(id, |state, _| {
                                ((), Counter(state.unwrap().0 + 1))
                            });
                            let count =
                                window.with_element_state_mut::<Counter, _>(id, |slot, _| {
                                    let state = slot.as_mut().unwrap();
                                    state.0 += 1;
                                    state.0
                                });
                            assert_eq!(count, 3);
                        });
                    },
                )
            });
    }

    #[gpui::test]
    #[should_panic(expected = "element state must be initialized")]
    fn borrowed_element_state_cannot_be_left_empty(cx: &mut TestAppContext) {
        cx.add_empty_window()
            .draw(Point::default(), size(px(10.), px(10.)), |_, _| {
                canvas(
                    |_, window, _| {
                        window.with_global_id("empty".into(), |id, window| {
                            window.with_element_state_mut::<usize, _>(id, |_, _| {});
                        });
                    },
                    |_, _, _, _| {},
                )
            });
    }

    #[gpui::test]
    fn test_dropped_focus_handle_blurs_only_its_windows(cx: &mut TestAppContext) {
        let windows = [
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
        ];
        let (handle, other_handle, survivor) =
            cx.update(|cx| (cx.focus_handle(), cx.focus_handle(), cx.focus_handle()));
        for window in &windows[..2] {
            window
                .update(cx, |_, window, cx| window.focus(&handle, cx))
                .expect("window exists");
        }
        windows[2]
            .update(cx, |_, window, cx| window.focus(&other_handle, cx))
            .expect("window exists");
        let survivor_generation = windows[3]
            .update(cx, |_, window, cx| {
                window.focus(&survivor, cx);
                window.focus_generation()
            })
            .expect("window exists");
        let unfocused_generation = windows[4]
            .update(cx, |_, window, _| window.focus_generation())
            .expect("window exists");

        cx.update(|cx| {
            for _ in 0..1_000 {
                drop(cx.focus_handle());
            }
            drop((handle, other_handle));
        });
        for window in &windows[..3] {
            window
                .update(cx, |_, window, _| assert_eq!(window.focus, None))
                .expect("window exists");
        }
        windows[3]
            .update(cx, |_, window, cx| {
                assert_eq!(window.focused(cx).as_ref(), Some(&survivor));
                assert_eq!(window.focus_generation(), survivor_generation);
            })
            .expect("window exists");
        windows[4]
            .update(cx, |_, window, _| {
                assert_eq!(window.focus, None);
                assert_eq!(window.focus_generation(), unfocused_generation);
            })
            .expect("window exists");
    }

    #[gpui::test]
    fn test_native_close_defers_app_access(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let platform_window = cx.platform().expect_window(window.into());
        cx.update(|app| {
            platform_window.simulate_close();
            assert!(app.windows.contains_key(window.window_id()));
        });
        cx.run_until_parked();
        assert!(!cx.windows().contains(&window.into()));
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_frame_requests_and_skips_are_journaled(cx: &mut TestAppContext) {
        use crate::FrameRequestSource;
        use crate::profiler::journal::{
            self, ForegroundJournalEntry, FrameSkipReason, IntervalBoundary,
        };

        let window = cx.add_window(|_, _| EmptyView);
        let platform_window = cx.platform().expect_window(window.into());
        platform_window.simulate_active_status_change(true);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let (journal, _guard) =
            journal::install_test_foreground_journal(64, 4, cx.executor().into());
        let mut collector = journal.collector();

        for (signal_at, source) in [
            (
                Some(cx.executor().now()),
                FrameRequestSource::NativeCallback,
            ),
            (Some(cx.executor().now()), FrameRequestSource::LocalSchedule),
            (None, FrameRequestSource::NativeCallback),
        ] {
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at,
                signal_source: source,
                require_presentation: true,
                ..Default::default()
            });
            let entries = collector.collect_unseen().entries;
            let signal_index = entries
                .iter()
                .position(|entry| {
                    matches!(
                        entry,
                        ForegroundJournalEntry::PlatformSignal(signal)
                            if signal.window_id == window.window_id()
                                && signal.signal_at == signal_at
                                && signal.source == source
                                && signal_at.is_none_or(|at| signal.handled_at >= at)
                    )
                })
                .expect("frame request metadata");
            let skip_index = entries
                .iter()
                .position(|entry| {
                    matches!(
                        entry,
                        ForegroundJournalEntry::Boundary(IntervalBoundary::FrameSkipped(skipped))
                            if skipped.window_id == window.window_id()
                                && skipped.reason == FrameSkipReason::NoRenderNeeded
                    )
                })
                .expect("completed no-render boundary");
            assert!(signal_index < skip_index);
        }
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_frame_demand_survives_throttling(cx: &mut TestAppContext) {
        use crate::profiler::journal::{
            self, ForegroundJournalEntry, FrameSkipReason, IntervalBoundary,
        };
        use gpui_scheduler::Instant;

        let (journal, _guard) =
            journal::install_test_foreground_journal(256, 4, cx.executor().into());
        let mut collector = journal.collector();
        for (initially_dirty, schedule_callback) in [(true, false), (false, true)] {
            // Keep the throttle closed without depending on short wall-clock deadlines.
            let window = cx
                .application_handle()
                .open_window(
                    WindowOptions {
                        inactive_frame_interval: Some(Duration::from_secs(3600)),
                        ..Default::default()
                    },
                    |_, cx| cx.new(|_| EmptyView),
                )
                .expect("open inactive test window");
            let platform_window = cx.platform().expect_window(window.into());
            platform_window.simulate_active_status_change(false);
            platform_window.simulate_frame_request(RequestFrameOptions::default());
            let callback_ran = Rc::new(Cell::new(false));
            let draws_before = window
                .update(cx, |_, window, _| {
                    let draws_before = window
                        .frame_duration_snapshot()
                        .draw_duration_histogram
                        .len();
                    if initially_dirty {
                        window.refresh();
                    }
                    if schedule_callback {
                        window.on_next_frame({
                            let callback_ran = callback_ran.clone();
                            move |window, _| {
                                callback_ran.set(true);
                                window.refresh();
                            }
                        });
                    }
                    draws_before
                })
                .expect("schedule throttled frame");
            // Skips only seal retained work, so give the throttled skip some.
            let input_at = Instant::now();
            journal::record_input(journal::InputTiming {
                kind: "test",
                start: input_at,
                end: input_at,
                caused_invalidation: false,
            });
            collector.collect_unseen();
            let wakes_before = platform_window.frame_wake_count();
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at: Some(Instant::now()),
                ..Default::default()
            });
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window
                            .frame_duration_snapshot()
                            .draw_duration_histogram
                            .len(),
                        draws_before,
                    );
                })
                .expect("inspect deferred frame");
            assert!(!callback_ran.get());
            assert!(platform_window.frame_scheduled());
            assert!(platform_window.frame_wake_count() > wakes_before);
            assert!(collector.collect_unseen().entries.iter().any(|entry| {
                matches!(
                    entry,
                    ForegroundJournalEntry::Boundary(IntervalBoundary::FrameSkipped(skipped))
                        if skipped.window_id == window.window_id()
                            && skipped.reason == FrameSkipReason::InactiveFrameRateLimit
                )
            }));
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at: Some(Instant::now()),
                require_presentation: true,
                ..Default::default()
            });
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window
                            .frame_duration_snapshot()
                            .draw_duration_histogram
                            .len(),
                        draws_before + 1,
                    );
                })
                .expect("inspect presented frame");
            assert_eq!(callback_ran.get(), schedule_callback);
        }
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_deferred_presentation_retries_without_redraw_and_journals_once(
        cx: &mut TestAppContext,
    ) {
        use crate::DrawOutcome;
        use crate::profiler::journal::{
            self, ForegroundJournalEntry as Entry, FrameSkipReason, IntervalBoundary as Boundary,
        };
        use gpui_scheduler::Instant;

        let (journal, _guard) =
            journal::install_test_foreground_journal(256, 4, cx.executor().into());
        let mut collector = journal.collector();

        // Use an inactive window with a long throttle interval so retrying a
        // deferred presentation also proves it bypasses throttling.
        let options = WindowOptions {
            inactive_frame_interval: Some(Duration::from_secs(3600)),
            ..Default::default()
        };
        let window = cx
            .application_handle()
            .open_window(options, |_, cx| cx.new(|_| EmptyView))
            .expect("open inactive test window");
        let platform_window = cx.platform().expect_window(window.into());
        let window_id = window.window_id();
        let request_frame = |require_presentation| {
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at: Some(Instant::now()),
                require_presentation,
                ..Default::default()
            });
        };
        platform_window.simulate_active_status_change(false);
        request_frame(true);

        let sample_counts = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, w, _| {
                    let s = w.frame_duration_snapshot();
                    (
                        s.draw_duration_histogram.len(),
                        s.dirty_to_present_histogram.len(),
                    )
                })
                .expect("read frame duration snapshot")
        };
        let is_presented = |e: &Entry| matches!(e, Entry::Boundary(Boundary::Presented(p)) if p.frame.window_id == window_id);
        let is_no_render = |e: &Entry| matches!(e, Entry::Boundary(Boundary::FrameSkipped(s)) if s.reason == FrameSkipReason::NoRenderNeeded);

        let (draws_before, presents_before) = sample_counts(cx);
        window.update(cx, |_, w, _| w.refresh()).unwrap();
        collector.collect_unseen();

        // Tick 1 builds the scene, then defers presentation in the backend.
        platform_window.set_next_draw_outcome(DrawOutcome::Deferred);
        let draw_calls = platform_window.draw_count();
        let wakes_before = platform_window.frame_wake_count();
        request_frame(true);

        assert_eq!(platform_window.draw_count(), draw_calls + 1);
        assert!(platform_window.frame_wake_count() > wakes_before);
        assert_eq!(sample_counts(cx), (draws_before + 1, presents_before));
        let deferred = collector.collect_unseen().entries;
        assert!(deferred.iter().any(|e| matches!(
            e,
            Entry::PresentationDeferred { window_id: id, .. } if *id == window_id
        )));
        assert!(!deferred.iter().any(|e| is_presented(e) || is_no_render(e)));

        // Tick 2 arrives immediately while inactive with no invalidation or
        // `require_presentation`: it must bypass throttling and present without redrawing.
        let wakes_before_retry = platform_window.frame_wake_count();
        request_frame(false);

        assert_eq!(platform_window.draw_count(), draw_calls + 2);
        assert_eq!(platform_window.frame_wake_count(), wakes_before_retry);
        assert_eq!(sample_counts(cx), (draws_before + 1, presents_before + 1));
        let presented = collector.collect_unseen().entries;
        assert_eq!(presented.iter().filter(|e| is_presented(e)).count(), 1);
        assert!(!presented.iter().any(is_no_render));

        // Tick 3 without invalidation stays idle.
        request_frame(false);
        assert_eq!(platform_window.draw_count(), draw_calls + 2);
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_throttled_input_records_no_input_latency(cx: &mut TestAppContext) {
        struct NotifiesOnMouseMove;

        impl Render for NotifiesOnMouseMove {
            fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .on_mouse_move(cx.listener(|_, _, _, cx| cx.notify()))
            }
        }

        let window = cx
            .application_handle()
            .open_window(
                WindowOptions {
                    // Keep the throttle closed without depending on short
                    // wall-clock deadlines.
                    inactive_frame_interval: Some(Duration::from_secs(3600)),
                    ..Default::default()
                },
                |_, cx| cx.new(|_| NotifiesOnMouseMove),
            )
            .expect("open test window");
        let platform_window = cx.platform().expect_window(window.into());
        let unthrottled_frame = RequestFrameOptions {
            require_presentation: true,
            ..Default::default()
        };
        let move_mouse = |x| {
            platform_window.simulate_input(PlatformInput::MouseMove(MouseMoveEvent {
                position: point(px(x), px(10.)),
                pressed_button: None,
                modifiers: Default::default(),
            }));
        };
        // Input latency, dirty-to-present and draw sample counts.
        let samples = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, window, _| {
                    let frames = window.frame_duration_snapshot();
                    (
                        window.input_latency_snapshot().latency_histogram.len(),
                        frames.dirty_to_present_histogram.len(),
                        frames.draw_duration_histogram.len(),
                    )
                })
                .expect("read window profiler")
        };

        platform_window.simulate_active_status_change(false);
        platform_window.simulate_frame_request(unthrottled_frame);
        let (_, dirty_before, draws_before) = samples(cx);

        move_mouse(10.);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(
            samples(cx),
            (0, dirty_before, draws_before),
            "the inactive window's frame should be throttled"
        );
        move_mouse(20.);
        platform_window.simulate_frame_request(unthrottled_frame);
        assert_eq!(samples(cx), (0, dirty_before, draws_before + 1));

        platform_window.simulate_active_status_change(true);
        platform_window.simulate_frame_request(unthrottled_frame);
        move_mouse(30.);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let (input_samples, dirty_samples, _) = samples(cx);
        assert_eq!(input_samples, 1);
        assert!(dirty_samples > dirty_before);
    }

    /// A stale cache is only visible if the snapshot reports GPUI's cached
    /// value separately from what the platform reports now.
    #[gpui::test]
    fn test_debug_state_reports_cached_and_platform_values(cx: &mut TestAppContext) {
        use crate::WindowVisibility;

        let window = cx.add_window(|_, _| EmptyView);
        let window_id = window.window_id().as_u64();
        let window_state = |cx: &mut TestAppContext| {
            let state = cx.update(|cx| cx.debug_state());
            state["windows"]
                .as_array()
                .and_then(|windows| windows.iter().find(|window| window["id"] == window_id))
                .cloned()
                .expect("the open window is listed")
        };

        let state = window_state(cx);
        assert_eq!(state["visibility"]["cached"], "Visible");
        assert_eq!(state["visibility"]["platform"], "Visible");

        cx.platform()
            .expect_window(window.into())
            .simulate_visibility_change(WindowVisibility::Hidden);
        let state = window_state(cx);
        assert_eq!(state["visibility"]["cached"], "Hidden");
        assert_eq!(state["visibility"]["platform"], "Hidden");
    }

    /// Visibility transitions reach observers exactly once each, with the new
    /// state already stored on the window, and never wake the platform for a
    /// frame: the platform requests one itself when it resumes presenting.
    #[gpui::test]
    fn test_window_visibility(cx: &mut TestAppContext) {
        use crate::WindowVisibility;

        let window = cx.add_window(|_, _| EmptyView);
        let observed = Rc::new(RefCell::new(Vec::new()));
        let _subscription = window
            .update(cx, {
                let observed = observed.clone();
                move |_, window, _| {
                    assert_eq!(window.visibility(), WindowVisibility::Visible);
                    assert!(window.is_visible());
                    window.observe_window_visibility(move |visibility, window, _| {
                        assert_eq!(window.visibility(), visibility);
                        observed.borrow_mut().push(visibility);
                    })
                }
            })
            .unwrap();
        let test_window = cx.platform().expect_window(window.into());
        let frame_wake_count = test_window.frame_wake_count();

        test_window.simulate_visibility_change(WindowVisibility::Hidden);
        assert_eq!(*observed.borrow(), [WindowVisibility::Hidden]);
        window
            .update(cx, |_, window, _| assert!(!window.is_visible()))
            .unwrap();

        // Platforms may report the same state again; observers only see changes.
        test_window.simulate_visibility_change(WindowVisibility::Hidden);
        assert_eq!(observed.borrow().len(), 1);

        test_window.simulate_visibility_change(WindowVisibility::Visible);
        assert_eq!(
            *observed.borrow(),
            [WindowVisibility::Hidden, WindowVisibility::Visible]
        );
        window
            .update(cx, |_, window, _| assert!(window.is_visible()))
            .unwrap();
        assert_eq!(test_window.frame_wake_count(), frame_wake_count);
    }

    /// App learns display state from the platform's display notifications,
    /// and a window from the platform's report of which display it is on.
    #[gpui::test]
    fn test_display_tracking(cx: &mut TestAppContext) {
        use crate::{DisplayChanges, DisplayEvent, DisplayId, Subscription};

        let sixty_hertz = Duration::from_secs(1) / 60;
        let one_hundred_twenty_hertz = Duration::from_secs(1) / 120;
        let one_hundred_forty_four_hertz = Duration::from_secs(1) / 144;

        let display_events = Rc::new(RefCell::new(Vec::new()));
        let _display_subscription = cx.update({
            let display_events = display_events.clone();
            move |cx| cx.observe_displays(move |event, _| display_events.borrow_mut().push(event))
        });

        let window = cx.add_window(|window, cx| DisplayTracker {
            refresh_intervals: Vec::new(),
            _subscription: cx.observe_window_display(
                window,
                |tracker: &mut DisplayTracker, window, cx| {
                    tracker.refresh_intervals.push(window.refresh_interval(cx));
                },
            ),
        });
        let window_notifications = Rc::new(RefCell::new(Vec::new()));
        let _window_subscription = window
            .update(cx, {
                let window_notifications = window_notifications.clone();
                move |_, window, cx| {
                    assert_eq!(window.refresh_interval(cx), Some(sixty_hertz));
                    window.observe_window_display(move |window, cx| {
                        window_notifications
                            .borrow_mut()
                            .push((window.display_id, window.refresh_interval(cx)));
                    })
                }
            })
            .unwrap();
        let test_window = cx.platform().expect_window(window.into());

        // The window may hear that it moved before App hears the display was
        // connected. App learns about the display before the window's
        // observers run, and the platform's later notification changes
        // nothing.
        cx.platform()
            .connect_display(DisplayId(2), Some(one_hundred_twenty_hertz));
        test_window.simulate_move_to_display(DisplayId(2));
        assert_eq!(
            window_notifications.take(),
            [(Some(DisplayId(2)), Some(one_hundred_twenty_hertz))]
        );
        assert_eq!(display_events.take(), [DisplayEvent::Added(DisplayId(2))]);
        cx.platform()
            .simulate_display_refresh_interval_change(DisplayId(2), Some(one_hundred_twenty_hertz));
        assert!(window_notifications.borrow().is_empty());

        // Platforms may report a move that isn't one.
        test_window.simulate_move_to_display(DisplayId(2));
        assert!(window_notifications.borrow().is_empty());

        cx.platform().simulate_display_refresh_interval_change(
            DisplayId(2),
            Some(one_hundred_forty_four_hertz),
        );
        assert_eq!(
            window_notifications.take(),
            [(Some(DisplayId(2)), Some(one_hundred_forty_four_hertz))]
        );

        // Changes to a display the window isn't on don't notify it.
        cx.platform()
            .simulate_display_refresh_interval_change(DisplayId(1), Some(one_hundred_twenty_hertz));
        cx.platform().simulate_display_removed(DisplayId(1));
        assert!(window_notifications.borrow().is_empty());

        assert_eq!(
            display_events.take(),
            [
                DisplayEvent::Changed {
                    id: DisplayId(2),
                    changes: DisplayChanges::REFRESH_INTERVAL,
                },
                DisplayEvent::Changed {
                    id: DisplayId(1),
                    changes: DisplayChanges::REFRESH_INTERVAL,
                },
                DisplayEvent::Removed(DisplayId(1)),
            ]
        );
        window
            .update(cx, |tracker, _, _| {
                assert_eq!(
                    tracker.refresh_intervals,
                    [
                        Some(one_hundred_twenty_hertz),
                        Some(one_hundred_forty_four_hertz)
                    ]
                );
            })
            .unwrap();

        struct DisplayTracker {
            refresh_intervals: Vec<Option<Duration>>,
            _subscription: Subscription,
        }

        impl Render for DisplayTracker {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                Empty
            }
        }
    }

    #[gpui::test]
    fn test_window_set_bounds_and_stable_display_uuid(cx: &mut TestAppContext) {
        use crate::{Bounds, DisplayId, WindowBounds, WindowOptions, point, px, size};

        let second_id = DisplayId::new(2);
        let display_uuid = |cx: &mut TestAppContext, id| {
            cx.update(|cx| {
                cx.displays()
                    .into_iter()
                    .find(|display| display.id() == id)
                    .unwrap()
                    .uuid()
                    .unwrap()
            })
        };

        // Removing and re-adding the same simulated display keeps its UUID.
        cx.platform().simulate_display_added(second_id, None);
        let original_uuid = display_uuid(cx, second_id);
        cx.platform().simulate_display_removed(second_id);
        cx.platform().simulate_display_added(second_id, None);
        assert_eq!(original_uuid, display_uuid(cx, second_id));

        let moved_to = Rc::new(RefCell::new(Vec::new()));
        let observed_bounds = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let observed_bounds = observed_bounds.clone();
            move |window, cx| {
                cx.observe_window_bounds(window, move |_, window, _| {
                    observed_bounds
                        .borrow_mut()
                        .push((window.bounds(), window.viewport_size()));
                })
                .detach();
                Empty
            }
        });
        let _display_sub = window
            .update(cx, {
                let moved_to = moved_to.clone();
                move |_, window, _| {
                    window.observe_window_display(move |window, cx| {
                        moved_to
                            .borrow_mut()
                            .push(window.display(cx).map(|display| display.id()));
                    })
                }
            })
            .unwrap();

        let apply_bounds = |cx: &mut TestAppContext, bounds, display_id| {
            window
                .update(cx, |_, window, _| window.set_bounds(bounds, display_id))
                .unwrap();
            cx.run_until_parked();
            window
                .update(cx, |_, window, cx| {
                    (
                        window.bounds(),
                        window.viewport_size(),
                        window.display(cx).map(|display| display.id()),
                    )
                })
                .unwrap()
        };

        // Cross-display move + resize updates bounds, viewport, and display.
        let target = Bounds::new(point(px(120.), px(80.)), size(px(1604.), px(1318.)));
        assert_eq!(
            apply_bounds(cx, target, Some(second_id)),
            (target, target.size, Some(second_id))
        );
        assert_eq!(*moved_to.borrow(), vec![Some(second_id)]);
        assert_eq!(observed_bounds.take(), vec![(target, target.size)]);

        // Same-display resize updates viewport_size and notifies bounds observers.
        let resized = Bounds::new(point(px(120.), px(80.)), size(px(900.), px(700.)));
        assert_eq!(
            apply_bounds(cx, resized, None),
            (resized, resized.size, Some(second_id))
        );
        assert_eq!(observed_bounds.take(), vec![(resized, resized.size)]);

        // Move-only update notifies bounds observers without changing viewport_size.
        let moved = Bounds::new(point(px(240.), px(160.)), resized.size);
        assert_eq!(
            apply_bounds(cx, moved, None),
            (moved, moved.size, Some(second_id))
        );
        assert_eq!(observed_bounds.take(), vec![(moved, moved.size)]);

        // Explicit disconnected display ID is a no-op.
        let missing = Bounds::new(point(px(15.), px(25.)), size(px(500.), px(400.)));
        assert_eq!(
            apply_bounds(cx, missing, Some(DisplayId::new(999))),
            (moved, moved.size, Some(second_id))
        );
        assert!(observed_bounds.borrow().is_empty());

        // Fullscreen windows ignore set_bounds rather than desyncing restore state.
        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.run_until_parked();
        observed_bounds.borrow_mut().clear();
        let ignored = Bounds::new(point(px(10.), px(10.)), size(px(400.), px(300.)));
        assert_eq!(
            apply_bounds(cx, ignored, None),
            (moved, moved.size, Some(second_id))
        );
        assert!(observed_bounds.borrow().is_empty());

        // Opening a window targeting a specific display binds it to that display.
        let second_window = cx
            .application_handle()
            .open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(target)),
                    display_id: Some(second_id),
                    ..Default::default()
                },
                |_, cx| cx.new(|_| Empty),
            )
            .unwrap();
        let opened_display = second_window
            .update(cx, |_, window, cx| window.display(cx).map(|d| d.id()))
            .unwrap();
        assert_eq!(opened_display, Some(second_id));
    }

    #[gpui::test]
    async fn test_window_opened_from_bounds_observer_uses_new_bounds(cx: &mut TestAppContext) {
        use crate::Subscription;

        struct BoundsObserver {
            _subscription: Subscription,
        }

        impl Render for BoundsObserver {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                Empty
            }
        }

        let opened_window = Rc::new(Cell::new(None));
        let window = cx.add_window({
            let opened_window = opened_window.clone();
            move |window, cx| BoundsObserver {
                _subscription: cx.observe_window_bounds(window, move |_, _, cx| {
                    opened_window.set(Some(
                        cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView)),
                    ));
                }),
            }
        });
        window
            .update(cx, |_, window, _| window.activate_window())
            .unwrap();

        let new_size = size(px(400.), px(300.));
        cx.platform()
            .expect_window(window.into())
            .simulate_resize(new_size);

        let opened_window = opened_window
            .take()
            .expect("bounds observer should have requested a window")
            .await
            .expect("requested window should open");
        let opened_size = opened_window
            .update(cx, |_, window, _| window.bounds().size)
            .unwrap();
        assert_eq!(opened_size, new_size);
    }

    #[gpui::test]
    fn test_fully_visible_bounds_preserve_layout_viewport(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let platform_window = cx.platform().expect_window(window.into());
        platform_window.simulate_resize(size(px(400.), px(800.)));
        window
            .update(cx, |_, window, _| {
                assert_eq!(
                    window.visual_viewport_bounds(),
                    Bounds::new(Point::default(), size(px(400.), px(800.)))
                );
                assert_eq!(
                    window.fully_visible_bounds(),
                    window.visual_viewport_bounds()
                );
            })
            .unwrap();

        platform_window.simulate_scheduled_frame();
        let wakes = platform_window.frame_wake_count();
        let visual_bounds = Bounds::new(point(px(10.), px(40.)), size(px(380.), px(460.)));
        platform_window.simulate_visual_viewport_change(visual_bounds);
        assert!(platform_window.frame_wake_count() > wakes);
        platform_window.simulate_scheduled_frame();
        let wakes = platform_window.frame_wake_count();
        let insets = crate::WindowInsets {
            safe_area: crate::Edges {
                top: px(60.),
                right: px(20.),
                bottom: px(30.),
                left: px(-10.),
            },
            ime: crate::Edges {
                bottom: px(350.),
                ..Default::default()
            },
            ..Default::default()
        };
        platform_window.simulate_insets_change(insets.clone());
        assert!(platform_window.frame_wake_count() > wakes);
        window
            .update(cx, |_, window, cx| {
                let focus = cx.focus_handle();
                window.focus(&focus, cx);
                assert_eq!(window.insets(), insets);
                assert_eq!(window.viewport_size(), size(px(400.), px(800.)));
                assert_eq!(window.visual_viewport_bounds(), visual_bounds);
                assert_eq!(
                    window.fully_visible_bounds(),
                    Bounds::new(point(px(10.), px(60.)), size(px(370.), px(390.)))
                );
                window.request_virtual_keyboard();
                window.dismiss_virtual_keyboard();
                assert!(focus.is_focused(window));
                assert_eq!(window.viewport_size(), size(px(400.), px(800.)));
            })
            .unwrap();
        assert_eq!(platform_window.virtual_keyboard_requests(), 1);
        assert_eq!(platform_window.virtual_keyboard_dismissals(), 1);

        platform_window.simulate_insets_change(crate::WindowInsets {
            safe_area: crate::Edges {
                top: px(900.),
                left: px(500.),
                ..Default::default()
            },
            ..Default::default()
        });
        window
            .update(cx, |_, window, _| {
                assert_eq!(
                    window.fully_visible_bounds().size,
                    size(Pixels::ZERO, Pixels::ZERO)
                );
            })
            .unwrap();

        // Some backends update geometry snapshots without delivering inset callbacks.
        use crate::PlatformWindow as _;
        platform_window.on_insets_changed(Box::new(|_| {}));
        platform_window.simulate_insets_change(crate::WindowInsets::default());
        window
            .update(cx, |_, window, _| {
                assert_eq!(window.insets(), crate::WindowInsets::default());
            })
            .unwrap();
    }

    #[test]
    fn frame_throttle_tracks_display_refreshes() {
        let start = super::Instant::now();
        for (elapsed, interval) in [
            (Duration::from_micros(16_666), Duration::from_micros(16_667)),
            (Duration::from_micros(33_332), Duration::from_micros(33_333)),
        ] {
            let mut pacer = super::FramePacer::default();
            assert!(!pacer.should_defer(start, Some(interval)));
            assert!(pacer.should_defer(start + elapsed / 2, Some(interval)));
            assert!(!pacer.should_defer(start + elapsed, Some(interval)));
        }
    }

    #[test]
    fn frame_throttle_preserves_cadence_without_catching_up_after_stalls() {
        let start = super::Instant::now();
        let interval = Duration::from_micros(33_333);
        let mut pacer = super::FramePacer::default();
        assert!(!pacer.should_defer(start, Some(interval)));
        let delayed_frame = start + interval + Duration::from_millis(5);
        assert!(!pacer.should_defer(delayed_frame, Some(interval)));
        assert!(pacer.should_defer(start + interval + interval / 2, Some(interval)));
        assert!(!pacer.should_defer(start + interval * 2, Some(interval)));

        // Even a stall just short of another full interval must not cause a burst.
        let after_stall = start + interval * 4 - Duration::from_millis(1);
        assert!(!pacer.should_defer(after_stall, Some(interval)));
        assert!(pacer.should_defer(after_stall + interval / 2, Some(interval)));
        assert!(!pacer.should_defer(after_stall + interval, Some(interval)));
        // Mandatory presentation bypasses the limit and establishes a fresh cadence.
        let mandatory_frame = after_stall + interval + Duration::from_millis(2);
        assert!(!pacer.should_defer(mandatory_frame, None));
        assert!(pacer.should_defer(mandatory_frame + interval / 2, Some(interval)));
    }

    #[test]
    fn power_modes_preserve_frame_limits() {
        let options = WindowOptions::default();
        for (power_mode, active_interval, thermal_interval) in [
            (
                crate::PowerMode::LowPower,
                Some(Duration::from_micros(33_333)),
                Duration::from_micros(33_333),
            ),
            (
                crate::PowerMode::Unknown,
                None,
                Duration::from_micros(16_667),
            ),
            (
                crate::PowerMode::Balanced,
                None,
                Duration::from_micros(16_667),
            ),
            (
                crate::PowerMode::HighPower,
                None,
                Duration::from_micros(16_667),
            ),
        ] {
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    false,
                    options.inactive_frame_interval,
                    options.low_power_frame_interval,
                    options.thermal_frame_interval,
                    ThermalState::Nominal,
                    power_mode,
                ),
                active_interval,
            );
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    false,
                    options.inactive_frame_interval,
                    options.low_power_frame_interval,
                    options.thermal_frame_interval,
                    ThermalState::Serious,
                    power_mode,
                ),
                Some(thermal_interval),
            );
        }
    }

    #[test]
    fn frame_limits_combine_enabled_intervals() {
        let short = Some(Duration::from_millis(10));
        let long = Some(Duration::from_millis(100));
        for (inactive, low_power, thermal, expected) in [
            (long, short, short, long),
            (short, long, short, long),
            (short, short, long, long),
            (long, None, None, long),
            (None, long, None, long),
            (None, None, long, long),
            (None, None, None, None),
        ] {
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    true,
                    inactive,
                    low_power,
                    thermal,
                    ThermalState::Critical,
                    crate::PowerMode::LowPower,
                ),
                expected,
            );
        }
        assert_eq!(
            super::minimum_frame_interval(
                false,
                true,
                long,
                long,
                long,
                ThermalState::Critical,
                crate::PowerMode::LowPower,
            ),
            None,
        );
    }

    #[test]
    fn glyph_cache_reuses_tiles_until_cleared() {
        use crate::{
            AtlasKey, AtlasTextureId, AtlasTile, DevicePixels, FontId, GlyphId, HeadlessAtlas,
            PlatformAtlas, RenderGlyphParams, Result, Size, TextSystem, WindowTextSystem,
            text_system::font_resolution_tests::CountingTextSystem,
        };
        use std::{
            borrow::Cow,
            cell::Cell,
            sync::{Arc, atomic::Ordering},
        };

        struct CountingAtlas {
            inner: HeadlessAtlas,
            lookup_calls: Cell<usize>,
        }

        impl CountingAtlas {
            fn clear(&self) {
                self.inner.remove_where(&mut |_| true);
            }
        }

        impl PlatformAtlas for CountingAtlas {
            fn get_or_insert_with<'a>(
                &self,
                key: AtlasKey,
                build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
            ) -> Result<Option<AtlasTile>> {
                self.lookup_calls.set(self.lookup_calls.get() + 1);
                self.inner.get_or_insert_with(key, build)
            }

            fn remove(&self, key: &AtlasKey) {
                self.inner.remove(key);
            }

            fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
                self.inner.remove_where(predicate);
            }

            fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
                self.inner.texture_bytes(texture_id)
            }

            fn take_glyphs_invalidated(&self) -> bool {
                self.inner.take_glyphs_invalidated()
            }
        }

        let platform = Arc::new(CountingTextSystem::new(1));
        let text_system = WindowTextSystem::new(Arc::new(TextSystem::new(platform.clone())));
        let atlas = CountingAtlas {
            inner: HeadlessAtlas::default(),
            lookup_calls: Cell::new(0),
        };
        let mut cache = super::WindowGlyphCache::new();

        let visible_glyph = RenderGlyphParams {
            font_id: FontId(1),
            glyph_id: GlyphId(42),
            font_size: px(14.),
            subpixel_variant: Point::default(),
            scale_factor: 2.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
            hinted: true,
        };
        let empty_glyph = RenderGlyphParams {
            glyph_id: GlyphId(0),
            ..visible_glyph
        };

        let mask = Bounds::new(Point::default(), size(ScaledPixels(20.), ScaledPixels(20.)));
        let resolve = |cache: &mut super::WindowGlyphCache, params, origin| {
            cache
                .resolve_glyph(params, origin, mask, &text_system, &atlas)
                .unwrap()
        };
        let outside = point(ScaledPixels(20.), ScaledPixels(0.));
        assert!(resolve(&mut cache, visible_glyph.clone(), outside).is_none());
        assert_eq!(atlas.lookup_calls.get(), 0);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 0);
        let origin = Point::default();
        let (bounds, tile) = resolve(&mut cache, visible_glyph.clone(), origin).unwrap();
        assert!(resolve(&mut cache, visible_glyph.clone(), outside).is_none());
        for _ in 0..4 {
            assert_eq!(
                resolve(&mut cache, visible_glyph.clone(), origin),
                Some((bounds, tile))
            );
        }
        assert_eq!(platform.raster_bounds_calls.load(Ordering::SeqCst), 1);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 1);
        assert_eq!(atlas.lookup_calls.get(), 1);
        assert!(!atlas.take_glyphs_invalidated());

        for _ in 0..3 {
            assert!(resolve(&mut cache, empty_glyph.clone(), origin).is_none());
        }
        assert_eq!(platform.raster_bounds_calls.load(Ordering::SeqCst), 2);
        assert_eq!(atlas.lookup_calls.get(), 1);

        atlas.clear();
        assert!(atlas.take_glyphs_invalidated());
        assert!(!atlas.take_glyphs_invalidated());
        cache.clear();
        let (rechecked_bounds, _) = resolve(&mut cache, visible_glyph.clone(), origin).unwrap();
        assert_eq!(rechecked_bounds, bounds);
        assert_eq!(platform.raster_bounds_calls.load(Ordering::SeqCst), 2);
        assert_eq!(platform.rasterize_calls.load(Ordering::SeqCst), 2);
        assert_eq!(atlas.lookup_calls.get(), 2);

        for glyph_index in 1..=(super::MAX_GLYPH_CACHE_ENTRIES as u32 + 16) {
            let params = RenderGlyphParams {
                glyph_id: GlyphId(glyph_index),
                ..visible_glyph
            };
            resolve(&mut cache, params, origin);
        }
        assert!(cache.entries.len() <= super::MAX_GLYPH_CACHE_ENTRIES);
    }

    struct EmptyView;

    impl Render for EmptyView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            div()
        }
    }

    struct OpensWindowOnPaint {
        opened: Rc<Cell<bool>>,
    }

    impl Render for OpensWindowOnPaint {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let opened = self.opened.clone();
            div()
                .size_full()
                .child(canvas(
                    |_, _, _| {},
                    move |_, _, _window, cx| {
                        if !opened.replace(true) {
                            cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView))
                                .detach_and_log_err(cx);
                        }
                    },
                ))
                .child(div().child("after"))
        }
    }

    #[test]
    fn test_window_requested_during_draw() {
        let mut cx = TestAppContext::single();

        let opened = Rc::new(Cell::new(false));
        // add_window draws once, which requests the second window mid-draw.
        let window = cx.add_window({
            let opened = opened.clone();
            move |_, _| OpensWindowOnPaint { opened }
        });

        assert!(opened.get());
        assert_eq!(cx.windows().len(), 1);
        cx.run_until_parked();
        assert_eq!(cx.windows().len(), 2);

        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
    }

    #[gpui::test]
    fn nested_window_draw_defers_arena_clear(cx: &mut TestAppContext) {
        let inner = cx.add_window(|_, _| EmptyView);
        let painted = Rc::new(Cell::new(false));
        cx.add_empty_window()
            .draw(Point::default(), size(px(10.), px(10.)), |_, _| {
                let marker = super::with_element_arena(|arena| arena.alloc(|| painted.clone()));
                canvas(
                    |_, _, _| {},
                    move |_, _, _, cx| {
                        cx.update_window(inner.into(), |_, window, cx| window.draw(cx).clear(cx))
                            .expect("draw inner window");
                        marker.set(true);
                    },
                )
            });
        assert!(painted.get());
        assert_eq!(Rc::strong_count(&painted), 1);
    }

    #[gpui::test]
    async fn test_open_window_cascades_after_active_window_update(cx: &mut TestAppContext) {
        let first = cx.open_window(size(px(300.), px(300.)), |_, _| EmptyView);
        first
            .update(cx, |_, window, _| window.activate_window())
            .expect("first window exists");
        let first_bounds = first
            .update(cx, |_, window, _| window.window_bounds())
            .expect("first window exists");
        let task = first
            .update(cx, |_, _, cx| {
                assert_eq!(cx.active_window(), Some(first.into()));
                let task = cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView));
                assert_eq!(cx.windows().len(), 1);
                task
            })
            .expect("first window exists");
        let second = task.await.expect("second window opens");
        assert_eq!(cx.windows().len(), 2);
        let second_bounds = second
            .update(cx, |_, window, _| window.window_bounds())
            .expect("second window exists");

        assert!(matches!(second_bounds, WindowBounds::Windowed(_)));
        assert_eq!(
            second_bounds.get_bounds().size,
            first_bounds.get_bounds().size
        );
        assert_eq!(
            second_bounds.get_bounds().origin,
            first_bounds.get_bounds().origin + point(px(25.), px(25.))
        );
    }

    #[gpui::test]
    fn test_dropped_open_window_task_does_not_create_window(cx: &mut TestAppContext) {
        let task =
            cx.update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView)));
        drop(task);
        cx.run_until_parked();
        assert!(cx.windows().is_empty());
    }

    #[gpui::test]
    fn test_dropping_completed_open_window_task_keeps_window(cx: &mut TestAppContext) {
        let task =
            cx.update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView)));
        cx.run_until_parked();
        assert_eq!(cx.windows().len(), 1);
        drop(task);
        assert_eq!(cx.windows().len(), 1);
    }

    #[gpui::test]
    async fn test_async_app_open_window(cx: &mut TestAppContext) {
        let async_app = cx.update(|cx| cx.to_async());
        let task = async_app.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView));
        drop(async_app);
        assert!(cx.windows().is_empty());
        let window = task.await.expect("window opens without retaining AsyncApp");
        assert_eq!(cx.windows(), vec![window.into()]);
    }

    #[test]
    fn test_scale_factor_change_preserves_bounds_and_survives_resize() {
        let mut cx = TestAppContext::single();
        let window = cx.add_window(|_, _| EmptyView);
        let handle: AnyWindowHandle = window.into();
        let window_state = |cx: &mut TestAppContext| {
            cx.update_window(handle, |_, window, _| {
                (
                    window.scale_factor(),
                    window.bounds(),
                    window.viewport_size(),
                )
            })
            .unwrap()
        };

        let (scale_factor, mut expected_bounds, _) = window_state(&mut cx);
        assert_eq!(scale_factor, 2.0);

        let platform_window = cx.platform().expect_window(handle);
        for (scale_factor, resized_size) in [
            (1.0, size(px(800.), px(600.))),
            (1.25, size(px(640.), px(480.))),
            (2.0, size(px(1024.), px(768.))),
        ] {
            platform_window.simulate_scale_factor_change(scale_factor);
            assert_eq!(
                window_state(&mut cx),
                (scale_factor, expected_bounds, expected_bounds.size)
            );

            platform_window.simulate_resize(resized_size);
            expected_bounds.size = resized_size;
            assert_eq!(
                window_state(&mut cx),
                (scale_factor, expected_bounds, resized_size)
            );
        }
    }

    #[gpui::test]
    fn test_fullscreen_toggle_reports_current_bounds(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let handle = AnyWindowHandle::from(window);
        let notifications = Rc::new(Cell::new(0));
        window
            .update(cx, {
                let notifications = notifications.clone();
                |_, window, cx| {
                    cx.observe_window_bounds(window, move |_, _, _| {
                        notifications.set(notifications.get() + 1)
                    })
                    .detach();
                }
            })
            .unwrap();
        let window_state = |cx: &mut TestAppContext| {
            cx.update_window(handle, |_, window, _| {
                (
                    window.is_fullscreen(),
                    window.bounds().size,
                    window.viewport_size(),
                )
            })
            .unwrap()
        };
        let initial_size = window_state(cx).1;

        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.run_until_parked();
        assert_eq!(window_state(cx), (true, initial_size, initial_size));
        assert_eq!(notifications.get(), 1);

        let resized_size = size(px(800.), px(600.));
        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.platform()
            .expect_window(handle)
            .simulate_resize(resized_size);
        cx.run_until_parked();
        assert_eq!(window_state(cx), (false, resized_size, resized_size));
    }

    /// Platforms that stop requesting frames for idle windows (currently web)
    /// rely on the frame waker firing whenever frame demand arises; a demand
    /// source that skips the waker shows up there as a window that silently
    /// stops repainting until unrelated activity wakes it.
    #[gpui::test]
    fn test_frame_waker_fires_on_frame_demand(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.platform().expect_window(window.into());
        // This test exercises idle wakeups, not the inactive-window frame limit.
        test_window.simulate_active_status_change(true);

        // Windows start dirty, and that can predate waker installation;
        // installing the waker must deliver the pending wake or the first
        // frame would never be requested.
        assert!(
            test_window.frame_wake_count() >= 1,
            "opening a window must wake the frame source for the initial frame"
        );

        // Serve outstanding demand (present the frame drawn by `add_window`).
        test_window.simulate_frame_request(RequestFrameOptions::default());

        // An idle window must not wake on clean frames or plain updates, or
        // the frame source could never stop.
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        window.update(cx, |_, _, _| {}).unwrap();
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "clean frames and non-notifying updates must not wake the frame source"
        );

        // Notifying a view in an idle window is the core demand signal.
        window.update(cx, |_, _, cx| cx.notify()).unwrap();
        assert!(
            test_window.frame_wake_count() > baseline,
            "notifying a view in an idle window must wake the frame source"
        );

        // Serving that demand returns to idle without further wakes.
        test_window.simulate_frame_request(RequestFrameOptions::default());
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "serving demand must return the window to idle"
        );

        // Next-frame callbacks create demand without dirtying the window.
        window
            .update(cx, |_, window, _| window.on_next_frame(|_, _| {}))
            .unwrap();
        assert!(
            test_window.frame_wake_count() > baseline,
            "scheduling a next-frame callback in an idle window must wake the frame source"
        );
    }

    #[gpui::test]
    async fn scheduled_frames_redraw_inactive_app_windows_without_advancing_time(
        cx: &mut TestAppContext,
    ) {
        let window = cx
            .update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView)))
            .await
            .unwrap();
        let platform_window = cx.platform().expect_window(window.into());
        cx.run_frame();
        let start = cx.executor().now();
        let draws = platform_window.draw_count();
        window
            .update(cx, |_, window, _| {
                window.on_next_frame(|window, _| window.refresh());
            })
            .unwrap();
        cx.run_frame();
        assert_eq!(platform_window.draw_count(), draws + 1);
        assert_eq!(cx.executor().now(), start);
        cx.run_frame();
        assert_eq!(platform_window.draw_count(), draws + 1);
    }

    /// Throttling must re-arm the frame source so pending callbacks can run
    /// once the scheduler clock reaches the next frame deadline.
    #[gpui::test]
    fn test_pending_next_frame_callbacks_are_not_stranded(cx: &mut TestAppContext) {
        let interval = Duration::from_secs(60);
        let window = cx
            .application_handle()
            .open_window(
                WindowOptions {
                    inactive_frame_interval: Some(interval),
                    ..Default::default()
                },
                |_, cx| cx.new(|_| EmptyView),
            )
            .unwrap();
        let test_window = cx.platform().expect_window(window.into());
        test_window.simulate_frame_request(Default::default());

        let callback_ran = Rc::new(Cell::new(false));
        window
            .update(cx, {
                let callback_ran = callback_ran.clone();
                move |_, window, _| {
                    window.on_next_frame(move |_, _| callback_ran.set(true));
                }
            })
            .unwrap();

        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(Default::default());
        assert!(!callback_ran.get());
        assert!(test_window.frame_wake_count() > baseline);
        cx.executor().advance_clock(interval);
        test_window.simulate_frame_request(Default::default());
        assert!(callback_ran.get());
    }

    #[gpui::test]
    fn test_window_reports_no_raw_handle_instead_of_panicking(cx: &mut TestAppContext) {
        use raw_window_handle::{HandleError, HasDisplayHandle as _, HasWindowHandle as _};

        let window = cx.add_window(|_, _| EmptyView);
        window
            .update(cx, |_, window, _| {
                assert!(matches!(
                    window.window_handle(),
                    Err(HandleError::NotSupported)
                ));
                assert!(matches!(
                    window.display_handle(),
                    Err(HandleError::NotSupported)
                ));
            })
            .unwrap();
    }

    #[gpui::test]
    fn test_appearance_change_runs_after_app_update(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let observed_appearance = Rc::new(Cell::new(None));
        let _subscription = window
            .update(cx, {
                let observed_appearance = observed_appearance.clone();
                move |_, window, _| {
                    window.observe_window_appearance(move |window, _| {
                        observed_appearance.set(Some(window.appearance()));
                    })
                }
            })
            .unwrap();
        let test_window = cx.platform().expect_window(window.into());

        cx.update(|_| {
            test_window.simulate_appearance_change(WindowAppearance::Dark);
            assert_eq!(observed_appearance.get(), None);
        });
        cx.run_until_parked();

        assert_eq!(observed_appearance.get(), Some(WindowAppearance::Dark));
    }

    #[gpui::test]
    fn queued_frame_callback_wakes_a_parked_render_loop(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.platform().expect_window(window.into());

        assert!(test_window.simulate_scheduled_frame());
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());

        cx.update_window(window.into(), |_, window, _| {
            window.active.set(true);
            window.on_next_frame(|_, _| {});
        })
        .unwrap();
        assert!(
            test_window.frame_scheduled(),
            "queuing work on a parked window must wake the render loop"
        );

        assert!(test_window.simulate_scheduled_frame());
        assert!(
            test_window.frame_scheduled(),
            "presenting the frame must await one compositor callback"
        );
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());
    }

    #[gpui::test]
    fn pending_presentation_wakes_a_parked_render_loop(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.platform().expect_window(window.into());

        assert!(test_window.simulate_scheduled_frame());
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());

        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();

        assert!(
            test_window.frame_scheduled(),
            "a rendered scene awaiting presentation must wake the render loop"
        );
    }

    #[gpui::test]
    fn callback_queued_during_a_frame_requests_a_follow_up(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.platform().expect_window(window.into());

        let callback_ran = Rc::new(Cell::new(false));
        cx.update_window(window.into(), |_, window, _| {
            let callback_ran = callback_ran.clone();
            window.on_next_frame(move |window, _| {
                window.on_next_frame(move |_, _| callback_ran.set(true));
            });
        })
        .unwrap();

        cx.run_frame();
        assert!(!callback_ran.get());
        assert!(
            test_window.frame_scheduled(),
            "a callback queued mid-frame must schedule a follow-up before the loop parks"
        );

        cx.run_frame();
        assert!(callback_ran.get());
    }

    struct RootView {
        explicit_size: bool,
        child_bounds: Rc<Cell<Bounds<Pixels>>>,
    }

    impl Render for RootView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let child_bounds = self.child_bounds.clone();
            let root = div().flex().flex_col().child(
                canvas(
                    move |bounds, _, _| child_bounds.set(bounds),
                    |_, _, _, _| {},
                )
                .size_full(),
            );
            if self.explicit_size {
                root.w(px(300.)).h(px(200.))
            } else {
                root
            }
        }
    }

    #[test]
    fn auto_sized_window_root_fills_the_window() {
        let mut cx = TestAppContext::single();
        let child_bounds = Rc::new(Cell::new(Bounds::default()));
        let window = cx.add_window({
            let child_bounds = child_bounds.clone();
            move |_, _| RootView {
                explicit_size: false,
                child_bounds,
            }
        });

        let viewport_size = cx
            .update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                window.viewport_size()
            })
            .unwrap();

        assert_eq!(child_bounds.get().size, viewport_size);
    }

    #[test]
    fn explicitly_sized_window_root_keeps_its_size() {
        let mut cx = TestAppContext::single();
        let child_bounds = Rc::new(Cell::new(Bounds::default()));
        let window = cx.add_window({
            let child_bounds = child_bounds.clone();
            move |_, _| RootView {
                explicit_size: true,
                child_bounds,
            }
        });

        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();

        assert_eq!(child_bounds.get().size, size(px(300.), px(200.)));
    }

    #[gpui::test]
    fn a11y_root_node_covers_the_window(cx: &mut TestAppContext) {
        let (_, mut cx) = cx.add_window_view(|_, _| crate::EmptyView);
        cx.simulate_accessibility_activation();

        for window_size in [size(px(400.), px(300.)), size(px(250.), px(500.))] {
            cx.simulate_resize(window_size);
            cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                let update = window.last_a11y_tree_update().unwrap();
                let (_, root) = update
                    .nodes
                    .iter()
                    .find(|(id, _)| *id == super::a11y::ROOT_NODE_ID)
                    .unwrap();
                let scale_factor = window.scale_factor();
                assert_eq!(
                    root.bounds(),
                    Some(accesskit::Rect {
                        x0: 0.,
                        y0: 0.,
                        x1: f64::from(window_size.width.0 * scale_factor),
                        y1: f64::from(window_size.height.0 * scale_factor),
                    })
                );
            });
        }
    }

    struct FileDragView {
        path: PathBuf,
        observed_drag_moves: Rc<RefCell<Vec<Point<Pixels>>>>,
        observed_drops: Rc<RefCell<Vec<PathBuf>>>,
    }

    struct FileDropExitView(Rc<Cell<usize>>);

    impl Render for FileDropExitView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().on_file_drop_exit({
                let observed_file_drop_exit = self.0.clone();
                move |_, _, _| observed_file_drop_exit.set(observed_file_drop_exit.get() + 1)
            })
        }
    }

    impl Render for FileDragView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .id("file-drag")
                .size_full()
                .on_drag(self.path.clone(), |_, _, _, cx| {
                    assert!(!cx.has_active_drag());
                    cx.new(|_| Empty)
                })
                .external_drag_payload(|path: &PathBuf, _, cx| {
                    assert!(cx.has_active_drag());
                    Some(ExternalDragPayload::Files(FileDragPaths::new([(
                        path.clone(),
                        true,
                    )])))
                })
                .on_drag_move({
                    let observed_drag_moves = self.observed_drag_moves.clone();
                    move |event: &DragMoveEvent<PathBuf>, _, cx| {
                        assert_eq!(event.dragged_item().downcast_ref(), Some(event.drag(cx)));
                        observed_drag_moves.borrow_mut().push(event.event.position);
                    }
                })
                .can_drop(|_, _, cx| {
                    assert!(!cx.has_active_drag());
                    true
                })
                .on_drop({
                    let observed_drops = self.observed_drops.clone();
                    move |path: &PathBuf, _, cx| {
                        assert!(!cx.has_active_drag());
                        observed_drops.borrow_mut().push(path.clone());
                    }
                })
        }
    }

    struct Drag {
        window: AnyWindowHandle,
        observed_drag_moves: Rc<RefCell<Vec<Point<Pixels>>>>,
        observed_drops: Rc<RefCell<Vec<PathBuf>>>,
    }

    fn start_drag(cx: &mut TestAppContext, path: PathBuf, platform_result: bool) -> Drag {
        let observed_drag_moves = Rc::new(RefCell::new(Vec::new()));
        let observed_drops = Rc::new(RefCell::new(Vec::new()));
        let window: AnyWindowHandle = cx
            .add_window({
                let observed_drag_moves = observed_drag_moves.clone();
                let observed_drops = observed_drops.clone();
                move |_, _| FileDragView {
                    path,
                    observed_drag_moves,
                    observed_drops,
                }
            })
            .into();
        cx.platform()
            .expect_window(window)
            .set_start_external_drag_result(platform_result);

        let update_result = cx.update_window(window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                MouseDownEvent {
                    position: point(px(10.), px(10.)),
                    button: MouseButton::Left,
                    modifiers: Default::default(),
                    click_count: 1,
                    first_mouse: false,
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(
                MouseMoveEvent {
                    position: point(px(20.), px(20.)),
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to start drag: {update_result:?}"
        );

        assert!(
            cx.platform()
                .expect_window(window)
                .external_drag_files()
                .is_empty()
        );
        Drag {
            window,
            observed_drag_moves,
            observed_drops,
        }
    }

    #[gpui::test]
    fn file_drag_hands_the_platform_absolute_paths(cx: &mut TestAppContext) {
        let current_dir = std::env::current_dir().unwrap();
        for (path, expected) in [
            (
                PathBuf::from("relative-drag"),
                vec![(current_dir.join("relative-drag"), true)],
            ),
            (PathBuf::new(), Vec::new()),
        ] {
            let drag = start_drag(cx, path, true);
            let update_result = cx.update_window(drag.window, |_, window, cx| {
                window.dispatch_event(
                    MouseMoveEvent {
                        position: point(px(-1.), px(20.)),
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Default::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
            });
            assert!(
                update_result.is_ok(),
                "failed to promote drag: {update_result:?}"
            );
            assert_eq!(
                cx.platform()
                    .expect_window(drag.window)
                    .external_drag_files(),
                expected
            );
        }
    }

    #[gpui::test]
    fn file_drag_is_promoted_once_and_restored_in_source_window(cx: &mut TestAppContext) {
        let successful_path = std::env::temp_dir().join("successful-drag");
        let successful = start_drag(cx, successful_path.clone(), true);
        let outside_position = point(px(-1.), px(20.));
        let update_result = cx.update_window(successful.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: outside_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(!cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to promote drag: {update_result:?}"
        );
        assert_eq!(
            cx.platform()
                .expect_window(successful.window)
                .external_drag_files(),
            [(successful_path.clone(), true)]
        );
        // Views must still see the move that leaves the window, otherwise they never learn to tear
        // down the drag state they built up while the pointer was inside.
        assert_eq!(
            successful.observed_drag_moves.borrow().last(),
            Some(&outside_position)
        );

        let first_destination_exit_count = Rc::new(Cell::new(0));
        let first_destination: AnyWindowHandle = cx
            .add_window({
                let first_destination_exit_count = first_destination_exit_count.clone();
                move |_, _| FileDropExitView(first_destination_exit_count)
            })
            .into();
        let second_destination_exit_count = Rc::new(Cell::new(0));
        let second_destination: AnyWindowHandle = cx
            .add_window({
                let second_destination_exit_count = second_destination_exit_count.clone();
                move |_, _| FileDropExitView(second_destination_exit_count)
            })
            .into();
        let reentry_position = point(px(30.), px(30.));
        let external_paths = || ExternalPaths([successful_path.clone()].into_iter().collect());
        let update_result = cx.update_window(first_destination, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<ExternalPaths>())
            );
            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 0);
        });
        assert!(
            update_result.is_ok(),
            "failed to handle drag in first destination window: {update_result:?}"
        );

        let update_result = cx.update_window(second_destination, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                PlatformInput::KeyDown(KeyDownEvent {
                    keystroke: Keystroke::parse("down").expect("valid keystroke"),
                    is_held: false,
                    prefer_character_input: false,
                }),
                cx,
            );
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<ExternalPaths>())
            );
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 0);

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 1);
        });
        assert!(
            update_result.is_ok(),
            "failed to handle drag in second destination window: {update_result:?}"
        );

        let update_result = cx.update_window(successful.window, |_, window, cx| {
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<PathBuf>())
            );
            assert_eq!(
                successful.observed_drag_moves.borrow().last(),
                Some(&reentry_position)
            );

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<PathBuf>())
            );

            window.dispatch_event(
                FileDropEvent::Submit {
                    position: reentry_position,
                }
                .to_platform_input(),
                cx,
            );
            assert_eq!(
                successful.observed_drops.borrow().as_slice(),
                std::slice::from_ref(&successful_path)
            );
            assert!(!cx.has_active_drag());

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(!cx.has_active_drag());
            window.dispatch_event(FileDropEvent::Ended.to_platform_input(), cx);
            assert!(!cx.has_active_drag());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<ExternalPaths>())
            );
            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
        });
        assert!(
            update_result.is_ok(),
            "failed to restore drag in source window: {update_result:?}"
        );

        let cancelled_path = PathBuf::from("/tmp/cancelled-drag");
        let cancelled = start_drag(cx, cancelled_path.clone(), true);
        let update_result = cx.update_window(cancelled.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: outside_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(!cx.has_active_drag());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: ExternalPaths([cancelled_path].into_iter().collect()),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag_value()
                    .is_some_and(|value| value.is::<PathBuf>())
            );
            assert!(cx.stop_active_drag(window));
            assert!(!cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to cancel restored drag: {update_result:?}"
        );
        assert!(!cx.update(|cx| cx.end_platform_drag(cancelled.window.window_id())));

        let removed_path = PathBuf::from("/tmp/removed-window-drag");
        let removed = start_drag(cx, removed_path, true);
        let removed_window_id = removed.window.window_id();
        let update_result = cx.update_window(removed.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: outside_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(!cx.has_active_drag());
            window.remove_window();
        });
        assert!(
            update_result.is_ok(),
            "failed to remove drag source window: {update_result:?}"
        );
        assert!(!cx.update(|cx| cx.end_platform_drag(removed_window_id)));

        let failed_path = std::env::temp_dir().join("failed-drag");
        let failed = start_drag(cx, failed_path.clone(), false);
        let update_result = cx.update_window(failed.window, |_, window, cx| {
            for x_position in [-1., -2.] {
                window.dispatch_event(
                    MouseMoveEvent {
                        position: point(px(x_position), px(20.)),
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Default::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
            }
            assert!(cx.has_active_drag());
        });
        assert!(
            update_result.is_ok(),
            "failed to retain drag after platform failure: {update_result:?}"
        );
        assert_eq!(
            cx.platform()
                .expect_window(failed.window)
                .external_drag_files(),
            [(failed_path, true)]
        );
    }

    #[gpui::test]
    fn test_external_file_drop_after_key_down(cx: &mut TestAppContext) {
        struct FileDropView(Rc<RefCell<Vec<PathBuf>>>);

        impl Render for FileDropView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().on_drop({
                    let observed_drops = self.0.clone();
                    move |paths: &ExternalPaths, _, _| {
                        observed_drops
                            .borrow_mut()
                            .extend(paths.paths().iter().cloned())
                    }
                })
            }
        }

        let observed_drops = Rc::new(RefCell::new(Vec::new()));
        let window: AnyWindowHandle = cx
            .add_window({
                let observed_drops = observed_drops.clone();
                move |_, _| FileDropView(observed_drops)
            })
            .into();
        let dropped_path = PathBuf::from("/tmp/dropped-after-key-down");
        let position = point(px(30.), px(30.));

        let update_result = cx.update_window(window, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                PlatformInput::KeyDown(KeyDownEvent {
                    keystroke: Keystroke::parse("down").expect("valid keystroke"),
                    is_held: false,
                    prefer_character_input: false,
                }),
                cx,
            );
            assert!(window.last_input_was_keyboard());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position,
                    paths: ExternalPaths([dropped_path.clone()].into_iter().collect()),
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(FileDropEvent::Pending { position }.to_platform_input(), cx);
            window.dispatch_event(FileDropEvent::Submit { position }.to_platform_input(), cx);
        });
        assert!(
            update_result.is_ok(),
            "failed to drop files: {update_result:?}"
        );
        assert_eq!(observed_drops.borrow().as_slice(), [dropped_path]);
    }

    struct FocusForwarder {
        a: FocusHandle,
        b: FocusHandle,
    }

    impl Render for FocusForwarder {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .child(div().w(px(50.)).h(px(50.)).track_focus(&self.a))
                .child(div().w(px(50.)).h(px(50.)).track_focus(&self.b))
        }
    }

    /// When a focus listener moves focus again (e.g. a dock forwarding focus to its
    /// active panel), the resulting focus events must be dispatched without waiting
    /// for an unrelated redraw of the window.
    #[gpui::test]
    fn test_focus_moved_by_focus_listener_is_dispatched(cx: &mut TestAppContext) {
        let b_focus_count = Rc::new(Cell::new(0));
        let window = cx.add_window({
            let b_focus_count = b_focus_count.clone();
            move |window, cx| {
                let a = cx.focus_handle();
                let b = cx.focus_handle();
                cx.on_focus(&a, window, |this: &mut FocusForwarder, window, cx| {
                    let b = this.b.clone();
                    window.focus(&b, cx);
                })
                .detach();
                cx.on_focus(&b, window, move |_, _, _| {
                    b_focus_count.set(b_focus_count.get() + 1);
                })
                .detach();
                FocusForwarder { a, b }
            }
        });

        window
            .update(cx, |_, window, _| window.activate_window())
            .unwrap();
        cx.executor().run_until_parked();

        window
            .update(cx, |this, window, cx| {
                let a = this.a.clone();
                window.focus(&a, cx);
            })
            .unwrap();
        cx.run_frame();

        window
            .update(cx, |this, window, _| {
                assert!(this.b.is_focused(window));
            })
            .unwrap();
        cx.run_frame();
        assert_eq!(b_focus_count.get(), 1);
    }

    #[gpui::test]
    fn claimed_touch_drag_receives_movement_and_release(cx: &mut TestAppContext) {
        let events = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let events = events.clone();
            move |_, _| TouchDragListener { events }
        });
        let touch = TouchId(1);

        dispatch_touch(window, cx, touch, TouchPhase::Started, 10.);
        dispatch_touch(window, cx, touch, TouchPhase::Moved, 30.);
        dispatch_touch(window, cx, touch, TouchPhase::Ended, 40.);

        assert_eq!(
            events.borrow().as_slice(),
            [
                (TouchPhase::Started, px(10.)),
                (TouchPhase::Moved, px(30.)),
                (TouchPhase::Ended, px(40.)),
            ]
        );
    }

    #[gpui::test]
    fn back_gesture_is_claimed_by_the_innermost_listener(cx: &mut TestAppContext) {
        let claims = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let claims = claims.clone();
            move |_, _| BackListeners { claims }
        });
        let dispatch_back = |cx: &mut TestAppContext, x: f32| {
            window
                .update(cx, |_, window, cx| {
                    window
                        .dispatch_event(
                            BackGestureEvent {
                                phase: BackGesturePhase::Started,
                                start_position: point(px(x), px(10.)),
                                progress: 0.,
                            }
                            .to_platform_input(),
                            cx,
                        )
                        .default_prevented
                })
                .unwrap()
        };
        assert!(dispatch_back(cx, 10.));
        assert!(dispatch_back(cx, 80.));
        assert!(!dispatch_back(cx, 150.));
        assert_eq!(claims.borrow().as_slice(), ["inner", "outer"]);
    }

    struct BackListeners {
        claims: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Render for BackListeners {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let claim = |name: &'static str| {
                let claims = self.claims.clone();
                move |_: &BackGestureEvent, _: &mut Window, _: &mut crate::App| {
                    claims.borrow_mut().push(name)
                }
            };
            div().size_full().child(
                div()
                    .w(px(100.))
                    .h_full()
                    .on_back_gesture(claim("outer"))
                    .child(div().w(px(50.)).h_full().on_back_gesture(claim("inner"))),
            )
        }
    }

    struct TouchDragListener {
        events: Rc<RefCell<Vec<(TouchPhase, Pixels)>>>,
    }

    impl Render for TouchDragListener {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let events = self.events.clone();
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window.on_mouse_event(move |event: &TouchDragEvent, phase, window, _cx| {
                        if phase != DispatchPhase::Bubble {
                            return;
                        }
                        events.borrow_mut().push((event.phase, event.position.x));
                        if event.phase == TouchPhase::Started {
                            window.prevent_default();
                        }
                    });
                },
            )
        }
    }

    #[gpui::test]
    fn long_press_is_claimed_only_when_started_prevents_default(cx: &mut TestAppContext) {
        for response in [
            LongPressResponse::PreventDefault,
            LongPressResponse::StopPropagation,
            LongPressResponse::None,
        ] {
            let phases = Rc::new(RefCell::new(Vec::new()));
            let window = cx.add_window({
                let phases = phases.clone();
                move |_, _| LongPressListener { phases, response }
            });
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
            cx.executor().advance_clock(Duration::from_millis(501));
            cx.executor().run_until_parked();
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window.long_press_capture.is_some(),
                        response == LongPressResponse::PreventDefault
                    );
                })
                .unwrap();
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Moved, 2.);
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Ended, 2.);
            window
                .update(cx, |_, window, _| {
                    assert!(window.long_press_capture.is_none());
                })
                .unwrap();

            let phases = phases.borrow();
            if response == LongPressResponse::PreventDefault {
                assert_eq!(
                    phases.as_slice(),
                    [TouchPhase::Started, TouchPhase::Moved, TouchPhase::Ended]
                );
            } else {
                assert_eq!(phases.as_slice(), [TouchPhase::Started]);
            }
        }
    }

    #[gpui::test]
    fn stale_default_prevention_does_not_claim_long_press(cx: &mut TestAppContext) {
        let phases = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let phases = phases.clone();
            move |_, _| LongPressListener {
                phases,
                response: LongPressResponse::None,
            }
        });
        window
            .update(cx, |_, window, _| {
                window.prevent_default();
            })
            .unwrap();

        dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
        cx.executor().advance_clock(Duration::from_millis(501));
        cx.executor().run_until_parked();
        dispatch_touch(window, cx, TouchId(1), TouchPhase::Moved, 2.);

        assert_eq!(phases.borrow().as_slice(), [TouchPhase::Started]);
    }

    #[gpui::test]
    fn resolved_touch_cancels_scheduled_long_press(cx: &mut TestAppContext) {
        for (phase, position) in [
            (TouchPhase::Ended, 0.),
            (TouchPhase::Cancelled, 0.),
            (TouchPhase::Moved, 20.),
        ] {
            let phases = Rc::new(RefCell::new(Vec::new()));
            let window = cx.add_window({
                let phases = phases.clone();
                move |_, _| LongPressListener {
                    phases,
                    response: LongPressResponse::PreventDefault,
                }
            });
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
            dispatch_touch(window, cx, TouchId(1), phase, position);
            cx.executor().advance_clock(Duration::from_millis(501));
            cx.executor().run_until_parked();

            assert!(phases.borrow().is_empty(), "{phase:?} allowed long press");
        }
    }

    #[gpui::test]
    fn stale_long_press_timer_cannot_affect_replacement_touch(cx: &mut TestAppContext) {
        let phases = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let phases = phases.clone();
            move |_, _| LongPressListener {
                phases,
                response: LongPressResponse::PreventDefault,
            }
        });
        let first_touch = TouchId(1);
        dispatch_touch(window, cx, first_touch, TouchPhase::Started, 0.);
        cx.executor().advance_clock(Duration::from_millis(250));
        dispatch_touch(window, cx, first_touch, TouchPhase::Cancelled, 0.);
        dispatch_touch(window, cx, TouchId(2), TouchPhase::Started, 10.);

        cx.executor().advance_clock(Duration::from_millis(251));
        cx.executor().run_until_parked();
        assert!(phases.borrow().is_empty());

        cx.executor().advance_clock(Duration::from_millis(250));
        cx.executor().run_until_parked();
        assert_eq!(phases.borrow().as_slice(), [TouchPhase::Started]);
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_device_geometry(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let (numerator, denominator) = match window.scale_factor() {
                1.0 => (1, 1),
                1.25 => (5, 4),
                1.5 => (3, 2),
                2.0 => (2, 1),
                3.0 => (3, 1),
                scale => panic!("unexpected scale {scale}"),
            };
            let snap = |quarters: i32| {
                let scaled = quarters * numerator;
                let divisor = 4 * denominator;
                let rounded =
                    scaled.abs() / divisor + i32::from(2 * (scaled.abs() % divisor) > divisor);
                ScaledPixels((scaled.signum() * rounded) as f32)
            };
            let stroke = |quarters| {
                if quarters == 0 {
                    ScaledPixels(0.)
                } else {
                    snap(quarters).max(ScaledPixels(1.))
                }
            };

            for origin in [-101, -3, -2, -1, 0, 1, 2, 3, 101] {
                for width in [0, 1, 3, 84] {
                    for thickness in [0, 1, 4, 7] {
                        for wavy in [false, true] {
                            let style = UnderlineStyle {
                                thickness: px(thickness as f32 / 4.),
                                color: Some(hsla(0.25, 0.5, 0.75, 0.5)),
                                wavy,
                            };
                            let bounds = Bounds::new(
                                point(snap(origin), snap(-origin)),
                                size(
                                    stroke(width),
                                    if wavy {
                                        ScaledPixels(thickness as f32 / 4. * window.scale_factor())
                                            * 3.
                                    } else {
                                        stroke(thickness)
                                    },
                                ),
                            );
                            let origin = point(px(origin as f32 / 4.), px(-origin as f32 / 4.));
                            let width = px(width as f32 / 4.);
                            assert_eq!(window.underline_bounds(origin, width, &style), bounds);
                            let original = paint_test_underlines(window, |window| {
                                window.paint_underline(origin, width, &style);
                            })
                            .to_vec();
                            assert_eq!(original.len(), usize::from(!bounds.is_empty()));
                            if let Some(underline) = original.first() {
                                assert_eq!(underline.bounds, bounds);
                                assert_eq!(underline.thickness, stroke(thickness));
                                assert_eq!(underline.wavy, wavy.into());
                                assert_eq!(underline.color, hsla(0.25, 0.5, 0.75, 0.5));
                            }

                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(origin, width, &style, &[]);
                            });
                            assert_eq!(underlines.len(), original.len());
                            for (actual, original) in underlines.iter().zip(&original) {
                                assert_same_underline_geometry(actual, original);
                                assert_eq!(actual.content_mask, original.content_mask);
                            }

                            let left = bounds.left().0 as i32;
                            let right = bounds.right().0 as i32;
                            let exclusions = [
                                (15, 25),
                                (3, 7),
                                (5, 10),
                                (10, 12),
                                (0, 0),
                                (4, 2),
                                (-50, -1),
                                (70, 100),
                            ]
                            .map(|(start, end)| {
                                ScaledPixels((left + start) as f32)
                                    ..ScaledPixels((left + end) as f32)
                            });
                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(
                                    origin,
                                    width,
                                    &style,
                                    &exclusions,
                                );
                            });
                            let expected = (left..right)
                                .filter(|column| {
                                    !bounds.is_empty()
                                        && !exclusions.iter().any(|span| {
                                            span.contains(&ScaledPixels(*column as f32))
                                        })
                                })
                                .collect::<Vec<_>>();
                            assert_eq!(underline_device_columns(underlines), expected);
                            for underline in underlines {
                                assert_same_underline_geometry(underline, &original[0]);
                            }
                        }
                    }
                }
            }
        });
    }

    #[gpui::test]
    fn test_wavy_underline_wave_does_not_depend_on_scale_factor(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let scale_factor = window.scale_factor();
            for thickness in [1., 1.5, 2., 3.] {
                let style = UnderlineStyle {
                    thickness: px(thickness),
                    color: None,
                    wavy: true,
                };
                let underlines = paint_test_underlines(window, |window| {
                    window.paint_underline(point(px(10.), px(20.)), px(100.), &style);
                });
                let [underline] = underlines else {
                    panic!("expected one underline, got {underlines:?}");
                };
                let WavyUnderlineWave { period, amplitude } = wavy_underline_wave(underline);
                let period = period / scale_factor;
                let amplitude = amplitude / scale_factor;
                assert!(
                    (period - 9. * thickness).abs() < 1e-3,
                    "period {period} for thickness {thickness} at scale {scale_factor}",
                );
                assert!(
                    (amplitude - 0.8 * thickness).abs() < 1e-3,
                    "amplitude {amplitude} for thickness {thickness} at scale {scale_factor}",
                );
            }
        });
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_helvetica_warning_edge(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            if window.scale_factor() != 2.0 {
                return;
            }
            let style = UnderlineStyle {
                thickness: px(1.),
                color: None,
                wavy: true,
            };
            let origin = point(px(2.888_183_8), px(15.357_917));
            let width = px(23.848_145) - origin.x;
            let original = paint_test_underlines(window, |window| {
                window.paint_underline(origin, width, &style);
            })[0];
            assert_eq!(original.bounds.left(), ScaledPixels(6.));
            assert_eq!(original.bounds.right(), ScaledPixels(48.));
            let point_bounds = window.underline_bounds(origin, px(10.829_102), &style);
            assert_eq!(point_bounds.left(), ScaledPixels(6.));
            assert_eq!(point_bounds.right(), ScaledPixels(28.));

            let underlines = paint_test_underlines(window, |window| {
                window.paint_underline_with_exclusions(
                    origin,
                    width,
                    &style,
                    &[point_bounds.left()..point_bounds.right()],
                );
            });
            assert_eq!(underlines.len(), 1);
            assert_same_underline_geometry(&underlines[0], &original);
            assert_eq!(
                underline_device_columns(underlines),
                (28..48).collect::<Vec<_>>()
            );
        });
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_content_mask_and_opacity(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let scale = window.scale_factor();
            let original_mask = window.content_mask();
            let original_opacity = window.element_opacity();
            let mask = ContentMask {
                bounds: Bounds::from_corners(point(px(4.), px(10.)), point(px(16.), px(12.))),
            };
            let style = UnderlineStyle {
                thickness: px(2.),
                color: Some(hsla(0.25, 0.5, 0.75, 0.5)),
                wavy: true,
            };
            let origin = point(px(-1.25), px(9.25));
            let width = px(24.);
            window.with_content_mask(Some(mask), |window| {
                window.with_element_opacity(Some(0.5), |window| {
                    window.with_element_opacity(Some(0.5), |window| {
                        let original = paint_test_underlines(window, |window| {
                            window.paint_underline(origin, width, &style);
                        })[0];
                        assert_eq!(original.color, hsla(0.25, 0.5, 0.75, 0.125));
                        let underlines = paint_test_underlines(window, |window| {
                            window.paint_underline_with_exclusions(
                                origin,
                                width,
                                &style,
                                &[ScaledPixels(6. * scale)..ScaledPixels(8. * scale)],
                            );
                        });
                        assert_eq!(underlines.len(), 2);
                        let expected = [(4. * scale, 6. * scale), (8. * scale, 16. * scale)].map(
                            |(left, right)| {
                                Bounds::from_corners(
                                    point(ScaledPixels(left), ScaledPixels((10. * scale).floor())),
                                    point(ScaledPixels(right), ScaledPixels((12. * scale).ceil())),
                                )
                            },
                        );
                        assert_eq!(
                            underlines
                                .iter()
                                .map(|underline| underline.content_mask.bounds)
                                .collect::<Vec<_>>(),
                            expected
                        );
                        for underline in underlines {
                            assert_same_underline_geometry(underline, &original);
                        }
                    });
                });
            });
            assert_eq!(window.content_mask(), original_mask);
            assert_eq!(window.element_opacity(), original_opacity);
        });
    }

    #[gpui::test]
    fn test_underline_exclusions_adversarial_permutations(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let style = UnderlineStyle {
                thickness: px(1.),
                color: None,
                wavy: true,
            };
            let origin = point(px(-4.), px(-1.));
            let width = px(8.);
            let left = (-4. * window.scale_factor()) as i32;
            let right = (4. * window.scale_factor()) as i32;
            let endpoints = [-16, -8, -1, 0, 1, 8, 16];
            for first_start in endpoints {
                for first_end in endpoints {
                    for second_start in endpoints {
                        for second_end in endpoints {
                            let exclusions = [first_start..first_end, second_start..second_end];
                            let expected = (left..right)
                                .filter(|column| {
                                    !exclusions.iter().any(|span| span.contains(column))
                                })
                                .collect::<Vec<_>>();
                            let exclusions = exclusions.map(|span| {
                                ScaledPixels(span.start as f32)..ScaledPixels(span.end as f32)
                            });
                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(
                                    origin,
                                    width,
                                    &style,
                                    &exclusions,
                                );
                            });
                            assert_eq!(
                                underline_device_columns(underlines),
                                expected,
                                "{exclusions:?}"
                            );
                        }
                    }
                }
            }
        });
    }

    #[gpui::test]
    fn test_empty_content_masks_remain_empty_when_snapped(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let viewport = ContentMask {
                bounds: Bounds::from_corners(point(px(20.), px(20.)), point(px(100.), px(100.))),
            };
            for fraction in [0., 0.25, 0.5, 0.75] {
                for bounds in [
                    Bounds::new(point(px(30.), px(120. + fraction)), size(px(40.), px(20.))),
                    Bounds::new(point(px(120. + fraction), px(30.)), size(px(20.), px(40.))),
                    Bounds::new(
                        point(px(120. + fraction), px(120. + fraction)),
                        size(px(20.), px(20.)),
                    ),
                    Bounds::new(
                        point(px(30. + fraction), px(40. + fraction)),
                        size(px(0.), px(20.)),
                    ),
                    Bounds::new(
                        point(px(30. + fraction), px(40. + fraction)),
                        size(px(20.), px(0.)),
                    ),
                ] {
                    window.with_content_mask(Some(viewport), |window| {
                        window.with_content_mask(Some(ContentMask { bounds }), |window| {
                            assert!(window.content_mask().bounds.is_empty());
                            assert!(
                                window.snapped_content_mask().bounds.is_empty(),
                                "scale={}, bounds={bounds:?}",
                                window.scale_factor(),
                            );
                            let count = window.flatten_painted_scene().len();
                            window.paint_quad(crate::fill(bounds, crate::red()));
                            window.paint_quad(crate::outline(
                                bounds,
                                crate::red(),
                                Default::default(),
                            ));
                            assert_eq!(window.flatten_painted_scene().len(), count);
                        });
                    });
                }
            }
        });
    }

    #[gpui::test]
    fn test_nonempty_content_masks_keep_covering_fractional_edges(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(0.125), px(0.125)));
            window.with_content_mask(Some(ContentMask { bounds }), |window| {
                let snapped = window.snapped_content_mask().bounds;
                let scale = window.scale_factor();
                assert_eq!(snapped, window.cover_bounds(bounds));
                assert!(!snapped.is_empty());
                assert_eq!(snapped.left().0, (30.25 * scale).floor());
                assert_eq!(snapped.top().0, (40.25 * scale).floor());
                assert_eq!(snapped.right().0, (30.375 * scale).ceil());
                assert_eq!(snapped.bottom().0, (40.375 * scale).ceil());
            });
        });
    }

    #[gpui::test]
    fn test_empty_shadow_bounds_are_not_painted(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let shadow = crate::BoxShadow::new(px(0.25), px(0.5), crate::red()).blur_radius(px(4.));
            for origin in [point(px(30.25), px(40.25)), point(px(-30.25), px(-40.25))] {
                for size in [
                    size(px(20.), px(0.)),
                    size(px(0.), px(20.)),
                    size(px(0.), px(0.)),
                ] {
                    let bounds = Bounds::new(origin, size);
                    let count = window.flatten_painted_scene().len();
                    window.paint_drop_shadows(
                        bounds,
                        Default::default(),
                        0.,
                        std::slice::from_ref(&shadow),
                    );
                    assert_eq!(
                        window.flatten_painted_scene().len(),
                        count,
                        "scale={}, bounds={bounds:?}",
                        window.scale_factor()
                    );
                    assert!(window.cover_bounds(bounds).is_empty());
                }
            }
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(20.), px(20.)));
            let collapsed_shadow = shadow.clone().spread_radius(px(-10.));
            let shape_bounds =
                (bounds + collapsed_shadow.offset).dilate(collapsed_shadow.spread_radius);
            let count = window.flatten_painted_scene().len();
            window.paint_drop_shadows(bounds, Default::default(), 0., &[collapsed_shadow]);
            assert_eq!(window.flatten_painted_scene().len(), count);
            assert!(window.cover_bounds(shape_bounds).is_empty());

            window.paint_drop_shadows(bounds, Default::default(), 0., &[shadow]);
            assert_eq!(window.flatten_painted_scene().len(), count + 1);
        });
    }

    #[gpui::test]
    fn test_collapsed_inset_shadow_hole_is_an_empty_point_on_the_pixel_grid(
        cx: &mut TestAppContext,
    ) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(20.), px(20.)));
            for blur_radius in [px(0.), px(4.)] {
                for spread_radius in [px(10.), px(12.3), px(15.), px(30.)] {
                    let shadow = crate::BoxShadow::new(px(0.), px(0.), crate::red())
                        .blur_radius(blur_radius)
                        .spread_radius(spread_radius)
                        .inset();
                    window.clear_painted_scene();
                    window.paint_inset_shadows(bounds, Default::default(), 0., &[shadow]);
                    let scale = window.scale_factor();
                    let shadows = &window.flatten_painted_scene().shadows;
                    assert_eq!(shadows.len(), 1);
                    let hole = shadows[0].shape_bounds;
                    let message = format!(
                        "scale={scale}, blur={blur_radius:?}, spread={spread_radius:?}, hole={hole:?}"
                    );
                    assert_eq!(hole.size, crate::Size::default(), "{message}");
                    assert_eq!(hole.origin.x.0.fract(), 0., "{message}");
                    assert_eq!(hole.origin.y.0.fract(), 0., "{message}");
                }
            }
        });
    }

    #[gpui::test]
    fn test_clamped_quad_radii_fit_snapped_bounds(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            window.clear_painted_scene();
            for (offset, size) in [
                (px(0.), size(px(17.), px(17.))),
                (px(0.3), size(px(17.), px(17.))),
                (px(0.1), size(px(9.3), px(9.3))),
                (px(0.6), size(px(13.), px(13.))),
                (px(0.2), size(px(17.3), px(40.))),
                (px(0.45), size(px(40.), px(11.1))),
            ] {
                let bounds = Bounds::new(point(offset, offset), size);
                let corner_radii = Corners::all(px(100.)).clamp_radii_for_quad_size(bounds.size);
                window.paint_quad(crate::fill(bounds, crate::red()).corner_radii(corner_radii));
                window.paint_quad(
                    crate::outline(bounds, crate::blue(), Default::default())
                        .corner_radii(corner_radii),
                );
            }
            let scale = window.scale_factor();
            let quads = &window.flatten_painted_scene().quads;
            assert!(!quads.is_empty());
            for quad in quads {
                assert_eq!(
                    quad.corner_radii,
                    quad.corner_radii
                        .clamp_radii_for_quad_size(quad.bounds.size),
                    "scale={scale}, bounds={:?}",
                    quad.bounds,
                );
            }
        });
    }

    #[gpui::test]
    fn test_unclamped_quad_radii_are_kept(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            window.clear_painted_scene();
            let bounds = Bounds::new(point(px(0.3), px(0.3)), size(px(17.), px(17.)));
            window.paint_quad(crate::fill(bounds, crate::red()).corner_radii(px(12.)));
            let expected = Corners::all(px(12.)).scale(window.scale_factor());
            let rounded = window
                .flatten_painted_scene()
                .quads
                .iter()
                .filter(|quad| quad.corner_radii != Corners::default())
                .collect::<Vec<_>>();
            assert!(!rounded.is_empty());
            for quad in rounded {
                assert_eq!(quad.corner_radii, expected);
            }
        });
    }

    pub(super) struct PaintTestView(pub(super) Rc<dyn Fn(&mut Window)>);

    impl Render for PaintTestView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let paint = self.0.clone();
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window.content_mask_stack.push(ContentMask {
                        bounds: Bounds::from_corners(
                            point(px(-1000.), px(-1000.)),
                            point(px(1000.), px(1000.)),
                        ),
                    });
                    paint(window);
                    window.content_mask_stack.pop();
                },
            )
            .size_full()
        }
    }

    fn test_paint_at_scales(cx: &mut TestAppContext, paint: impl Fn(&mut Window) + 'static) {
        let window = cx.add_window(move |_, _| PaintTestView(Rc::new(paint)));
        for scale in [1., 1.25, 1.5, 2., 3.] {
            cx.platform()
                .expect_window(window.into())
                .simulate_scale_factor_change(scale);
            cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
                .unwrap();
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum LongPressResponse {
        PreventDefault,
        StopPropagation,
        None,
    }

    struct LongPressListener {
        phases: Rc<RefCell<Vec<TouchPhase>>>,
        response: LongPressResponse,
    }

    impl Render for LongPressListener {
        fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let entity = cx.entity();
            let phases = self.phases.clone();
            let response = self.response;
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window.on_mouse_event(move |event: &LongPressEvent, phase, window, cx| {
                        if phase != DispatchPhase::Bubble {
                            return;
                        }
                        phases.borrow_mut().push(event.phase);
                        match response {
                            LongPressResponse::PreventDefault => {
                                window.capture_long_press(&entity);
                                window.prevent_default();
                            }
                            LongPressResponse::StopPropagation => cx.stop_propagation(),
                            LongPressResponse::None => {}
                        }
                    });
                },
            )
        }
    }

    fn paint_test_underlines(window: &mut Window, paint: impl FnOnce(&mut Window)) -> &[Underline] {
        window.clear_painted_scene();
        paint(window);
        &window.flatten_painted_scene().underlines
    }

    fn assert_same_underline_geometry(actual: &Underline, expected: &Underline) {
        assert_eq!(actual.bounds, expected.bounds);
        assert_eq!(actual.thickness, expected.thickness);
        assert_eq!(actual.wavy, expected.wavy);
        assert_eq!(actual.color, expected.color);
        assert_eq!(actual.wave_thickness, expected.wave_thickness);
    }

    struct WavyUnderlineWave {
        period: f32,
        amplitude: f32,
    }

    /// The device-pixel period and amplitude of the sine that `underline_fragment` draws.
    fn wavy_underline_wave(underline: &Underline) -> WavyUnderlineWave {
        const WAVE_FREQUENCY: f32 = 2.;
        const WAVE_HEIGHT_RATIO: f32 = 0.8;
        let height = underline.bounds.size.height.0;
        let thickness = underline.wave_thickness.0;
        let frequency = std::f32::consts::PI * WAVE_FREQUENCY * thickness / height;
        let amplitude = thickness * WAVE_HEIGHT_RATIO / height;
        WavyUnderlineWave {
            period: std::f32::consts::TAU / frequency * height,
            amplitude: amplitude * height,
        }
    }

    fn underline_device_columns(underlines: &[Underline]) -> Vec<i32> {
        underlines
            .iter()
            .flat_map(|underline| {
                let bounds = underline.bounds.intersect(&underline.content_mask.bounds);
                bounds.left().0 as i32..bounds.right().0 as i32
            })
            .collect()
    }

    actions!(window_test, [StandaloneModifierAction]);

    struct StandaloneModifierView {
        focus_handle: FocusHandle,
        action_count: usize,
    }

    impl Render for StandaloneModifierView {
        fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            div()
                .key_context("StandaloneModifier")
                .track_focus(&self.focus_handle)
                .on_action(cx.listener(|this, _: &StandaloneModifierAction, _, _| {
                    this.action_count += 1;
                }))
        }
    }

    #[gpui::test]
    fn simulated_action_uses_the_current_focus_path(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, cx| StandaloneModifierView {
            focus_handle: cx.focus_handle(),
            action_count: 0,
        });
        window
            .update(cx, |view, window, cx| {
                view.focus_handle = cx.focus_handle();
                view.focus_handle.focus(window, cx);
                cx.notify();
            })
            .unwrap();

        cx.dispatch_action(window.into(), StandaloneModifierAction);
        window
            .read_with(cx, |view, _| assert_eq!(view.action_count, 1))
            .unwrap();
    }

    #[gpui::test]
    fn global_action_propagation(cx: &mut TestAppContext) {
        actions!(window_test, [TraceGlobalAction]);

        let calls = Rc::new(RefCell::new(Vec::new()));
        cx.update(|cx| {
            let first = calls.clone();
            cx.on_action(move |_: &TraceGlobalAction, _| first.borrow_mut().push(1));
            let second = calls.clone();
            cx.on_action(move |_: &TraceGlobalAction, cx| {
                second.borrow_mut().push(2);
                let third = second.clone();
                cx.on_action(move |_: &TraceGlobalAction, cx| {
                    third.borrow_mut().push(3);
                    cx.propagate();
                });
            });
            cx.dispatch_action(&TraceGlobalAction);
        });
        assert_eq!(calls.take(), [2, 1]);

        let window = cx.add_window(|_, _| EmptyView);
        cx.dispatch_action(window.into(), TraceGlobalAction);
        assert_eq!(calls.take(), [3, 2]);
    }

    #[gpui::test]
    fn test_action_availability_includes_global_listeners(cx: &mut TestAppContext) {
        actions!(window_test, [GlobalListenerAction]);

        let window = cx.add_window(|_, cx| StandaloneModifierView {
            focus_handle: cx.focus_handle(),
            action_count: 0,
        });
        window
            .update(cx, |view, window, cx| window.focus(&view.focus_handle, cx))
            .expect("window exists");
        cx.run_until_parked();

        let assert_available = |expected: bool, cx: &mut TestAppContext| {
            window
                .update(cx, |view, window, cx| {
                    assert_eq!(
                        window.is_action_available(&GlobalListenerAction, cx),
                        expected
                    );
                    assert_eq!(
                        window.is_action_available_in(
                            &GlobalListenerAction,
                            &view.focus_handle,
                            cx
                        ),
                        expected
                    );
                })
                .expect("window exists");
        };
        assert_available(false, cx);

        let handled = Rc::new(Cell::new(0));
        cx.update(|cx| {
            let handled = handled.clone();
            cx.on_action(move |_: &GlobalListenerAction, _| handled.set(handled.get() + 1));
        });
        assert_available(true, cx);

        let unrendered_handle = cx.update(|cx| cx.focus_handle());
        window
            .update(cx, |_, window, cx| {
                assert!(!window.is_action_available_in(
                    &GlobalListenerAction,
                    &unrendered_handle,
                    cx
                ));
            })
            .expect("window exists");

        window
            .update(cx, |_, window, cx| {
                window.dispatch_action(Box::new(GlobalListenerAction), cx)
            })
            .expect("window exists");
        cx.run_until_parked();
        assert_eq!(handled.get(), 1);
    }

    #[gpui::test]
    fn test_standalone_modifier_sequence_timeout_and_recovery(cx: &mut TestAppContext) {
        use crate::{KeyBinding, Modifiers};

        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new(
                "shift shift",
                StandaloneModifierAction,
                Some("StandaloneModifier"),
            )]);
        });
        let (view, mut cx) = cx.add_window_view(|window, cx| {
            let focus_handle = cx.focus_handle();
            window.focus(&focus_handle, cx);
            window.activate_window();
            StandaloneModifierView {
                focus_handle,
                action_count: 0,
            }
        });
        cx.run_until_parked();
        let shift = Modifiers {
            shift: true,
            ..Modifiers::default()
        };
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, _| {
            assert_eq!(
                window.pending_input_keystrokes(),
                Some([Keystroke::parse("shift").expect("valid keystroke")].as_slice())
            );
        });
        cx.background_executor()
            .advance_clock(Duration::from_secs(2));
        cx.run_until_parked();
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });

        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });

        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
    }

    #[gpui::test]
    fn test_standalone_modifier_sequence_dispatches_before_timeout(cx: &mut TestAppContext) {
        use crate::{KeyBinding, Modifiers};

        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new(
                "shift shift",
                StandaloneModifierAction,
                Some("StandaloneModifier"),
            )]);
        });
        let (view, mut cx) = cx.add_window_view(|window, cx| {
            let focus_handle = cx.focus_handle();
            window.focus(&focus_handle, cx);
            window.activate_window();
            StandaloneModifierView {
                focus_handle,
                action_count: 0,
            }
        });
        cx.run_until_parked();
        let shift = Modifiers {
            shift: true,
            ..Modifiers::default()
        };
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.background_executor()
            .advance_clock(Duration::from_millis(500));
        cx.update(|window, cx| {
            assert!(window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
        cx.background_executor()
            .advance_clock(Duration::from_secs(2));
        cx.run_until_parked();
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
    }

    fn dispatch_touch<T: 'static>(
        window: crate::WindowHandle<T>,
        cx: &mut TestAppContext,
        id: TouchId,
        phase: TouchPhase,
        x: f32,
    ) {
        window
            .update(cx, |_, window, cx| {
                window.dispatch_event(
                    TouchEvent {
                        id,
                        phase,
                        position: point(px(x), px(0.)),
                        predicted_position: None,
                        force: None,
                        timestamp: None,
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();
    }

    struct CachedControl;

    impl Render for CachedControl {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .bg(crate::rgb(0xff0000))
                .window_control_area(crate::WindowControlArea::Close)
        }
    }

    struct ControlRoot {
        hidden: bool,
        child: Entity<CachedControl>,
    }

    impl Render for ControlRoot {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().when(self.hidden, |div| div.invisible()).child(
                self.child
                    .clone()
                    .cached(crate::StyleRefinement::default().size(px(100.))),
            )
        }
    }

    #[gpui::test]
    fn cached_view_replay_after_hidden_ancestor(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, cx| ControlRoot {
            hidden: false,
            child: cx.new(|_| CachedControl),
        });
        for hidden in [false, true, false] {
            window
                .update(cx, |root, _, cx| {
                    root.hidden = hidden;
                    cx.notify();
                })
                .unwrap();
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                assert_eq!(
                    window.rendered_frame.scene.quads.len(),
                    usize::from(!hidden)
                );
            })
            .unwrap();
        }
    }

    #[gpui::test]
    fn cached_view_replay_after_ancestor_stops_caching(cx: &mut TestAppContext) {
        struct Root {
            background: bool,
            cached: bool,
            parent: Entity<ControlRoot>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let root = div()
                    .size_full()
                    .when(self.background, |div| div.bg(crate::black()));
                if self.cached {
                    root.child(
                        self.parent
                            .clone()
                            .cached(crate::StyleRefinement::default().size_full()),
                    )
                } else {
                    root.child(self.parent.clone())
                }
            }
        }

        let window = cx.add_window(|_, cx| Root {
            background: true,
            cached: true,
            parent: cx.new(|cx| ControlRoot {
                hidden: false,
                child: cx.new(|_| CachedControl),
            }),
        });
        for (background, cached) in [(true, true), (false, true), (false, false)] {
            window
                .update(cx, |root, _, cx| {
                    root.background = background;
                    root.cached = cached;
                    cx.notify();
                })
                .unwrap();
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                assert_eq!(
                    window.rendered_frame.scene.quads.len(),
                    1 + usize::from(background)
                );
            })
            .unwrap();
        }
    }

    #[gpui::test]
    fn cached_view_replay_after_prepaint_retry(cx: &mut TestAppContext) {
        struct RetryRoot(Entity<CachedControl>);

        impl Render for RetryRoot {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let child = self.0.clone();
                canvas(
                    move |bounds, window, cx| {
                        let mut prepaint = |window: &mut Window| {
                            let mut element = child
                                .clone()
                                .cached(crate::StyleRefinement::default().size(px(100.)))
                                .into_any_element();
                            element.prepaint_as_root(bounds.origin, bounds.size.into(), window, cx);
                            element
                        };
                        let _ = window.transact(|window| {
                            prepaint(window);
                            Err::<(), _>(())
                        });
                        prepaint(window)
                    },
                    |_, mut element, window, cx| element.paint(window, cx),
                )
                .size_full()
            }
        }

        let window = cx.add_window(|_, cx| RetryRoot(cx.new(|_| CachedControl)));
        cx.update_window(window.into(), |_, window, cx| {
            for _ in 0..2 {
                window.draw(cx).clear(cx);
                assert_eq!(window.rendered_frame.scene.quads.len(), 1);
                assert_eq!(window.rendered_frame.window_control_hitboxes.len(), 1);
            }
        })
        .unwrap();
    }

    #[gpui::test]
    fn cached_view_follows_inherited_opacity(cx: &mut TestAppContext) {
        struct Child {
            renders: usize,
        }

        impl Render for Child {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div().size_full().bg(crate::rgb(0xff0000))
            }
        }

        struct Root {
            opacity: f32,
            width: Pixels,
            child: crate::Entity<Child>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .w(self.width)
                    .h(px(200.))
                    .opacity(self.opacity)
                    .hover(|style| style.opacity(1.))
                    .child(
                        self.child
                            .clone()
                            .cached(crate::StyleRefinement::default().size(px(100.))),
                    )
            }
        }

        /// Updates the root, draws until no more frames are requested, and returns the
        /// child's painted alpha and how many times it has rendered.
        fn update_and_draw(
            window: crate::WindowHandle<Root>,
            child: &crate::Entity<Child>,
            cx: &mut TestAppContext,
            update: impl FnOnce(&mut Root, &mut Window, &mut Context<Root>),
        ) -> (f32, usize) {
            window
                .update(cx, |root, window, cx| {
                    update(root, window, cx);
                    cx.notify();
                })
                .expect("update root");
            for _ in 0..3 {
                let (alpha, renders, requested_frames) = cx
                    .update_window(window.into(), |_, window, cx| {
                        window.draw(cx).clear(cx);
                        let quads = &window.rendered_frame.scene.quads;
                        assert_eq!(quads.len(), 1);
                        let alpha = quads.first().expect("child quad").background.solid.a;
                        (
                            alpha,
                            child.read(cx).renders,
                            window.run_next_frame_callbacks(cx),
                        )
                    })
                    .expect("draw window");
                if requested_frames == 0 {
                    return (alpha, renders);
                }
            }
            panic!("cached child kept requesting frames");
        }

        let child = cx.new(|_| Child { renders: 0 });
        let window = cx.add_window(|_, _| Root {
            opacity: 1.,
            width: px(200.),
            child: child.clone(),
        });
        let outside = point(px(500.), px(500.));
        let inside = point(px(50.), px(50.));
        let beside = point(px(250.), px(50.));

        // Changing the wrapper's opacity redraws the child; unchanged opacity reuses it.
        let move_outside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.dispatch_mouse_move(outside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_outside), (1., 1));
        assert_eq!(update_and_draw(window, &child, cx, |_, _, _| {}), (1., 1));
        let fade = |root: &mut Root, _: &mut Window, _: &mut Context<Root>| root.opacity = 0.5;
        assert_eq!(update_and_draw(window, &child, cx, fade), (0.5, 2));
        assert_eq!(update_and_draw(window, &child, cx, |_, _, _| {}), (0.5, 2));

        // Hover opacity applies when the mouse enters and leaves.
        let move_inside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.dispatch_mouse_move(inside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_inside).0, 1.);
        let move_beside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.dispatch_mouse_move(beside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_beside).0, 0.5);

        // Widening the wrapper puts it under a still mouse, so only paint's hit test sees
        // the hover.
        let widen = |root: &mut Root, _: &mut Window, _: &mut Context<Root>| root.width = px(300.);
        assert_eq!(update_and_draw(window, &child, cx, widen).0, 1.);
    }

    #[gpui::test]
    fn cached_view_preserves_window_control_hitboxes(cx: &mut TestAppContext) {
        use crate::{StyleRefinement, WindowControlArea};

        #[derive(Default)]
        struct CloseButton {
            renders: usize,
        }

        impl Render for CloseButton {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div()
                    .size_full()
                    .window_control_area(WindowControlArea::Close)
            }
        }

        struct Root {
            button: Entity<CloseButton>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().child(
                    self.button
                        .clone()
                        .cached(StyleRefinement::default().size(px(32.))),
                )
            }
        }

        let button = cx.new(|_| CloseButton::default());
        let window = cx.add_window(|_, _| Root {
            button: button.clone(),
        });
        let platform_window = cx.platform().expect_window(window.into());
        platform_window.simulate_input(PlatformInput::MouseMove(MouseMoveEvent {
            position: point(px(16.), px(16.)),
            pressed_button: None,
            modifiers: Default::default(),
        }));
        assert_eq!(
            platform_window.simulate_window_control_hit_test(),
            Some(WindowControlArea::Close),
            "the initial paint registers the close button"
        );
        // Entering the window redraws it without the cache.
        cx.run_frame();
        let initial_renders = button.read_with(cx, |button, _| button.renders);

        // Redraw the root without invalidating the cached button. Repeat to
        // check that the hitbox is available to the following frame too.
        for _ in 0..2 {
            window
                .update(cx, |_, _, cx| cx.notify())
                .expect("invalidate the root");
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                assert_eq!(
                    button.read(cx).renders,
                    initial_renders,
                    "the close button is reused"
                );
            })
            .expect("redraw the window");
            assert_eq!(
                platform_window.simulate_window_control_hit_test(),
                Some(WindowControlArea::Close),
                "reusing the paint preserves the close button"
            );
        }
    }

    #[gpui::test]
    fn cached_view_follows_rem_size(cx: &mut TestAppContext) {
        struct Child;

        impl Render for Child {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().w(crate::rems(2.)).h(px(10.)).bg(crate::rgb(0xff0000))
            }
        }

        struct Root {
            child: crate::Entity<Child>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size(px(200.)).child(
                    self.child
                        .clone()
                        .cached(crate::StyleRefinement::default().size(px(100.))),
                )
            }
        }

        fn child_width(
            window: crate::WindowHandle<Root>,
            cx: &mut TestAppContext,
            update: impl FnOnce(&mut Window),
        ) -> Pixels {
            window
                .update(cx, |_, window, cx| {
                    update(window);
                    cx.notify();
                })
                .expect("update root");
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                let quads = &window.rendered_frame.scene.quads;
                assert_eq!(quads.len(), 1);
                px(quads.first().expect("child quad").bounds.size.width.0 / window.scale_factor())
            })
            .expect("draw window")
        }

        let child = cx.new(|_| Child);
        let window = cx.add_window(|_, _| Root { child });

        assert_eq!(
            child_width(window, cx, |window| window.set_rem_size(px(16.))),
            px(32.)
        );
        // Only the root is notified, so the cached child is redrawn only if the rem
        // size is part of its reuse key.
        assert_eq!(
            child_width(window, cx, |window| window.set_rem_size(px(20.))),
            px(40.)
        );
    }

    #[gpui::test]
    fn test_drag_cursor_applies_before_next_paint(cx: &mut TestAppContext) {
        struct ResizeHandle;

        impl Render for ResizeHandle {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().cursor_text().child(
                    div()
                        .id("resize-handle")
                        .w(px(4.))
                        .h_full()
                        .cursor_col_resize()
                        .on_drag((), |_, _, _, cx| cx.new(|_| Empty)),
                )
            }
        }

        let window = cx.add_window(|_, _| ResizeHandle);
        let handle_position = point(px(1.), px(10.));
        let drag_position = point(px(20.), px(10.));
        let cursor_observer = cx.clone();
        cx.platform()
            .expect_window(window.into())
            .simulate_input(PlatformInput::MouseMove(MouseMoveEvent {
                position: handle_position,
                ..Default::default()
            }));

        let update_result = cx.update_window(window.into(), |_, window, cx| {
            window.active.set(true);
            window.draw(cx).clear(cx);
            window.dispatch_event(
                MouseMoveEvent {
                    position: handle_position,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(
                MouseDownEvent {
                    position: handle_position,
                    button: MouseButton::Left,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(
                MouseMoveEvent {
                    position: drag_position,
                    pressed_button: Some(MouseButton::Left),
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            assert!(cx.has_active_drag());
            // Asserted here because leaving this update flushes effects, which paints a frame.
            assert_eq!(
                cursor_observer.platform().cursor_style(),
                CursorStyle::ResizeColumn
            );

            window.draw(cx).clear(cx);
            window.dispatch_event(
                MouseUpEvent {
                    position: drag_position,
                    button: MouseButton::Left,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.draw(cx).clear(cx);
        });
        assert!(
            update_result.is_ok(),
            "failed to run drag: {update_result:?}"
        );
        assert_eq!(
            cursor_observer.platform().cursor_style(),
            CursorStyle::IBeam
        );
    }

    struct FnView(Box<dyn FnMut(&mut Window, &mut Context<Self>) -> crate::AnyElement>);

    impl crate::Render for FnView {
        fn render(
            &mut self,
            window: &mut Window,
            cx: &mut Context<Self>,
        ) -> impl crate::IntoElement {
            (self.0)(window, cx)
        }
    }

    fn fn_view(
        cx: &mut crate::App,
        f: impl FnMut(&mut Window, &mut Context<FnView>) -> crate::AnyElement + 'static,
    ) -> crate::Entity<FnView> {
        cx.new(|_| FnView(Box::new(f)))
    }

    fn cached_box<V: crate::Render>(view: &crate::Entity<V>, px_size: f32) -> crate::AnyElement {
        view.clone()
            .cached(crate::StyleRefinement::default().size(px(px_size)))
            .into_any_element()
    }

    /// Mimics `List` rolling back a first prepaint pass via `Window::transact`
    /// and retrying with an optional second element.
    struct TransactRollbackElement {
        attempt: Option<crate::AnyElement>,
        retry: Option<crate::AnyElement>,
    }

    impl crate::Element for TransactRollbackElement {
        type RequestLayoutState = ();
        type PrepaintState = Option<crate::AnyElement>;
        fn id(&self) -> Option<crate::ElementId> {
            None
        }
        fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
            None
        }
        fn request_layout(
            &mut self,
            _: Option<&crate::GlobalElementId>,
            _: Option<&crate::InspectorElementId>,
            window: &mut Window,
            cx: &mut crate::App,
        ) -> (crate::LayoutId, ()) {
            (window.request_layout(crate::Style::default(), [], cx), ())
        }
        fn prepaint(
            &mut self,
            _: Option<&crate::GlobalElementId>,
            _: Option<&crate::InspectorElementId>,
            bounds: Bounds<Pixels>,
            _: &mut (),
            window: &mut Window,
            cx: &mut crate::App,
        ) -> Option<crate::AnyElement> {
            if let Some(mut attempt) = self.attempt.take() {
                let _: Result<(), ()> = window.transact(|window| {
                    attempt.layout_as_root(crate::AvailableSpace::min_size(), window, cx);
                    attempt.prepaint_at(bounds.origin, window, cx);
                    Err(())
                });
            }
            self.retry.take().map(|mut retry| {
                retry.layout_as_root(crate::AvailableSpace::min_size(), window, cx);
                retry.prepaint_at(bounds.origin, window, cx);
                retry
            })
        }
        fn paint(
            &mut self,
            _: Option<&crate::GlobalElementId>,
            _: Option<&crate::InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            child: &mut Option<crate::AnyElement>,
            window: &mut Window,
            cx: &mut crate::App,
        ) {
            if let Some(child) = child.as_mut() {
                child.paint(window, cx);
            }
        }
    }

    #[gpui::test]
    fn cached_view_survives_transact_rollback(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let rollback = Rc::new(Cell::new(false));
        let keep = Rc::new(Cell::new(true));
        let (root, ref mut cx) = cx.add_window_view({
            let (renders, rollback, keep) = (renders.clone(), rollback.clone(), keep.clone());
            move |_, cx| {
                let leaf = fn_view(cx, move |_, _| {
                    renders.set(renders.get() + 1);
                    div()
                        .size(px(40.))
                        .bg(crate::red())
                        .child("leaf")
                        .into_any_element()
                });
                FnView(Box::new(move |_, _| {
                    TransactRollbackElement {
                        attempt: rollback.get().then(|| cached_box(&leaf, 40.)),
                        retry: keep.get().then(|| cached_box(&leaf, 40.)),
                    }
                    .into_any_element()
                }))
            }
        });
        cx.run_frame();
        assert_eq!(renders.get(), 1);
        cx.update(|window, _| {
            assert_eq!(window.rendered_frame.scene.quads.len(), 1);
            let _ = window.rendered_frame.oracle_snapshot();
        });

        // Roll back a pass that reused `leaf`, then re-attach it on retry (must reuse without re-rendering).
        rollback.set(true);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(renders.get(), 1);
        cx.update(|window, _| {
            assert_eq!(window.rendered_frame.scene.quads.len(), 1);
            let _ = window.rendered_frame.oracle_snapshot();
        });

        // Another reuse frame must not panic with stale LineLayoutIndex ranges.
        rollback.set(false);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(renders.get(), 1);
        cx.update(|window, _| {
            assert_eq!(window.rendered_frame.scene.quads.len(), 1);
            let _ = window.rendered_frame.oracle_snapshot();
        });

        // Roll back a pass that reused `leaf` and omit it on retry: record and dispatch nodes sweep cleanly.
        rollback.set(true);
        keep.set(false);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        cx.update(|window, _| {
            assert_eq!(window.rendered_frame.scene.quads.len(), 0);
            let _ = window.rendered_frame.oracle_snapshot();
        });
    }

    #[gpui::test]
    fn cached_view_retains_taffy_layout_nodes_across_reuse(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let show_panel = Rc::new(Cell::new(true));
        let tick = Rc::new(Cell::new(0usize));
        let (root, ref mut cx) = cx.add_window_view({
            let (renders, show_panel, tick) = (renders.clone(), show_panel.clone(), tick.clone());
            move |_, cx| {
                let panel = fn_view(cx, move |_, _| {
                    renders.set(renders.get() + 1);
                    div()
                        .size_full()
                        .flex()
                        .children((0..6).map(|_| div().size(px(10.))))
                        .into_any_element()
                });
                FnView(Box::new(move |_, _| {
                    let mut root = div().size_full().bg(if tick.get().is_multiple_of(2) {
                        crate::white()
                    } else {
                        crate::black()
                    });
                    if show_panel.get() {
                        root = root.child(cached_box(&panel, 100.));
                    }
                    root.into_any_element()
                }))
            }
        });
        cx.run_frame();
        let initial_nodes = cx.update(|window, _| window.layout_node_count());
        assert!(initial_nodes >= 8);

        for next_tick in 1..=3 {
            tick.set(next_tick);
            root.update(cx, |_, cx| cx.notify());
            cx.run_frame();
            assert_eq!(renders.get(), 1);
            assert_eq!(
                cx.update(|window, _| window.layout_node_count()),
                initial_nodes
            );
        }

        // Unmounting evicts inner Taffy nodes over two frames (free_nodes -> removal).
        show_panel.set(false);
        for _ in 0..2 {
            tick.set(tick.get() + 1);
            root.update(cx, |_, cx| cx.notify());
            cx.run_frame();
        }
        assert!(cx.update(|window, _| window.layout_node_count()) < initial_nodes);
    }

    #[gpui::test]
    fn dispatch_queries_during_render_and_prepaint_see_committed_frame(cx: &mut TestAppContext) {
        let (root, mut win_cx) = cx.add_window_view(|_, _| {
            FnView(Box::new(|window, _| {
                let _ = window.context_stack();
                div()
                    .size(px(20.))
                    .key_context("RootCtx")
                    .into_any_element()
            }))
        });
        win_cx.run_frame();
        root.update(&mut win_cx, |_, cx| cx.notify());
        win_cx.run_frame();

        // Focused window: render- and prepaint-time queries still see the committed frame's
        // focus chain, key context, and context-scoped keybindings.
        crate::actions!(dispatch_query_test, [ScopedAction]);
        cx.update(|cx| {
            cx.bind_keys([crate::KeyBinding::new(
                "ctrl-k",
                ScopedAction,
                Some("ParentCtx"),
            )]);
        });
        let saw_contains_focused = Rc::new(Cell::new(false));
        let saw_context = Rc::new(Cell::new(false));
        let saw_bindings = Rc::new(Cell::new(false));
        let (focused_root, mut focused_cx) = cx.add_window_view({
            let (saw_contains, saw_context, saw_bindings) = (
                saw_contains_focused.clone(),
                saw_context.clone(),
                saw_bindings.clone(),
            );
            move |window, cx| {
                let parent_focus = cx.focus_handle();
                let child_focus = cx.focus_handle();
                window.focus(&child_focus, cx);
                FnView(Box::new(move |window, _| {
                    saw_bindings.set(
                        !window.bindings_for_action(&ScopedAction).is_empty()
                            && window
                                .highest_precedence_binding_for_action(&ScopedAction)
                                .is_some(),
                    );
                    let (pf, sc, sctx) = (
                        parent_focus.clone(),
                        saw_contains.clone(),
                        saw_context.clone(),
                    );
                    div()
                        .track_focus(&parent_focus)
                        .key_context(crate::KeyContext::parse("ParentCtx").unwrap())
                        .child(crate::canvas(
                            move |_, window, cx| {
                                sc.set(pf.contains_focused(window, cx));
                                sctx.set(!window.context_stack().is_empty());
                            },
                            |_, (), _, _| {},
                        ))
                        .child(
                            div()
                                .track_focus(&child_focus)
                                .key_context(crate::KeyContext::parse("ChildCtx").unwrap())
                                .size(px(10.)),
                        )
                        .into_any_element()
                }))
            }
        });
        focused_cx.run_frame();
        focused_root.update(&mut focused_cx, |_, cx| cx.notify());
        focused_cx.run_frame();
        assert!(saw_contains_focused.get());
        assert!(saw_context.get());
        assert!(saw_bindings.get());
    }

    #[gpui::test]
    fn hidden_cached_view_clears_actions_and_reuploads_evicted_image(cx: &mut TestAppContext) {
        crate::actions!(hidden_cached_test, [Ping]);
        let image = std::sync::Arc::new(crate::RenderImage::for_test(1, 8, 8));
        let pings = Rc::new(Cell::new(0));
        let hidden = Rc::new(Cell::new(false));
        let (root, ref mut cx) = cx.add_window_view({
            let (image, pings, hidden) = (image.clone(), pings.clone(), hidden.clone());
            move |window, cx| {
                let focus = cx.focus_handle();
                window.focus(&focus, cx);
                let child = fn_view(cx, move |_, _| {
                    let pings = pings.clone();
                    div()
                        .size(px(20.))
                        .track_focus(&focus)
                        .on_action(move |_: &Ping, _, _| pings.set(pings.get() + 1))
                        .child(crate::img(image.clone()).size(px(8.)))
                        .into_any_element()
                });
                FnView(Box::new(move |_, _| {
                    let mut container = div().size(px(40.));
                    if hidden.get() {
                        container = container.invisible();
                    }
                    container.child(cached_box(&child, 20.)).into_any_element()
                }))
            }
        });
        cx.run_frame();
        cx.dispatch_action(Ping);
        assert_eq!(pings.get(), 1);
        assert!(cx.update(|window, _| window.has_image_atlas_entry(&image)));

        // Hiding the ancestor must clear cached action listeners and re-upload dropped images on show.
        hidden.set(true);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        cx.dispatch_action(Ping);
        assert_eq!(pings.get(), 1);

        cx.update(|window, _| window.drop_image(image.clone()).unwrap());
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert!(!cx.update(|window, _| window.has_image_atlas_entry(&image)));

        hidden.set(false);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert!(cx.update(|window, _| window.has_image_atlas_entry(&image)));
    }

    #[gpui::test]
    fn rollback_preserves_surviving_cached_state_and_focus(cx: &mut TestAppContext) {
        let inits = Rc::new(Cell::new(0));
        let speculate = Rc::new(Cell::new(false));
        let focus_holder: Rc<RefCell<Option<FocusHandle>>> = Rc::default();
        let leaf_holder: Rc<RefCell<Option<crate::Entity<FnView>>>> = Rc::default();
        let (root, ref mut cx) = cx.add_window_view({
            let (inits, speculate) = (inits.clone(), speculate.clone());
            let (focus_holder, leaf_holder) = (focus_holder.clone(), leaf_holder.clone());
            move |window, cx| {
                let focus = cx.focus_handle();
                window.focus(&focus, cx);
                *focus_holder.borrow_mut() = Some(focus.clone());
                let leaf = fn_view(cx, move |window, cx| {
                    let inits = inits.clone();
                    let _ = window.use_keyed_state("leaf-state", cx, |_, _| {
                        inits.set(inits.get() + 1);
                    });
                    div()
                        .size_full()
                        .track_focus(&focus)
                        .bg(crate::red())
                        .into_any_element()
                });
                *leaf_holder.borrow_mut() = Some(leaf.clone());
                FnView(Box::new(move |_, _| {
                    TransactRollbackElement {
                        attempt: speculate.get().then(|| leaf.clone().into_any_element()),
                        retry: Some(cached_box(&leaf, 40.)),
                    }
                    .into_any_element()
                }))
            }
        });
        cx.run_frame();
        assert_eq!(inits.get(), 1);

        speculate.set(true);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        let focus = focus_holder.borrow().clone().unwrap();
        assert!(cx.update(|window, cx| focus.contains_focused(window, cx)));

        let leaf = leaf_holder.borrow().clone().unwrap();
        leaf.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(inits.get(), 1);
    }

    // Regression test for #686 by Vadim Lazuk (@Inf1mum), from GPUI PR #748.
    #[gpui::test]
    fn notifying_a_shared_view_refreshes_every_cached_copy(cx: &mut TestAppContext) {
        struct SharedChild {
            renders: usize,
        }

        impl Render for SharedChild {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div().size_full().bg(crate::rgb(0x00ff00))
            }
        }

        struct SharedParent {
            child: Entity<SharedChild>,
        }

        impl Render for SharedParent {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().child(self.child.clone())
            }
        }

        struct IdleSibling {
            renders: usize,
        }

        impl Render for IdleSibling {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div().size_full().bg(crate::rgb(0x0000ff))
            }
        }

        struct SharedViewRoot {
            first: Entity<SharedParent>,
            second: Entity<SharedParent>,
            sibling: Entity<IdleSibling>,
        }

        impl Render for SharedViewRoot {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .flex()
                    .flex_col()
                    .child(
                        self.first
                            .clone()
                            .cached(crate::StyleRefinement::default().size(px(100.))),
                    )
                    .child(
                        self.second
                            .clone()
                            .cached(crate::StyleRefinement::default().size(px(100.))),
                    )
                    .child(
                        self.sibling
                            .clone()
                            .cached(crate::StyleRefinement::default().size(px(100.))),
                    )
            }
        }

        let child = cx.new(|_| SharedChild { renders: 0 });
        let sibling = cx.new(|_| IdleSibling { renders: 0 });
        let window = cx.add_window(|_, cx| SharedViewRoot {
            first: cx.new(|_| SharedParent {
                child: child.clone(),
            }),
            second: cx.new(|_| SharedParent {
                child: child.clone(),
            }),
            sibling: sibling.clone(),
        });

        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            assert_eq!(child.read(cx).renders, 2, "both copies render once");
            assert_eq!(sibling.read(cx).renders, 1);
        })
        .unwrap();

        // Notifying the root replays every cache without re-rendering any copy.
        window.update(cx, |_, _, cx| cx.notify()).unwrap();
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            assert_eq!(child.read(cx).renders, 2, "root notify replays both caches");
            assert_eq!(sibling.read(cx).renders, 1);
        })
        .unwrap();

        // Notifying the shared child must refresh both copies while the
        // unrelated sibling stays cached.
        cx.update(|cx| child.update(cx, |_, cx| cx.notify()));
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            assert_eq!(
                child.read(cx).renders,
                4,
                "notifying the shared view must refresh every copy"
            );
            assert_eq!(
                sibling.read(cx).renders,
                1,
                "the unrelated sibling must stay cached"
            );
        })
        .unwrap();
    }

    #[gpui::test]
    fn removing_duplicate_view_mount_preserves_cached_invalidation(cx: &mut TestAppContext) {
        let color = Rc::new(Cell::new(crate::blue()));
        let show_second = Rc::new(Cell::new(true));
        let leaf_holder: Rc<RefCell<Option<crate::Entity<FnView>>>> = Rc::default();
        let (root, ref mut cx) = cx.add_window_view({
            let (color, show_second, leaf_holder) =
                (color.clone(), show_second.clone(), leaf_holder.clone());
            move |_, cx| {
                let leaf = fn_view(cx, move |_, _| {
                    div().size(px(20.)).bg(color.get()).into_any_element()
                });
                *leaf_holder.borrow_mut() = Some(leaf.clone());
                let panel = fn_view(cx, {
                    let leaf = leaf.clone();
                    move |_, _| div().size(px(30.)).child(leaf.clone()).into_any_element()
                });
                FnView(Box::new(move |_, _| {
                    let mut root = div().child(cached_box(&panel, 30.));
                    if show_second.get() {
                        root = root.child(leaf.clone());
                    }
                    root.into_any_element()
                }))
            }
        });
        cx.run_frame();

        show_second.set(false);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();

        color.set(crate::red());
        leaf_holder
            .borrow()
            .clone()
            .unwrap()
            .update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(
            cx.update(|window, _| window.rendered_frame.scene.quads[0].background),
            crate::red().into()
        );
    }

    #[gpui::test]
    fn a_view_drawn_as_an_island_and_as_no_island_updates_in_both_places(cx: &mut TestAppContext) {
        let color = Rc::new(Cell::new(crate::blue()));
        let leaf_holder: Rc<RefCell<Option<crate::Entity<FnView>>>> = Rc::default();
        let (_, ref mut cx) = cx.add_window_view({
            let (color, leaf_holder) = (color.clone(), leaf_holder.clone());
            move |_, cx| {
                let leaf = fn_view(cx, move |_, _| {
                    div().size(px(20.)).bg(color.get()).into_any_element()
                });
                *leaf_holder.borrow_mut() = Some(leaf.clone());
                let around_island = fn_view(cx, {
                    let leaf = leaf.clone();
                    move |_, _| {
                        let style = crate::StyleRefinement::default().size(px(20.));
                        let island = leaf.clone().cached(style).island();
                        div().size(px(30.)).child(island).into_any_element()
                    }
                });
                let around_leaf = fn_view(cx, move |_, _| {
                    div()
                        .size(px(30.))
                        .child(cached_box(&leaf, 20.))
                        .into_any_element()
                });
                FnView(Box::new(move |_, _| {
                    div()
                        .child(cached_box(&around_island, 30.))
                        .child(cached_box(&around_leaf, 30.))
                        .into_any_element()
                }))
            }
        });
        cx.run_frame();

        color.set(crate::red());
        let leaf = leaf_holder.borrow().clone().unwrap();
        leaf.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        let shown = cx.update(|window, _| {
            let quads = window.rendered_frame.scene.quads.iter();
            quads.map(|quad| quad.background).collect::<Vec<_>>()
        });
        assert_eq!(shown, vec![crate::red().into(); 2]);
    }

    #[gpui::test]
    fn an_island_hands_focus_to_the_cached_view_around_it(cx: &mut TestAppContext) {
        let hand_over = Rc::new(Cell::new(false));
        let holder: Rc<RefCell<Option<(crate::Entity<FnView>, [FocusHandle; 2])>>> = Rc::default();
        let (_, ref mut cx) = cx.add_window_view({
            let (hand_over, holder) = (hand_over.clone(), holder.clone());
            move |_, cx| {
                let handles = [cx.focus_handle(), cx.focus_handle()];
                let [inside, outside] = handles.clone();
                let isle = fn_view(cx, {
                    let outside = outside.clone();
                    move |window, cx| {
                        if hand_over.get() {
                            window.focus(&outside, cx);
                        }
                        div().size(px(20.)).track_focus(&inside).into_any_element()
                    }
                });
                *holder.borrow_mut() = Some((isle.clone(), handles));
                let panel = fn_view(cx, move |_, _| {
                    let style = crate::StyleRefinement::default().size(px(20.));
                    div()
                        .size(px(40.))
                        .child(isle.clone().cached(style).island())
                        .child(div().size(px(10.)).track_focus(&outside))
                        .into_any_element()
                });
                FnView(Box::new(move |_, _| cached_box(&panel, 40.)))
            }
        });
        let (isle, [inside, outside]) = holder.borrow().clone().unwrap();
        cx.update(|window, cx| window.focus(&inside, cx));
        cx.run_frame();
        cx.update(|window, _| assert_eq!(window.rendered_frame.focus, Some(inside.id)));

        hand_over.set(true);
        isle.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        cx.update(|window, _| assert_eq!(window.rendered_frame.focus, Some(outside.id)));
    }

    #[gpui::test]
    fn a_reused_view_reports_no_focus_it_lost_during_the_frame(cx: &mut TestAppContext) {
        let take = Rc::new(Cell::new(false));
        let holder: Rc<RefCell<Option<(crate::Entity<FnView>, [FocusHandle; 2])>>> = Rc::default();
        let (_, ref mut cx) = cx.add_window_view({
            let (take, holder) = (take.clone(), holder.clone());
            move |_, cx| {
                let handles = [cx.focus_handle(), cx.focus_handle()];
                let [first, second] = handles.clone();
                let button = |id: &'static str, handle: &FocusHandle| {
                    div()
                        .id(id)
                        .size(px(20.))
                        .role(accesskit::Role::Button)
                        .aria_label(id)
                        .track_focus(handle)
                        .into_any_element()
                };
                let taker = fn_view(cx, move |window, cx| {
                    if take.get() {
                        window.focus(&first, cx);
                    }
                    button("taker", &first)
                });
                let loser = fn_view(cx, move |_, _| button("loser", &second));
                *holder.borrow_mut() = Some((taker.clone(), handles));
                FnView(Box::new(move |_, _| {
                    div()
                        .child(cached_box(&taker, 20.))
                        .child(cached_box(&loser, 20.))
                        .into_any_element()
                }))
            }
        });
        let (taker, [_, second]) = holder.borrow().clone().unwrap();
        cx.simulate_accessibility_activation();
        cx.update(|window, cx| {
            window.focus(&second, cx);
            window.refresh();
            window.draw(cx).clear(cx);
        });

        take.set(true);
        taker.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        let focused = cx.update(|window, _| {
            let update = window.last_a11y_tree_update().unwrap();
            let node = update.nodes.iter().find(|(id, _)| *id == update.focus);
            node.and_then(|(_, node)| node.label().map(str::to_string))
        });
        assert_eq!(focused.as_deref(), Some("taker"));
    }

    #[gpui::test]
    fn a_cached_view_in_a_movable_one_hovers_once_the_clip_uncovers_it(cx: &mut TestAppContext) {
        let shown = Rc::new(Cell::new(20.));
        let row_holder: Rc<RefCell<Option<crate::Entity<FnView>>>> = Rc::default();
        let (root, ref mut cx) = cx.add_window_view({
            let (shown, row_holder) = (shown.clone(), row_holder.clone());
            move |_, cx| {
                let leaf = fn_view(cx, |_, _| {
                    div()
                        .id("leaf")
                        .size(px(40.))
                        .bg(crate::red())
                        .hover(|style| style.bg(crate::blue()))
                        .into_any_element()
                });
                let row = fn_view(cx, move |_, _| {
                    div()
                        .size(px(40.))
                        .child(cached_box(&leaf, 40.))
                        .into_any_element()
                });
                *row_holder.borrow_mut() = Some(row.clone());
                FnView(Box::new(move |_, _| {
                    let style = crate::StyleRefinement::default().size(px(40.)).flex_none();
                    div()
                        .w(px(40.))
                        .h(px(shown.get()))
                        .overflow_hidden()
                        .child(row.clone().cached(style).movable())
                        .into_any_element()
                }))
            }
        });
        cx.simulate_mouse_move(point(px(10.), px(30.)), None, crate::Modifiers::default());
        cx.run_frame();
        let color = |cx: &mut crate::VisualTestContext| {
            cx.update(|window, _| window.rendered_frame.scene.quads[0].background)
        };
        assert_eq!(color(cx), crate::red().into());

        shown.set(40.);
        let row = row_holder.borrow().clone().unwrap();
        row.update(cx, |_, cx| cx.notify());
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(color(cx), crate::blue().into());
    }

    #[gpui::test]
    fn nested_cached_child_updates_when_ancestor_group_changes(cx: &mut TestAppContext) {
        let child_renders = Rc::new(Cell::new(0));
        let unrelated_renders = Rc::new(Cell::new(0));
        let has_group = Rc::new(Cell::new(false));
        let cache_parent = Rc::new(Cell::new(true));
        let parent_holder: Rc<RefCell<Option<crate::Entity<FnView>>>> = Rc::default();
        let (root, ref mut cx) = cx.add_window_view({
            let (child_renders, unrelated_renders, has_group, cache_parent, parent_holder) = (
                child_renders.clone(),
                unrelated_renders.clone(),
                has_group.clone(),
                cache_parent.clone(),
                parent_holder.clone(),
            );
            move |_, cx| {
                let child = fn_view(cx, move |_, _| {
                    child_renders.set(child_renders.get() + 1);
                    div()
                        .size(px(20.))
                        .bg(crate::red())
                        .group_hover("g", |style| style.bg(crate::blue()))
                        .into_any_element()
                });
                let unrelated = fn_view(cx, move |_, _| {
                    unrelated_renders.set(unrelated_renders.get() + 1);
                    div().size(px(10.)).into_any_element()
                });
                let parent = fn_view(cx, move |_, _| {
                    let mut el = div().size(px(40.));
                    if has_group.get() {
                        el = el.group("g");
                    }
                    el.child(cached_box(&child, 20.))
                        .child(cached_box(&unrelated, 10.))
                        .into_any_element()
                });
                *parent_holder.borrow_mut() = Some(parent.clone());
                FnView(Box::new(move |_, _| {
                    if cache_parent.get() {
                        cached_box(&parent, 40.)
                    } else {
                        div().size(px(40.)).child(parent.clone()).into_any_element()
                    }
                }))
            }
        });
        // Entering the window redraws it without the cache.
        cx.simulate_mouse_move(point(px(100.), px(100.)), None, crate::Modifiers::default());
        cx.run_frame();
        let initial_unrelated_renders = unrelated_renders.get();

        // 1. Absent -> present: adding `.group("g")` on the parent invalidates `child` so it binds.
        has_group.set(true);
        parent_holder
            .borrow()
            .clone()
            .unwrap()
            .update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(unrelated_renders.get(), initial_unrelated_renders);
        let child_renders_after_bind = child_renders.get();

        // 2. Parent redraws with a fresh group HitboxId: `child` reuses & rebinds in place.
        parent_holder
            .borrow()
            .clone()
            .unwrap()
            .update(cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(unrelated_renders.get(), initial_unrelated_renders);
        assert_eq!(child_renders.get(), child_renders_after_bind);

        cx.simulate_mouse_move(point(px(10.), px(10.)), None, crate::Modifiers::default());
        cx.run_frame();
        assert_eq!(
            cx.update(|window, _| window.rendered_frame.scene.quads[0].background),
            crate::blue().into()
        );

        // 3. Cached -> uncached parent at identical bounds: `child` still rebinds its listener.
        cx.simulate_mouse_move(point(px(100.), px(100.)), None, crate::Modifiers::default());
        cx.run_frame();
        cache_parent.set(false);
        root.update(cx, |_, cx| cx.notify());
        cx.run_frame();

        cx.simulate_mouse_move(point(px(10.), px(10.)), None, crate::Modifiers::default());
        cx.run_frame();
        assert_eq!(
            cx.update(|window, _| window.rendered_frame.scene.quads[0].background),
            crate::blue().into()
        );
    }

    #[gpui::test]
    fn cached_view_preserves_a11y_nodes_when_active(cx: &mut TestAppContext) {
        let parent_holder: Rc<RefCell<Option<crate::Entity<FnView>>>> = Rc::default();
        let (_, ref mut cx) = cx.add_window_view({
            let parent_holder = parent_holder.clone();
            move |_, cx| {
                let child = fn_view(cx, |_, _| {
                    div()
                        .id("cached-btn")
                        .size(px(20.))
                        .role(accesskit::Role::Button)
                        .aria_label("Save")
                        .into_any_element()
                });
                let parent = fn_view(cx, move |_, _| {
                    div()
                        .size(px(40.))
                        .child(cached_box(&child, 20.))
                        .into_any_element()
                });
                *parent_holder.borrow_mut() = Some(parent.clone());
                FnView(Box::new(move |_, _| cached_box(&parent, 40.)))
            }
        });
        cx.simulate_accessibility_activation();
        cx.update(|window, cx| {
            window.refresh();
            window.draw(cx).clear(cx);
        });
        let initial_count =
            cx.update(|window, _| window.last_a11y_tree_update().unwrap().nodes.len());
        assert!(initial_count >= 2);

        parent_holder
            .borrow()
            .clone()
            .unwrap()
            .update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
        assert_eq!(
            cx.update(|window, _| window.last_a11y_tree_update().unwrap().nodes.len()),
            initial_count
        );
    }

    #[gpui::test]
    fn deferred_draw_inside_tooltip_does_not_panic(cx: &mut TestAppContext) {
        let (_, mut cx) = cx.add_window_view(|_, _| {
            FnView(Box::new(|_, _| {
                div()
                    .id("hover-target")
                    .size(px(40.))
                    .tooltip(|_, cx| {
                        fn_view(cx, |_, _| {
                            div()
                                .size(px(20.))
                                .child(crate::deferred(div().size(px(10.)).bg(crate::red())))
                                .into_any_element()
                        })
                        .into()
                    })
                    .into_any_element()
            }))
        });
        cx.simulate_mouse_move(point(px(10.), px(10.)), None, crate::Modifiers::default());
        cx.background_executor()
            .advance_clock(Duration::from_secs(1));
        cx.run_until_parked();
        cx.run_frame();
        assert_eq!(
            cx.update(|window, _| window.rendered_frame.scene.quads.len()),
            1
        );
    }
}

#[cfg(all(test, any(feature = "inspector", debug_assertions)))]
mod inspector_tests {
    use super::*;
    use crate::{
        DivInspectorState, InspectorElementId, MouseDownEvent, StyleRefinement, TestAppContext, div,
    };

    #[gpui::test]
    fn inspector_only_tracks_its_open_window(cx: &mut TestAppContext) {
        let windows = [
            cx.add_window(|_, cx| InspectorTestRoot {
                child: cx.new(|_| InspectorTestView::default()),
            }),
            cx.add_window(|_, cx| InspectorTestRoot {
                child: cx.new(|_| InspectorTestView::default()),
            }),
        ];
        for window in windows {
            assert_closed_inspector(window.into(), cx);
        }
        for _ in 0..2 {
            cx.update_window(windows[0].into(), |root, window, cx| {
                let root = root.downcast::<InspectorTestRoot>().expect("test root");
                let child_widths = root.read(cx).child.read(cx).child_widths.clone();
                window.toggle_inspector(cx);
                window.draw(cx).clear(cx);
                assert_eq!(child_widths.borrow().as_slice(), &[px(10.); 3]);
                let path = window
                    .rendered_frame
                    .next_inspector_instance_ids
                    .iter()
                    .find_map(|(path, count)| (*count == 3).then(|| path.clone()))
                    .expect("anonymous siblings share an inspector path");
                let selected_id = InspectorElementId {
                    path,
                    instance_id: 1,
                };
                let position = window
                    .rendered_frame
                    .records
                    .hitboxes()
                    .into_iter()
                    .find(|hitbox| {
                        window.rendered_frame.inspector_hitboxes.get(&hitbox.id)
                            == Some(&selected_id)
                    })
                    .expect("middle sibling is pickable")
                    .bounds
                    .center();
                window.dispatch_mouse_move(position, cx);
                window.dispatch_event(
                    PlatformInput::MouseDown(MouseDownEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    }),
                    cx,
                );
                window.dispatch_event(
                    PlatformInput::MouseUp(MouseUpEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    }),
                    cx,
                );
                assert!(!window.is_inspector_picking(cx));
                assert_eq!(
                    window
                        .inspector
                        .as_ref()
                        .expect("open inspector")
                        .read(cx)
                        .active_element_id(),
                    Some(&selected_id)
                );
                window.draw(cx).clear(cx);
                window.with_inspector_state::<DivInspectorState, _>(
                    Some(&selected_id),
                    cx,
                    |state, _| {
                        let state = state.as_mut().expect("selected div has style state");
                        assert_eq!(
                            state.base_style.size.width,
                            Some(crate::Length::from(px(10.)))
                        );
                        state.base_style.size.width = Some(crate::Length::from(px(25.)));
                    },
                );
                window.refresh();
                window.draw(cx).clear(cx);
                assert_eq!(
                    child_widths.borrow().as_slice(),
                    &[px(10.), px(25.), px(10.)]
                );
            })
            .expect("pick and edit a cached child");
            assert_closed_inspector(windows[1].into(), cx);
            windows[0]
                .update(cx, |_, window, cx| window.toggle_inspector(cx))
                .expect("close inspector");
            assert_closed_inspector(windows[0].into(), cx);
        }
    }

    #[gpui::test]
    fn page_scroll_picks_one_layer_per_page(cx: &mut TestAppContext) {
        struct NestedLayers;

        impl Render for NestedLayers {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                (0..6).fold(div().size(px(50.)), |child, _| {
                    div().size(px(50.)).child(child)
                })
            }
        }

        let window = cx.add_window(|_, _| NestedLayers);
        cx.update_window(window.into(), |_, window, cx| {
            window.toggle_inspector(cx);
            window.draw(cx).clear(cx);
            let position = point(px(25.), px(25.));
            window.dispatch_mouse_move(position, cx);
            for (pages, expected_depth) in [(1., 1.), (1., 2.), (-1., 1.)] {
                window.dispatch_event(
                    PlatformInput::Scroll(crate::ScrollEvent {
                        position,
                        delta: crate::ScrollDelta::Pages(point(0., pages)),
                        ..Default::default()
                    }),
                    cx,
                );
                let inspector = window.inspector.as_ref().expect("open inspector");
                assert_eq!(inspector.read(cx).pick_depth, Some(expected_depth));
            }
        })
        .expect("scroll through the layers under the cursor");
    }

    struct InspectorTestRoot {
        child: Entity<InspectorTestView>,
    }

    impl Render for InspectorTestRoot {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.child
                .clone()
                .cached(StyleRefinement::default().size(px(100.)))
        }
    }

    #[derive(Default)]
    struct InspectorTestView {
        child_widths: Rc<RefCell<Vec<Pixels>>>,
    }

    impl Render for InspectorTestView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let child_widths = self.child_widths.clone();
            div()
                .on_children_prepainted(move |bounds, _, _| {
                    *child_widths.borrow_mut() =
                        bounds.iter().map(|bounds| bounds.size.width).collect();
                })
                .with_dynamic_prepaint_order(|_, _| SmallVec::from_iter([2, 0, 1]))
                .id("inspector-root")
                .flex()
                .children((0..3).map(|_| div().size(px(10.)).flex_shrink_0()))
        }
    }

    fn assert_closed_inspector(window: AnyWindowHandle, cx: &mut TestAppContext) {
        cx.update_window(window, |root, window, cx| {
            window.draw(cx).clear(cx);
            window.draw(cx).clear(cx);
            let root = root.downcast::<InspectorTestRoot>().expect("test root");
            assert_eq!(
                root.read(cx)
                    .child
                    .read(cx)
                    .child_widths
                    .borrow()
                    .as_slice(),
                &[px(10.); 3]
            );
            assert_eq!(
                window.rendered_frame.next_inspector_instance_ids.capacity(),
                0
            );
            assert_eq!(window.rendered_frame.inspector_hitboxes.capacity(), 0);
        })
        .expect("closed inspector has no bookkeeping and no style overrides");
    }
}

#[cfg(test)]
mod window_handle_root_tests {
    use crate::{
        App, AppAccessError, AppContext as _, Context, Empty, Render, TestAppContext, Window,
        WindowHandle,
    };

    struct Root(u32);

    impl Render for Root {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl crate::IntoElement {
            Empty
        }
    }

    fn assert_root_lookup_fails<V: Render + 'static>(handle: WindowHandle<V>, cx: &mut App) {
        assert!(handle.read(cx).is_err());
        assert!(handle.entity(cx).is_err());
        assert!(
            handle
                .read_with(cx, |_, _| panic!("unexpected root read"))
                .is_err()
        );
        assert!(handle.root(cx).is_err());
    }

    #[gpui::test]
    fn root_reads_without_updating(cx: &mut TestAppContext) {
        let handle = cx.add_window(|_, _| Root(42));
        let mut async_cx = cx.to_async();
        cx.read(|cx| {
            let entity = handle.entity(&async_cx).unwrap();
            assert_eq!(handle.root(&mut async_cx).unwrap(), entity);
            assert!(std::ptr::eq(handle.read(cx).unwrap(), entity.read(cx)));
            assert_eq!(handle.read_with(&async_cx, |root, _| root.0).unwrap(), 42);
        });
        cx.update(|_| {
            let error = handle.root(&mut async_cx).unwrap_err();
            assert!(matches!(
                error.downcast_ref::<AppAccessError>(),
                Some(AppAccessError::Borrowed { .. })
            ));
        });
    }

    #[gpui::test]
    fn root_reads_fail_while_window_is_on_stack(cx: &mut TestAppContext) {
        let handle = cx.add_window(|_, _| Root(42));
        cx.update_window(handle.into(), |_, _, cx| {
            assert_root_lookup_fails(handle, cx)
        })
        .unwrap();
        assert_eq!(handle.read_with(cx, |root, _| root.0).unwrap(), 42);
    }

    #[gpui::test]
    fn root_reads_fail_after_window_closes(cx: &mut TestAppContext) {
        let handle = cx.add_window(|_, _| Root(42));
        let _other = cx.add_window(|_, _| Empty);
        cx.update_window(handle.into(), |_, window, _| window.remove_window())
            .unwrap();
        cx.update(|cx| assert_root_lookup_fails(handle, cx));
    }

    #[gpui::test]
    fn root_reads_use_the_current_root_type(cx: &mut TestAppContext) {
        let handle = cx.add_window(|_, _| Empty);
        let root = cx
            .update_window(handle.into(), |_, window, cx| {
                window.replace_root(cx, |_, _| Root(42))
            })
            .unwrap();
        cx.update(|cx| {
            assert_root_lookup_fails(handle, cx);
            let handle = WindowHandle::<Root>::new(handle.window_id());
            assert_eq!(handle.entity(cx).unwrap(), root);
            assert_eq!(handle.read(cx).unwrap().0, 42);
        });
    }
}
