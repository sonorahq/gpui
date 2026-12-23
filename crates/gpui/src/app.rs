use gpui_scheduler::Instant;
use std::{
    any::{Any, TypeId, type_name},
    cell::{Cell, RefCell},
    cmp::Reverse,
    collections::VecDeque,
    ffi::OsString,
    marker::PhantomData,
    mem::DropGuard,
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
    rc::{Rc, Weak},
    sync::Arc,
    time::Duration,
};

use anyhow::{Context as _, Result, anyhow};

use futures::{Future, FutureExt, channel::oneshot, future::LocalBoxFuture};
use itertools::Itertools;
#[cfg(any(test, gpui_leak_detection))]
use parking_lot::RwLock;
use slotmap::SlotMap;

pub use async_context::*;
#[cfg(feature = "bench-support")]
pub use bench_context::{
    BenchAppContext, BenchMeasurement, BenchPlatform, BenchReport, BenchWindowContext,
    CountingAllocator, MetricReport, bench_platform,
};
pub use context::*;
use drag::DragState;
pub use drag::{AnyDrag, ExternalDragPayloadSource};
pub use entity_map::*;
use gpui_util::{
    ResultExt,
    collections::{FxHashMap, FxHashSet, TypeIdHashMap, TypeIdHashSet},
    debug_panic,
};
use http_client::{HttpClient, Url};
use smallvec::SmallVec;
#[cfg(any(test, feature = "test-support"))]
pub use test_context::*;
#[cfg(all(not(target_family = "wasm"), any(test, feature = "test-support")))]
pub use visual_test_context::*;

use crate::asset_cache::CachedLoad;
#[cfg(any(feature = "inspector", debug_assertions))]
use crate::inspector::InspectorElementRegistry;
use crate::subscription::{SingleSubscriberSet, SubscriberSet};
use crate::{
    Action, ActionBuildError, ActivityGuard, AnyView, AnyWindowHandle, AppContext,
    AppLifecyclePhase, Asset, AssetSource, BackgroundExecutor, Bounds, ClipboardItem,
    ClipboardKind, ClipboardReadError, DispatchPhase, DisplayChanges, DisplayEvent, DisplayId,
    EventEmitter, FocusHandle, FocusId, ForegroundExecutor, Global, KeyBinding, KeyContext, Keymap,
    Keystroke, LayoutId, Menu, MenuItem, MissingGlyph, PathPromptOptions, Pixels, Platform,
    PlatformDisplay, PlatformKeyboardLayout, PlatformKeyboardMapper, Point, PowerMode, Priority,
    PromptButton, PromptHandle, PromptLevel, Render, RenderImage, RenderablePromptHandle,
    Reservation, SharedString, Subscription, SvgRenderer, SystemNotification,
    SystemNotificationResponse, Task, TextRenderingMode, TextSystem, ThermalState, WeakFocusHandle,
    Window, WindowAppearance, WindowButtonLayout, WindowHandle, WindowId, WindowingRequest,
    action::ActionRegistry,
    arena::{Arena, ArenaBox},
    colors::{Colors, GlobalColors},
    file_system::{FileSystem, LocalFileSystem},
    focus::FocusRegistry,
    hash,
    platform::init_app_menus,
    window::{PromptBuilder, WindowInvalidator},
};

mod actions;
mod async_context;
#[cfg(feature = "bench-support")]
mod bench_context;
mod cell;
mod context;
mod drag;
mod entity_map;
#[cfg(test)]
mod test_app_context_tests;
#[cfg(any(test, feature = "test-support"))]
mod test_context;
#[cfg(any(test, feature = "test-support"))]
mod test_input;
#[cfg(any(test, feature = "test-support"))]
mod test_rendering;
#[cfg(all(not(target_family = "wasm"), any(test, feature = "test-support")))]
mod visual_test_context;

/// The duration for which native applications wait for futures returned from
/// [Context::on_app_quit] before fully quitting.
pub const SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(200);

pub use cell::AppAccessError;
pub(crate) use cell::AppCell;

/// Configuration and platform resources for an application. [`Self::run`] or
/// [`Self::run_embedded`] consumes this configuration to construct the [`App`].
pub struct Application {
    platform: Rc<dyn Platform>,
    foreground_executor: ForegroundExecutor,
    text_system: Arc<TextSystem>,
    asset_source: Arc<dyn AssetSource>,
    image_decoder: Arc<dyn crate::ImageDecoder>,
    http_client: Arc<dyn HttpClient>,
    restart_arguments: Vec<OsString>,
    quit_mode: QuitMode,
    accessibility_force_disabled: bool,
    reopen: Cell<Option<Box<dyn FnMut(&mut App)>>>,
}

/// A strong handle to an [`Application`] started with [`Application::run_embedded`].
///
/// Keep a handle while driving the external event loop. Request shutdown with
/// [`App::quit`] and let the platform process it before dropping the last handle.
/// Dropping a handle only releases its reference; it does not drive the event loop.
#[derive(Clone)]
pub struct ApplicationHandle {
    cell: Rc<AppCell>,
}

impl ApplicationHandle {
    /// Reads the application without beginning an update or flushing effects.
    /// Panics while waiting for quit futures or during a conflicting update.
    #[track_caller]
    pub fn read<R>(&self, f: impl FnOnce(&App) -> R) -> R {
        self.cell.read(f)
    }

    /// Reads without flushing effects. Returns an error during shutdown or a conflicting update.
    #[track_caller]
    pub fn try_read<R>(&self, read: impl FnOnce(&App) -> R) -> Result<R, AppAccessError> {
        self.cell.try_read(read)
    }

    /// Updates the application and flushes synchronous effects before returning.
    /// Panics while waiting for quit futures or if the application is already borrowed.
    #[track_caller]
    pub fn update<R>(&self, f: impl FnOnce(&mut App) -> R) -> R {
        self.cell.update(f)
    }

    /// Updates and flushes effects, or returns an error without running the closure
    /// during shutdown or a conflicting borrow.
    #[track_caller]
    pub fn try_update<R>(&self, update: impl FnOnce(&mut App) -> R) -> Result<R, AppAccessError> {
        self.cell.try_update(update)
    }

    /// Opens a window immediately between turns of the embedded event loop.
    /// The builder can borrow from the caller. During an update, use
    /// [`App::open_window`] to queue a request instead.
    #[track_caller]
    pub fn open_window<V: Render + 'static>(
        &self,
        options: crate::WindowOptions,
        build_root_view: impl FnOnce(&mut Window, &mut App) -> Entity<V>,
    ) -> Result<WindowHandle<V>> {
        self.try_update(|cx| cx.open_window_sync(options, build_root_view))?
    }

    /// An [`AsyncApp`] for use across await points. It holds the app weakly; keeping the
    /// app alive remains this handle's job. Does not borrow [`App`].
    pub fn to_async(&self) -> AsyncApp {
        self.cell.resources.to_async(Rc::downgrade(&self.cell))
    }

    /// Returns the app's foreground executor without borrowing [`App`].
    pub fn foreground_executor(&self) -> &ForegroundExecutor {
        &self.cell.resources.foreground_executor
    }

    /// Returns the app's background executor without borrowing [`App`].
    pub fn background_executor(&self) -> &BackgroundExecutor {
        &self.cell.resources.background_executor
    }

    /// Returns the app's text system without borrowing [`App`].
    pub fn text_system(&self) -> &Arc<TextSystem> {
        &self.cell.resources.text_system
    }
}

impl AppContext for ApplicationHandle {
    fn read_app<R>(&self, read: impl FnOnce(&App) -> R) -> R {
        self.read(read)
    }

    fn update_app<R>(&mut self, update: impl FnOnce(&mut App) -> R) -> R {
        self.update(update)
    }
}

impl Application {
    /// Builds an app with a caller-provided platform implementation.
    pub fn with_platform(platform: Rc<dyn Platform>) -> Self {
        let foreground_executor = platform.foreground_executor();
        assert!(
            foreground_executor.background_executor().is_main_thread(),
            "must construct App on main thread"
        );
        Self {
            text_system: Arc::new(TextSystem::new(platform.text_system())),
            platform,
            foreground_executor,
            asset_source: Arc::new(()),
            image_decoder: Arc::new(crate::DefaultImageDecoder),
            http_client: Arc::new(NullHttpClient),
            restart_arguments: Vec::new(),
            quit_mode: QuitMode::default(),
            accessibility_force_disabled: false,
            reopen: Cell::new(None),
        }
    }

    /// Builds an app with accessibility (AccessKit) integration forcibly
    /// disabled.
    ///
    /// In this mode, accessibility APIs (e.g.
    /// [`div().role()`][crate::StatefulInteractiveElement::role]) silently
    /// no-op.
    ///
    /// See the [accessibility guide](https://gpui.rs/docs/app/accessibility/) for an overview of
    /// the features this disables.
    pub fn new_inaccessible(platform: Rc<dyn Platform>) -> Self {
        Self {
            accessibility_force_disabled: true,
            ..Self::with_platform(platform)
        }
    }

    /// Assigns the source of assets for the application.
    pub fn with_assets(self, asset_source: impl AssetSource) -> Self {
        self.with_shared_assets(Arc::new(asset_source))
    }

    /// Assigns an already shared source of assets for the application.
    pub fn with_shared_assets(mut self, asset_source: Arc<dyn AssetSource>) -> Self {
        self.asset_source = asset_source;
        self
    }

    /// Configures arguments to pass when restarting the application.
    pub fn with_restart_arguments(mut self, arguments: Vec<OsString>) -> Self {
        self.restart_arguments = arguments;
        self
    }

    /// Replaces the raster decoder for resources and in-memory images.
    pub fn with_image_decoder(mut self, decoder: Arc<dyn crate::ImageDecoder>) -> Self {
        self.image_decoder = decoder;
        self
    }

    /// Prefers these clipboard image representations without rejecting other formats.
    /// Pass `decoder.formats()` to prefer the decoder's formats, or choose independently.
    pub fn with_clipboard_image_preferences(self, formats: &[crate::ImageFormat]) -> Self {
        self.platform
            .set_clipboard_image_preferences(crate::ClipboardImagePreferences::new(formats));
        self
    }

    /// Sets the HTTP client for the application.
    pub fn with_http_client(mut self, http_client: Arc<dyn HttpClient>) -> Self {
        self.http_client = http_client;
        self
    }

    /// Configures when the application should automatically quit.
    /// By default, [`QuitMode::Default`] is used.
    pub fn with_quit_mode(mut self, mode: QuitMode) -> Self {
        self.quit_mode = mode;
        self
    }

    /// Sets the windowing mode the app starts in. See [`App::request_windowing`].
    ///
    /// Defaults to windowed. On Linux, the default environment is the process's own, and the app
    /// starts headless if that names no allowed display server. On macOS, headless means the app
    /// starts without a Dock icon or menu bar ([`crate::ActivationPolicy::Accessory`]). Has no effect on
    /// other platforms.
    pub fn with_windowing(self, request: WindowingRequest) -> Self {
        self.platform.set_initial_windowing(request);
        self
    }

    /// Start the application. The provided callback will be called once the
    /// app is fully launched.
    ///
    /// On WebAssembly, this returns immediately and retains the app for the lifetime
    /// of the Wasm instance. Use [`Self::run_embedded`] to control its lifetime explicitly.
    pub fn run<F>(self, on_finish_launching: F)
    where
        F: 'static + FnOnce(&mut App),
    {
        let handle = self.run_embedded(on_finish_launching);

        #[cfg(target_family = "wasm")]
        std::mem::forget(handle);
        #[cfg(not(target_family = "wasm"))]
        drop(handle);
    }

    /// Start the application for an embedder that drives the run loop itself.
    ///
    /// On ordinary platforms `Platform::run` blocks for the lifetime of the app, and the
    /// app state is kept alive by [`Application::run`]'s stack frame. Embedded platforms —
    /// where the run loop belongs to someone else, e.g. GPUI compiled into a Wasm guest,
    /// or a GPUI view hosted inside a foreign native application — implement
    /// `Platform::run` to invoke the launch callback and return immediately. This method
    /// supports that shape: it returns an [`ApplicationHandle`] that keeps the app alive
    /// and lets the embedder re-enter it whenever the external run loop yields control.
    pub fn run_embedded<F>(self, on_finish_launching: F) -> ApplicationHandle
    where
        F: 'static + FnOnce(&mut App),
    {
        let platform = self.platform.clone();
        let handle = ApplicationHandle {
            cell: App::from_config(self),
        };
        let app = handle.clone();
        platform.run(Box::new(move || {
            app.update(|cx| {
                // Some platforms only connect to their display server in `run`.
                cx.displays_changed();
                #[cfg(gpui_hot_reload)]
                crate::hot_reload::init(cx);
                on_finish_launching(cx);
            });
        }));
        handle
    }

    /// Register a handler to be invoked when the platform instructs the application
    /// to open one or more URLs.
    pub fn on_open_urls<F>(&self, callback: F) -> &Self
    where
        F: 'static + FnMut(Vec<String>),
    {
        self.platform.on_open_urls(Box::new(callback));
        self
    }

    /// Invokes a handler when an already-running application is launched.
    /// On macOS, this can occur when the application icon is double-clicked or the app is launched via the dock.
    pub fn on_reopen<F>(&self, callback: F) -> &Self
    where
        F: 'static + FnMut(&mut App),
    {
        self.reopen.set(Some(Box::new(callback)));
        self
    }

    /// Returns a handle to the [`BackgroundExecutor`] associated with this app, which can be used to spawn futures in the background.
    pub fn background_executor(&self) -> BackgroundExecutor {
        self.foreground_executor.background_executor()
    }

    /// Returns a handle to the [`ForegroundExecutor`] associated with this app, which can be used to spawn futures in the foreground.
    pub fn foreground_executor(&self) -> ForegroundExecutor {
        self.foreground_executor.clone()
    }

    /// Returns a reference to the [`TextSystem`] associated with this app.
    pub fn text_system(&self) -> Arc<TextSystem> {
        self.text_system.clone()
    }

    /// Resolves a bundled helper by name. See [`App::path_for_auxiliary_executable`].
    pub fn path_for_auxiliary_executable(&self, name: &str) -> Result<PathBuf> {
        self.platform.path_for_auxiliary_executable(name)
    }
}

type Handler = Box<dyn FnMut(&mut App) -> bool + 'static>;
type AppLifecycleHandler = Box<dyn FnMut(AppLifecyclePhase, &mut App) -> bool + 'static>;
type DisplayHandler = Box<dyn FnMut(DisplayEvent, &mut App) -> bool + 'static>;

/// The properties of a display that GPUI reports changes to.
#[derive(Clone, Copy, PartialEq)]
struct DisplayState {
    bounds: Bounds<Pixels>,
    refresh_interval: Option<Duration>,
}

impl DisplayState {
    fn changes_from(&self, previous: &DisplayState) -> DisplayChanges {
        let mut changes = DisplayChanges::empty();
        changes.set(DisplayChanges::BOUNDS, self.bounds != previous.bounds);
        changes.set(
            DisplayChanges::REFRESH_INTERVAL,
            self.refresh_interval != previous.refresh_interval,
        );
        changes
    }
}

fn read_displays(platform: &dyn Platform) -> FxHashMap<DisplayId, DisplayState> {
    platform
        .displays()
        .into_iter()
        .map(|display| {
            let state = DisplayState {
                bounds: display.bounds(),
                refresh_interval: display.refresh_interval(),
            };
            (display.id(), state)
        })
        .collect()
}

/// The events that turn one snapshot of the connected displays into the next.
fn display_events(
    previous: &FxHashMap<DisplayId, DisplayState>,
    current: &FxHashMap<DisplayId, DisplayState>,
) -> Vec<DisplayEvent> {
    let removed = previous
        .keys()
        .filter(|id| !current.contains_key(id))
        .map(|id| DisplayEvent::Removed(*id));
    let added_or_changed = current.iter().filter_map(|(id, state)| {
        let Some(previous_state) = previous.get(id) else {
            return Some(DisplayEvent::Added(*id));
        };
        let changes = state.changes_from(previous_state);
        (!changes.is_empty()).then_some(DisplayEvent::Changed { id: *id, changes })
    });
    removed.chain(added_or_changed).collect()
}
type Listener = Box<dyn FnMut(&dyn Any, &mut App) -> bool + 'static>;
type MissingGlyphCallback = Box<dyn FnMut(&[MissingGlyph], &mut App) + 'static>;
pub(crate) type KeystrokeObserver =
    Box<dyn FnMut(&KeystrokeEvent, &mut Window, &mut App) -> bool + 'static>;
type QuitHandler = Box<dyn FnOnce(&mut App) -> LocalBoxFuture<'static, ()> + 'static>;
type WindowClosedHandler = Box<dyn FnMut(&mut App, WindowId)>;
type ReleaseListener = Box<dyn FnOnce(&mut dyn Any, &mut App) + 'static>;
type NewEntityListener = Box<dyn FnMut(AnyEntity, &mut Option<&mut Window>, &mut App) + 'static>;

struct MissingGlyphCallbackEntry {
    registration: Rc<()>,
    callback: Option<MissingGlyphCallback>,
}

#[derive(Default)]
struct MissingGlyphCallbackSlot {
    entry: RefCell<Option<MissingGlyphCallbackEntry>>,
}

impl MissingGlyphCallbackSlot {
    fn replace(&self, callback: MissingGlyphCallback) -> Rc<()> {
        let registration = Rc::new(());
        self.entry.borrow_mut().replace(MissingGlyphCallbackEntry {
            registration: registration.clone(),
            callback: Some(callback),
        });
        registration
    }

    fn invoke(&self, missing_glyphs: &[MissingGlyph], cx: &mut App) {
        let Some((registration, mut callback)) =
            self.entry.borrow_mut().as_mut().and_then(|entry| {
                entry
                    .callback
                    .take()
                    .map(|callback| (entry.registration.clone(), callback))
            })
        else {
            return;
        };
        callback(missing_glyphs, cx);

        let mut entry = self.entry.borrow_mut();
        let is_current = entry
            .as_ref()
            .is_some_and(|entry| Rc::ptr_eq(&entry.registration, &registration));
        if is_current {
            let Some(entry) = entry.as_mut() else {
                return;
            };
            entry.callback = Some(callback);
        }
    }

    fn remove(&self, registration: &Rc<()>) -> bool {
        let mut entry = self.entry.borrow_mut();
        let is_current = entry
            .as_ref()
            .is_some_and(|entry| Rc::ptr_eq(&entry.registration, registration));
        if is_current {
            entry.take();
        }
        is_current
    }
}

/// Defines when the application should automatically quit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuitMode {
    /// Use [`QuitMode::Explicit`] on macOS and [`QuitMode::LastWindowClosed`] on other platforms.
    #[default]
    Default,
    /// Quit automatically when the last window is closed.
    LastWindowClosed,
    /// Quit only when requested via [`App::quit`].
    Explicit,
}

/// Controls when GPUI hides the mouse cursor in response to keyboard input.
///
/// Restoration on mouse motion is handled by the platform layer; this enum
/// only describes the policy for *triggering* a hide.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum CursorHideMode {
    /// Never hide the cursor automatically.
    Never,
    /// Hide on character-producing key presses and text input, including IME composition.
    OnTyping,
    /// Hide as for [`Self::OnTyping`], *and* when a key binding
    /// resolves to an action that consumes the keystroke.
    #[default]
    OnTypingAndAction,
}

impl CursorHideMode {
    pub(crate) fn hides_on_typing(self) -> bool {
        match self {
            Self::Never => false,
            Self::OnTyping | Self::OnTypingAndAction => true,
        }
    }
}

#[doc(hidden)]
#[derive(Clone, PartialEq, Eq)]
#[cfg_attr(
    not(target_os = "macos"),
    deprecated(since = "0.4.0", note = "use native window tabs only on macOS instead")
)]
pub struct SystemWindowTab {
    pub id: WindowId,
    pub title: SharedString,
    pub handle: AnyWindowHandle,
    pub last_active_at: Instant,
}

#[cfg_attr(not(target_os = "macos"), expect(deprecated))]
impl SystemWindowTab {
    /// Create a new instance of the window tab.
    pub fn new(title: SharedString, handle: AnyWindowHandle) -> Self {
        Self {
            id: handle.id,
            title,
            handle,
            last_active_at: Instant::now(),
        }
    }
}

/// A controller for managing window tabs.
#[cfg_attr(not(target_os = "macos"), expect(deprecated))]
#[derive(Default)]
#[cfg_attr(
    not(target_os = "macos"),
    deprecated(since = "0.4.0", note = "use native window tabs only on macOS instead")
)]
pub struct SystemWindowTabController {
    visible: Option<bool>,
    tab_groups: FxHashMap<usize, Vec<SystemWindowTab>>,
}

#[cfg_attr(not(target_os = "macos"), expect(deprecated))]
impl Global for SystemWindowTabController {}

#[cfg_attr(not(target_os = "macos"), expect(deprecated))]
impl SystemWindowTabController {
    /// Create a new instance of the window tab controller.
    pub fn new() -> Self {
        Self {
            visible: None,
            tab_groups: FxHashMap::default(),
        }
    }

    /// Initialize the global window tab controller.
    pub fn init(cx: &mut App) {
        cx.set_global(SystemWindowTabController::new());
    }

    /// Get all tab groups.
    pub fn tab_groups(&self) -> &FxHashMap<usize, Vec<SystemWindowTab>> {
        &self.tab_groups
    }

    /// Get the next tab group window handle.
    pub fn get_next_tab_group_window(cx: &mut App, id: WindowId) -> Option<&AnyWindowHandle> {
        let controller = cx.global::<SystemWindowTabController>();
        let current_group = controller
            .tab_groups
            .iter()
            .find_map(|(group, tabs)| tabs.iter().find(|tab| tab.id == id).map(|_| group));

        let current_group = current_group?;
        // TODO: `.keys()` returns arbitrary order, what does "next" mean?
        let group_ids: Vec<_> = controller.tab_groups.keys().collect();
        let idx = group_ids.iter().position(|g| *g == current_group)?;
        let next_idx = (idx + 1) % group_ids.len();

        controller
            .tab_groups
            .get(group_ids[next_idx])
            .and_then(|tabs| {
                tabs.iter()
                    .max_by_key(|tab| tab.last_active_at)
                    .or_else(|| tabs.first())
                    .map(|tab| &tab.handle)
            })
    }

    /// Get the previous tab group window handle.
    pub fn get_prev_tab_group_window(cx: &mut App, id: WindowId) -> Option<&AnyWindowHandle> {
        let controller = cx.global::<SystemWindowTabController>();
        let current_group = controller
            .tab_groups
            .iter()
            .find_map(|(group, tabs)| tabs.iter().find(|tab| tab.id == id).map(|_| group));

        let current_group = current_group?;
        // TODO: `.keys()` returns arbitrary order, what does "previous" mean?
        let group_ids: Vec<_> = controller.tab_groups.keys().collect();
        let idx = group_ids.iter().position(|g| *g == current_group)?;
        let prev_idx = if idx == 0 {
            group_ids.len() - 1
        } else {
            idx - 1
        };

        controller
            .tab_groups
            .get(group_ids[prev_idx])
            .and_then(|tabs| {
                tabs.iter()
                    .max_by_key(|tab| tab.last_active_at)
                    .or_else(|| tabs.first())
                    .map(|tab| &tab.handle)
            })
    }

    /// Get all tabs in the same window.
    pub fn tabs(&self, id: WindowId) -> Option<&Vec<SystemWindowTab>> {
        self.tab_groups
            .values()
            .find(|tabs| tabs.iter().any(|tab| tab.id == id))
    }

    /// Initialize the visibility of the system window tab controller.
    pub fn init_visible(cx: &mut App, visible: bool) {
        let controller = cx.global_mut::<SystemWindowTabController>();
        if controller.visible.is_none() {
            controller.visible = Some(visible);
        }
    }

    /// Get the visibility of the system window tab controller.
    pub fn is_visible(&self) -> bool {
        self.visible.unwrap_or(false)
    }

    /// Set the visibility of the system window tab controller.
    pub fn set_visible(cx: &mut App, visible: bool) {
        let controller = cx.global_mut::<SystemWindowTabController>();
        controller.visible = Some(visible);
    }

    /// Update the last active of a window.
    pub fn update_last_active(cx: &mut App, id: WindowId) {
        let controller = cx.global_mut::<SystemWindowTabController>();
        for windows in controller.tab_groups.values_mut() {
            for tab in windows.iter_mut() {
                if tab.id == id {
                    tab.last_active_at = Instant::now();
                }
            }
        }
    }

    /// Update the position of a tab within its group.
    pub fn update_tab_position(cx: &mut App, id: WindowId, ix: usize) {
        let controller = cx.global_mut::<SystemWindowTabController>();
        for (_, windows) in controller.tab_groups.iter_mut() {
            if let Some(current_pos) = windows.iter().position(|tab| tab.id == id) {
                if ix < windows.len() && current_pos != ix {
                    let window_tab = windows.remove(current_pos);
                    windows.insert(ix, window_tab);
                }
                break;
            }
        }
    }

    /// Update the title of a tab.
    pub fn update_tab_title(cx: &mut App, id: WindowId, title: SharedString) {
        let controller = cx.global::<SystemWindowTabController>();
        let tab = controller
            .tab_groups
            .values()
            .flat_map(|windows| windows.iter())
            .find(|tab| tab.id == id);

        if tab.map_or(true, |t| t.title == title) {
            return;
        }

        let controller = cx.global_mut::<SystemWindowTabController>();
        for windows in controller.tab_groups.values_mut() {
            for tab in windows.iter_mut() {
                if tab.id == id {
                    tab.title = title;
                    return;
                }
            }
        }
    }

    /// Insert a tab into a tab group.
    pub fn add_tab(cx: &mut App, id: WindowId, tabs: Vec<SystemWindowTab>) {
        let controller = cx.global_mut::<SystemWindowTabController>();
        let Some(tab) = tabs.iter().find(|tab| tab.id == id).cloned() else {
            return;
        };

        let expected_tab_ids: Vec<_> = tabs
            .iter()
            .filter(|tab| tab.id != id)
            .map(|tab| tab.id)
            .sorted()
            .collect();

        let mut tab_group_id = None;
        for (group_id, group_tabs) in &controller.tab_groups {
            let tab_ids: Vec<_> = group_tabs.iter().map(|tab| tab.id).sorted().collect();
            if tab_ids == expected_tab_ids {
                tab_group_id = Some(*group_id);
                break;
            }
        }

        if let Some(tab_group_id) = tab_group_id {
            if let Some(tabs) = controller.tab_groups.get_mut(&tab_group_id) {
                tabs.push(tab);
            }
        } else {
            let new_group_id = controller.next_tab_group_id();
            controller.tab_groups.insert(new_group_id, tabs);
        }
    }

    // Groups can be removed from anywhere in the map, so `len()` may already be a used key.
    fn next_tab_group_id(&self) -> usize {
        self.tab_groups.keys().max().map_or(0, |max| max + 1)
    }

    /// Replace the recorded tab group containing `tabs` with the group reported by the platform.
    ///
    /// The platform can regroup windows without going through the other methods here, for
    /// example when the OS restores windows into the same tab group after a restart.
    pub fn sync_tab_group(cx: &mut App, tabs: Vec<SystemWindowTab>) {
        let controller = cx.global_mut::<SystemWindowTabController>();
        let platform_tab_ids: Vec<WindowId> = tabs.iter().map(|tab| tab.id).collect();

        // Only membership is compared: reordering tabs by dragging them is not reflected in
        // the platform's order, so comparing order would undo the user's arrangement.
        let already_in_sync = controller.tab_groups.values().any(|group| {
            group.len() == platform_tab_ids.len()
                && group.iter().all(|tab| platform_tab_ids.contains(&tab.id))
        });
        if already_in_sync {
            return;
        }

        let mut tabs = tabs;
        for tab in &mut tabs {
            let existing_tab = controller
                .tab_groups
                .values()
                .flatten()
                .find(|existing_tab| existing_tab.id == tab.id);
            if let Some(existing_tab) = existing_tab {
                tab.last_active_at = existing_tab.last_active_at;
            }
        }

        // Tabs that were already grouped together keep the user's order among themselves;
        // tabs joining them take the positions the platform reports.
        let shared_tab_count = |group: &Vec<SystemWindowTab>| {
            group
                .iter()
                .filter(|tab| platform_tab_ids.contains(&tab.id))
                .count()
        };
        let existing_order: Vec<WindowId> = controller
            .tab_groups
            .iter()
            .max_by_key(|(group_id, group)| (shared_tab_count(group), Reverse(**group_id)))
            .map(|(_, group)| {
                group
                    .iter()
                    .map(|tab| tab.id)
                    .filter(|id| platform_tab_ids.contains(id))
                    .collect()
            })
            .unwrap_or_default();
        let mut existing_ids = existing_order.iter();
        let ordered_ids: Vec<WindowId> = platform_tab_ids
            .iter()
            .map(|id| {
                if existing_order.contains(id) {
                    existing_ids.next().copied().unwrap_or(*id)
                } else {
                    *id
                }
            })
            .collect();
        tabs.sort_by_key(|tab| ordered_ids.iter().position(|id| *id == tab.id));

        controller.tab_groups.retain(|_, group| {
            group.retain(|tab| !platform_tab_ids.contains(&tab.id));
            !group.is_empty()
        });

        let new_group_id = controller.next_tab_group_id();
        controller.tab_groups.insert(new_group_id, tabs);
    }

    /// Remove a tab from a tab group.
    pub fn remove_tab(cx: &mut App, id: WindowId) -> Option<SystemWindowTab> {
        let controller = cx.global_mut::<SystemWindowTabController>();
        let mut removed_tab = None;

        controller.tab_groups.retain(|_, tabs| {
            if let Some(pos) = tabs.iter().position(|tab| tab.id == id) {
                removed_tab = Some(tabs.remove(pos));
            }
            !tabs.is_empty()
        });

        removed_tab
    }

    /// Move a tab to a new tab group.
    pub fn move_tab_to_new_window(cx: &mut App, id: WindowId) {
        let removed_tab = Self::remove_tab(cx, id);
        let controller = cx.global_mut::<SystemWindowTabController>();

        if let Some(tab) = removed_tab {
            let new_group_id = controller.next_tab_group_id();
            controller.tab_groups.insert(new_group_id, vec![tab]);
        }
    }

    /// Merge all tab groups into a single group.
    pub fn merge_all_windows(cx: &mut App, id: WindowId) {
        let controller = cx.global_mut::<SystemWindowTabController>();
        let Some(initial_tabs) = controller.tabs(id) else {
            return;
        };

        let initial_tabs_len = initial_tabs.len();
        let mut all_tabs = initial_tabs.clone();

        for (_, mut tabs) in controller.tab_groups.drain() {
            tabs.retain(|tab| !all_tabs[..initial_tabs_len].contains(tab));
            all_tabs.extend(tabs);
        }

        controller.tab_groups.insert(0, all_tabs);
    }

    /// Selects the next tab in the tab group in the trailing direction.
    pub fn select_next_tab(cx: &mut App, id: WindowId) {
        let controller = cx.global_mut::<SystemWindowTabController>();
        let Some(tabs) = controller.tabs(id) else {
            return;
        };

        let current_index = tabs.iter().position(|tab| tab.id == id).unwrap();
        let next_index = (current_index + 1) % tabs.len();

        let _ = &tabs[next_index].handle.update(cx, |_, window, _| {
            window.activate_window();
        });
    }

    /// Selects the previous tab in the tab group in the leading direction.
    pub fn select_previous_tab(cx: &mut App, id: WindowId) {
        let controller = cx.global_mut::<SystemWindowTabController>();
        let Some(tabs) = controller.tabs(id) else {
            return;
        };

        let current_index = tabs.iter().position(|tab| tab.id == id).unwrap();
        let previous_index = if current_index == 0 {
            tabs.len() - 1
        } else {
            current_index - 1
        };

        let _ = &tabs[previous_index].handle.update(cx, |_, window, _| {
            window.activate_window();
        });
    }
}

#[derive(Clone)]
struct AppResources {
    foreground_executor: ForegroundExecutor,
    background_executor: BackgroundExecutor,
    text_system: Arc<TextSystem>,
    // Shutdown drives futures while holding the exclusive application borrow.
    quitting: Rc<Cell<bool>>,
}

impl AppResources {
    fn to_async(&self, app: Weak<AppCell>) -> AsyncApp {
        AsyncApp::new(
            app,
            self.foreground_executor.clone(),
            self.background_executor.clone(),
        )
    }
}

/// Contains the state of the full application, and passed as a reference to a variety of callbacks.
/// Other [Context] derefs to this type.
/// You need a reference to an `App` to access the state of a [Entity].
pub struct App {
    this: Weak<AppCell>,
    pub(crate) platform: Rc<dyn Platform>,
    resources: AppResources,

    pub(crate) actions: Rc<ActionRegistry>,
    drag: DragState,
    #[cfg(feature = "profiler")]
    foreground_journal: crate::profiler::journal::ForegroundJournal,
    #[cfg(all(feature = "profiler", not(target_family = "wasm")))]
    hang_monitor: Option<crate::profiler::hang::HangMonitor>,
    pub(crate) entities: EntityMap,
    new_entity_observers: SubscriberSet<TypeId, NewEntityListener>,
    pub(crate) windows: SlotMap<WindowId, Option<Box<Window>>>,
    window_handles: FxHashMap<WindowId, AnyWindowHandle>,
    focus_handles: FocusRegistry,
    pub(crate) keymap: Rc<RefCell<Keymap>>,
    menus: RefCell<Option<Vec<Menu>>>,
    keyboard_layout: Box<dyn PlatformKeyboardLayout>,
    keyboard_mapper: Rc<dyn PlatformKeyboardMapper>,
    global_action_listeners: TypeIdHashMap<Vec<Box<dyn Fn(&dyn Any, DispatchPhase, &mut Self)>>>,
    pending_effects: VecDeque<Effect>,

    observers: SubscriberSet<EntityId, Handler>,
    event_listeners: SubscriberSet<EntityId, (TypeId, Listener)>,
    keystroke_observers: SingleSubscriberSet<KeystrokeObserver>,
    keystroke_interceptors: SingleSubscriberSet<KeystrokeObserver>,
    keyboard_layout_observers: SingleSubscriberSet<Handler>,
    text_scale_factor_observers: SingleSubscriberSet<Handler>,
    missing_glyph_callback: Rc<MissingGlyphCallbackSlot>,
    thermal_state_observers: SingleSubscriberSet<Handler>,
    display_observers: SingleSubscriberSet<DisplayHandler>,
    /// The connected displays, as of the platform's last display change
    /// notification.
    displays: FxHashMap<DisplayId, DisplayState>,
    system_sleep_observers: SingleSubscriberSet<Handler>,
    pub(crate) system_wake_observers: SingleSubscriberSet<Handler>,
    app_lifecycle_observers: SingleSubscriberSet<AppLifecycleHandler>,
    memory_warning_observers: SingleSubscriberSet<Handler>,
    pub(crate) release_listeners: SubscriberSet<EntityId, ReleaseListener>,
    pub(crate) global_observers: SubscriberSet<TypeId, Handler>,
    quit_observers: SingleSubscriberSet<QuitHandler>,
    restart_observers: SingleSubscriberSet<Handler>,
    window_closed_observers: SingleSubscriberSet<WindowClosedHandler>,

    /// Per-App element arena. This isolates element allocations between different
    /// App instances (important for tests where multiple Apps run concurrently).
    ///
    /// Kept in its own allocation because draws reach it through a raw pointer
    /// (`CURRENT_ELEMENT_ARENA`) while a `&mut App` is live. If it were stored
    /// inline, those accesses would alias memory the `&mut App` claims
    /// exclusively, which is undefined behavior.
    pub(crate) element_arena: Rc<RefCell<Arena>>,
    /// Per-App event arena.
    event_arena: Arena,

    // Drop globals last. We need to ensure all tasks owned by entities and
    // callbacks are marked cancelled at this point as this will also shutdown
    // the tokio runtime. As any task attempting to spawn a blocking tokio task,
    // might panic.
    globals_by_type: TypeIdHashMap<Box<dyn Any>>,

    // assets
    loading_assets: FxHashMap<(TypeId, u64), Box<dyn Any>>,
    asset_source: Arc<dyn AssetSource>,
    file_system: Arc<dyn FileSystem>,
    image_decoder: Arc<dyn crate::ImageDecoder>,
    pub(crate) svg_renderer: SvgRenderer,
    http_client: Arc<dyn HttpClient>,

    // below is plain data, the drop order is insignificant here
    pending_notifications: FxHashSet<EntityId>,
    pending_global_notifications: TypeIdHashSet,
    restart_path: Option<PathBuf>,
    restart_arguments: Vec<OsString>,
    pub(crate) layout_id_buffer: Vec<LayoutId>, // We recycle this memory across layout requests.
    propagate_event: bool,
    pub(crate) prompt_builder: Option<PromptBuilder>,
    window_invalidators_by_entity: FxHashMap<EntityId, FxHashMap<WindowId, WindowInvalidator>>,
    tracked_entities: FxHashMap<WindowId, FxHashSet<EntityId>>,
    current_window_by_entity: FxHashMap<EntityId, WindowId>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) inspector_renderer: Option<crate::InspectorRenderer>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) inspector_element_registry: InspectorElementRegistry,
    #[cfg(any(test, feature = "test-support", debug_assertions))]
    name: Option<&'static str>,
    pub(crate) text_rendering_mode: Rc<Cell<TextRenderingMode>>,

    window_update_stack: Vec<WindowUpdateEntry>,
    pub(crate) cursor_hide_mode: CursorHideMode,
    reduce_motion: bool,
    /// Origin of the shared clock that phase-locks synced repeating animations.
    pub(crate) synced_animation_epoch: Instant,
    power_mode: PowerMode,
    /// Whether the app was created by [`Application::new_inaccessible`]. No
    /// accesskit APIs will be called when this flag is set.
    pub(crate) accessibility_force_disabled: bool,
    pending_updates: usize,
    quit_mode: QuitMode,

    // We need to ensure the leak detector drops last, after all tasks, callbacks and things have been dropped.
    // Otherwise it may report false positives.
    #[cfg(any(test, gpui_leak_detection))]
    _ref_counts: Arc<RwLock<EntityRefCounts>>,
}

#[derive(Clone)]
pub(crate) struct WindowUpdateEntry {
    window_id: WindowId,
    display_id: Option<DisplayId>,
    pending_image_drops: Vec<Arc<RenderImage>>,
}

impl App {
    fn from_config(application: Application) -> Rc<AppCell> {
        let Application {
            platform,
            foreground_executor,
            text_system,
            asset_source,
            image_decoder,
            http_client,
            restart_arguments,
            quit_mode,
            accessibility_force_disabled,
            reopen,
        } = application;
        let background_executor = foreground_executor.background_executor();
        #[cfg(feature = "profiler")]
        let foreground_journal =
            crate::profiler::journal::install_foreground_journal(&background_executor);
        let synced_animation_epoch = background_executor.now();

        let file_system = Arc::new(LocalFileSystem::new(background_executor.clone()));
        let resources = AppResources {
            foreground_executor,
            background_executor,
            text_system: text_system.clone(),
            quitting: Rc::new(Cell::new(false)),
        };
        let entities = EntityMap::new();
        let keyboard_layout = platform.keyboard_layout();
        let keyboard_mapper = keyboard_layout.mapper();
        let power_mode = platform.power_mode();

        #[cfg(any(test, gpui_leak_detection))]
        let _ref_counts = entities.ref_counts_drop_handle();

        let app = Rc::new_cyclic(|this| {
            AppCell::new(App {
                this: this.clone(),
                platform: platform.clone(),
                resources,
                text_rendering_mode: Rc::new(Cell::new(TextRenderingMode::default())),
                actions: Rc::new(ActionRegistry::default()),
                pending_updates: 0,
                drag: DragState::default(),
                file_system,
                image_decoder,
                #[cfg(feature = "profiler")]
                foreground_journal,
                #[cfg(all(feature = "profiler", not(target_family = "wasm")))]
                hang_monitor: None,
                svg_renderer: SvgRenderer::new(asset_source.clone(), text_system),
                loading_assets: Default::default(),
                asset_source,
                http_client,
                globals_by_type: Default::default(),
                entities,
                new_entity_observers: SubscriberSet::new(),
                windows: SlotMap::with_key(),
                window_update_stack: Vec::new(),
                window_handles: FxHashMap::default(),
                focus_handles: FocusRegistry::default(),
                keymap: Rc::new(RefCell::new(Keymap::default())),
                menus: RefCell::new(None),
                keyboard_layout,
                keyboard_mapper,
                global_action_listeners: Default::default(),
                pending_effects: VecDeque::new(),
                pending_notifications: FxHashSet::default(),
                pending_global_notifications: Default::default(),
                observers: SubscriberSet::new(),
                tracked_entities: FxHashMap::default(),
                window_invalidators_by_entity: FxHashMap::default(),
                current_window_by_entity: FxHashMap::default(),
                event_listeners: SubscriberSet::new(),
                release_listeners: SubscriberSet::new(),
                keystroke_observers: SingleSubscriberSet::new(),
                keystroke_interceptors: SingleSubscriberSet::new(),
                keyboard_layout_observers: SingleSubscriberSet::new(),
                text_scale_factor_observers: SingleSubscriberSet::new(),
                missing_glyph_callback: Rc::default(),
                thermal_state_observers: SingleSubscriberSet::new(),
                display_observers: SingleSubscriberSet::new(),
                displays: read_displays(platform.as_ref()),
                system_sleep_observers: SingleSubscriberSet::new(),
                system_wake_observers: SingleSubscriberSet::new(),
                app_lifecycle_observers: SingleSubscriberSet::new(),
                memory_warning_observers: SingleSubscriberSet::new(),
                global_observers: SubscriberSet::new(),
                quit_observers: SingleSubscriberSet::new(),
                restart_observers: SingleSubscriberSet::new(),
                restart_path: None,
                restart_arguments,
                window_closed_observers: SingleSubscriberSet::new(),
                layout_id_buffer: Default::default(),
                propagate_event: true,
                prompt_builder: Some(PromptBuilder::Default),
                #[cfg(any(feature = "inspector", debug_assertions))]
                inspector_renderer: None,
                #[cfg(any(feature = "inspector", debug_assertions))]
                inspector_element_registry: InspectorElementRegistry::default(),
                quit_mode,
                cursor_hide_mode: CursorHideMode::default(),
                reduce_motion: false,
                synced_animation_epoch,
                power_mode,
                accessibility_force_disabled,

                #[cfg(any(test, feature = "test-support", debug_assertions))]
                name: None,
                element_arena: Rc::new(RefCell::new(Arena::new(1024 * 1024))),
                event_arena: Arena::new(1024 * 1024),

                #[cfg(any(test, gpui_leak_detection))]
                _ref_counts,
            })
        });

        init_app_menus(platform.as_ref(), &app);
        #[cfg_attr(not(target_os = "macos"), expect(deprecated))]
        app.update(SystemWindowTabController::init);
        #[cfg(feature = "profiler")]
        app.read(crate::profiler::journal::observe_power);

        if let Some(callback) = reopen.into_inner() {
            platform.on_reopen(app.callback(callback));
        }

        platform.on_keyboard_layout_change(app.callback(|cx| {
            cx.keyboard_layout = cx.platform.keyboard_layout();
            cx.keyboard_mapper = cx.keyboard_layout.mapper();
            cx.keyboard_layout_observers
                .clone()
                .retain(move |callback| (callback)(cx));
        }));

        platform.on_text_scale_factor_change(app.callback(|cx| {
            cx.text_scale_factor_observers
                .clone()
                .retain(move |callback| (callback)(cx));
        }));

        platform.on_thermal_state_change(app.callback(|cx| {
            cx.thermal_state_observers
                .clone()
                .retain(move |callback| (callback)(cx));
        }));

        platform.on_displays_changed(app.callback(App::displays_changed));

        platform.on_system_sleep(app.callback(|cx| {
            cx.system_sleep_observers
                .clone()
                .retain(move |callback| (callback)(cx));
        }));

        platform.on_system_wake(app.callback(|cx| {
            cx.system_wake_observers
                .clone()
                .retain(move |callback| (callback)(cx));
        }));

        platform.on_app_lifecycle(Box::new({
            let app = Rc::downgrade(&app);
            move |phase| {
                if let Some(app) = app.upgrade() {
                    app.update(|cx| {
                        cx.app_lifecycle_observers
                            .clone()
                            .retain(|callback| callback(phase, cx));
                    });
                }
            }
        }));

        platform.on_memory_warning(app.callback(|cx| {
            cx.memory_warning_observers
                .clone()
                .retain(|callback| callback(cx));
        }));

        platform.on_power_mode_change(app.callback(|cx| {
            cx.power_mode = cx.platform.power_mode();
        }));

        platform.on_quit(Box::new({
            let cx = Rc::downgrade(&app);
            move || cx.upgrade().is_none_or(|app| app.try_shutdown())
        }));

        app
    }

    #[doc(hidden)]
    pub fn ref_counts_drop_handle(&self) -> impl Sized + use<> {
        self.entities.ref_counts_drop_handle()
    }

    /// Captures a snapshot of all entities that currently have alive handles.
    ///
    /// The returned [`LeakDetectorSnapshot`] can later be passed to
    /// [`assert_no_new_leaks`](Self::assert_no_new_leaks) to verify that no
    /// entities created after the snapshot are still alive.
    #[cfg(any(test, gpui_leak_detection))]
    pub fn leak_detector_snapshot(&self) -> LeakDetectorSnapshot {
        self.entities.leak_detector_snapshot()
    }

    /// Asserts that no entities created after `snapshot` still have alive handles.
    ///
    /// Entities that were already tracked at the time of the snapshot are ignored,
    /// even if they still have handles. Only *new* entities (those whose
    /// `EntityId` was not present in the snapshot) are considered leaks.
    ///
    /// # Panics
    ///
    /// Panics if any new entity handles exist. The panic message lists every
    /// leaked entity with its type name, and includes allocation-site backtraces
    /// when `LEAK_BACKTRACE` is set.
    #[cfg(any(test, gpui_leak_detection))]
    pub fn assert_no_new_leaks(&self, snapshot: &LeakDetectorSnapshot) {
        self.entities.assert_no_new_leaks(snapshot)
    }

    /// Without leak detection compiled in, this records nothing.
    #[cfg(all(feature = "test-support", not(any(test, gpui_leak_detection))))]
    pub fn leak_detector_snapshot(&self) -> LeakDetectorSnapshot {
        LeakDetectorSnapshot::default()
    }

    /// Without leak detection compiled in, this checks nothing. Set
    /// `GPUI_LEAK_DETECTION` when building to enable it.
    #[cfg(all(feature = "test-support", not(any(test, gpui_leak_detection))))]
    pub fn assert_no_new_leaks(&self, _snapshot: &LeakDetectorSnapshot) {}

    /// Quit the application gracefully.
    ///
    /// Native applications give handlers registered with [`Context::on_app_quit`]
    /// [`SHUTDOWN_TIMEOUT`] to complete. WebAssembly runs them asynchronously as best-effort cleanup
    /// because its event-loop thread cannot block.
    pub fn shutdown(&mut self) {
        // Requested first so the final hang poll overlaps with the quit
        // handlers. It's awaited alongside them, within `SHUTDOWN_TIMEOUT`.
        #[cfg(all(feature = "profiler", not(target_family = "wasm")))]
        let hang_monitor_flush = self
            .hang_monitor
            .as_ref()
            .and_then(|hang_monitor| hang_monitor.request_flush());

        let mut futures: Vec<LocalBoxFuture<'static, ()>> = Vec::new();

        for observer in self.quit_observers.remove() {
            futures.push(observer(self));
        }

        #[cfg(all(feature = "profiler", not(target_family = "wasm")))]
        if let Some(flushed) = hang_monitor_flush {
            futures.push(
                async move {
                    if flushed.await.is_err() {
                        log::warn!("hang monitor exited before flushing");
                    }
                }
                .boxed_local(),
            );
        }

        self.windows.clear();
        self.window_handles.clear();
        self.flush_effects();
        self.resources.quitting.set(true);
        let _quitting = DropGuard::new(&self.resources.quitting, |quitting| quitting.set(false));

        let futures = futures::future::join_all(futures);
        #[cfg(not(target_family = "wasm"))]
        if self
            .resources
            .foreground_executor
            .block_with_timeout(SHUTDOWN_TIMEOUT, futures)
            .is_err()
        {
            log::error!("timed out waiting on app_will_quit");
        }
        #[cfg(target_family = "wasm")]
        self.resources.foreground_executor.spawn(futures).detach();
    }

    /// Get the id of the current keyboard layout
    pub fn keyboard_layout(&self) -> &dyn PlatformKeyboardLayout {
        self.keyboard_layout.as_ref()
    }

    /// Get the current keyboard mapper.
    pub fn keyboard_mapper(&self) -> &Rc<dyn PlatformKeyboardMapper> {
        &self.keyboard_mapper
    }

    /// Invokes a handler when the current keyboard layout changes
    pub fn on_keyboard_layout_change<F>(&self, mut callback: F) -> Subscription
    where
        F: 'static + FnMut(&mut App),
    {
        self.keyboard_layout_observers.insert(Box::new(move |cx| {
            callback(cx);
            true
        }))
    }

    /// Invokes a handler when the text scale factor changes
    pub fn on_text_scale_factor_change<F>(&self, mut callback: F) -> Subscription
    where
        F: 'static + FnMut(&mut App),
    {
        self.text_scale_factor_observers.insert(Box::new(move |cx| {
            callback(cx);
            true
        }))
    }

    /// Gracefully quit the application via the platform's standard routine.
    pub fn quit(&self) {
        self.platform.quit();
    }

    /// Switches the platform between headless and windowed modes.
    ///
    /// On Linux and Windows, headless means no display server or GPU: windows opened afterwards
    /// lay out and run frames on a timer but show nothing and receive no input from the system.
    /// Use [`Window::dispatch_event`] to send them input. Windowed, the platform connects to the
    /// display server the environment names, or to the GPU. A Windows app that asked for windows
    /// but can't show them starts headless, and opening one fails until it requests headless mode
    /// here. On macOS, the modes set the [`crate::ActivationPolicy`]: headless is
    /// `Accessory` (no Dock icon or menu bar) and windowed is `Regular`. Switching to windowed
    /// doesn't activate the app: call [`App::activate`] for that.
    ///
    /// The returned task resolves once the switch has been applied. It fails if the platform is
    /// already in the requested mode (switching to another display server means going headless
    /// first), if the platform doesn't allow the mode or can't switch at all, if any window is
    /// open (a window belongs to the display server that opened it), or if the display server
    /// can't be reached.
    pub fn request_windowing(&self, request: WindowingRequest) -> Task<anyhow::Result<()>> {
        if !self.windows.is_empty() {
            return Task::ready(Err(anyhow::anyhow!(
                "cannot switch windowing modes while windows are open"
            )));
        }
        self.platform.request_windowing(request)
    }

    /// The environment of the display server the platform is connected to, or `None` while
    /// headless. Its activation token is always unset, since the connection has used it.
    ///
    /// Programs an app launches inherit this process's environment, which may name another
    /// graphical session, or none if the app started headless. Pass them this one with
    /// [`GraphicalEnvironment::apply_to`](crate::GraphicalEnvironment::apply_to).
    ///
    /// On macOS, the environment carries nothing, and this is `None` while the activation
    /// policy is `Accessory`. Always `None` on platforms that can't switch windowing modes.
    pub fn graphical_environment(&self) -> Option<crate::GraphicalEnvironment> {
        self.platform.graphical_environment()
    }

    /// Returns the current policy for hiding the cursor in response to
    /// keyboard input.
    pub fn cursor_hide_mode(&self) -> CursorHideMode {
        self.cursor_hide_mode
    }

    /// Sets the policy controlling when GPUI hides the cursor in response
    /// to keyboard input.
    pub fn set_cursor_hide_mode(&mut self, mode: CursorHideMode) {
        self.cursor_hide_mode = mode;
    }

    /// Returns whether the cursor is currently visible according to the
    /// platform. This will report `false` after a keyboard input has hidden
    /// the cursor and the user has not yet moved the mouse to restore it.
    ///
    /// See [`App::set_cursor_hide_mode`].
    pub fn is_cursor_visible(&self) -> bool {
        self.platform.is_cursor_visible()
    }

    /// Hides the OS cursor until the mouse next moves. Fullscreen stages call
    /// this as their chrome fades out; any pointer motion brings it back.
    pub fn hide_cursor(&self) {
        self.platform.hide_cursor_until_mouse_moves();
    }

    /// Brings back a cursor that [`App::hide_cursor`] hid, for a stage that wakes on a click
    /// rather than on motion.
    pub fn show_cursor(&self) {
        self.platform.show_cursor();
    }

    /// Returns whether non-essential animations (e.g. loading spinners) should
    /// be rendered in a static state instead of animating.
    pub fn reduce_motion(&self) -> bool {
        self.reduce_motion
    }

    /// Sets whether non-essential animations (e.g. loading spinners) should be
    /// rendered in a static state instead of animating.
    pub fn set_reduce_motion(&mut self, reduce_motion: bool) {
        if self.reduce_motion != reduce_motion {
            self.reduce_motion = reduce_motion;
            self.refresh_windows();
        }
    }

    /// Schedules all windows in the application to be redrawn. This can be called
    /// multiple times in an update cycle and still result in a single redraw.
    pub fn refresh_windows(&mut self) {
        self.pending_effects.push_back(Effect::RefreshWindows);
    }

    /// Returns whether a window's last frame read this entity without drawing it as a view.
    /// Notifying such an entity doesn't redraw the views that read it.
    ///
    /// A window being updated counts as a read without a view. A `false` result doesn't
    /// guarantee that notifying this entity redraws every cached view that read it.
    /// Notification marks every occurrence of the entity as a view and all its ancestors
    /// dirty, but not unrelated cached views that only read the entity.
    pub fn is_read_without_view(&self, entity_id: EntityId) -> bool {
        self.tracked_entities
            .iter()
            .filter(|(_, entities)| entities.contains(&entity_id))
            .any(|(window_id, _)| {
                let Some(Some(window)) = self.windows.get(*window_id) else {
                    return true;
                };
                !window.was_view_rendered(entity_id)
            })
    }

    #[inline(always)]
    pub(crate) fn update<R>(&mut self, update: impl FnOnce(&mut Self) -> R) -> R {
        self.start_update();
        let result = update(self);
        self.finish_update();
        result
    }

    fn start_update(&mut self) {
        self.pending_updates += 1;
    }

    #[inline(never)]
    fn finish_update(&mut self) {
        if self.pending_updates == 1 {
            self.flush_effects();
        }
        self.pending_updates -= 1;
    }

    /// Arrange a callback to be invoked when the given entity calls `notify` on its respective context.
    pub fn observe<W>(
        &mut self,
        entity: &Entity<W>,
        mut on_notify: impl FnMut(Entity<W>, &mut App) + 'static,
    ) -> Subscription
    where
        W: 'static,
    {
        let observed = entity.downgrade();
        self.new_observer(
            entity.entity_id(),
            Box::new(move |cx| {
                let Some(entity) = observed.upgrade() else {
                    return false;
                };
                on_notify(entity, cx);
                true
            }),
        )
    }

    pub(crate) fn detect_accessed_entities<R>(
        &mut self,
        callback: impl FnOnce(&mut App) -> R,
    ) -> (R, FxHashSet<EntityId>) {
        self.entities.push_access_scope();
        let result = callback(self);
        (result, self.entities.pop_access_scope())
    }

    pub(crate) fn clear_accessed_entities(&mut self) {
        self.entities.clear_accessed();
    }

    pub(crate) fn replay_accessed_entities(&mut self, entities: &FxHashSet<EntityId>) {
        self.entities.extend_accessed(entities.iter().copied());
    }

    pub(crate) fn record_frame_entity_accesses(
        &mut self,
        window_handle: AnyWindowHandle,
        invalidator: WindowInvalidator,
    ) {
        let entities = self.entities.take_accessed();
        let mut tracked_entities =
            std::mem::take(self.tracked_entities.entry(window_handle.id).or_default());
        // An entity the window read last frame and reads again keeps the invalidator it was
        // given then, which only its release takes away, so only the entities the window
        // stopped or started reading change.
        let mut changed = false;
        for entity in tracked_entities.iter() {
            if !entities.contains(entity) {
                changed = true;
                self.window_invalidators_by_entity
                    .entry(*entity)
                    .and_modify(|windows| {
                        windows.remove(&window_handle.id);
                    });
            }
        }
        for entity in entities.iter() {
            if !tracked_entities.contains(entity) {
                changed = true;
                self.window_invalidators_by_entity
                    .entry(*entity)
                    .or_default()
                    .insert(window_handle.id, invalidator.clone());
            }
            self.current_window_by_entity
                .insert(*entity, window_handle.id);
        }
        if changed {
            tracked_entities.clear();
            tracked_entities.extend(entities.iter().copied());
        }
        self.tracked_entities
            .insert(window_handle.id, tracked_entities);
        self.entities.restore_accessed(entities);
    }

    pub(crate) fn new_observer(&mut self, key: EntityId, value: Handler) -> Subscription {
        let (subscription, activate) = self.observers.insert_pending(key, value);
        self.defer(move |_| activate());
        subscription
    }

    /// Arrange for the given callback to be invoked whenever the given entity emits an event of a given type.
    /// The callback is provided a handle to the emitting entity and a reference to the emitted event.
    pub fn subscribe<T, Event>(
        &mut self,
        entity: &Entity<T>,
        mut on_event: impl FnMut(Entity<T>, &Event, &mut App) + 'static,
    ) -> Subscription
    where
        T: 'static + EventEmitter<Event>,
        Event: 'static,
    {
        let emitter = entity.downgrade();
        self.new_subscription(
            entity.entity_id(),
            (
                TypeId::of::<Event>(),
                Box::new(move |event, cx| {
                    let event = event.downcast_ref().expect("invalid event type");
                    let Some(entity) = emitter.upgrade() else {
                        return false;
                    };
                    on_event(entity, event, cx);
                    true
                }),
            ),
        )
    }

    pub(crate) fn new_subscription(
        &mut self,
        key: EntityId,
        value: (TypeId, Listener),
    ) -> Subscription {
        let (subscription, activate) = self.event_listeners.insert_pending(key, value);
        self.defer(move |_| activate());
        subscription
    }

    /// Returns handles to all open windows in the application.
    /// Each handle could be downcast to a handle typed for the root view of that window.
    /// To find all windows of a given type, you could filter on
    pub fn windows(&self) -> Vec<AnyWindowHandle> {
        self.windows
            .keys()
            .flat_map(|window_id| self.window_handles.get(&window_id).copied())
            .collect()
    }

    #[cfg(feature = "bench-support")]
    fn window_needs_present(&self, handle: AnyWindowHandle) -> bool {
        let window = self
            .windows
            .get(handle.window_id())
            .and_then(Option::as_deref)
            .expect("renderer session window must remain open");
        window.invalidator.is_dirty() || window.needs_present.get()
    }

    /// Returns the window handles ordered by their appearance on screen, front to back.
    ///
    /// The first window in the returned list is the active/topmost window of the application.
    ///
    /// This method returns None if the platform doesn't implement the method yet.
    pub fn window_stack(&self) -> Option<Vec<AnyWindowHandle>> {
        self.platform.window_stack()
    }

    /// Returns a handle to the window that is currently focused at the platform level, if one exists.
    pub fn active_window(&self) -> Option<AnyWindowHandle> {
        self.platform.active_window()
    }

    /// Returns the display containing the window that is currently focused at the platform level.
    pub fn active_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        let window_id = self.active_window()?.window_id();
        let display_id = if let Some(state) = self
            .window_update_stack
            .iter()
            .rev()
            .find(|state| state.window_id == window_id)
        {
            state.display_id
        } else {
            self.windows.get(window_id)?.as_ref()?.display_id()
        };
        self.find_display(display_id?)
    }

    pub(crate) fn sync_window_update_display(&mut self, window: &Window) {
        if let Some(state) = self
            .window_update_stack
            .iter_mut()
            .rev()
            .find(|state| state.window_id == window.handle.id)
        {
            state.display_id = window.display_id();
        }
    }

    /// Opens a new window with the given option and the root view returned by the given function.
    /// The function is invoked with a `Window`, which can be used to interact with window-specific
    /// functionality.
    ///
    /// Dropping a pending task cancels the request; dropping it after completion does not close
    /// the window.
    pub fn open_window<V: 'static + Render>(
        &mut self,
        options: crate::WindowOptions,
        build_root_view: impl FnOnce(&mut Window, &mut App) -> Entity<V> + 'static,
    ) -> Task<anyhow::Result<WindowHandle<V>>> {
        if self.resources.quitting.get() {
            return Task::ready(Err(AppAccessError::Quitting.into()));
        }
        self.spawn(async move |cx: &mut AsyncApp| {
            cx.try_update(|cx| cx.open_window_sync(options, build_root_view))?
        })
    }

    fn open_window_sync<V: 'static + Render>(
        &mut self,
        options: crate::WindowOptions,
        build_root_view: impl FnOnce(&mut Window, &mut App) -> Entity<V>,
    ) -> anyhow::Result<WindowHandle<V>> {
        if self.resources.quitting.get() {
            return Err(AppAccessError::Quitting.into());
        }
        self.update(|cx| {
            let id = cx.windows.insert(None);
            let handle = WindowHandle::new(id);
            match Window::new(handle.into(), options, cx) {
                Ok(mut window) => {
                    cx.window_update_stack.push(WindowUpdateEntry {
                        window_id: id,
                        display_id: window.display_id(),
                        pending_image_drops: Vec::new(),
                    });
                    let root_view = build_root_view(&mut window, cx);
                    if let Some(entry) = cx.window_update_stack.pop() {
                        for image in entry.pending_image_drops {
                            window.drop_image(image).log_err();
                        }
                    }
                    window.root.replace(root_view.into());
                    window.defer(cx, |window: &mut Window, cx| window.appearance_changed(cx));

                    // allow a window to draw at least once before returning
                    // this didn't cause any issues on non windows platforms as it seems we always won the race to on_request_frame
                    // on windows we quite frequently lose the race and return a window that has never rendered, which leads to a crash
                    // where DispatchTree::root_node_id asserts on empty nodes
                    let clear = window.draw(cx);
                    clear.clear(cx);

                    cx.window_handles.insert(id, window.handle);
                    cx.windows.get_mut(id).unwrap().replace(Box::new(window));
                    Ok(handle)
                }
                Err(e) => {
                    cx.windows.remove(id);
                    Err(e)
                }
            }
        })
    }

    /// Instructs the platform to activate the application by bringing it to the foreground.
    pub fn activate(&self, ignoring_other_apps: bool) {
        self.platform.activate(ignoring_other_apps);
    }

    /// Hide the application at the platform level.
    #[cfg(target_os = "macos")]
    pub fn hide(&self) {
        self.platform.hide();
    }

    /// Hide other applications at the platform level.
    #[cfg(target_os = "macos")]
    pub fn hide_other_apps(&self) {
        self.platform.hide_other_apps();
    }

    /// Unhide other applications at the platform level.
    #[cfg(target_os = "macos")]
    pub fn unhide_other_apps(&self) {
        self.platform.unhide_other_apps();
    }

    /// Returns the list of currently active displays.
    pub fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>> {
        self.platform.displays()
    }

    /// Returns the platform's primary display, if available.
    ///
    /// On Wayland, this always returns `None`, even when displays are connected.
    /// Use [`Window::display`] to query an existing window's display or
    /// [`Self::displays`] to enumerate the active displays.
    pub fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        self.platform.primary_display()
    }

    /// Returns the display with the given ID, if one exists.
    pub fn find_display(&self, id: DisplayId) -> Option<Rc<dyn PlatformDisplay>> {
        self.displays()
            .iter()
            .find(|display| display.id() == id)
            .cloned()
    }

    /// Returns a diagnostic snapshot of app, display, and window state.
    ///
    /// This is for inspecting a running app that is misbehaving in a way that
    /// is hard to reproduce. The layout is not stable and varies by platform;
    /// do not parse it for program logic. A window that is being updated when
    /// this is called is listed by ID only.
    pub fn debug_state(&self) -> serde_json::Value {
        let displays = self
            .platform
            .displays()
            .into_iter()
            .map(|display| {
                serde_json::json!({
                    "id": u64::from(display.id()),
                    "uuid": display.uuid().ok().map(|uuid| uuid.to_string()),
                    "bounds": display.bounds(),
                    "visible_bounds": display.visible_bounds(),
                    "refresh_interval_seconds": display
                        .refresh_interval()
                        .map(|interval| interval.as_secs_f64()),
                })
            })
            .collect::<Vec<_>>();
        let windows = self
            .windows
            .iter()
            .map(|(window_id, window)| match window {
                Some(window) => window.debug_state(),
                None => serde_json::json!({ "id": window_id.as_u64(), "updating": true }),
            })
            .collect::<Vec<_>>();
        serde_json::json!({
            "compositor": self.platform.compositor_name(),
            "thermal_state": format!("{:?}", self.platform.thermal_state()),
            "power_mode": {
                "cached": format!("{:?}", self.power_mode),
                "platform": format!("{:?}", self.platform.power_mode()),
            },
            "window_appearance": format!("{:?}", self.platform.window_appearance()),
            "cursor_visible": self.platform.is_cursor_visible(),
            "active_window_id": self
                .platform
                .active_window()
                .map(|handle| handle.window_id().as_u64()),
            "window_stack": self.platform.window_stack().map(|stack| {
                stack
                    .into_iter()
                    .map(|handle| handle.window_id().as_u64())
                    .collect::<Vec<_>>()
            }),
            "primary_display_id": self
                .platform
                .primary_display()
                .map(|display| u64::from(display.id())),
            "displays": displays,
            "windows": windows,
            "platform": self.platform.debug_state(),
        })
    }

    /// Returns the current thermal state of the system.
    pub fn thermal_state(&self) -> ThermalState {
        self.platform.thermal_state()
    }

    /// Prevents App Nap-style throttling while the returned guard is held.
    ///
    /// This does not prevent idle sleep. For background work, move the guard
    /// into the task so it stays alive until the task finishes.
    pub fn prevent_app_nap(&self, reason: &str) -> ActivityGuard {
        self.platform.prevent_app_nap(reason)
    }

    /// Prevents idle sleep while the returned guard is held.
    pub fn prevent_idle_sleep(&self, reason: &str) -> Task<Result<ActivityGuard>> {
        self.platform.prevent_idle_sleep(reason)
    }

    /// Invokes a handler when the thermal state changes
    pub fn on_thermal_state_change<F>(&self, mut callback: F) -> Subscription
    where
        F: 'static + FnMut(&mut App),
    {
        self.thermal_state_observers.insert(Box::new(move |cx| {
            callback(cx);
            true
        }))
    }

    /// Invokes a handler when the system is about to sleep.
    ///
    /// The platform gives the process only a short time before suspending, so
    /// handlers should record state or cancel work rather than start it. The
    /// handler is invoked asynchronously, so it may not run until after the
    /// system resumes, though always before the corresponding wake handler.
    pub fn on_system_sleep<F>(&self, mut callback: F) -> Subscription
    where
        F: 'static + FnMut(&mut App),
    {
        self.system_sleep_observers.insert(Box::new(move |cx| {
            callback(cx);
            true
        }))
    }

    pub(crate) fn displays_changed(&mut self) {
        let current = read_displays(self.platform.as_ref());
        let events = display_events(&self.displays, &current);
        self.displays = current;
        for event in &events {
            let DisplayEvent::Changed { id, .. } = *event else {
                continue;
            };
            for handle in self.windows() {
                self.update_window(handle, |_, window, cx| {
                    if window.display_id == Some(id) {
                        window.notify_display_observers(cx);
                    }
                })
                .log_err();
            }
        }
        for event in events {
            self.display_observers
                .clone()
                .retain(|callback| (callback)(event, self));
        }
    }

    pub(crate) fn knows_display(&self, id: DisplayId) -> bool {
        self.displays.contains_key(&id)
    }

    /// The refresh interval of a connected display, as of the platform's last
    /// display change notification.
    pub(crate) fn display_refresh_interval(&self, id: DisplayId) -> Option<Duration> {
        self.displays.get(&id)?.refresh_interval
    }

    /// Invokes a handler when a display is connected, disconnected, or its
    /// properties change.
    pub fn observe_displays<F>(&self, mut callback: F) -> Subscription
    where
        F: 'static + FnMut(DisplayEvent, &mut App),
    {
        self.display_observers.insert(Box::new(move |event, cx| {
            callback(event, cx);
            true
        }))
    }

    /// Invokes a handler when the system wakes from sleep.
    pub fn on_system_wake<F>(&self, mut callback: F) -> Subscription
    where
        F: 'static + FnMut(&mut App),
    {
        self.system_wake_observers.insert(Box::new(move |cx| {
            callback(cx);
            true
        }))
    }

    /// Observes OS-managed application lifecycle changes. Desktop platforms do not
    /// emit these events. On iOS these currently describe the single connected
    /// scene, not individual windows.
    ///
    /// Save important changes incrementally: neither disconnection nor quit is
    /// guaranteed before the system terminates a backgrounded application.
    /// Dropping the returned subscription removes the observer.
    pub fn on_app_lifecycle(
        &self,
        mut callback: impl FnMut(AppLifecyclePhase, &mut App) + 'static,
    ) -> Subscription {
        self.app_lifecycle_observers
            .insert(Box::new(move |phase, cx| {
                callback(phase, cx);
                true
            }))
    }

    /// Observes system memory-pressure warnings so applications can release
    /// expendable caches. Dropping the subscription removes the observer.
    pub fn on_memory_warning(&self, mut callback: impl FnMut(&mut App) + 'static) -> Subscription {
        self.memory_warning_observers.insert(Box::new(move |cx| {
            callback(cx);
            true
        }))
    }

    /// Returns the appearance of the application's windows.
    pub fn window_appearance(&self) -> WindowAppearance {
        self.platform.window_appearance()
    }

    /// Overrides the appearance (light/dark) applied to the app's windows, independent of
    /// the OS-wide setting. Pass `None` to clear the override and follow the system again.
    /// The current value is reported by [`App::window_appearance`].
    ///
    /// On macOS and Windows this updates the native window chrome of every window. Use this
    /// when the app uses a dark theme while the system is in light mode (or vice versa)
    /// so the window edges render to match the theme. While an appearance is forced,
    /// windows stop tracking system light/dark changes; pass `None` to resume following
    /// the system. On other platforms this is a no-op.
    pub fn set_window_appearance(&self, appearance: Option<WindowAppearance>) {
        self.platform.set_window_appearance(appearance);
    }

    /// Returns the window button layout configuration when supported.
    pub fn button_layout(&self) -> Option<WindowButtonLayout> {
        self.platform.button_layout()
    }

    /// Returns the factor by which text should be scaled, on top of the window's scale factor.
    pub fn text_scale_factor(&self) -> f32 {
        self.platform.text_scale_factor()
    }

    /// Reads data from the given clipboard.
    pub fn read_clipboard(&self, kind: ClipboardKind) -> Option<ClipboardItem> {
        self.platform.read_clipboard(kind)
    }

    /// Reads data from the given clipboard, resolving once the contents
    /// are available.
    ///
    /// Prefer this over [`App::read_clipboard`] in code that can await:
    /// on platforms where clipboard access is asynchronous and
    /// permission-gated (e.g. web), the synchronous read always returns
    /// `None` while this method performs a real read.
    pub fn read_clipboard_async(
        &self,
        kind: ClipboardKind,
    ) -> Task<Result<Option<ClipboardItem>, ClipboardReadError>> {
        self.platform.read_clipboard_async(kind)
    }

    /// Writes data to the given clipboard.
    pub fn write_clipboard(&self, kind: ClipboardKind, item: ClipboardItem) {
        self.platform.write_clipboard(kind, item)
    }

    /// Reads data from the platform clipboard.
    #[deprecated(
        since = "0.4.0",
        note = "use read_clipboard(ClipboardKind::Standard) instead"
    )]
    pub fn read_from_clipboard(&self) -> Option<ClipboardItem> {
        self.read_clipboard(ClipboardKind::Standard)
    }

    /// Reads data from the platform clipboard, resolving once the contents
    /// are available.
    #[deprecated(
        since = "0.4.0",
        note = "use read_clipboard_async(ClipboardKind::Standard) instead"
    )]
    pub fn read_from_clipboard_async(
        &self,
    ) -> Task<Result<Option<ClipboardItem>, ClipboardReadError>> {
        self.read_clipboard_async(ClipboardKind::Standard)
    }

    /// Sets the text rendering mode for the application.
    pub fn set_text_rendering_mode(&mut self, mode: TextRenderingMode) {
        self.text_rendering_mode.set(mode);
    }

    /// Returns the current text rendering mode for the application.
    pub fn text_rendering_mode(&self) -> TextRenderingMode {
        self.text_rendering_mode.get()
    }

    /// Returns the operating system's power mode, or [`PowerMode::Unknown`]
    /// when the platform cannot determine it.
    pub fn power_mode(&self) -> PowerMode {
        self.power_mode
    }

    /// Writes data to the platform clipboard.
    #[deprecated(
        since = "0.4.0",
        note = "use write_clipboard(ClipboardKind::Standard, item) instead"
    )]
    pub fn write_to_clipboard(&self, item: ClipboardItem) {
        self.write_clipboard(ClipboardKind::Standard, item)
    }

    /// Reads data from the primary selection buffer.
    /// Only available on Linux.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    #[deprecated(
        since = "0.4.0",
        note = "use read_clipboard(ClipboardKind::Primary) instead"
    )]
    pub fn read_from_primary(&self) -> Option<ClipboardItem> {
        self.read_clipboard(ClipboardKind::Primary)
    }

    /// Writes data to the primary selection buffer.
    /// Only available on Linux.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    #[deprecated(
        since = "0.4.0",
        note = "use write_clipboard(ClipboardKind::Primary, item) instead"
    )]
    pub fn write_to_primary(&self, item: ClipboardItem) {
        self.write_clipboard(ClipboardKind::Primary, item)
    }

    /// Reads data from macOS's "Find" pasteboard.
    #[cfg(target_os = "macos")]
    #[deprecated(
        since = "0.4.0",
        note = "use read_clipboard(ClipboardKind::Find) instead"
    )]
    pub fn read_from_find_pasteboard(&self) -> Option<ClipboardItem> {
        self.read_clipboard(ClipboardKind::Find)
    }

    /// Writes data to macOS's "Find" pasteboard.
    #[cfg(target_os = "macos")]
    #[deprecated(
        since = "0.4.0",
        note = "use write_clipboard(ClipboardKind::Find, item) instead"
    )]
    pub fn write_to_find_pasteboard(&self, item: ClipboardItem) {
        self.write_clipboard(ClipboardKind::Find, item)
    }

    /// Writes credentials to the platform keychain.
    ///
    /// Choose a stable, application-specific key such as `com.example.myapp:github.com`.
    /// GPUI does not add an application namespace. The key can be visible in the
    /// system credential manager, so do not include secrets in it.
    pub fn write_credentials(
        &self,
        key: &str,
        username: &str,
        password: &[u8],
    ) -> Task<Result<()>> {
        self.platform.write_credentials(key, username, password)
    }

    /// Atomically writes credentials unless an item with this key and username exists.
    /// Choose the key as for [`Self::write_credentials`].
    ///
    /// Returns `true` if written, or `false` if the existing item was left unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error if the credential store fails or the platform does not
    /// support atomic creation. Currently supported on macOS and iOS.
    pub fn write_credentials_if_not_exists(
        &self,
        key: &str,
        username: &str,
        password: &[u8],
    ) -> Task<Result<bool>> {
        self.platform
            .write_credentials_if_not_exists(key, username, password)
    }

    /// Reads credentials using the key supplied to [`Self::write_credentials`].
    pub fn read_credentials(&self, key: &str) -> Task<Result<Option<(String, Vec<u8>)>>> {
        self.platform.read_credentials(key)
    }

    /// Deletes credentials using the key supplied to [`Self::write_credentials`].
    pub fn delete_credentials(&self, key: &str) -> Task<Result<()>> {
        self.platform.delete_credentials(key)
    }

    /// Directs the platform's default browser to open the given URL.
    pub fn open_url(&self, url: &str) {
        self.platform.open_url(url);
    }

    /// Registers the given URL scheme (e.g. `myapp` for `myapp://` URLs) to be
    /// opened by the current app.
    ///
    /// On some platforms (e.g. macOS) you may be able to register URL schemes
    /// as part of app distribution, but this method exists to let you register
    /// schemes at runtime.
    pub fn register_url_scheme(&self, scheme: &str) -> Task<Result<()>> {
        self.platform.register_url_scheme(scheme)
    }

    /// Sets the application's process-wide identity and user-visible name.
    ///
    /// The identifier is used for platform identity mechanisms such as the
    /// Windows AppUserModelID. The name is used wherever the operating system
    /// presents the application to the user. Call this once, early in startup,
    /// before opening windows or posting notifications.
    pub fn set_app_identity(&self, identifier: &str, name: &str) {
        self.platform.set_app_identity(identifier, name);
    }

    /// Posts a notification to the operating system's notification center.
    ///
    /// Posting a notification whose [`SystemNotification::tag`] matches an
    /// earlier one replaces that notification where the platform supports it.
    /// No-op on platforms without notification support, or when delivery is
    /// unavailable (e.g. authorization was denied).
    pub fn show_system_notification(&self, notification: SystemNotification) {
        self.platform.show_system_notification(notification);
    }

    /// Removes the delivered or pending notification with this tag.
    ///
    /// Best-effort: some platforms cannot retract a notification once shown,
    /// in which case it ages out of the notification center on its own.
    /// The task completes after the platform calls return, not after any
    /// asynchronous work inside the operating system. Dropping it does not
    /// cancel dismissal.
    pub fn dismiss_system_notification(&self, tag: &str) -> Task<()> {
        self.platform.dismiss_system_notification(tag)
    }

    /// Registers the handler invoked when the user activates a system
    /// notification, either by clicking its body or one of its action
    /// buttons. Subsequent registrations replace the handler.
    pub fn on_system_notification_response<F>(&self, mut callback: F)
    where
        F: 'static + FnMut(SystemNotificationResponse, &mut App),
    {
        let this = self.this.clone();
        self.platform
            .on_system_notification_response(Box::new(move |response| {
                if let Some(app) = this.upgrade() {
                    app.update(|cx| callback(response, cx));
                }
            }));
    }

    /// Returns the full pathname of the current app bundle.
    ///
    /// Returns an error if the app is not being run from a bundle.
    pub fn app_path(&self) -> Result<PathBuf> {
        self.platform.app_path()
    }

    /// On Linux, returns the name of the compositor in use.
    ///
    /// Returns an empty string on other platforms.
    pub fn compositor_name(&self) -> &'static str {
        self.platform.compositor_name()
    }

    /// Returns the host OS and application target reported by the backend.
    pub fn platform_info(&self) -> crate::PlatformInfo {
        self.platform.platform_info()
    }

    /// Resolves a helper executable by filename in the application bundle.
    ///
    /// On Windows, Linux and FreeBSD this returns a path beside the running
    /// executable without checking for existence. Windows adds `.exe` if omitted.
    pub fn path_for_auxiliary_executable(&self, name: &str) -> Result<PathBuf> {
        self.platform.path_for_auxiliary_executable(name)
    }

    /// Displays a platform modal for selecting paths.
    ///
    /// When one or more paths are selected, they'll be relayed asynchronously via the returned oneshot channel.
    /// If cancelled, a `None` will be relayed instead.
    /// May return an error on Linux if the file picker couldn't be opened.
    pub fn prompt_for_paths(
        &self,
        options: PathPromptOptions,
    ) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>> {
        self.platform.prompt_for_paths(options)
    }

    /// Displays a platform modal for selecting a new path where a file can be saved.
    ///
    /// The provided directory will be used to set the initial location.
    /// When a path is selected, it is relayed asynchronously via the returned oneshot channel.
    /// If cancelled, a `None` will be relayed instead.
    /// May return an error on Linux if the file picker couldn't be opened.
    pub fn prompt_for_new_path(
        &self,
        directory: &Path,
        suggested_name: Option<&str>,
    ) -> oneshot::Receiver<Result<Option<PathBuf>>> {
        self.platform.prompt_for_new_path(directory, suggested_name)
    }

    /// Reveals the specified path at the platform level, such as in Finder on macOS.
    pub fn reveal_path(&self, path: &Path) {
        self.platform.reveal_path(path)
    }

    /// Opens the specified path with the system's default application.
    pub fn open_with_system(&self, path: &Path) {
        self.platform.open_with_system(path)
    }

    /// Returns whether the user has configured scrollbars to auto-hide at the platform level.
    pub fn should_auto_hide_scrollbars(&self) -> bool {
        self.platform.should_auto_hide_scrollbars()
    }

    /// Restarts the application.
    pub fn restart(&mut self) {
        self.restart_observers
            .clone()
            .retain(|observer| observer(self));
        self.platform.restart(
            self.restart_path.take(),
            std::mem::take(&mut self.restart_arguments),
        )
    }

    /// Sets the path to use when restarting the application.
    pub fn set_restart_path(&mut self, path: PathBuf) {
        self.restart_path = Some(path);
    }

    /// Sets the arguments to pass when restarting the application, replacing those configured at launch.
    pub fn set_restart_arguments(&mut self, arguments: Vec<OsString>) {
        self.restart_arguments = arguments;
    }

    /// Returns the filesystem used to load images and external SVGs from paths.
    pub(crate) fn file_system(&self) -> &Arc<dyn FileSystem> {
        &self.file_system
    }

    #[cfg(test)]
    pub(crate) fn set_file_system(&mut self, file_system: Arc<dyn FileSystem>) {
        self.file_system = file_system;
    }

    /// The raster decoder used for this application's image assets.
    pub fn image_decoder(&self) -> &Arc<dyn crate::ImageDecoder> {
        &self.image_decoder
    }

    /// Installs a raster decoder during test or benchmark setup.
    /// Call through the context's `update` before loading images. Existing cache
    /// entries and in-flight loads are not affected.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub fn set_image_decoder(&mut self, decoder: Arc<dyn crate::ImageDecoder>) {
        self.image_decoder = decoder;
    }

    /// Disables accessibility for subsequently created test windows.
    #[cfg(any(test, feature = "test-support"))]
    pub fn disable_accessibility(&mut self) {
        self.accessibility_force_disabled = true;
    }

    /// Names this application for test diagnostics.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_name(&mut self, name: &'static str) {
        self.name = Some(name);
    }

    /// Returns the HTTP client for the application.
    pub fn http_client(&self) -> Arc<dyn HttpClient> {
        self.http_client.clone()
    }

    /// Sets the HTTP client for the application.
    pub fn set_http_client(&mut self, new_client: Arc<dyn HttpClient>) {
        self.http_client = new_client;
    }

    /// Configures when the application should automatically quit.
    /// By default, [`QuitMode::Default`] is used.
    pub fn set_quit_mode(&mut self, mode: QuitMode) {
        self.quit_mode = mode;
    }

    /// Sets whether the application participates in the system's foreground UI.
    ///
    /// Only has an effect on macOS, where [`Self::request_windowing`] normally sets it. Use this
    /// for an accessory app that shows windows, such as a menu bar utility. It overrides the
    /// policy until the next [`Self::request_windowing`], and the app counts as headless while
    /// `Accessory`. After switching to [`crate::ActivationPolicy::Regular`], activate the app yourself
    /// with [`Self::activate`]; otherwise its menu bar may not appear until the app is
    /// reactivated.
    #[cfg(target_os = "macos")]
    pub fn set_activation_policy(&mut self, policy: crate::ActivationPolicy) {
        self.platform.set_activation_policy(policy);
    }

    /// Returns the SVG renderer used by the application.
    pub fn svg_renderer(&self) -> SvgRenderer {
        self.svg_renderer.clone()
    }

    pub(crate) fn push_effect(&mut self, effect: Effect) {
        match &effect {
            Effect::Notify { emitter } => {
                if !self.pending_notifications.insert(*emitter) {
                    return;
                }
            }
            Effect::NotifyGlobalObservers { global_type } => {
                if !self.pending_global_notifications.insert(*global_type) {
                    return;
                }
            }
            Effect::Emit { .. }
            | Effect::RefreshWindows
            | Effect::Defer { .. }
            | Effect::EntityCreated { .. } => {}
        };

        self.pending_effects.push_back(effect);
    }

    /// Called at the end of [`App::update`] to complete any side effects
    /// such as notifying observers, emitting events, etc. Effects can themselves
    /// cause effects, so we continue looping until all effects are processed.
    fn flush_effects(&mut self) {
        loop {
            self.release_dropped_entities();
            self.release_dropped_focus_handles();
            if let Some(effect) = self.pending_effects.pop_front() {
                match effect {
                    Effect::Notify { emitter } => {
                        self.apply_notify_effect(emitter);
                    }

                    Effect::Emit {
                        emitter,
                        event_type,
                        event,
                    } => self.apply_emit_effect(emitter, event_type, &*event),

                    Effect::RefreshWindows => {
                        self.apply_refresh_effect();
                    }

                    Effect::NotifyGlobalObservers { global_type } => {
                        self.apply_notify_global_observers_effect(global_type);
                    }

                    Effect::Defer { callback } => {
                        self.apply_defer_effect(callback);
                    }
                    Effect::EntityCreated {
                        entity,
                        tid,
                        window,
                    } => {
                        self.apply_entity_created_effect(entity, tid, window);
                    }
                }
            } else {
                for window in self.windows.values_mut().flatten() {
                    window.reap_dropped_images();
                    if window.invalidator.is_dirty()
                        || window.needs_present.get()
                        || !window.next_frame_callbacks.borrow().is_empty()
                    {
                        window.platform_window.schedule_frame();
                    }
                }

                self.event_arena.clear();
                break;
            }
        }
    }

    /// Repeatedly called during `flush_effects` to release any entities whose
    /// reference count has become zero. We invoke any release observers before dropping
    /// each entity.
    fn release_dropped_entities(&mut self) {
        loop {
            let dropped = self.entities.take_dropped();
            if dropped.is_empty() {
                break;
            }

            for (entity_id, mut entity) in dropped {
                self.observers.remove(&entity_id);
                self.event_listeners.remove(&entity_id);
                self.window_invalidators_by_entity.remove(&entity_id);
                self.current_window_by_entity.remove(&entity_id);
                for release_callback in self.release_listeners.remove(&entity_id) {
                    release_callback(entity.as_mut(), self);
                }
            }
        }
    }

    /// Repeatedly called during `flush_effects` to handle a focused handle being dropped.
    fn release_dropped_focus_handles(&mut self) {
        let dropped_handles = self.focus_handles.reclaim_dropped();
        if dropped_handles.is_empty() {
            return;
        }

        let windows = self
            .windows
            .values()
            .filter_map(|window| {
                let window = window.as_ref()?;
                window
                    .has_focus_in(&dropped_handles)
                    .then_some(window.handle)
            })
            .collect::<SmallVec<[_; 1]>>();

        for window_handle in windows {
            window_handle
                .update(self, |_, window, cx| window.blur(cx))
                .ok();
        }
    }

    fn apply_notify_effect(&mut self, emitter: EntityId) {
        self.pending_notifications.remove(&emitter);

        self.observers
            .clone()
            .retain(&emitter, |handler| handler(self));
    }

    fn apply_emit_effect(&mut self, emitter: EntityId, event_type: TypeId, event: &dyn Any) {
        self.event_listeners
            .clone()
            .retain(&emitter, |(stored_type, handler)| {
                if *stored_type == event_type {
                    handler(event, self)
                } else {
                    true
                }
            });
    }

    fn apply_refresh_effect(&mut self) {
        for window in self.windows.values_mut() {
            if let Some(window) = window.as_deref_mut() {
                window.invalidate_for_refresh();
            }
        }
    }

    fn apply_notify_global_observers_effect(&mut self, type_id: TypeId) {
        self.pending_global_notifications.remove(&type_id);
        self.global_observers
            .clone()
            .retain(&type_id, |observer| observer(self));
    }

    fn apply_defer_effect(&mut self, callback: Box<dyn FnOnce(&mut Self) + 'static>) {
        callback(self);
    }

    fn apply_entity_created_effect(
        &mut self,
        entity: AnyEntity,
        tid: TypeId,
        window: Option<WindowId>,
    ) {
        // Seed the entity's current window from its creation context so
        // `with_window` resolves correctly before the entity has ever been
        // rendered.
        if let Some(id) = window.filter(|id| self.windows.contains_key(*id)) {
            self.current_window_by_entity.insert(entity.entity_id(), id);
        }

        self.new_entity_observers.clone().retain(&tid, |observer| {
            self.with_creation_window(window, |mut window, cx| {
                observer(entity.clone(), &mut window, cx)
            });
            true
        });
    }

    /// Creation can outlive its window, including between insertion and observer delivery.
    fn with_creation_window<R>(
        &mut self,
        window: Option<WindowId>,
        update: impl FnOnce(Option<&mut Window>, &mut App) -> R,
    ) -> R {
        let Some(id) = window.filter(|id| self.windows.contains_key(*id)) else {
            return update(None, self);
        };
        self.update_window_id(id, |_, window, cx| update(Some(window), cx))
            .expect("creation window is already being updated")
    }

    /// Run `f` against the entity's *current* window — the most recently
    /// rendered window that referenced the entity, or its creation window if
    /// it has yet to be rendered. Returns `None` if the entity has no
    /// current window, or if that window has been closed, or if it is
    /// already on the update stack.
    #[inline(always)]
    pub fn with_window<R>(
        &mut self,
        entity_id: EntityId,
        f: impl FnOnce(&mut Window, &mut App) -> R,
    ) -> Option<R> {
        let window_id = *self.current_window_by_entity.get(&entity_id)?;
        self.update_window_id(window_id, |_, window, cx| f(window, cx))
            .ok()
    }

    fn ensure_window(&mut self, entity_id: EntityId, window: WindowId) {
        self.current_window_by_entity
            .entry(entity_id)
            .or_insert(window);
    }

    #[inline(always)]
    pub(crate) fn update_window_id<T, F>(&mut self, id: WindowId, update: F) -> Result<T>
    where
        F: FnOnce(AnyView, &mut Window, &mut App) -> T,
    {
        let mut update = Some(update);
        let mut result = None;
        self.update_window_erased(id, &mut |arguments| {
            if let Some((root_view, window, cx)) = arguments {
                result = Some(update.take().unwrap()(root_view, window, cx));
            } else {
                drop(update.take());
                drop(result.take());
            }
        });
        result.context("window not found")
    }

    /// Creates an `AsyncApp`, which can be cloned and has a static lifetime
    /// so it can be held across `await` points.
    pub fn to_async(&self) -> AsyncApp {
        self.resources.to_async(self.this.clone())
    }

    /// Obtains a reference to the executor, which can be used to spawn futures.
    pub fn background_executor(&self) -> &BackgroundExecutor {
        &self.resources.background_executor
    }

    /// Whether this app runs on the deterministic test scheduler. See
    /// [`BackgroundExecutor::is_test`].
    pub fn is_test(&self) -> bool {
        self.background_executor().is_test()
    }

    /// Obtains a reference to the executor, which can be used to spawn futures.
    pub fn foreground_executor(&self) -> &ForegroundExecutor {
        if self.resources.quitting.get() {
            panic!("Can't spawn on main thread after on_app_quit")
        };
        &self.resources.foreground_executor
    }

    /// Returns the foreground work journal for this app's foreground thread.
    /// Apps constructed on the same thread share the stream.
    #[cfg(feature = "profiler")]
    pub fn foreground_journal(&self) -> crate::profiler::journal::ForegroundJournal {
        self.foreground_journal.clone()
    }

    /// Starts detecting foreground hangs on a dedicated thread.
    ///
    /// Nothing is spawned unless the app calls this. The thread polls a
    /// detector over this app's foreground journal every `config.interval`
    /// and passes each poll's incidents, including empty polls, to `on_poll`
    /// on that thread. When the app quits, a final poll with
    /// [`HangMonitorPollReason::Flush`] runs during shutdown, concurrently
    /// with quit handlers and within [`SHUTDOWN_TIMEOUT`], so `on_poll` can
    /// deliver batched results.
    ///
    /// # Errors
    ///
    /// Fails if the monitor was already started or its thread can't be
    /// spawned.
    ///
    /// [`HangMonitorPollReason::Flush`]: crate::profiler::hang::HangMonitorPollReason::Flush
    #[cfg(all(feature = "profiler", not(target_family = "wasm")))]
    pub fn start_hang_monitor(
        &mut self,
        config: crate::profiler::hang::HangMonitorConfig,
        on_poll: impl FnMut(crate::profiler::hang::HangMonitorPoll) + Send + 'static,
    ) -> Result<(), crate::profiler::hang::HangMonitorError> {
        use crate::profiler::hang::{HangDetector, HangMonitor, HangMonitorError};

        if self.hang_monitor.is_some() {
            debug_assert!(false, "the hang monitor was started twice");
            return Err(HangMonitorError::AlreadyStarted);
        }
        let detector = HangDetector::new(
            self.foreground_journal(),
            config.threshold,
            config.frame_budget,
        );
        let monitor = HangMonitor::spawn(detector, config.interval, on_poll)
            .map_err(HangMonitorError::Spawn)?;
        self.hang_monitor = Some(monitor);
        Ok(())
    }

    /// Spawns the future returned by the given function on the main thread. The closure will be invoked
    /// with [AsyncApp], which allows the application state to be accessed across await points.
    #[track_caller]
    #[inline(always)]
    pub fn spawn<AsyncFn, R>(&self, f: AsyncFn) -> Task<R>
    where
        AsyncFn: AsyncFnOnce(&mut AsyncApp) -> R + 'static,
        R: 'static,
    {
        let mut cx = self.prepare_spawn();

        self.resources
            .foreground_executor
            .spawn_boxed(async move { f(&mut cx).await }.boxed_local())
    }

    /// Spawns the future returned by the given function on the main thread with
    /// the given priority. The closure will be invoked with [AsyncApp], which
    /// allows the application state to be accessed across await points.
    pub fn spawn_with_priority<AsyncFn, R>(&self, priority: Priority, f: AsyncFn) -> Task<R>
    where
        AsyncFn: AsyncFnOnce(&mut AsyncApp) -> R + 'static,
        R: 'static,
    {
        if self.resources.quitting.get() {
            debug_panic!("Can't spawn on main thread after on_app_quit")
        };

        let mut cx = self.to_async();

        self.resources
            .foreground_executor
            .spawn_with_priority(priority, async move { f(&mut cx).await }.boxed_local())
    }

    /// Schedules the given function to be run at the end of the current effect cycle, allowing entities
    /// that are currently on the stack to be returned to the app.
    pub fn defer(&mut self, f: impl FnOnce(&mut App) + 'static) {
        self.push_effect(Effect::Defer {
            callback: Box::new(f),
        });
    }

    /// Accessor for the application's asset source, which is provided when constructing the `App`.
    pub fn asset_source(&self) -> &Arc<dyn AssetSource> {
        &self.asset_source
    }

    #[cfg(feature = "bench-support")]
    fn set_asset_source(&mut self, source: Arc<dyn AssetSource>) {
        self.svg_renderer = SvgRenderer::new(source.clone(), self.text_system().clone());
        self.asset_source = source;
    }

    /// Accessor for the text system.
    pub fn text_system(&self) -> &Arc<TextSystem> {
        &self.resources.text_system
    }

    /// Validates a custom shader and registers it for painting with
    /// [`Window::paint_shader`]. Registering the same source again is cheap and returns the
    /// same shader. An invalid source is logged and returned as an error.
    pub fn register_shader(
        &mut self,
        source: crate::ShaderSource,
    ) -> Result<crate::Shader, crate::ShaderError> {
        crate::Shader::new(source)
    }

    /// Invokes a callback with grapheme clusters that exhausted font fallback.
    ///
    /// Registering a callback replaces the previous callback and enables missing-glyph
    /// detection. The callback runs on the foreground executor after shaping has
    /// released its internal locks. Dropping its subscription disables detection until
    /// another callback is registered.
    ///
    /// Reports are queued without blocking shaping, then deduplicated before delivery.
    /// The bounded queue can drop reports on overflow. Dropped reports may be reported
    /// again when the text is reshaped; no retry is scheduled automatically.
    pub fn on_missing_glyphs(
        &self,
        callback: impl FnMut(&[MissingGlyph], &mut App) + 'static,
    ) -> Subscription {
        let registration = self.missing_glyph_callback.replace(Box::new(callback));

        if let Some(mut receiver) = self.text_system().take_missing_glyph_receiver() {
            let callback = self.missing_glyph_callback.clone();
            self.spawn(async move |cx| {
                while let Ok(missing_glyphs) = receiver.recv().await {
                    cx.update(|cx| callback.invoke(&missing_glyphs, cx));
                }
            })
            .detach();
        }
        self.text_system().enable_missing_glyph_reporting();

        let callback = self.missing_glyph_callback.clone();
        let text_system = self.text_system().clone();
        Subscription::new(move || {
            if callback.remove(&registration) {
                text_system.disable_missing_glyph_reporting();
            }
        })
    }

    /// Check whether a global of the given type has been assigned.
    pub fn has_global<G: Global>(&self) -> bool {
        self.globals_by_type.contains_key(&TypeId::of::<G>())
    }

    /// Access the global of the given type. Panics if a global for that type has not been assigned.
    #[track_caller]
    pub fn global<G: Global>(&self) -> &G {
        self.globals_by_type
            .get(&TypeId::of::<G>())
            .map(|any_state| any_state.downcast_ref::<G>().unwrap())
            .unwrap_or_else(|| panic!("no state of type {} exists", type_name::<G>()))
    }

    /// Access the global of the given type if a value has been assigned.
    pub fn try_global<G: Global>(&self) -> Option<&G> {
        self.globals_by_type
            .get(&TypeId::of::<G>())
            .map(|any_state| any_state.downcast_ref::<G>().unwrap())
    }

    /// Access the global of the given type mutably. Panics if a global for that type has not been assigned.
    #[track_caller]
    pub fn global_mut<G: Global>(&mut self) -> &mut G {
        let global_type = TypeId::of::<G>();
        self.push_effect(Effect::NotifyGlobalObservers { global_type });
        self.globals_by_type
            .get_mut(&global_type)
            .and_then(|any_state| any_state.downcast_mut::<G>())
            .unwrap_or_else(|| panic!("no state of type {} exists", type_name::<G>()))
    }

    /// Access the global of the given type mutably. A default value is assigned if a global of this type has not
    /// yet been assigned.
    pub fn default_global<G: Global + Default>(&mut self) -> &mut G {
        let global_type = TypeId::of::<G>();
        self.push_effect(Effect::NotifyGlobalObservers { global_type });
        self.globals_by_type
            .entry(global_type)
            .or_insert_with(|| Box::<G>::default())
            .downcast_mut::<G>()
            .unwrap()
    }

    /// Sets the value of the global of the given type.
    pub fn set_global<G: Global>(&mut self, global: G) {
        let global_type = TypeId::of::<G>();
        self.push_effect(Effect::NotifyGlobalObservers { global_type });
        self.globals_by_type.insert(global_type, Box::new(global));
    }

    /// Clear all stored globals. Does not notify global observers.
    #[cfg(any(test, feature = "test-support"))]
    #[deprecated(
        since = "0.4.0",
        note = "use a fresh test application or remove individual globals with `App::remove_global`"
    )]
    pub fn clear_globals(&mut self) {
        self.globals_by_type.drain();
    }

    /// Removes the global of the given type and schedules its observers to run.
    /// Panics if the global is not set.
    pub fn remove_global<G: Global>(&mut self) -> G {
        let global_type = TypeId::of::<G>();
        self.push_effect(Effect::NotifyGlobalObservers { global_type });
        *self
            .globals_by_type
            .remove(&global_type)
            .unwrap_or_else(|| panic!("no global added for {}", type_name::<G>()))
            .downcast()
            .unwrap()
    }

    /// Register a callback to be invoked when a global of the given type is updated.
    pub fn observe_global<G: Global>(
        &mut self,
        mut f: impl FnMut(&mut Self) + 'static,
    ) -> Subscription {
        let (subscription, activate) = self.global_observers.insert_pending(
            TypeId::of::<G>(),
            Box::new(move |cx| {
                f(cx);
                true
            }),
        );
        self.defer(move |_| activate());
        subscription
    }

    /// Move the global of the given type to the stack.
    #[track_caller]
    pub(crate) fn lease_global<G: Global>(&mut self) -> GlobalLease<G> {
        GlobalLease::new(
            self.globals_by_type
                .remove(&TypeId::of::<G>())
                .with_context(|| format!("no global registered of type {}", type_name::<G>()))
                .unwrap(),
        )
    }

    /// Restore the global of the given type after it is moved to the stack.
    pub(crate) fn end_global_lease<G: Global>(&mut self, lease: GlobalLease<G>) {
        let global_type = TypeId::of::<G>();

        self.push_effect(Effect::NotifyGlobalObservers { global_type });
        self.globals_by_type.insert(global_type, lease.global);
    }

    pub(crate) fn new_entity_observer(
        &self,
        key: TypeId,
        value: NewEntityListener,
    ) -> Subscription {
        self.new_entity_observers.insert(key, value)
    }

    /// Observes entities of the specified type created with `new` or `insert_entity`.
    /// The insertion window is `None` for app-scoped creation or if it closed before delivery.
    pub fn observe_new<T: 'static>(
        &self,
        on_new: impl 'static + Fn(&mut T, Option<&mut Window>, &mut Context<T>),
    ) -> Subscription {
        self.new_entity_observer(
            TypeId::of::<T>(),
            Box::new(
                move |any_entity: AnyEntity, window: &mut Option<&mut Window>, cx: &mut App| {
                    any_entity
                        .downcast::<T>()
                        .unwrap()
                        .update(cx, |entity_state, cx| {
                            on_new(entity_state, window.as_deref_mut(), cx)
                        })
                },
            ),
        )
    }

    /// Observe the release of a entity. The callback is invoked after the entity
    /// has no more strong references but before it has been dropped.
    pub fn observe_release<T>(
        &self,
        handle: &Entity<T>,
        on_release: impl FnOnce(&mut T, &mut App) + 'static,
    ) -> Subscription
    where
        T: 'static,
    {
        self.release_listeners.insert(
            handle.entity_id(),
            Box::new(move |entity, cx| {
                let entity = entity.downcast_mut().expect("invalid entity type");
                on_release(entity, cx)
            }),
        )
    }

    /// Observe the release of a entity. The callback is invoked after the entity
    /// has no more strong references but before it has been dropped.
    pub fn observe_release_in<T>(
        &self,
        handle: &Entity<T>,
        window: &Window,
        on_release: impl FnOnce(&mut T, &mut Window, &mut App) + 'static,
    ) -> Subscription
    where
        T: 'static,
    {
        let window_handle = window.handle;
        self.observe_release(handle, move |entity, cx| {
            let _ = window_handle.update(cx, |_, window, cx| on_release(entity, window, cx));
        })
    }

    /// Register a callback to be invoked after a keystroke is resolved in any window,
    /// including the action that handled it, if any. Keystrokes consumed by an
    /// interceptor or raw keyboard event handler are not observed.
    /// Standalone modifiers are observed on release.
    pub fn observe_keystrokes(
        &mut self,
        mut f: impl FnMut(&KeystrokeEvent, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.keystroke_observers
            .insert(Box::new(move |event, window, cx| {
                f(event, window, cx);
                true
            }))
    }

    /// Register a callback to be invoked when a keystroke is received by the application
    /// in any window. Note that this fires _before_ all other action and event mechanisms have resolved
    /// unlike [`App::observe_keystrokes`] which fires after. This means that `cx.stop_propagation` calls
    /// within interceptors will prevent action dispatch
    pub fn intercept_keystrokes(
        &mut self,
        mut f: impl FnMut(&KeystrokeEvent, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.keystroke_interceptors
            .insert(Box::new(move |event, window, cx| {
                f(event, window, cx);
                true
            }))
    }

    /// Register key bindings.
    pub fn bind_keys(&mut self, bindings: impl IntoIterator<Item = KeyBinding>) {
        self.keymap.borrow_mut().add_bindings(bindings);
        self.pending_effects.push_back(Effect::RefreshWindows);
    }

    /// Clear all key bindings in the app.
    pub fn clear_key_bindings(&mut self) {
        self.keymap.borrow_mut().clear();
        self.pending_effects.push_back(Effect::RefreshWindows);
    }

    /// Get all key bindings in the app.
    pub fn key_bindings(&self) -> Rc<RefCell<Keymap>> {
        self.keymap.clone()
    }

    pub(crate) fn dispatch_keystroke_observers(
        &mut self,
        keystroke: &Keystroke,
        input_preference: InputPreference,
        action: Option<&dyn Action>,
        context_stack: Vec<KeyContext>,
        window: &mut Window,
    ) {
        self.keystroke_observers.clone().retain(|callback| {
            callback(
                &KeystrokeEvent {
                    keystroke: keystroke.clone(),
                    input_preference,
                    action: action.map(|action| action.boxed_clone()),
                    context_stack: context_stack.clone(),
                },
                window,
                self,
            )
        });
    }

    pub(crate) fn dispatch_keystroke_interceptors(
        &mut self,
        keystroke: &Keystroke,
        input_preference: InputPreference,
        context_stack: Vec<KeyContext>,
        window: &mut Window,
    ) {
        self.keystroke_interceptors.clone().retain(|callback| {
            callback(
                &KeystrokeEvent {
                    keystroke: keystroke.clone(),
                    input_preference,
                    action: None,
                    context_stack: context_stack.clone(),
                },
                window,
                self,
            )
        });
    }

    pub(crate) fn is_propagating(&self) -> bool {
        self.propagate_event
    }

    /// Event handlers propagate events by default. Call this method to stop dispatching to
    /// event handlers with a lower z-index (mouse) or higher in the tree (keyboard). This is
    /// the opposite of [`Self::propagate`]. It's also possible to cancel a call to [`Self::propagate`] by
    /// calling this method before effects are flushed.
    pub fn stop_propagation(&mut self) {
        self.propagate_event = false;
    }

    /// Action handlers stop propagation by default during the bubble phase of action dispatch
    /// dispatching to action handlers higher in the element tree. This is the opposite of
    /// [`Self::stop_propagation`]. It's also possible to cancel a call to [`Self::stop_propagation`] by calling
    /// this method before effects are flushed.
    pub fn propagate(&mut self) {
        self.propagate_event = true;
    }

    /// Build an action from some arbitrary data, typically a keymap entry.
    pub fn build_action(
        &self,
        name: &str,
        data: Option<serde_json::Value>,
    ) -> std::result::Result<Box<dyn Action>, ActionBuildError> {
        self.actions.build_action(name, data)
    }

    /// Get all action names that have been registered. Note that registration only allows for
    /// actions to be built dynamically, and is unrelated to binding actions in the element tree.
    pub fn all_action_names(&self) -> &[&'static str] {
        self.actions.all_action_names()
    }

    /// Returns key bindings that invoke the given action on the currently focused element, without
    /// checking context. Bindings are returned in the order they were added. For display, the last
    /// binding should take precedence.
    pub fn all_bindings_for_input(&self, input: &[Keystroke]) -> Vec<KeyBinding> {
        RefCell::borrow(&self.keymap).all_bindings_for_input(input)
    }

    /// Get all non-internal actions that have been registered, along with their schemas.
    pub fn action_schemas(
        &self,
        generator: &mut schemars::SchemaGenerator,
    ) -> Vec<(&'static str, Option<schemars::Schema>)> {
        self.actions.action_schemas(generator)
    }

    /// Get the schema for a specific action by name.
    /// Returns `None` if the action is not found.
    /// Returns `Some(None)` if the action exists but has no schema.
    /// Returns `Some(Some(schema))` if the action exists and has a schema.
    pub fn action_schema_by_name(
        &self,
        name: &str,
        generator: &mut schemars::SchemaGenerator,
    ) -> Option<Option<schemars::Schema>> {
        self.actions.action_schema_by_name(name, generator)
    }

    /// Get a map from a deprecated action name to the canonical name.
    pub fn deprecated_actions_to_preferred_actions(
        &self,
    ) -> &FxHashMap<&'static str, &'static str> {
        self.actions.deprecated_aliases()
    }

    /// Get a map from an action name to the deprecation messages.
    pub fn action_deprecation_messages(&self) -> &FxHashMap<&'static str, &'static str> {
        self.actions.deprecation_messages()
    }

    /// Get a map from an action name to the documentation.
    pub fn action_documentation(&self) -> &FxHashMap<&'static str, &'static str> {
        self.actions.documentation()
    }

    /// Register a callback to be invoked when the application is about to quit.
    /// It is not possible to cancel the quit event at this point.
    pub fn on_app_quit<Fut>(
        &self,
        mut on_quit: impl FnMut(&mut App) -> Fut + 'static,
    ) -> Subscription
    where
        Fut: 'static + Future<Output = ()>,
    {
        self.quit_observers.insert(Box::new(move |cx| {
            let future = on_quit(cx);
            future.boxed_local()
        }))
    }

    /// Register a callback to be invoked when the application is about to restart.
    ///
    /// These callbacks are called before any `on_app_quit` callbacks.
    pub fn on_app_restart(&self, mut on_restart: impl 'static + FnMut(&mut App)) -> Subscription {
        self.restart_observers.insert(Box::new(move |cx| {
            on_restart(cx);
            true
        }))
    }

    /// Register a callback to be invoked when a window is closed
    /// The window is no longer accessible at the point this callback is invoked.
    pub fn on_window_closed(
        &self,
        on_closed: impl FnMut(&mut App, WindowId) + 'static,
    ) -> Subscription {
        self.window_closed_observers.insert(Box::new(on_closed))
    }

    pub(crate) fn clear_pending_keystrokes(&mut self) {
        for window in self.windows() {
            window
                .update(self, |_, window, cx| {
                    window.clear_pending_keystrokes(cx);
                })
                .ok();
        }
    }

    /// Sets the menu bar for this application. This will replace any existing menu bar.
    pub fn set_menus(&self, menus: impl IntoIterator<Item = Menu>) {
        let menus: Vec<Menu> = menus.into_iter().collect();
        self.platform.install_menus(&menus, &self.keymap.borrow());
        self.menus.replace(Some(menus));
    }

    /// Returns the last menu bar passed to [`Self::set_menus`], or `None` if never set.
    pub fn get_menus(&self) -> Option<Vec<Menu>> {
        self.menus.borrow().clone()
    }

    /// Sets the right click menu for the app icon in the dock
    pub fn set_dock_menu(&self, menus: Vec<MenuItem>) {
        self.platform.set_dock_menu(menus, &self.keymap.borrow())
    }

    /// Performs the action associated with the given dock menu item, only used on Windows for now.
    #[cfg(target_os = "windows")]
    pub fn perform_dock_menu_action(&self, action: usize) {
        self.platform.perform_dock_menu_action(action);
    }

    /// Adds a path to the application's recent documents where supported.
    /// The operating system controls how the list is ordered and displayed.
    pub fn add_recent_document(&self, path: &Path) {
        self.platform.add_recent_document(path);
    }

    /// Updates the jump list with the updated list of recent paths for the application, only used on Windows for now.
    /// Note that this also sets the dock menu on Windows.
    #[cfg(target_os = "windows")]
    pub fn update_jump_list(
        &self,
        menus: Vec<MenuItem>,
        entries: Vec<SmallVec<[PathBuf; 2]>>,
    ) -> Task<Vec<SmallVec<[PathBuf; 2]>>> {
        self.platform.update_jump_list(menus, entries)
    }

    /// Set the prompt renderer for GPUI. This will replace the default or platform specific
    /// prompts with this custom implementation.
    pub fn set_prompt_builder(
        &mut self,
        renderer: impl Fn(
            PromptLevel,
            &str,
            Option<&str>,
            &[PromptButton],
            PromptHandle,
            &mut Window,
            &mut App,
        ) -> RenderablePromptHandle
        + 'static,
    ) {
        self.prompt_builder = Some(PromptBuilder::Custom(Box::new(renderer)));
    }

    /// Reset the prompt builder to the default implementation.
    pub fn reset_prompt_builder(&mut self) {
        self.prompt_builder = Some(PromptBuilder::Default);
    }

    /// Remove an asset from GPUI's cache
    ///
    /// Views waiting for a pending load are notified, so they request the asset again.
    pub fn remove_asset<A: Asset>(&mut self, source: &A::Source) {
        let asset_id = (TypeId::of::<A>(), hash(source));
        let Some(entry) = self.loading_assets.remove(&asset_id) else {
            return;
        };
        let views = entry
            .downcast_ref::<CachedLoad<A::Output>>()
            .map(CachedLoad::take_waiting_views)
            .unwrap_or_default();
        if !views.is_empty() {
            // Deferred, because a notification during a draw does not schedule a frame.
            self.defer(move |cx| {
                for view in views {
                    cx.notify(view);
                }
            });
        }
    }

    /// Check whether an asset is present in GPUI's cache (loading or loaded),
    /// without fetching it.
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_asset<A: Asset>(&self, source: &A::Source) -> bool {
        let asset_id = (TypeId::of::<A>(), hash(source));
        self.loading_assets.contains_key(&asset_id)
    }

    /// Starts loading an uncached asset and returns its result once available.
    ///
    /// Pending loads and completed results are cached until [`Self::remove_asset`].
    /// This method does not subscribe a view to completion notifications.
    pub fn fetch_asset<A: Asset>(&mut self, source: &A::Source) -> Option<A::Output> {
        self.asset_entry::<A>(source).get()
    }

    pub(crate) fn asset_entry<A: Asset>(&mut self, source: &A::Source) -> &CachedLoad<A::Output> {
        let asset_id = (TypeId::of::<A>(), hash(source));
        if !self.loading_assets.contains_key(&asset_id) {
            let future = A::load(source.clone(), self);
            let entry = CachedLoad::new(future, self);
            self.loading_assets.insert(asset_id, Box::new(entry));
        }
        self.loading_assets
            .get(&asset_id)
            .and_then(|entry| entry.downcast_ref())
            .expect("asset cache entries are keyed by their asset type")
    }

    /// Obtain a new [`FocusHandle`], which allows you to track and manipulate the keyboard focus
    /// for elements rendered within this window.
    #[track_caller]
    pub fn focus_handle(&self) -> FocusHandle {
        self.focus_handles.allocate()
    }

    pub(crate) fn focus_handle_for_id(&self, id: FocusId) -> Option<FocusHandle> {
        self.focus_handles.get(id)
    }

    pub(crate) fn weak_focus_handle(&self, id: FocusId) -> WeakFocusHandle {
        self.focus_handles.weak(id)
    }

    /// Tell GPUI that an entity has changed and observers of it should be notified.
    pub fn notify(&mut self, entity_id: EntityId) {
        let window_invalidators = self
            .window_invalidators_by_entity
            .remove(&entity_id)
            .unwrap_or_default();

        // `window_invalidators_by_entity` is monotonic, so an entry alone
        // doesn't mean the window is currently rendering the entity. Filter
        // through `tracked_entities` to keep invalidation tight to windows
        // that actually display this entity right now.
        let live_invalidators: SmallVec<[WindowInvalidator; 2]> = window_invalidators
            .iter()
            .filter(|(window_id, _)| {
                self.tracked_entities
                    .get(window_id)
                    .is_some_and(|set| set.contains(&entity_id))
            })
            .map(|(_, invalidator)| invalidator.clone())
            .collect();

        if live_invalidators.is_empty() {
            if self.pending_notifications.insert(entity_id) {
                self.pending_effects
                    .push_back(Effect::Notify { emitter: entity_id });
            }
        } else {
            for invalidator in &live_invalidators {
                invalidator.invalidate_view(entity_id, self);
            }
        }

        // Keep an entry only while a window holds one. An empty entry for an entity that was
        // already released would never be removed.
        if !window_invalidators.is_empty() {
            self.window_invalidators_by_entity
                .insert(entity_id, window_invalidators);
        }
    }

    /// Whether `entity_id` has an entry in `window_invalidators_by_entity`.
    #[cfg(test)]
    pub(crate) fn has_window_invalidator_entry(&self, entity_id: EntityId) -> bool {
        self.window_invalidators_by_entity.contains_key(&entity_id)
    }

    /// Returns the name for this [`App`].
    #[cfg(any(test, feature = "test-support", debug_assertions))]
    pub fn get_name(&self) -> Option<&'static str> {
        self.name
    }

    /// Returns `true` if the platform file picker supports selecting a mix of files and directories.
    pub fn can_select_mixed_files_and_dirs(&self) -> bool {
        self.platform.can_select_mixed_files_and_dirs()
    }

    /// Removes an image from the sprite atlas on all windows.
    ///
    /// If the current window is being updated, it will be removed from `App.windows`, you can use `current_window` to specify the current window.
    /// This is a no-op if the image is not in the sprite atlas.
    pub fn drop_image(&mut self, image: Arc<RenderImage>, current_window: Option<&mut Window>) {
        for window in self.windows.values_mut().flatten() {
            window.drop_image(image.clone()).log_err();
        }

        let current_window_id = current_window.as_ref().map(|window| window.handle.id);
        for entry in &mut self.window_update_stack {
            if Some(entry.window_id) != current_window_id {
                entry.pending_image_drops.push(image.clone());
            }
        }

        if let Some(window) = current_window {
            window.drop_image(image).log_err();
        }
    }

    /// Sets the renderer for the inspector.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn set_inspector_renderer(&mut self, f: crate::InspectorRenderer) {
        self.inspector_renderer = Some(f);
    }

    /// Registers a renderer specific to an inspector state.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn register_inspector_element<T: 'static, R: crate::IntoElement, F>(
        &mut self,
        factory: impl 'static + Fn(&mut Window, &mut App) -> F,
    ) where
        F: 'static + FnMut(crate::InspectorElementId, &T, &mut Window, &mut App) -> R,
    {
        self.inspector_element_registry.register(factory);
    }

    /// Initializes gpui's default colors for the application.
    ///
    /// These colors can be accessed through `cx.default_colors()`.
    pub fn init_colors(&mut self) {
        self.set_global(GlobalColors(Arc::new(Colors::default())));
    }

    #[inline(never)]
    fn update_window_erased(
        &mut self,
        window_id: WindowId,
        update: &mut dyn FnMut(Option<(AnyView, &mut Window, &mut App)>),
    ) {
        self.update(|cx| {
            let Some(mut window) = cx.windows.get_mut(window_id).and_then(Option::take) else {
                update(None);
                return;
            };

            let root_view = window.root.clone().unwrap();

            cx.window_update_stack.push(WindowUpdateEntry {
                window_id: window.handle.id,
                display_id: window.display_id(),
                pending_image_drops: Vec::new(),
            });
            update(Some((root_view, &mut window, cx)));
            if let Some(entry) = cx.window_update_stack.pop() {
                for image in entry.pending_image_drops {
                    window.drop_image(image).log_err();
                }
            }
            fn trail(window_id: WindowId, window: Box<Window>, cx: &mut App) -> Option<()> {
                if window.removed {
                    cx.end_platform_drag(window_id);
                    cx.window_handles.remove(&window_id);
                    cx.windows.remove(window_id);
                    if let Some(tracked) = cx.tracked_entities.remove(&window_id) {
                        for entity_id in tracked {
                            if let Some(windows) =
                                cx.window_invalidators_by_entity.get_mut(&entity_id)
                            {
                                windows.remove(&window_id);
                            }
                            if cx.current_window_by_entity.get(&entity_id) == Some(&window_id) {
                                cx.current_window_by_entity.remove(&entity_id);
                            }
                        }
                    }

                    cx.window_closed_observers.clone().retain(|callback| {
                        callback(cx, window_id);
                        true
                    });

                    let quit_on_empty = match cx.quit_mode {
                        QuitMode::Explicit => false,
                        QuitMode::LastWindowClosed => true,
                        QuitMode::Default => cfg!(not(target_os = "macos")),
                    };

                    if quit_on_empty && cx.windows.is_empty() {
                        cx.quit();
                    }
                } else {
                    cx.windows.get_mut(window_id)?.replace(window);
                }
                Some(())
            }
            if trail(window_id, window, cx).is_none() {
                update(None);
            }
        });
    }

    #[inline(never)]
    fn update_entity_erased(
        &mut self,
        handle: &AnyEntity,
        entity_type: &str,
        update: &mut dyn FnMut(&mut dyn Any, &mut App),
    ) {
        let mut lease = self.entities.lease_erased(handle, entity_type);
        update(lease.entity.as_deref_mut().unwrap(), self);
        self.entities.end_lease_erased(handle.entity_id, lease);
    }

    #[inline(never)]
    #[track_caller]
    fn prepare_spawn(&self) -> AsyncApp {
        if self.resources.quitting.get() {
            debug_panic!("Can't spawn on main thread after on_app_quit")
        };
        self.to_async()
    }

    pub(super) fn reserve_entity_slot<T: 'static>(&mut self) -> Reservation<T> {
        Reservation(self.entities.reserve())
    }

    pub(super) fn insert_reserved_entity<T: 'static>(
        &mut self,
        reservation: Reservation<T>,
        build_entity: impl FnOnce(&mut Context<T>) -> T,
    ) -> Entity<T> {
        let slot = reservation.0;
        let handle = slot.clone();
        let entity = build_entity(&mut Context::new_context(self, slot.downgrade()));

        self.push_effect(Effect::EntityCreated {
            entity: handle.into_any(),
            tid: TypeId::of::<T>(),
            window: self.window_update_stack.last().map(|state| state.window_id),
        });

        self.entities.insert(slot, entity)
    }

    /// Updates the entity referenced by the given handle. The function is passed a mutable reference to the
    /// entity along with a `Context` for the entity.
    #[inline(always)]
    pub(super) fn update_leased_entity<T: 'static, R>(
        &mut self,
        handle: &Entity<T>,
        update: impl FnOnce(&mut T, &mut Context<T>) -> R,
    ) -> R {
        let mut update = Some(update);
        let mut result = None;
        self.update_entity_erased(handle, type_name::<T>(), &mut |entity, cx| {
            let value = update.take().unwrap()(
                entity.downcast_mut::<T>().unwrap(),
                &mut Context::new_context(cx, handle.downgrade()),
            );
            result = Some(value);
        });
        result.unwrap()
    }

    pub(super) fn window_root<T: 'static>(&self, window: &WindowHandle<T>) -> Result<Entity<T>> {
        let window = self
            .windows
            .get(window.id)
            .context("window not found")?
            .as_deref()
            .context("window is already on the stack")?;

        window
            .root
            .clone()
            .context("window has no root view")?
            .downcast::<T>()
            .map_err(|_| anyhow!("the type of the window's root view has changed"))
    }
}

impl AppContext for App {
    fn read_app<R>(&self, read: impl FnOnce(&App) -> R) -> R {
        read(self)
    }

    fn update_app<R>(&mut self, update: impl FnOnce(&mut App) -> R) -> R {
        self.update(update)
    }
}

/// These effects are processed at the end of each application update cycle.
pub(crate) enum Effect {
    Notify {
        emitter: EntityId,
    },
    Emit {
        emitter: EntityId,
        event_type: TypeId,
        event: ArenaBox<dyn Any>,
    },
    RefreshWindows,
    NotifyGlobalObservers {
        global_type: TypeId,
    },
    Defer {
        callback: Box<dyn FnOnce(&mut App) + 'static>,
    },
    EntityCreated {
        entity: AnyEntity,
        tid: TypeId,
        window: Option<WindowId>,
    },
}

impl std::fmt::Debug for Effect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Effect::Notify { emitter } => write!(f, "Notify({})", emitter),
            Effect::Emit { emitter, .. } => write!(f, "Emit({:?})", emitter),
            Effect::RefreshWindows => write!(f, "RefreshWindows"),
            Effect::NotifyGlobalObservers { global_type } => {
                write!(f, "NotifyGlobalObservers({:?})", global_type)
            }
            Effect::Defer { .. } => write!(f, "Defer(..)"),
            Effect::EntityCreated { entity, .. } => write!(f, "EntityCreated({:?})", entity),
        }
    }
}

/// Wraps a global variable value during `update_global` while the value has been moved to the stack.
pub(crate) struct GlobalLease<G: Global> {
    global: Box<dyn Any>,
    global_type: PhantomData<G>,
}

impl<G: Global> GlobalLease<G> {
    fn new(global: Box<dyn Any>) -> Self {
        GlobalLease {
            global,
            global_type: PhantomData,
        }
    }
}

impl<G: Global> Deref for GlobalLease<G> {
    type Target = G;

    fn deref(&self) -> &Self::Target {
        self.global.downcast_ref().unwrap()
    }
}

impl<G: Global> DerefMut for GlobalLease<G> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.global.downcast_mut().unwrap()
    }
}

/// Contains state associated with a tooltip. You'll only need this struct if you're implementing
/// tooltip behavior on a custom element. Otherwise, use [Div::tooltip](crate::Interactivity::tooltip).
#[derive(Clone)]
pub struct AnyTooltip {
    /// The view used to display the tooltip
    pub view: AnyView,

    /// The absolute position of the mouse when the tooltip was deployed.
    pub mouse_position: Point<Pixels>,

    /// Given the bounds of the tooltip, checks whether the tooltip should still be visible and
    /// updates its state accordingly. This is needed atop the hovered element's mouse move handler
    /// to handle the case where the element is not painted (e.g. via use of `visible_on_hover`).
    pub check_visible_and_update: Rc<dyn Fn(Bounds<Pixels>, &mut Window, &mut App) -> bool>,
}

/// Whether a keystroke should prefer character input or key bindings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InputPreference {
    /// Prefer typing text over triggering key bindings.
    CharacterInput,
    /// Dispatch key bindings normally, if any match.
    KeyBindings,
}

/// A keystroke event, and potentially the associated action
#[derive(Debug)]
pub struct KeystrokeEvent {
    /// The keystroke that occurred
    pub keystroke: Keystroke,

    /// Whether this keystroke should prefer character input or key bindings.
    /// This is [`InputPreference::CharacterInput`] when the platform prefers text for the key
    /// (e.g. AltGr on Windows) and the focused input accepts text. Interceptors still receive
    /// these keystrokes and can consume them.
    ///
    /// If the keystroke is part of a multi-stroke binding, it still waits as pending input
    /// even when this is [`InputPreference::CharacterInput`].
    pub input_preference: InputPreference,

    /// The action that was resolved for the keystroke, if any
    pub action: Option<Box<dyn Action>>,

    /// The context stack at the time
    pub context_stack: Vec<KeyContext>,
}

struct NullHttpClient;

impl HttpClient for NullHttpClient {
    fn send(
        &self,
        _req: http_client::Request<http_client::AsyncBody>,
    ) -> futures::future::BoxFuture<
        'static,
        anyhow::Result<http_client::Response<http_client::AsyncBody>>,
    > {
        async move {
            anyhow::bail!("No HttpClient available");
        }
        .boxed()
    }

    fn user_agent(&self) -> Option<&http_client::http::HeaderValue> {
        None
    }

    fn proxy(&self) -> Option<&Url> {
        None
    }
}

/// A mutable reference to an entity owned by GPUI
pub struct GpuiBorrow<'a, T> {
    guard: DropGuard<(Lease<T>, &'a mut App), fn((Lease<T>, &'a mut App))>,
}

impl<'a, T: 'static> GpuiBorrow<'a, T> {
    fn new(inner: &Entity<T>, app: &'a mut App) -> Self {
        app.start_update();
        let lease = app.entities.lease(inner);
        Self {
            guard: DropGuard::new((lease, app), |(lease, app)| {
                app.notify(lease.id);
                app.entities.end_lease(lease);
                app.finish_update();
            }),
        }
    }
}

impl<'a, T: 'static> std::borrow::Borrow<T> for GpuiBorrow<'a, T> {
    fn borrow(&self) -> &T {
        &self.guard.0
    }
}

impl<'a, T: 'static> std::borrow::BorrowMut<T> for GpuiBorrow<'a, T> {
    fn borrow_mut(&mut self) -> &mut T {
        &mut self.guard.0
    }
}

impl<'a, T: 'static> std::ops::Deref for GpuiBorrow<'a, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.guard.0
    }
}

impl<'a, T: 'static> std::ops::DerefMut for GpuiBorrow<'a, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard.0
    }
}

#[cfg(test)]
mod test {
    use std::{
        cell::{Cell, RefCell},
        ffi::OsString,
        path::PathBuf,
        rc::Rc,
    };

    #[cfg(unix)]
    use std::os::unix::ffi::OsStringExt;

    use crate::{
        AppAccessError, AppContext, ClipboardItem, ClipboardKind, Context, Empty,
        FallbackFontClass, IntoElement, MissingGlyph, Render, TestAppContext, Window,
        WindowOptions,
    };
    #[cfg(target_os = "macos")]
    use crate::{SystemWindowTab, SystemWindowTabController, WindowId};

    #[gpui::test]
    fn reserved_entities_use_the_insertion_window(cx: &mut TestAppContext) {
        struct Created;
        let first = cx.add_window(|_, _| Empty);
        let second = cx.add_window(|_, _| Empty);
        let observed = Rc::new(RefCell::new(Vec::new()));
        let _subscription = cx.read(|app| {
            let observed = observed.clone();
            app.observe_new::<Created>(move |_, window, cx| {
                observed
                    .borrow_mut()
                    .push((cx.entity_id(), window.map(|w| w.window_handle())));
            })
        });
        let reservation = first
            .update(cx, |_, _, cx| cx.reserve_entity::<Created>())
            .unwrap();
        let id = reservation.entity_id();
        assert!(observed.borrow().is_empty());
        let mut target = second
            .update(cx, |_, window, cx| window.to_async(cx))
            .unwrap();
        let entity = target.insert_entity(reservation, |_| Created);
        assert_eq!(entity.entity_id(), id);
        assert_eq!(observed.take(), [(id, Some(second.into()))]);
        assert_eq!(
            cx.with_window(id, |window, _| window.window_handle()),
            Some(second.into())
        );
    }

    #[gpui::test]
    fn nested_async_creation_inherits_the_window(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let mut target = window
            .update(cx, |_, window, cx| window.to_async(cx))
            .unwrap();
        let parent = target.new(|cx| cx.new(|_| ()));
        let child_id = parent.read_with(&target, |child, _| child.entity_id());
        assert_eq!(
            target.with_window(child_id, |window, _| window.window_handle()),
            Some(window.into())
        );
    }

    #[gpui::test]
    fn entity_creation_survives_window_close_before_delivery(cx: &mut TestAppContext) {
        struct Created(u32);
        let window = cx.add_window(|_, _| Empty);
        let observed = Rc::new(Cell::new(0));
        let _subscription = cx.read(|app| {
            let observed = observed.clone();
            app.observe_new::<Created>(move |_, window, _| {
                assert!(window.is_none());
                observed.set(observed.get() + 1);
            })
        });
        let mut closed = window
            .update(cx, |_, window, cx| {
                let target = window.to_async(cx);
                cx.new(|_| Created(1));
                window.remove_window();
                target
            })
            .unwrap();
        assert_eq!(observed.get(), 1);
        let reservation = closed.reserve_entity();
        let entity = closed.insert_entity(reservation, |_| Created(2));
        assert_eq!(observed.get(), 2);
        assert_eq!(entity.read_with(&closed, |created, _| created.0), 2);
        assert!(closed.with_window(entity.entity_id(), |_, _| ()).is_none());
    }

    #[cfg(target_os = "macos")]
    #[gpui::test]
    fn test_sync_tab_group_follows_platform_grouping(cx: &mut TestAppContext) {
        let first_window = cx.add_window(|_, _| Empty);
        let second_window = cx.add_window(|_, _| Empty);
        let first_id = first_window.window_id();
        let second_id = second_window.window_id();
        let first_tab = SystemWindowTab::new("first".into(), first_window.into());
        let second_tab = SystemWindowTab::new("second".into(), second_window.into());

        cx.update(|cx| {
            SystemWindowTabController::add_tab(cx, first_id, vec![first_tab.clone()]);
            SystemWindowTabController::add_tab(cx, second_id, vec![second_tab.clone()]);
            assert_eq!(
                cx.global::<SystemWindowTabController>().tab_groups().len(),
                2
            );

            SystemWindowTabController::sync_tab_group(
                cx,
                vec![first_tab.clone(), second_tab.clone()],
            );
            let controller = cx.global::<SystemWindowTabController>();
            assert_eq!(controller.tab_groups().len(), 1);
            let tab_ids: Vec<_> = controller
                .tabs(first_id)
                .expect("first window should be in a tab group")
                .iter()
                .map(|tab| tab.id)
                .collect();
            assert_eq!(tab_ids, vec![first_id, second_id]);

            SystemWindowTabController::sync_tab_group(
                cx,
                vec![first_tab.clone(), second_tab.clone()],
            );
            assert_eq!(
                cx.global::<SystemWindowTabController>().tab_groups().len(),
                1
            );

            SystemWindowTabController::sync_tab_group(cx, vec![second_tab.clone()]);
            let controller = cx.global::<SystemWindowTabController>();
            assert_eq!(controller.tab_groups().len(), 2);
            assert_eq!(controller.tabs(first_id).map(|tabs| tabs.len()), Some(1));
            assert_eq!(controller.tabs(second_id).map(|tabs| tabs.len()), Some(1));
        });
    }

    #[cfg(target_os = "macos")]
    fn tab_ids(controller: &SystemWindowTabController, id: WindowId) -> Vec<WindowId> {
        controller
            .tabs(id)
            .expect("window should be in a tab group")
            .iter()
            .map(|tab| tab.id)
            .collect()
    }

    #[cfg(target_os = "macos")]
    #[gpui::test]
    fn test_sync_tab_group_keeps_dragged_order(cx: &mut TestAppContext) {
        let first_window = cx.add_window(|_, _| Empty);
        let second_window = cx.add_window(|_, _| Empty);
        let third_window = cx.add_window(|_, _| Empty);
        let first_id = first_window.window_id();
        let second_id = second_window.window_id();
        let third_id = third_window.window_id();
        let first_tab = SystemWindowTab::new("first".into(), first_window.into());
        let second_tab = SystemWindowTab::new("second".into(), second_window.into());
        let third_tab = SystemWindowTab::new("third".into(), third_window.into());

        cx.update(|cx| {
            SystemWindowTabController::add_tab(cx, first_id, vec![first_tab.clone()]);
            SystemWindowTabController::add_tab(
                cx,
                second_id,
                vec![first_tab.clone(), second_tab.clone()],
            );
            SystemWindowTabController::update_tab_position(cx, second_id, 0);
            assert_eq!(
                tab_ids(cx.global::<SystemWindowTabController>(), first_id),
                vec![second_id, first_id]
            );

            // Dragging does not reorder the platform's tabs, so activation reports the old order.
            SystemWindowTabController::sync_tab_group(
                cx,
                vec![first_tab.clone(), second_tab.clone()],
            );
            assert_eq!(
                tab_ids(cx.global::<SystemWindowTabController>(), first_id),
                vec![second_id, first_id]
            );

            SystemWindowTabController::add_tab(cx, third_id, vec![third_tab.clone()]);
            SystemWindowTabController::sync_tab_group(
                cx,
                vec![first_tab.clone(), third_tab.clone(), second_tab.clone()],
            );
            let controller = cx.global::<SystemWindowTabController>();
            assert_eq!(controller.tab_groups().len(), 1);
            assert_eq!(
                tab_ids(controller, first_id),
                vec![second_id, third_id, first_id]
            );
        });
    }

    #[cfg(target_os = "macos")]
    #[gpui::test]
    fn test_add_tab_after_sync_keeps_existing_groups(cx: &mut TestAppContext) {
        let windows: Vec<_> = (0..4).map(|_| cx.add_window(|_, _| Empty)).collect();
        let ids: Vec<_> = windows.iter().map(|window| window.window_id()).collect();
        let tabs: Vec<_> = windows
            .iter()
            .enumerate()
            .map(|(ix, window)| SystemWindowTab::new(format!("tab {ix}").into(), (*window).into()))
            .collect();

        cx.update(|cx| {
            for (id, tab) in ids.iter().zip(&tabs).take(3) {
                SystemWindowTabController::add_tab(cx, *id, vec![tab.clone()]);
            }
            SystemWindowTabController::sync_tab_group(cx, vec![tabs[0].clone(), tabs[1].clone()]);
            SystemWindowTabController::add_tab(cx, ids[3], vec![tabs[3].clone()]);

            let controller = cx.global::<SystemWindowTabController>();
            assert_eq!(controller.tab_groups().len(), 3);
            assert_eq!(tab_ids(controller, ids[0]), vec![ids[0], ids[1]]);
            assert_eq!(tab_ids(controller, ids[2]), vec![ids[2]]);
            assert_eq!(tab_ids(controller, ids[3]), vec![ids[3]]);
        });
    }

    #[gpui::test]
    fn active_display_is_available_during_window_update(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        window
            .update(cx, |_, window, cx| {
                window.activate_window();
                let display = cx.active_display().expect("active window has a display");
                assert_eq!(Some(display.id()), window.display_id());
            })
            .expect("window exists");
    }

    #[cfg(not(target_family = "wasm"))]
    #[gpui::test(seeds(0, 584))]
    fn app_handle_access_during_shutdown(cx: &mut TestAppContext) {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let completed = Rc::new(Cell::new(false));
        let handle = cx.application_handle().clone();
        let window = cx.add_window(|_, _| Empty);
        let async_window = window
            .update(cx, |_, window, app| window.to_async(app))
            .unwrap();
        cx.update(|app| {
            let completed = completed.clone();
            app.on_app_quit(move |_| {
                let completed = completed.clone();
                let handle = handle.clone();
                let mut async_window = async_window.clone();
                async move {
                    let async_app = handle.to_async();
                    assert!(matches!(
                        handle.try_read(|_| unreachable!()),
                        Err(AppAccessError::Quitting)
                    ));
                    assert!(matches!(
                        async_app.try_update(|_| unreachable!()),
                        Err(AppAccessError::Quitting)
                    ));
                    for panic in [
                        catch_unwind(AssertUnwindSafe(|| handle.read(|_| ()))),
                        catch_unwind(AssertUnwindSafe(|| handle.update(|_| ()))),
                        catch_unwind(AssertUnwindSafe(|| async_app.read_app(|_| ()))),
                        catch_unwind(AssertUnwindSafe(|| async_app.update(|_| ()))),
                        catch_unwind(AssertUnwindSafe(|| {
                            async_window
                                .new::<()>(|_| panic!("shutdown must not run an entity builder"));
                        })),
                    ] {
                        let message = panic.expect_err("app access during shutdown must panic");
                        assert!(
                            message
                                .downcast_ref::<String>()
                                .unwrap()
                                .contains("app is quitting")
                        );
                    }
                    let request = async_app
                        .open_window::<Empty>(WindowOptions::default(), |_, _| {
                            panic!("shutdown must not run a new window builder")
                        });
                    assert!(matches!(
                        request.await.unwrap_err().downcast_ref(),
                        Some(AppAccessError::Quitting)
                    ));
                    completed.set(true);
                }
            })
            .detach();
        });
        cx.quit();
        cx.run_until_parked();
        assert!(completed.get());
        assert!(cx.windows().is_empty());
    }

    #[gpui::test]
    async fn app_handle_resources_do_not_borrow_or_keep_the_app_alive(cx: &TestAppContext) {
        let platform = crate::platform::TestPlatform::new(cx.foreground_executor().clone());
        let app = crate::Application::with_platform(platform).run_embedded(|_| {});
        let (weak, text, blocked, pending) = app.update(|cx| {
            let weak = app.to_async();
            let foreground = app.foreground_executor().as_ref();
            let app_foreground = cx.foreground_executor().as_ref();
            assert_eq!(foreground.session_id(), app_foreground.session_id());
            assert!(std::sync::Arc::ptr_eq(
                foreground.scheduler(),
                app_foreground.scheduler()
            ));
            assert!(std::sync::Arc::ptr_eq(
                app.background_executor().as_ref().scheduler(),
                cx.background_executor().as_ref().scheduler()
            ));
            assert!(std::sync::Arc::ptr_eq(app.text_system(), cx.text_system()));
            assert!(matches!(
                weak.try_read(|_| ()),
                Err(AppAccessError::Borrowed { .. })
            ));
            let text = std::sync::Arc::downgrade(app.text_system());
            let blocked = weak.open_window::<Empty>(WindowOptions::default(), |_, _| {
                panic!("conflicting borrow must not run a window builder")
            });
            let pending = cx.open_window::<Empty>(WindowOptions::default(), |_, _| {
                panic!("released app must not run a queued window builder")
            });
            (weak, text, blocked, pending)
        });
        app.try_read(|app| {
            weak.try_read(|nested| assert!(std::ptr::eq(app, nested)))
                .unwrap();
            assert!(matches!(
                weak.try_update(|_| unreachable!()),
                Err(AppAccessError::Borrowed { .. })
            ));
        })
        .unwrap();
        drop(app);
        assert!(text.upgrade().is_none());
        assert!(matches!(
            blocked.await.unwrap_err().downcast_ref(),
            Some(AppAccessError::Borrowed { .. })
        ));
        assert!(matches!(
            weak.try_read(|_| ()),
            Err(AppAccessError::Released)
        ));
        assert!(matches!(
            weak.try_update(|_| unreachable!()),
            Err(AppAccessError::Released)
        ));
        let request = weak.open_window::<Empty>(WindowOptions::default(), |_, _| {
            panic!("released app must not run a new window builder")
        });
        for error in [request.await.unwrap_err(), pending.await.unwrap_err()] {
            assert!(matches!(
                error.downcast_ref(),
                Some(AppAccessError::Released)
            ));
        }
    }

    #[gpui::test]
    fn app_borrow_diagnostics(cx: &mut TestAppContext) {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let app = cx.application_handle();
        let async_app = app.to_async();
        let first_line = line!() + 1;
        app.read(|_| {
            app.read(|_| {
                assert!(app.try_update(|_| ()).is_err());
                let attempted_line = line!() + 1;
                let panic = catch_unwind(AssertUnwindSafe(|| async_app.update(|_| ())));
                let message = *panic
                    .expect_err("conflicting borrow")
                    .downcast::<String>()
                    .unwrap();
                assert!(message.contains(&format!(
                    "mutable App borrow at {}:{attempted_line}:",
                    file!()
                )));
                assert!(message.contains(&format!(
                    "shared borrow group began at {}:{first_line}:",
                    file!()
                )));
            });
        });

        let origin_line = line!() + 1;
        app.update(|_| {
            assert!(app.try_read(|_| ()).is_err());
            let panic = catch_unwind(AssertUnwindSafe(|| app.read(|_| ())));
            let message = *panic
                .expect_err("conflicting borrow")
                .downcast::<String>()
                .unwrap();
            assert!(message.contains("attempted shared App borrow"));
            assert!(message.contains(&format!(
                "mutable borrow group began at {}:{origin_line}:",
                file!()
            )));
        });

        let next_line = line!() + 1;
        app.read(|_| {
            let error = app.try_update(|_| ()).unwrap_err();
            assert!(error.to_string().contains(&format!(
                "shared borrow group began at {}:{next_line}:",
                file!()
            )));
        });
    }

    struct RenderCounter(Rc<Cell<usize>>);

    impl Render for RenderCounter {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.0.set(self.0.get() + 1);
            Empty
        }
    }

    #[gpui::test]
    fn async_app_refresh_flushes_refresh_effect(cx: &mut TestAppContext) {
        let render_count = Rc::new(Cell::new(0));

        let window = cx.add_window({
            let render_count = render_count.clone();
            move |_, _| RenderCounter(render_count)
        });

        let platform_window = cx.platform().expect_window(window.into());
        cx.run_frame();
        cx.run_frame();
        assert!(!platform_window.frame_scheduled());
        let render_count_before_refresh = render_count.get();

        cx.to_async().refresh();
        assert!(platform_window.frame_scheduled());
        cx.to_async().refresh();
        assert_eq!(render_count.get(), render_count_before_refresh);
        cx.run_frame();
        assert_eq!(render_count.get(), render_count_before_refresh + 1);
    }

    #[gpui::test]
    fn missing_glyph_callbacks_follow_subscription_lifetime(cx: &mut TestAppContext) {
        let observed = Rc::new(RefCell::new(Vec::new()));
        let subscription = cx.update(|cx| {
            let observed = observed.clone();
            cx.on_missing_glyphs(move |missing_glyphs, _| {
                observed.borrow_mut().extend_from_slice(missing_glyphs);
            })
        });
        cx.update(|cx| {
            cx.text_system()
                .report_missing_glyphs_in_test(vec![missing_glyph("active")]);
        });
        cx.run_until_parked();
        assert_eq!(observed.borrow().as_slice(), &[missing_glyph("active")]);

        let second_observed = Rc::new(RefCell::new(Vec::new()));
        let second_subscription = cx.update(|cx| {
            let second_observed = second_observed.clone();
            cx.on_missing_glyphs(move |missing_glyphs, _| {
                second_observed
                    .borrow_mut()
                    .extend_from_slice(missing_glyphs);
            })
        });
        cx.update(|cx| {
            cx.text_system()
                .report_missing_glyphs_in_test(vec![missing_glyph("replacement")]);
        });
        cx.run_until_parked();
        assert_eq!(observed.borrow().as_slice(), &[missing_glyph("active")]);
        assert_eq!(
            second_observed.borrow().as_slice(),
            &[missing_glyph("replacement")]
        );

        drop(subscription);
        cx.update(|cx| {
            cx.text_system()
                .report_missing_glyphs_in_test(vec![missing_glyph("after old drop")]);
        });
        cx.run_until_parked();
        assert_eq!(
            second_observed.borrow().as_slice(),
            &[
                missing_glyph("replacement"),
                missing_glyph("after old drop")
            ]
        );

        drop(second_subscription);
        cx.update(|cx| {
            cx.text_system()
                .report_missing_glyphs_in_test(vec![missing_glyph("inactive")]);
        });
        cx.run_until_parked();
        assert_eq!(second_observed.borrow().len(), 2);
    }

    #[gpui::test]
    async fn callbacks_and_tasks_do_not_retain_their_owner(cx: &mut TestAppContext) {
        struct Source;
        impl crate::EventEmitter<u32> for Source {}

        let source = cx.new(|_| Source);
        let owner = cx.new(|_| 0u32);
        let (observation, subscription, task) = owner.update(cx, |_, cx| {
            let observation = cx.observe(&source, |count, _, _| *count += 1);
            let subscription = cx.subscribe(&source, |count, _, event, _| *count += *event);
            let listener = cx.listener(|_, _: &(), _, _| {});
            let task = cx.spawn(async move |owner, _| {
                assert!(owner.upgrade().is_none());
                drop(listener);
            });
            (observation, subscription, task)
        });

        source.update(cx, |_, cx| {
            cx.notify();
            cx.emit(10u32);
        });
        assert_eq!(owner.read_with(cx, |count, _| *count), 11);

        drop(owner);
        task.await;
        source.update(cx, |_, cx| {
            cx.notify();
            cx.emit(10u32);
        });
        drop((observation, subscription));
    }

    #[test]
    fn test_gpui_borrow() {
        let cx = TestAppContext::single();
        let observation_count = Rc::new(RefCell::new(0));

        let state = cx.update(|cx| {
            let state = cx.new(|_| false);
            cx.observe(&state, {
                let observation_count = observation_count.clone();
                move |_, _| {
                    let mut count = observation_count.borrow_mut();
                    *count += 1;
                }
            })
            .detach();

            state
        });

        cx.update(|cx| {
            // Calling this like this so that we don't clobber the borrow_mut above
            *std::borrow::BorrowMut::borrow_mut(&mut state.as_mut(cx)) = true;
        });

        cx.update(|cx| {
            state.write(cx, false);
        });

        assert_eq!(*observation_count.borrow(), 2);
    }

    #[test]
    fn test_restart_preserves_path_and_arguments() {
        #[cfg(unix)]
        let user_data_dir = OsString::from_vec(b"/tmp/app data/\xff".to_vec());
        #[cfg(not(unix))]
        let user_data_dir = OsString::from("C:\\app data");
        let arguments = vec![OsString::from("--user-data-dir"), user_data_dir];
        let restart_path = PathBuf::from("updated-app");
        let runtime = crate::test::new_runtime(0);
        let platform = crate::platform::TestPlatform::new(runtime.scheduler().foreground().into());
        let app = crate::Application::with_platform(platform.clone())
            .with_restart_arguments(arguments.clone())
            .run_embedded(|_| {});
        let mut restart = platform.expect_restart();

        app.update(|cx| {
            cx.set_restart_path(restart_path.clone());
            cx.restart();
        });

        let (path, restart_arguments) = restart
            .try_recv()
            .unwrap()
            .expect("restart was not requested");
        assert_eq!(path, Some(restart_path));
        assert_eq!(restart_arguments, arguments);
    }

    #[test]
    fn test_restart_arguments_can_be_set_after_launch() {
        let runtime = crate::test::new_runtime(0);
        let platform = crate::platform::TestPlatform::new(runtime.scheduler().foreground().into());
        let app = crate::Application::with_platform(platform.clone())
            .with_restart_arguments(vec![OsString::from("--launch-argument")])
            .run_embedded(|_| {});
        let arguments = vec![OsString::from("myapp://open-after-restart")];
        let mut restart = platform.expect_restart();

        app.update(|cx| {
            cx.set_restart_arguments(arguments.clone());
            cx.restart();
        });

        let (_, restart_arguments) = restart
            .try_recv()
            .unwrap()
            .expect("restart was not requested");
        assert_eq!(restart_arguments, arguments);
    }

    fn missing_glyph(grapheme: &'static str) -> MissingGlyph {
        MissingGlyph::new(grapheme.into(), FallbackFontClass::Proportional)
    }

    #[gpui::test]
    async fn clipboard_kinds_are_independent(cx: &mut TestAppContext) {
        let kinds = [
            ClipboardKind::Standard,
            #[cfg(any(target_os = "linux", target_os = "freebsd"))]
            ClipboardKind::Primary,
            #[cfg(target_os = "macos")]
            ClipboardKind::Find,
        ];
        let item = |kind: ClipboardKind| ClipboardItem::new_string(format!("{kind:?}"));

        for kind in kinds {
            assert_eq!(cx.update(|cx| cx.read_clipboard(kind)), None);
            cx.update(|cx| cx.write_clipboard(kind, item(kind)));
        }
        for kind in kinds {
            assert_eq!(cx.update(|cx| cx.read_clipboard(kind)), Some(item(kind)));
            let read = cx.update(|cx| cx.read_clipboard_async(kind));
            assert_eq!(read.await, Ok(Some(item(kind))));
        }
    }

    #[gpui::test]
    #[expect(deprecated, reason = "checks the deprecated clipboard aliases")]
    async fn deprecated_clipboard_methods_select_their_kind(cx: &mut TestAppContext) {
        let item = |text: &str| ClipboardItem::new_string(text.into());

        cx.update(|cx| {
            cx.write_to_clipboard(item("standard"));
            #[cfg(any(target_os = "linux", target_os = "freebsd"))]
            {
                cx.write_to_primary(item("primary"));
                assert_eq!(
                    cx.read_clipboard(ClipboardKind::Primary),
                    Some(item("primary"))
                );
                assert_eq!(cx.read_from_primary(), Some(item("primary")));
            }
            #[cfg(target_os = "macos")]
            {
                cx.write_to_find_pasteboard(item("find"));
                assert_eq!(cx.read_clipboard(ClipboardKind::Find), Some(item("find")));
                assert_eq!(cx.read_from_find_pasteboard(), Some(item("find")));
            }
            assert_eq!(
                cx.read_clipboard(ClipboardKind::Standard),
                Some(item("standard"))
            );
            assert_eq!(cx.read_from_clipboard(), Some(item("standard")));
        });
        let read = cx.update(|cx| cx.read_from_clipboard_async());
        assert_eq!(read.await, Ok(Some(item("standard"))));
    }
}
