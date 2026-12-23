use crate::{
    Bounds, Capslock, CursorStyle, Empty, EmptyView, FileDropEvent, FocusHandle, Global, Modifiers,
    MouseButton, MouseExitEvent, Platform as _, PlatformWindow as _, TestAppContext,
    VisualTestContext, Window, WindowBounds, WindowOptions, div, point, prelude::*, px, size,
};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

struct Counter(usize);

impl Render for Counter {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().child(format!("Count: {}", self.0))
    }
}

struct RenderCount(Rc<Cell<usize>>);

impl Render for RenderCount {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.0.set(self.0.get() + 1);
        div()
    }
}

#[test]
fn draining_tasks_does_not_render_a_dirty_window() {
    let mut cx = TestAppContext::single();
    let renders = Rc::new(Cell::new(0));
    let (_, mut visual) = cx.add_window_view(|_, _| RenderCount(renders.clone()));
    let before = renders.get();
    visual.update(|window, _| window.refresh());
    visual.run_until_parked();
    assert_eq!(renders.get(), before);
    assert!(visual.platform_window().simulate_scheduled_frame());
    assert_eq!(renders.get(), before + 1);
}

#[test]
fn test_basic_usage() {
    let mut cx = TestAppContext::single();
    let window = cx.add_window(|_, _| Counter(0));
    cx.run_until_parked();

    window
        .update(&mut cx, |counter, _window, cx| {
            counter.0 += 1;
            cx.notify();
        })
        .unwrap();
    cx.run_until_parked();

    window
        .read_with(&cx, |counter, _| assert_eq!(counter.0, 1))
        .unwrap();
}

#[test]
fn raw_window_helpers_keep_their_bounds_and_leave_initial_frames_pending() {
    let mut cx = TestAppContext::single();
    let frames = Rc::new(Cell::new(0));
    let build_window = |window: &mut Window, _: &mut Context<Empty>| {
        let frames = frames.clone();
        window.on_next_frame(move |_, _| frames.set(frames.get() + 1));
        Empty
    };
    let display = cx.read(|app| Bounds::maximized(None, app));
    let sized = Bounds::new(point(px(0.), px(0.)), size(px(640.), px(480.)));
    let maximized_window = cx.add_window(&build_window);
    let sized_window = cx.open_window(sized.size, build_window);
    assert_eq!(frames.get(), 0);
    for (window, bounds) in [(maximized_window, display), (sized_window, sized)] {
        let window = VisualTestContext::from_window(window.into(), &cx);
        let platform_window = window.platform_window();
        assert_eq!(crate::PlatformWindow::bounds(&platform_window), bounds);
    }
    cx.run_until_parked();
    assert_eq!(frames.get(), 0);
    let ran = Rc::new(Cell::new(false));
    let flag = ran.clone();
    cx.spawn(move |_| async move { flag.set(true) }).detach();
    assert!(cx.run_frame());
    assert_eq!(frames.get(), 2);
    assert!(!ran.get());
    cx.run_until_parked();
    assert!(ran.get());
}

#[test]
fn ticks_are_scoped_to_one_window_or_one_app_not_the_shared_scheduler() {
    let mut cx = TestAppContext::single();
    let mut other = cx.new_app();
    let mut first = cx.add_empty_window();
    let second = cx.add_empty_window();
    let mut sibling = other.add_empty_window();
    let delivered = Rc::new(Cell::new(0));
    for window in [&mut first, &mut sibling] {
        let delivered = delivered.clone();
        window.update(|window, _| {
            window.on_next_frame(move |_, _| delivered.set(delivered.get() + 1));
        });
    }

    assert!(second.platform_window().simulate_scheduled_frame());
    assert_eq!(delivered.get(), 0);
    assert!(second.run_frame());
    assert_eq!(delivered.get(), 1);
    assert!(other.run_frame());
    assert_eq!(delivered.get(), 2);
}

#[test]
fn combined_pump_drains_tasks_around_one_tick() {
    let mut cx = TestAppContext::single();
    let step = Rc::new(Cell::new(0));
    let start = cx.background_executor().now();
    let mut visual = cx.add_empty_window();
    cx.spawn({
        let step = step.clone();
        move |_| async move { step.set(1) }
    })
    .detach();
    visual.update(|window, _| {
        let step = step.clone();
        window.on_next_frame(move |window, cx| {
            assert_eq!(step.get(), 1);
            let task_step = step.clone();
            cx.spawn(async move |_| task_step.set(2)).detach();
            window.on_next_frame(move |_, _| step.set(3));
        });
    });

    cx.run_until_parked_with_frame();
    assert_eq!(step.get(), 2);
    assert_eq!(cx.background_executor().now(), start);
    cx.run_frame();
    assert_eq!(step.get(), 3);
}

#[test]
fn app_and_window_updates_leave_ready_work_for_explicit_pumps() {
    let polled = Rc::new(Cell::new(0));
    let mut cx = TestAppContext::single();
    cx.update(|app| {
        let polled = polled.clone();
        app.foreground_executor()
            .spawn(async move { polled.set(1) })
            .detach();
    });
    assert_eq!(polled.get(), 0);
    cx.run_until_parked();
    assert_eq!(polled.get(), 1);

    let entity = cx.new(|_| ());
    entity.update(&mut cx, |_, cx| {
        let polled = polled.clone();
        cx.foreground_executor()
            .spawn(async move { polled.set(2) })
            .detach();
    });
    assert_eq!(polled.get(), 1);
    cx.run_until_parked();
    assert_eq!(polled.get(), 2);

    let window = cx.add_window(|_, _| Empty);
    let mut cx = VisualTestContext::from_window(window.into(), &cx);
    cx.run_until_parked();
    window
        .update(&mut cx, |_, _, cx| {
            let polled = polled.clone();
            cx.foreground_executor()
                .spawn(async move { polled.set(3) })
                .detach();
        })
        .unwrap();
    assert_eq!(polled.get(), 2);
    cx.run_until_parked();
    assert_eq!(polled.get(), 3);
}

#[test]
fn closing_a_window_unregisters_it_while_its_state_is_still_inspectable() {
    let mut cx = TestAppContext::single();
    let window = cx.add_window(|_, _| EmptyView);
    cx.run_until_parked();
    let handle = window.into();
    let inspection = cx.platform().window(handle).unwrap();
    window
        .update(&mut cx, |_, window, _| window.activate_window())
        .unwrap();
    cx.run_until_parked();
    assert_eq!(cx.platform().active_window(), Some(handle));

    window
        .update(&mut cx, |_, window, _| window.remove_window())
        .unwrap();
    cx.run_until_parked();
    assert!(cx.platform().window(handle).is_none());
    assert_eq!(cx.platform().active_window(), None);
    drop(inspection);
}

#[test]
fn force_frame_redraws_an_idle_window_without_draining_tasks() {
    let mut cx = TestAppContext::single();
    let renders = Rc::new(Cell::new(0));
    let handle = cx.add_window(|_, _| RenderCount(renders.clone()));
    cx.run_frame();
    cx.run_frame();
    let window = cx.platform().window(handle.into()).unwrap();
    assert!(!window.frame_scheduled());
    let before = renders.get();
    let ran = Rc::new(Cell::new(false));
    let flag = ran.clone();
    cx.spawn(move |_| async move { flag.set(true) }).detach();
    window.force_frame();
    assert_eq!(renders.get(), before + 1);
    assert!(!ran.get());
    cx.run_until_parked();
    assert!(ran.get());
}

#[test]
fn test_simulate_resize() {
    let mut cx = TestAppContext::single().add_empty_window();
    let size = size(px(640.), px(480.));

    cx.simulate_resize(size);
    cx.run_until_parked();
    cx.update(|window, _| assert_eq!(window.viewport_size(), size));
}

#[test]
fn simulated_input_hits_the_pending_frame() {
    struct Button {
        visible: bool,
        pressed: bool,
    }

    impl Render for Button {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            div().size_full().when(self.visible, |el| {
                el.on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|button, _, _, _| {
                        button.pressed = true;
                    }),
                )
            })
        }
    }

    let mut cx = TestAppContext::single();
    let window = cx.add_window(|_, _| Button {
        visible: false,
        pressed: false,
    });
    let mut cx = VisualTestContext::from_window(window.into(), &cx);
    cx.run_until_parked();
    window
        .update(&mut cx, |button, _, cx| {
            button.visible = true;
            cx.notify();
        })
        .unwrap();
    cx.simulate_mouse_down(
        point(px(10.), px(10.)),
        MouseButton::Left,
        Modifiers::none(),
    );
    window
        .read_with(&cx, |button, _| assert!(button.pressed))
        .unwrap();
}

#[test]
#[should_panic(expected = "simulated test window not found")]
fn simulated_click_on_a_closed_window_panics() {
    let mut cx = TestAppContext::single().add_empty_window();
    cx.update(|window, _| window.remove_window());
    cx.simulate_click(point(px(10.), px(10.)), Modifiers::none());
}

#[test]
#[should_panic(expected = "simulated test window not found")]
fn deactivating_a_closed_window_panics() {
    let mut cx = TestAppContext::single().add_empty_window();
    cx.update(|window, _| window.remove_window());
    cx.deactivate_window();
}

#[test]
#[should_panic(expected = "invalid test keystroke \"ctrl-not-a-key\"")]
fn malformed_test_keystroke_identifies_the_invalid_token() {
    let mut cx = TestAppContext::single().add_empty_window();
    cx.simulate_keystrokes("left ctrl-not-a-key");
}

#[test]
fn simulated_mouse_motion_restores_the_cursor() {
    let mut cx = TestAppContext::single().add_empty_window();
    cx.platform().hide_cursor_until_mouse_moves();
    assert!(!cx.platform().is_cursor_visible());
    cx.simulate_mouse_move(point(px(10.), px(10.)), None, Modifiers::none());
    assert!(cx.platform().is_cursor_visible());
}

#[test]
fn test_simulate_scale_factor_change() {
    let mut cx = TestAppContext::single().add_empty_window();
    let viewport_size = cx.update(|window, _| {
        assert_eq!(window.scale_factor(), 2.0);
        window.viewport_size()
    });

    cx.simulate_scale_factor_change(1.0);
    cx.run_until_parked();

    cx.update(|window, _| {
        assert_eq!(window.scale_factor(), 1.0);
        assert_eq!(window.viewport_size(), viewport_size);
    });
}

#[test]
fn test_entity_creation() {
    let mut cx = TestAppContext::single();
    let entity = cx.new(|_| Counter(42));

    entity.read_with(&cx, |counter, _| assert_eq!(counter.0, 42));
    entity.update(&mut cx, |counter, _| counter.0 += 1);
    entity.read_with(&cx, |counter, _| assert_eq!(counter.0, 43));
}

#[test]
fn test_globals() {
    let mut cx = TestAppContext::single();

    struct MyGlobal(String);
    impl Global for MyGlobal {}

    assert!(!cx.has_global::<MyGlobal>());
    assert_eq!(
        cx.try_read_global::<MyGlobal, _>(|global, _| global.0.clone()),
        None
    );
    cx.set_global(MyGlobal("hello".into()));

    assert!(cx.has_global::<MyGlobal>());
    cx.read_global::<MyGlobal, _>(|global, _| assert_eq!(global.0, "hello"));

    cx.update_global::<MyGlobal, _>(|global, _| global.0 = "world".into());
    assert_eq!(
        cx.try_read_global::<MyGlobal, _>(|global, _| global.0.clone())
            .as_deref(),
        Some("world")
    );
}

#[test]
fn mouse_move_hovers_the_window_until_the_pointer_exits() {
    struct PointerCursor;

    impl Render for PointerCursor {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().cursor_pointer()
        }
    }

    let mut cx = TestAppContext::single();
    let (_, mut visual) = cx.add_window_view(|_, _| PointerCursor);
    let position = point(px(10.), px(10.));
    assert!(!visual.update(|window, _| window.is_window_hovered()));
    assert_eq!(visual.platform().cursor_style(), CursorStyle::Arrow);

    visual.simulate_mouse_move(position, None, Modifiers::none());
    assert!(visual.update(|window, _| window.is_window_hovered()));
    assert!(visual.platform_window().is_hovered());
    assert_eq!(visual.platform().cursor_style(), CursorStyle::PointingHand);

    visual.simulate_event(MouseExitEvent {
        position,
        ..Default::default()
    });
    assert!(!visual.update(|window, _| window.is_window_hovered()));
    assert!(!visual.platform_window().is_hovered());
}

#[test]
fn hover_changes_redraw_the_window_only_on_transitions() {
    let mut cx = TestAppContext::single();
    let renders = Rc::new(Cell::new(0));
    let (_, mut visual) = cx.add_window_view(|_, _| RenderCount(renders.clone()));
    visual.run_until_parked_with_frame();
    let before = renders.get();

    visual.simulate_mouse_move(point(px(10.), px(10.)), None, Modifiers::none());
    visual.run_frame();
    assert_eq!(renders.get(), before + 1);

    visual.simulate_mouse_move(point(px(20.), px(20.)), None, Modifiers::none());
    visual.run_frame();
    assert_eq!(renders.get(), before + 1);
}

struct KeyLog {
    focus: FocusHandle,
    events: Rc<RefCell<Vec<String>>>,
}

impl Render for KeyLog {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let log = |kind: &'static str| {
            let events = self.events.clone();
            move |key: &str| events.borrow_mut().push(format!("{kind} {key}"))
        };
        let (down, up, click) = (log("down"), log("up"), log("click"));
        div()
            .id("key-log")
            .track_focus(&self.focus)
            .on_key_down(move |event, _, _| down(&event.keystroke.key))
            .on_key_up(move |event, _, _| up(&event.keystroke.key))
            .on_click(move |_, _, _| click("button"))
    }
}

#[test]
fn simulated_keys_are_released_before_the_next_press() {
    let mut cx = TestAppContext::single();
    let events = Rc::new(RefCell::new(Vec::new()));
    let (_, mut visual) = cx.add_window_view(|window, cx| {
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        KeyLog {
            focus,
            events: events.clone(),
        }
    });

    visual.simulate_keystrokes("enter space");
    assert_eq!(
        events.take(),
        [
            "down enter",
            "click button",
            "up enter",
            "down space",
            "click button",
            "up space",
        ]
    );

    visual.simulate_input("ab");
    assert_eq!(events.take(), ["down a", "up a", "down b", "up b"]);
}

#[test]
fn simulated_key_press_may_close_its_window() {
    let mut cx = TestAppContext::single();
    let mut visual = cx.add_empty_window();
    let _subscription = visual
        .cx
        .update(|cx| cx.observe_keystrokes(|_, window, _| window.remove_window()));
    visual.simulate_keystrokes("escape");
    assert!(cx.windows().is_empty());
}

#[gpui::test]
fn mouse_and_modifiers_survive_platform_resyncs(cx: &mut TestAppContext) {
    let mut cx = cx.add_empty_window();
    let position = point(px(30.), px(40.));
    let input_state =
        |window: &mut Window, _: &mut crate::App| (window.mouse_position(), window.modifiers());

    cx.simulate_mouse_move(position, None, Modifiers::shift());
    cx.simulate_resize(size(px(500.), px(400.)));
    assert_eq!(cx.update(input_state), (position, Modifiers::shift()));

    cx.simulate_modifiers_change(Modifiers::control());
    cx.update(|window, _| window.activate_window());
    cx.run_until_parked();
    assert_eq!(cx.update(input_state), (position, Modifiers::control()));

    let position = point(px(50.), px(60.));
    cx.simulate_event(FileDropEvent::Pending { position });
    cx.simulate_resize(size(px(600.), px(400.)));
    assert_eq!(cx.update(input_state), (position, Modifiers::control()));

    let position = point(px(-5.), px(60.));
    cx.simulate_event(MouseExitEvent {
        position,
        pressed_button: None,
        modifiers: Modifiers::alt(),
    });
    cx.simulate_resize(size(px(500.), px(400.)));
    assert_eq!(cx.update(input_state), (position, Modifiers::alt()));
}

#[gpui::test]
fn capslock_survives_activation(cx: &mut TestAppContext) {
    let mut cx = cx.add_empty_window();
    cx.simulate_capslock_change(true);
    cx.update(|window, _| window.activate_window());
    cx.run_until_parked();
    assert_eq!(
        cx.update(|window, _| window.capslock()),
        Capslock { on: true }
    );
}

#[gpui::test]
fn platform_window_reports_activation(cx: &mut TestAppContext) {
    let mut cx = cx.add_empty_window();
    assert!(!cx.platform_window().is_active());
    cx.update(|window, _| window.activate_window());
    cx.run_until_parked();
    assert!(cx.platform_window().is_active());
    cx.deactivate_window();
    assert!(!cx.platform_window().is_active());
}

#[gpui::test]
fn windows_report_their_placement(cx: &mut TestAppContext) {
    let bounds = Bounds::new(point(px(10.), px(20.)), size(px(300.), px(200.)));
    let open = |window_bounds| {
        let window = cx
            .application_handle()
            .open_window(
                WindowOptions {
                    window_bounds: Some(window_bounds),
                    ..Default::default()
                },
                |_, cx| cx.new(|_| Empty),
            )
            .expect("open a test window");
        VisualTestContext::from_window(window.into(), cx)
    };
    let placement = |window: &mut Window, _: &mut crate::App| {
        (
            window.window_bounds(),
            window.is_maximized(),
            window.is_fullscreen(),
        )
    };
    let windowed = (WindowBounds::Windowed(bounds), false, false);
    let maximized = (WindowBounds::Maximized(bounds), true, false);
    let fullscreen = (WindowBounds::Fullscreen(bounds), false, true);

    let mut window = open(WindowBounds::Fullscreen(bounds));
    assert_eq!(window.update(placement), fullscreen);
    window.update(|window, _| window.toggle_fullscreen());
    assert_eq!(window.update(placement), windowed);

    let mut window = open(WindowBounds::Maximized(bounds));
    assert_eq!(window.update(placement), maximized);
    window.update(|window, _| window.set_bounds(Bounds::default(), None));
    assert_eq!(window.update(placement), maximized);
    window.update(|window, _| window.toggle_fullscreen());
    assert_eq!(window.update(placement), fullscreen);
    window.update(|window, _| window.zoom_window());
    assert_eq!(window.update(placement), fullscreen);
    window.update(|window, _| window.toggle_fullscreen());
    assert_eq!(window.update(placement), maximized);
    window.update(|window, _| window.zoom_window());
    assert_eq!(window.update(placement), windowed);
}

#[gpui::test]
fn window_manager_requests_are_recorded(cx: &mut TestAppContext) {
    let mut cx = cx.add_empty_window();
    let window = cx.platform_window();
    assert_eq!(window.minimize_count(), 0);
    assert_eq!(window.window_move_count(), 0);
    assert_eq!(window.window_menu_position(), None);

    let position = point(px(3.), px(4.));
    cx.update(|window, _| {
        window.minimize_window();
        window.start_window_move();
        window.show_window_menu(position);
    });
    assert_eq!(window.minimize_count(), 1);
    assert_eq!(window.window_move_count(), 1);
    assert_eq!(window.window_menu_position(), Some(position));
}
