use crate::{
    Global, Modifiers, Platform as _, TestAppContext, Window, div, point, prelude::*, px, size,
};

struct Counter(usize);

impl Render for Counter {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().child(format!("Count: {}", self.0))
    }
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
fn test_simulate_resize() {
    let mut cx = TestAppContext::single().add_empty_window();
    let size = size(px(640.), px(480.));

    cx.simulate_resize(size);
    cx.run_until_parked();
    cx.update(|window, _| assert_eq!(window.viewport_size(), size));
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
