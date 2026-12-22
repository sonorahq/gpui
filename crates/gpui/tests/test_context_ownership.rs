#![cfg(feature = "test-support")]

use gpui::{AppAccessError, AppContext as _, Empty, TestAppContext, WindowContext as _, px, size};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::Arc,
};

#[test]
fn text_is_literal_and_key_sequences_ignore_extra_whitespace() {
    let mut cx = TestAppContext::single();
    let mut window = cx.add_empty_window();
    let keys = Rc::new(RefCell::new(Vec::new()));
    let _subscription = cx.update(|app| {
        let keys = keys.clone();
        app.observe_keystrokes(move |event, _, _| keys.borrow_mut().push(event.keystroke.clone()))
    });

    window.simulate_input("A -é");
    let typed = keys.take();
    assert_eq!(typed.len(), 4);
    for (stroke, character) in typed.iter().zip(["A", " ", "-", "é"]) {
        assert_eq!(stroke.key_char.as_deref(), Some(character));
    }

    window.simulate_keystrokes("  left\t  right ");
    let sequence = keys.take();
    assert_eq!(sequence.len(), 2);
    assert_eq!(sequence[0].key, "left");
    assert_eq!(sequence[1].key, "right");
}

#[gpui::test]
fn visual_contexts_share_the_app_until_the_last_owner_drops(cx: &TestAppContext) {
    let mut app = cx.new_app();
    let (root, mut first) = app.add_window_view(|_, _| Empty);
    let mut second = app.add_empty_window();
    let window = first.window_handle().downcast::<Empty>().unwrap();
    let weak = app.to_async();
    drop(app);

    first.update(|_, app| {
        assert!(window.entity(app).is_err());
        assert!(matches!(
            weak.try_read(|_| ()),
            Err(AppAccessError::Borrowed { .. })
        ));
    });
    drop(first);
    second.update(|_, app| assert_eq!(window.entity(app).unwrap(), root));
    drop(root);
    drop(second);
    assert!(matches!(
        weak.try_read(|_| ()),
        Err(AppAccessError::Released)
    ));
}

#[gpui::test]
fn dropping_a_sibling_context_does_not_request_quit(cx: &TestAppContext) {
    let sibling = cx.new_app();
    let handle = sibling.application_handle().clone();
    let quit = Rc::new(Cell::new(false));
    let _subscription = sibling.read(|app| {
        let quit = quit.clone();
        app.on_app_quit(move |_| {
            quit.set(true);
            async {}
        })
    });

    drop(sibling);
    cx.run_until_parked();
    assert!(!quit.get());

    handle.update(|app| app.quit());
    cx.run_until_parked();
    assert!(quit.get());
}

#[gpui::test]
fn build_entity_accepts_an_application_handle(cx: &mut TestAppContext) {
    let first = cx.add_empty_window();
    let mut second = cx.add_empty_window();
    let mut app = cx.application_handle().clone();
    let view = first.window_handle().build_entity(&mut app, |_, _| Empty);
    view.update_in(&mut second, |_, window, _| {
        assert_eq!(window.window_handle(), first.window_handle());
    });
}

#[gpui::test]
fn scheduler_can_drive_an_independent_client_session(cx: &TestAppContext) {
    let scheduler: Arc<gpui_scheduler::TestScheduler> = cx.scheduler().clone();
    let client = scheduler.foreground();
    let peer = TestAppContext::builder()
        .with_scheduler(scheduler.clone())
        .build();
    assert!(Arc::ptr_eq(&scheduler, peer.scheduler()));
    assert_ne!(
        client.session_id(),
        peer.foreground_executor().as_ref().session_id()
    );

    let ready = Rc::new(Cell::new(false));
    let flag = ready.clone();
    client.spawn(async move { flag.set(true) }).detach();
    peer.run_until_parked();
    assert!(ready.get());
}

#[gpui::test]
fn renderer_creation_is_fallible_and_scoped_to_the_configured_app(cx: &TestAppContext) {
    let factory: gpui::HeadlessRendererFactory = Box::new(|| anyhow::bail!("renderer unavailable"));
    let peer = cx.new_app_builder().with_renderer_factory(factory).build();
    assert!(Arc::ptr_eq(cx.scheduler(), peer.scheduler()));
    let window_size = size(px(40.), px(20.));
    let Err(error) = peer.open_headless_window(window_size, |_, app| app.new(|_| Empty)) else {
        panic!("window opened despite renderer failure");
    };
    assert_eq!(error.to_string(), "renderer unavailable");

    let window = cx
        .open_headless_window(window_size, |_, app| app.new(|_| Empty))
        .unwrap();
    assert!(cx.platform().window(window.into()).is_some());
}
