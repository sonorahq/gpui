#[gpui::test]
fn derived_context_uses_the_borrowed_window(cx: &mut gpui::TestAppContext) {
    use gpui::{App, Window, WindowContext as _};

    #[derive(gpui::AppContext, gpui::WindowContext)]
    struct Borrowed<'a, 'b> {
        #[app]
        app: &'a mut App,
        #[window]
        window: &'b mut Window,
    }

    struct Target(gpui::FocusHandle);
    impl gpui::Focusable for Target {
        fn focus_handle(&self, _: &App) -> gpui::FocusHandle {
            self.0.clone()
        }
    }

    cx.add_empty_window().update(|window, app| {
        let mut context = Borrowed { app, window };
        let entity = context.new_window_entity(|window, _| window.window_handle());
        entity.update_in(&mut context, |created_in, window, _| {
            assert_eq!(*created_in, window.window_handle());
        });
        let root = context.replace_root_view(|_, _| gpui::Empty);
        assert_eq!(context.window.root::<gpui::Empty>().unwrap().unwrap(), root);
        let target = context.new_window_entity(|_, cx| Target(cx.focus_handle()));
        context.focus(&target);
        assert!(target.read(context.app).0.is_focused(context.window));
    });
}

#[gpui::test]
fn window_operations_distinguish_the_context_and_entity_windows(cx: &mut gpui::TestAppContext) {
    use gpui::WindowContext as _;

    let first = cx.add_window(|_, _| gpui::Empty);
    let first_id = first.into();
    let entity = first.entity(cx).unwrap();
    let second = cx.add_window(|_, _| gpui::Empty);
    let mut second = gpui::VisualTestContext::from_window(second.into(), cx);
    let second_id = second.window_handle();
    let mut asynchronous = second.update(|window, cx| window.to_async(cx));
    let created = second.new_window_entity(|window, _| window.window_handle());

    assert_eq!(
        entity.update_in(&mut second, |_, window, _| window.window_handle()),
        first_id
    );
    created.update_in(&mut second, |created_in, window, _| {
        assert_eq!(*created_in, second_id);
        assert_eq!(window.window_handle(), second_id);
    });

    second.update(|window, _| window.remove_window());
    assert!(asynchronous.new_window_entity(|_, _| ()).is_err());
    assert_eq!(
        entity
            .update_in(&mut asynchronous, |_, window, _| window.window_handle())
            .unwrap(),
        first_id
    );
}

#[test]
#[expect(
    deprecated,
    reason = "verify the deprecated derive still implements WindowContext"
)]
fn visual_context_aliases_are_interchangeable() {
    use gpui::prelude::VisualContext;

    #[derive(gpui::AppContext, VisualContext)]
    struct Legacy<'a> {
        #[app]
        app: &'a mut gpui::App,
        #[window]
        window: &'a mut gpui::Window,
    }

    fn needs_window<C: gpui::WindowContext>() {}
    fn needs_visual<C: gpui::VisualContext>() {
        needs_window::<C>();
    }
    needs_visual::<Legacy<'_>>();
}

#[gpui::test]
fn derived_context_supports_scoped_and_direct_access(cx: &mut gpui::App) {
    use gpui::AppContext as _;

    #[derive(gpui::AppContext)]
    struct Borrowed<'a> {
        #[app]
        app: &'a mut gpui::App,
    }

    let mut context = Borrowed { app: cx };
    let entity = context.new(|_| 1);
    *entity.as_mut(&mut context) += 1;
    context.update_app(|cx| entity.update(cx, |value, _| *value += 1));
    assert_eq!(context.read_app(|cx| *entity.read(cx)), 3);
}
