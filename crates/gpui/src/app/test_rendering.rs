use crate::{
    AnyWindowHandle, App, AppContext as _, BgraImage, Bounds, Entity, Pixels, Point, Render, Size,
    TestAppContext, Window, WindowHandle, WindowOptions, app::test_context::test_window_options,
};
use anyhow::Result;

impl TestAppContext {
    /// Opens a hidden, unfocused window for headless rendering.
    pub fn open_headless_window<V: Render + 'static>(
        &self,
        size: Size<Pixels>,
        build_root: impl FnOnce(&mut Window, &mut App) -> Entity<V>,
    ) -> Result<WindowHandle<V>> {
        self.application_handle().open_window(
            WindowOptions {
                focus: false,
                show: false,
                ..test_window_options(Bounds::new(Point::default(), size))
            },
            build_root,
        )
    }

    /// Delivers one pending frame for this window and captures the rendered scene.
    ///
    /// This does not drain tasks or advance the clock. Call [`Self::run_until_parked`]
    /// separately to settle any work started by the view. Capture requires a
    /// renderer from the factory configured with [`crate::TestAppBuilder::with_renderer_factory`].
    pub fn capture_screenshot(&mut self, window: AnyWindowHandle) -> Result<BgraImage> {
        if let Some(window) = self.platform().window(window) {
            window.simulate_scheduled_frame();
        }
        self.update_window(window, |_, window, _| window.render_to_image())?
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        AppContext as _, AssetSource, BgraImage, DevicePixels, Empty, HeadlessAtlas,
        NoopTextSystem, Platform as _, PlatformAtlas, PlatformHeadlessRenderer, PlatformTextSystem,
        Result, Scene, Size, TestAppContext, px, size,
    };
    use std::{cell::Cell, rc::Rc, sync::Arc};

    struct TestRenderer {
        frame_delivered: Rc<Cell<bool>>,
    }

    impl PlatformHeadlessRenderer for TestRenderer {
        fn render_scene_to_image(
            &mut self,
            _: &Scene,
            size: Size<DevicePixels>,
        ) -> Result<BgraImage> {
            assert!(self.frame_delivered.get());
            let width = u32::from(size.width);
            let height = u32::from(size.height);
            BgraImage::from_bgra(width, height, vec![0; width as usize * height as usize * 4])
        }

        fn render_scene(&mut self, _: &Scene, _: Size<DevicePixels>) -> Result<()> {
            Ok(())
        }

        fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
            Rc::new(HeadlessAtlas::default())
        }
    }

    #[test]
    fn configured_app_uses_supplied_resources_and_pumps_explicitly() {
        let assets: Arc<dyn AssetSource> = Arc::new(());
        let text: Arc<dyn PlatformTextSystem> = Arc::new(NoopTextSystem);
        let renderer_requests = Rc::new(Cell::new(0));
        let frame_delivered = Rc::new(Cell::new(false));
        let mut cx = TestAppContext::builder()
            .with_assets(assets.clone())
            .with_text_system(text.clone())
            .with_renderer_factory({
                let renderer_requests = renderer_requests.clone();
                let frame_delivered = frame_delivered.clone();
                move || {
                    renderer_requests.set(renderer_requests.get() + 1);
                    Ok(Some(Box::new(TestRenderer {
                        frame_delivered: frame_delivered.clone(),
                    })))
                }
            })
            .build();

        assert!(Arc::ptr_eq(&text, &cx.platform().text_system()));
        cx.read(|app| {
            assert!(Arc::ptr_eq(&assets, app.asset_source()));
            assert!(Arc::ptr_eq(cx.text_system(), app.text_system()));
        });
        assert_eq!(renderer_requests.get(), 0);
        let window = cx
            .open_headless_window(size(px(10.), px(20.)), |_, app| app.new(|_| Empty))
            .unwrap();
        assert_eq!(renderer_requests.get(), 1);
        assert!(cx.read(|app| app.active_window().is_none()));
        cx.platform()
            .window(window.into())
            .unwrap()
            .simulate_scale_factor_change(1.);

        let polled = Rc::new(Cell::new(false));
        let quit = Rc::new(Cell::new(false));
        cx.update_window(window.into(), |_, window, app| {
            let frame_delivered = frame_delivered.clone();
            window.on_next_frame(move |_, _| frame_delivered.set(true));
            let polled = polled.clone();
            app.foreground_executor()
                .spawn(async move { polled.set(true) })
                .detach();
            let quit = quit.clone();
            app.on_app_quit(move |_| {
                let quit = quit.clone();
                async move { quit.set(true) }
            })
            .detach();
        })
        .unwrap();

        assert!(!frame_delivered.get());
        assert!(!polled.get());
        let image = cx.capture_screenshot(window.into()).unwrap();
        assert_eq!(image.size(), size(DevicePixels(10), DevicePixels(20)));
        assert!(frame_delivered.get());
        assert!(!polled.get());

        cx.run_until_parked();
        assert!(polled.get());
        assert!(!quit.get());
        cx.quit();
        cx.run_until_parked();
        assert!(quit.get());
    }
}
