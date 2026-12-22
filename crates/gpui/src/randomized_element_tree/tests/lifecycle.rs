//! A small, stateful companion to the random geometry tests. Assert the
//! callback history as well as the scene: stale closures can paint identical pixels.
use super::*;
use crate::{FocusHandle, HitboxBehavior, WeakEntity, canvas};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Event {
    Deferred,
    InWindow,
    NextFrame,
    Leaf(u8),
    Parent(usize),
}

type Log = Rc<RefCell<Vec<Event>>>;

struct Leaf {
    revision: u8,
    focus: FocusHandle,
    log: Log,
    listener: Weak<()>,
}

impl Render for Leaf {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let revision = self.revision;
        // The frame that paints revision 2 requests another update. Snapshot
        // that first frame before delivering the callback for revision 3.
        if revision == 2 {
            cx.on_next_frame(window, |leaf, _, cx| {
                leaf.log.borrow_mut().push(Event::NextFrame);
                leaf.revision += 1;
                cx.notify();
            });
        }
        let log = self.log.clone();
        let lifetime = Rc::new(());
        self.listener = Rc::downgrade(&lifetime);
        div()
            .id("leaf")
            .track_focus(&self.focus)
            .size(px(24.))
            .bg(crate::rgb(0x102030 + u32::from(revision)))
            .on_action(move |_: &RandomizedElementTreeAction, _, cx| {
                let _keep_alive = &lifetime;
                log.borrow_mut().push(Event::Leaf(revision));
                cx.propagate();
            })
    }
}

struct Root {
    child: Option<Entity<Leaf>>,
    parent: usize,
    log: Log,
}

impl Render for Root {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().flex().children((0..2).map(|index| {
            let log = self.log.clone();
            div()
                .id(("parent", index))
                .size(px(50.))
                .opacity(if index == 0 { 1. } else { 0.5 })
                .on_action(move |_: &RandomizedElementTreeAction, _, _| {
                    log.borrow_mut().push(Event::Parent(index));
                })
                .when(index == self.parent, |el| el.children(self.child.clone()))
        }))
    }
}

struct Driver {
    window: AnyWindowHandle,
    root: Entity<Root>,
    child: WeakEntity<Leaf>,
    log: Log,
}

impl Driver {
    fn new(cx: &mut TestAppContext) -> Self {
        explicit_frames(cx);
        let log = Log::default();
        let window = cx.open_window(WINDOW_SIZE, |_, cx| Root {
            parent: 0,
            child: Some(cx.new(|cx| Leaf {
                revision: 0,
                focus: cx.focus_handle(),
                log: log.clone(),
                listener: Weak::new(),
            })),
            log: log.clone(),
        });
        let root = window.root(cx).unwrap();
        let child = root.read_with(cx, |root, _| root.child.as_ref().unwrap().downgrade());
        Self {
            window: window.into(),
            root,
            child,
            log,
        }
    }

    fn schedule(&self, cx: &mut TestAppContext) {
        let leaf = self.child.upgrade().unwrap();
        cx.update_window(self.window, |_, window, cx| {
            leaf.read(cx).focus.clone().focus(window, cx);
            self.root.update(cx, |_, cx| cx.notify());
            leaf.update(cx, |leaf, cx| {
                leaf.revision += 1;
                cx.notify();
                cx.notify();
                let log = leaf.log.clone();
                cx.defer(move |_| log.borrow_mut().push(Event::Deferred));
                cx.defer_in(window, |leaf, _, cx| {
                    leaf.log.borrow_mut().push(Event::InWindow);
                    leaf.revision += 1;
                    cx.notify();
                });
            });
        })
        .unwrap();
    }

    fn dispatch(&self, cx: &mut TestAppContext) {
        cx.update_window(self.window, |_, window, cx| {
            window.dispatch_action(Box::new(RandomizedElementTreeAction), cx);
        })
        .unwrap();
    }
}

#[gpui::test]
fn first_frame_and_listener_lifetime(cx: &mut TestAppContext) {
    use Event::*;
    let mut reference = cx.new_app();
    let mut drivers = [
        (Driver::new(cx), cx),
        (Driver::new(&mut reference), &mut reference),
    ];
    let mut expected = vec![Deferred, InWindow];
    for (driver, app) in &mut drivers {
        driver.schedule(app);
        assert_eq!(*driver.log.borrow(), expected);
    }
    for (step, (revision, parent)) in [(2, 0), (3, 0), (3, 1), (4, 1)].into_iter().enumerate() {
        if step == 1 {
            expected.push(NextFrame);
        }
        expected.extend([Leaf(revision), Parent(parent)]);
        let [actual, fresh] = [0, 1].map(|i| {
            let (driver, app) = &mut drivers[i];
            let old = driver
                .child
                .read_with(*app, |leaf, _| leaf.listener.clone())
                .unwrap();
            assert!(old.upgrade().is_some());
            match step {
                1 => {
                    assert!(
                        app.platform()
                            .expect_window(driver.window)
                            .frame_scheduled()
                    );
                    app.update_window(driver.window, |_, window, cx| {
                        assert_eq!(window.simulate_next_frame(cx), 1);
                    })
                    .unwrap();
                }
                2 => driver.root.update(*app, |root, cx| {
                    root.parent = 1;
                    cx.notify();
                }),
                3 => driver
                    .child
                    .update(*app, |leaf, cx| {
                        leaf.revision += 1;
                        cx.notify();
                    })
                    .unwrap(),
                _ => {}
            }
            let frame = observe_frame(app, driver.window, i == 1);
            assert!(frame.0.frame.focus.is_some());
            assert!(old.upgrade().is_none(), "old listener survived step {step}");
            driver.dispatch(app);
            assert_eq!(*driver.log.borrow(), expected);
            frame
        });
        assert_eq!(actual, fresh, "first observable frame at step {step}");
    }
    for (driver, app) in drivers {
        let last = driver
            .child
            .read_with(app, |leaf, _| leaf.listener.clone())
            .unwrap();
        driver.root.update(app, |root, cx| {
            root.child.take();
            cx.notify();
        });
        observe_frame(app, driver.window, false);
        assert!(driver.child.upgrade().is_none());
        assert!(last.upgrade().is_none());
        driver.dispatch(app);
        assert_eq!(*driver.log.borrow(), expected);
        app.update_window(driver.window, |_, window, _| window.remove_window())
            .unwrap();
    }
    reference.quit();
    reference.run_until_parked();
}

struct Retry(bool);

impl Render for Retry {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let retry = self.0;
        canvas(
            move |_, window, cx| {
                let attempt = |window: &mut Window, cx: &mut App, id, x| {
                    let mut element = div()
                        .id(ElementId::NamedInteger("randomized-element".into(), id))
                        .size(px(20.))
                        .key_context("Attempt")
                        .tab_index(0)
                        .on_click(|_, _, _| {})
                        .child(deferred(div().size(px(8.)).bg(crate::rgb(0xff0000))))
                        .into_any_element();
                    element.prepaint_as_root(
                        point(px(x), px(0.)),
                        size(px(20.), px(20.)).into(),
                        window,
                        cx,
                    );
                    element
                };
                if retry {
                    window
                        .transact(|window| {
                            let _aborted = attempt(window, cx, 1, 80.);
                            window.set_tooltip(crate::AnyTooltip {
                                view: cx.new(|_| ControlPreview).into(),
                                mouse_position: point(px(80.), px(0.)),
                                check_visible_and_update: Rc::new(|_, _, _| true),
                            });
                            window.insert_hitbox(
                                Bounds::new(point(px(80.), px(0.)), size(px(10.), px(10.))),
                                HitboxBehavior::BlockMouse,
                            );
                            Err::<(), _>(())
                        })
                        .unwrap_err();
                }
                attempt(window, cx, 2, 5.)
            },
            |_, mut element, window, cx| element.paint(window, cx),
        )
        .size_full()
    }
}

#[gpui::test]
fn rejected_prepaint_leaves_only_committed_output(cx: &mut TestAppContext) {
    let [mut retry, direct] = [true, false].map(|retry| {
        let window = AnyWindowHandle::from(cx.open_window(WINDOW_SIZE, |_, _| Retry(retry)));
        let frame = draw_window_with_hitboxes(window, cx);
        // A transaction rolls back registrations, not the element-state map.
        // A rejected key must not be carried into the next committed frame.
        cx.update_window(window, |root, _, cx| {
            root.downcast::<Retry>().unwrap().update(cx, |view, cx| {
                view.0 = false;
                cx.notify();
            });
        })
        .unwrap();
        assert_eq!(
            cx.update_window(window, |_, window, _| SceneSnapshot::from_window(window)
                .element_ids)
                .unwrap(),
            BTreeSet::from([2])
        );
        cx.update_window(window, |_, window, _| window.remove_window())
            .unwrap();
        frame
    });
    assert!(!direct.1.is_empty() && !direct.0.quads.is_empty());
    assert_eq!(direct.0.element_ids, BTreeSet::from([2]));
    retry.0.element_ids.remove(&1);
    assert_eq!(retry, direct);
}
