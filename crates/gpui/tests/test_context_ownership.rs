#![cfg(feature = "test-support")]

use gpui::TestAppContext;
use std::{cell::Cell, rc::Rc, sync::Arc};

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
