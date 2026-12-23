use futures::{FutureExt as _, future::LocalBoxFuture};
use gpui::{AsyncApp, TestAppContext};
use libtest_mimic::{Arguments, Completion, Trial};

/// Simulated windows always have a frame to deliver after presenting, so a case
/// that waits for something else would otherwise never stop.
const MAX_FRAMES: usize = 100;

pub(crate) struct NativeTest {
    pub name: &'static str,
    #[expect(dead_code, reason = "the simulated desktop is always managed")]
    pub window_manager: bool,
    pub run: fn(&mut AsyncApp) -> LocalBoxFuture<'_, Completion>,
}

inventory::collect!(NativeTest);

pub(crate) fn run() {
    let trials = inventory::iter::<NativeTest>
        .into_iter()
        .map(|case| Trial::ignorable_test(case.name, move || Ok(run_case(case))))
        .collect();
    libtest_mimic::run(&Arguments::from_args(), trials).exit();
}

/// Stands in for the native event loop: runs ready tasks, then delivers a frame.
fn run_case(case: &'static NativeTest) -> Completion {
    let cx = TestAppContext::single();
    let mut result = cx.spawn(async move |mut cx| (case.run)(&mut cx).await);
    for _ in 0..MAX_FRAMES {
        cx.run_until_parked();
        if let Some(completion) = (&mut result).now_or_never() {
            cx.quit();
            cx.run_until_parked();
            return completion;
        }
        cx.run_frame();
    }
    panic!("still waiting after {MAX_FRAMES} frames");
}
