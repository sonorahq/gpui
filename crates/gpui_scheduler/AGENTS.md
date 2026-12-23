# Running scheduler tests

Set `SCHEDULER_NONINTERACTIVE=1` to suppress seed progress output from
`TestScheduler::many` in this crate's tests. It does not affect
`#[gpui::test]`.
