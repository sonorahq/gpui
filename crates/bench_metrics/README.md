# gpui_bench_metrics

Measure more than elapsed time in a Criterion benchmark. `BenchMeasurement`
selects the primary measurement that Criterion analyzes. `MetricReport`
records additional counters over the same iterations, so you can compare
timings with allocation counts or hardware events from the same run.

This crate works without GPUI. Add it as a development dependency:

```sh
cargo add --dev gpui_bench_metrics --rename bench_metrics
```

See the [Criterion setup example](https://docs.rs/gpui_bench_metrics) for
how to configure the measurement and report per-iteration values.
