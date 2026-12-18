# gpui_http_client

`HttpClient` lets [GPUI](https://gpui.rs) applications send asynchronous HTTP
requests without requiring a particular networking library. Implement the
trait with your application's transport and use the re-exported `Request`
and `Response` types with `AsyncBody` for streaming data.

Use `BlockedHttpClient` when network access should be disabled. The
`test-support` feature provides `FakeHttpClient` for tests that supply
their own responses.

[API reference](https://docs.rs/gpui_http_client)
