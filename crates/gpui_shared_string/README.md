# gpui_shared_string

`SharedString` is an immutable string that is cheap to clone. Use it when
several views or tasks need to own the same text without copying a long
string each time.

```rust
use gpui_shared_string::SharedString;

let title = SharedString::from(format!("Document {}", 42));
let tab_label = title.clone();
assert_eq!(tab_label.as_str(), "Document 42");
```

For string literals, `SharedString::new_static("Untitled")` works in a
constant. [GPUI](https://gpui.rs) also re-exports this type as `gpui::SharedString`.

[API reference](https://docs.rs/gpui_shared_string)
