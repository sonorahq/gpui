# gpui_refineable

Derive `Refineable` to apply partial updates to a struct. For example,
a theme can override a label's font size without changing its color.

```sh
cargo add gpui_refineable
```

The derive macro generates paths starting with `::refineable`. Give the
crate that name at the root of `src/main.rs`:

```rust
extern crate gpui_refineable as refineable;

use refineable::Refineable;

#[derive(Clone, Refineable)]
struct Label {
    size: u32,
    color: u32,
}

fn main() {
    let mut label = Label { size: 12, color: 0xff0000 };
    label.refine(&LabelRefinement { size: Some(16), color: None });
    assert_eq!(label.size, 16);
    assert_eq!(label.color, 0xff0000);
}
```

Mark nested fields with `#[refineable]` to update their individual fields
instead of replacing the whole value.

[API reference](https://docs.rs/gpui_refineable)
