# gpui_derive_refineable

This procedural macro generates a companion refinement type and implements
`Refineable` for a struct. For example, deriving `Refineable` on `Style`
generates `StyleRefinement` for partial style updates.

Depend on [gpui_refineable](https://crates.io/crates/gpui_refineable) instead
of this crate directly. It provides both the trait and the derive macro.

[Derive reference](https://docs.rs/gpui_derive_refineable)
