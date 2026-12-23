# Working on GPUI examples

- Chapters in `docs/src/` include Rust excerpts by line number. Search for
  the example's filename there after editing it, even if you only changed
  lines above an excerpt. Update affected ranges, run `pnpm --dir website test:docs`
  from the repository root and check that each rendered excerpt still
  illustrates the surrounding explanation.
- The browser gallery compiles selected example sources directly. Check
  [its manifest](../../gpui_platform_web/examples/hello_web/Cargo.toml)
  before introducing native-only dependencies or APIs. If the example is
  in the gallery, test it there as well as on desktop.
- Keep each example focused on the concept it demonstrates. See
  [README.md](README.md) for running examples and registering gallery entries.
