# gpui_sum_tree

`SumTree` is a persistent B-tree. It stores a summary for each subtree so a
cursor can skip entire branches when seeking. For example, a text buffer
can summarize chunks by byte and line counts, then seek by either measure.

Use `TreeMap` or `TreeSet` for ordered collections with cheap snapshots.
Clones share unchanged branches, so editing one copy preserves the other:

```rust
use gpui_sum_tree::TreeMap;

let mut counts = TreeMap::from_ordered_entries([("open", 2)]);
let snapshot = counts.clone();
counts.insert("open", 3);
assert_eq!(snapshot.get(&"open"), Some(&2));
assert_eq!(counts.get(&"open"), Some(&3));
```

For custom summaries, start with the `Item` and `Summary` traits in the
[API reference](https://docs.rs/gpui_sum_tree).
