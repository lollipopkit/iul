//! Duplicate-description merge used by `poll`/`ppoll`.
//!
//! A `poll()` array may name one open file description more than once (the
//! same fd twice, or two fds after `dup`), and their requested event masks must
//! be OR'd so each description is registered once. One pass with a `BTreeMap`
//! keeps registration O(n log n) instead of quadratic.

use std::collections::BTreeMap;

/// First index seen for each description, for `sys_ppoll`'s merge.
#[derive(Default)]
pub(crate) struct Merge {
    first: BTreeMap<usize, usize>,
}

impl Merge {
    pub(crate) fn new() -> Merge {
        Merge::default()
    }

    /// The index this description was first seen at, or `None` if this is it.
    pub(crate) fn find_or_insert(&mut self, fd: usize, index: usize) -> Option<usize> {
        match self.first.entry(fd) {
            std::collections::btree_map::Entry::Occupied(e) => Some(*e.get()),
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(index);
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_entry_for_a_description_wins() {
        let mut m = Merge::new();
        assert_eq!(m.find_or_insert(0x100, 0), None, "the first time");
        assert_eq!(m.find_or_insert(0x200, 1), None);
        assert_eq!(m.find_or_insert(0x100, 2), Some(0), "folds into index 0");
        assert_eq!(m.find_or_insert(0x100, 5), Some(0), "and still index 0");
        assert_eq!(m.find_or_insert(0x200, 9), Some(1));
    }

    #[test]
    fn distinct_descriptions_never_merge() {
        let mut m = Merge::new();
        for i in 0..2000 {
            assert_eq!(m.find_or_insert(0x1000 + i, i), None, "entry {i}");
        }
    }
}
