//! The pins that cached system-memory mappings of the built-in UVM node hold
//! (`src/nvidia/kernel/uvm_node.rs`), one table per page tree.
//!
//! A PTE that maps system memory cached (`VOL = 0`) lets the GPU keep lines of those pages in
//! its L2 and write them back later. The pages must stay allocated until the PTE is cleared, the
//! TLB invalidated and the L2 evicted, also when the client frees the memory object while the
//! mapping is still live and a channel still runs. NVIDIA's UVM keeps a duplicate of the memory
//! handle for the life of an external mapping (`uvm_map_external.c`: the `mem_handle` of a
//! `uvm_ext_gpu_map_t`, released through the deferred free list after the unmap). The built-in
//! node takes an export-slot pin on the object's backing in the RM API node instead, and records
//! it here with the VA range it covers.
//!
//! Each record is the VA range `[base, end)` of one mapping. An unmap that has reached the GPU
//! takes the pages it covers away: a range unmapped whole goes, a range cut at one end shrinks,
//! and a range cut in the middle splits into two parts that share the pin (same `group`). A pin
//! is released once no range of its group is left. Without a free slot for the right part, a
//! middle cut keeps the range whole, and the pin then stays until the tree goes.

/// One pinned VA range `[base, end)` of a page tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedRange<P> {
    pub base: u64,
    pub end: u64,
    /// Ranges with the same group are parts of one mapping and share its pin.
    pub group: u32,
    pub pin: P,
}

/// What an unmap of `[base, end)` does to a pinned range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// No page of the range is unmapped.
    Untouched,
    /// Every page of the range is unmapped.
    Whole,
    /// One end of the range is unmapped; what is left.
    Shrink { base: u64, end: u64 },
    /// Pages strictly inside the range are unmapped: the left part ends at `left_end`, the
    /// right part starts at `right_base`.
    Split { left_end: u64, right_base: u64 },
}

/// What an unmap of `[base, end)` does to the pinned range `[range_base, range_end)`.
pub const fn cut(range_base: u64, range_end: u64, base: u64, end: u64) -> Cut {
    if base >= end || base >= range_end || end <= range_base {
        Cut::Untouched
    } else if base <= range_base && end >= range_end {
        Cut::Whole
    } else if base <= range_base {
        Cut::Shrink {
            base: end,
            end: range_end,
        }
    } else if end >= range_end {
        Cut::Shrink {
            base: range_base,
            end: base,
        }
    } else {
        Cut::Split {
            left_end: base,
            right_base: end,
        }
    }
}

/// True when the table holds a pin.
pub fn any_pinned<P>(slots: &[Option<PinnedRange<P>>]) -> bool {
    slots.iter().any(Option::is_some)
}

/// True when an unmap of `[base, end)` touches a pinned range.
pub fn overlaps<P>(slots: &[Option<PinnedRange<P>>], base: u64, end: u64) -> bool {
    slots
        .iter()
        .flatten()
        .any(|range| cut(range.base, range.end, base, end) != Cut::Untouched)
}

/// True when an unmap of `[base, end)` cuts a range in the middle and the table has no free
/// slot for its right part: the caller adds an empty slot first, if it can.
pub fn needs_slot<P>(slots: &[Option<PinnedRange<P>>], base: u64, end: u64) -> bool {
    !slots.iter().any(Option::is_none)
        && slots
            .iter()
            .flatten()
            .any(|range| matches!(cut(range.base, range.end, base, end), Cut::Split { .. }))
}

/// The first group from `from` on (wrapping) that no range of the table uses.
pub fn fresh_group<P>(slots: &[Option<PinnedRange<P>>], from: u32) -> u32 {
    let mut group = from;
    while group_live(slots, group) {
        group = group.wrapping_add(1);
    }
    group
}

/// Records `range` in a free slot; false when there is none (the caller adds a slot).
pub fn insert<P: Copy>(slots: &mut [Option<PinnedRange<P>>], range: PinnedRange<P>) -> bool {
    match slots.iter_mut().find(|slot| slot.is_none()) {
        Some(slot) => {
            *slot = Some(range);
            true
        }
        None => false,
    }
}

/// Takes the pages of `[base, end)` away from the pinned ranges, after their PTEs were cleared,
/// the TLB invalidated and the L2 evicted. `release` gets the pin of every group of which no
/// range is left, once.
pub fn unmap<P: Copy>(
    slots: &mut [Option<PinnedRange<P>>],
    base: u64,
    end: u64,
    mut release: impl FnMut(P),
) {
    for index in 0..slots.len() {
        let Some(range) = slots[index] else {
            continue;
        };
        match cut(range.base, range.end, base, end) {
            Cut::Untouched => {}
            Cut::Whole => {
                slots[index] = None;
                if !group_live(slots, range.group) {
                    release(range.pin);
                }
            }
            Cut::Shrink {
                base: left,
                end: right,
            } => {
                slots[index] = Some(PinnedRange {
                    base: left,
                    end: right,
                    ..range
                });
            }
            Cut::Split {
                left_end,
                right_base,
            } => {
                // without a free slot the range stays whole: still pinned, never too early
                if let Some(free) = slots.iter().position(Option::is_none) {
                    slots[index] = Some(PinnedRange {
                        end: left_end,
                        ..range
                    });
                    slots[free] = Some(PinnedRange {
                        base: right_base,
                        ..range
                    });
                }
            }
        }
    }
}

/// Empties the table when its tree goes (the GPU can no longer walk it and the L2 was
/// evicted): `release` gets each pin once.
pub fn drain<P: Copy>(slots: &mut [Option<PinnedRange<P>>], mut release: impl FnMut(P)) {
    for index in 0..slots.len() {
        if let Some(range) = slots[index].take() {
            if !group_live(slots, range.group) {
                release(range.pin);
            }
        }
    }
}

fn group_live<P>(slots: &[Option<PinnedRange<P>>], group: u32) -> bool {
    slots.iter().flatten().any(|range| range.group == group)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec::Vec;

    const PAGE: u64 = 0x1000;

    fn range(base: u64, pages: u64, group: u32, pin: u32) -> Option<PinnedRange<u32>> {
        Some(PinnedRange {
            base,
            end: base + pages * PAGE,
            group,
            pin,
        })
    }

    fn unmap_pages(slots: &mut [Option<PinnedRange<u32>>], base: u64, pages: u64) -> Vec<u32> {
        let mut released = Vec::new();
        unmap(slots, base, base + pages * PAGE, |pin| released.push(pin));
        released
    }

    #[test]
    fn cut_cases() {
        let (b, e) = (0x10_0000, 0x10_4000);
        assert_eq!(cut(b, e, 0, b), Cut::Untouched);
        assert_eq!(cut(b, e, e, e + PAGE), Cut::Untouched);
        assert_eq!(cut(b, e, b + PAGE, b + PAGE), Cut::Untouched);
        assert_eq!(cut(b, e, b, e), Cut::Whole);
        assert_eq!(cut(b, e, b - PAGE, e + PAGE), Cut::Whole);
        assert_eq!(
            cut(b, e, b - PAGE, b + PAGE),
            Cut::Shrink {
                base: b + PAGE,
                end: e,
            }
        );
        assert_eq!(
            cut(b, e, e - PAGE, e + PAGE),
            Cut::Shrink {
                base: b,
                end: e - PAGE,
            }
        );
        assert_eq!(
            cut(b, e, b + PAGE, e - PAGE),
            Cut::Split {
                left_end: b + PAGE,
                right_base: e - PAGE,
            }
        );
    }

    #[test]
    fn full_unmap_releases_the_pin() {
        let mut slots = [range(0x10_0000, 4, 1, 7), None];
        assert!(overlaps(&slots, 0x10_0000, 0x10_4000));
        assert_eq!(unmap_pages(&mut slots, 0x10_0000, 4), [7]);
        assert!(!any_pinned(&slots));
    }

    #[test]
    fn unrelated_unmap_keeps_everything() {
        let mut slots = [range(0x10_0000, 4, 1, 7), None];
        assert!(!overlaps(&slots, 0x20_0000, 0x20_1000));
        assert!(unmap_pages(&mut slots, 0x20_0000, 1).is_empty());
        assert_eq!(slots[0], range(0x10_0000, 4, 1, 7));
    }

    #[test]
    fn cut_at_the_start_shrinks_and_keeps_the_pin() {
        let mut slots = [range(0x10_0000, 4, 1, 7)];
        assert!(unmap_pages(&mut slots, 0x10_0000, 1).is_empty());
        assert_eq!(slots[0], range(0x10_1000, 3, 1, 7));
        assert_eq!(unmap_pages(&mut slots, 0x10_1000, 3), [7]);
        assert!(!any_pinned(&slots));
    }

    #[test]
    fn cut_at_the_end_shrinks_and_keeps_the_pin() {
        let mut slots = [range(0x10_0000, 4, 1, 7)];
        assert!(unmap_pages(&mut slots, 0x10_3000, 2).is_empty());
        assert_eq!(slots[0], range(0x10_0000, 3, 1, 7));
        assert_eq!(unmap_pages(&mut slots, 0x10_0000, 3), [7]);
    }

    #[test]
    fn middle_cut_splits_and_releases_after_both_parts() {
        let mut slots = [range(0x10_0000, 4, 1, 7), None, range(0x20_0000, 1, 2, 8)];
        assert!(!needs_slot(&slots, 0x10_1000, 0x10_3000));
        assert!(unmap_pages(&mut slots, 0x10_1000, 2).is_empty());
        assert_eq!(slots[0], range(0x10_0000, 1, 1, 7));
        assert_eq!(slots[1], range(0x10_3000, 1, 1, 7));
        // the left part goes, the right part still holds the pin
        assert!(unmap_pages(&mut slots, 0x10_0000, 1).is_empty());
        assert_eq!(unmap_pages(&mut slots, 0x10_3000, 1), [7]);
        assert_eq!(slots, [None, None, range(0x20_0000, 1, 2, 8)]);
    }

    #[test]
    fn one_unmap_over_both_parts_releases_once() {
        let mut slots = [range(0x10_0000, 4, 1, 7), None];
        assert!(unmap_pages(&mut slots, 0x10_1000, 1).is_empty());
        assert_eq!(unmap_pages(&mut slots, 0x10_0000, 4), [7]);
        assert!(!any_pinned(&slots));
    }

    #[test]
    fn middle_cut_without_a_free_slot_keeps_the_range_whole() {
        let mut slots = [range(0x10_0000, 4, 1, 7)];
        assert!(needs_slot(&slots, 0x10_1000, 0x10_2000));
        assert!(unmap_pages(&mut slots, 0x10_1000, 1).is_empty());
        assert_eq!(slots[0], range(0x10_0000, 4, 1, 7));
        // the rest goes; the pages of the hole keep the pin until the tree goes
        assert!(unmap_pages(&mut slots, 0x10_0000, 1).is_empty());
        assert!(unmap_pages(&mut slots, 0x10_2000, 2).is_empty());
        assert_eq!(slots[0], range(0x10_1000, 1, 1, 7));
    }

    #[test]
    fn tree_teardown_releases_each_pin_once() {
        let mut slots = [
            range(0x10_0000, 4, 1, 7),
            None,
            range(0x20_0000, 2, 2, 8),
            range(0x30_0000, 1, 3, 7),
        ];
        assert!(unmap_pages(&mut slots, 0x10_1000, 1).is_empty());
        assert!(slots[1].is_some());
        let mut released = Vec::new();
        drain(&mut slots, |pin| released.push(pin));
        // group 1 (split in two) once, group 2, and group 3, a second mapping of pin 7
        assert_eq!(released, [7, 8, 7]);
        assert!(!any_pinned(&slots));
    }

    #[test]
    fn a_free_slot_is_reused() {
        let mut slots = [range(0x10_0000, 1, 1, 7), range(0x20_0000, 1, 2, 8)];
        let extra = PinnedRange {
            base: 0x30_0000,
            end: 0x30_1000,
            group: 3,
            pin: 9,
        };
        assert!(!insert(&mut slots, extra));
        assert_eq!(unmap_pages(&mut slots, 0x10_0000, 1), [7]);
        assert!(insert(&mut slots, extra));
        assert_eq!(slots[0], Some(extra));
        assert_eq!(slots[1], range(0x20_0000, 1, 2, 8));
    }

    #[test]
    fn fresh_group_skips_live_groups_and_wraps() {
        let slots = [range(0, 1, u32::MAX, 1), range(PAGE, 1, 0, 2), None];
        assert_eq!(fresh_group(&slots, 5), 5);
        assert_eq!(fresh_group(&slots, u32::MAX), 1);
        let empty: [Option<PinnedRange<u32>>; 0] = [];
        assert_eq!(fresh_group(&empty, 3), 3);
    }
}
