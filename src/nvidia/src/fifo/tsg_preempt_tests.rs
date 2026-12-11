use super::{TsgPreemptTable, TsgSlots, TsgTrack};
extern crate std;
use std::vec::Vec;

/// Group, runlist and channel ids already used by the engine's TSG tracking test.
const GROUP: u32 = 21;
const RUNLIST: u8 = 3;
const OLD_CHANNEL: u32 = 13;
/// `RamfcParameters::channel_id` in the RAMFC image test. Distinct from the TSG default.
const NEW_CHANNEL: u32 = 0x2f;
/// Engine scrubber TSG. Must survive another group's release.
const SCRUB_TSG: u32 = 0xffe;

impl TsgSlots for Vec<TsgTrack> {
    fn entries(&self) -> &[TsgTrack] {
        self
    }

    fn entries_mut(&mut self) -> &mut [TsgTrack] {
        self
    }

    fn push(&mut self, entry: TsgTrack) -> bool {
        Vec::push(self, entry);
        true
    }

    fn retain<F: FnMut(&TsgTrack) -> bool>(&mut self, keep: F) {
        Vec::retain(self, keep);
    }
}

fn table() -> TsgPreemptTable<Vec<TsgTrack>> {
    TsgPreemptTable::new(Vec::new())
}

#[test]
fn reused_group_id_preempts_with_the_tsg_default_before_the_first_submit() {
    let mut tracked = table();
    assert!(tracked.record(GROUP, RUNLIST, OLD_CHANNEL));
    tracked.commit_staged();
    assert_eq!(tracked.preempt_command(GROUP), OLD_CHANNEL);
    assert!(tracked.record(SCRUB_TSG, RUNLIST, OLD_CHANNEL));
    tracked.commit_staged();

    tracked.release(GROUP, false);
    assert!(tracked.record(GROUP, RUNLIST, NEW_CHANNEL));

    assert_eq!(
        tracked.preempt_command(GROUP),
        0x0100_0000 | (GROUP & 0xfff)
    );
    assert_eq!(tracked.preempt_command(SCRUB_TSG), OLD_CHANNEL);

    tracked.commit_staged();
    assert_eq!(tracked.preempt_command(GROUP), NEW_CHANNEL);
}

#[test]
fn pending_retirement_keeps_the_committed_preempt_command() {
    let mut tracked = table();
    assert!(tracked.record(GROUP, RUNLIST, OLD_CHANNEL));
    tracked.commit_staged();

    tracked.release(GROUP, true);
    assert!(tracked.record(GROUP, RUNLIST, NEW_CHANNEL));

    assert_eq!(tracked.preempt_command(GROUP), OLD_CHANNEL);
}
