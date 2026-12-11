//! Committed TSG preempt command written to `0x2634`.
//!
//! A runlist record only stages the next command. The committed command is
//! replaced when that runlist submit is accepted. Releasing a group id drops
//! its entry, so a later group that reuses the id preempts with the TSG
//! default until its own submit commits. An id that still has a channel
//! retirement pending keeps the committed command.

/// `0x2634` command with bit 24 set and the group id in the low 12 bits.
pub const fn tsg_preempt_command(group: u32) -> u32 {
    0x0100_0000 | (group & 0xfff)
}

/// One TSG whose preempt command is staged until the next accepted runlist submit.
#[derive(Clone, Copy)]
pub struct TsgTrack {
    preempt_command: Option<u32>,
    staged_command: Option<(u8, u32)>,
    pub tsg_id: u32,
    pub runlist: u8,
}

impl TsgTrack {
    pub const fn committed_command(&self) -> Option<u32> {
        self.preempt_command
    }

    fn stage(&mut self, runlist: u8, command: u32) {
        self.staged_command = Some((runlist, command));
    }

    fn clear_staged(&mut self) {
        self.staged_command = None;
    }

    fn commit_staged(&mut self) {
        if let Some((runlist, command)) = self.staged_command.take() {
            self.runlist = runlist;
            self.preempt_command = Some(command);
        }
    }

    fn staged(tsg_id: u32, runlist: u8, command: u32) -> Self {
        Self {
            tsg_id,
            runlist,
            preempt_command: None,
            staged_command: Some((runlist, command)),
        }
    }
}

/// Storage for [`TsgPreemptTable`]. `retain` must drop elements without a slice copy.
pub trait TsgSlots {
    fn entries(&self) -> &[TsgTrack];
    fn entries_mut(&mut self) -> &mut [TsgTrack];
    fn push(&mut self, entry: TsgTrack) -> bool;
    fn retain<F: FnMut(&TsgTrack) -> bool>(&mut self, keep: F);

    fn find(&self, tsg_id: u32) -> Option<&TsgTrack> {
        self.entries().iter().find(|entry| entry.tsg_id == tsg_id)
    }

    fn find_mut(&mut self, tsg_id: u32) -> Option<&mut TsgTrack> {
        self.entries_mut()
            .iter_mut()
            .find(|entry| entry.tsg_id == tsg_id)
    }

    fn for_each_mut<F: FnMut(&mut TsgTrack)>(&mut self, mut visit: F) {
        for entry in self.entries_mut() {
            visit(entry);
        }
    }
}

/// Staged and committed preempt commands for every live TSG id.
pub struct TsgPreemptTable<S> {
    slots: S,
}

impl<S> TsgPreemptTable<S> {
    pub const fn new(slots: S) -> Self {
        Self { slots }
    }
}

impl<S> core::ops::Deref for TsgPreemptTable<S> {
    type Target = S;

    fn deref(&self) -> &S {
        &self.slots
    }
}

impl<S> core::ops::DerefMut for TsgPreemptTable<S> {
    fn deref_mut(&mut self) -> &mut S {
        &mut self.slots
    }
}

impl<S: TsgSlots> TsgPreemptTable<S> {
    /// Stage `command` for `tsg_id`. An existing entry keeps its committed command.
    pub fn record(&mut self, tsg_id: u32, runlist: u8, command: u32) -> bool {
        if let Some(slot) = self.slots.find_mut(tsg_id) {
            slot.stage(runlist, command);
            return true;
        }
        self.slots.push(TsgTrack::staged(tsg_id, runlist, command))
    }

    pub fn clear_staged(&mut self) {
        self.slots.for_each_mut(TsgTrack::clear_staged);
    }

    pub fn commit_staged(&mut self) {
        self.slots.for_each_mut(TsgTrack::commit_staged);
    }

    /// Runlist of a TSG whose preempt command has been committed.
    pub fn committed_runlist(&self, tsg_id: u32) -> Option<u8> {
        let entry = self.slots.find(tsg_id)?;
        entry.committed_command().map(|_| entry.runlist)
    }

    /// Command for `0x2634`. No committed command uses [`tsg_preempt_command`].
    pub fn preempt_command(&self, group: u32) -> u32 {
        self.slots
            .find(group)
            .and_then(TsgTrack::committed_command)
            .unwrap_or_else(|| tsg_preempt_command(group))
    }

    /// Drop `tsg_id` once its hardware id is free. Keep the entry while a channel
    /// retirement still has to preempt with the committed command.
    pub fn release(&mut self, tsg_id: u32, retirement_pending: bool) {
        if retirement_pending {
            return;
        }
        self.slots.retain(|entry| entry.tsg_id != tsg_id);
    }
}

#[cfg(test)]
#[path = "tsg_preempt_tests.rs"]
mod tests;
