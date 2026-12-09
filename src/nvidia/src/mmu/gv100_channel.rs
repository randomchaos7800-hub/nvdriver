//! Selected physical GV100 channel/preempt/FB-flush operations from exact580.
//! No channel allocation/scheduling or root installation is supplied here.
use crate::gpu::{
    registers::RegisterIo,
    timeout::{self, GpuId, Session},
    RuntimeVariant,
};
use nv_rs_abi::NvStatus;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Id(u16);
impl Id {
    pub fn new(id: u32) -> Result<Self, NvStatus> {
        if id < 4096 {
            Ok(Self(id as u16))
        } else {
            Err(NvStatus::INVALID_ARGUMENT)
        }
    }
    pub const fn value(self) -> u32 {
        self.0 as u32
    }
}
fn physical(variant: RuntimeVariant) -> Result<(), NvStatus> {
    if variant == RuntimeVariant::PfMonolithic {
        Ok(())
    } else {
        Err(NvStatus::NOT_SUPPORTED)
    }
}
/// _nv027717rm's original status projection; bit2 is scheduled state3/8,
/// bit1 is raw28 (the PDB caller checks mask2), not a fabricated idle bit.
pub fn channel_status_flags(raw: u32) -> u32 {
    let state = (raw >> 24) & 15;
    let mut flags = ((raw >> 27) & 2) | (raw & 1) | if state == 3 || state == 8 { 4 } else { 0 };
    if state.wrapping_sub(2) & !2 == 0 || state.wrapping_sub(10) < 5 {
        flags |= 8;
    }
    flags |= (raw & 2) << 4;
    if state == 1 {
        flags |= 16;
    } else if state == 5 {
        flags |= 64;
    }
    flags
}

/// Returns `true` when `NV_PCCSR_CHANNEL` (`0x800004 + 8*chid`) indicates the channel is
/// disabled (`ENABLE == 0`), off its runlist (`NEXT == 0`), and neither on a PBDMA nor on
/// any engine (`STATUS <= 4`: `IDLE`, `PENDING`, `PENDING_CTX_RELOAD`, `PENDING_ACQUIRE`,
/// or `PENDING_ACQ_CTX_RELOAD`; loaded states are `5..=14` on Pascal and Volta).
///
/// A disabled, off-runlist channel with an unconsumed doorbell remains in `STATUS = 1`
/// (`PENDING`) with `BUSY = 1` (`0x1100_0000`) because PFIFO will never schedule it; once
/// `TSG_PREEMPT` and `ENG_RUNLIST` `PENDING` have cleared, unbinding it is safe.
pub const fn ccsr_channel_off_hardware(raw: u32) -> bool {
    if raw == u32::MAX {
        return false;
    }
    let enable = raw & 1;
    let next = (raw >> 1) & 1;
    let status = (raw >> 24) & 0xf;
    enable == 0 && next == 0 && status <= 4
}
pub fn channel_matches<B: RegisterIo>(
    io: &mut B,
    variant: RuntimeVariant,
    id: Id,
    mask: u32,
    all: bool,
) -> Result<bool, NvStatus> {
    physical(variant)?;
    let flags = channel_status_flags(io.read32(0x800004 + id.value() * 8)?);
    Ok(if all {
        flags & mask == mask
    } else {
        flags & mask != 0
    })
}
/// _nv028059rm engine/PBDMA status predicate for a TSG group. Invalid status
/// assertions in the original do not change its final boolean projection.
pub fn pbdma_references_tsg(raw: u32, tsg: Id) -> bool {
    raw & 0xe000 != 0
        && ((raw & 0x1000 != 0 && raw & 0xfff == tsg.value())
            || (raw & 0x10008000 == 0x10008000 && (raw >> 16) & 0xfff == tsg.value()))
}
/// _nv028037rm engine status predicate after engine-index resolution succeeded.
pub fn engine_references_channel_or_tsg(raw: u32, channel: Id, tsg: Id) -> bool {
    let state = (raw >> 13) & 7;
    if state == 0 {
        return false;
    }
    let is_tsg = raw & 0x1000 != 0;
    let wanted = if is_tsg { tsg.value() } else { channel.value() };
    if ((6..8).contains(&state) || state == 1) && raw & 0xfff == wanted {
        return true;
    }
    let next_state = (raw >> 13) & 5;
    next_state == 5 && (raw >> 16) & 0xfff == wanted
}
/// Exact GV100 fault-buffer register pair, with the caller-provided FB register
/// delta (GPU FB object+0x8e0). Queue0 is NON-replayable, queue1 replayable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultBufferRegisters {
    get: u32,
    put: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultQueueSnapshot {
    pub get_before: u32,
    pub put: u32,
    pub get_after: u32,
    pub epoch_before: u64,
    pub epoch_after: u64,
    pub pointer_error_flags: u32,
}
impl FaultQueueSnapshot {
    /// This is the original pointer/epoch predicate only. It does not prove
    /// channel quiescence or authorize ignoring pointer-error/overflow flags.
    pub fn original_stable_empty(&self) -> bool {
        self.get_before == self.put
            && self.get_before == self.get_after
            && self.epoch_before == self.epoch_after
    }
}
impl FaultBufferRegisters {
    pub fn new(fb_register_delta: u32, queue: u8) -> Result<Self, NvStatus> {
        if queue >= 2 || fb_register_delta & 3 != 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let get = fb_register_delta
            .checked_add(0x100e2c + u32::from(queue) * 20)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        let put = get.checked_add(4).ok_or(NvStatus::INVALID_ARGUMENT)?;
        Ok(Self { get, put })
    }
    /// Caller owns the original GPU/FIFO/fault-buffer locks and has unscheduled
    /// relevant channels. The epoch is the actual owned fault-buffer software
    /// wrap counter; a fabricated zero is not an equivalent lifetime protocol.
    pub fn snapshot<B: RegisterIo>(
        &self,
        io: &mut B,
        variant: RuntimeVariant,
        epoch: &core::sync::atomic::AtomicU64,
    ) -> Result<FaultQueueSnapshot, NvStatus> {
        use core::sync::atomic::Ordering;
        physical(variant)?;
        let epoch_before = epoch.load(Ordering::Acquire);
        let before = io.read32(self.get)?;
        let put = io.read32(self.put)?;
        let after = io.read32(self.get)?;
        let epoch_after = epoch.load(Ordering::Acquire);
        Ok(FaultQueueSnapshot {
            get_before: before & 0xfffff,
            put: put & 0xfffff,
            get_after: after & 0xfffff,
            epoch_before,
            epoch_after,
            pointer_error_flags: (before | put | after) & 0xc0000000,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreemptTarget {
    Channel(Id),
    Tsg(Id),
}
/// Caller owns the channel/group, GPU locks and descriptor pins, has validated
/// channel/group shape, and selected the exact HAL. This writes the actual
/// preempt register; success means issuance only, never completed quiescence.
pub fn issue_preempt<B: RegisterIo>(
    io: &mut B,
    variant: RuntimeVariant,
    target: PreemptTarget,
) -> Result<(), NvStatus> {
    physical(variant)?;
    let value = match target {
        PreemptTarget::Channel(id) => id.value(),
        PreemptTarget::Tsg(id) => id.value() | 0x1000000,
    };
    io.write32(0x2634, value)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlushState {
    NotStarted,
    InFlight,
    Complete,
    RecoveryRequired,
    Aborted,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Backend(NvStatus),
    Timeout,
    SafetyCap,
    GpuUnavailable,
    SessionGpuMismatch,
    State,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Poll {
    Pending,
    Complete,
}
/// Ownership (e.g. frozen instance pin) is retained even if the trigger store or
/// a later read/timeout fails. Complete means this FB flush only, not a PDB/TLB
/// operation or whole-channel quiescence.
pub struct FbFlush<P> {
    owner: P,
    state: FlushState,
    gpu: GpuId,
    remaining: u32,
    last_timeout: NvStatus,
}
pub struct StartFailure<P> {
    pub error: Error,
    pub operation: FbFlush<P>,
}
fn usable(s: &timeout::GpuState) -> bool {
    s.attached_915 && !s.reset_917 && s.reset_918 == 0 && !s.reset_926
}
impl<P> FbFlush<P> {
    /// The caller must execute original thread-timeout reset (_nv059492) first,
    /// using the real current-thread owner. Its executed NV return is ignored by
    /// the original; an unavailable reset backend must not reach this function.
    /// Session::begin executes original default-timeout setup before trigger.
    pub fn start_after_thread_reset<B: RegisterIo + timeout::Io>(
        io: &mut B,
        session: &mut Session,
        variant: RuntimeVariant,
        gpu: GpuId,
        blocked_91e: bool,
        owner: P,
    ) -> Result<Self, StartFailure<P>> {
        let mut operation = Self {
            owner,
            state: FlushState::NotStarted,
            gpu,
            remaining: 0,
            last_timeout: NvStatus::OK,
        };
        let mut start = || -> Result<(), Error> {
            physical(variant).map_err(Error::Backend)?;
            if session.gpu_id() != Some(gpu) {
                return Err(Error::SessionGpuMismatch);
            }
            operation.remaining = session.begin(io).map_err(Error::Backend)?.get();
            operation.state = FlushState::RecoveryRequired;
            io.write32(0x70000, 1).map_err(Error::Backend)?;
            let s = io.gpu_state(gpu).map_err(Error::Backend)?;
            if blocked_91e || !usable(&s) {
                operation.state = FlushState::Aborted;
                return Err(Error::GpuUnavailable);
            }
            operation.state = FlushState::InFlight;
            Ok(())
        };
        match start() {
            Ok(()) => Ok(operation),
            Err(error) => Err(StartFailure { error, operation }),
        }
    }
    pub fn state(&self) -> FlushState {
        self.state
    }
    pub fn owner(&self) -> &P {
        &self.owner
    }
    /// One bounded iteration: read completion first, then prior clock expiry,
    /// then fresh GPU state, then the original timeoutCheck(line0x2a3). A clear
    /// hardware status wins over prior clock expiry, matching original while().
    pub fn poll<B: RegisterIo + timeout::Io>(
        &mut self,
        io: &mut B,
        session: &mut Session,
    ) -> Result<Poll, Error> {
        if self.state == FlushState::Complete {
            return Ok(Poll::Complete);
        }
        if self.state != FlushState::InFlight {
            return Err(Error::State);
        }
        let result = (|| {
            if session.gpu_id() != Some(self.gpu) {
                return Err(Error::SessionGpuMismatch);
            }
            if io.read32(0x70000).map_err(Error::Backend)? & 3 == 0 {
                return Ok(Poll::Complete);
            }
            if self.last_timeout == timeout::EXPIRED {
                return Err(Error::Timeout);
            }
            if !usable(&io.gpu_state(self.gpu).map_err(Error::Backend)?) {
                return Err(Error::GpuUnavailable);
            }
            if self.remaining == 0 {
                return Err(Error::SafetyCap);
            }
            self.remaining -= 1;
            self.last_timeout = session.check(io, 0x2a3).map_err(Error::Backend)?;
            // _nv049819rm after timeoutCheck is an actual no-op in this binary.
            Ok(Poll::Pending)
        })();
        match result {
            Ok(Poll::Complete) => {
                self.state = FlushState::Complete;
                Ok(Poll::Complete)
            }
            Ok(Poll::Pending) => Ok(Poll::Pending),
            Err(error) => {
                self.state = if error == Error::GpuUnavailable {
                    FlushState::Aborted
                } else {
                    FlushState::RecoveryRequired
                };
                Err(error)
            }
        }
    }
    /// Inspection/teardown owner recovery, not authorization to unpin or free.
    /// Caller must inspect the returned state and perform real hardware recovery.
    pub fn into_owner(self) -> (P, FlushState) {
        (self.owner, self.state)
    }
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use core::num::NonZeroU32;
    use std::{vec, vec::Vec};
    mod oracle {
        include!("channel_oracle_vectors.rs");
    }
    #[test]
    fn original_binary_instruction_predicates() {
        let channel = Id::new(7).unwrap();
        let tsg = Id::new(42).unwrap();
        for &(kind, raw, mask, all, expected) in oracle::VECTORS {
            let actual = match kind {
                0 => {
                    let flags = channel_status_flags(raw);
                    if all != 0 {
                        flags & mask == mask
                    } else {
                        flags & mask != 0
                    }
                }
                1 => pbdma_references_tsg(raw, tsg),
                2 => engine_references_channel_or_tsg(raw, channel, tsg),
                _ => unreachable!(),
            };
            assert_eq!(actual, expected, "kind={kind} raw={raw:#x}");
        }
    }
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Read(u32),
        Write(u32, u32),
        Tick,
        Time,
        Gpu,
    }
    struct Io {
        events: Vec<Event>,
        raw: u32,
        now: u64,
        attached: bool,
        fail_read: bool,
        fail_write: bool,
    }
    impl Io {
        fn new() -> Self {
            Self {
                events: Vec::new(),
                raw: 1,
                now: 0,
                attached: true,
                fail_read: false,
                fail_write: false,
            }
        }
    }
    impl RegisterIo for Io {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.events.push(Event::Read(offset));
            if self.fail_read {
                Err(NvStatus(0x51))
            } else {
                Ok(self.raw)
            }
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.events.push(Event::Write(offset, value));
            if self.fail_write {
                Err(NvStatus(0x52))
            } else {
                Ok(())
            }
        }
    }
    impl timeout::Io for Io {
        fn monotonic_ns(&mut self) -> Result<u64, NvStatus> {
            self.events.push(Event::Time);
            Ok(self.now)
        }
        fn tick_resolution_ns(&mut self) -> Result<u64, NvStatus> {
            self.events.push(Event::Tick);
            Ok(0)
        }
        fn gpu_state(&mut self, _: GpuId) -> Result<timeout::GpuState, NvStatus> {
            self.events.push(Event::Gpu);
            Ok(timeout::GpuState {
                attached_915: self.attached,
                reset_917: false,
                reset_918: 0,
                reset_926: false,
                emulation_90e: false,
                timer_present: false,
            })
        }
        fn timer_candidates(&mut self, _: GpuId) -> Result<timeout::TimerCandidates, NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }
        fn gpu_time_ns(&mut self, _: GpuId) -> Result<u64, NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }
        fn gpu_delay_ns(&mut self, _: GpuId, _: u64) -> Result<(), NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }
        fn os_delay_us(&mut self, _: u32) -> Result<(), NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }
        fn yield_cpu(&mut self, _: Option<GpuId>, _: bool) -> Result<(), NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }
        fn thread_timeout(&mut self, _: Option<GpuId>) -> Result<NvStatus, NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }
        fn journal_timeout(&mut self, _: Option<GpuId>, _: u32) -> Result<(), NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }
        fn log_gpu_deadline(&mut self, _: u64, _: u64) -> Result<(), NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }
    }
    fn session(cap: u32) -> Session {
        Session::new(
            timeout::Data {
                default_us: 1,
                default_flags: timeout::OS_TIMER
                    | timeout::BYPASS_THREAD_STATE
                    | timeout::BYPASS_CPU_YIELD
                    | timeout::BYPASS_JOURNAL,
                gpu: Some(GpuId(1)),
            },
            NonZeroU32::new(cap).unwrap(),
        )
    }
    fn start(io: &mut Io, timer: &mut Session) -> FbFlush<u32> {
        match FbFlush::start_after_thread_reset(
            io,
            timer,
            RuntimeVariant::PfMonolithic,
            GpuId(1),
            false,
            7,
        ) {
            Ok(op) => op,
            Err(_) => panic!("start"),
        }
    }
    #[test]
    fn exact_nonreplayable_fault_snapshot_order_and_epoch_stability() {
        use core::sync::atomic::{AtomicU64, Ordering};
        struct Registers<'a> {
            epoch: &'a AtomicU64,
            read_count: usize,
            offsets: Vec<u32>,
            advance: bool,
        }
        impl RegisterIo for Registers<'_> {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.offsets.push(offset);
                self.read_count += 1;
                if self.advance && self.read_count == 3 {
                    self.epoch.fetch_add(1, Ordering::Release);
                }
                Ok(0xc0000005)
            }
            fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
                panic!("read-only snapshot")
            }
        }
        let epoch = AtomicU64::new(9);
        let registers = FaultBufferRegisters::new(0x200, 0).unwrap();
        let mut io = Registers {
            epoch: &epoch,
            read_count: 0,
            offsets: Vec::new(),
            advance: false,
        };
        let snapshot = registers
            .snapshot(&mut io, RuntimeVariant::PfMonolithic, &epoch)
            .unwrap();
        assert!(snapshot.original_stable_empty());
        assert_eq!(snapshot.pointer_error_flags, 0xc0000000);
        assert_eq!(io.offsets, vec![0x10102c, 0x101030, 0x10102c]);
        io.advance = true;
        io.read_count = 0;
        assert!(!registers
            .snapshot(&mut io, RuntimeVariant::PfMonolithic, &epoch)
            .unwrap()
            .original_stable_empty());
        assert_eq!(
            FaultBufferRegisters::new(0, 2),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            FaultBufferRegisters::new(u32::MAX - 3, 0),
            Err(NvStatus::INVALID_ARGUMENT)
        );
    }
    #[test]
    fn physical_preempt_and_status_offsets_preserve_hardware_meaning() {
        let mut io = Io::new();
        io.raw = 1 << 28;
        assert_eq!(
            channel_matches(
                &mut io,
                RuntimeVariant::PfMonolithic,
                Id::new(7).unwrap(),
                2,
                true
            ),
            Ok(true)
        );
        issue_preempt(
            &mut io,
            RuntimeVariant::PfMonolithic,
            PreemptTarget::Tsg(Id::new(42).unwrap()),
        )
        .unwrap();
        issue_preempt(
            &mut io,
            RuntimeVariant::PfMonolithic,
            PreemptTarget::Channel(Id::new(7).unwrap()),
        )
        .unwrap();
        assert_eq!(
            io.events,
            vec![
                Event::Read(0x80003c),
                Event::Write(0x2634, 0x100002a),
                Event::Write(0x2634, 7)
            ]
        );
        assert_eq!(Id::new(4096), Err(NvStatus::INVALID_ARGUMENT));
        for variant in [RuntimeVariant::Vf, RuntimeVariant::PfKernelOnly] {
            let count = io.events.len();
            assert_eq!(
                issue_preempt(&mut io, variant, PreemptTarget::Tsg(Id::new(1).unwrap())),
                Err(NvStatus::NOT_SUPPORTED)
            );
            assert_eq!(io.events.len(), count);
        }
    }
    #[test]
    fn foreign_gpu_timeout_sessions_are_rejected_before_register_access() {
        let mut io = Io::new();
        let mut timer = session(1);
        let fail = match FbFlush::start_after_thread_reset(
            &mut io,
            &mut timer,
            RuntimeVariant::PfMonolithic,
            GpuId(2),
            false,
            7,
        ) {
            Err(f) => f,
            Ok(_) => panic!("foreign GPU accepted"),
        };
        assert_eq!(fail.error, Error::SessionGpuMismatch);
        assert!(io.events.is_empty());
        assert_eq!(fail.operation.into_owner(), (7, FlushState::NotStarted));
        let mut operation = start(&mut io, &mut timer);
        let before = io.events.len();
        let mut wrong = Session::new(
            timeout::Data {
                default_us: 1,
                default_flags: timeout::OS_TIMER,
                gpu: Some(GpuId(2)),
            },
            NonZeroU32::new(1).unwrap(),
        );
        assert_eq!(
            operation.poll(&mut io, &mut wrong),
            Err(Error::SessionGpuMismatch)
        );
        assert_eq!(io.events.len(), before);
        assert_eq!(operation.into_owner(), (7, FlushState::RecoveryRequired));
    }
    #[test]
    fn actual_fb_trigger_poll_and_prior_expiry_order() {
        let mut io = Io::new();
        let mut timer = session(4);
        let mut op = start(&mut io, &mut timer);
        assert_eq!(
            io.events,
            vec![
                Event::Tick,
                Event::Time,
                Event::Write(0x70000, 1),
                Event::Gpu
            ]
        );
        assert_eq!(op.poll(&mut io, &mut timer), Ok(Poll::Pending));
        io.now = 2000;
        assert_eq!(op.poll(&mut io, &mut timer), Ok(Poll::Pending));
        io.raw = 0;
        assert_eq!(op.poll(&mut io, &mut timer), Ok(Poll::Complete));
        assert_eq!(op.state(), FlushState::Complete);
        assert_eq!(op.into_owner(), (7, FlushState::Complete));
    }
    #[test]
    fn timeout_and_safety_cap_keep_owner_and_never_become_complete() {
        let mut io = Io::new();
        let mut timer = session(5);
        let mut op = start(&mut io, &mut timer);
        io.now = 2000;
        assert_eq!(op.poll(&mut io, &mut timer), Ok(Poll::Pending));
        assert_eq!(op.poll(&mut io, &mut timer), Err(Error::Timeout));
        assert_eq!(op.into_owner(), (7, FlushState::RecoveryRequired));
        let mut io = Io::new();
        let mut timer = session(1);
        let mut op = start(&mut io, &mut timer);
        assert_eq!(op.poll(&mut io, &mut timer), Ok(Poll::Pending));
        assert_eq!(op.poll(&mut io, &mut timer), Err(Error::SafetyCap));
        assert_eq!(op.into_owner(), (7, FlushState::RecoveryRequired));
    }
    #[test]
    fn failed_trigger_retains_noncopy_resource_until_explicit_owner_recovery() {
        use std::{cell::Cell, rc::Rc};
        struct Owner(Rc<Cell<u32>>);
        impl Drop for Owner {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }
        let drops = Rc::new(Cell::new(0));
        let owner = Owner(drops.clone());
        let mut io = Io::new();
        let mut timer = session(1);
        io.fail_write = true;
        let failure = match FbFlush::start_after_thread_reset(
            &mut io,
            &mut timer,
            RuntimeVariant::PfMonolithic,
            GpuId(1),
            false,
            owner,
        ) {
            Err(f) => f,
            Ok(_) => panic!("trigger unexpectedly succeeded"),
        };
        assert_eq!(drops.get(), 0);
        assert_eq!(failure.operation.state(), FlushState::RecoveryRequired);
        let (owner, state) = failure.operation.into_owner();
        assert_eq!(state, FlushState::RecoveryRequired);
        assert_eq!(drops.get(), 0);
        drop(owner);
        assert_eq!(drops.get(), 1);
    }
    #[test]
    fn failed_trigger_read_or_gpu_removal_retains_incomplete_owner() {
        let mut io = Io::new();
        let mut timer = session(1);
        io.fail_write = true;
        let fail = match FbFlush::start_after_thread_reset(
            &mut io,
            &mut timer,
            RuntimeVariant::PfMonolithic,
            GpuId(1),
            false,
            9,
        ) {
            Err(f) => f,
            Ok(_) => panic!("write unexpectedly succeeded"),
        };
        assert_eq!(fail.error, Error::Backend(NvStatus(0x52)));
        assert_eq!(
            fail.operation.into_owner(),
            (9, FlushState::RecoveryRequired)
        );
        let mut io = Io::new();
        let mut timer = session(1);
        let mut op = start(&mut io, &mut timer);
        io.fail_read = true;
        assert_eq!(
            op.poll(&mut io, &mut timer),
            Err(Error::Backend(NvStatus(0x51)))
        );
        assert_eq!(op.into_owner(), (7, FlushState::RecoveryRequired));
        let mut io = Io::new();
        let mut timer = session(1);
        let mut op = start(&mut io, &mut timer);
        io.attached = false;
        assert_eq!(op.poll(&mut io, &mut timer), Err(Error::GpuUnavailable));
        assert_eq!(op.into_owner(), (7, FlushState::Aborted));
    }

    #[test]
    fn ccsr_channel_off_hardware_accepts_disabled_pending_and_rejects_loaded_states() {
        // Live Pascal/Volta idle and disabled-PENDING (0x1100_0000) scrub channel states.
        assert!(ccsr_channel_off_hardware(0x0000_0000));
        assert!(ccsr_channel_off_hardware(0x1100_0000));
        for status in 0u32..=4 {
            let raw = (1 << 28) | (status << 24);
            assert!(
                ccsr_channel_off_hardware(raw),
                "status {status} off hardware must be unbindable ({raw:#x})"
            );
        }
        // States 5..=14 are ON_PBDMA* / ON_ENG*; 15 is invalid/N/A.
        for status in 5u32..=15 {
            let raw = (1 << 28) | (status << 24);
            assert!(
                !ccsr_channel_off_hardware(raw),
                "status {status} loaded on hardware must NOT be unbindable ({raw:#x})"
            );
        }
        // ENABLE=1, NEXT=1, and PCI disconnect (u32::MAX) must be rejected.
        assert!(!ccsr_channel_off_hardware(0x0000_0001));
        assert!(!ccsr_channel_off_hardware(0x0000_0002));
        assert!(!ccsr_channel_off_hardware(0x1100_0001));
        assert!(!ccsr_channel_off_hardware(0x1100_0002));
        assert!(!ccsr_channel_off_hardware(u32::MAX));
    }
}
