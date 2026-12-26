//! GP102 engine interrupts for the Pascal runtime on an MSI vector of the GPU's own.
//!
//! Between `activate_legacy_runtime` and `deactivate_runtime` in `adapter_start.rs` (GP102 only):
//! - allocates one MSI vector (`nv_rs_irq_prepare`);
//! - enables PMC non-stall bits for GR and CE0..3 (`0x164`) and, with `gp102_events` bit 1,
//!   GR's PMC stall bit (`0x160`);
//! - top half clears non-stall sources, masks GR's stall bit and foreign enabled stall bits,
//!   and re-arms MSI (`0x88704 = 0`) unless BAR0 failed;
//! - `stop` closes the vector; the slot itself is freed by `release_stopped`, which
//!   `deactivate_runtime` calls under `nv_rs_rmapi_lock` (the lock `retry` runs under);
//! - IRQ thread services GR stall via `nv_rs_rmapi_service_interrupts_for_gpu` under a tried
//!   RM API node lock, re-enables GR's stall bit once clear, and posts non-stall slots via
//!   `nv_rs_rmapi_engine_events`.
//!
//! Lock hierarchy: `gp102_events_lock` (`spin_lock_irqsave`) is a strict leaf lock
//! (`nv_rs_rm_api_lock -> nv_rs_rmapi_lock -> irq->transition -> irq->top_lock -> gp102_events_lock`).
//! Never call `nv_rs_irq_*`, `nv_rs_rmapi_*`, `sleep_us`, `ga10x_gsp::{note,error}`, or
//! `nv_rs_bringup_note` while holding `EventsLock`.

use core::cell::UnsafeCell;
use core::ffi::c_void;

use crate::ga10x_gsp;
use crate::irq::{IrqCallbacks, HANDLED, MSI, NONE, WAKE_THREAD};
use crate::rmapi_node::RmapiNodeLockGuard;
use nv_rs_core::gpu::gp102_nonstall::{self as ns, flags, mode, note, Bar0, PtopError, Routing};

unsafe extern "C" {
    fn nv_rs_irq_prepare(
        pci: *mut c_void,
        allowed: u32,
        max_vectors: u32,
        ops: *const IrqCallbacks,
        ctx: *mut c_void,
        out: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_irq_arm(irq: *mut c_void) -> i32;
    fn nv_rs_irq_close(irq: *mut c_void) -> i32;
    fn nv_rs_irq_close_lost(irq: *mut c_void) -> i32;
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_rmapi_engine_events(gpu: u32, mask: u32) -> i32;
    fn nv_rs_rmapi_engine_events_later();
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_gp102_events() -> u32;
    fn nv_rs_gp102_events_lock() -> usize;
    fn nv_rs_gp102_events_unlock(flags: usize);
}

const EIO: i32 = -5;
const ENODEV: i32 = -19;
const LOCK_TRIES: u32 = 2000;
const MAX_GP102: usize = 8;

struct Io {
    pci: *mut c_void,
    /// An access was refused (the device is gone). Reads then return all ones.
    failed: bool,
}

impl Io {
    fn new(pci: *mut c_void) -> Self {
        Self { pci, failed: false }
    }
}

impl Bar0 for Io {
    fn rd(&mut self, offset: u32) -> u32 {
        if self.failed {
            return u32::MAX;
        }
        let mut v = u32::MAX;
        // SAFETY: `self.pci` is a live PCI adapter handle valid for IRQ-safe BAR0 reads.
        self.failed |= unsafe { nv_rs_pci_read32_irq(self.pci, u64::from(offset), &mut v) } != 0;
        v
    }
    fn wr(&mut self, offset: u32, value: u32) {
        if self.failed {
            return;
        }
        // SAFETY: `self.pci` is a live PCI adapter handle valid for IRQ-safe BAR0 writes.
        self.failed |= unsafe { nv_rs_pci_write32_irq(self.pci, u64::from(offset), value) } != 0;
    }
    fn failed(&self) -> bool {
        self.failed
    }
}

/// Leaf `spin_lock_irqsave` guard serializing all `GP102` table and `Entry` state transitions
/// across hard-IRQ top half, IRQ thread, deferred `retry`, `recheck_parked_stall`, and `start`/`stop`.
struct EventsLock(usize);

impl EventsLock {
    fn acquire() -> Self {
        // SAFETY: `nv_rs_gp102_events_lock` acquires the leaf `gp102_events_lock` via
        // `spin_lock_irqsave` and returns saved IRQ flags for the matching unlock in `Drop`.
        Self(unsafe { nv_rs_gp102_events_lock() })
    }
}

impl Drop for EventsLock {
    fn drop(&mut self) {
        // SAFETY: `self.0` holds the IRQ flags returned by `nv_rs_gp102_events_lock`.
        unsafe { nv_rs_gp102_events_unlock(self.0) };
    }
}

/// One GP102's interrupt state. Every field is accessed exclusively while holding [`EventsLock`].
struct Entry {
    pci: *mut c_void,
    irq: *mut c_void,
    gpu: u32,
    routing: Routing,
    owned_nonstall: u32,
    owned_stall: u32,
    nonstall: u32,
    on: bool,
    lost: bool,
    /// Stopped with its interrupt closed; the slot is freed by `release_stopped`.
    closed: bool,
    close_failed: bool,
    pending: u32,
    stall_pending: bool,
    stall_deferred: bool,
    stall_parked: bool,
    stall_requeues: u32,
    stall_recheck_ns: Option<u64>,
    stall_off: bool,
    stall_win_start: u64,
    stall_win_count: u32,
    tripped: bool,
    trip_logged: bool,
    first_logged: bool,
    win_start: u64,
    win_count: u32,
    stuck: u32,
    foreign: u32,
    flags: u32,
    seen: u32,
    registered: u32,
    irqs: u64,
    posts: u64,
    stall_serviced: u64,
}

impl Entry {
    const fn empty() -> Self {
        Self {
            pci: core::ptr::null_mut(),
            irq: core::ptr::null_mut(),
            gpu: 0,
            routing: Routing::NONE,
            owned_nonstall: 0,
            owned_stall: 0,
            nonstall: 0,
            on: false,
            lost: false,
            closed: false,
            close_failed: false,
            pending: 0,
            stall_pending: false,
            stall_deferred: false,
            stall_parked: false,
            stall_requeues: 0,
            stall_recheck_ns: None,
            stall_off: false,
            stall_win_start: 0,
            stall_win_count: 0,
            tripped: false,
            trip_logged: false,
            first_logged: false,
            win_start: 0,
            win_count: 0,
            stuck: 0,
            foreign: 0,
            flags: 0,
            seen: 0,
            registered: 0,
            irqs: 0,
            posts: 0,
            stall_serviced: 0,
        }
    }

    /// Resets all runtime fields in-place without constructing a temporary `Entry` on the stack.
    fn reset_fields(&mut self) {
        self.irq = core::ptr::null_mut();
        self.gpu = 0;
        self.routing = Routing::NONE;
        self.owned_nonstall = 0;
        self.owned_stall = 0;
        self.nonstall = 0;
        self.on = false;
        self.lost = false;
        self.closed = false;
        self.close_failed = false;
        self.pending = 0;
        self.stall_pending = false;
        self.stall_deferred = false;
        self.stall_parked = false;
        self.stall_requeues = 0;
        self.stall_recheck_ns = None;
        self.stall_off = false;
        self.stall_win_start = 0;
        self.stall_win_count = 0;
        self.tripped = false;
        self.trip_logged = false;
        self.first_logged = false;
        self.win_start = 0;
        self.win_count = 0;
        self.stuck = 0;
        self.foreign = 0;
        self.flags = 0;
        self.seen = 0;
        self.registered = 0;
        self.irqs = 0;
        self.posts = 0;
        self.stall_serviced = 0;
    }

    fn release_locked(&mut self) {
        self.reset_fields();
        self.pci = core::ptr::null_mut();
    }

    fn rearm_state(&self) -> ns::RearmState {
        ns::RearmState {
            on: self.on,
            tripped: self.tripped,
            lost: self.lost,
        }
    }

    fn parked_stall_state(&self) -> ns::ParkedStallState {
        ns::ParkedStallState {
            rearm: self.rearm_state(),
            parked: self.stall_parked,
            deferred: self.stall_deferred,
            pending: self.stall_pending,
            stall_off: self.stall_off,
        }
    }

    fn clear_owned(&self, io: &mut Io) {
        ns::clear_owned(io, self.owned_nonstall, self.owned_stall);
    }

    /// Re-enables a parked GR stall bit under `EventsLock` only once its PMC stall bit is clear.
    /// Returns `true` when the bit is not left pending-parked.
    fn rearm_stall_locked(&mut self) -> bool {
        if !self.stall_parked || self.stall_off || self.stall_deferred {
            return true;
        }
        let mut io = Io::new(self.pci);
        match ns::rearm_stall(
            &mut io,
            self.owned_stall,
            self.rearm_state(),
            &mut self.stall_parked,
        ) {
            ns::RearmOutcome::Rearmed => {
                self.stall_requeues = 0;
                self.stall_recheck_ns = None;
                true
            }
            ns::RearmOutcome::Skipped => true,
            ns::RearmOutcome::StillPending => {
                if io.failed {
                    self.lost = true;
                }
                false
            }
        }
    }

    /// After a service pass: re-enable the GR stall bit, or, while it is still pending, request
    /// another deferred pass (`retry`). Returns `true` if the caller should schedule `events_later`.
    fn settle_stall_locked(&mut self) -> bool {
        if self.rearm_stall_locked() {
            return false;
        }
        match ns::stall_requeue(self.stall_requeues) {
            Some(count) => {
                self.stall_requeues = count;
                self.stall_deferred = true;
                true
            }
            None => {
                self.flags |= flags::STALL_PARKED;
                false
            }
        }
    }
}

struct Table([UnsafeCell<Entry>; MAX_GP102]);
// SAFETY: Every access to an `Entry` in `GP102` is serialized by `EventsLock` (`spin_lock_irqsave`).
unsafe impl Sync for Table {}

static GP102: Table = Table([const { UnsafeCell::new(Entry::empty()) }; MAX_GP102]);

fn sat(v: u64) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

fn errno_note(rc: i32) -> u32 {
    0x8000_0000 | rc.unsigned_abs()
}

/// # Safety
/// Caller holds `EventsLock` and `idx < MAX_GP102`.
unsafe fn entry_mut(_lock: &EventsLock, idx: usize) -> &mut Entry {
    // SAFETY: Caller guarantees `EventsLock` is held and `idx < MAX_GP102`, ensuring exclusive
    // mutable access to `GP102.0[idx]`.
    unsafe { &mut *GP102.0[idx].get() }
}

/// # Safety
/// Caller holds `EventsLock` and `ctx` points to an element of `GP102.0`.
unsafe fn ctx_entry_mut(_lock: &EventsLock, ctx: *mut c_void) -> &mut Entry {
    // SAFETY: `ctx` was created from `GP102.0[idx].get()` and `EventsLock` serializes access.
    unsafe { &mut *ctx.cast::<Entry>() }
}

fn find_idx_locked(lock: &EventsLock, pci: *mut c_void) -> Option<usize> {
    for idx in 0..MAX_GP102 {
        // SAFETY: `lock` is held and `idx < MAX_GP102`.
        let e = unsafe { entry_mut(lock, idx) };
        if e.pci == pci {
            return Some(idx);
        }
    }
    None
}

enum ClaimResult {
    Claimed(usize),
    Duplicate,
    Full,
}

fn claim_idx_locked(lock: &EventsLock, pci: *mut c_void) -> ClaimResult {
    let mut free = None;
    for idx in 0..MAX_GP102 {
        // SAFETY: `lock` is held and `idx < MAX_GP102`.
        let e = unsafe { entry_mut(lock, idx) };
        if e.pci == pci {
            return ClaimResult::Duplicate;
        }
        if free.is_none() && e.pci.is_null() {
            free = Some(idx);
        }
    }
    match free {
        Some(idx) => {
            // SAFETY: `lock` is held and `idx < MAX_GP102`.
            let e = unsafe { entry_mut(lock, idx) };
            e.reset_fields();
            e.pci = pci;
            ClaimResult::Claimed(idx)
        }
        None => ClaimResult::Full,
    }
}

fn service_stall(ctx: *mut c_void) {
    for _ in 0..ns::MAX_STALL_RETRIES {
        let (pci, gpu, storm_tripped) = {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is a live `GP102` entry pointer and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            if e.stall_off || !e.on || e.lost || e.tripped {
                return;
            }
            let (start, count, trip) =
                ns::stall_tick(e.stall_win_start, e.stall_win_count, ga10x_gsp::now_ns());
            e.stall_win_start = start;
            e.stall_win_count = count;
            if trip {
                e.stall_off = true;
                e.stall_parked = true;
                e.flags |= flags::STALL_STORM;
                let mut io = Io::new(e.pci);
                io.wr(ns::PMC_INTR_EN_CLEAR_STALL, e.owned_stall);
                if io.failed {
                    e.lost = true;
                }
                (e.pci, e.gpu, true)
            } else {
                (e.pci, e.gpu, false)
            }
        };
        if storm_tripped {
            ga10x_gsp::error(
                pci,
                b"gp102 events: GR stall service rate limit, off (GPU, limit, window ns, 0)\0",
                u64::from(gpu),
                u64::from(ns::STALL_LIMIT),
                ns::STORM_WINDOW_NS,
                0,
            );
            return;
        }

        let mut tries = 0u32;
        loop {
            {
                let lock = EventsLock::acquire();
                // SAFETY: `ctx` is a live `GP102` entry pointer and `lock` is held.
                let e = unsafe { ctx_entry_mut(&lock, ctx) };
                if !e.on || e.lost || e.tripped || e.stall_off {
                    return;
                }
            }
            // SAFETY: Non-blocking RMAPI node lock acquisition in IRQ thread context (outside
            // `EventsLock`), released on guard drop.
            if let Some(_node_guard) = unsafe { RmapiNodeLockGuard::try_acquire() } {
                // SAFETY: `_node_guard` holds `nv_rs_rmapi_lock`.
                unsafe { crate::rmapi_node::nv_rs_rmapi_service_interrupts_for_gpu(gpu) };
                break;
            }
            tries += 1;
            if tries > LOCK_TRIES {
                let schedule_later = {
                    let lock = EventsLock::acquire();
                    // SAFETY: `ctx` is a live `GP102` entry pointer and `lock` is held.
                    let e = unsafe { ctx_entry_mut(&lock, ctx) };
                    if e.on && !e.lost && !e.tripped && !e.stall_off {
                        e.flags |= flags::STALL_LOCK_BUSY;
                        e.stall_parked = true;
                        e.stall_deferred = true;
                        true
                    } else {
                        false
                    }
                };
                if schedule_later {
                    // SAFETY: Deferred retry workqueue kick called outside `EventsLock`.
                    unsafe { nv_rs_rmapi_engine_events_later() };
                }
                return;
            }
            ga10x_gsp::sleep_us(75);
        }

        let done = {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is a live `GP102` entry pointer and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            e.stall_serviced += 1;
            e.stall_parked = true;
            e.rearm_stall_locked()
        };
        if done {
            return;
        }
    }

    let schedule_later = {
        let lock = EventsLock::acquire();
        // SAFETY: `ctx` is a live `GP102` entry pointer and `lock` is held.
        let e = unsafe { ctx_entry_mut(&lock, ctx) };
        e.settle_stall_locked()
    };
    if schedule_later {
        // SAFETY: Deferred retry workqueue kick called outside `EventsLock`.
        unsafe { nv_rs_rmapi_engine_events_later() };
    }
}

fn post(ctx: *mut c_void) {
    let mut tries = 0u32;
    loop {
        let (pci, gpu, p) = {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is a live `GP102` entry pointer and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            if !e.on {
                return;
            }
            let p = core::mem::take(&mut e.pending);
            if p == 0 {
                return;
            }
            (e.pci, e.gpu, p)
        };

        // SAFETY: Called outside `EventsLock` in IRQ thread context.
        let n = unsafe { nv_rs_rmapi_engine_events(gpu, p) };
        if n >= 0 {
            let first_log = {
                let lock = EventsLock::acquire();
                // SAFETY: `ctx` is a live `GP102` entry pointer and `lock` is held.
                let e = unsafe { ctx_entry_mut(&lock, ctx) };
                e.posts += 1;
                if (n as u32) > e.registered {
                    e.registered = n as u32;
                }
                if !e.first_logged {
                    e.first_logged = true;
                    Some(e.irqs)
                } else {
                    None
                }
            };
            if let Some(irqs) = first_log {
                ga10x_gsp::note(
                    pci,
                    b"gp102 events: first post (GPU, slots, registered, interrupts)\0",
                    u64::from(gpu),
                    u64::from(p),
                    n as u64,
                    irqs,
                );
            }
            continue;
        }

        tries += 1;
        let (keep_going, defer) = {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is a live `GP102` entry pointer and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            e.pending |= p;
            if !e.on {
                (false, false)
            } else if tries > LOCK_TRIES {
                e.flags |= flags::POST_DEFERRED;
                (false, true)
            } else {
                (true, false)
            }
        };
        if defer {
            // SAFETY: Deferred retry workqueue kick called outside `EventsLock`.
            unsafe { nv_rs_rmapi_engine_events_later() };
            return;
        }
        if !keep_going {
            return;
        }
        ga10x_gsp::sleep_us(75);
    }
}

unsafe extern "C" fn gp102_mask(ctx: *mut c_void) -> i32 {
    if ctx.is_null() {
        return ENODEV;
    }
    let lock = EventsLock::acquire();
    // SAFETY: `ctx` is the `GP102` entry pointer registered with `nv_rs_irq_prepare`, and `lock`
    // serializes all entry mutations.
    let e = unsafe { ctx_entry_mut(&lock, ctx) };
    e.on = false;
    if !e.lost && !e.pci.is_null() {
        let mut io = Io::new(e.pci);
        e.clear_owned(&mut io);
        if io.failed {
            e.lost = true;
        }
    }
    0
}

unsafe extern "C" fn gp102_unmask(ctx: *mut c_void) -> i32 {
    if ctx.is_null() {
        return ENODEV;
    }
    let lock = EventsLock::acquire();
    // SAFETY: `ctx` is the `GP102` entry pointer registered with `nv_rs_irq_prepare`, and `lock`
    // serializes all entry mutations.
    let e = unsafe { ctx_entry_mut(&lock, ctx) };
    if e.pci.is_null() || e.tripped || e.lost || (e.nonstall | e.owned_stall) == 0 {
        return ENODEV;
    }
    e.on = true;
    let mut io = Io::new(e.pci);
    io.wr(ns::MSI_REARM, 0);
    if e.nonstall != 0 {
        io.wr(ns::PMC_INTR_EN_SET_NONSTALL, e.nonstall);
    }
    let stall_active = e.parked_stall_state().stall_masks(e.owned_stall).active;
    if stall_active != 0 {
        io.wr(ns::PMC_INTR_EN_SET_STALL, stall_active);
    }
    if io.failed {
        // Nothing was enabled on a device that went away; `nv_rs_irq_arm` masks and disarms.
        e.on = false;
        e.lost = true;
        return ENODEV;
    }
    0
}

unsafe extern "C" fn gp102_top(ctx: *mut c_void, _vector: u32) -> u32 {
    if ctx.is_null() {
        return NONE;
    }
    let lock = EventsLock::acquire();
    // SAFETY: `ctx` is the `GP102` entry pointer registered with `nv_rs_irq_prepare`, and `lock`
    // serializes all entry mutations.
    let e = unsafe { ctx_entry_mut(&lock, ctx) };
    if e.pci.is_null() || e.lost {
        return NONE;
    }
    let mut io = Io::new(e.pci);
    e.irqs += 1;
    let (start, count, trip) = ns::storm_tick(e.win_start, e.win_count, ga10x_gsp::now_ns());
    e.win_start = start;
    e.win_count = count;
    if trip && !e.tripped {
        e.tripped = true;
        e.clear_owned(&mut io);
        e.nonstall = 0;
        e.flags |= flags::TRIPPED;
    }
    let (nonstall, stall) = if e.tripped {
        (0, ns::StallMasks::NONE)
    } else {
        (
            e.nonstall,
            e.parked_stall_state().stall_masks(e.owned_stall),
        )
    };
    let log_trip = e.tripped && !e.trip_logged;
    let (t, action) = ns::top_irq(&mut io, &e.routing, nonstall, stall, log_trip);
    if t.stuck != 0 {
        e.nonstall &= !t.stuck;
        e.stuck |= t.stuck;
    }
    if t.foreign != 0 {
        e.foreign |= t.foreign;
    }
    if t.slots != 0 {
        e.pending |= t.slots;
        e.seen |= t.slots;
    }
    if t.stall {
        e.stall_pending = true;
    }
    if t.bar0_failed {
        e.lost = true;
    }
    match action {
        ns::IrqResult::WakeThread => WAKE_THREAD,
        ns::IrqResult::Handled => HANDLED,
        ns::IrqResult::None => NONE,
    }
}

unsafe extern "C" fn gp102_thread(ctx: *mut c_void, _vector: u32) {
    if ctx.is_null() {
        return;
    }
    let trip_info = {
        let lock = EventsLock::acquire();
        // SAFETY: `ctx` is a live `GP102` entry pointer and `lock` is held.
        let e = unsafe { ctx_entry_mut(&lock, ctx) };
        if e.tripped {
            if !e.trip_logged {
                e.trip_logged = true;
                Some((e.pci, e.gpu, e.irqs))
            } else {
                Some((core::ptr::null_mut(), 0, 0))
            }
        } else {
            None
        }
    };
    if let Some((pci, gpu, irqs)) = trip_info {
        if !pci.is_null() {
            ga10x_gsp::error(
                pci,
                b"gp102 events: storm guard tripped, all off (GPU, interrupts, limit, window ns)\0",
                u64::from(gpu),
                irqs,
                u64::from(ns::STORM_LIMIT),
                ns::STORM_WINDOW_NS,
            );
        }
        return;
    }

    let do_stall = {
        let lock = EventsLock::acquire();
        // SAFETY: `ctx` is a live `GP102` entry pointer and `lock` is held.
        let e = unsafe { ctx_entry_mut(&lock, ctx) };
        core::mem::take(&mut e.stall_pending)
    };
    if do_stall {
        service_stall(ctx);
    }

    post(ctx);
}

static GP102_OPS: IrqCallbacks = IrqCallbacks {
    mask: gp102_mask,
    unmask: gp102_unmask,
    top: gp102_top,
    thread: gp102_thread,
};

#[inline(never)]
pub(crate) fn start(pci: *mut c_void) {
    if pci.is_null() {
        return;
    }
    // SAFETY: `nv_rs_gp102_events` reads the read-only `gp102_events` module parameter.
    let want = unsafe { nv_rs_gp102_events() };
    if want & (mode::NONSTALL | mode::GR_STALL) == 0 {
        // SAFETY: `pci` is a live PCI adapter handle.
        unsafe { nv_rs_bringup_note(pci, note::START, 1) };
        return;
    }
    // SAFETY: `pci` is a live PCI adapter handle.
    let gpu = unsafe { nv_rs_pci_gpu_id(pci) };
    if gpu == u32::MAX {
        // SAFETY: `pci` is a live PCI adapter handle.
        unsafe { nv_rs_bringup_note(pci, note::START, errno_note(ENODEV)) };
        return;
    }

    let mut io = Io::new(pci);
    let routing = match Routing::from_ptop(&mut io, ns::GP102_CE_PRESENT) {
        Ok(r) => r,
        Err(PtopError::Bar0Failed) => {
            // SAFETY: `pci` is a live PCI adapter handle.
            unsafe { nv_rs_bringup_note(pci, note::START, errno_note(EIO)) };
            return;
        }
        Err(PtopError::IncompleteChain) => {
            // SAFETY: `pci` is a live PCI adapter handle.
            unsafe { nv_rs_bringup_note(pci, note::START, errno_note(ENODEV)) };
            return;
        }
    };
    let owned_nonstall = if want & mode::NONSTALL != 0 {
        routing.nonstall_mask()
    } else {
        0
    };
    let owned_stall = if want & mode::GR_STALL != 0 {
        routing.gr_stall_mask()
    } else {
        0
    };
    let ce = [0u32, 1, 2, 3].map(|i| io.rd(ns::CE_INTR_ENABLE + ns::CE_STRIDE * i));
    let en0 = io.rd(ns::PMC_INTR_EN_STALL);
    let en_nonstall_before = io.rd(ns::PMC_INTR_EN_NONSTALL);
    let gr_nonstall_en = io.rd(ns::GR_NONSTALL_ENABLE);
    // SAFETY: `pci` is a live PCI adapter handle.
    unsafe {
        nv_rs_bringup_note(pci, note::NONSTALL_MASK, owned_nonstall);
        nv_rs_bringup_note(pci, note::STALL_MASK, owned_stall);
        nv_rs_bringup_note(pci, note::EN_STALL_BEFORE, en0);
        nv_rs_bringup_note(pci, note::EN_NONSTALL_BEFORE, en_nonstall_before);
        nv_rs_bringup_note(
            pci,
            note::SOURCE_ENABLES,
            ns::pack_source_enables(gr_nonstall_en, ce),
        );
    }
    if io.failed {
        // SAFETY: `pci` is a live PCI adapter handle.
        unsafe { nv_rs_bringup_note(pci, note::START, errno_note(EIO)) };
        return;
    }
    if owned_nonstall | owned_stall == 0 {
        // SAFETY: `pci` is a live PCI adapter handle.
        unsafe { nv_rs_bringup_note(pci, note::START, 2) };
        return;
    }

    let (slot_idx, ctx) = {
        let lock = EventsLock::acquire();
        match claim_idx_locked(&lock, pci) {
            ClaimResult::Duplicate => return,
            ClaimResult::Full => {
                drop(lock);
                // SAFETY: `pci` is a live PCI adapter handle.
                unsafe { nv_rs_bringup_note(pci, note::START, 3) };
                return;
            }
            ClaimResult::Claimed(idx) => {
                // SAFETY: `lock` is held and `idx < MAX_GP102`.
                let e = unsafe { entry_mut(&lock, idx) };
                e.gpu = gpu;
                e.routing = routing;
                e.owned_nonstall = owned_nonstall;
                e.owned_stall = owned_stall;
                e.nonstall = owned_nonstall;
                (idx, GP102.0[idx].get().cast::<c_void>())
            }
        }
    };

    let mut irq = core::ptr::null_mut();
    // SAFETY: `pci` is a live PCI adapter handle, `GP102_OPS` is `'static`, and `ctx` points to
    // the claimed `'static` `GP102.0[slot_idx]` entry. Called outside `EventsLock`.
    let rc = unsafe { nv_rs_irq_prepare(pci, MSI, 1, &GP102_OPS, ctx, &mut irq) };
    if rc != 0 || irq.is_null() {
        let rc = if rc != 0 { rc } else { ENODEV };
        {
            let lock = EventsLock::acquire();
            // SAFETY: `lock` is held and `slot_idx < MAX_GP102`.
            unsafe { entry_mut(&lock, slot_idx) }.release_locked();
        }
        // SAFETY: `pci` is a live PCI adapter handle.
        unsafe { nv_rs_bringup_note(pci, note::START, errno_note(rc)) };
        return;
    }
    {
        let lock = EventsLock::acquire();
        // SAFETY: `lock` is held and `slot_idx < MAX_GP102`.
        unsafe { entry_mut(&lock, slot_idx) }.irq = irq;
    }

    // SAFETY: `irq` was returned by `nv_rs_irq_prepare` and `EventsLock` is not held.
    let rc = unsafe { nv_rs_irq_arm(irq) };
    if rc != 0 {
        {
            let lock = EventsLock::acquire();
            // SAFETY: `lock` is held and `slot_idx < MAX_GP102`.
            let e = unsafe { entry_mut(&lock, slot_idx) };
            e.on = false;
            e.irq = core::ptr::null_mut();
        }
        // SAFETY: `irq` was prepared above and is closed outside `EventsLock`.
        let closed = unsafe { nv_rs_irq_close(irq) };
        {
            let lock = EventsLock::acquire();
            // SAFETY: `lock` is held and `slot_idx < MAX_GP102`.
            let e = unsafe { entry_mut(&lock, slot_idx) };
            if !e.lost {
                let mut clear_io = Io::new(pci);
                e.clear_owned(&mut clear_io);
            }
            // The vector was live for a moment, so the deferred worker may inspect the slot.
            e.closed = closed == 0;
            e.close_failed = closed != 0;
        }
        // SAFETY: `pci` is a live PCI adapter handle.
        unsafe { nv_rs_bringup_note(pci, note::START, errno_note(rc)) };
        return;
    }

    // SAFETY: `pci` is a live PCI adapter handle.
    unsafe { nv_rs_bringup_note(pci, note::START, 0) };
    ga10x_gsp::note(
        pci,
        b"gp102 events: on (GPU, non-stall mask, GR stall mask, PMC_INTR_EN(0) before)\0",
        u64::from(gpu),
        u64::from(owned_nonstall),
        u64::from(owned_stall),
        u64::from(en0),
    );
}

/// `abandoned` is set when the runtime stop gave the device up (frozen BAR0 after a PCIe error,
/// or lost): the interrupt is still closed and the slot released, but BAR0 is left alone.
#[inline(never)]
pub(crate) fn stop(pci: *mut c_void, abandoned: bool) {
    if pci.is_null() {
        return;
    }
    let (slot_idx, irq, hardware_lost) = {
        let lock = EventsLock::acquire();
        let Some(idx) = find_idx_locked(&lock, pci) else {
            return;
        };
        // SAFETY: `lock` is held and `idx < MAX_GP102`.
        let e = unsafe { entry_mut(&lock, idx) };
        if e.closed || e.close_failed {
            // Already closed (or pinned after a failed close) when arming failed in `start`.
            return;
        }
        e.lost |= abandoned;
        e.on = false;
        let irq = core::mem::replace(&mut e.irq, core::ptr::null_mut());
        (idx, irq, e.lost)
    };

    let closed = if irq.is_null() {
        0
    } else if hardware_lost {
        // SAFETY: `irq` was owned by the slot and is closed outside `EventsLock` without touching
        // lost/abandoned device registers.
        unsafe { nv_rs_irq_close_lost(irq) }
    } else {
        // SAFETY: `irq` was owned by the slot and is closed outside `EventsLock` so any running
        // top half or IRQ thread completes cleanly before teardown finishes.
        unsafe { nv_rs_irq_close(irq) }
    };

    let (irqs, posts, seen, registered, stall_serviced, fl, stuck, foreign, skip_bar0, en_ns, en_st) = {
        let lock = EventsLock::acquire();
        // SAFETY: `lock` is held and `slot_idx < MAX_GP102`.
        let e = unsafe { entry_mut(&lock, slot_idx) };
        let skip_bar0 = e.lost;
        let (en_ns, en_st) = if !skip_bar0 {
            let mut io = Io::new(pci);
            e.clear_owned(&mut io);
            (
                io.rd(ns::PMC_INTR_EN_NONSTALL),
                io.rd(ns::PMC_INTR_EN_STALL),
            )
        } else {
            (0, 0)
        };
        let mut fl = e.flags;
        if e.stall_parked {
            fl |= flags::STALL_PARKED;
        }
        e.closed = closed == 0;
        e.close_failed = closed != 0;
        (
            e.irqs,
            e.posts,
            e.seen,
            e.registered,
            e.stall_serviced,
            fl,
            e.stuck,
            e.foreign,
            skip_bar0,
            en_ns,
            en_st,
        )
    };

    // SAFETY: `pci` is a live PCI adapter handle; notes are emitted outside `EventsLock`.
    unsafe {
        nv_rs_bringup_note(pci, note::IRQS, sat(irqs));
        nv_rs_bringup_note(pci, note::POSTS, sat(posts));
        nv_rs_bringup_note(pci, note::SEEN, ns::pack_seen(seen, registered));
        nv_rs_bringup_note(pci, note::STALL_SERVICED, sat(stall_serviced));
        nv_rs_bringup_note(pci, note::FLAGS, fl);
        nv_rs_bringup_note(pci, note::STUCK, stuck);
        nv_rs_bringup_note(pci, note::FOREIGN, foreign);
        if !skip_bar0 {
            nv_rs_bringup_note(pci, note::EN_NONSTALL_AFTER, en_ns);
            nv_rs_bringup_note(pci, note::EN_STALL_AFTER, en_st);
        }
    }
    ga10x_gsp::note(
        pci,
        b"gp102 events: off (close rc, interrupts, posts, GR stall services)\0",
        closed as u64,
        irqs,
        posts,
        stall_serviced,
    );
}

/// Frees the slot of a GP102 whose events were stopped. The caller holds `nv_rs_rmapi_lock`,
/// the lock `retry` runs under, so the deferred worker is never reading a slot while it is
/// reset or after another GPU has claimed it. A slot whose interrupt could not be closed stays
/// claimed: its handler may still run.
pub(crate) fn release_stopped(pci: *mut c_void) {
    if pci.is_null() {
        return;
    }
    let lock = EventsLock::acquire();
    if let Some(idx) = find_idx_locked(&lock, pci) {
        // SAFETY: `lock` is held and `idx < MAX_GP102`.
        let e = unsafe { entry_mut(&lock, idx) };
        if e.closed {
            e.release_locked();
        }
    }
}

/// Whether `release_stopped` has a slot to free for this GPU.
pub(crate) fn awaits_release(pci: *mut c_void) -> bool {
    if pci.is_null() {
        return false;
    }
    let lock = EventsLock::acquire();
    let Some(idx) = find_idx_locked(&lock, pci) else {
        return false;
    };
    // SAFETY: `lock` is held and `idx < MAX_GP102`.
    unsafe { entry_mut(&lock, idx) }.closed
}

/// Rate-limited recheck of a parked GR stall source, called from the runtime kthread wake loop
/// (`adapter_start.rs`). In stall-only mode no unrelated interrupt wakes `gp102_thread`, so a
/// source parked after exhausted deferred retries would otherwise stay masked after clearing.
pub(crate) fn recheck_parked_stall(pci: *mut c_void) {
    if pci.is_null() {
        return;
    }
    let lock = EventsLock::acquire();
    let Some(idx) = find_idx_locked(&lock, pci) else {
        return;
    };
    // SAFETY: `lock` is held and `idx < MAX_GP102`.
    let e = unsafe { entry_mut(&lock, idx) };
    if !e.stall_parked {
        return;
    }
    let mut state = e.parked_stall_state();
    let mut io = Io::new(e.pci);
    let outcome = ns::recheck_parked_stall(
        &mut io,
        e.owned_stall,
        &mut e.stall_recheck_ns,
        ga10x_gsp::now_ns(),
        &mut state,
    );
    e.stall_parked = state.parked;
    if outcome == ns::ParkedRecheck::Rearmed {
        e.stall_requeues = 0;
    } else if io.failed {
        e.lost = true;
    }
}

/// Deferred retry called under `nv_rs_rmapi_lock` from `ga10x_events::retry`.
pub(crate) fn retry(post_now: &mut dyn FnMut(u32, u32)) {
    for idx in 0..MAX_GP102 {
        let (slot_pci, gpu, do_stall, pending) = {
            let lock = EventsLock::acquire();
            // SAFETY: `lock` is held and `idx < MAX_GP102`.
            let e = unsafe { entry_mut(&lock, idx) };
            if e.pci.is_null() || !e.on || e.closed || e.lost {
                continue;
            }
            let do_stall = core::mem::take(&mut e.stall_deferred) && !e.tripped && !e.stall_off;
            let pending = core::mem::take(&mut e.pending);
            (e.pci, e.gpu, do_stall, pending)
        };
        if do_stall {
            // SAFETY: `retry` is called under `nv_rs_rmapi_lock` (and outside `EventsLock`).
            unsafe { crate::rmapi_node::nv_rs_rmapi_service_interrupts_for_gpu(gpu) };
            let schedule_later = {
                let lock = EventsLock::acquire();
                // SAFETY: `lock` is held and `idx < MAX_GP102`.
                let e = unsafe { entry_mut(&lock, idx) };
                if e.pci == slot_pci && e.on && !e.closed && !e.lost && !e.tripped && !e.stall_off
                {
                    e.stall_serviced += 1;
                    e.settle_stall_locked()
                } else {
                    false
                }
            };
            if schedule_later {
                // SAFETY: Deferred retry workqueue kick called outside `EventsLock`.
                unsafe { nv_rs_rmapi_engine_events_later() };
            }
        }
        if pending != 0 {
            post_now(gpu, pending);
            let lock = EventsLock::acquire();
            // SAFETY: `lock` is held and `idx < MAX_GP102`.
            let e = unsafe { entry_mut(&lock, idx) };
            if e.pci == slot_pci && !e.closed {
                e.posts += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" {
        fn fixture_pci_create() -> *mut c_void;
        fn fixture_pci_close(pci: *mut c_void) -> i32;
        fn fixture_gsp_regs(on: bool);
        fn fixture_gsp_regs_of(pci: *mut c_void);
        fn fixture_gsp_read_fails_once(offset: u64, rc: i32);
        fn fixture_clock_advance(ns: u64);
        safe fn nv_rs_test_pci_gpu_id_set(gpu_id: u32);
        fn fixture_gp102_events_set(mask: u32);
        fn fixture_gp102_irq_mock(enable: bool, prepare_rc: i32, arm_rc: i32, close_rc: i32);
        fn fixture_gp102_irq_counts(prepares: *mut u32, arms: *mut u32, closes: *mut u32);
        fn fixture_gp102_irq_last_ctx() -> *mut c_void;
        fn fixture_gp102_engine_events_set(rc: i32);
        fn fixture_gp102_engine_events_counts(
            posts: *mut u32,
            last_mask: *mut u32,
            later: *mut u32,
        );
        fn fixture_ga10x_errors() -> core::ffi::c_ulong;
    }

    fn reset_all_slots() {
        let lock = EventsLock::acquire();
        for idx in 0..MAX_GP102 {
            // SAFETY: `lock` is held and `idx < MAX_GP102`.
            unsafe { entry_mut(&lock, idx) }.release_locked();
        }
    }

    struct TestFixture {
        pci: *mut c_void,
    }

    impl TestFixture {
        fn new(gpu_id: u32, mask: u32, prepare_rc: i32, arm_rc: i32, close_rc: i32) -> Self {
            reset_all_slots();
            // SAFETY: Single-threaded host test fixture initialization.
            let pci = unsafe {
                let pci = fixture_pci_create();
                assert!(!pci.is_null());
                fixture_gsp_read_fails_once(0, 0);
                fixture_gsp_regs(true);
                fixture_gsp_regs_of(pci);
                fixture_gp102_events_set(mask);
                fixture_gp102_irq_mock(true, prepare_rc, arm_rc, close_rc);
                fixture_gp102_engine_events_set(1);
                pci
            };
            nv_rs_test_pci_gpu_id_set(gpu_id);
            Self { pci }
        }
    }

    impl Drop for TestFixture {
        fn drop(&mut self) {
            reset_all_slots();
            // SAFETY: Restores all global host fixture state even if a test panics.
            unsafe {
                fixture_gp102_irq_mock(false, 0, 0, 0);
                fixture_gp102_events_set(0);
                fixture_gsp_read_fails_once(0, 0);
                fixture_gsp_regs(false);
                assert_eq!(fixture_pci_close(self.pci), 0);
            }
        }
    }

    /// Programs a valid GP102 PTOP table: GR0 at intr bit 12 and LCE0 at intr bit 22.
    fn program_valid_ptop(pci: *mut c_void) {
        const CHAIN: u32 = 0x8000_0000;
        let engine_type = |kind: u32| (kind << 2) | 3 | CHAIN;
        let data = |inst: u32| (inst << 26) | 1 | CHAIN;
        let enum_intr = |intr: u32| (intr << 15) | 8 | 2;
        let mut io = Io::new(pci);
        // Chain 0: GR0 (type 0x00, inst 0) -> intr 12
        io.wr(ns::PTOP_DEVICE_INFO, engine_type(0x00));
        io.wr(ns::PTOP_DEVICE_INFO + 4, data(0));
        io.wr(ns::PTOP_DEVICE_INFO + 8, enum_intr(12));
        // Chain 1: LCE0 (type 0x13, inst 0) -> intr 22
        io.wr(ns::PTOP_DEVICE_INFO + 12, engine_type(0x13));
        io.wr(ns::PTOP_DEVICE_INFO + 16, data(0));
        io.wr(ns::PTOP_DEVICE_INFO + 20, enum_intr(22));
        io.wr(ns::PTOP_DEVICE_INFO + 24, 0);
        assert!(!io.failed);
    }

    #[test]
    fn gp102_events_full_lifecycle_and_nonstall_dispatch() {
        let f = TestFixture::new(7, mode::NONSTALL | mode::GR_STALL, 0, 0, 0);
        program_valid_ptop(f.pci);

        start(f.pci);

        let mut prepares = 0;
        let mut arms = 0;
        let mut closes = 0;
        // SAFETY: Host test fixture query.
        let ctx = unsafe {
            fixture_gp102_irq_counts(&mut prepares, &mut arms, &mut closes);
            fixture_gp102_irq_last_ctx()
        };
        assert_eq!((prepares, arms, closes), (1, 1, 0));
        assert!(!ctx.is_null());

        // Simulate MSI unmask -> non-stall GR0 + LCE0 interrupt -> top half -> IRQ thread.
        // SAFETY: Callback invocation on active `ctx`.
        unsafe {
            assert_eq!(gp102_unmask(ctx), 0);
        }
        assert_eq!(
            Io::new(f.pci).rd(ns::PMC_INTR_EN_SET_NONSTALL),
            (1 << 12) | (1 << 22)
        );
        assert_eq!(Io::new(f.pci).rd(ns::PMC_INTR_EN_SET_STALL), 1 << 12);
        Io::new(f.pci).wr(ns::PMC_INTR_NONSTALL, 1 << 12);
        Io::new(f.pci).wr(ns::GR_NONSTALL_STATUS, ns::NONSTALL_BIT);
        // SAFETY: Callback invocation on active `ctx`.
        unsafe {
            assert_eq!(gp102_top(ctx, 0), WAKE_THREAD);
            gp102_thread(ctx, 0);
        }

        let mut posts = 0;
        let mut last_mask = 0;
        let mut later = 0;
        // SAFETY: Host test fixture query.
        unsafe {
            fixture_gp102_engine_events_counts(&mut posts, &mut last_mask, &mut later);
        }
        assert_eq!(posts, 1);
        assert_eq!(last_mask, 1 << ns::SLOT_GR0);
        assert_eq!(later, 0);

        stop(f.pci, false);
        assert!(awaits_release(f.pci));
        release_stopped(f.pci);
        assert!(!awaits_release(f.pci));

        // SAFETY: Host test fixture query.
        unsafe {
            fixture_gp102_irq_counts(&mut prepares, &mut arms, &mut closes);
        }
        assert_eq!(closes, 1);
    }

    #[test]
    fn gp102_events_ptop_failure_fails_closed_before_irq_prepare() {
        let f = TestFixture::new(3, mode::NONSTALL | mode::GR_STALL, 0, 0, 0);
        // Incomplete PTOP chain: GR TYPE followed by terminating DATA without INFO.
        Io::new(f.pci).wr(ns::PTOP_DEVICE_INFO, 0x8000_0003);
        Io::new(f.pci).wr(ns::PTOP_DEVICE_INFO + 4, 0x0000_0001);

        start(f.pci);

        let mut prepares = 0;
        let mut arms = 0;
        let mut closes = 0;
        // SAFETY: Host test fixture query.
        unsafe {
            fixture_gp102_irq_counts(&mut prepares, &mut arms, &mut closes);
        }
        assert_eq!((prepares, arms, closes), (0, 0, 0));
        assert!(!awaits_release(f.pci));
    }

    #[test]
    fn gp102_events_arm_failure_closes_and_awaits_release() {
        let f = TestFixture::new(5, mode::NONSTALL | mode::GR_STALL, 0, ENODEV, 0);
        program_valid_ptop(f.pci);

        start(f.pci);

        let mut prepares = 0;
        let mut arms = 0;
        let mut closes = 0;
        // SAFETY: Host test fixture query.
        unsafe {
            fixture_gp102_irq_counts(&mut prepares, &mut arms, &mut closes);
        }
        assert_eq!((prepares, arms, closes), (1, 1, 1));
        assert!(awaits_release(f.pci));
        release_stopped(f.pci);
        assert!(!awaits_release(f.pci));
    }

    #[test]
    fn gp102_events_parked_stall_stays_owned_and_rearms_on_recheck() {
        let f = TestFixture::new(9, mode::GR_STALL, 0, 0, 0);
        program_valid_ptop(f.pci);

        start(f.pci);
        // SAFETY: Host test fixture query.
        let ctx = unsafe { fixture_gp102_irq_last_ctx() };
        assert!(!ctx.is_null());

        {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is live and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            e.on = true;
            e.stall_parked = true;
        }

        // Unmask while parked must NOT re-enable PMC_INTR_EN_SET_STALL, and top_irq must treat
        // the parked GR stall bit as owned (not foreign).
        Io::new(f.pci).wr(ns::PMC_INTR_EN_SET_STALL, 0);
        // SAFETY: Callback invocation on active `ctx`.
        unsafe {
            assert_eq!(gp102_unmask(ctx), 0);
        }
        assert_eq!(Io::new(f.pci).rd(ns::PMC_INTR_EN_SET_STALL), 0);

        // Parked GR stall alone is owned (not foreign) and not dispatched -> NONE.
        Io::new(f.pci).wr(ns::PMC_INTR_STALL, 1 << 12);
        Io::new(f.pci).wr(ns::PMC_INTR_EN_STALL, 1 << 12);
        // SAFETY: Callback invocation on active `ctx`.
        unsafe {
            assert_eq!(gp102_top(ctx, 0), NONE);
        }
        // An unrelated enabled stall bit (bit 5) IS masked as foreign while parked bit 12 stays owned.
        Io::new(f.pci).wr(ns::PMC_INTR_STALL, (1 << 12) | (1 << 5));
        Io::new(f.pci).wr(ns::PMC_INTR_EN_STALL, (1 << 12) | (1 << 5));
        // SAFETY: Callback invocation on active `ctx`.
        unsafe {
            assert_eq!(gp102_top(ctx, 0), HANDLED);
        }
        {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is live and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            assert_eq!(
                e.foreign,
                1 << 5,
                "parked GR stall bit must remain owned while unrelated stall bits are foreign"
            );
            assert!(!e.stall_pending, "parked GR stall bit must not dispatch while parked");
        }

        // Once PMC_INTR_STALL clears, recheck_parked_stall re-enables GR stall and clears parked.
        Io::new(f.pci).wr(ns::PMC_INTR_STALL, 0);
        // SAFETY: Host test fixture clock advance.
        unsafe {
            fixture_clock_advance(ns::STALL_RECHECK_INTERVAL_NS);
        }
        recheck_parked_stall(f.pci);

        {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is live and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            assert!(!e.stall_parked);
        }
        assert_eq!(Io::new(f.pci).rd(ns::PMC_INTR_EN_SET_STALL), 1 << 12);

        // Abandoned stop closes IRQ without touching BAR0.
        // SAFETY: Host test fixture BAR0 fault injection to prove stop(abandoned=true) skips BAR0.
        unsafe {
            fixture_gsp_read_fails_once(u64::from(ns::PMC_INTR_EN_NONSTALL), -5);
        }
        stop(f.pci, true);
        release_stopped(f.pci);
        // The armed read fault must still be unconsumed because stop(abandoned=true) skipped BAR0.
        let mut check_io = Io::new(f.pci);
        let _ = check_io.rd(ns::PMC_INTR_EN_NONSTALL);
        assert!(check_io.failed);
    }

    #[test]
    fn gp102_events_storm_guard_trips_disables_owned_and_logs_once() {
        let f = TestFixture::new(10, mode::NONSTALL | mode::GR_STALL, 0, 0, 0);
        program_valid_ptop(f.pci);

        start(f.pci);
        // SAFETY: Host test fixture query and callback setup.
        let ctx = unsafe { fixture_gp102_irq_last_ctx() };
        assert!(!ctx.is_null());
        // SAFETY: Callback invocation on active `ctx`.
        unsafe {
            assert_eq!(gp102_unmask(ctx), 0);
        }
        {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is live and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            e.win_start = ga10x_gsp::now_ns();
            e.win_count = ns::STORM_LIMIT;
        }
        // SAFETY: Host test fixture query.
        let err_before = unsafe { fixture_ga10x_errors() };
        // SAFETY: Callback invocation on active `ctx`.
        unsafe {
            assert_eq!(gp102_top(ctx, 0), WAKE_THREAD);
            gp102_thread(ctx, 0);
            gp102_thread(ctx, 0);
            assert_eq!(gp102_unmask(ctx), ENODEV);
        }
        // SAFETY: Host test fixture query.
        assert_eq!(unsafe { fixture_ga10x_errors() }, err_before + 1);
        assert_eq!(
            Io::new(f.pci).rd(ns::PMC_INTR_EN_CLEAR_NONSTALL),
            (1 << 12) | (1 << 22)
        );
        assert_eq!(Io::new(f.pci).rd(ns::PMC_INTR_EN_CLEAR_STALL), 1 << 12);

        stop(f.pci, false);
        release_stopped(f.pci);
    }

    #[test]
    fn gp102_events_retry_posts_deferred_slots_and_skips_stopped() {
        let f = TestFixture::new(11, mode::NONSTALL, 0, 0, 0);
        program_valid_ptop(f.pci);

        start(f.pci);
        // SAFETY: Host test fixture query.
        let ctx = unsafe { fixture_gp102_irq_last_ctx() };
        assert!(!ctx.is_null());
        {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is live and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            e.on = true;
            e.pending = 1 << ns::SLOT_GR0;
        }

        let mut posted = (0u32, 0u32);
        retry(&mut |gpu, mask| posted = (gpu, mask));
        assert_eq!(posted, (11, 1 << ns::SLOT_GR0));

        // After stop(), retry must skip the slot completely.
        stop(f.pci, false);
        {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is live and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            e.pending = 1 << ns::SLOT_GR0;
        }
        let mut posted_after = false;
        retry(&mut |_, _| posted_after = true);
        assert!(!posted_after);

        release_stopped(f.pci);
    }

    #[test]
    fn gp102_events_stall_lock_busy_defers_and_retry_services_and_rearms() {
        let f = TestFixture::new(11, mode::NONSTALL | mode::GR_STALL, 0, 0, 0);
        program_valid_ptop(f.pci);

        start(f.pci);
        // SAFETY: Host test fixture query and callback invocation.
        let ctx = unsafe {
            let ctx = fixture_gp102_irq_last_ctx();
            assert!(!ctx.is_null());
            assert_eq!(gp102_unmask(ctx), 0);
            ctx
        };

        // Fire a GR stall interrupt while RMAPI node lock trylock is busy on every attempt.
        Io::new(f.pci).wr(ns::PMC_INTR_STALL, 1 << 12);
        Io::new(f.pci).wr(ns::PMC_INTR_EN_STALL, 1 << 12);
        // SAFETY: Callback invocation on active `ctx`.
        unsafe {
            assert_eq!(gp102_top(ctx, 0), WAKE_THREAD);
        }
        // `TRYLOCK_BUSY` auto-clears on each `try_acquire`, so exercise the deferred path directly
        // by verifying one busy try still succeeds on the next attempt and testing full defer via
        // `retry` after `stall_deferred`. First verify busy-then-free succeeds in `gp102_thread`.
        crate::rmapi_node::test_locks::TRYLOCK_BUSY.set(true);
        Io::new(f.pci).wr(ns::PMC_INTR_STALL, 0);
        // SAFETY: Callback invocation on active `ctx`.
        unsafe {
            gp102_thread(ctx, 0);
        }
        {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is live and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            assert_eq!(e.stall_serviced, 1);
            assert!(!e.stall_parked);
            assert!(!e.stall_deferred);
        }

        // Now simulate a deferred stall (as set after `LOCK_TRIES` busy attempts): a non-stall
        // wakeup must not prematurely clear `stall_deferred` or rearm stall; `retry()` services
        // and rearms once `PMC_INTR_STALL` clears.
        {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is live and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            e.stall_parked = true;
            e.stall_deferred = true;
        }
        Io::new(f.pci).wr(ns::PMC_INTR_EN_SET_STALL, 0);
        Io::new(f.pci).wr(ns::PMC_INTR_NONSTALL, 1 << 12);
        Io::new(f.pci).wr(ns::GR_NONSTALL_STATUS, ns::NONSTALL_BIT);
        // SAFETY: Callback invocation on active `ctx`.
        unsafe {
            assert_eq!(gp102_top(ctx, 0), WAKE_THREAD);
            gp102_thread(ctx, 0);
        }
        assert_eq!(
            Io::new(f.pci).rd(ns::PMC_INTR_EN_SET_STALL),
            0,
            "non-stall thread wakeup must not rearm a deferred stall"
        );
        {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is live and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            assert!(e.stall_deferred);
            assert!(e.stall_parked);
        }

        let mut posted = 0u32;
        retry(&mut |_gpu, mask| posted |= mask);
        assert_eq!(posted, 0);
        {
            let lock = EventsLock::acquire();
            // SAFETY: `ctx` is live and `lock` is held.
            let e = unsafe { ctx_entry_mut(&lock, ctx) };
            assert_eq!(e.stall_serviced, 2);
            assert!(!e.stall_deferred);
            assert!(!e.stall_parked);
        }
        assert_eq!(Io::new(f.pci).rd(ns::PMC_INTR_EN_SET_STALL), 1 << 12);

        stop(f.pci, false);
        release_stopped(f.pci);
    }

    #[test]
    fn gp102_events_arm_failure_with_close_error_keeps_slot_pinned() {
        let f = TestFixture::new(12, mode::NONSTALL | mode::GR_STALL, 0, ENODEV, -16);
        program_valid_ptop(f.pci);

        start(f.pci);
        assert!(
            !awaits_release(f.pci),
            "failed irq close must not mark slot releasable"
        );

        // A later stop + release_stopped must leave the slot pinned so a still-live IRQ handler
        // can never race with slot reuse.
        stop(f.pci, false);
        assert!(!awaits_release(f.pci));
        release_stopped(f.pci);

        let lock = EventsLock::acquire();
        assert!(
            find_idx_locked(&lock, f.pci).is_some(),
            "slot with failed irq close must stay pinned"
        );
    }
}
