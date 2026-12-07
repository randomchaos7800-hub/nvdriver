#!/bin/sh
set -eu
TASK_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$TASK_ROOT"
TASK_OUT="$TASK_ROOT/target/xp-recovery"
mkdir -p "$TASK_OUT"
RUSTC=${RUSTC:-rustc}
"$RUSTC" --edition=2024 --crate-name nv_rs_abi --crate-type=rlib src/common/abi/src/lib.rs -o "$TASK_OUT/libnv_rs_abi.rlib"
"$RUSTC" --edition=2024 --crate-name nv_rs_core --crate-type=rlib src/nvidia/src/lib.rs --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi.rlib" -o "$TASK_OUT/libnv_rs_core.rlib"
python3 - "$TASK_OUT/fixture.rs" <<'PY'
from pathlib import Path
import sys
source = Path('src/nvidia/kernel/adapter_start.rs').read_text()
recovery = source[source.index('struct RetainedXpLinks('):source.index('#[inline(never)]\nfn run_first_open_stages(')]
tables = source[source.index('struct RetainedGddr5xBaseline {'):source.index('enum Gddr5xApplyOutcome {')]
# Register guard acquisition is kernel-specific; table/replay/apply code stays verbatim.
a = recovery.index('fn restore_xp_pcie_after_unlock(')
b = recovery.index('#[cfg(test)]', a)
recovery = recovery[:a] + recovery[b:]
stubs = '''#![allow(dead_code)]
use nv_rs_abi::NvStatus;
use core::ffi::c_void;
mod gpu_registry { pub const MAX_GPUS: usize = 32; }
struct PascalFlushOwnerStore;
impl PascalFlushOwnerStore { fn lock() -> usize { 0 } fn unlock(_: usize) {} }
static REQUEST: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
fn effective_force_pcie_gen(_: *mut c_void) -> u32 { REQUEST.load(core::sync::atomic::Ordering::Relaxed) }
unsafe fn nv_rs_pci_upstream_max_gen(_: *mut c_void) -> u32 { 3 }
static TLS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(3);
unsafe fn nv_rs_pci_upstream_get_target_gen(_: *mut c_void) -> u32 { TLS.load(core::sync::atomic::Ordering::Relaxed) }
unsafe fn nv_rs_pci_upstream_set_target_gen(_: *mut c_void, value: u32) -> i32 { TLS.store(value, core::sync::atomic::Ordering::Relaxed); 0 }
static LAST_SWITCH_NOTE: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
static LAST_RESTORE_NOTE: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
unsafe fn nv_rs_bringup_note(_: *mut c_void, code: u32, value: u32) {
    if code == NOTE_LEGACY_PCIE_SWITCH {
        LAST_SWITCH_NOTE.store(value, core::sync::atomic::Ordering::Relaxed);
    } else if code == NOTE_LEGACY_PCIE_RESTORE {
        LAST_RESTORE_NOTE.store(value, core::sync::atomic::Ordering::Relaxed);
    }
}
unsafe fn nv_rs_os_busy_us(_: u32) {}
fn status_errno(_: NvStatus) -> i32 { -5 }
const NOTE_LEGACY_PCIE_SWITCH: u32 = 0;
const NOTE_LEGACY_PCIE_RESTORE: u32 = 1;
'''
extra = '''
#[test]
fn no_touch_blocks_new_retraining_but_allows_cleanup() {
    let _guard = xp_recovery_tests::RECOVERY_TEST_LOCK.lock().unwrap();
    struct ForbiddenIo;
    impl nv_rs_core::gpu::registers::RegisterIo for ForbiddenIo {
        fn read32(&mut self, _: u32) -> Result<u32, NvStatus> { panic!("no-touch read"); }
        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { panic!("no-touch write"); }
    }
    use nv_rs_core::gpu::pcie_bif::{PcieSpeed, XpLinkSwitchOutcome, PCIE_GEN_NO_TOUCH};
    let slot = xp_link_slot(9010).unwrap();
    save_xp_link(slot, Some(XpLinkSwitchOutcome { before: PcieSpeed::Gen1,
        target: PcieSpeed::Gen3, after: PcieSpeed::Gen2, width: 16, before_width: 16, changed: true,
        saved_upstream_tls: Some(1), saved_registers: Some([0; 3]), pending_controls: None }));
    REQUEST.store(PCIE_GEN_NO_TOUCH, core::sync::atomic::Ordering::Relaxed);
    let pci = core::ptr::null_mut();
    assert_eq!(apply_xp_pcie_gen_override(pci, &mut ForbiddenIo, PcieSpeed::Gen3, true, slot), Ok(()));
    let mut regs = MockXpRegs::gp102_gen1_x16();
    assert_eq!(restore_xp_pcie_link(pci, &mut regs, PcieSpeed::Gen3, slot), Ok(()));
    assert!(saved_xp_link(slot).is_none());
    REQUEST.store(0, core::sync::atomic::Ordering::Relaxed);
    unsafe { nv_rs_retire_link_recovery(9010); }
}
'''
core = Path('src/nvidia/src/gpu/pcie_bif.rs').read_text()
mock = core[core.index('    struct MockXpRegs {'):core.index('    #[test]\n    fn xp_auto_switches_gp102_gen1_to_gen3_and_restores_controls_and_link')]
extra += r'''
#[test]
fn auto_preflight_busy_directive_skips_unless_hardware_lost_or_recovery_pending() {
    let _guard = xp_recovery_tests::RECOVERY_TEST_LOCK.lock().unwrap();
    use core::sync::atomic::Ordering::Relaxed;
    let pci = core::ptr::null_mut();
    TLS.store(3, Relaxed);

    // 1. Unrequested Pascal auto with a pre-existing busy directive on a healthy link skips.
    REQUEST.store(0, Relaxed);
    let mut regs = MockXpRegs::gp102_gen1_x16();
    regs.link_cfg0 |= XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED;
    let slot = xp_link_slot(9022).unwrap();
    assert_eq!(apply_xp_pcie_gen_override(pci, &mut regs, PcieSpeed::Gen3, true, slot), Ok(()));
    assert!(saved_xp_link(slot).is_none());
    assert_eq!(regs.writes, 0);

    // 2. Explicit request with the same pre-existing busy directive still fails closed.
    REQUEST.store(3, Relaxed);
    assert_eq!(apply_xp_pcie_gen_override(pci, &mut regs, PcieSpeed::Gen3, false, slot), Err(-5));
    assert!(saved_xp_link(slot).is_none());
    assert_eq!(regs.writes, 0);

    // 3. Hardware loss with a pre-existing busy directive still blocks Pascal auto admission.
    REQUEST.store(0, Relaxed);
    regs.lcs = u32::MAX;
    assert_eq!(apply_xp_pcie_gen_override(pci, &mut regs, PcieSpeed::Gen3, true, slot), Err(-5));
    assert!(saved_xp_link(slot).is_none());
    assert_eq!(regs.writes, 0);

    // 4. Known pending recovery with a busy directive still blocks Pascal auto admission.
    let mut pending_regs = MockXpRegs::gp102_gen1_x16();
    let saved = XpLinkSwitchOutcome {
        before: PcieSpeed::Gen1,
        target: PcieSpeed::Gen3,
        after: PcieSpeed::Gen3,
        width: 16,
        before_width: 16,
        changed: true,
        saved_upstream_tls: None,
        saved_registers: Some([pending_regs.link_cfg0, pending_regs.xv0, pending_regs.b8c0]),
        pending_controls: None,
    };
    save_xp_link(slot, Some(saved));
    pending_regs.link_cfg0 |= XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED;
    assert_eq!(
        apply_xp_pcie_gen_override(pci, &mut pending_regs, PcieSpeed::Gen3, true, slot),
        Err(-5)
    );
    assert_eq!(saved_xp_link(slot), Some(saved));
    assert_eq!(pending_regs.writes, 0);
    unsafe { nv_rs_retire_link_recovery(9022); }
}

#[test]
fn apply_failure_rolls_back_before_auto_continue_or_explicit_error() {
    let _guard = xp_recovery_tests::RECOVERY_TEST_LOCK.lock().unwrap();
    use core::sync::atomic::Ordering::Relaxed;
    for (request, auto_max, expected) in [(0, true, Ok(())), (3, false, Err(-5))] {
        REQUEST.store(request, Relaxed);
        TLS.store(if request == 0 { 3 } else { 1 }, Relaxed);
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let original = (regs.link_cfg0, regs.xv0, regs.b8c0);
        regs.train_to = Some(1);
        let slot = xp_link_slot(9020).unwrap();
        assert_eq!(apply_xp_pcie_gen_override(core::ptr::null_mut(), &mut regs,
            PcieSpeed::Gen3, auto_max, slot), expected);
        assert_eq!(regs.triggers, 11);
        assert_eq!((regs.link_cfg0, regs.xv0, regs.b8c0), original);
        assert_eq!((regs.lcs >> 16) & 0xf, 1);
        assert!(saved_xp_link(slot).is_none());
        assert_eq!(TLS.load(Relaxed), if request == 0 { 3 } else { 1 });
        drop(XpLinkReservation(slot));
    }
    REQUEST.store(0, Relaxed);
}

#[test]
fn apply_failure_keeps_pending_directive_recovery_and_returns_error() {
    let _guard = xp_recovery_tests::RECOVERY_TEST_LOCK.lock().unwrap();
    use core::sync::atomic::Ordering::Relaxed;
    REQUEST.store(0, Relaxed);
    TLS.store(3, Relaxed);
    let mut regs = MockXpRegs::gp102_gen1_x16();
    regs.stuck_directive = true;
    let slot = xp_link_slot(9021).unwrap();
    assert_eq!(apply_xp_pcie_gen_override(core::ptr::null_mut(), &mut regs,
        PcieSpeed::Gen3, true, slot), Err(-5));
    assert!(saved_xp_link(slot).is_some());
    assert_ne!(regs.link_cfg0 & XP_LINK_CONFIG_DIRECTIVE_MASK, 0);
    unsafe { nv_rs_retire_link_recovery(9021); }
}

#[test]
fn narrower_link_retains_recovery_until_original_width_returns() {
    let _guard = xp_recovery_tests::RECOVERY_TEST_LOCK.lock().unwrap();
    use core::sync::atomic::Ordering::Relaxed;
    for already_at_baseline_speed in [false, true] {
        REQUEST.store(0, Relaxed);
        TLS.store(3, Relaxed);
        let mut regs = MockXpRegs::gp102_gen1_x16();
        regs.train_width = Some(8);
        let slot = xp_link_slot(9022).unwrap();
        assert_eq!(apply_xp_pcie_gen_override(core::ptr::null_mut(), &mut regs,
            PcieSpeed::Gen3, true, slot), Ok(()));
        let saved = saved_xp_link(slot).unwrap();
        assert_eq!(saved.before_width, 16);
        assert_eq!(saved.width, 8);
        if already_at_baseline_speed {
            regs.lcs = (regs.lcs & !(0xf << 16)) | (1 << 16);
        }
        assert_eq!(restore_xp_pcie_link(core::ptr::null_mut(), &mut regs,
            PcieSpeed::Gen3, slot), Err(-5));
        drop(XpLinkReservation(slot));
        assert_eq!(saved_xp_link(slot), Some(saved));
        regs.lcs = (regs.lcs & !(0x3f << 20)) | (16 << 20);
        assert_eq!(restore_xp_pcie_link(core::ptr::null_mut(), &mut regs,
            PcieSpeed::Gen3, slot), Ok(()));
        assert!(saved_xp_link(slot).is_none());
        drop(XpLinkReservation(slot));
    }
}

#[test]
fn volta_prepare_restores_pending_baseline_before_stages_even_with_no_touch() {
    let _guard = xp_recovery_tests::RECOVERY_TEST_LOCK.lock().unwrap();
    use core::sync::atomic::Ordering::Relaxed;
    struct ForbiddenIo;
    impl RegisterIo for ForbiddenIo {
        fn read32(&mut self, _: u32) -> Result<u32, NvStatus> { panic!("no-touch read"); }
        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { panic!("no-touch write"); }
    }
    let pci = core::ptr::null_mut();
    REQUEST.store(PCIE_GEN_NO_TOUCH, Relaxed);
    TLS.store(3, Relaxed);

    // No pending restore: =0 touches nothing.
    let clean_slot = xp_link_slot(9030).unwrap();
    assert_eq!(prepare_volta_xp_link(pci, &mut ForbiddenIo, 9, clean_slot), Ok(()));
    drop(XpLinkReservation(clean_slot));

    // Pending restore + =0: fails before stages if restore fails; clears and skips new retraining if restore succeeds.
    let slot = xp_link_slot(9031).unwrap();
    let mut regs = MockXpRegs::gp102_gen1_x16();
    let saved = XpLinkSwitchOutcome {
        before: PcieSpeed::Gen1,
        target: PcieSpeed::Gen3,
        after: PcieSpeed::Gen3,
        width: 16,
        before_width: 16,
        changed: true,
        saved_upstream_tls: Some(1),
        saved_registers: Some([regs.link_cfg0, regs.xv0, regs.b8c0]),
        pending_controls: None,
    };
    save_xp_link(slot, Some(saved));
    regs.lcs = (regs.lcs & !(0xf << 16)) | (3 << 16);
    regs.stuck_directive = true;
    assert_eq!(prepare_volta_xp_link(pci, &mut regs, 9, slot), Err(-5));
    assert_eq!(
        saved_xp_link(slot).unwrap().pending_controls,
        Some([0xe000_0015, 0x0064_0003])
    );

    regs.stuck_directive = false;
    regs.link_cfg0 &= !XP_LINK_CONFIG_DIRECTIVE_MASK;
    assert_eq!(prepare_volta_xp_link(pci, &mut regs, 9, slot), Ok(()));
    assert!(saved_xp_link(slot).is_none());
    assert_eq!((regs.lcs >> 16) & 0xf, 1);
    assert_eq!(TLS.load(Relaxed), 1);
    drop(XpLinkReservation(slot));
    REQUEST.store(0, Relaxed);
}

#[test]
fn orderly_unbind_retry_restores_pending_xp_and_bridge_tls() {
    let _guard = xp_recovery_tests::RECOVERY_TEST_LOCK.lock().unwrap();
    use core::sync::atomic::Ordering::Relaxed;
    let pci = core::ptr::null_mut();
    TLS.store(3, Relaxed);
    let slot = xp_link_slot(9032).unwrap();
    let mut regs = MockXpRegs::gp102_gen1_x16();
    let saved = XpLinkSwitchOutcome {
        before: PcieSpeed::Gen1,
        target: PcieSpeed::Gen3,
        after: PcieSpeed::Gen3,
        width: 16,
        before_width: 16,
        changed: true,
        saved_upstream_tls: Some(1),
        saved_registers: Some([regs.link_cfg0, regs.xv0, regs.b8c0]),
        pending_controls: None,
    };
    save_xp_link(slot, Some(saved));
    regs.lcs = (regs.lcs & !(0xf << 16)) | (3 << 16);
    assert_eq!(retry_xp_link_recovery_with_io(9032, pci, &mut regs), Ok(()));
    assert!(saved_xp_link(slot).is_none());
    assert_eq!(TLS.load(Relaxed), 1);
    assert_eq!((regs.lcs >> 16) & 0xf, 1);
    // Retrying with nothing pending is a no-op.
    assert_eq!(retry_xp_link_recovery_with_io(9032, pci, &mut regs), Ok(()));
    unsafe { nv_rs_retire_link_recovery(9032); }
}

#[test]
fn auto_skips_unavailable_xp_capability_after_settling_recovery_but_aborts_dead_link() {
    let _guard = xp_recovery_tests::RECOVERY_TEST_LOCK.lock().unwrap();
    use core::sync::atomic::Ordering::Relaxed;
    let pci = core::ptr::null_mut();
    REQUEST.store(0, Relaxed);
    TLS.store(3, Relaxed);
    let slot = xp_link_slot(9033).unwrap();
    let mut regs = MockXpRegs::gp102_gen1_x16();
    let saved = XpLinkSwitchOutcome {
        before: PcieSpeed::Gen1,
        target: PcieSpeed::Gen3,
        after: PcieSpeed::Gen3,
        width: 16,
        before_width: 16,
        changed: true,
        saved_upstream_tls: None,
        saved_registers: Some([regs.link_cfg0, regs.xv0, regs.b8c0]),
        pending_controls: None,
    };
    save_xp_link(slot, Some(saved));
    regs.lcs = (regs.lcs & !(0xf << 16)) | (3 << 16);
    regs.dl_mgr0 = u32::MAX;
    assert_eq!(apply_xp_pcie_gen_override(pci, &mut regs, PcieSpeed::Gen3, true, slot), Ok(()));
    assert!(saved_xp_link(slot).is_none());
    assert_eq!((regs.lcs >> 16) & 0xf, 1);

    let writes_before = regs.writes;
    regs.lcs = u32::MAX;
    assert_eq!(apply_xp_pcie_gen_override(pci, &mut regs, PcieSpeed::Gen3, true, slot), Err(-5));
    assert_eq!(regs.writes, writes_before);
    unsafe { nv_rs_retire_link_recovery(9033); }
}

#[test]
fn busy_cleanup_wait_tracks_pending_controls_and_restores_after_settle() {
    let _guard = xp_recovery_tests::RECOVERY_TEST_LOCK.lock().unwrap();
    use core::sync::atomic::Ordering::Relaxed;
    let pci = core::ptr::null_mut();
    REQUEST.store(0, Relaxed);
    TLS.store(3, Relaxed);

    // 1. Apply-side stuck directive: retained baseline records pending_controls and notes
    //    flag NOTE_LEGACY_PCIE_PENDING_RECOVERY instead of reporting controls unwound.
    let slot = xp_link_slot(9034).unwrap();
    let mut regs = MockXpRegs::gp102_gen1_x16();
    let (orig_cfg, orig_xv0, orig_b8c0) = (regs.link_cfg0, regs.xv0, regs.b8c0);
    regs.stuck_directive = true;
    assert_eq!(apply_xp_pcie_gen_override(pci, &mut regs, PcieSpeed::Gen3, true, slot), Err(-5));
    assert_eq!(
        LAST_SWITCH_NOTE.load(Relaxed),
        0x8000_0000 | NOTE_LEGACY_PCIE_PENDING_RECOVERY | NvStatus::STATE_IN_USE.0
    );
    assert_eq!(
        LAST_RESTORE_NOTE.load(Relaxed),
        0x8000_0000 | NOTE_LEGACY_PCIE_PENDING_RECOVERY | NvStatus::STATE_IN_USE.0
    );
    let retained = saved_xp_link(slot).unwrap();
    assert_eq!(retained.pending_controls, Some([orig_xv0, orig_b8c0]));
    assert_eq!(regs.xv0, orig_xv0 | XVE_PRIV_XV_0_CYA_ASPM_MASK);
    assert_eq!(regs.b8c0, orig_b8c0 | XP_DL_CYA_1_SPEED_CHANGE_BIT);

    // Once directive settles, existing retry restores both temporary controls and clears slot.
    regs.stuck_directive = false;
    regs.link_cfg0 &= !XP_LINK_CONFIG_DIRECTIVE_MASK;
    assert_eq!(retry_xp_link_recovery_with_io(9034, pci, &mut regs), Ok(()));
    assert!(saved_xp_link(slot).is_none());
    assert_eq!((regs.link_cfg0, regs.xv0, regs.b8c0), (orig_cfg, orig_xv0, orig_b8c0));
    unsafe { nv_rs_retire_link_recovery(9034); }

    // 2. Teardown-side stuck directive: retained baseline is updated with pending_controls
    //    and restored once settled.
    let slot2 = xp_link_slot(9035).unwrap();
    let mut regs2 = MockXpRegs::gp102_gen1_x16();
    assert_eq!(apply_xp_pcie_gen_override(pci, &mut regs2, PcieSpeed::Gen3, true, slot2), Ok(()));
    assert_eq!(saved_xp_link(slot2).unwrap().pending_controls, None);
    regs2.stuck_directive = true;
    assert_eq!(restore_xp_pcie_link(pci, &mut regs2, PcieSpeed::Gen3, slot2), Err(-5));
    assert_eq!(
        LAST_RESTORE_NOTE.load(Relaxed),
        0x8000_0000 | NOTE_LEGACY_PCIE_PENDING_RECOVERY | NvStatus::STATE_IN_USE.0
    );
    assert_eq!(
        saved_xp_link(slot2).unwrap().pending_controls,
        Some([orig_xv0, orig_b8c0])
    );
    regs2.stuck_directive = false;
    regs2.link_cfg0 &= !XP_LINK_CONFIG_DIRECTIVE_MASK;
    assert_eq!(retry_xp_link_recovery_with_io(9035, pci, &mut regs2), Ok(()));
    assert!(saved_xp_link(slot2).is_none());
    assert_eq!((regs2.link_cfg0, regs2.xv0, regs2.b8c0), (orig_cfg, orig_xv0, orig_b8c0));
    unsafe { nv_rs_retire_link_recovery(9035); }
}

#[test]
fn pascal_auto_continues_when_recovery_settles_while_explicit_stays_fatal() {
    let _guard = xp_recovery_tests::RECOVERY_TEST_LOCK.lock().unwrap();
    use core::sync::atomic::Ordering::Relaxed;
    struct SettleDuringRecovery {
        inner: MockXpRegs,
        busy_cfg_reads_after_trigger: usize,
    }
    impl RegisterIo for SettleDuringRecovery {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if offset == NV_XP_PL_LINK_CONFIG_0 && self.inner.triggers > 0 && self.inner.stuck_directive {
                self.busy_cfg_reads_after_trigger += 1;
                // Stay busy through the 1000-poll trigger wait + 200-poll cleanup wait,
                // then settle on the first recovery wait_xp_idle read.
                if self.busy_cfg_reads_after_trigger > 1200 {
                    self.inner.stuck_directive = false;
                    self.inner.link_cfg0 &= !XP_LINK_CONFIG_DIRECTIVE_MASK;
                }
            }
            self.inner.read32(offset)
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.inner.write32(offset, value)
        }
    }

    let pci = core::ptr::null_mut();
    for (req, auto_max, expected, key) in [(0, true, Ok(()), 9036), (3, false, Err(-5), 9037)] {
        REQUEST.store(req, Relaxed);
        TLS.store(if req == 0 { 3 } else { 1 }, Relaxed);
        let mut base = MockXpRegs::gp102_gen1_x16();
        let orig = (base.link_cfg0, base.xv0, base.b8c0);
        base.stuck_directive = true;
        let mut io = SettleDuringRecovery {
            inner: base,
            busy_cfg_reads_after_trigger: 0,
        };
        let slot = xp_link_slot(key).unwrap();
        assert_eq!(
            apply_xp_pcie_gen_override(pci, &mut io, PcieSpeed::Gen3, auto_max, slot),
            expected
        );
        assert!(saved_xp_link(slot).is_none());
        assert_eq!((io.inner.link_cfg0, io.inner.xv0, io.inner.b8c0), orig);
        assert_eq!((io.inner.lcs >> 16) & 0xf, 1);
        assert_eq!(TLS.load(Relaxed), if req == 0 { 3 } else { 1 });
        unsafe { nv_rs_retire_link_recovery(key); }
    }
    REQUEST.store(0, Relaxed);
}
'''
imports = 'use nv_rs_core::gpu::{pcie_bif::*, registers::RegisterIo};\n'
Path(sys.argv[1]).write_text(stubs + imports + recovery + tables + mock + extra)
PY
"$RUSTC" --edition=2024 --test "$TASK_OUT/fixture.rs" --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi.rlib" --extern nv_rs_core="$TASK_OUT/libnv_rs_core.rlib" -L dependency="$TASK_OUT" -o "$TASK_OUT/fixture"
"$TASK_OUT/fixture" --test-threads=32
