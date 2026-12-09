//! Opt-in compute instruction-level preemption (CILP) helpers for the Pascal signed runtime
//! (GP102 behind `gp102_cilp`, default `0` = off).
//!
//! Public NVIDIA Pascal kernel sources (`OE4T/linux-nvgpu` `gp10b` and
//! `NVIDIA/open-gpu-kernel-modules` `kernel_graphics_object.c`) and stock 580.178.04 RM
//! (`_nv033715rm`, `_nv033192rm`) show that a compute context uses CILP by writing `0` (WFI)
//! to `MAIN + 0x80` (`graphics_preemption_options`) and `2` (CILP) to `MAIN + 0x84`
//! (`compute_preemption_options`) with no extra GFXP preemption buffers:
//! - `preempt_ctxsw_buffer` (FECS method `0x1a` / `MAIN + 0x68` `full_preemption_ptr`), `spill`,
//!   `beta_cb`, `pagepool`, and `rtv_cb` are allocated and patched only for graphics preemption
//!   (`NVGPU_PREEMPTION_MODE_GRAPHICS_GFXP`, `common/gr/ctx.c` and `gp10b/gr_gp10b.c`).
//! - New context `MAIN` save counters `0xd0..0xdc` (`WFI`, `CTA`, `GFXP`, `CILP`) are zeroed
//!   (`gp10b_ctxsw_prog_init_ctxsw_hdr_data`), providing hardware proof of CILP saves at teardown.
//! - FECS `CTXSW_INTR1` (`0x409c18` bit 1, cleared via `0x409c20 = 0x2`) signals CILP save
//!   completion (`gp10b_gr_intr_handle_fecs_error`). Clearing it before acknowledging
//!   `PGRAPH_INTR` bit 19 (`FECS_ERROR`) prevents level-triggered stall IRQ storms under
//!   `gp102_events`.
//!
//! Modes behind `gp102_cilp`:
//! - `0` (`CilpPolicy::Off`, default): CTA fallback everywhere.
//! - `1` (`CilpPolicy::TeardownOnly`): normal execution and timeslicing run in CTA (`MAIN + 0x84 = 1`);
//!   before tearing down a dying TSG (`stop_channel` with no surviving enabled sibling, fault
//!   recovery, or `deactivate`), `MAIN + 0x84` is upgraded to CILP (`2`) right before `TSG_PREEMPT`.
//! - `>= 2` (`CilpPolicy::Full`): full timeslicing + teardown CILP (`MAIN + 0x84 = 2` from creation
//!   or `SET_CTXSW_PREEMPTION_MODE`).
//!
//! Everything in this module is pure; `kernel/rmapi_engine.rs` performs the hardware accesses.

use crate::gpu::cilp_preempt::ComputePreemptMode;

/// `MAIN` image `graphics_preemption_options` (`hw_ctxsw_prog_gp10b.h`; `0` = WFI).
pub const MAIN_GRAPHICS_PREEMPTION_OPTIONS: u64 = 0x80;
/// `MAIN` image `compute_preemption_options` (`hw_ctxsw_prog_gp10b.h`).
pub const MAIN_COMPUTE_PREEMPTION_OPTIONS: u64 = 0x84;
/// `MAIN` image `num_wfi_save_ops`.
pub const MAIN_NUM_WFI_SAVE_OPS: u64 = 0xd0;
/// `MAIN` image `num_cta_save_ops`.
pub const MAIN_NUM_CTA_SAVE_OPS: u64 = 0xd4;
/// `MAIN` image `num_gfxp_save_ops`.
pub const MAIN_NUM_GFXP_SAVE_OPS: u64 = 0xd8;
/// `MAIN` image `num_cilp_save_ops`.
pub const MAIN_NUM_CILP_SAVE_OPS: u64 = 0xdc;
/// Counters zeroed on each new `MAIN` clone (`gp10b_ctxsw_prog_init_ctxsw_hdr_data`).
pub const MAIN_SAVE_OP_COUNTERS: [u64; 4] = [
    MAIN_NUM_WFI_SAVE_OPS,
    MAIN_NUM_CTA_SAVE_OPS,
    MAIN_NUM_GFXP_SAVE_OPS,
    MAIN_NUM_CILP_SAVE_OPS,
];

/// `NV_PGRAPH_PRI_FECS_HOST_INT_STATUS` (`gr_fecs_host_int_status_r`).
pub const FECS_HOST_INT_STATUS: u32 = 0x40_9c18;
/// `NV_PGRAPH_PRI_FECS_HOST_INT_CLEAR` (`gr_fecs_host_int_clear_r`).
pub const FECS_HOST_INT_CLEAR: u32 = 0x40_9c20;
/// `CTXSW_INTR1`: CILP ctxsw save completed (status bit and W1C clear bit).
pub const FECS_HOST_INT_CTXSW_INTR1: u32 = 1 << 1;
/// `NV_PGRAPH_INTR_FECS_ERROR`: PGRAPH summary bit for FECS host interrupts.
pub const PGRAPH_INTR_FECS_ERROR: u32 = 1 << 19;

/// Bring-up note: `MAIN` save counters at teardown, `cilp << 16 | cta` (16-bit saturated).
pub const NOTE_CILP_SAVES: u32 = 0x4349_0010;
/// Bring-up note: `MAIN` `mode << 16 | wfi` at teardown (`mode` = word read back from `0x84`).
pub const NOTE_CILP_MODE_WFI: u32 = 0x4349_0011;
/// Bring-up note: writing CILP to `MAIN` failed and fell back to CTA
/// (`1` = CILP write failed, CTA succeeded; `2` = CTA write also failed).
pub const NOTE_CILP_FALLBACK: u32 = 0x4349_0012;
/// Bring-up note: zeroing a new `MAIN` save counter failed (value: byte offset).
pub const NOTE_CILP_COUNTERS: u32 = 0x4349_0013;
/// Bring-up note: FECS `CTXSW_INTR1` cleared (value: activation count, first & every 1024th).
pub const NOTE_CILP_FECS_INTR1: u32 = 0x4349_0014;
/// Maximum teardown counter note pairs per engine activation.
pub const NOTE_CILP_TEARDOWN_LIMIT: u32 = 32;

/// Active Pascal CILP policy selected by `gp102_cilp` on GP102.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CilpPolicy {
    /// Default (`gp102_cilp=0` or ineligible GPU): CTA fallback everywhere.
    Off,
    /// `gp102_cilp=1`: CTA during normal execution/timeslicing; upgrade `MAIN + 0x84` to CILP
    /// right before tearing down a dying TSG (never restored).
    TeardownOnly,
    /// `gp102_cilp>=2`: full CILP during both timeslicing and teardown.
    Full,
}

impl CilpPolicy {
    /// True when any CILP mode (`TeardownOnly` or `Full`) is active for counters/teardown/IRQ.
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// True when `SET_CTXSW_PREEMPTION_MODE(CILP)` writes CILP immediately for timeslicing.
    pub const fn allows_timeslice_cilp(self) -> bool {
        matches!(self, Self::Full)
    }
}

/// Resolves the GP102 CILP policy from the `gp102_cilp` module parameter, target chip check,
/// and live signed Pascal graphics owner.
pub const fn cilp_policy(param: u32, is_target_chip: bool, pascal_graphics: bool) -> CilpPolicy {
    if !is_target_chip || !pascal_graphics {
        return CilpPolicy::Off;
    }
    match param {
        0 => CilpPolicy::Off,
        1 => CilpPolicy::TeardownOnly,
        _ => CilpPolicy::Full,
    }
}

/// Maps a `SET_CTXSW_PREEMPTION_MODE` `cilpPreemptMode` word (`0` WFI, `1` CTA, `2` CILP) to the
/// staged `ComputePreemptMode`. Only `CilpPolicy::Full` stages CILP for normal timeslicing;
/// `Off` and `TeardownOnly` stage CTA (`RMFailOnNoCILP=0`).
pub const fn requested_compute_mode(word: u32, policy: CilpPolicy) -> Option<ComputePreemptMode> {
    match word {
        0 => Some(ComputePreemptMode::Wfi),
        1 => Some(ComputePreemptMode::Cta),
        2 if policy.allows_timeslice_cilp() => Some(ComputePreemptMode::Cilp),
        2 => Some(ComputePreemptMode::Cta),
        _ => None,
    }
}

/// Effective mode written to `MAIN + 0x84`: CILP is permitted whenever `policy.is_enabled()`
/// (`Full` for timeslicing/teardown, `TeardownOnly` for explicit teardown upgrades); otherwise CTA.
pub const fn main_compute_mode(mode: ComputePreemptMode, policy: CilpPolicy) -> ComputePreemptMode {
    match mode {
        ComputePreemptMode::Cilp if !policy.is_enabled() => ComputePreemptMode::Cta,
        other => other,
    }
}

/// Whether teardown should upgrade `MAIN + 0x84` from CTA to CILP right before `TSG_PREEMPT`:
/// true only under `TeardownOnly` when the group requested CILP and no sibling channel remains
/// enabled (so the saved context will never be restored).
pub const fn should_upgrade_teardown_to_cilp(
    policy: CilpPolicy,
    cilp_requested: bool,
    has_surviving_enabled_sibling: bool,
) -> bool {
    matches!(policy, CilpPolicy::TeardownOnly) && cilp_requested && !has_surviving_enabled_sibling
}

/// Whether `stop_channel` must skip re-enabling sibling channels of a TSG whose entire
/// membership is being torn down under `TeardownOnly` CILP, ensuring a CILP-saved context is
/// never restored onto GR0 before the remaining sibling channels finish stopping.
pub const fn should_skip_sibling_reenable(
    policy: CilpPolicy,
    cilp_requested: bool,
    group_tearing_down: bool,
) -> bool {
    matches!(policy, CilpPolicy::TeardownOnly) && cilp_requested && group_tearing_down
}

/// Returns whether a channel resource mapping should be GPU L2-cached (`VOL = 0`).
///
/// On Pascal signed-graphics GPUs, the GR `MAIN` context buffer (`resource_id == 0` in VRAM)
/// is mapped uncacheable (`VOL = 1`, matching `nvgpu/common/gr/ctx.c`) so host PRAMIN updates
/// to `MAIN` bypass GPU L2 without coherence hazards.
pub const fn main_buffer_cached(uses_gp107_graphics: bool, resource_id: u32, video: bool) -> bool {
    !(uses_gp107_graphics && video && resource_id == 0)
}

/// Whether Pascal CILP (teardown-only or full) is active for this engine.
pub const fn cilp_allowed(param: u32, is_target_chip: bool, pascal_graphics: bool) -> bool {
    cilp_policy(param, is_target_chip, pascal_graphics).is_enabled()
}

/// Packs teardown notes `(cilp << 16 | cta, mode << 16 | wfi)`, saturating each field to 16 bits
/// and encoding unreadable words (`None`) as `0xffff`.
pub fn teardown_note_values(
    mode: Option<u32>,
    wfi: Option<u32>,
    cta: Option<u32>,
    cilp: Option<u32>,
) -> (u32, u32) {
    let field = |v: Option<u32>| v.map_or(0xffff, |v| v.min(0xffff));
    (
        (field(cilp) << 16) | field(cta),
        (field(mode) << 16) | field(wfi),
    )
}

/// Returns `Some(clear_bits)` for `FECS_HOST_INT_CLEAR` when `PGRAPH_INTR` reports `FECS_ERROR`
/// and `FECS_HOST_INT_STATUS` has `CTXSW_INTR1` set (ignoring `u32::MAX` PCI disconnects).
pub const fn fecs_intr1_clear(gr_intr: u32, host_status: u32) -> Option<u32> {
    if gr_intr & PGRAPH_INTR_FECS_ERROR != 0
        && host_status != u32::MAX
        && host_status & FECS_HOST_INT_CTXSW_INTR1 != 0
    {
        Some(FECS_HOST_INT_CTXSW_INTR1)
    } else {
        None
    }
}

/// PGRAPH interrupt bits remaining for error diagnostics after clearing `CTXSW_INTR1`: drops
/// `FECS_ERROR` when `CTXSW_INTR1` was the sole active FECS host interrupt bit.
pub const fn gr_bits_after_intr1(gr_intr: u32, host_status: u32) -> u32 {
    if host_status & !FECS_HOST_INT_CTXSW_INTR1 == 0 {
        gr_intr & !PGRAPH_INTR_FECS_ERROR
    } else {
        gr_intr
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ComputePreemptMode::{Cilp, Cta, Wfi};

    /// Header offsets patched by `gp107_firmware::CLONED_CONTEXT_HEADER`.
    const CLONE_HEADER: [u64; 9] = [0x10, 0x14, 0x18, 0x1c, 0x20, 0x28, 0x2c, 0xf4, 0xf8];

    #[test]
    fn header_offsets_and_layout_match_nvgpu_gp10b() {
        assert_eq!(MAIN_GRAPHICS_PREEMPTION_OPTIONS, 0x80);
        assert_eq!(MAIN_COMPUTE_PREEMPTION_OPTIONS, 0x84);
        assert_eq!(MAIN_SAVE_OP_COUNTERS, [0xd0, 0xd4, 0xd8, 0xdc]);
        for off in MAIN_SAVE_OP_COUNTERS {
            assert_eq!(off & 3, 0, "counter offset must be 32-bit aligned");
            assert!(off < 0x100, "counter offset must sit in MAIN 256B header");
            assert!(!CLONE_HEADER.contains(&off));
        }
        assert_eq!(MAIN_GRAPHICS_PREEMPTION_OPTIONS & 3, 0);
        assert!(!CLONE_HEADER.contains(&MAIN_GRAPHICS_PREEMPTION_OPTIONS));
        assert_eq!(MAIN_COMPUTE_PREEMPTION_OPTIONS & 3, 0);
        assert!(!CLONE_HEADER.contains(&MAIN_COMPUTE_PREEMPTION_OPTIONS));
        assert_eq!(Wfi as u32, 0);
        assert_eq!(Cta as u32, 1);
        assert_eq!(Cilp as u32, 2);
        assert_eq!(FECS_HOST_INT_STATUS, 0x40_9c18);
        assert_eq!(FECS_HOST_INT_CLEAR, 0x40_9c20);
        assert_eq!(FECS_HOST_INT_CTXSW_INTR1, 0x2);
        assert_eq!(PGRAPH_INTR_FECS_ERROR, 0x8_0000);
    }

    #[test]
    fn parameter_off_keeps_cta_fallback() {
        assert_eq!(requested_compute_mode(0, CilpPolicy::Off), Some(Wfi));
        assert_eq!(requested_compute_mode(1, CilpPolicy::Off), Some(Cta));
        assert_eq!(requested_compute_mode(2, CilpPolicy::Off), Some(Cta));
        assert_eq!(requested_compute_mode(3, CilpPolicy::Off), None);
        assert_eq!(requested_compute_mode(u32::MAX, CilpPolicy::Off), None);
        assert_eq!(main_compute_mode(Cilp, CilpPolicy::Off), Cta);
        assert_eq!(main_compute_mode(Cta, CilpPolicy::Off), Cta);
        assert_eq!(main_compute_mode(Wfi, CilpPolicy::Off), Wfi);
    }

    #[test]
    fn teardown_only_stages_cta_and_permits_explicit_cilp_upgrade() {
        assert_eq!(
            requested_compute_mode(0, CilpPolicy::TeardownOnly),
            Some(Wfi)
        );
        assert_eq!(
            requested_compute_mode(1, CilpPolicy::TeardownOnly),
            Some(Cta)
        );
        assert_eq!(
            requested_compute_mode(2, CilpPolicy::TeardownOnly),
            Some(Cta)
        );
        assert_eq!(requested_compute_mode(3, CilpPolicy::TeardownOnly), None);
        assert_eq!(main_compute_mode(Cilp, CilpPolicy::TeardownOnly), Cilp);
        assert_eq!(main_compute_mode(Cta, CilpPolicy::TeardownOnly), Cta);
        assert_eq!(main_compute_mode(Wfi, CilpPolicy::TeardownOnly), Wfi);
    }

    #[test]
    fn full_policy_passes_cilp_through() {
        assert_eq!(requested_compute_mode(0, CilpPolicy::Full), Some(Wfi));
        assert_eq!(requested_compute_mode(1, CilpPolicy::Full), Some(Cta));
        assert_eq!(requested_compute_mode(2, CilpPolicy::Full), Some(Cilp));
        assert_eq!(requested_compute_mode(3, CilpPolicy::Full), None);
        assert_eq!(requested_compute_mode(7, CilpPolicy::Full), None);
        assert_eq!(main_compute_mode(Cilp, CilpPolicy::Full), Cilp);
        assert_eq!(main_compute_mode(Cta, CilpPolicy::Full), Cta);
        assert_eq!(main_compute_mode(Wfi, CilpPolicy::Full), Wfi);
    }

    #[test]
    fn cilp_policy_and_gate_require_target_chip_and_pascal_owner() {
        assert_eq!(cilp_policy(0, true, true), CilpPolicy::Off);
        assert_eq!(cilp_policy(1, true, true), CilpPolicy::TeardownOnly);
        assert_eq!(cilp_policy(2, true, true), CilpPolicy::Full);
        assert_eq!(cilp_policy(7, true, true), CilpPolicy::Full);
        assert_eq!(cilp_policy(1, false, true), CilpPolicy::Off);
        assert_eq!(cilp_policy(2, true, false), CilpPolicy::Off);
        assert!(cilp_allowed(1, true, true));
        assert!(cilp_allowed(2, true, true));
        assert!(!cilp_allowed(0, true, true));
        assert!(!cilp_allowed(1, false, true));
        assert!(!cilp_allowed(1, true, false));
        assert!(!cilp_allowed(0, false, false));
    }

    #[test]
    fn teardown_upgrade_predicate_only_fires_for_dying_teardown_only_tsg() {
        assert!(should_upgrade_teardown_to_cilp(
            CilpPolicy::TeardownOnly,
            true,
            false
        ));
        assert!(!should_upgrade_teardown_to_cilp(
            CilpPolicy::TeardownOnly,
            true,
            true
        ));
        assert!(!should_upgrade_teardown_to_cilp(
            CilpPolicy::TeardownOnly,
            false,
            false
        ));
        assert!(!should_upgrade_teardown_to_cilp(
            CilpPolicy::Off,
            true,
            false
        ));
        assert!(!should_upgrade_teardown_to_cilp(
            CilpPolicy::Full,
            true,
            false
        ));
        assert!(should_skip_sibling_reenable(
            CilpPolicy::TeardownOnly,
            true,
            true
        ));
        assert!(!should_skip_sibling_reenable(
            CilpPolicy::TeardownOnly,
            true,
            false
        ));
        assert!(!should_skip_sibling_reenable(
            CilpPolicy::TeardownOnly,
            false,
            true
        ));
        assert!(!should_skip_sibling_reenable(CilpPolicy::Off, true, true));
        assert!(!should_skip_sibling_reenable(CilpPolicy::Full, true, true));
    }

    #[test]
    fn teardown_notes_pack_saturate_and_encode_unreadable() {
        let (saves, mode_wfi) = teardown_note_values(Some(2), Some(1), Some(3), Some(40));
        assert_eq!(saves, (40 << 16) | 3);
        assert_eq!(mode_wfi, (2 << 16) | 1);
        let big = Some(0x1_0000);
        let (saves, mode_wfi) = teardown_note_values(Some(2), big, big, Some(5));
        assert_eq!(saves, (5 << 16) | 0xffff);
        assert_eq!(mode_wfi, (2 << 16) | 0xffff);
        let (saves, mode_wfi) = teardown_note_values(None, None, None, None);
        assert_eq!(saves, 0xffff_ffff);
        assert_eq!(mode_wfi, 0xffff_ffff);
    }

    #[test]
    fn fecs_intr1_clear_and_remaining_gr_bits() {
        assert_eq!(fecs_intr1_clear(0x8_0000, 0x2), Some(0x2));
        assert_eq!(fecs_intr1_clear(0x8_0010, 0x3), Some(0x2));
        assert_eq!(fecs_intr1_clear(0x8_0000, 0x1), None);
        assert_eq!(fecs_intr1_clear(0x10, 0x2), None);
        assert_eq!(fecs_intr1_clear(0x8_0000, u32::MAX), None);
        assert_eq!(gr_bits_after_intr1(0x8_0010, 0x2), 0x10);
        assert_eq!(gr_bits_after_intr1(0x8_0000, 0x2), 0);
        assert_eq!(gr_bits_after_intr1(0x8_0010, 0x8_0002), 0x8_0010);
    }

    #[test]
    fn pascal_main_buffer_is_mapped_uncached_only_on_gp107_graphics_vram() {
        assert!(!main_buffer_cached(true, 0, true));
        assert!(main_buffer_cached(true, 1, true));
        assert!(main_buffer_cached(true, 0, false));
        assert!(main_buffer_cached(false, 0, true));
        assert!(main_buffer_cached(false, 1, false));
    }
}
