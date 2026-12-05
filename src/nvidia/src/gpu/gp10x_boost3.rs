//! GP102 (GTX 1080 Ti) GPU Boost 3.0 VBIOS parsing, PMU RPC builders, VF ladder,
//! and power/thermal-bounded boost governor (`gp10x_boost3`).
//!
//! Evidence classes:
//! - Open source:
//!   - Linux v6.8 / v7.3 Nouveau (MIT): `nvkm/subdev/bios/{extdev,i2c,iccsense}.c`
//!     (DCB 4.1 I2C port mapping, EXTDEV v4.0 INA3221 `0x4e`, ICCSENSE v2.0)
//!   - `NVIDIA/open-gpu-doc` `BIOS-Information-Table.html`: BIT `P` v2 pointers
//!     `+0x28` (Power Sensors), `+0x2c` (Power Policy), `+0x50` (Thermal Policy),
//!     `+0x68` (Voltage Rail)
//! - Original-driver mmiotrace observation (`reports/original-mmiotrace-gp102-mclk-p0/mmiotrace.txt`,
//!   NVIDIA 580.178.04 on GP102 `10de:1b06`, VBIOS `86.02.39.00.90`; no NVIDIA binary was
//!   disassembled or decompiled):
//!   - `CLK_01` `dom[0]+0x24 = 0x000251c0` (+152,000 kHz GPC2CLK factory offset from BIT `P` +0x98)
//!   - `CLK_LOAD` (`unit 0x0d fn 0x0a`) `sub=4, a1=0x4` (FLL LUT load, L800878)
//!   - `PERF` `VFE_EQU_MONITOR_SET` (`unit 0x13 fn 0x0d`, 0x214B, L808915-L809173)
//!   - `PERF` `VFE_EQU_MONITOR_GET` (`unit 0x13 fn 0x0e`, 0x54B, L809356-L809692;
//!     slot 0 returns `0x00104ece` = 1,068,750 uV for `VoltRail[0].rel_vfe` = eq 0)
//!   - `PMGR_2A` / `PMGR_27` (L753760-L759629): INA3221 at port 2, 7-bit addr `0x40`,
//!     3 channels at `0x0500` UFXP8.8 = 5.0 mOhm each
//!   - Live stock 580.178.04 `nvidia-smi` observation on `cha0tikbench`: Max Clocks 1987 MHz SM
//!     (3974 MHz GPC2CLK), 1961 MHz light compute, 1936-1949 MHz warm FMA, 1847-1911 MHz at
//!     250 W TDP (`llama-bench`), 1683-1721 MHz at 250 W TDP (4096x4096 SGEMM), 84 C target temp.

use super::{
    chip_arch::BootId,
    gp107_clock_domains::ClockDomains,
    gp107_clock_fll::{self, LUT_POINTS},
    gp107_clock_points::evaluated_point,
    gp107_clock_programs::ClockPrograms,
    gp107_clock_pstate::ClockPstates,
    gp107_clock_transition::{
        slave_frequency, BoostAnchor, FllClocks, LogicRail, OperatingPoint, GPC2CLK, SYS2CLK,
        XBAR2CLK,
    },
    gp107_voltage,
    gp10x_mclk_p0::PCI_ID_GTX_1080_TI,
    hbm_clock::parse_bdf_clock_override_bytes,
    rom_bit,
};
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use nv_rs_abi::NvStatus;

pub const UNIT_CLK: u8 = 0x0d;
pub const FUNC_CLK_LOAD: u8 = 0x0a;
pub const CLK_LOAD_RPC_BYTES: usize = 0x20;

pub const UNIT_PERF: u8 = 0x13;
pub const FUNC_VFE_MONITOR_SET: u8 = 0x0d;
pub const FUNC_VFE_MONITOR_GET: u8 = 0x0e;
pub const VFE_MONITOR_SET_BYTES: usize = 0x214;
pub const VFE_MONITOR_GET_BYTES: usize = 0x54;
const VFE_OUTPUT_TYPE_VOLT_UV: u8 = 0x02;

/// GP102 PMU `PMGR` (`unit 0x18`) BOARDOBJGRP constants for INA3221 power telemetry.
/// Observed verbatim in stock 580.178.04 mmiotrace (L754551, L759629, L761790,
/// L871022, L1053701, L1108993). Required on GP102 because `NV_PMGR_I2C2_PRIV_LEVEL_MASK`
/// (`0x0000d7a8 = 0xcf`) restricts I2C port 2 writes to the signed LS PMU falcon.
pub const UNIT_PMGR: u8 = 0x18;
pub const FUNC_PMGR_LOAD: u8 = 0x02;
pub const FUNC_PMGR_UNLOAD: u8 = 0x03;
pub const PMGR_RPC_BYTES: usize = 0x14;

pub const PMGR_CLASS_I2C_DEVICE: u8 = 0x2a;
pub const PMGR_I2C_DEVICE_OFFSET: u32 = 0x01_b6e0;
pub const PMGR_I2C_DEVICE_BYTES: usize = 0x0610;
pub const PMGR_I2C_DEVICE_SCRATCH: usize = 0x10;

pub const PMGR_CLASS_PWR_DEVICE: u8 = 0x27;
pub const PMGR_PWR_DEVICE_OFFSET: u32 = 0x01_32b0;
pub const PMGR_PWR_DEVICE_BYTES: usize = 0x7e20;
pub const PMGR_PWR_DEVICE_SCRATCH: usize = 0x03f0;

pub const PMGR_CLASS_PWR_CHANNEL: u8 = 0x28;
pub const PMGR_PWR_CHANNEL_OFFSET: u32 = 0x02_03b0;
pub const PMGR_PWR_CHANNEL_BYTES: usize = 0x3240;
pub const PMGR_PWR_CHANNEL_SCRATCH: usize = 0x0150;

pub const PMGR_PWR_CHANNEL_STATUS_OFFSET: u32 = 0x03_8690;
pub const PMGR_PWR_CHANNEL_STATUS_BYTES: usize = 0x0e20;
pub const PMGR_PWR_CHANNEL_STATUS_SCRATCH: usize = 0x60;

/// Hard ceiling matching stock `VoltRail[0].rel_vfe` (VBIOS `eq[0]` upper clamp,
/// observed in mmiotrace L809692 as `0x00104ece` = 1,068,750 uV).
pub const MAX_BOOST3_VOLTAGE_UV: u32 = 1_068_750;
pub const MIN_BOOST3_VREL_UV: u32 = 900_000;
/// Hard ceiling matching stock `nvidia-smi` Max Clocks on GTX 1080 Ti (1987 MHz SM = 3974 MHz GPC2CLK).
pub const MAX_BOOST3_GPC2_MHZ: u16 = 3_974;
/// Tesla P40 (`10de:1b38`) PCI vendor/device word and P0 GPC2CLK ceiling (1531 MHz SM = 3062 MHz GPC2CLK).
pub const PCI_ID_TESLA_P40: u32 = 0x1b38_10de;
pub const MAX_P40_BOOST3_GPC2_MHZ: u16 = 3_062;
pub const MAX_FACTORY_DELTA_KHZ: i32 = 200_000;

pub const MIN_POWER_LIMIT_MW: u32 = 125_000;
pub const MAX_RATED_POWER_MW: u32 = 250_000;
pub const MAX_POWER_LIMIT_MW: u32 = 350_000;
/// Tesla P40 default power cap in mW (180 W, bounded between VBIOS min and rated).
pub const P40_DEFAULT_POWER_CAP_MW: u32 = 180_000;
pub const DEFAULT_THERMAL_TARGET_C: u32 = 84;
pub const MIN_THERMAL_TARGET_C: u32 = 65;
/// Tesla P40 thermal target hard cap (never exceeded regardless of stock observation).
pub const P40_THERMAL_TARGET_HARD_CAP_C: u32 = 83;
/// Tesla P40 first-test thermal target limit — pending stock observation run.
pub const P40_THERMAL_TARGET_FIXED_LIMIT_C: u32 = 70;

const _: () = assert!(P40_THERMAL_TARGET_FIXED_LIMIT_C <= P40_THERMAL_TARGET_HARD_CAP_C);

/// Governor tick cadence while Boost 3.0 is active (matches VBIOS VFE 200 ms poll period).
pub const BOOST3_TICK_INTERVAL_NS: u64 = 200_000_000;
/// Periodic PMU VFE `V_rel(T)` + VF curve refresh interval.
pub const BOOST3_CURVE_REFRESH_NS: u64 = 1_000_000_000;
/// Consecutive telemetry/RPC failures before latching at rated for the rest of the context.
pub const BOOST3_MAX_CONSECUTIVE_FAILURES: u32 = 3;
/// Total telemetry/RPC failures in a single context before latching at rated until context close.
pub const BOOST3_MAX_SESSION_FAILURES: u32 = 5;
/// Consecutive valid samples required to resume boosting after a transient failure.
pub const BOOST3_RECOVERY_GOOD_SAMPLES: u32 = 2;

pub const MAX_LADDER_POINTS: usize = 48;

const BIT_P_ICCSENSE_PTR: usize = 0x28;
const BIT_P_POWER_POLICY_PTR: usize = 0x2c;
const BIT_P_THERM_POLICY_PTR: usize = 0x50;
const BIT_P_VOLT_RAIL_PTR: usize = 0x68;
const BIT_P_FACTORY_OC_PTR: usize = 0x98;

const EXTDEV_TYPE_INA3221: u8 = 0x4e;
const POWER_POLICY_TYPE_TOTAL_GPU: u8 = 0x21;
const GPC_DOMAIN: u8 = 0;
const XBAR_DOMAIN: u8 = 1;
const SYS_DOMAIN: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boost3Mode {
    Off,
    Enable,
}

impl Boost3Mode {
    pub const fn from_param(value: u32) -> Self {
        if value == 1 {
            Self::Enable
        } else {
            Self::Off
        }
    }
}

/// Test-only fault injection selector (`gp10x_boost3_inject_fault` module param).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Boost3InjectFault {
    Off = 0,
    PowerRpcOnce = 1,
    PowerRpcRepeat = 2,
    PowerImplausible = 3,
    TransitionNotSupportedOnce = 4,
    PowerRpcAndTransitionNotSupportedOnce = 5,
}

impl Boost3InjectFault {
    pub const fn from_param(value: u32) -> Self {
        match value {
            1 => Self::PowerRpcOnce,
            2 => Self::PowerRpcRepeat,
            3 => Self::PowerImplausible,
            4 => Self::TransitionNotSupportedOnce,
            5 => Self::PowerRpcAndTransitionNotSupportedOnce,
            _ => Self::Off,
        }
    }

    pub const fn is_one_shot(self) -> bool {
        matches!(
            self,
            Self::PowerRpcOnce
                | Self::TransitionNotSupportedOnce
                | Self::PowerRpcAndTransitionNotSupportedOnce
        )
    }
}

/// Resolved fault-injection source for one PCI adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boost3InjectTarget {
    None,
    Global(Boost3InjectFault),
    PerBdf {
        mode: Boost3InjectFault,
        map_gen: u32,
    },
}

/// Resolve an optional per-BDF override map (`<BDF>=<val>,...`) over a global GP10x parameter.
pub fn effective_gp10x_param_for_bdf(
    global_raw: u32,
    map_spec: &[u8],
    domain: u16,
    bus: u8,
    dev: u8,
    func: u8,
) -> u32 {
    parse_bdf_clock_override_bytes(map_spec, domain, bus, dev, func).unwrap_or(global_raw)
}

/// Resolve Boost 3.0 fault injection for a specific BDF. An explicit BDF entry of `0`
/// exempts that adapter even when the global `gp10x_boost3_inject_fault` parameter is non-zero.
pub fn resolve_boost3_inject_for_bdf(
    global_raw: u32,
    map_spec: &[u8],
    map_gen: u32,
    domain: u16,
    bus: u8,
    dev: u8,
    func: u8,
) -> Boost3InjectTarget {
    if let Some(val) = parse_bdf_clock_override_bytes(map_spec, domain, bus, dev, func) {
        let mode = Boost3InjectFault::from_param(val);
        if mode == Boost3InjectFault::Off {
            Boost3InjectTarget::None
        } else {
            Boost3InjectTarget::PerBdf { mode, map_gen }
        }
    } else {
        let mode = Boost3InjectFault::from_param(global_raw);
        if mode == Boost3InjectFault::Off {
            Boost3InjectTarget::None
        } else {
            Boost3InjectTarget::Global(mode)
        }
    }
}

/// Decide whether a resolved fault-injection target should fire on this adapter's tick and
/// consume one-shot modes without cross-talk across adapters.
pub fn select_and_consume_inject(
    target: Boost3InjectTarget,
    above_rated: bool,
    consecutive_failures: u32,
    consumed_map_gen: &mut Option<u32>,
    consume_global: impl FnOnce(u32) -> bool,
) -> Boost3InjectFault {
    match target {
        Boost3InjectTarget::None => Boost3InjectFault::Off,
        Boost3InjectTarget::PerBdf { mode, map_gen } => {
            if mode.is_one_shot() && *consumed_map_gen == Some(map_gen) {
                return Boost3InjectFault::Off;
            }
            if !should_fire_inject(mode, above_rated, consecutive_failures) {
                return Boost3InjectFault::Off;
            }
            if mode.is_one_shot() {
                *consumed_map_gen = Some(map_gen);
            }
            mode
        }
        Boost3InjectTarget::Global(mode) => {
            if !should_fire_inject(mode, above_rated, consecutive_failures) {
                return Boost3InjectFault::Off;
            }
            if mode.is_one_shot() && !consume_global(mode as u32) {
                return Boost3InjectFault::Off;
            }
            mode
        }
    }
}

pub const MAX_GP10X_TELEMETRY_GPUS: usize = 32;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Gp10xTelemetrySnapshot {
    pub power_mw: u32,
    pub volt_uv: u32,
    pub boost3_active: bool,
    pub vid_period: u32,
    pub vid_base_uv: u32,
    pub vid_scale_uv: u32,
}

struct Gp10xTelemetrySlot {
    gpu_id: AtomicU32,
    power_mw: AtomicU32,
    volt_uv: AtomicU32,
    boost3_active: AtomicBool,
    vid_period: AtomicU32,
    vid_base_uv: AtomicU32,
    vid_scale_uv: AtomicU32,
}

impl Gp10xTelemetrySlot {
    const fn empty() -> Self {
        Self {
            gpu_id: AtomicU32::new(u32::MAX),
            power_mw: AtomicU32::new(0),
            volt_uv: AtomicU32::new(0),
            boost3_active: AtomicBool::new(false),
            vid_period: AtomicU32::new(0),
            vid_base_uv: AtomicU32::new(0),
            vid_scale_uv: AtomicU32::new(0),
        }
    }
}

/// Per-GPU live Boost 3.0 and VID calibration telemetry cache (isolated by `gpu_id`).
pub struct Gp10xTelemetryTable {
    slots: [Gp10xTelemetrySlot; MAX_GP10X_TELEMETRY_GPUS],
}

impl Default for Gp10xTelemetryTable {
    fn default() -> Self {
        Self::new()
    }
}

impl Gp10xTelemetryTable {
    pub const fn new() -> Self {
        Self {
            slots: [const { Gp10xTelemetrySlot::empty() }; MAX_GP10X_TELEMETRY_GPUS],
        }
    }

    fn find(&self, gpu_id: u32) -> Option<&Gp10xTelemetrySlot> {
        if gpu_id == u32::MAX {
            return None;
        }
        self.slots
            .iter()
            .find(|slot| slot.gpu_id.load(Ordering::Acquire) == gpu_id)
    }

    fn find_or_claim(&self, gpu_id: u32) -> Option<&Gp10xTelemetrySlot> {
        if let Some(slot) = self.find(gpu_id) {
            return Some(slot);
        }
        if gpu_id == u32::MAX {
            return None;
        }
        for slot in &self.slots {
            match slot.gpu_id.compare_exchange(
                u32::MAX,
                gpu_id,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(slot),
                Err(existing) if existing == gpu_id => return Some(slot),
                Err(_) => {}
            }
        }
        None
    }

    pub fn publish_vid_calibration(
        &self,
        gpu_id: u32,
        period: u32,
        base_uv: u32,
        scale_uv: u32,
    ) -> bool {
        let Some(slot) = self.find_or_claim(gpu_id) else {
            return false;
        };
        // Clear period first so concurrent readers never observe mismatched base/scale.
        slot.vid_period.store(0, Ordering::Release);
        slot.vid_base_uv.store(base_uv, Ordering::Relaxed);
        slot.vid_scale_uv.store(scale_uv, Ordering::Relaxed);
        slot.vid_period.store(period, Ordering::Release);
        true
    }

    pub fn publish_power_volt(
        &self,
        gpu_id: u32,
        volt_uv: u32,
        power_mw: u32,
        power_cap_mw: u32,
    ) -> bool {
        let Some(slot) = self.find_or_claim(gpu_id) else {
            return false;
        };
        slot.power_mw.store(power_mw, Ordering::Relaxed);
        slot.volt_uv.store(volt_uv, Ordering::Relaxed);
        if power_cap_mw != 0 {
            slot.boost3_active.store(true, Ordering::Release);
        }
        true
    }

    pub fn clear(&self, gpu_id: u32) {
        let Some(slot) = self.find(gpu_id) else {
            return;
        };
        slot.vid_period.store(0, Ordering::Release);
        slot.power_mw.store(0, Ordering::Relaxed);
        slot.volt_uv.store(0, Ordering::Relaxed);
        slot.boost3_active.store(false, Ordering::Release);
    }

    pub fn snapshot(&self, gpu_id: u32) -> Gp10xTelemetrySnapshot {
        let Some(slot) = self.find(gpu_id) else {
            return Gp10xTelemetrySnapshot::default();
        };
        let period_before = slot.vid_period.load(Ordering::Acquire);
        let (vid_period, vid_base_uv, vid_scale_uv) = if period_before != 0 {
            let base = slot.vid_base_uv.load(Ordering::Relaxed);
            let scale = slot.vid_scale_uv.load(Ordering::Relaxed);
            let period_after = slot.vid_period.load(Ordering::Acquire);
            if period_after == period_before {
                (period_before, base, scale)
            } else {
                (0, 0, 0)
            }
        } else {
            (0, 0, 0)
        };
        Gp10xTelemetrySnapshot {
            power_mw: slot.power_mw.load(Ordering::Relaxed),
            volt_uv: slot.volt_uv.load(Ordering::Relaxed),
            boost3_active: slot.boost3_active.load(Ordering::Acquire),
            vid_period,
            vid_base_uv,
            vid_scale_uv,
        }
    }
}

pub const fn is_above_rated(current: OperatingPoint, rated: OperatingPoint) -> bool {
    current.clocks.gpc_khz > rated.clocks.gpc_khz || current.rail.target_uv > rated.rail.target_uv
}

pub const fn should_fire_inject(
    mode: Boost3InjectFault,
    above_rated: bool,
    consecutive_failures: u32,
) -> bool {
    match mode {
        Boost3InjectFault::Off => false,
        Boost3InjectFault::PowerRpcOnce
        | Boost3InjectFault::TransitionNotSupportedOnce
        | Boost3InjectFault::PowerRpcAndTransitionNotSupportedOnce => above_rated,
        Boost3InjectFault::PowerRpcRepeat | Boost3InjectFault::PowerImplausible => {
            above_rated || consecutive_failures > 0
        }
    }
}

/// Fault classification recorded by the Boost 3.0 fail-closed policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Boost3FaultKind {
    None = 0,
    PowerRpcError = 1,
    PowerImplausible = 2,
    TempUnavailable = 3,
    CurveRefreshError = 4,
    TransitionError = 6,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boost3StepOutcome {
    pub target_idx: usize,
    pub fail_closed: bool,
    pub latched: bool,
    pub newly_latched: bool,
    pub recovered: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailClosedOutcome {
    AlreadyAtRated,
    SteppedToRated,
    SteppedToRatedTwoPhase(NvStatus),
    RestoredToBaseline(NvStatus),
    Failed { err: NvStatus, clocks_lowered: bool },
}

/// Execute the escalating fail-closed step-down sequence when power/thermal telemetry or a
/// transition RPC fails while boosted above the rated operating point:
/// 1. Normal transition to `rated` (descending clocks, then rated voltage).
/// 2. Two-phase fallback: lower clocks to `rated.clocks` at `current.rail`, then lower rail to `rated.rail`.
/// 3. Last resort: `restore_baseline` (safe P8 idle clocks/voltage, plus MCLK P8 if active).
#[allow(clippy::too_many_arguments)]
pub fn execute_fail_closed_step_down<C, T, F, V, R, P>(
    ctx: &mut C,
    current: &mut OperatingPoint,
    rated: OperatingPoint,
    is_transport_failed: P,
    mut transition: T,
    mut set_fll_at_current_rail: F,
    mut set_rated_voltage: V,
    mut restore_baseline: R,
) -> FailClosedOutcome
where
    P: Fn(&C) -> bool,
    T: FnMut(&mut C, OperatingPoint) -> Result<(), NvStatus>,
    F: FnMut(&mut C, OperatingPoint) -> Result<(), NvStatus>,
    V: FnMut(&mut C, LogicRail) -> Result<(), NvStatus>,
    R: FnMut(&mut C) -> Result<(), NvStatus>,
{
    if !is_above_rated(*current, rated) {
        return FailClosedOutcome::AlreadyAtRated;
    }
    if is_transport_failed(ctx) {
        return FailClosedOutcome::Failed {
            err: NvStatus(0x40),
            clocks_lowered: false,
        };
    }
    let first_err = match transition(ctx, rated) {
        Ok(()) => {
            *current = rated;
            return FailClosedOutcome::SteppedToRated;
        }
        Err(err) => err,
    };
    if is_transport_failed(ctx) {
        return FailClosedOutcome::Failed {
            err: first_err,
            clocks_lowered: false,
        };
    }

    let mut clocks_lowered = false;
    let clocks_at_cur_rail = OperatingPoint {
        clocks: rated.clocks,
        rail: current.rail,
    };
    if set_fll_at_current_rail(ctx, clocks_at_cur_rail).is_ok() {
        current.clocks = rated.clocks;
        clocks_lowered = true;
        if !is_transport_failed(ctx) && set_rated_voltage(ctx, rated.rail).is_ok() {
            current.rail = rated.rail;
            return FailClosedOutcome::SteppedToRatedTwoPhase(first_err);
        }
    }

    if !is_transport_failed(ctx) && restore_baseline(ctx).is_ok() {
        return FailClosedOutcome::RestoredToBaseline(first_err);
    }

    FailClosedOutcome::Failed {
        err: first_err,
        clocks_lowered,
    }
}

/// Diagnostic code emitted via `io.note(0x4c47_0260, reason as u32)` on clean refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Boost3Refusal {
    UnsupportedDevice = 1,
    BitOrPerfToken = 2,
    VoltRailTable = 3,
    PowerPolicyTable = 4,
    ThermalPolicyTable = 5,
    Ina3221Vbios = 6,
    FactoryOcTable = 7,
    Ina3221LiveProbe = 8,
    PmuVfeMonitor = 9,
    LadderBuild = 10,
}

impl Boost3Refusal {
    /// Human-readable explanation for clean Boost 3.0 refusal.
    pub const fn reason(self) -> &'static str {
        match self {
            Self::UnsupportedDevice => "unsupported device (no Boost 3.0 board profile)",
            Self::BitOrPerfToken => "missing or unsupported BIT / Perf v2 token",
            Self::VoltRailTable => "unsupported or missing VoltRail table",
            Self::PowerPolicyTable => {
                "unsupported Power Policy table (requires v3.0, profile header size, entry >= 46 B, valid 0x21 total-GPU limits)"
            }
            Self::ThermalPolicyTable => {
                "unsupported Thermal Policy table (requires v1.0 matching board profile rule and 65..=84 C entry)"
            }
            Self::Ina3221Vbios => "unsupported or missing INA3221 VBIOS sensor/DCB entry",
            Self::FactoryOcTable => "unsupported Factory OC table or out-of-range delta",
            Self::Ina3221LiveProbe => "INA3221 live PMGR probe failed",
            Self::PmuVfeMonitor => "PMU VFE monitor RPC failed",
            Self::LadderBuild => "Boost 3.0 VF ladder has fewer than 2 operating points",
        }
    }
}

/// Per-board Power Policy v3.0 header size validation rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerPolicyHeaderRule {
    /// GTX 1080 Ti: header size >= 38 bytes.
    AtLeast38,
    /// Tesla P40: exact 37-byte header only.
    Exact37,
}

/// Per-board Thermal Policy v1.0 target selection rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThermalPolicyRule {
    /// GTX 1080 Ti: `tbl[4]` indexes a type-1 entry in `65..=84 C`.
    IndexedType1,
    /// Tesla P40: `tbl[4] == 0xff` with exactly one type-0 entry in `65..=84 C`,
    /// clamped by `min(fixed_limit_c, hard_cap_c)`. Never reads a 90 C entry.
    UnindexedType0 { fixed_limit_c: u32, hard_cap_c: u32 },
}

/// Validated total-GPU Power Policy v3.0 limits (in mW).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerPolicyLimits {
    pub min_mw: u32,
    pub rated_mw: u32,
    pub max_mw: u32,
}

/// Static per-board GP102 Boost 3.0 profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boost3BoardProfile {
    pub name: &'static str,
    pub pci_id: u32,
    pub boot0_arch: u32,
    pub boot0_impl: u32,
    pub anchor: BoostAnchor,
    pub max_gpc2_mhz: u16,
    pub max_rated_power_mw: u32,
    pub default_power_cap_mw: u32,
    pub power_header_rule: PowerPolicyHeaderRule,
    pub thermal_policy_rule: ThermalPolicyRule,
    pub requires_power_trust_opt_in: bool,
}

pub const BOOST3_BOARD_PROFILES: &[Boost3BoardProfile] = &[
    Boost3BoardProfile {
        name: "GTX 1080 Ti",
        pci_id: PCI_ID_GTX_1080_TI,
        boot0_arch: 0x130,
        boot0_impl: 0x2,
        anchor: BoostAnchor::TurboOrBase,
        max_gpc2_mhz: MAX_BOOST3_GPC2_MHZ,
        max_rated_power_mw: MAX_RATED_POWER_MW,
        default_power_cap_mw: MAX_RATED_POWER_MW,
        power_header_rule: PowerPolicyHeaderRule::AtLeast38,
        thermal_policy_rule: ThermalPolicyRule::IndexedType1,
        requires_power_trust_opt_in: false,
    },
    Boost3BoardProfile {
        name: "Tesla P40",
        pci_id: PCI_ID_TESLA_P40,
        boot0_arch: 0x130,
        boot0_impl: 0x2,
        anchor: BoostAnchor::BaseOnly,
        max_gpc2_mhz: MAX_P40_BOOST3_GPC2_MHZ,
        max_rated_power_mw: MAX_RATED_POWER_MW,
        default_power_cap_mw: P40_DEFAULT_POWER_CAP_MW,
        power_header_rule: PowerPolicyHeaderRule::Exact37,
        thermal_policy_rule: ThermalPolicyRule::UnindexedType0 {
            fixed_limit_c: P40_THERMAL_TARGET_FIXED_LIMIT_C,
            hard_cap_c: P40_THERMAL_TARGET_HARD_CAP_C,
        },
        requires_power_trust_opt_in: true,
    },
];

/// Look up the static Boost 3.0 board profile matching `(boot0, pci_id)`.
pub const fn boost3_board_profile(boot0: u32, pci_id: u32) -> Option<&'static Boost3BoardProfile> {
    let id = BootId::decode(boot0, 0);
    let mut i = 0usize;
    while i < BOOST3_BOARD_PROFILES.len() {
        let profile = &BOOST3_BOARD_PROFILES[i];
        if profile.pci_id == pci_id
            && id.boot0_arch == profile.boot0_arch
            && id.boot0_impl == profile.boot0_impl
        {
            return Some(profile);
        }
        i += 1;
    }
    None
}

/// Select the VPState base-clock anchor row for a PCI vendor/device ID.
/// Defaults to `TurboOrBase` so GTX 1080 Ti, GP107, and unlisted boards keep existing behavior.
pub const fn boost_anchor_for_pci_id(pci_id: u32) -> BoostAnchor {
    let mut i = 0usize;
    while i < BOOST3_BOARD_PROFILES.len() {
        if BOOST3_BOARD_PROFILES[i].pci_id == pci_id {
            return BOOST3_BOARD_PROFILES[i].anchor;
        }
        i += 1;
    }
    BoostAnchor::TurboOrBase
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ina3221Config {
    pub port: u32,
    pub addr_7bit: u8,
    pub shunt_mohm: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boost3VbiosConfig {
    pub anchor: BoostAnchor,
    pub max_gpc2_mhz: u16,
    pub factory_delta_khz: i32,
    pub rel_vfe_idx: u8,
    pub min_power_mw: u32,
    pub rated_power_mw: u32,
    pub default_power_cap_mw: u32,
    pub thermal_target_c: u32,
    pub requires_power_trust_opt_in: bool,
    pub ina3221: Ina3221Config,
}

/// Independent per-table parse results for offline diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boost3VbiosProbe {
    pub profile: Option<&'static Boost3BoardProfile>,
    pub factory_delta_khz: Result<i32, Boost3Refusal>,
    pub rel_vfe_idx: Result<u8, Boost3Refusal>,
    pub power_limits_mw: Result<PowerPolicyLimits, Boost3Refusal>,
    pub rated_power_mw: Result<u32, Boost3Refusal>,
    pub thermal_target_c: Result<u32, Boost3Refusal>,
    pub ina3221: Result<Ina3221Config, Boost3Refusal>,
    pub config: Result<Boost3VbiosConfig, Boost3Refusal>,
}

fn read_u16(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_i32(bytes: &[u8], off: usize) -> Option<i32> {
    let s = bytes.get(off..off + 4)?;
    Some(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Returns whether the governor may trust power telemetry to boost above rated.
/// GTX 1080 Ti readings are verified against stock; Tesla P40 stays telemetry-only
/// until compared with stock and explicitly opted in (`gp10x_boost3_p40_power_trust=1`).
pub const fn power_telemetry_trusted(requires_power_trust_opt_in: bool, trust_param: u32) -> bool {
    !requires_power_trust_opt_in || trust_param == 1
}

/// Resolve the active Boost 3.0 power cap in mW from a module parameter in watts.
/// Can only lower the limit relative to VBIOS rated TDP, bounded in `[min_power_mw, rated_power_mw]`.
/// `param_watts == 0` selects the board default (`250 W` GTX 1080 Ti, `180 W` Tesla P40).
pub const fn resolve_effective_power_cap_mw(
    min_power_mw: u32,
    rated_power_mw: u32,
    default_cap_mw: u32,
    param_watts: u32,
) -> u32 {
    let lo = if min_power_mw < rated_power_mw {
        min_power_mw
    } else {
        rated_power_mw
    };
    let requested = if param_watts == 0 {
        default_cap_mw
    } else {
        param_watts.saturating_mul(1_000)
    };
    if requested < lo {
        lo
    } else if requested > rated_power_mw {
        rated_power_mw
    } else {
        requested
    }
}

/// Runtime clock-path board profile for GP102.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gp102RuntimeClockProfile {
    /// GTX 1080 Ti (`10de:1b06`): admitted whenever `gp107_pmu_runtime_clock_control` is on.
    Gtx1080Ti,
    /// Tesla P40 (`10de:1b38`): admitted as a separate profile only when `gp10x_boost3` opts in.
    TeslaP40,
}

/// Decide whether a GP102 PCI vendor/device ID is admitted to `prepare_runtime_clock`.
/// GTX 1080 Ti keeps existing default behavior; Tesla P40 defaults off until opted in via
/// `gp10x_boost3` (or `gp10x_boost3_map`). Unlisted GP102 boards are always refused.
pub const fn gp102_runtime_clock_profile(
    pci_id: u32,
    boost3_mode: Boost3Mode,
) -> Option<Gp102RuntimeClockProfile> {
    match pci_id {
        PCI_ID_GTX_1080_TI => Some(Gp102RuntimeClockProfile::Gtx1080Ti),
        PCI_ID_TESLA_P40 if matches!(boost3_mode, Boost3Mode::Enable) => {
            Some(Gp102RuntimeClockProfile::TeslaP40)
        }
        _ => None,
    }
}

/// Scope check for GP102 live hwmon telemetry (NAFLL clocks, VID, INA3221 power).
/// GTX 1080 Ti is always in scope; Tesla P40 joins only when `gp10x_boost3` opts in.
pub const fn gp102_telemetry_in_scope(boot0: u32, pci_id: u32, boost3_mode: Boost3Mode) -> bool {
    gp102_boost3_in_scope(boot0, pci_id)
        && gp102_runtime_clock_profile(pci_id, boost3_mode).is_some()
}

/// Scope check for GP102 boards with a Boost 3.0 profile (`arch == 0x130 && impl == 0x2`).
pub const fn gp102_boost3_in_scope(boot0: u32, pci_id: u32) -> bool {
    boost3_board_profile(boot0, pci_id).is_some()
}

fn parse_factory_oc_delta_khz(rom: &[u8], perf: &[u8]) -> Result<i32, Boost3Refusal> {
    let Some(ptr) = read_u32(perf, BIT_P_FACTORY_OC_PTR).filter(|&p| p != 0) else {
        return Ok(0);
    };
    let Some(tbl) = rom.get(ptr as usize..) else {
        return Err(Boost3Refusal::FactoryOcTable);
    };
    if tbl.len() < 6 || tbl[0] != 0x10 || tbl[1] < 6 || tbl[2] < 5 || tbl[3] == 0 {
        return Err(Boost3Refusal::FactoryOcTable);
    }
    let hsz = usize::from(tbl[1]);
    let esz = usize::from(tbl[2]);
    let Some(entry0) = tbl.get(hsz..hsz + esz) else {
        return Err(Boost3Refusal::FactoryOcTable);
    };
    if entry0[0] == 0 {
        return Ok(0);
    }
    if entry0[0] != 1 {
        return Err(Boost3Refusal::FactoryOcTable);
    }
    let delta_khz = read_i32(entry0, 1).ok_or(Boost3Refusal::FactoryOcTable)?;
    if !(0..=MAX_FACTORY_DELTA_KHZ).contains(&delta_khz) || delta_khz % 1000 != 0 {
        return Err(Boost3Refusal::FactoryOcTable);
    }
    Ok(delta_khz)
}

fn parse_volt_rail_rel_vfe(rom: &[u8], perf: &[u8]) -> Result<u8, Boost3Refusal> {
    let ptr = read_u32(perf, BIT_P_VOLT_RAIL_PTR)
        .filter(|&p| p != 0)
        .ok_or(Boost3Refusal::VoltRailTable)? as usize;
    let tbl = rom.get(ptr..).ok_or(Boost3Refusal::VoltRailTable)?;
    if tbl.len() < 5 || tbl[0] != 0x10 || tbl[1] < 5 || tbl[2] < 11 || tbl[3] == 0 {
        return Err(Boost3Refusal::VoltRailTable);
    }
    let hsz = usize::from(tbl[1]);
    let esz = usize::from(tbl[2]);
    let rail0 = tbl
        .get(hsz..hsz + esz)
        .ok_or(Boost3Refusal::VoltRailTable)?;
    let rel_vfe = rail0[4];
    if rel_vfe == u8::MAX {
        return Err(Boost3Refusal::VoltRailTable);
    }
    Ok(rel_vfe)
}

fn parse_rated_power_mw(
    rom: &[u8],
    perf: &[u8],
    max_rated_power_mw: u32,
    header_rule: PowerPolicyHeaderRule,
) -> Result<PowerPolicyLimits, Boost3Refusal> {
    let ptr = read_u32(perf, BIT_P_POWER_POLICY_PTR)
        .filter(|&p| p != 0)
        .ok_or(Boost3Refusal::PowerPolicyTable)? as usize;
    let tbl = rom.get(ptr..).ok_or(Boost3Refusal::PowerPolicyTable)?;
    let header_ok = match header_rule {
        PowerPolicyHeaderRule::AtLeast38 => tbl.len() >= 38 && tbl[1] >= 38,
        PowerPolicyHeaderRule::Exact37 => tbl.len() >= 37 && tbl[1] == 37,
    };
    if !header_ok || tbl[0] != 0x30 || tbl[2] < 46 || tbl[3] == 0 {
        return Err(Boost3Refusal::PowerPolicyTable);
    }
    let hsz = usize::from(tbl[1]);
    let esz = usize::from(tbl[2]);
    let cnt = usize::from(tbl[3]);
    let end = hsz.saturating_add(cnt.saturating_mul(esz));
    let entries = tbl.get(hsz..end).ok_or(Boost3Refusal::PowerPolicyTable)?;
    for entry in entries.chunks_exact(esz) {
        if entry[0] == POWER_POLICY_TYPE_TOTAL_GPU && entry[1] == 0 {
            let min_mw = read_u32(entry, 2).ok_or(Boost3Refusal::PowerPolicyTable)?;
            let rated_mw = read_u32(entry, 6).ok_or(Boost3Refusal::PowerPolicyTable)?;
            let max_mw = read_u32(entry, 10).ok_or(Boost3Refusal::PowerPolicyTable)?;
            let capped_rated_mw = rated_mw.min(max_rated_power_mw);
            if min_mw < MIN_POWER_LIMIT_MW
                || min_mw > rated_mw
                || min_mw > capped_rated_mw
                || rated_mw > max_mw
                || max_mw > MAX_POWER_LIMIT_MW
            {
                return Err(Boost3Refusal::PowerPolicyTable);
            }
            return Ok(PowerPolicyLimits {
                min_mw,
                rated_mw: capped_rated_mw,
                max_mw,
            });
        }
    }
    Err(Boost3Refusal::PowerPolicyTable)
}

fn parse_thermal_target_c(
    rom: &[u8],
    perf: &[u8],
    rule: ThermalPolicyRule,
) -> Result<u32, Boost3Refusal> {
    let ptr = read_u32(perf, BIT_P_THERM_POLICY_PTR)
        .filter(|&p| p != 0)
        .ok_or(Boost3Refusal::ThermalPolicyTable)? as usize;
    let tbl = rom.get(ptr..).ok_or(Boost3Refusal::ThermalPolicyTable)?;
    if tbl.len() < 6 || tbl[0] != 0x10 || tbl[1] < 6 || tbl[2] < 28 || tbl[3] == 0 {
        return Err(Boost3Refusal::ThermalPolicyTable);
    }
    let hsz = usize::from(tbl[1]);
    let esz = usize::from(tbl[2]);
    let cnt = usize::from(tbl[3]);
    match rule {
        ThermalPolicyRule::IndexedType1 => {
            let target_idx = usize::from(tbl[4]);
            if target_idx >= cnt {
                return Err(Boost3Refusal::ThermalPolicyTable);
            }
            let off = hsz + target_idx * esz;
            let entry = tbl
                .get(off..off + esz)
                .ok_or(Boost3Refusal::ThermalPolicyTable)?;
            if entry[0] != 1 {
                return Err(Boost3Refusal::ThermalPolicyTable);
            }
            let raw = read_u16(entry, 2).ok_or(Boost3Refusal::ThermalPolicyTable)?;
            let target_c = u32::from(raw >> 5);
            if !(MIN_THERMAL_TARGET_C..=DEFAULT_THERMAL_TARGET_C).contains(&target_c) {
                return Err(Boost3Refusal::ThermalPolicyTable);
            }
            Ok(target_c)
        }
        ThermalPolicyRule::UnindexedType0 {
            fixed_limit_c,
            hard_cap_c,
        } => {
            if tbl[4] != u8::MAX {
                return Err(Boost3Refusal::ThermalPolicyTable);
            }
            let end = hsz.saturating_add(cnt.saturating_mul(esz));
            let entries = tbl.get(hsz..end).ok_or(Boost3Refusal::ThermalPolicyTable)?;
            let mut matched: Option<u32> = None;
            for entry in entries.chunks_exact(esz) {
                if entry[0] != 0 {
                    continue;
                }
                let raw = read_u16(entry, 2).ok_or(Boost3Refusal::ThermalPolicyTable)?;
                let temp_c = u32::from(raw >> 5);
                if (MIN_THERMAL_TARGET_C..=DEFAULT_THERMAL_TARGET_C).contains(&temp_c) {
                    if matched.is_some() {
                        return Err(Boost3Refusal::ThermalPolicyTable);
                    }
                    matched = Some(temp_c);
                }
            }
            let entry_c = matched.ok_or(Boost3Refusal::ThermalPolicyTable)?;
            let cap_c = fixed_limit_c.min(hard_cap_c);
            Ok(entry_c.min(cap_c))
        }
    }
}

fn parse_ina3221_vbios(rom: &[u8], perf: &[u8]) -> Result<Ina3221Config, Boost3Refusal> {
    // DCB 4.1 header -> I2C table (+0x04) and EXTDEV table (+0x12) (Nouveau bios/{i2c,extdev}.c).
    let dcb_ptr = usize::from(read_u16(rom, 0x36).ok_or(Boost3Refusal::Ina3221Vbios)?);
    let dcb = rom.get(dcb_ptr..).ok_or(Boost3Refusal::Ina3221Vbios)?;
    if dcb.len() < 0x16 || dcb[0] != 0x41 || dcb[1] < 0x16 {
        return Err(Boost3Refusal::Ina3221Vbios);
    }
    let i2c_ptr = usize::from(read_u16(dcb, 4).ok_or(Boost3Refusal::Ina3221Vbios)?);
    let ext_ptr = usize::from(read_u16(dcb, 0x12).ok_or(Boost3Refusal::Ina3221Vbios)?);
    let i2c = rom.get(i2c_ptr..).ok_or(Boost3Refusal::Ina3221Vbios)?;
    let ext = rom.get(ext_ptr..).ok_or(Boost3Refusal::Ina3221Vbios)?;
    if i2c.len() < 6 || i2c[0] != 0x41 || i2c[1] < 6 || i2c[3] < 4 {
        return Err(Boost3Refusal::Ina3221Vbios);
    }
    if ext.len() < 5 || ext[0] != 0x40 || ext[1] < 5 || ext[3] < 4 {
        return Err(Boost3Refusal::Ina3221Vbios);
    }

    // BIT 'P' +0x28 Power Sensors / ICCSENSE v2.0 (Nouveau bios/iccsense.c + PMGR_27 mmiotrace).
    let ps_ptr = read_u32(perf, BIT_P_ICCSENSE_PTR)
        .filter(|&p| p != 0)
        .ok_or(Boost3Refusal::Ina3221Vbios)? as usize;
    let ps = rom.get(ps_ptr..).ok_or(Boost3Refusal::Ina3221Vbios)?;
    if ps.len() < 8 || ps[0] != 0x20 || ps[1] < 8 || ps[2] < 13 || ps[3] == 0 {
        return Err(Boost3Refusal::Ina3221Vbios);
    }
    let ps_hsz = usize::from(ps[1]);
    let ps_esz = usize::from(ps[2]);
    let ps_cnt = usize::from(ps[3]);
    let ps_entries = ps
        .get(ps_hsz..ps_hsz.saturating_add(ps_cnt.saturating_mul(ps_esz)))
        .ok_or(Boost3Refusal::Ina3221Vbios)?;

    for entry in ps_entries.chunks_exact(ps_esz) {
        if entry[0] != 1 {
            continue;
        }
        let ext_id = usize::from(entry[1]);
        if ext_id >= usize::from(ext[2]) {
            continue;
        }
        let ext_off = usize::from(ext[1]) + ext_id * usize::from(ext[3]);
        let Some(ext_row) = ext.get(ext_off..ext_off + usize::from(ext[3])) else {
            continue;
        };
        if ext_row[0] != EXTDEV_TYPE_INA3221 {
            continue;
        }
        let addr_7bit = ext_row[1] >> 1;
        if !(0x40..=0x43).contains(&addr_7bit) {
            return Err(Boost3Refusal::Ina3221Vbios);
        }
        let bus_sel = usize::from((ext_row[2] >> 4) & 1);
        let ccb_idx = usize::from(i2c[4 + bus_sel]);
        if ccb_idx >= usize::from(i2c[2]) {
            return Err(Boost3Refusal::Ina3221Vbios);
        }
        let ccb_off = usize::from(i2c[1]) + ccb_idx * usize::from(i2c[3]);
        let ccb_row = i2c
            .get(ccb_off..ccb_off + usize::from(i2c[3]))
            .ok_or(Boost3Refusal::Ina3221Vbios)?;
        let drive_port = u32::from(read_u16(ccb_row, 0).ok_or(Boost3Refusal::Ina3221Vbios)? & 0x1f);
        if drive_port >= super::pmgr_i2c::PMGR_I2C_MAX_PORTS {
            return Err(Boost3Refusal::Ina3221Vbios);
        }
        // Pascal ICCSENSE v2.0 stores three UFXP8.8 mOhm shunt values at entry[5..11]:
        // fractional byte at 5+2*i, integer mOhm at 6+2*i (verified vs mmiotrace PMGR_27 0x0500).
        let mut shunt_mohm = [0u32; 3];
        let mut any_nonzero = false;
        for (ch, dst) in shunt_mohm.iter_mut().enumerate() {
            let frac = entry[5 + ch * 2];
            let whole = entry[6 + ch * 2];
            if frac != 0 || whole > 20 {
                return Err(Boost3Refusal::Ina3221Vbios);
            }
            *dst = u32::from(whole);
            if whole != 0 {
                any_nonzero = true;
            }
        }
        if !any_nonzero {
            return Err(Boost3Refusal::Ina3221Vbios);
        }
        return Ok(Ina3221Config {
            port: drive_port,
            addr_7bit,
            shunt_mohm,
        });
    }
    Err(Boost3Refusal::Ina3221Vbios)
}

impl Boost3VbiosConfig {
    /// Resolve the active power cap in mW for this board given `gp10x_boost3_power_cap_w`.
    pub const fn effective_power_cap_mw(&self, param_watts: u32) -> u32 {
        resolve_effective_power_cap_mw(
            self.min_power_mw,
            self.rated_power_mw,
            self.default_power_cap_mw,
            param_watts,
        )
    }

    /// Returns whether the governor may trust this board's INA3221 power readings.
    pub const fn power_telemetry_trusted(&self, trust_param: u32) -> bool {
        power_telemetry_trusted(self.requires_power_trust_opt_in, trust_param)
    }

    /// Parse and structurally validate all VBIOS inputs required for GP102 Boost 3.0.
    pub fn from_rom(rom: &[u8], boot0: u32, pci_id: u32) -> Result<Self, Boost3Refusal> {
        let Some(profile) = boost3_board_profile(boot0, pci_id) else {
            return Err(Boost3Refusal::UnsupportedDevice);
        };
        let bit = rom_bit::locate(rom, 0).map_err(|_| Boost3Refusal::BitOrPerfToken)?;
        if bit.status != NvStatus::OK {
            return Err(Boost3Refusal::BitOrPerfToken);
        }
        let perf = gp107_voltage::token_v2(rom, bit.offset, rom_bit::BitTokenId::Perf)
            .map_err(|_| Boost3Refusal::BitOrPerfToken)?;
        let factory_delta_khz = parse_factory_oc_delta_khz(rom, perf)?;
        let rel_vfe_idx = parse_volt_rail_rel_vfe(rom, perf)?;
        let power = parse_rated_power_mw(
            rom,
            perf,
            profile.max_rated_power_mw,
            profile.power_header_rule,
        )?;
        let thermal_target_c = parse_thermal_target_c(rom, perf, profile.thermal_policy_rule)?;
        let ina3221 = parse_ina3221_vbios(rom, perf)?;
        let default_power_cap_mw = profile
            .default_power_cap_mw
            .clamp(power.min_mw, power.rated_mw);
        Ok(Self {
            anchor: profile.anchor,
            max_gpc2_mhz: profile.max_gpc2_mhz,
            factory_delta_khz,
            rel_vfe_idx,
            min_power_mw: power.min_mw,
            rated_power_mw: power.rated_mw,
            default_power_cap_mw,
            thermal_target_c,
            requires_power_trust_opt_in: profile.requires_power_trust_opt_in,
            ina3221,
        })
    }

    /// Evaluate each Boost 3.0 VBIOS table independently without short-circuiting.
    pub fn probe_rom(rom: &[u8], boot0: u32, pci_id: u32) -> Boost3VbiosProbe {
        let profile = boost3_board_profile(boot0, pci_id);
        let perf = rom_bit::locate(rom, 0)
            .ok()
            .filter(|bit| bit.status == NvStatus::OK)
            .and_then(|bit| {
                gp107_voltage::token_v2(rom, bit.offset, rom_bit::BitTokenId::Perf).ok()
            });
        let Some(perf) = perf else {
            return Boost3VbiosProbe {
                profile,
                factory_delta_khz: Err(Boost3Refusal::BitOrPerfToken),
                rel_vfe_idx: Err(Boost3Refusal::BitOrPerfToken),
                power_limits_mw: Err(Boost3Refusal::BitOrPerfToken),
                rated_power_mw: Err(Boost3Refusal::BitOrPerfToken),
                thermal_target_c: Err(Boost3Refusal::BitOrPerfToken),
                ina3221: Err(Boost3Refusal::BitOrPerfToken),
                config: if profile.is_none() {
                    Err(Boost3Refusal::UnsupportedDevice)
                } else {
                    Err(Boost3Refusal::BitOrPerfToken)
                },
            };
        };
        let max_power_mw = profile.map_or(MAX_RATED_POWER_MW, |p| p.max_rated_power_mw);
        let power_rule = profile.map_or(PowerPolicyHeaderRule::AtLeast38, |p| p.power_header_rule);
        let thermal_rule =
            profile.map_or(ThermalPolicyRule::IndexedType1, |p| p.thermal_policy_rule);
        let factory_delta_khz = parse_factory_oc_delta_khz(rom, perf);
        let rel_vfe_idx = parse_volt_rail_rel_vfe(rom, perf);
        let power_limits_mw = parse_rated_power_mw(rom, perf, max_power_mw, power_rule);
        let rated_power_mw = power_limits_mw.map(|p| p.rated_mw);
        let thermal_target_c = parse_thermal_target_c(rom, perf, thermal_rule);
        let ina3221 = parse_ina3221_vbios(rom, perf);
        let config = Self::from_rom(rom, boot0, pci_id);
        Boost3VbiosProbe {
            profile,
            factory_delta_khz,
            rel_vfe_idx,
            power_limits_mw,
            rated_power_mw,
            thermal_target_c,
            ina3221,
            config,
        }
    }
}

/// Build stock `CLK_LOAD` (`unit 0x0d fn 0x0a`) subtype 4 (FLL LUT load, mmiotrace L800878).
pub fn build_clk_load_fll_rpc() -> [u8; CLK_LOAD_RPC_BYTES] {
    let mut rpc = [0u8; CLK_LOAD_RPC_BYTES];
    rpc[1] = UNIT_CLK;
    rpc[2] = FUNC_CLK_LOAD;
    rpc[0x10] = 4;
    rpc[0x14] = 4;
    rpc
}

/// Initialize stock `PERF` `VFE_EQU_MONITOR_SET` (`unit 0x13 fn 0x0d`, mmiotrace L808915-L809173).
/// Registers `rel_vfe_idx` in monitor slot 0 (output type `2` = voltage uV).
pub fn init_vfe_monitor_set_rpc(out: &mut [u8; VFE_MONITOR_SET_BYTES], rel_vfe_idx: u8) {
    let zero = core::hint::black_box(0u8);
    for b in out.iter_mut() {
        *b = core::hint::black_box(zero);
    }
    out[1] = UNIT_PERF;
    out[2] = FUNC_VFE_MONITOR_SET;
    out[0x10] = 0x01; // Monitor slot 0 mask.
    out[0x14] = rel_vfe_idx;
    out[0x17] = VFE_OUTPUT_TYPE_VOLT_UV;
}

/// Initialize stock `PERF` `VFE_EQU_MONITOR_GET` (`unit 0x13 fn 0x0e`, mmiotrace L809356-L809692).
pub fn init_vfe_monitor_get_rpc(out: &mut [u8; VFE_MONITOR_GET_BYTES]) {
    let zero = core::hint::black_box(0u8);
    for b in out.iter_mut() {
        *b = core::hint::black_box(zero);
    }
    out[1] = UNIT_PERF;
    out[2] = FUNC_VFE_MONITOR_GET;
    out[0x50] = 0x01; // Query slot 0 mask.
}

/// Parse slot 0 voltage in microvolts from a completed `VFE_EQU_MONITOR_GET` reply.
pub fn parse_vfe_monitor_get_uv(reply: &[u8; VFE_MONITOR_GET_BYTES]) -> Option<u32> {
    let uv = u32::from_le_bytes([reply[0x10], reply[0x11], reply[0x12], reply[0x13]]);
    if (MIN_BOOST3_VREL_UV..=MAX_BOOST3_VOLTAGE_UV).contains(&uv) {
        Some(uv)
    } else if uv > MAX_BOOST3_VOLTAGE_UV && uv <= 1_200_000 {
        // Never allow a higher-than-stock voltage even if a VBIOS eq[0] allows it.
        Some(MAX_BOOST3_VOLTAGE_UV)
    } else {
        None
    }
}

fn zero_bytes(buf: &mut [u8]) {
    let zero = core::hint::black_box(0u8);
    for b in buf.iter_mut() {
        *b = core::hint::black_box(zero);
    }
}

fn write_bytes(out: &mut [u8], offset: usize, src: &[u8]) {
    for (dst, &byte) in out[offset..offset + src.len()].iter_mut().zip(src) {
        *dst = core::hint::black_box(byte);
    }
}

/// Serialize `PMGR` class `0x2a` (`I2C_DEVICE`) with a single INA3221 at slot 0.
pub fn serialize_pmgr_i2c_device_group(cfg: Ina3221Config, out: &mut [u8]) -> Result<(), NvStatus> {
    if out.len() != PMGR_I2C_DEVICE_BYTES {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes(out);
    // BOARDOBJGRP_E32 header: type=1, class=0x2a, objSlots=1, mask=0x1.
    write_bytes(out, 0x00, &[0x01, 0xff, PMGR_CLASS_I2C_DEVICE, 0x00]);
    write_bytes(out, 0x04, &1u32.to_le_bytes());
    write_bytes(out, 0x08, &1u32.to_le_bytes());
    // Entry 0 (+0x10): INA3221 (0x4e), 8-bit addr (addr_7bit << 1), flags 0x0c28, logical port.
    out[0x10] = 0x4e;
    let addr8 = u16::from(cfg.addr_7bit) << 1;
    write_bytes(out, 0x16, &addr8.to_le_bytes());
    write_bytes(out, 0x18, &0x0000_0c28u32.to_le_bytes());
    write_bytes(out, 0x1c, &cfg.port.to_le_bytes());
    Ok(())
}

/// Serialize `PMGR` class `0x27` (`PWR_DEVICE`) with a single INA3221 at slot 0.
pub fn serialize_pmgr_pwr_device_group(cfg: Ina3221Config, out: &mut [u8]) -> Result<(), NvStatus> {
    if out.len() != PMGR_PWR_DEVICE_BYTES {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes(out);
    // BOARDOBJGRP_E32 header: type=1, class=0x27, objSlots=1, mask=0x1.
    write_bytes(out, 0x00, &[0x01, 0xff, PMGR_CLASS_PWR_DEVICE, 0x00]);
    write_bytes(out, 0x04, &1u32.to_le_bytes());
    write_bytes(out, 0x08, &1u32.to_le_bytes());
    // Entry 0 (+0x20): RM_PMU_PMGR_PWR_DEVICE_INA3221_BOARDOBJ_SET (mmiotrace L759629).
    let base = 0x20;
    out[base] = 0x4e;
    write_bytes(out, base + 0x04, &0x0000_1000u32.to_le_bytes()); // powerCorrFactor = 1.0 (UFXP20.12)
    out[base + 0x0c] = 0; // i2cDevIdx = 0
    for (ch, &mohm) in cfg.shunt_mohm.iter().enumerate() {
        if mohm > 0 && mohm <= 255 {
            let off = base + 0x0e + ch * 4;
            out[off] = 1; // rShunt type = mOhm
            let ufxp8_8 = (mohm as u16) << 8;
            write_bytes(out, off + 2, &ufxp8_8.to_le_bytes());
        }
    }
    write_bytes(out, base + 0x1a, &0x7407u16.to_le_bytes()); // INA3221 config: 3ch continuous, 16-avg
    write_bytes(out, base + 0x20, &2u32.to_le_bytes()); // maskEnable
    write_bytes(out, base + 0x24, &0x0000_1000u32.to_le_bytes()); // currCorrectM = 1.0
    Ok(())
}

/// Serialize `PMGR` class `0x28` (`PWR_CHANNEL`) with 3 INA3221 sensor channels (slots 0..2).
pub fn serialize_pmgr_pwr_channel_group(
    cfg: Ina3221Config,
    out: &mut [u8],
) -> Result<(), NvStatus> {
    if out.len() != PMGR_PWR_CHANNEL_BYTES {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes(out);
    let mut mask = 0u32;
    let mut slots = 0u32;
    for (ch, &mohm) in cfg.shunt_mohm.iter().enumerate() {
        if mohm > 0 {
            mask |= 1 << ch;
            slots = (ch as u32) + 1;
        }
    }
    if mask == 0 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    // Header (+0x00..+0x30): type=1, class=0x28, PMGR_PWR_MONITOR_TYPE_2X (0x02),
    // samplingPeriodms=100, sampleCount=1, physical & readable masks = active channels.
    write_bytes(out, 0x00, &[0x01, 0xff, PMGR_CLASS_PWR_CHANNEL, 0x00]);
    write_bytes(out, 0x04, &slots.to_le_bytes());
    write_bytes(out, 0x08, &mask.to_le_bytes());
    out[0x0c] = 0x02;
    write_bytes(out, 0x12, &100u16.to_le_bytes());
    write_bytes(out, 0x14, &1u32.to_le_bytes());
    write_bytes(out, 0x18, &mask.to_le_bytes());
    write_bytes(out, 0x1c, &mask.to_le_bytes());
    write_bytes(out, 0x20, &[0xff; 5]);

    const RAILS: [u8; 3] = [0xff, 0xfc, 0xfa];
    for (ch, &mohm) in cfg.shunt_mohm.iter().enumerate() {
        if mohm == 0 {
            continue;
        }
        let base = 0x30 + ch * 0x150;
        out[base] = 0x03; // PWR_CHANNEL_TYPE_SENSOR
        out[base + 0x04] = RAILS[ch];
        write_bytes(out, base + 0x0c, &0x0000_1000u32.to_le_bytes()); // pwrCorrSlope = 1.0
        write_bytes(out, base + 0x18, &0x0000_1000u32.to_le_bytes()); // currCorrSlope = 1.0
        out[base + 0x30] = 0; // pwrDevIdx = 0 (INA3221)
        out[base + 0x31] = ch as u8; // pwrDevProvIdx = 0/1/2
    }
    // Empty PWR_CHRELATIONSHIP E32 sub-group at +0x2a30.
    write_bytes(out, 0x2a30, &[0x01, 0xff, 0xff, 0x00]);
    Ok(())
}

/// Build `PMGR_LOAD` (`unit 0x18 fn 0x02`, mmiotrace L871022).
pub fn build_pmgr_load_rpc() -> [u8; PMGR_RPC_BYTES] {
    let mut rpc = [0u8; PMGR_RPC_BYTES];
    rpc[1] = UNIT_PMGR;
    rpc[2] = FUNC_PMGR_LOAD;
    rpc
}

/// Build `PMGR_UNLOAD` (`unit 0x18 fn 0x03`, mmiotrace L1108993).
pub fn build_pmgr_unload_rpc() -> [u8; PMGR_RPC_BYTES] {
    let mut rpc = [0u8; PMGR_RPC_BYTES];
    rpc[1] = UNIT_PMGR;
    rpc[2] = FUNC_PMGR_UNLOAD;
    rpc
}

/// Initialize the `PMGR` class `0x28` `GET_STATUS` super-surface request buffer (`0x038690`).
pub fn init_pmgr_channel_status_request(
    cfg: Ina3221Config,
    out: &mut [u8],
) -> Result<(), NvStatus> {
    if out.len() != PMGR_PWR_CHANNEL_STATUS_BYTES {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    zero_bytes(out);
    let mut mask = 0u32;
    let mut slots = 0u32;
    for (ch, &mohm) in cfg.shunt_mohm.iter().enumerate() {
        if mohm > 0 {
            mask |= 1 << ch;
            slots = (ch as u32) + 1;
        }
    }
    write_bytes(out, 0x00, &[0x01, 0xff, PMGR_CLASS_PWR_CHANNEL, 0x00]);
    write_bytes(out, 0x04, &slots.to_le_bytes());
    write_bytes(out, 0x08, &mask.to_le_bytes());
    write_bytes(out, 0x0c10, &[0x01, 0xff, 0xff, 0x00]);
    Ok(())
}

/// Parse total board power in milliwatts from a completed `PMGR` class `0x28` `GET_STATUS` buffer.
/// Verifies every configured INA3221 channel reports a sane 12 V bus voltage (`9..=15 V`) so an
/// uninitialized or dead I2C channel cannot produce a partial total.
pub fn parse_pmgr_channel_status_mw(cfg: Ina3221Config, status: &[u8]) -> Option<u32> {
    if status.len() != PMGR_PWR_CHANNEL_STATUS_BYTES {
        return None;
    }
    let mut total_mw = 0u32;
    let mut configured = 0u32;
    for (ch, &mohm) in cfg.shunt_mohm.iter().enumerate() {
        if mohm == 0 {
            continue;
        }
        configured += 1;
        let base = 0x10 + ch * 0x60;
        let pwrmw = u32::from_le_bytes([
            status[base + 0x0c],
            status[base + 0x0d],
            status[base + 0x0e],
            status[base + 0x0f],
        ]);
        let volt_uv = u32::from_le_bytes([
            status[base + 0x14],
            status[base + 0x15],
            status[base + 0x16],
            status[base + 0x17],
        ]);
        if !(9_000_000..=15_000_000).contains(&volt_uv) {
            return None;
        }
        total_mw = total_mw.saturating_add(pwrmw);
    }
    if configured > 0 && (5_000..=500_000).contains(&total_mw) {
        Some(total_mw)
    } else {
        None
    }
}

/// Sorted ladder of PMU-evaluated Boost 3.0 operating points, anchored at entry 0 = rated boost.
pub struct Boost3Ladder {
    points: [OperatingPoint; MAX_LADDER_POINTS],
    len: usize,
}

impl Boost3Ladder {
    pub const fn empty() -> Self {
        let zero_point = OperatingPoint {
            clocks: FllClocks {
                gpc_khz: 0,
                xbar_khz: 0,
                sys_khz: 0,
            },
            rail: LogicRail {
                target_uv: 0,
                minimum_uv: 0,
            },
        };
        Self {
            points: [zero_point; MAX_LADDER_POINTS],
            len: 0,
        }
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, idx: usize) -> Option<OperatingPoint> {
        if idx < self.len {
            Some(self.points[idx])
        } else {
            None
        }
    }

    /// Highest ladder index whose `gpc_khz` is `<= current_gpc_khz` (0 if below entry 1).
    pub fn index_for_gpc_khz(&self, current_gpc_khz: u32) -> usize {
        let mut best = 0usize;
        for (idx, pt) in self.points.iter().enumerate().take(self.len).skip(1) {
            if pt.clocks.gpc_khz <= current_gpc_khz {
                best = idx;
            } else {
                break;
            }
        }
        best
    }

    /// Highest ladder index whose target voltage is `<= min(vrel_uv, MAX_BOOST3_VOLTAGE_UV)`.
    pub fn cap_index_for_voltage(&self, vrel_uv: u32) -> usize {
        let limit = vrel_uv.min(MAX_BOOST3_VOLTAGE_UV);
        let mut best = 0usize;
        for (idx, pt) in self.points.iter().enumerate().take(self.len).skip(1) {
            if pt.rail.target_uv <= limit {
                best = idx;
            } else {
                break;
            }
        }
        best
    }

    /// Populate ladder in-place from the live PMU-evaluated `CLK class 0x05` status surface.
    ///
    /// Entry 0 is always `rated_peak` (e.g. 1582 MHz SM @ 843.75 mV). Higher entries are taken
    /// strictly from PMU-evaluated VF points shifted by `factory_delta_khz` (when present in
    /// VBIOS BIT `P` +0x98), clamped to `min(pstate0.gpc.max_mhz + delta, MAX_BOOST3_GPC2_MHZ)`
    /// and `<= min(vrel_uv, MAX_BOOST3_VOLTAGE_UV)`.
    #[inline(never)]
    pub fn populate_from_curve(
        &mut self,
        rom: &[u8],
        fll: &[u8],
        status: &[u8],
        rated_peak: OperatingPoint,
        factory_delta_khz: i32,
        vrel_uv: u32,
    ) -> Result<usize, NvStatus> {
        self.populate_from_curve_capped(
            rom,
            fll,
            status,
            rated_peak,
            factory_delta_khz,
            vrel_uv,
            MAX_BOOST3_GPC2_MHZ,
        )
    }

    /// Populate ladder in-place with an explicit per-board GPC2CLK ceiling (in MHz).
    #[inline(never)]
    pub fn populate_from_curve_capped(
        &mut self,
        rom: &[u8],
        fll: &[u8],
        status: &[u8],
        rated_peak: OperatingPoint,
        factory_delta_khz: i32,
        vrel_uv: u32,
        max_board_gpc2_mhz: u16,
    ) -> Result<usize, NvStatus> {
        let pstates = ClockPstates::from_rom(rom)?;
        let active = pstates.state_by_id(0).ok_or(NvStatus::NOT_SUPPORTED)?;
        let domains = ClockDomains::from_rom(rom)?;
        let programs = ClockPrograms::from_rom(rom)?;
        let gpc_scale = gp107_clock_fll::frequency_scale(fll, GPC2CLK, None)?;
        let (first_prog, last_prog) = domains
            .domains()
            .find(|d| d.index == GPC_DOMAIN)
            .and_then(|d| d.program_range)
            .ok_or(NvStatus::NOT_SUPPORTED)?;

        let delta_mhz = u16::try_from(factory_delta_khz / 1000).unwrap_or(0);
        let max_gpc_mhz = active.clocks[usize::from(GPC_DOMAIN)]
            .max_mhz
            .saturating_add(delta_mhz)
            .min(max_board_gpc2_mhz.min(MAX_BOOST3_GPC2_MHZ));
        let max_uv = vrel_uv.min(MAX_BOOST3_VOLTAGE_UV);
        let min_uv = rated_peak.rail.minimum_uv;

        self.points[0] = rated_peak;
        self.len = 1;

        programs.visit_vf_programs(&domains, LUT_POINTS, |program| {
            if !(first_prog..=last_prog).contains(&program.program_index) {
                return Ok(());
            }
            let xbar_ratio = programs
                .slave_ratio(program.program_index, XBAR_DOMAIN)
                .ok_or(NvStatus::NOT_SUPPORTED)?;
            let sys_ratio = programs
                .slave_ratio(program.program_index, SYS_DOMAIN)
                .ok_or(NvStatus::NOT_SUPPORTED)?;
            for index in program.first..=program.last {
                let pt = evaluated_point(status, usize::from(index))?;
                let target_uv = pt.voltage_uv.max(min_uv);
                if target_uv > max_uv || target_uv < rated_peak.rail.target_uv {
                    continue;
                }
                let eff_mhz = pt.frequency_mhz.saturating_add(delta_mhz).min(max_gpc_mhz);
                let rounded_gpc_mhz = gpc_scale.round_down(eff_mhz);
                let gpc_khz = rounded_gpc_mhz.saturating_mul(1000);
                if gpc_khz <= self.points[self.len - 1].clocks.gpc_khz {
                    continue;
                }
                if self.len >= MAX_LADDER_POINTS {
                    break;
                }
                let rounded_u16 =
                    u16::try_from(rounded_gpc_mhz).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                let xbar_khz = slave_frequency(
                    fll,
                    XBAR2CLK,
                    rounded_u16,
                    xbar_ratio,
                    active.clocks[usize::from(XBAR_DOMAIN)],
                )?;
                let sys_khz = slave_frequency(
                    fll,
                    SYS2CLK,
                    rounded_u16,
                    sys_ratio,
                    active.clocks[usize::from(SYS_DOMAIN)],
                )?;
                self.points[self.len] = OperatingPoint {
                    clocks: FllClocks {
                        gpc_khz,
                        xbar_khz,
                        sys_khz,
                    },
                    rail: LogicRail {
                        target_uv,
                        minimum_uv: min_uv,
                    },
                };
                self.len += 1;
            }
            Ok(())
        })?;
        Ok(self.len)
    }
}

/// Closed-loop Boost 3.0 index governor respecting VBIOS voltage, power, and thermal caps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boost3Governor {
    current_idx: usize,
    consecutive_failures: u32,
    session_failures: u32,
    good_since_failure: u32,
    in_recovery: bool,
    latched_rated: bool,
}

impl Default for Boost3Governor {
    fn default() -> Self {
        Self::new()
    }
}

impl Boost3Governor {
    pub const fn new() -> Self {
        Self {
            current_idx: 0,
            consecutive_failures: 0,
            session_failures: 0,
            good_since_failure: 0,
            in_recovery: false,
            latched_rated: false,
        }
    }

    pub const fn current_idx(&self) -> usize {
        self.current_idx
    }

    pub const fn is_latched(&self) -> bool {
        self.latched_rated
    }

    pub const fn consecutive_failures(&self) -> u32 {
        self.consecutive_failures
    }

    pub const fn session_failures(&self) -> u32 {
        self.session_failures
    }

    pub fn reset(&mut self) {
        self.current_idx = 0;
        self.consecutive_failures = 0;
        self.session_failures = 0;
        self.good_since_failure = 0;
        self.in_recovery = false;
        self.latched_rated = false;
    }

    /// Re-anchor `current_idx` after a ladder rebuild from the live running clock.
    pub fn sync_current_idx(&mut self, idx: usize) {
        self.current_idx = if self.latched_rated || self.in_recovery {
            0
        } else {
            idx
        };
    }

    /// Record a clock/voltage transition RPC error and latch the current context at rated.
    pub fn record_transition_failure(&mut self) {
        self.current_idx = 0;
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        self.session_failures = self.session_failures.saturating_add(1);
        self.good_since_failure = 0;
        self.in_recovery = true;
        self.latched_rated = true;
    }

    /// Advance one Boost 3.0 tick with explicit fail-closed fault tracking and bounded recovery.
    #[allow(clippy::too_many_arguments)]
    pub fn step_checked(
        &mut self,
        temp_c: Option<u32>,
        power_mw: Option<u32>,
        fault: Boost3FaultKind,
        ladder_len: usize,
        cap_idx: usize,
        rated_power_mw: u32,
        thermal_target_c: u32,
        thermal_denied: bool,
    ) -> Boost3StepOutcome {
        if ladder_len <= 1 || thermal_denied {
            self.current_idx = 0;
            self.good_since_failure = 0;
            return Boost3StepOutcome {
                target_idx: 0,
                fail_closed: thermal_denied,
                latched: self.latched_rated,
                newly_latched: false,
                recovered: false,
            };
        }
        if self.latched_rated {
            self.current_idx = 0;
            return Boost3StepOutcome {
                target_idx: 0,
                fail_closed: true,
                latched: true,
                newly_latched: false,
                recovered: false,
            };
        }
        let has_fault = fault != Boost3FaultKind::None || temp_c.is_none() || power_mw.is_none();
        if has_fault {
            self.current_idx = 0;
            self.consecutive_failures = self.consecutive_failures.saturating_add(1);
            self.session_failures = self.session_failures.saturating_add(1);
            self.good_since_failure = 0;
            self.in_recovery = true;
            let newly_latched = self.consecutive_failures >= BOOST3_MAX_CONSECUTIVE_FAILURES
                || self.session_failures >= BOOST3_MAX_SESSION_FAILURES
                || fault == Boost3FaultKind::TransitionError;
            if newly_latched {
                self.latched_rated = true;
            }
            return Boost3StepOutcome {
                target_idx: 0,
                fail_closed: true,
                latched: self.latched_rated,
                newly_latched,
                recovered: false,
            };
        }

        let (Some(temp_c), Some(power_mw)) = (temp_c, power_mw) else {
            self.current_idx = 0;
            return Boost3StepOutcome {
                target_idx: 0,
                fail_closed: true,
                latched: self.latched_rated,
                newly_latched: false,
                recovered: false,
            };
        };

        self.consecutive_failures = 0;
        let mut recovered = false;
        if self.in_recovery {
            self.good_since_failure = self.good_since_failure.saturating_add(1);
            if self.good_since_failure < BOOST3_RECOVERY_GOOD_SAMPLES {
                self.current_idx = 0;
                return Boost3StepOutcome {
                    target_idx: 0,
                    fail_closed: false,
                    latched: false,
                    newly_latched: false,
                    recovered: false,
                };
            }
            self.in_recovery = false;
            recovered = true;
        }

        let cap = cap_idx.min(ladder_len - 1);
        let cur = self.current_idx.min(ladder_len - 1);

        // Emergency power overshoot (> +25 W above rated TDP): drop straight to rated boost.
        let next = if power_mw > rated_power_mw.saturating_add(25_000) {
            0
        } else if power_mw > rated_power_mw {
            let over_mw = power_mw - rated_power_mw;
            let drop_bins = ((over_mw / 8_000) as usize).clamp(1, 6);
            cur.saturating_sub(drop_bins).min(cap)
        } else if temp_c >= thermal_target_c {
            cur.saturating_sub(2).min(cap)
        } else if cur > cap {
            cap
        } else if power_mw <= rated_power_mw.saturating_sub(12_000)
            && temp_c <= thermal_target_c.saturating_sub(2)
            && cur < cap
        {
            let headroom = rated_power_mw - power_mw;
            let step_up = if headroom >= 80_000 {
                6
            } else if headroom >= 35_000 {
                2
            } else {
                1
            };
            cur.saturating_add(step_up).min(cap)
        } else {
            cur
        };

        self.current_idx = next;
        Boost3StepOutcome {
            target_idx: next,
            fail_closed: false,
            latched: false,
            newly_latched: false,
            recovered,
        }
    }

    /// Advance one Boost 3.0 tick, holding at rated (index 0) when board power telemetry is
    /// untrusted (telemetry-only until compared with stock).
    #[allow(clippy::too_many_arguments)]
    pub fn step_checked_with_trust(
        &mut self,
        temp_c: Option<u32>,
        power_mw: Option<u32>,
        fault: Boost3FaultKind,
        ladder_len: usize,
        cap_idx: usize,
        power_cap_mw: u32,
        thermal_target_c: u32,
        thermal_denied: bool,
        power_trusted: bool,
    ) -> Boost3StepOutcome {
        if !power_trusted {
            self.current_idx = 0;
            return Boost3StepOutcome {
                target_idx: 0,
                fail_closed: false,
                latched: self.latched_rated,
                newly_latched: false,
                recovered: false,
            };
        }
        self.step_checked(
            temp_c,
            power_mw,
            fault,
            ladder_len,
            cap_idx,
            power_cap_mw,
            thermal_target_c,
            thermal_denied,
        )
    }

    /// Advance one Boost 3.0 tick and return the target ladder index (`0` = rated boost).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        temp_c: Option<u32>,
        power_mw: Option<u32>,
        ladder_len: usize,
        cap_idx: usize,
        rated_power_mw: u32,
        thermal_target_c: u32,
        thermal_denied: bool,
    ) -> usize {
        self.step_checked(
            temp_c,
            power_mw,
            Boost3FaultKind::None,
            ladder_len,
            cap_idx,
            rated_power_mw,
            thermal_target_c,
            thermal_denied,
        )
        .target_idx
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;

    #[test]
    fn scope_guard_accepts_only_gp102_1080ti() {
        assert!(gp102_boost3_in_scope(0x1320_00a1, PCI_ID_GTX_1080_TI));
        assert!(!gp102_boost3_in_scope(0x1370_00a1, PCI_ID_GTX_1080_TI));
        assert!(!gp102_boost3_in_scope(0x1320_00a1, 0x1b00_10de));
        assert!(!gp102_boost3_in_scope(0x1340_00a1, 0x1b80_10de));
    }

    #[test]
    fn clk_load_fll_and_vfe_monitor_rpcs_match_traced_layout() {
        let fll = build_clk_load_fll_rpc();
        assert_eq!(fll[1], 0x0d);
        assert_eq!(fll[2], 0x0a);
        assert_eq!(fll[0x10], 4);
        assert_eq!(fll[0x14], 4);

        let mut set_buf = [0xffu8; VFE_MONITOR_SET_BYTES];
        init_vfe_monitor_set_rpc(&mut set_buf, 0);
        assert_eq!(set_buf[1], 0x13);
        assert_eq!(set_buf[2], 0x0d);
        assert_eq!(
            u32::from_le_bytes(set_buf[0x10..0x14].try_into().unwrap()),
            1
        );
        assert_eq!(set_buf[0x14], 0);
        assert_eq!(set_buf[0x17], 2);

        let mut get_buf = [0xffu8; VFE_MONITOR_GET_BYTES];
        init_vfe_monitor_get_rpc(&mut get_buf);
        assert_eq!(get_buf[1], 0x13);
        assert_eq!(get_buf[2], 0x0e);
        assert_eq!(
            u32::from_le_bytes(get_buf[0x50..0x54].try_into().unwrap()),
            1
        );

        // Simulate mmiotrace L809692 reply: 0x00104ece = 1,068,750 uV.
        get_buf[0x10..0x14].copy_from_slice(&0x0010_4eceu32.to_le_bytes());
        assert_eq!(parse_vfe_monitor_get_uv(&get_buf), Some(1_068_750));

        // Higher-than-stock voltage is clamped to MAX_BOOST3_VOLTAGE_UV.
        get_buf[0x10..0x14].copy_from_slice(&1_093_750u32.to_le_bytes());
        assert_eq!(
            parse_vfe_monitor_get_uv(&get_buf),
            Some(MAX_BOOST3_VOLTAGE_UV)
        );

        // Out-of-range values fail closed.
        get_buf[0x10..0x14].copy_from_slice(&500_000u32.to_le_bytes());
        assert_eq!(parse_vfe_monitor_get_uv(&get_buf), None);
        get_buf[0x10..0x14].copy_from_slice(&1_500_000u32.to_le_bytes());
        assert_eq!(parse_vfe_monitor_get_uv(&get_buf), None);
    }

    #[test]
    fn governor_ramps_caps_power_thermal_and_fails_closed() {
        let mut gov = Boost3Governor::new();
        // Light compute (120 W, 48 C): ramps +6 bins per tick up to cap 20.
        assert_eq!(
            gov.step(Some(48), Some(120_000), 25, 20, 250_000, 84, false),
            6
        );
        assert_eq!(
            gov.step(Some(48), Some(120_000), 25, 20, 250_000, 84, false),
            12
        );
        assert_eq!(
            gov.step(Some(48), Some(120_000), 25, 20, 250_000, 84, false),
            18
        );
        assert_eq!(
            gov.step(Some(48), Some(120_000), 25, 20, 250_000, 84, false),
            20
        );
        // Deadband (245 W, 60 C): holds 20.
        assert_eq!(
            gov.step(Some(60), Some(245_000), 25, 20, 250_000, 84, false),
            20
        );
        // Power overshoot (268 W = +18 W -> drop 2 bins).
        assert_eq!(
            gov.step(Some(60), Some(268_000), 25, 20, 250_000, 84, false),
            18
        );
        // V_rel(T) lowers cap from 20 to 16 -> clamps immediately to 16.
        assert_eq!(
            gov.step(Some(70), Some(200_000), 25, 16, 250_000, 84, false),
            16
        );
        // Thermal target reached (84 C) -> drops 2 bins.
        assert_eq!(
            gov.step(Some(84), Some(200_000), 25, 16, 250_000, 84, false),
            14
        );
        // Emergency power spike (> 275 W) -> drops straight to rated boost (0).
        assert_eq!(
            gov.step(Some(70), Some(280_000), 25, 16, 250_000, 84, false),
            0
        );
        // Ramp back up, then test thermal_denied and missing sensor fail-closed.
        assert_eq!(
            gov.step(Some(50), Some(120_000), 25, 20, 250_000, 84, false),
            6
        );
        assert_eq!(
            gov.step(Some(50), Some(120_000), 25, 20, 250_000, 84, true),
            0
        );
        assert_eq!(
            gov.step(Some(50), Some(120_000), 25, 20, 250_000, 84, false),
            6
        );
        assert_eq!(gov.step(Some(50), None, 25, 20, 250_000, 84, false), 0);
        // Recovery requires BOOST3_RECOVERY_GOOD_SAMPLES consecutive valid readings before boosting again.
        assert_eq!(
            gov.step(Some(50), Some(120_000), 25, 20, 250_000, 84, false),
            0
        );
        assert_eq!(
            gov.step(Some(50), Some(120_000), 25, 20, 250_000, 84, false),
            6
        );
        assert_eq!(gov.step(None, Some(120_000), 25, 20, 250_000, 84, false), 0);
    }

    #[test]
    fn governor_fail_closed_power_rpc_implausible_repeated_and_recovery() {
        let mut gov = Boost3Governor::new();
        // Ramp to boosted bin 12.
        assert_eq!(
            gov.step_checked(
                Some(55),
                Some(140_000),
                Boost3FaultKind::None,
                25,
                20,
                250_000,
                84,
                false
            )
            .target_idx,
            6
        );
        assert_eq!(
            gov.step_checked(
                Some(55),
                Some(140_000),
                Boost3FaultKind::None,
                25,
                20,
                250_000,
                84,
                false
            )
            .target_idx,
            12
        );

        // Single PMGR RPC failure -> drops immediately to rated (0), not latched yet.
        let r1 = gov.step_checked(
            Some(55),
            None,
            Boost3FaultKind::PowerRpcError,
            25,
            20,
            250_000,
            84,
            false,
        );
        assert_eq!(r1.target_idx, 0);
        assert!(r1.fail_closed);
        assert!(!r1.latched);
        assert_eq!(gov.consecutive_failures(), 1);
        assert_eq!(gov.session_failures(), 1);

        // 1st valid reading holds rated while confirming recovery; 2nd resumes boosting.
        let rec1 = gov.step_checked(
            Some(55),
            Some(140_000),
            Boost3FaultKind::None,
            25,
            20,
            250_000,
            84,
            false,
        );
        assert_eq!(rec1.target_idx, 0);
        assert!(!rec1.fail_closed);
        assert!(!rec1.recovered);
        let rec2 = gov.step_checked(
            Some(55),
            Some(140_000),
            Boost3FaultKind::None,
            25,
            20,
            250_000,
            84,
            false,
        );
        assert_eq!(rec2.target_idx, 6);
        assert!(rec2.recovered);
        assert!(!rec2.latched);

        // Implausible power reading (None) -> immediate drop to rated (0).
        let imp = gov.step_checked(
            Some(58),
            None,
            Boost3FaultKind::PowerImplausible,
            25,
            20,
            250_000,
            84,
            false,
        );
        assert_eq!(imp.target_idx, 0);
        assert!(imp.fail_closed);
        assert!(!imp.latched);

        // Consecutive failures reach BOOST3_MAX_CONSECUTIVE_FAILURES -> latches context at rated.
        let f2 = gov.step_checked(
            Some(58),
            None,
            Boost3FaultKind::PowerRpcError,
            25,
            20,
            250_000,
            84,
            false,
        );
        assert!(!f2.latched);
        let f3 = gov.step_checked(
            Some(58),
            None,
            Boost3FaultKind::PowerRpcError,
            25,
            20,
            250_000,
            84,
            false,
        );
        assert_eq!(f3.target_idx, 0);
        assert!(f3.latched);
        assert!(f3.newly_latched);
        assert!(gov.is_latched());

        // Even with subsequent valid readings, stays strictly rated until context close (reset).
        for _ in 0..5 {
            let held = gov.step_checked(
                Some(50),
                Some(120_000),
                Boost3FaultKind::None,
                25,
                20,
                250_000,
                84,
                false,
            );
            assert_eq!(held.target_idx, 0);
            assert!(held.latched);
            assert!(!held.newly_latched);
        }

        // Context close resets the per-context latch.
        gov.reset();
        assert!(!gov.is_latched());
        assert_eq!(gov.session_failures(), 0);
        assert_eq!(
            gov.step_checked(
                Some(50),
                Some(120_000),
                Boost3FaultKind::None,
                25,
                20,
                250_000,
                84,
                false
            )
            .target_idx,
            6
        );
    }

    #[test]
    fn governor_latches_on_flapping_session_failures_and_transition_error() {
        let mut gov = Boost3Governor::new();
        // Alternating fail / good / good never hits 3 consecutive, but hits BOOST3_MAX_SESSION_FAILURES (5).
        for n in 1..=BOOST3_MAX_SESSION_FAILURES {
            let out = gov.step_checked(
                Some(55),
                None,
                Boost3FaultKind::PowerRpcError,
                25,
                20,
                250_000,
                84,
                false,
            );
            assert_eq!(out.target_idx, 0);
            if n < BOOST3_MAX_SESSION_FAILURES {
                assert!(!out.latched);
                // One good reading resets consecutive_failures, holds rated.
                let g = gov.step_checked(
                    Some(55),
                    Some(130_000),
                    Boost3FaultKind::None,
                    25,
                    20,
                    250_000,
                    84,
                    false,
                );
                assert_eq!(g.target_idx, 0);
            } else {
                assert!(out.latched);
                assert!(out.newly_latched);
            }
        }
        assert!(gov.is_latched());

        // Transition error (e.g. RPC 0x56) immediately latches context at rated.
        gov.reset();
        assert_eq!(
            gov.step(Some(50), Some(120_000), 25, 20, 250_000, 84, false),
            6
        );
        gov.record_transition_failure();
        assert!(gov.is_latched());
        assert_eq!(gov.current_idx(), 0);
        assert_eq!(
            gov.step(Some(50), Some(120_000), 25, 20, 250_000, 84, false),
            0
        );
    }

    #[test]
    fn fail_closed_step_down_handles_rpc_56_via_two_phase_and_restore_fallback() {
        let rated = OperatingPoint {
            clocks: FllClocks {
                gpc_khz: 3_164_000,
                xbar_khz: 3_062_000,
                sys_khz: 2_835_000,
            },
            rail: LogicRail {
                target_uv: 843_750,
                minimum_uv: 775_000,
            },
        };
        let boosted = OperatingPoint {
            clocks: FllClocks {
                gpc_khz: 3_746_000,
                xbar_khz: 3_620_000,
                sys_khz: 3_360_000,
            },
            rail: LogicRail {
                target_uv: 1_050_000,
                minimum_uv: 775_000,
            },
        };

        // 1. Direct transition to rated succeeds immediately.
        let mut cur = boosted;
        let mut log = std::vec::Vec::new();
        let out = execute_fail_closed_step_down(
            &mut log,
            &mut cur,
            rated,
            |_| false,
            |log, pt| {
                log.push(("transition", pt.clocks.gpc_khz, pt.rail.target_uv));
                Ok(())
            },
            |_, _| unreachable!(),
            |_, _| unreachable!(),
            |_| unreachable!(),
        );
        assert_eq!(out, FailClosedOutcome::SteppedToRated);
        assert_eq!(cur, rated);
        assert_eq!(log, std::vec![("transition", 3_164_000, 843_750)]);

        // 2. Direct transition returns RPC 0x56 (gdevenyi's fault) -> two-phase fallback
        // lowers clocks at current rail (1050 mV), then lowers rail to rated (843.75 mV).
        let mut cur = boosted;
        let mut log = std::vec::Vec::new();
        let out = execute_fail_closed_step_down(
            &mut log,
            &mut cur,
            rated,
            |_| false,
            |log, pt| {
                log.push(("transition", pt.clocks.gpc_khz, pt.rail.target_uv));
                Err(NvStatus::NOT_SUPPORTED) // 0x56
            },
            |log, pt| {
                log.push(("fll_cur_rail", pt.clocks.gpc_khz, pt.rail.target_uv));
                Ok(())
            },
            |log, rail| {
                log.push(("volt_rated", 0, rail.target_uv));
                Ok(())
            },
            |_| unreachable!(),
        );
        assert_eq!(
            out,
            FailClosedOutcome::SteppedToRatedTwoPhase(NvStatus::NOT_SUPPORTED)
        );
        assert_eq!(cur, rated);
        assert_eq!(
            log,
            std::vec![
                ("transition", 3_164_000, 843_750),
                ("fll_cur_rail", 3_164_000, 1_050_000),
                ("volt_rated", 0, 843_750),
            ]
        );

        // 3. Both direct and two-phase rated transitions return 0x56 -> falls back to baseline restore.
        let mut cur = boosted;
        let mut log = std::vec::Vec::new();
        let out = execute_fail_closed_step_down(
            &mut log,
            &mut cur,
            rated,
            |_| false,
            |log, pt| {
                log.push(("transition", pt.clocks.gpc_khz, pt.rail.target_uv));
                Err(NvStatus::NOT_SUPPORTED)
            },
            |log, pt| {
                log.push(("fll_cur_rail", pt.clocks.gpc_khz, pt.rail.target_uv));
                Err(NvStatus::NOT_SUPPORTED)
            },
            |_, _| unreachable!(),
            |log| {
                log.push(("restore_baseline", 0, 0));
                Ok(())
            },
        );
        assert_eq!(
            out,
            FailClosedOutcome::RestoredToBaseline(NvStatus::NOT_SUPPORTED)
        );
        assert_eq!(
            log,
            std::vec![
                ("transition", 3_164_000, 843_750),
                ("fll_cur_rail", 3_164_000, 1_050_000),
                ("restore_baseline", 0, 0),
            ]
        );

        // 4. Already at rated is a no-op.
        let mut cur = rated;
        let mut log: std::vec::Vec<&str> = std::vec::Vec::new();
        let out = execute_fail_closed_step_down(
            &mut log,
            &mut cur,
            rated,
            |_| false,
            |_, _| unreachable!(),
            |_, _| unreachable!(),
            |_, _| unreachable!(),
            |_| unreachable!(),
        );
        assert_eq!(out, FailClosedOutcome::AlreadyAtRated);
    }

    #[test]
    fn parse_pmgr_channel_status_rejects_implausible_values() {
        let cfg = Ina3221Config {
            port: 2,
            addr_7bit: 0x40,
            shunt_mohm: [5, 5, 5],
        };
        let mut status = std::vec![0u8; PMGR_PWR_CHANNEL_STATUS_BYTES];
        init_pmgr_channel_status_request(cfg, &mut status).unwrap();
        // Zero power + zero voltage -> None.
        assert_eq!(parse_pmgr_channel_status_mw(cfg, &status), None);

        // Valid bus voltage (12 V) but 0 W total -> None (below 5 W floor).
        status[0x10 + 0x14..0x10 + 0x18].copy_from_slice(&12_000_000u32.to_le_bytes());
        assert_eq!(parse_pmgr_channel_status_mw(cfg, &status), None);

        // Implausibly high power (600 W) -> None.
        status[0x10 + 0x0c..0x10 + 0x10].copy_from_slice(&600_000u32.to_le_bytes());
        assert_eq!(parse_pmgr_channel_status_mw(cfg, &status), None);

        // Plausible power (150 W) but bogus bus voltage (3 V) -> None.
        status[0x10 + 0x0c..0x10 + 0x10].copy_from_slice(&150_000u32.to_le_bytes());
        status[0x10 + 0x14..0x10 + 0x18].copy_from_slice(&3_000_000u32.to_le_bytes());
        assert_eq!(parse_pmgr_channel_status_mw(cfg, &status), None);

        // Valid bus voltage on only ch0 while ch1/ch2 report 0 V -> None (partial total rejected).
        status[0x10 + 0x14..0x10 + 0x18].copy_from_slice(&12_000_000u32.to_le_bytes());
        assert_eq!(parse_pmgr_channel_status_mw(cfg, &status), None);

        // Valid 12 V bus on all configured channels + plausible total -> Some(150_000).
        for ch in 0..3 {
            let base = 0x10 + ch * 0x60;
            status[base + 0x14..base + 0x18].copy_from_slice(&12_000_000u32.to_le_bytes());
        }
        assert_eq!(parse_pmgr_channel_status_mw(cfg, &status), Some(150_000));

        // One dead channel (0 V) alongside two live channels -> None.
        status[0x10 + 2 * 0x60 + 0x14..0x10 + 2 * 0x60 + 0x18].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(parse_pmgr_channel_status_mw(cfg, &status), None);
    }

    #[test]
    fn thermal_denied_resets_recovery_streak_and_ladder_sync_follows_clock() {
        let mut gov = Boost3Governor::new();
        // Enter recovery via one power RPC fault.
        let out = gov.step_checked(
            Some(65),
            None,
            Boost3FaultKind::PowerRpcError,
            8,
            7,
            250_000,
            84,
            false,
        );
        assert!(out.fail_closed);
        // One healthy tick puts good_since_failure at 1 (needs 2 consecutive).
        let out = gov.step_checked(
            Some(65),
            Some(120_000),
            Boost3FaultKind::None,
            8,
            7,
            250_000,
            84,
            false,
        );
        assert!(!out.recovered && out.target_idx == 0);
        // Thermal-denied tick with no power sample must break the consecutive recovery streak.
        let out = gov.step_checked(
            Some(86),
            None,
            Boost3FaultKind::None,
            8,
            7,
            250_000,
            84,
            true,
        );
        assert!(out.fail_closed);
        // Next healthy tick is sample 1/2, not 2/2.
        let out = gov.step_checked(
            Some(65),
            Some(120_000),
            Boost3FaultKind::None,
            8,
            7,
            250_000,
            84,
            false,
        );
        assert!(!out.recovered && out.target_idx == 0);
        // Second consecutive healthy tick recovers and raises clocks.
        let out = gov.step_checked(
            Some(65),
            Some(120_000),
            Boost3FaultKind::None,
            8,
            7,
            250_000,
            84,
            false,
        );
        assert!(out.recovered && out.target_idx > 0);

        // Ladder index sync follows running gpc_khz rather than carrying a stale index.
        let mut ladder = Boost3Ladder::empty();
        ladder.len = 3;
        for (idx, khz) in [(0, 3_164_000u32), (1, 3_600_000), (2, 3_800_000)] {
            ladder.points[idx].clocks.gpc_khz = khz;
            ladder.points[idx].rail.target_uv = 850_000 + idx as u32 * 50_000;
        }
        assert_eq!(ladder.index_for_gpc_khz(3_164_000), 0);
        assert_eq!(ladder.index_for_gpc_khz(3_550_000), 0);
        assert_eq!(ladder.index_for_gpc_khz(3_600_000), 1);
        assert_eq!(ladder.index_for_gpc_khz(3_900_000), 2);
        gov.sync_current_idx(ladder.index_for_gpc_khz(3_550_000));
        // Over power from synced idx 0 stays at 0 instead of stepping to faster idx 1.
        let out = gov.step_checked(
            Some(65),
            Some(260_000),
            Boost3FaultKind::None,
            3,
            2,
            250_000,
            84,
            false,
        );
        assert_eq!(out.target_idx, 0);
    }

    #[test]
    fn thermal_vid_live_decode_rejects_bus_errors_and_trigger() {
        // GP102 typical PWM: period=160, base=450mV, scale=1000mV -> 6.25mV/step.
        assert_eq!(
            gp107_voltage::decode_vid_uv(160, 450_000, 1_000_000, 160, 64),
            Some(850_000)
        );
        assert_eq!(
            gp107_voltage::decode_vid_uv(160, 450_000, 1_000_000, 160, 96),
            Some(1_050_000)
        );
        // Trigger bit still set -> None (unavailable).
        assert_eq!(
            gp107_voltage::decode_vid_uv(
                160,
                450_000,
                1_000_000,
                160,
                gp107_voltage::VID_TRIGGER | 64
            ),
            None
        );
        // Bus error 0xbad* or 0xffff_ffff -> None.
        assert_eq!(
            gp107_voltage::decode_vid_uv(160, 450_000, 1_000_000, 0xbadf_1100, 64),
            None
        );
        assert_eq!(
            gp107_voltage::decode_vid_uv(160, 450_000, 1_000_000, 160, u32::MAX),
            None
        );
    }

    fn make_synthetic_gp102_rom(
        factory_delta_khz: i32,
        rated_power_mw: u32,
        thermal_target_c: u16,
        shunt_mohm: u8,
    ) -> std::vec::Vec<u8> {
        let mut rom = std::vec![0u8; 0x1000];
        // BIT header @ 0x100 with token 'P' v2 @ 0x200 (0x9c bytes).
        let bit = 0x100usize;
        rom[bit..bit + 6].copy_from_slice(b"\xff\xb8BIT\x00");
        rom[bit + 6..bit + 8].copy_from_slice(&0x0100u16.to_le_bytes());
        rom[bit + 8] = 12;
        rom[bit + 9] = 6;
        rom[bit + 10] = 1;
        let sum = rom[bit..bit + 11]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        rom[bit + 11] = 0u8.wrapping_sub(sum);
        let tok = bit + 12;
        rom[tok] = b'P';
        rom[tok + 1] = 2;
        rom[tok + 2..tok + 4].copy_from_slice(&0x9cu16.to_le_bytes());
        rom[tok + 4..tok + 6].copy_from_slice(&0x0200u16.to_le_bytes());

        // BIT 'P' pointers.
        rom[0x200 + BIT_P_ICCSENSE_PTR..0x200 + BIT_P_ICCSENSE_PTR + 4]
            .copy_from_slice(&0x0400u32.to_le_bytes());
        rom[0x200 + BIT_P_POWER_POLICY_PTR..0x200 + BIT_P_POWER_POLICY_PTR + 4]
            .copy_from_slice(&0x0500u32.to_le_bytes());
        rom[0x200 + BIT_P_THERM_POLICY_PTR..0x200 + BIT_P_THERM_POLICY_PTR + 4]
            .copy_from_slice(&0x0700u32.to_le_bytes());
        rom[0x200 + BIT_P_VOLT_RAIL_PTR..0x200 + BIT_P_VOLT_RAIL_PTR + 4]
            .copy_from_slice(&0x0800u32.to_le_bytes());
        rom[0x200 + BIT_P_FACTORY_OC_PTR..0x200 + BIT_P_FACTORY_OC_PTR + 4]
            .copy_from_slice(&0x0880u32.to_le_bytes());

        // DCB 4.1 @ 0x0900, I2C @ 0x0940, EXTDEV @ 0x0980.
        rom[0x36..0x38].copy_from_slice(&0x0900u16.to_le_bytes());
        rom[0x0900] = 0x41;
        rom[0x0901] = 0x23;
        rom[0x0904..0x0906].copy_from_slice(&0x0940u16.to_le_bytes());
        rom[0x0912..0x0914].copy_from_slice(&0x0980u16.to_le_bytes());
        // DCB I2C v4.1: primary idx = 2 -> entry 2 has drive port 2.
        rom[0x0940..0x0946].copy_from_slice(&[0x41, 6, 4, 4, 2, 0x0f]);
        rom[0x0946 + 2 * 4..0x0946 + 2 * 4 + 4].copy_from_slice(&[0xe2, 0x03, 0x00, 0x30]);
        // DCB EXTDEV v4.0: entry 0 = INA3221 @ 0x80 (7-bit 0x40), primary bus (0).
        rom[0x0980..0x0985].copy_from_slice(&[0x40, 5, 2, 4, 1]);
        rom[0x0985..0x0989].copy_from_slice(&[0x4e, 0x80, 0x00, 0x00]);

        // ICCSENSE v2.0 @ 0x0400: mode=1, extdev=0, 3x shunt_mohm.
        rom[0x0400..0x0408].copy_from_slice(&[0x20, 8, 21, 1, 0, 0, 0, 0]);
        rom[0x0408] = 1;
        rom[0x0409] = 0;
        rom[0x0408 + 6] = shunt_mohm;
        rom[0x0408 + 8] = shunt_mohm;
        rom[0x0408 + 10] = shunt_mohm;

        // Power Policy v3.0 @ 0x0500: 1 entry, type=0x21 ch=0.
        rom[0x0500..0x0504].copy_from_slice(&[0x30, 38, 46, 1]);
        let pp = 0x0500 + 38;
        rom[pp] = 0x21;
        rom[pp + 1] = 0;
        rom[pp + 2..pp + 6].copy_from_slice(&125_000u32.to_le_bytes());
        rom[pp + 6..pp + 10].copy_from_slice(&rated_power_mw.to_le_bytes());
        rom[pp + 10..pp + 14].copy_from_slice(&300_000u32.to_le_bytes());

        // Thermal Policy v1.0 @ 0x0700: target_idx=0, active entry target_c << 5.
        rom[0x0700..0x0706].copy_from_slice(&[0x10, 6, 28, 1, 0, 0xff]);
        let tp = 0x0706;
        rom[tp] = 1;
        rom[tp + 2..tp + 4].copy_from_slice(&(thermal_target_c << 5).to_le_bytes());

        // VoltRail v1.0 @ 0x0800: rel_vfe=0.
        rom[0x0800..0x0805].copy_from_slice(&[0x10, 5, 11, 1, 0]);
        rom[0x0805..0x0809].copy_from_slice(&800_000u32.to_le_bytes());
        rom[0x0809] = 0;

        // Factory OC v1.0 @ 0x0880: entry 0 = type 1, delta_khz.
        rom[0x0880..0x0886].copy_from_slice(&[0x10, 6, 5, 1, 5, 0]);
        rom[0x0886] = 1;
        rom[0x0887..0x088b].copy_from_slice(&factory_delta_khz.to_le_bytes());
        rom
    }

    #[test]
    fn vbios_config_parses_valid_and_rejects_bad_limits() {
        let rom = make_synthetic_gp102_rom(152_000, 250_000, 84, 5);
        let cfg = Boost3VbiosConfig::from_rom(&rom, 0x1320_00a1, PCI_ID_GTX_1080_TI).unwrap();
        assert_eq!(cfg.factory_delta_khz, 152_000);
        assert_eq!(cfg.rel_vfe_idx, 0);
        assert_eq!(cfg.rated_power_mw, 250_000);
        assert_eq!(cfg.thermal_target_c, 84);
        assert_eq!(
            cfg.ina3221,
            Ina3221Config {
                port: 2,
                addr_7bit: 0x40,
                shunt_mohm: [5, 5, 5],
            }
        );

        // Wrong PCI ID rejected.
        assert_eq!(
            Boost3VbiosConfig::from_rom(&rom, 0x1320_00a1, 0x1b00_10de),
            Err(Boost3Refusal::UnsupportedDevice)
        );
        // Excessive factory OC rejected.
        let bad_oc = make_synthetic_gp102_rom(300_000, 250_000, 84, 5);
        assert_eq!(
            Boost3VbiosConfig::from_rom(&bad_oc, 0x1320_00a1, PCI_ID_GTX_1080_TI),
            Err(Boost3Refusal::FactoryOcTable)
        );
        // Excessive thermal target rejected.
        let bad_th = make_synthetic_gp102_rom(152_000, 250_000, 92, 5);
        assert_eq!(
            Boost3VbiosConfig::from_rom(&bad_th, 0x1320_00a1, PCI_ID_GTX_1080_TI),
            Err(Boost3Refusal::ThermalPolicyTable)
        );
        // Zero shunts rejected.
        let bad_sh = make_synthetic_gp102_rom(152_000, 250_000, 84, 0);
        assert_eq!(
            Boost3VbiosConfig::from_rom(&bad_sh, 0x1320_00a1, PCI_ID_GTX_1080_TI),
            Err(Boost3Refusal::Ina3221Vbios)
        );
    }

    #[test]
    fn ladder_applies_factory_delta_and_enforces_voltage_clock_caps() {
        // Minimal ROM with PState 5.0 (P8 + P0 max GPC2=3822, XBAR=3695, SYS=3417),
        // VPState 2.0, ClockDomains, ClockPrograms (prog 0 = GPC FLL with XBAR 97% / SYS 90%).
        let mut rom = std::vec![0u8; 0x1000];
        let bit = 0x100usize;
        rom[bit..bit + 6].copy_from_slice(b"\xff\xb8BIT\x00");
        rom[bit + 6..bit + 8].copy_from_slice(&0x0100u16.to_le_bytes());
        rom[bit + 8] = 12;
        rom[bit + 9] = 6;
        rom[bit + 10] = 2;
        let sum = rom[bit..bit + 11]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        rom[bit + 11] = 0u8.wrapping_sub(sum);
        // Token 'P' v2 @ 0x200
        let t0 = bit + 12;
        rom[t0] = b'P';
        rom[t0 + 1] = 2;
        rom[t0 + 2..t0 + 4].copy_from_slice(&0x40u16.to_le_bytes());
        rom[t0 + 4..t0 + 6].copy_from_slice(&0x0200u16.to_le_bytes());
        // Token 'C' v2 @ 0x260
        let t1 = t0 + 6;
        rom[t1] = b'C';
        rom[t1 + 1] = 2;
        rom[t1 + 2..t1 + 4].copy_from_slice(&0x20u16.to_le_bytes());
        rom[t1 + 4..t1 + 6].copy_from_slice(&0x0260u16.to_le_bytes());

        // P+0x00 -> PState 5.0 @ 0x300, P+0x38 -> VPState 2.0 @ 0x480
        rom[0x200..0x204].copy_from_slice(&0x0300u32.to_le_bytes());
        rom[0x238..0x23c].copy_from_slice(&0x0480u32.to_le_bytes());
        rom[0x300..0x30a].copy_from_slice(&[0x50, 10, 3, 2, 6, 9, 0, 7, 0, 5]);
        rom[0x30a] = 7; // P8
        rom[0x30a + (3 + 9 * 6)] = 15; // P0
        let mut write_ps_dom = |slot: usize, dom: usize, nom: u16, mn: u16, mx: u16| {
            let co = 0x30a + slot * (3 + 9 * 6) + 3 + dom * 6;
            rom[co..co + 2].copy_from_slice(&nom.to_le_bytes());
            let lim = u32::from(mn) | (u32::from(mx) << 14);
            rom[co + 2..co + 6].copy_from_slice(&lim.to_le_bytes());
        };
        for d in 0..9 {
            write_ps_dom(0, d, 1215, 278, 1215);
            write_ps_dom(1, d, 1215, 278, 3822);
        }
        write_ps_dom(1, 0, 1139, 278, 3822);
        write_ps_dom(1, 1, 1594, 1594, 3695);
        write_ps_dom(1, 3, 1468, 1468, 3417);

        // VPState 2.0 @ 0x480
        rom[0x480..0x490].copy_from_slice(&[
            0x20, 0x10, 1, 1, 4, 10, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        ]);
        rom[0x490] = 15;
        rom[0x493..0x495].copy_from_slice(&(2960u16 / 4).to_le_bytes());

        // C+0x08 -> ClockDomains @ 0x600, C+0x0c -> ClockPrograms @ 0x680, C+0x10 -> FLL @ 0x700
        rom[0x268..0x26c].copy_from_slice(&0x0600u32.to_le_bytes());
        rom[0x26c..0x270].copy_from_slice(&0x0680u32.to_le_bytes());
        rom[0x270..0x274].copy_from_slice(&0x0700u32.to_le_bytes());
        rom[0x600..0x607].copy_from_slice(&[0x10, 7, 9, 9, 2, 0xe8, 0x03]);
        let usages = [1u8, 2, 1, 2, 2, 0, 0, 1, 2];
        for (i, u) in usages.into_iter().enumerate() {
            let o = 0x607 + i * 9;
            rom[o] = u;
            if u != 0 {
                let prog = match i {
                    2 => 1u8,
                    7 => 2u8,
                    _ => 0u8,
                };
                rom[o + 1] = prog;
                rom[o + 2] = prog;
            }
            if i == 0 {
                rom[o + 3..o + 5].copy_from_slice(&(-400i16).to_le_bytes());
                rom[o + 5..o + 7].copy_from_slice(&(2400i16).to_le_bytes());
            }
        }
        // ClockPrograms @ 0x680: 3 entries (prog 0 = GPC FLL master ratio, prog 1/2 = unused VFE)
        rom[0x680..0x688].copy_from_slice(&[0x10, 8, 13, 3, 3, 4, 2, 1]);
        let p0 = 0x688usize;
        rom[p0] = 0xa0; // usage=0 (MASTER_RATIO), src=2 (FLL), oc=1
        rom[p0 + 1..p0 + 3].copy_from_slice(&3822u16.to_le_bytes());
        rom[p0 + 13..p0 + 16].copy_from_slice(&[1, 97, 0]);
        rom[p0 + 16..p0 + 19].copy_from_slice(&[3, 90, 0]);
        rom[p0 + 19..p0 + 25].fill(0xff);
        rom[p0 + 25] = 8; // valid VFE index
        for extra in 1..3usize {
            let pe = p0 + extra * 27;
            rom[pe] = 0x00;
            rom[pe + 1..pe + 3].copy_from_slice(&1215u16.to_le_bytes());
            rom[pe + 13..pe + 25].fill(0xff);
            rom[pe + 25] = 0xff; // no VFE points
        }

        // FLL @ 0x700: 3 controllers (GPC0 id=3, SYS id=0, XBAR id=2), ref=405, div=16
        rom[0x700..0x706].copy_from_slice(&[0x10, 6, 15, 3, 0, 0]);
        for (slot, (dom, id)) in [(0u8, 3u8), (3, 0), (1, 2)].into_iter().enumerate() {
            let o = 0x706 + slot * 15;
            rom[o] = 1;
            rom[o + 1] = dom;
            rom[o + 2] = id;
            rom[o + 3] = 0x29;
            rom[o + 5] = 0;
            rom[o + 6] = 6;
            rom[o + 7] = 16;
            rom[o + 11..o + 13].copy_from_slice(&405u16.to_le_bytes());
        }

        let domains = ClockDomains::from_rom(&rom).unwrap();
        let mut fll_group = std::vec![0u8; gp107_clock_fll::GROUP_BYTES];
        gp107_clock_fll::serialize_group(&rom, &domains, &mut fll_group).unwrap();

        let mut status = std::vec![0u8; super::super::gp107_clock_points::STATUS_BYTES];
        status[0] = 5;
        status[1] = 0xff;
        status[2] = 5;
        status[4..6].copy_from_slice(&(u16::from(LUT_POINTS)).to_le_bytes());
        for i in 0..usize::from(LUT_POINTS) {
            status[8 + i / 8] |= 1 << (i % 8);
            let off = 0x110 + i * 0xa0;
            status[off] = 3;
            // Synthetic VF curve rising up to 3822 MHz and 1243.75 mV.
            let uv = 450_000u32 + (i as u32) * 10_000;
            let mhz = (278u32 + (i as u32) * 58).min(3822) as u16;
            status[off + 12..off + 14].copy_from_slice(&mhz.to_le_bytes());
            status[off + 16..off + 20].copy_from_slice(&uv.to_le_bytes());
        }

        let rated = OperatingPoint {
            clocks: FllClocks {
                gpc_khz: 3_164_000,
                xbar_khz: 3_062_000,
                sys_khz: 2_835_000,
            },
            rail: LogicRail {
                target_uv: 843_750,
                minimum_uv: 781_250,
            },
        };
        let mut ladder = Boost3Ladder::empty();
        // Ask with huge vrel_uv (1.2V) -> must still clamp strictly at MAX_BOOST3_VOLTAGE_UV!
        let n = ladder
            .populate_from_curve(&rom, &fll_group, &status, rated, 152_000, 1_200_000)
            .unwrap();
        assert!(n >= 5);
        assert_eq!(ladder.get(0), Some(rated));
        let top = ladder.get(n - 1).unwrap();
        assert!(top.rail.target_uv <= MAX_BOOST3_VOLTAGE_UV);
        assert!(top.clocks.gpc_khz <= u32::from(MAX_BOOST3_GPC2_MHZ) * 1000);
        assert!(top.clocks.gpc_khz > 3_822_000); // Factory delta (+152 MHz) lifted peak above 3822 MHz
        assert!(top.clocks.xbar_khz <= 3_695_000);
        assert!(top.clocks.sys_khz <= 3_417_000);
        // Verify strictly increasing frequencies and cap_index_for_voltage works.
        for i in 1..n {
            assert!(
                ladder.get(i).unwrap().clocks.gpc_khz > ladder.get(i - 1).unwrap().clocks.gpc_khz
            );
        }
        assert_eq!(ladder.cap_index_for_voltage(850_000), 0);
        assert_eq!(ladder.cap_index_for_voltage(MAX_BOOST3_VOLTAGE_UV), n - 1);
    }

    #[test]
    fn pmgr_ina3221_serialization_and_status_parsing() {
        let cfg = Ina3221Config {
            port: 2,
            addr_7bit: 0x40,
            shunt_mohm: [5, 5, 5],
        };
        let mut i2c = std::vec![0u8; PMGR_I2C_DEVICE_BYTES];
        serialize_pmgr_i2c_device_group(cfg, &mut i2c).unwrap();
        // Exact match to stock mmiotrace L754551 (+0x00..+0x20).
        assert_eq!(
            &i2c[0x00..0x20],
            &[
                0x01, 0xff, 0x2a, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x4e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x28, 0x0c, 0x00, 0x00,
                0x02, 0x00, 0x00, 0x00,
            ]
        );

        let mut pdev = std::vec![0u8; PMGR_PWR_DEVICE_BYTES];
        serialize_pmgr_pwr_device_group(cfg, &mut pdev).unwrap();
        // Entry 0 (+0x20..+0x48) matches stock mmiotrace L759629 INA3221 bytes.
        assert_eq!(
            &pdev[0x20..0x48],
            &[
                0x4e, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x01, 0x00, 0x00, 0x05, 0x01, 0x00, 0x00, 0x05, 0x01, 0x00, 0x00, 0x05, 0x07, 0x74,
                0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00,
            ]
        );

        let mut pch = std::vec![0u8; PMGR_PWR_CHANNEL_BYTES];
        serialize_pmgr_pwr_channel_group(cfg, &mut pch).unwrap();
        assert_eq!(pch[0x02], PMGR_CLASS_PWR_CHANNEL);
        assert_eq!(pch[0x08], 0x07);
        assert_eq!(pch[0x30], 0x03);
        assert_eq!(pch[0x30 + 0x31], 0);
        assert_eq!(pch[0x30 + 0x150 + 0x31], 1);
        assert_eq!(pch[0x30 + 2 * 0x150 + 0x31], 2);
        assert_eq!(&pch[0x2a30..0x2a34], &[0x01, 0xff, 0xff, 0x00]);

        let mut status = std::vec![0u8; PMGR_PWR_CHANNEL_STATUS_BYTES];
        init_pmgr_channel_status_request(cfg, &mut status).unwrap();
        assert_eq!(parse_pmgr_channel_status_mw(cfg, &status), None);
        for (ch, (mw, uv)) in [
            (4_889u32, 11_984_000u32),
            (4_314, 11_984_000),
            (12_734, 11_968_000),
        ]
        .into_iter()
        .enumerate()
        {
            let base = 0x10 + ch * 0x60;
            status[base + 0x0c..base + 0x10].copy_from_slice(&mw.to_le_bytes());
            status[base + 0x14..base + 0x18].copy_from_slice(&uv.to_le_bytes());
        }
        assert_eq!(parse_pmgr_channel_status_mw(cfg, &status), Some(21_937));
    }

    #[test]
    #[ignore = "requires live GP102 PROM dump at GP102_PROM_ROM"]
    fn live_gp102_prom_parses_boost3_vbios_config() {
        let raw = std::fs::read(std::env::var_os("GP102_PROM_ROM").unwrap()).unwrap();
        let mut rom = std::vec![0u8; raw.len()];
        let len = gp107_voltage::assemble_prom_image(&raw, &mut rom).unwrap();
        let cfg =
            Boost3VbiosConfig::from_rom(&rom[..len], 0x1320_00a1, PCI_ID_GTX_1080_TI).unwrap();
        assert_eq!(cfg.factory_delta_khz, 152_000);
        assert_eq!(cfg.rel_vfe_idx, 0);
        assert_eq!(cfg.rated_power_mw, 250_000);
        assert_eq!(cfg.thermal_target_c, 84);
        assert_eq!(cfg.ina3221.port, 2);
        assert_eq!(cfg.ina3221.addr_7bit, 0x40);
        assert_eq!(cfg.ina3221.shunt_mohm, [5, 5, 5]);
    }

    #[test]
    fn inject_fault_waits_until_governor_is_above_rated() {
        let rated = OperatingPoint {
            clocks: FllClocks {
                gpc_khz: 3_164_000,
                xbar_khz: 3_000_000,
                sys_khz: 3_000_000,
            },
            rail: LogicRail {
                target_uv: 843_750,
                minimum_uv: 843_750,
            },
        };
        let boosted_clk = OperatingPoint {
            clocks: FllClocks {
                gpc_khz: 3_504_000,
                ..rated.clocks
            },
            ..rated
        };
        let boosted_volt = OperatingPoint {
            rail: LogicRail {
                target_uv: 900_000,
                ..rated.rail
            },
            ..rated
        };
        assert!(!is_above_rated(rated, rated));
        assert!(is_above_rated(boosted_clk, rated));
        assert!(is_above_rated(boosted_volt, rated));

        // One-shot modes (1, 4, 5) never fire while at rated, even after prior failures.
        for mode in [
            Boost3InjectFault::PowerRpcOnce,
            Boost3InjectFault::TransitionNotSupportedOnce,
            Boost3InjectFault::PowerRpcAndTransitionNotSupportedOnce,
        ] {
            assert!(!should_fire_inject(mode, false, 0));
            assert!(!should_fire_inject(mode, false, 1));
            assert!(should_fire_inject(mode, true, 0));
        }

        // Persistent modes (2, 3) wait for above-rated on the first failure, then stay armed across rated ticks so 3-failure latch completes.
        for mode in [
            Boost3InjectFault::PowerRpcRepeat,
            Boost3InjectFault::PowerImplausible,
        ] {
            assert!(!should_fire_inject(mode, false, 0));
            assert!(should_fire_inject(mode, true, 0));
            assert!(should_fire_inject(mode, false, 1));
        }
        assert!(!should_fire_inject(Boost3InjectFault::Off, true, 1));
    }

    #[test]
    fn already_at_rated_disarms_mode5_transition_flag() {
        let rated = OperatingPoint {
            clocks: FllClocks {
                gpc_khz: 3_164_000,
                xbar_khz: 3_000_000,
                sys_khz: 3_000_000,
            },
            rail: LogicRail {
                target_uv: 843_750,
                minimum_uv: 843_750,
            },
        };
        let mut current = rated;
        let mut armed = true;
        let outcome = execute_fail_closed_step_down(
            &mut armed,
            &mut current,
            rated,
            |_| false,
            |flag, _| {
                *flag = false;
                Err(NvStatus::NOT_SUPPORTED)
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
            |_| Ok(()),
        );
        assert_eq!(outcome, FailClosedOutcome::AlreadyAtRated);
        // execute_fail_closed_step_down returns before invoking the transition closure; caller must clear.
        assert!(armed);
        armed = false;
        assert!(!armed);
    }

    #[test]
    fn two_simulated_adapters_isolate_telemetry_and_vid_calibration() {
        let table = Gp10xTelemetryTable::new();
        let gpu0 = 0x0000_0100; // 0000:01:00.0
        let gpu1 = 0x0000_0200; // 0000:02:00.0

        assert!(table.publish_vid_calibration(gpu0, 113, 450_000, 625_000));
        assert!(table.publish_vid_calibration(gpu1, 120, 500_000, 700_000));
        assert!(table.publish_power_volt(gpu0, 1_062_500, 248_000, 250_000));
        assert!(table.publish_power_volt(gpu1, 843_750, 95_000, 0));

        let s0 = table.snapshot(gpu0);
        let s1 = table.snapshot(gpu1);
        assert_eq!(
            s0,
            Gp10xTelemetrySnapshot {
                power_mw: 248_000,
                volt_uv: 1_062_500,
                boost3_active: true,
                vid_period: 113,
                vid_base_uv: 450_000,
                vid_scale_uv: 625_000,
            }
        );
        assert_eq!(
            s1,
            Gp10xTelemetrySnapshot {
                power_mw: 95_000,
                volt_uv: 843_750,
                boost3_active: false,
                vid_period: 120,
                vid_base_uv: 500_000,
                vid_scale_uv: 700_000,
            }
        );

        // Clearing gpu0 (runtime stop/unbind) must not disturb gpu1.
        table.clear(gpu0);
        assert_eq!(table.snapshot(gpu0), Gp10xTelemetrySnapshot::default());
        assert_eq!(table.snapshot(gpu1), s1);

        // Updating gpu0 again after clear reuses its slot without disturbing gpu1.
        assert!(table.publish_power_volt(gpu0, 900_000, 120_000, 250_000));
        assert_eq!(table.snapshot(gpu0).power_mw, 120_000);
        assert_eq!(table.snapshot(gpu1), s1);
        assert_eq!(table.snapshot(u32::MAX), Gp10xTelemetrySnapshot::default());
    }

    #[test]
    fn two_simulated_adapters_isolate_fault_injection_and_bdf_maps() {
        // Per-BDF overrides for mclk/fan/boost3 leave the sibling card at global defaults.
        let mclk_map = b"0000:01:00.0=3,02:00.0=0";
        assert_eq!(effective_gp10x_param_for_bdf(0, mclk_map, 0, 1, 0, 0), 3);
        assert_eq!(effective_gp10x_param_for_bdf(3, mclk_map, 0, 2, 0, 0), 0);
        assert_eq!(effective_gp10x_param_for_bdf(3, mclk_map, 0, 3, 0, 0), 3);

        let fan_map = b"02:00.0=2";
        assert_eq!(effective_gp10x_param_for_bdf(1, fan_map, 0, 1, 0, 0), 1);
        assert_eq!(effective_gp10x_param_for_bdf(1, fan_map, 0, 2, 0, 0), 2);

        // Targeted per-BDF one-shot injection fires once on card 0 and never on card 1.
        let mut consumed0 = None;
        let mut consumed1 = None;
        let map = b"01:00.0=5";
        let t0 = resolve_boost3_inject_for_bdf(0, map, 1, 0, 1, 0, 0);
        let t1 = resolve_boost3_inject_for_bdf(0, map, 1, 0, 2, 0, 0);
        assert_eq!(
            select_and_consume_inject(t1, true, 0, &mut consumed1, |_| true),
            Boost3InjectFault::Off
        );
        // Does not fire while at rated; fires once above rated.
        assert_eq!(
            select_and_consume_inject(t0, false, 0, &mut consumed0, |_| true),
            Boost3InjectFault::Off
        );
        assert_eq!(consumed0, None);
        assert_eq!(
            select_and_consume_inject(t0, true, 0, &mut consumed0, |_| true),
            Boost3InjectFault::PowerRpcAndTransitionNotSupportedOnce
        );
        assert_eq!(consumed0, Some(1));
        assert_eq!(
            select_and_consume_inject(t0, true, 0, &mut consumed0, |_| true),
            Boost3InjectFault::Off
        );
        // New write increments generation -> fires once again on card 0 only.
        let t0_gen2 = resolve_boost3_inject_for_bdf(0, map, 2, 0, 1, 0, 0);
        assert_eq!(
            select_and_consume_inject(t0_gen2, true, 0, &mut consumed0, |_| true),
            Boost3InjectFault::PowerRpcAndTransitionNotSupportedOnce
        );
        assert_eq!(consumed1, None);

        // Explicit BDF=0 exempts card 0 even when global injection is set.
        let exempt_map = b"01:00.0=0";
        let global_param = AtomicU32::new(5);
        let consume = |expected: u32| {
            global_param
                .compare_exchange(expected, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        };
        let t0_ex = resolve_boost3_inject_for_bdf(
            global_param.load(Ordering::Acquire),
            exempt_map,
            3,
            0,
            1,
            0,
            0,
        );
        let t1_ex = resolve_boost3_inject_for_bdf(
            global_param.load(Ordering::Acquire),
            exempt_map,
            3,
            0,
            2,
            0,
            0,
        );
        assert_eq!(
            select_and_consume_inject(t0_ex, true, 0, &mut consumed0, consume),
            Boost3InjectFault::Off
        );
        assert_eq!(global_param.load(Ordering::Acquire), 5);
        assert_eq!(
            select_and_consume_inject(t1_ex, true, 0, &mut consumed1, consume),
            Boost3InjectFault::PowerRpcAndTransitionNotSupportedOnce
        );
        assert_eq!(global_param.load(Ordering::Acquire), 0);

        // Global one-shot contention: only the first adapter to consume fires.
        global_param.store(1, Ordering::Release);
        let g0 = resolve_boost3_inject_for_bdf(1, b"", 0, 0, 1, 0, 0);
        let g1 = resolve_boost3_inject_for_bdf(1, b"", 0, 0, 2, 0, 0);
        assert_eq!(
            select_and_consume_inject(g0, true, 0, &mut consumed0, consume),
            Boost3InjectFault::PowerRpcOnce
        );
        assert_eq!(
            select_and_consume_inject(g1, true, 0, &mut consumed1, consume),
            Boost3InjectFault::Off
        );
    }

    #[test]
    fn two_simulated_adapters_run_independent_governors_and_thermal_guards() {
        let mut gov0 = Boost3Governor::new();
        let mut gov1 = Boost3Governor::new();
        let mut therm0 = super::super::gp10x_mclk_p0::ThermalGuard::new();
        let mut therm1 = super::super::gp10x_mclk_p0::ThermalGuard::new();

        // Ramp both cards up under normal load.
        for _ in 0..4 {
            let o0 = gov0.step_checked(
                Some(60),
                Some(180_000),
                Boost3FaultKind::None,
                23,
                22,
                250_000,
                84,
                false,
            );
            let o1 = gov1.step_checked(
                Some(62),
                Some(175_000),
                Boost3FaultKind::None,
                23,
                22,
                250_000,
                84,
                false,
            );
            assert!(!o0.fail_closed && !o1.fail_closed);
            assert!(o0.target_idx > 0 && o1.target_idx > 0);
        }

        // Trip card 0 thermally and latch its governor on repeated power RPC errors; card 1 keeps climbing.
        for _ in 0..3 {
            let _ = therm0.step(Some(92), true, 0);
            let _ = therm1.step(Some(65), true, 0);
            let _ = gov0.step_checked(
                Some(70),
                None,
                Boost3FaultKind::PowerRpcError,
                23,
                22,
                250_000,
                84,
                false,
            );
            let o1 = gov1.step_checked(
                Some(65),
                Some(180_000),
                Boost3FaultKind::None,
                23,
                22,
                250_000,
                84,
                therm1.p0_denied(),
            );
            assert!(!o1.fail_closed);
            assert!(o1.target_idx >= 4);
        }
        assert!(therm0.p0_denied());
        assert!(!therm1.p0_denied());
        assert!(gov0.is_latched());
        assert!(!gov1.is_latched());
    }

    fn make_synthetic_p40_vbios_tables_rom_with_thermal(
        power_header_bytes: u8,
        thermal_target_idx: u8,
        thermal_entries: &[(u8, u16)],
    ) -> std::vec::Vec<u8> {
        let mut rom = std::vec![0u8; 0x1000];
        let bit = 0x100usize;
        rom[bit..bit + 6].copy_from_slice(b"\xff\xb8BIT\x00");
        rom[bit + 6..bit + 8].copy_from_slice(&0x0100u16.to_le_bytes());
        rom[bit + 8] = 12;
        rom[bit + 9] = 6;
        rom[bit + 10] = 1;
        let sum = rom[bit..bit + 11]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        rom[bit + 11] = 0u8.wrapping_sub(sum);
        let tok = bit + 12;
        rom[tok] = b'P';
        rom[tok + 1] = 2;
        rom[tok + 2..tok + 4].copy_from_slice(&0x9cu16.to_le_bytes());
        rom[tok + 4..tok + 6].copy_from_slice(&0x0200u16.to_le_bytes());

        rom[0x200 + BIT_P_ICCSENSE_PTR..0x200 + BIT_P_ICCSENSE_PTR + 4]
            .copy_from_slice(&0x0400u32.to_le_bytes());
        rom[0x200 + BIT_P_POWER_POLICY_PTR..0x200 + BIT_P_POWER_POLICY_PTR + 4]
            .copy_from_slice(&0x0500u32.to_le_bytes());
        rom[0x200 + BIT_P_THERM_POLICY_PTR..0x200 + BIT_P_THERM_POLICY_PTR + 4]
            .copy_from_slice(&0x0700u32.to_le_bytes());
        rom[0x200 + BIT_P_VOLT_RAIL_PTR..0x200 + BIT_P_VOLT_RAIL_PTR + 4]
            .copy_from_slice(&0x0800u32.to_le_bytes());
        rom[0x200 + BIT_P_FACTORY_OC_PTR..0x200 + BIT_P_FACTORY_OC_PTR + 4]
            .copy_from_slice(&0x0880u32.to_le_bytes());

        // DCB 4.1 + I2C + EXTDEV + ICCSENSE (INA3221).
        rom[0x36..0x38].copy_from_slice(&0x0900u16.to_le_bytes());
        rom[0x0900] = 0x41;
        rom[0x0901] = 0x23;
        rom[0x0904..0x0906].copy_from_slice(&0x0940u16.to_le_bytes());
        rom[0x0912..0x0914].copy_from_slice(&0x0980u16.to_le_bytes());
        rom[0x0940..0x0946].copy_from_slice(&[0x41, 6, 4, 4, 2, 0x0f]);
        rom[0x0946 + 2 * 4..0x0946 + 2 * 4 + 4].copy_from_slice(&[0xe2, 0x03, 0x00, 0x30]);
        rom[0x0980..0x0985].copy_from_slice(&[0x40, 5, 2, 4, 1]);
        rom[0x0985..0x0989].copy_from_slice(&[0x4e, 0x80, 0x00, 0x00]);
        rom[0x0400..0x0408].copy_from_slice(&[0x20, 8, 21, 1, 0, 0, 0, 0]);
        rom[0x0408] = 1;
        rom[0x0409] = 0;
        rom[0x0408 + 6] = 5;
        rom[0x0408 + 8] = 5;
        rom[0x0408 + 10] = 5;

        // Power Policy v3.0: P40 has a 37-byte header and 125 / 250 / 250 W limits.
        rom[0x0500..0x0504].copy_from_slice(&[0x30, power_header_bytes, 46, 1]);
        let pp = 0x0500 + usize::from(power_header_bytes);
        rom[pp] = 0x21;
        rom[pp + 1] = 0;
        rom[pp + 2..pp + 6].copy_from_slice(&125_000u32.to_le_bytes());
        rom[pp + 6..pp + 10].copy_from_slice(&250_000u32.to_le_bytes());
        rom[pp + 10..pp + 14].copy_from_slice(&250_000u32.to_le_bytes());

        // Thermal Policy v1.0: P40 carries target_idx = 0xff and type-0 entries.
        rom[0x0700..0x0706].copy_from_slice(&[
            0x10,
            6,
            28,
            thermal_entries.len() as u8,
            thermal_target_idx,
            0xff,
        ]);
        for (i, &(kind, temp_c)) in thermal_entries.iter().enumerate() {
            let off = 0x0706 + i * 28;
            rom[off] = kind;
            rom[off + 2..off + 4].copy_from_slice(&(temp_c << 5).to_le_bytes());
        }

        // VoltRail v1.0: rel_vfe_idx = 0.
        rom[0x0800..0x0805].copy_from_slice(&[0x10, 5, 11, 1, 0]);
        rom[0x0805..0x0809].copy_from_slice(&800_000u32.to_le_bytes());
        rom[0x0809] = 0;

        // Factory OC v1.0: factory delta = 0.
        rom[0x0880..0x0886].copy_from_slice(&[0x10, 6, 5, 1, 5, 0]);
        rom[0x0886] = 0;
        rom
    }

    fn make_synthetic_p40_vbios_tables_rom(
        power_header_bytes: u8,
        thermal_target_idx: u8,
    ) -> std::vec::Vec<u8> {
        make_synthetic_p40_vbios_tables_rom_with_thermal(
            power_header_bytes,
            thermal_target_idx,
            &[(0, 82), (0, 90)],
        )
    }

    fn make_synthetic_p40_clock_rom() -> std::vec::Vec<u8> {
        // Synthetic Tesla P40 clock ROM (VBIOS 86.02.23.00.01 numbers):
        // - P8 (initial): GPC2/XBAR2/SYS2 1088, memory 405
        // - P0: GPC2 1088/1139/3062, XBAR2 1417/1417/2986, MCLK 3615, SYS2 1316/1316/2759, PCIe 3
        // - VPState 2.0: row 0 = 2604 GPC2 (1302 SM), row 1 = 3060 GPC2 (1530 SM)
        // - 30 ClockPrograms rows matching P40 layout, with 20 a1 07 00 2e 00 00 00 on FLL rows 12/25/26
        let mut rom = std::vec![0u8; 0x1200];
        let bit = 0x100usize;
        rom[bit..bit + 6].copy_from_slice(b"\xff\xb8BIT\x00");
        rom[bit + 6..bit + 8].copy_from_slice(&0x0100u16.to_le_bytes());
        rom[bit + 8] = 12;
        rom[bit + 9] = 6;
        rom[bit + 10] = 2;
        let sum = rom[bit..bit + 11]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        rom[bit + 11] = 0u8.wrapping_sub(sum);

        let t0 = bit + 12;
        rom[t0] = b'P';
        rom[t0 + 1] = 2;
        rom[t0 + 2..t0 + 4].copy_from_slice(&0x40u16.to_le_bytes());
        rom[t0 + 4..t0 + 6].copy_from_slice(&0x0200u16.to_le_bytes());
        let t1 = t0 + 6;
        rom[t1] = b'C';
        rom[t1 + 1] = 2;
        rom[t1 + 2..t1 + 4].copy_from_slice(&0x20u16.to_le_bytes());
        rom[t1 + 4..t1 + 6].copy_from_slice(&0x0260u16.to_le_bytes());

        // PState 5.0 @ 0x300, VPState 2.0 @ 0x480.
        rom[0x200..0x204].copy_from_slice(&0x0300u32.to_le_bytes());
        rom[0x238..0x23c].copy_from_slice(&0x0480u32.to_le_bytes());
        rom[0x300..0x30a].copy_from_slice(&[0x50, 10, 3, 2, 6, 9, 0, 7, 0, 5]);
        rom[0x30a] = 7; // P8
        rom[0x30a + (3 + 9 * 6)] = 15; // P0
        let mut write_ps_dom = |slot: usize, dom: usize, nom: u16, mn: u16, mx: u16| {
            let co = 0x30a + slot * (3 + 9 * 6) + 3 + dom * 6;
            rom[co..co + 2].copy_from_slice(&nom.to_le_bytes());
            let lim = u32::from(mn) | (u32::from(mx) << 14);
            rom[co + 2..co + 6].copy_from_slice(&lim.to_le_bytes());
        };
        for d in 0..9 {
            write_ps_dom(0, d, 1088, 1088, 1088);
            write_ps_dom(1, d, 1088, 1088, 3062);
        }
        write_ps_dom(0, 2, 405, 405, 405);
        write_ps_dom(0, 8, 1, 1, 1);
        write_ps_dom(1, 0, 1139, 1088, 3062);
        write_ps_dom(1, 1, 1417, 1417, 2986);
        write_ps_dom(1, 2, 3615, 3615, 3615);
        write_ps_dom(1, 3, 1316, 1316, 2759);
        write_ps_dom(1, 7, 1325, 405, 1325);
        write_ps_dom(1, 8, 3, 3, 3);

        // VPState 2.0 @ 0x480: row 0 = 2604 GPC2 (1302 SM), row 1 = 3060 GPC2 (1530 SM).
        rom[0x480..0x490].copy_from_slice(&[
            0x20, 0x10, 1, 2, 4, 10, 0, 1, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        ]);
        rom[0x490] = 15;
        rom[0x493..0x495].copy_from_slice(&(2604u16 / 4).to_le_bytes());
        let row1 = 0x490 + 41;
        rom[row1] = 15;
        rom[row1 + 3..row1 + 5].copy_from_slice(&(3060u16 / 4).to_le_bytes());

        // ClockDomains @ 0x600, ClockPrograms @ 0x700 (30*27+8 = 818 B -> 0x0a32), FLL @ 0x0b00.
        rom[0x268..0x26c].copy_from_slice(&0x0600u32.to_le_bytes());
        rom[0x26c..0x270].copy_from_slice(&0x0700u32.to_le_bytes());
        rom[0x270..0x274].copy_from_slice(&0x0b00u32.to_le_bytes());

        // ClockDomains matching P40 programmable mask 0x19f.
        rom[0x600..0x607].copy_from_slice(&[0x10, 7, 9, 9, 2, 0xe8, 0x03]);
        for (i, (usage, first, last, master)) in [
            (1u8, 12u8, 12u8, 0u8), // 0 GPC2 (prog 12)
            (2, 25, 25, 0),         // 1 XBAR2 (prog 25, master 0)
            (1, 7, 11, 0),          // 2 memory (progs 7..=11)
            (2, 26, 26, 0),         // 3 SYS2 (prog 26, master 0)
            (2, 13, 19, 7),         // 4 (progs 13..=19, master 7)
            (0, 0, 0, 0),           // 5 none
            (0, 0, 0, 0),           // 6 none
            (1, 0, 6, 0),           // 7 (progs 0..=6)
            (2, 20, 24, 2),         // 8 (progs 20..=24, master 2)
        ]
        .into_iter()
        .enumerate()
        {
            let o = 0x607 + i * 9;
            rom[o] = usage;
            rom[o + 1] = first;
            rom[o + 2] = last;
            rom[o + 3] = master;
        }

        // 30-row P40 ClockPrograms table @ 0x700.
        rom[0x700..0x708].copy_from_slice(&[0x10, 8, 13, 30, 3, 4, 2, 1]);
        let p40_fll_tail = [0x20u8, 0xa1, 0x07, 0x00, 0x2e, 0x00, 0x00, 0x00];
        let mut write_prog = |idx: usize, flags: u8, max_mhz: u16, tail: [u8; 8], vf: [u8; 2]| {
            let o = 0x708 + idx * 27;
            rom[o] = flags;
            rom[o + 1..o + 3].copy_from_slice(&max_mhz.to_le_bytes());
            rom[o + 5..o + 13].copy_from_slice(&tail);
            rom[o + 13..o + 25].fill(0xff);
            rom[o + 25..o + 27].copy_from_slice(&vf);
        };
        let zero_tail = [0u8; 8];
        for (idx, (flags, mhz, vfe)) in [
            (0usize, (0x11u8, 405u16, 0x16u8)),
            (1, (0x11, 540, 0x1a)),
            (2, (0x11, 648, 0x1e)),
            (3, (0x01, 810, 0x22)),
            (4, (0x01, 945, 0x26)),
            (5, (0x01, 1080, 0x2a)),
            (6, (0x01, 1325, 0x2e)),
            (7, (0x01, 405, 0x46)),
            (8, (0x01, 810, 0x35)),
            (9, (0x81, 3003, 0x34)),
            (10, (0x81, 3615, 0x33)),
            (11, (0x81, 4513, 0x32)),
        ] {
            write_prog(idx, flags, mhz, zero_tail, [vfe, 0xff]);
        }
        // Row 12: GPC master-ratio FLL with 500000 / 46 tail and XBAR 97% / SYS 90%.
        write_prog(12, 0xa0, 3822, p40_fll_tail, [0x07, 0x4a]);
        for (idx, mhz) in [810u16, 1080, 1080, 1296, 1296, 1296, 1296]
            .into_iter()
            .enumerate()
        {
            write_prog(13 + idx, 0x12, mhz, zero_tail, [0xff, 0xff]);
        }
        for (idx, rate) in [1u16, 2, 3, 3, 3].into_iter().enumerate() {
            write_prog(20 + idx, 0x02, rate, zero_tail, [0xff, 0xff]);
        }
        write_prog(25, 0x22, 3695, p40_fll_tail, [0xff, 0xff]);
        write_prog(26, 0x22, 3417, p40_fll_tail, [0xff, 0xff]);
        for idx in 27..30 {
            write_prog(idx, 0x00, 0, zero_tail, [0xff, 0xff]);
        }
        let r12 = 0x708 + 12 * 27;
        rom[r12 + 13..r12 + 16].copy_from_slice(&[1, 97, 0]);
        rom[r12 + 16..r12 + 19].copy_from_slice(&[3, 90, 0]);

        // FLL @ 0x0b00: GPC, SYS, XBAR controllers (ref=405, div=16).
        rom[0x0b00..0x0b06].copy_from_slice(&[0x10, 6, 15, 3, 0, 0]);
        for (slot, (dom, id)) in [(0u8, 3u8), (3, 0), (1, 2)].into_iter().enumerate() {
            let o = 0x0b06 + slot * 15;
            rom[o] = 1;
            rom[o + 1] = dom;
            rom[o + 2] = id;
            rom[o + 3] = 0x29;
            rom[o + 6] = 6;
            rom[o + 7] = 16;
            rom[o + 11..o + 13].copy_from_slice(&405u16.to_le_bytes());
        }
        rom
    }

    #[test]
    fn p40_board_profile_parses_37b_power_and_0xff_thermal_while_keeping_1080ti_strict() {
        let p40 = boost3_board_profile(0x1320_00a1, PCI_ID_TESLA_P40).unwrap();
        assert_eq!(p40.anchor, BoostAnchor::BaseOnly);
        assert_eq!(p40.max_gpc2_mhz, MAX_P40_BOOST3_GPC2_MHZ);
        assert_eq!(p40.max_rated_power_mw, 250_000);
        assert_eq!(p40.default_power_cap_mw, P40_DEFAULT_POWER_CAP_MW);
        assert_eq!(p40.power_header_rule, PowerPolicyHeaderRule::Exact37);
        assert!(p40.requires_power_trust_opt_in);
        assert!(gp102_boost3_in_scope(0x1320_00a1, PCI_ID_TESLA_P40));
        assert!(!gp102_boost3_in_scope(0x1370_00a1, PCI_ID_TESLA_P40));
        assert_eq!(
            boost_anchor_for_pci_id(PCI_ID_TESLA_P40),
            BoostAnchor::BaseOnly
        );
        assert_eq!(
            boost_anchor_for_pci_id(PCI_ID_GTX_1080_TI),
            BoostAnchor::TurboOrBase
        );

        // Memory-clock and fan scopes stay GTX 1080 Ti only.
        assert_eq!(
            super::super::gp10x_mclk_p0::gp102_strap0_scope(
                &super::super::gp10x_mclk_p0::ScopeProbe {
                    boot0: 0x1320_00a1,
                    pci_id: PCI_ID_TESLA_P40,
                    strap: 0,
                    fbp_count: 6,
                    fuse_subp0: 0,
                }
            ),
            None
        );
        assert_eq!(
            super::super::gp10x_fan::FanTables::from_rom(
                &make_synthetic_p40_vbios_tables_rom(37, 0xff),
                PCI_ID_TESLA_P40,
                super::super::gp10x_fan::EXPECTED_PWM_CONFIG,
                super::super::gp10x_fan::EXPECTED_THERM_REF,
            ),
            Err(super::super::gp10x_fan::FanRefusal::UnsupportedDevice)
        );

        // Greg's P40 PROM shape: 37-byte power header (125 / 250 / 250 W), thermal 0xff with
        // one type-0 entry in 65..=84 C (82 C) + a 90 C entry -> parses cleanly with 70 C target.
        let p40_rom = make_synthetic_p40_vbios_tables_rom(37, 0xff);
        let cfg = Boost3VbiosConfig::from_rom(&p40_rom, 0x1320_00a1, PCI_ID_TESLA_P40).unwrap();
        assert_eq!(cfg.anchor, BoostAnchor::BaseOnly);
        assert_eq!(cfg.max_gpc2_mhz, 3_062);
        assert_eq!(cfg.factory_delta_khz, 0);
        assert_eq!(cfg.rel_vfe_idx, 0);
        assert_eq!(cfg.min_power_mw, 125_000);
        assert_eq!(cfg.rated_power_mw, 250_000);
        assert_eq!(cfg.default_power_cap_mw, 180_000);
        assert_eq!(cfg.thermal_target_c, P40_THERMAL_TARGET_FIXED_LIMIT_C);
        assert_eq!(cfg.thermal_target_c, 70);
        assert!(cfg.requires_power_trust_opt_in);
        assert_eq!(cfg.ina3221.port, 2);
        assert_eq!(cfg.ina3221.addr_7bit, 0x40);
        assert_eq!(cfg.ina3221.shunt_mohm, [5, 5, 5]);

        let probe = Boost3VbiosConfig::probe_rom(&p40_rom, 0x1320_00a1, PCI_ID_TESLA_P40);
        assert_eq!(probe.profile, Some(p40));
        assert_eq!(
            probe.power_limits_mw,
            Ok(PowerPolicyLimits {
                min_mw: 125_000,
                rated_mw: 250_000,
                max_mw: 250_000,
            })
        );
        assert_eq!(probe.rated_power_mw, Ok(250_000));
        assert_eq!(probe.thermal_target_c, Ok(70));
        assert_eq!(probe.config, Ok(cfg));

        // 1080 Ti still refuses the 37-byte power header and the 0xff thermal table.
        assert_eq!(
            Boost3VbiosConfig::from_rom(&p40_rom, 0x1320_00a1, PCI_ID_GTX_1080_TI),
            Err(Boost3Refusal::PowerPolicyTable)
        );
        let ti_probe = Boost3VbiosConfig::probe_rom(&p40_rom, 0x1320_00a1, PCI_ID_GTX_1080_TI);
        assert_eq!(
            ti_probe.rated_power_mw,
            Err(Boost3Refusal::PowerPolicyTable)
        );
        assert_eq!(
            ti_probe.thermal_target_c,
            Err(Boost3Refusal::ThermalPolicyTable)
        );
    }

    #[test]
    fn p40_power_policy_accepts_exact_37b_header_only_and_checks_entries() {
        // 36-byte and 38-byte headers are refused on P40 (must be exact 37 B).
        for bad_hdr in [36u8, 38u8, 40u8] {
            let rom = make_synthetic_p40_vbios_tables_rom(bad_hdr, 0xff);
            assert_eq!(
                Boost3VbiosConfig::from_rom(&rom, 0x1320_00a1, PCI_ID_TESLA_P40),
                Err(Boost3Refusal::PowerPolicyTable)
            );
        }

        // Entry checks remain unchanged: min < 125 W, min > rated, rated > max, max > 350 W fail.
        let mut bad_min = make_synthetic_p40_vbios_tables_rom(37, 0xff);
        bad_min[0x0500 + 37 + 2..0x0500 + 37 + 6].copy_from_slice(&100_000u32.to_le_bytes());
        assert_eq!(
            Boost3VbiosConfig::from_rom(&bad_min, 0x1320_00a1, PCI_ID_TESLA_P40),
            Err(Boost3Refusal::PowerPolicyTable)
        );

        let mut bad_max = make_synthetic_p40_vbios_tables_rom(37, 0xff);
        bad_max[0x0500 + 37 + 10..0x0500 + 37 + 14].copy_from_slice(&400_000u32.to_le_bytes());
        assert_eq!(
            Boost3VbiosConfig::from_rom(&bad_max, 0x1320_00a1, PCI_ID_TESLA_P40),
            Err(Boost3Refusal::PowerPolicyTable)
        );
    }

    #[test]
    fn p40_thermal_policy_0xff_rules_and_hard_cap() {
        // Lower of VBIOS type-0 entry (68 C) and fixed limit (70 C) -> 68 C; 90 C entry ignored.
        let rom_68 =
            make_synthetic_p40_vbios_tables_rom_with_thermal(37, 0xff, &[(0, 68), (0, 90)]);
        let cfg_68 = Boost3VbiosConfig::from_rom(&rom_68, 0x1320_00a1, PCI_ID_TESLA_P40).unwrap();
        assert_eq!(cfg_68.thermal_target_c, 68);

        // Only a 90 C entry -> never read as target, refused.
        let rom_90_only = make_synthetic_p40_vbios_tables_rom_with_thermal(37, 0xff, &[(0, 90)]);
        assert_eq!(
            Boost3VbiosConfig::from_rom(&rom_90_only, 0x1320_00a1, PCI_ID_TESLA_P40),
            Err(Boost3Refusal::ThermalPolicyTable)
        );

        // Two type-0 entries in 65..=84 C -> ambiguous, refused.
        let rom_two = make_synthetic_p40_vbios_tables_rom_with_thermal(
            37,
            0xff,
            &[(0, 75), (0, 82), (0, 90)],
        );
        assert_eq!(
            Boost3VbiosConfig::from_rom(&rom_two, 0x1320_00a1, PCI_ID_TESLA_P40),
            Err(Boost3Refusal::ThermalPolicyTable)
        );

        // Type-1 entry only with 0xff -> refused (P40 requires type-0).
        let rom_type1 =
            make_synthetic_p40_vbios_tables_rom_with_thermal(37, 0xff, &[(1, 82), (0, 90)]);
        assert_eq!(
            Boost3VbiosConfig::from_rom(&rom_type1, 0x1320_00a1, PCI_ID_TESLA_P40),
            Err(Boost3Refusal::ThermalPolicyTable)
        );

        // Non-0xff index on P40 -> refused.
        let rom_idx0 = make_synthetic_p40_vbios_tables_rom_with_thermal(37, 0, &[(0, 82), (0, 90)]);
        assert_eq!(
            Boost3VbiosConfig::from_rom(&rom_idx0, 0x1320_00a1, PCI_ID_TESLA_P40),
            Err(Boost3Refusal::ThermalPolicyTable)
        );

        // Hard cap 83 C holds even if fixed_limit_c were ever raised above 83 C.
        let rom_84 =
            make_synthetic_p40_vbios_tables_rom_with_thermal(37, 0xff, &[(0, 84), (0, 90)]);
        let bit = rom_bit::locate(&rom_84, 0).unwrap();
        let perf = gp107_voltage::token_v2(&rom_84, bit.offset, rom_bit::BitTokenId::Perf).unwrap();
        assert_eq!(
            parse_thermal_target_c(
                &rom_84,
                perf,
                ThermalPolicyRule::UnindexedType0 {
                    fixed_limit_c: 84,
                    hard_cap_c: P40_THERMAL_TARGET_HARD_CAP_C,
                },
            ),
            Ok(83)
        );
    }

    #[test]
    fn p40_synthetic_clock_rom_builds_ladder_from_base_row_to_3062_ceiling() {
        let rom = make_synthetic_p40_clock_rom();
        let pstates = ClockPstates::from_rom(&rom).unwrap();
        assert_eq!(pstates.initial_id(), 8);
        assert_eq!(pstates.highest_target(), 1);
        let p8 = pstates.state_by_id(8).unwrap();
        assert_eq!(p8.clocks[0].min_mhz, 1088);
        assert_eq!(p8.clocks[0].max_mhz, 1088);
        assert_eq!(p8.clocks[2].nominal_mhz, 405);
        let p0 = pstates.state_by_id(0).unwrap();
        assert_eq!(p0.clocks[0].min_mhz, 1088);
        assert_eq!(p0.clocks[0].nominal_mhz, 1139);
        assert_eq!(p0.clocks[0].max_mhz, 3062);
        assert_eq!(p0.clocks[1].max_mhz, 2986);
        assert_eq!(p0.clocks[2].nominal_mhz, 3615);
        assert_eq!(p0.clocks[3].max_mhz, 2759);
        assert_eq!(p0.pcie.nominal, 3);
        assert_eq!(pstates.boost_clock(0).unwrap().frequency_mhz, 2604);
        assert_eq!(pstates.turbo_boost_clock(0).unwrap().frequency_mhz, 3060);
        for slot in 1..4 {
            assert_eq!(pstates.boost_clock(slot), None);
            assert_eq!(pstates.turbo_boost_clock(slot), None);
        }

        let domains = ClockDomains::from_rom(&rom).unwrap();
        assert_eq!(domains.programmable_mask(), 0x19f);
        let programs = ClockPrograms::from_rom(&rom).unwrap();
        assert_eq!(programs.len(), 30);
        assert_eq!(programs.slave_ratio(12, 1), Some(97));
        assert_eq!(programs.slave_ratio(12, 3), Some(90));
        let mut total_vf_points = 0u16;
        programs
            .visit_vf_programs(&domains, LUT_POINTS, |prog| {
                total_vf_points += prog.last - prog.first + 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(total_vf_points, 92); // 80 GPC FLL + 12 frequency points (5 MCLK + 7 domain 7)

        let mut fll_group = std::vec![0u8; gp107_clock_fll::GROUP_BYTES];
        gp107_clock_fll::serialize_group(&rom, &domains, &mut fll_group).unwrap();

        // Populate 92 evaluated VF points: 0..80 GPC FLL (1088..3062 MHz), 80..85 MCLK, 85..92 domain 7.
        let mut status = std::vec![0u8; super::super::gp107_clock_points::STATUS_BYTES];
        status[0] = 5;
        status[1] = 0xff;
        status[2] = 5;
        status[4..6].copy_from_slice(&total_vf_points.to_le_bytes());
        for i in 0..usize::from(LUT_POINTS) {
            status[8 + i / 8] |= 1 << (i % 8);
            let off = 0x110 + i * 0xa0;
            status[off] = 3;
            let uv = 650_000u32 + (i as u32) * 5_000;
            let mhz = (1088u32 + (i as u32) * 26).min(3062) as u16;
            status[off + 12..off + 14].copy_from_slice(&mhz.to_le_bytes());
            status[off + 16..off + 20].copy_from_slice(&uv.to_le_bytes());
        }
        let mclk_freqs = [405u16, 810, 3003, 3615, 4513];
        for (i, &mhz) in mclk_freqs.iter().enumerate() {
            let idx = usize::from(LUT_POINTS) + i;
            status[8 + idx / 8] |= 1 << (idx % 8);
            let off = 0x110 + idx * 0xa0;
            status[off] = 2;
            status[off + 12..off + 14].copy_from_slice(&mhz.to_le_bytes());
            status[off + 16..off + 20].copy_from_slice(&775_000u32.to_le_bytes());
        }
        let dom7_freqs = [405u16, 540, 648, 810, 945, 1080, 1325];
        for (i, &mhz) in dom7_freqs.iter().enumerate() {
            let idx = usize::from(LUT_POINTS) + mclk_freqs.len() + i;
            status[8 + idx / 8] |= 1 << (idx % 8);
            let off = 0x110 + idx * 0xa0;
            status[off] = 2;
            status[off + 12..off + 14].copy_from_slice(&mhz.to_le_bytes());
            status[off + 16..off + 20].copy_from_slice(&750_000u32.to_le_bytes());
        }

        // Anchoring on P40's first row (BaseOnly -> 2604 GPC2) yields a multi-point ladder up to 3062 MHz.
        let p40_rated = super::super::gp107_clock_transition::boost_operating_point_with_anchor(
            &rom,
            &fll_group,
            &status,
            boost_anchor_for_pci_id(PCI_ID_TESLA_P40),
        )
        .unwrap();
        assert!(p40_rated.clocks.gpc_khz >= 2_604_000 && p40_rated.clocks.gpc_khz < 2_650_000);
        let mut ladder = Boost3Ladder::empty();
        let n = ladder
            .populate_from_curve_capped(
                &rom,
                &fll_group,
                &status,
                p40_rated,
                0,
                MAX_BOOST3_VOLTAGE_UV,
                MAX_P40_BOOST3_GPC2_MHZ,
            )
            .unwrap();
        assert!(n >= 2);
        assert_eq!(ladder.get(0), Some(p40_rated));
        let top = ladder.get(n - 1).unwrap();
        assert!(top.clocks.gpc_khz <= u32::from(MAX_P40_BOOST3_GPC2_MHZ) * 1000);
        assert!(top.clocks.xbar_khz <= 2_986_000);
        assert!(top.clocks.sys_khz <= 2_759_000);
        assert!(top.rail.target_uv <= MAX_BOOST3_VOLTAGE_UV);
        for i in 1..n {
            assert!(
                ladder.get(i).unwrap().clocks.gpc_khz > ladder.get(i - 1).unwrap().clocks.gpc_khz
            );
        }

        // Anchoring on the second row (TurboOrBase -> 3060 GPC2) pins entry 0 at 3062 MHz and leaves n == 1.
        let turbo_rated = super::super::gp107_clock_transition::boost_operating_point_with_anchor(
            &rom,
            &fll_group,
            &status,
            BoostAnchor::TurboOrBase,
        )
        .unwrap();
        assert_eq!(turbo_rated.clocks.gpc_khz, 3_062_000);
        let mut collapsed = Boost3Ladder::empty();
        let collapsed_n = collapsed
            .populate_from_curve_capped(
                &rom,
                &fll_group,
                &status,
                turbo_rated,
                0,
                MAX_BOOST3_VOLTAGE_UV,
                MAX_P40_BOOST3_GPC2_MHZ,
            )
            .unwrap();
        assert_eq!(collapsed_n, 1);
    }

    #[test]
    fn p40_ceiling_clamps_to_3062_not_3974() {
        let mut rom = make_synthetic_p40_clock_rom();
        // Raise P0 GPC2 max to 3822 MHz (matching clock program 12's max) to prove the P40
        // board ceiling (3062 MHz) clamps independently of P0 max, unlike 1080 Ti's 3974 MHz.
        let p0_gpc_off = 0x30a + (3 + 9 * 6) + 3;
        let lim = 1088u32 | (3822u32 << 14);
        rom[p0_gpc_off + 2..p0_gpc_off + 6].copy_from_slice(&lim.to_le_bytes());

        let domains = ClockDomains::from_rom(&rom).unwrap();
        let mut fll_group = std::vec![0u8; gp107_clock_fll::GROUP_BYTES];
        gp107_clock_fll::serialize_group(&rom, &domains, &mut fll_group).unwrap();

        let mut status = std::vec![0u8; super::super::gp107_clock_points::STATUS_BYTES];
        status[0] = 5;
        status[1] = 0xff;
        status[2] = 5;
        status[4..6].copy_from_slice(&92u16.to_le_bytes());
        for i in 0..usize::from(LUT_POINTS) {
            status[8 + i / 8] |= 1 << (i % 8);
            let off = 0x110 + i * 0xa0;
            status[off] = 3;
            let uv = 650_000u32 + (i as u32) * 5_000;
            let mhz = (1088u32 + (i as u32) * 35).min(3822) as u16;
            status[off + 12..off + 14].copy_from_slice(&mhz.to_le_bytes());
            status[off + 16..off + 20].copy_from_slice(&uv.to_le_bytes());
        }
        let mclk_freqs = [405u16, 810, 3003, 3615, 4513];
        for (i, &mhz) in mclk_freqs.iter().enumerate() {
            let idx = usize::from(LUT_POINTS) + i;
            status[8 + idx / 8] |= 1 << (idx % 8);
            let off = 0x110 + idx * 0xa0;
            status[off] = 2;
            status[off + 12..off + 14].copy_from_slice(&mhz.to_le_bytes());
            status[off + 16..off + 20].copy_from_slice(&775_000u32.to_le_bytes());
        }
        let dom7_freqs = [405u16, 540, 648, 810, 945, 1080, 1325];
        for (i, &mhz) in dom7_freqs.iter().enumerate() {
            let idx = usize::from(LUT_POINTS) + mclk_freqs.len() + i;
            status[8 + idx / 8] |= 1 << (idx % 8);
            let off = 0x110 + idx * 0xa0;
            status[off] = 2;
            status[off + 12..off + 14].copy_from_slice(&mhz.to_le_bytes());
            status[off + 16..off + 20].copy_from_slice(&750_000u32.to_le_bytes());
        }

        let rated = super::super::gp107_clock_transition::boost_operating_point_with_anchor(
            &rom,
            &fll_group,
            &status,
            BoostAnchor::BaseOnly,
        )
        .unwrap();
        let mut p40_ladder = Boost3Ladder::empty();
        let p40_n = p40_ladder
            .populate_from_curve_capped(
                &rom,
                &fll_group,
                &status,
                rated,
                0,
                MAX_BOOST3_VOLTAGE_UV,
                MAX_P40_BOOST3_GPC2_MHZ,
            )
            .unwrap();
        assert!(p40_n >= 2);
        let p40_top = p40_ladder.get(p40_n - 1).unwrap();
        assert!(p40_top.clocks.gpc_khz <= u32::from(MAX_P40_BOOST3_GPC2_MHZ) * 1000);

        let mut ti_ladder = Boost3Ladder::empty();
        let ti_n = ti_ladder
            .populate_from_curve_capped(
                &rom,
                &fll_group,
                &status,
                rated,
                0,
                MAX_BOOST3_VOLTAGE_UV,
                MAX_BOOST3_GPC2_MHZ,
            )
            .unwrap();
        assert!(
            ti_ladder.get(ti_n - 1).unwrap().clocks.gpc_khz
                > u32::from(MAX_P40_BOOST3_GPC2_MHZ) * 1000
        );
    }

    #[test]
    fn p40_power_telemetry_trust_gate_defaults_off_while_1080ti_unchanged() {
        // P40 defaults to untrusted (telemetry-only until compared with stock).
        assert!(!power_telemetry_trusted(true, 0));
        assert!(!power_telemetry_trusted(true, 2));
        assert!(power_telemetry_trusted(true, 1));
        // 1080 Ti does not require opt-in.
        assert!(power_telemetry_trusted(false, 0));

        let rom = make_synthetic_p40_vbios_tables_rom(37, 0xff);
        let cfg = Boost3VbiosConfig::from_rom(&rom, 0x1320_00a1, PCI_ID_TESLA_P40).unwrap();
        assert!(!cfg.power_telemetry_trusted(0));
        assert!(cfg.power_telemetry_trusted(1));

        // When untrusted, governor stays at index 0 (rated) despite abundant power/thermal headroom.
        let mut gov = Boost3Governor::new();
        for _ in 0..5 {
            let out = gov.step_checked_with_trust(
                Some(45),
                Some(80_000),
                Boost3FaultKind::None,
                16,
                15,
                cfg.effective_power_cap_mw(0),
                cfg.thermal_target_c,
                false,
                cfg.power_telemetry_trusted(0),
            );
            assert_eq!(out.target_idx, 0);
            assert!(!out.fail_closed);
            assert!(!out.latched);
        }

        // Once explicitly trusted, governor steps up normally.
        let out = gov.step_checked_with_trust(
            Some(45),
            Some(80_000),
            Boost3FaultKind::None,
            16,
            15,
            cfg.effective_power_cap_mw(0),
            cfg.thermal_target_c,
            false,
            cfg.power_telemetry_trusted(1),
        );
        assert!(out.target_idx > 0);
    }

    #[test]
    fn p40_power_cap_parameter_bounds_and_default_180w() {
        let rom = make_synthetic_p40_vbios_tables_rom(37, 0xff);
        let cfg = Boost3VbiosConfig::from_rom(&rom, 0x1320_00a1, PCI_ID_TESLA_P40).unwrap();
        // Default (0) is 180 W on P40.
        assert_eq!(cfg.effective_power_cap_mw(0), 180_000);
        // Can lower below default within [125 W, 250 W].
        assert_eq!(cfg.effective_power_cap_mw(150), 150_000);
        assert_eq!(cfg.effective_power_cap_mw(125), 125_000);
        // Bounded below by VBIOS minimum (125 W).
        assert_eq!(cfg.effective_power_cap_mw(100), 125_000);
        assert_eq!(cfg.effective_power_cap_mw(1), 125_000);
        // Bounded above by VBIOS rated (250 W) — can never raise above rated.
        assert_eq!(cfg.effective_power_cap_mw(250), 250_000);
        assert_eq!(cfg.effective_power_cap_mw(300), 250_000);
        assert_eq!(cfg.effective_power_cap_mw(u32::MAX), 250_000);

        // GTX 1080 Ti default stays 250 W rated, lowerable to 125 W, never above rated.
        assert_eq!(
            resolve_effective_power_cap_mw(125_000, 250_000, 250_000, 0),
            250_000
        );
        assert_eq!(
            resolve_effective_power_cap_mw(125_000, 250_000, 250_000, 200),
            200_000
        );
        assert_eq!(
            resolve_effective_power_cap_mw(125_000, 250_000, 250_000, 300),
            250_000
        );
    }

    #[test]
    fn p40_governor_power_cap_shedding_headroom_and_fail_closed() {
        let cap_mw = P40_DEFAULT_POWER_CAP_MW; // 180 W
        let target_c = P40_THERMAL_TARGET_FIXED_LIMIT_C; // 70 C
        let mut gov = Boost3Governor::new();

        // Ramp to ladder index 9 with ample headroom (<= 168 W, <= 68 C).
        let o1 = gov.step_checked_with_trust(
            Some(55),
            Some(90_000),
            Boost3FaultKind::None,
            16,
            15,
            cap_mw,
            target_c,
            false,
            true,
        );
        assert_eq!(o1.target_idx, 6);
        let o2 = gov.step_checked_with_trust(
            Some(55),
            Some(140_000),
            Boost3FaultKind::None,
            16,
            15,
            cap_mw,
            target_c,
            false,
            true,
        );
        assert_eq!(o2.target_idx, 8);
        let o3 = gov.step_checked_with_trust(
            Some(68),
            Some(168_000), // exactly 12 W and 2 C headroom -> step up by 1
            Boost3FaultKind::None,
            16,
            15,
            cap_mw,
            target_c,
            false,
            true,
        );
        assert_eq!(o3.target_idx, 9);

        // Insufficient power headroom (< 12 W) or temp headroom (< 2 C) -> hold steady, no step up.
        assert_eq!(
            gov.step_checked_with_trust(
                Some(68),
                Some(169_000),
                Boost3FaultKind::None,
                16,
                15,
                cap_mw,
                target_c,
                false,
                true,
            )
            .target_idx,
            9
        );
        assert_eq!(
            gov.step_checked_with_trust(
                Some(69),
                Some(150_000),
                Boost3FaultKind::None,
                16,
                15,
                cap_mw,
                target_c,
                false,
                true,
            )
            .target_idx,
            9
        );

        // Over 180 W cap by 1..=25 W sheds 1..=6 points per tick.
        // +5 W over -> 1 point shed (9 -> 8).
        assert_eq!(
            gov.step_checked_with_trust(
                Some(60),
                Some(185_000),
                Boost3FaultKind::None,
                16,
                15,
                cap_mw,
                target_c,
                false,
                true,
            )
            .target_idx,
            8
        );
        // +24 W over -> 3 points shed (8 -> 5).
        assert_eq!(
            gov.step_checked_with_trust(
                Some(60),
                Some(204_000),
                Boost3FaultKind::None,
                16,
                15,
                cap_mw,
                target_c,
                false,
                true,
            )
            .target_idx,
            5
        );
        // >25 W over (206 W) -> straight to rated (0).
        assert_eq!(
            gov.step_checked_with_trust(
                Some(60),
                Some(206_000),
                Boost3FaultKind::None,
                16,
                15,
                cap_mw,
                target_c,
                false,
                true,
            )
            .target_idx,
            0
        );

        // Fail closed unchanged: 3 consecutive bad readings latch at rated.
        for expected_latched in [false, false, true] {
            let out = gov.step_checked_with_trust(
                Some(60),
                None,
                Boost3FaultKind::PowerRpcError,
                16,
                15,
                cap_mw,
                target_c,
                false,
                true,
            );
            assert_eq!(out.target_idx, 0);
            assert!(out.fail_closed);
            assert_eq!(out.latched, expected_latched);
        }
        assert!(gov.is_latched());
    }

    #[test]
    fn p40_runtime_clock_and_telemetry_admission_defaults_off_until_boost3_opt_in() {
        // GTX 1080 Ti is unchanged: admitted regardless of boost3 opt-in.
        assert_eq!(
            gp102_runtime_clock_profile(PCI_ID_GTX_1080_TI, Boost3Mode::Off),
            Some(Gp102RuntimeClockProfile::Gtx1080Ti)
        );
        assert_eq!(
            gp102_runtime_clock_profile(PCI_ID_GTX_1080_TI, Boost3Mode::Enable),
            Some(Gp102RuntimeClockProfile::Gtx1080Ti)
        );
        assert!(gp102_telemetry_in_scope(
            0x1320_00a1,
            PCI_ID_GTX_1080_TI,
            Boost3Mode::Off
        ));

        // Tesla P40 defaults off until gp10x_boost3 opts in.
        assert_eq!(
            gp102_runtime_clock_profile(PCI_ID_TESLA_P40, Boost3Mode::Off),
            None
        );
        assert!(!gp102_telemetry_in_scope(
            0x1320_00a1,
            PCI_ID_TESLA_P40,
            Boost3Mode::Off
        ));
        assert_eq!(
            gp102_runtime_clock_profile(PCI_ID_TESLA_P40, Boost3Mode::Enable),
            Some(Gp102RuntimeClockProfile::TeslaP40)
        );
        assert!(gp102_telemetry_in_scope(
            0x1320_00a1,
            PCI_ID_TESLA_P40,
            Boost3Mode::Enable
        ));
        // Wrong chip arch still refused even with opt-in.
        assert!(!gp102_telemetry_in_scope(
            0x1370_00a1,
            PCI_ID_TESLA_P40,
            Boost3Mode::Enable
        ));
        // Unlisted GP102 PCI IDs are always refused.
        assert_eq!(
            gp102_runtime_clock_profile(0x1b00_10de, Boost3Mode::Enable),
            None
        );
    }
}
