//! PCIe Gen1–Gen5 Link Speed Switching & ASPM Controller (`OBJBIF`).
//!
//! Implements GV100–Blackwell XVE/XP PCIe link status inspection, dynamic Gen1–Gen5
//! target link speed programming, and ASPM L0s/L1 control (`RMEnableASPMAtLoad`,
//! `RMDisableGpuASPMFlags`, `RMBifAggressiveAspm`, `RMAspmL1War3729821`).

use crate::gpu::registers::RegisterIo;
use nv_rs_abi::NvStatus;

/// `NV_PBUS_PCIE_CAP` (Nouveau `nvkm/subdev/pci/gf100.c:36-60`: bit 0 = PCIe gen2+, bit 7 = full-speed cap).
pub const NV_PBUS_PCIE_CAP: u32 = 0x0002_241c;
/// `NV_XVE_LINK_CAPABILITIES` (PCIe capability Link Capabilities mirrored in BAR0; `[3:0]` = max speed).
pub const NV_XVE_LINK_CAPABILITIES: u32 = 0x0008_8084;
/// `NV_XVE_LINK_CONTROL_STATUS` (PCIe capability Link Control/Status mirrored in BAR0).
pub const NV_XVE_LINK_CONTROL_STATUS: u32 = 0x0008_8088;
/// `NV_XVE_LINK_CONTROL_STATUS_2` (Target Link Speed in bits `[3:0]`).
pub const NV_XVE_LINK_CONTROL_STATUS_2: u32 = 0x0008_80a8;
/// `NV_XVE_PRIV_XV_0` (ASPM CYAs / L0s & L1 hardware disables).
pub const NV_XVE_PRIV_XV_0: u32 = 0x0008_8150;
/// `NV_XP_DL_CYA_1` (`gv100_link.rs:62-63`: bit 2 set while XP LTSSM speed switch is in flight).
pub const NV_XP_DL_CYA_1: u32 = 0x0008_b8c0;
/// `NV_XP_PL_LINK_CONFIG_0(0)` (Kepler–Volta XP physical-layer speed/width & LTSSM directive;
/// Nouveau `nvkm/subdev/pci/gk104.c:127-147`, `gv100_link.rs:68-142`).
pub const NV_XP_PL_LINK_CONFIG_0: u32 = 0x0008_c040;
/// `NV_XP_DL_MGR_0` (Nouveau `nvkm/subdev/pci/gk104.c:29,62,114`: bit 2 = gen2+, `[17:16]` = cap, `[21:20]` = hw max).
pub const NV_XP_DL_MGR_0: u32 = 0x0008_c1c0;

pub const LINK_CTRL_RETRAIN_BIT: u32 = 1 << 5;
pub const LINK_STATUS_TRAINING_BIT: u32 = 1 << 27;
pub const LINK_CTRL_ASPM_MASK: u32 = 0x3;
/// `NV_XVE_PRIV_XV_0` bits `[8:7]`: mask ASPM L0s/L1 while switching PCIe link rate (`gv100_link.rs:58-61`).
pub const XVE_PRIV_XV_0_CYA_ASPM_MASK: u32 = 0x180;
pub const XP_DL_CYA_1_SPEED_CHANGE_BIT: u32 = 1 << 2;
pub const XP_LINK_CONFIG_DIRECTIVE_MASK: u32 = 0x1f;
pub const XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED: u32 = 0x1;
pub const XP_LINK_CONFIG_MAX_LINK_RATE_MASK: u32 = 0x000c_0000;
pub const XP_LINK_CONFIG_TARGET_WIDTH_MASK: u32 = 0x0070_0000;
pub const PBUS_PCIE_CAP_GEN2_FULL_MASK: u32 = 0x81;

/// Standard PCIe link generations (encoded 1..=5 in `LINK_STATUS[19:16]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum PcieSpeed {
    Gen1 = 1,
    Gen2 = 2,
    Gen3 = 3,
    Gen4 = 4,
    Gen5 = 5,
}

impl PcieSpeed {
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Gen1),
            2 => Some(Self::Gen2),
            3 => Some(Self::Gen3),
            4 => Some(Self::Gen4),
            5 => Some(Self::Gen5),
            _ => None,
        }
    }

    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::Gen1),
            2 => Some(Self::Gen2),
            3 => Some(Self::Gen3),
            4 => Some(Self::Gen4),
            5 => Some(Self::Gen5),
            _ => None,
        }
    }

    pub const fn gts(self) -> u8 {
        match self {
            Self::Gen1 => 2, // 2.5 GT/s
            Self::Gen2 => 5,
            Self::Gen3 => 8,
            Self::Gen4 => 16,
            Self::Gen5 => 32,
        }
    }
}

/// Resolves the upstream root port / bridge maximum supported PCIe generation (`PCI_EXP_LNKCAP_SLS`),
/// falling back to `fallback` when no upstream PCIe bridge is present (e.g. a virtualized root bus).
#[inline]
pub const fn resolve_upstream_max_speed(upstream_raw: u32, fallback: PcieSpeed) -> PcieSpeed {
    if upstream_raw == 6 {
        PcieSpeed::Gen5
    } else if upstream_raw >= 1 && upstream_raw <= 5 {
        match PcieSpeed::from_raw(upstream_raw as u8) {
            Some(s) => s,
            None => fallback,
        }
    } else {
        fallback
    }
}

pub const PCIE_GEN_NO_TOUCH: u32 = u32::MAX;
/// Upstream bridge `PCI_EXP_LNKCTL2.TLS` could not be read before an explicit upshift (`NV_ERR_INVALID_READ`).
pub const XP_ERR_BRIDGE_TLS_READ: NvStatus = NvStatus(0x42);

/// Resolves the effective `force_pcie_gen` setting for `(domain, bus, dev, func)`:
/// returns a matching entry from `force_pcie_gen_map` (including explicit `0` to disable on
/// a specific GPU/riser), otherwise falls back to the global `force_pcie_gen` parameter (#168).
#[inline]
pub fn effective_pcie_gen_for_bdf(
    global_gen: u32,
    map_spec: &[u8],
    domain: u16,
    bus: u8,
    dev: u8,
    func: u8,
) -> u32 {
    if !map_spec.is_empty() {
        if let Some(val) =
            crate::gpu::hbm_clock::parse_bdf_clock_override_bytes(map_spec, domain, bus, dev, func)
        {
            return if val == 0 { PCIE_GEN_NO_TOUCH } else { val };
        }
    }
    global_gen
}

/// Applies an opt-in PCIe link-speed override with upstream bridge coordination:
/// - Validates `req_gen` in `u32` before narrowing (rejecting out-of-range values like `258`).
/// - Clamps to `min(device_max, upstream_max)`.
/// - Saves the upstream bridge's original `PCI_EXP_LNKCTL2_TLS` before raising it, and
///   restores the saved upstream target if link retraining fails.
pub fn apply_pcie_gen_override_with_upstream<R: RegisterIo>(
    req_gen: u32,
    device_max: PcieSpeed,
    upstream_raw: u32,
    get_upstream_tls: impl FnOnce() -> u32,
    mut set_upstream_tls: impl FnMut(u32) -> i32,
    io: &mut R,
    delay_us: impl FnMut(u32),
) -> Option<(PcieSpeed, PcieSpeed, PcieSpeed)> {
    let requested = PcieSpeed::from_u32(req_gen)?;
    if requested < PcieSpeed::Gen2 {
        return None;
    }
    let upstream_max = resolve_upstream_max_speed(upstream_raw, device_max);
    let effective = requested.min(device_max).min(upstream_max);
    if effective < PcieSpeed::Gen2 {
        return None;
    }
    let bif = PcieBifState::new(device_max);
    let before = bif.read_link_status(io).ok()?.speed;
    if before >= effective {
        return Some((before, effective, before));
    }
    let prev_upstream = get_upstream_tls();
    let _ = set_upstream_tls(effective as u32);
    match bif.force_link_speed_with_retrain(io, requested, upstream_max, delay_us) {
        Ok((before, after)) => Some((before, effective, after)),
        Err(_) => {
            if (1..=6).contains(&prev_upstream) && prev_upstream != effective as u32 {
                let _ = set_upstream_tls(prev_upstream);
            }
            None
        }
    }
}

/// Result of an XP physical-layer PCIe link speed transition (`NV_XP_PL_LINK_CONFIG_0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XpLinkSwitchOutcome {
    pub before: PcieSpeed,
    pub target: PcieSpeed,
    pub after: PcieSpeed,
    pub width: u8,
    pub before_width: u8,
    pub changed: bool,
    pub saved_upstream_tls: Option<u32>,
    pub saved_registers: Option<[u32; 3]>,
    pub pending_controls: Option<[u32; 2]>,
}

/// Encodes `NV_XP_PL_LINK_CONFIG_0[19:18]` (`MAX_LINK_RATE`) for Gen1–Gen3
/// (Nouveau `nvkm/subdev/pci/gk104.c:132-143`, `gv100_link.rs:76-82`).
pub const fn xp_rate_bits(speed: PcieSpeed) -> Option<u32> {
    match speed {
        PcieSpeed::Gen1 => Some(0x0008_0000),
        PcieSpeed::Gen2 => Some(0x0004_0000),
        PcieSpeed::Gen3 => Some(0x0000_0000),
        PcieSpeed::Gen4 | PcieSpeed::Gen5 => None,
    }
}

/// Encodes `NV_XP_PL_LINK_CONFIG_0[22:20]` (`TARGET_LINK_WIDTH`) for standard PCIe widths
/// (`gv100_link.rs:83-91`).
pub const fn xp_width_bits(lanes: u8) -> Option<u32> {
    match lanes {
        1 => Some(0x0070_0000),
        2 => Some(0x0060_0000),
        4 => Some(0x0050_0000),
        8 => Some(0x0040_0000),
        16 => Some(0x0000_0000),
        _ => None,
    }
}

/// Decodes maximum XP-supported PCIe speed from `NV_XP_DL_MGR_0` (`0x8c1c0`) and
/// `NV_PBUS_PCIE_CAP` (`0x2241c`), matching Nouveau `nvkm/subdev/pci/{gk104,gf100}.c`.
pub fn decode_xp_max_speed(dl_mgr_0: u32, pbus_cap: u32) -> PcieSpeed {
    if dl_mgr_0 == u32::MAX || pbus_cap == u32::MAX {
        return PcieSpeed::Gen1;
    }
    if (pbus_cap & PBUS_PCIE_CAP_GEN2_FULL_MASK) != PBUS_PCIE_CAP_GEN2_FULL_MASK
        || (dl_mgr_0 & 0x4) == 0
    {
        return PcieSpeed::Gen1;
    }
    let hw_max = match (dl_mgr_0 >> 20) & 0x3 {
        0 => PcieSpeed::Gen3,
        1 => PcieSpeed::Gen2,
        _ => PcieSpeed::Gen1,
    };
    let adv_cap = match (dl_mgr_0 >> 16) & 0x3 {
        3 => PcieSpeed::Gen3,
        2 => PcieSpeed::Gen2,
        _ => PcieSpeed::Gen1,
    };
    hw_max.min(adv_cap)
}

/// Applies a pre-GSP (Kepler/Maxwell/Pascal/Volta XP-block) PCIe link-speed transition via
/// `NV_XP_PL_LINK_CONFIG_0` (`0x8c040`), integrating `#168`'s `force_pcie_gen` /
/// `force_pcie_gen_map`, upstream bridge `LNKCAP` clamping, and `LNKCTL2` save/restore.
///
/// - `req_gen == 0` with `auto_max == false`: untouched (`Ok(None)`, zero MMIO/bridge writes).
/// - `req_gen == 0` with `auto_max == true`: negotiates up to the intersection of hardware and
///   BIOS caps (`device_max`, `xve_lnkcap`, `upstream_max`, `xp_cap`, `xve_lnkctl2`, and
///   upstream `LNKCTL2.TLS`) without modifying upstream bridge `LNKCTL2` or downshifting.
///   Preflight refusals before any XP register write (unreadable bridge/XP capability probes
///   or a pre-existing busy directive) skip the optimization (`Ok(None)`) after verifying the
///   live link is healthy; hardware loss or invalid live link state still returns `Err`.
/// - `req_gen == 1`: explicit Gen1 pin (no upstream `LNKCTL2` write; zero MMIO writes if already
///   Gen1; downshifts via XP if currently faster).
/// - `req_gen in 2..=5`: explicit `#168` override clamped to hardware caps (`Gen3`, `device_max`,
///   `xve_lnkcap`, `upstream_max`, `xp_cap`); raises upstream bridge `LNKCTL2.TLS` only when
///   lower than `target`, restoring it if XP training fails or on teardown.
/// - `req_gen == PCIE_GEN_NO_TOUCH`: explicit per-device opt-out, untouched.
/// - Other `req_gen > 5`: rejected (`Err(NvStatus(0x1f))`) without touching hardware.
#[allow(clippy::too_many_arguments)]
pub fn apply_xp_pcie_gen_override_with_upstream<R: RegisterIo>(
    req_gen: u32,
    auto_max: bool,
    device_max: PcieSpeed,
    upstream_raw: u32,
    get_upstream_tls: impl FnOnce() -> u32,
    mut set_upstream_tls: impl FnMut(u32) -> i32,
    io: &mut R,
    mut delay_us: impl FnMut(u32),
    recovery: &mut Option<XpLinkSwitchOutcome>,
) -> Result<Option<XpLinkSwitchOutcome>, NvStatus> {
    if req_gen == PCIE_GEN_NO_TOUCH || (req_gen == 0 && !auto_max) {
        return Ok(None);
    }
    if req_gen > 5 {
        return Err(NvStatus(0x1f)); // NV_ERR_INVALID_ARGUMENT
    }
    if req_gen != 1 && upstream_raw != 0 {
        if upstream_raw == 1 {
            return Ok(None);
        }
        if !(2..=6).contains(&upstream_raw) {
            if req_gen == 0 {
                read_live_link_status(io)?;
                return Ok(None);
            }
            return Err(NvStatus(0x5b));
        }
    }
    let mut get_upstream_tls = Some(get_upstream_tls);
    let auto_upstream_tls = if req_gen == 0 {
        let tls = get_upstream_tls.take().unwrap()();
        if tls != 0 && !(1..=6).contains(&tls) {
            read_live_link_status(io)?;
            return Ok(None);
        }
        Some(tls)
    } else {
        None
    };
    let allow_skip = req_gen == 0;
    let initial_cfg = match wait_xp_idle(io, &mut delay_us) {
        Ok(cfg) => cfg,
        Err(err) => {
            if allow_skip {
                read_live_link_status(io)?;
                return Ok(None);
            }
            return Err(err);
        }
    };
    let (before, width) = read_live_link_status(io)?;
    let Some(xve_lnkcap) = read_xp_probe_reg(io, NV_XVE_LINK_CAPABILITIES, allow_skip)? else {
        return Ok(None);
    };
    let Some(xve_lnkctl2) = read_xp_probe_reg(io, NV_XVE_LINK_CONTROL_STATUS_2, allow_skip)? else {
        return Ok(None);
    };
    let Some(dl_mgr_0) = read_xp_probe_reg(io, NV_XP_DL_MGR_0, allow_skip)? else {
        return Ok(None);
    };
    let Some(pbus_cap) = read_xp_probe_reg(io, NV_PBUS_PCIE_CAP, allow_skip)? else {
        return Ok(None);
    };
    let upstream_max = resolve_upstream_max_speed(upstream_raw, device_max);
    let ep_cap = PcieSpeed::from_raw((xve_lnkcap & 0xf) as u8).unwrap_or(PcieSpeed::Gen1);
    let xp_cap = decode_xp_max_speed(dl_mgr_0, pbus_cap);
    let hw_ceiling = PcieSpeed::Gen3
        .min(device_max)
        .min(ep_cap)
        .min(upstream_max)
        .min(xp_cap);
    let bif = PcieBifState::new(device_max.min(PcieSpeed::Gen3));

    let prev_upstream = match auto_upstream_tls {
        Some(tls) => tls,
        None => get_upstream_tls.take().unwrap()(),
    };
    let target = if req_gen == 0 {
        let xve_tls = PcieSpeed::from_raw((xve_lnkctl2 & 0xf) as u8).unwrap_or(PcieSpeed::Gen1);
        hw_ceiling
            .min(xve_tls)
            .min(resolve_upstream_max_speed(prev_upstream, hw_ceiling))
            .max(before)
    } else {
        PcieSpeed::from_u32(req_gen)
            .ok_or(NvStatus(0x1f))?
            .min(hw_ceiling)
    };
    if before == target {
        return Ok(Some(XpLinkSwitchOutcome {
            before,
            target,
            after: before,
            width,
            before_width: width,
            changed: false,
            saved_upstream_tls: None,
            saved_registers: None,
            pending_controls: None,
        }));
    }
    let bridge_tls_unreadable = req_gen != 0
        && (upstream_raw != 0 || prev_upstream != 0)
        && !(1..=6).contains(&prev_upstream);
    if before < target && bridge_tls_unreadable {
        return Err(XP_ERR_BRIDGE_TLS_READ);
    }

    let Some(saved_xv0) = read_xp_probe_reg(io, NV_XVE_PRIV_XV_0, allow_skip)? else {
        return Ok(None);
    };
    let Some(saved_b8c0) = read_xp_probe_reg(io, NV_XP_DL_CYA_1, allow_skip)? else {
        return Ok(None);
    };
    let registers = [initial_cfg, saved_xv0, saved_b8c0];
    let mut saved = XpLinkSwitchOutcome {
        before,
        target,
        after: before,
        width,
        before_width: width,
        changed: true,
        saved_upstream_tls: None,
        saved_registers: Some(registers),
        pending_controls: None,
    };
    if req_gen != 0
        && before < target
        && (1..=6).contains(&prev_upstream)
        && prev_upstream < target as u32
    {
        saved.saved_upstream_tls = Some(prev_upstream);
        *recovery = Some(saved);
        if set_upstream_tls(target as u32) != 0 {
            if set_upstream_tls(prev_upstream) == 0 {
                *recovery = None;
            }
            return Err(NvStatus(0x5b));
        }
    }
    let direction_policy = if req_gen == 0 {
        XpDirectionPolicy::NoDownshift
    } else if bridge_tls_unreadable {
        XpDirectionPolicy::RefuseUpshift(XP_ERR_BRIDGE_TLS_READ)
    } else {
        XpDirectionPolicy::Any
    };
    match bif.switch_xp_link_with_pending(
        io,
        target,
        None,
        direction_policy,
        &mut delay_us,
        Some(&mut saved.pending_controls),
    ) {
        Ok(mut out) => {
            if !out.changed && saved.saved_upstream_tls.is_none() {
                *recovery = None;
                return Ok(Some(out));
            }
            if saved.saved_upstream_tls.is_some() {
                out.before = saved.before;
                out.before_width = saved.before_width;
            }
            out.changed = out.after != out.before
                || out.width != out.before_width
                || saved.saved_upstream_tls.is_some();
            out.saved_upstream_tls = saved.saved_upstream_tls;
            out.saved_registers = saved.saved_registers;
            out.pending_controls = None;
            *recovery = Some(out);
            Ok(Some(out))
        }
        Err(err) => {
            if saved.saved_upstream_tls.is_none() {
                match err {
                    XpSwitchErr::PreflightRefusal(status) => {
                        *recovery = None;
                        if allow_skip {
                            read_live_link_status(io)?;
                            return Ok(None);
                        }
                        return Err(status);
                    }
                    XpSwitchErr::PreWrite(status) => {
                        *recovery = None;
                        return Err(status);
                    }
                    XpSwitchErr::PostWrite(_) => {}
                }
            }
            *recovery = Some(saved);
            if let Some(prev) = saved.saved_upstream_tls {
                if set_upstream_tls(prev) != 0 {
                    return Err(NvStatus(0x5b));
                }
            }
            Err(err.status())
        }
    }
}

/// Restores a previously changed XP PCIe link speed and any saved upstream bridge `LNKCTL2.TLS`.
pub fn restore_xp_pcie_link_with_upstream<R: RegisterIo>(
    saved: &mut XpLinkSwitchOutcome,
    device_max: PcieSpeed,
    mut set_upstream_tls: impl FnMut(u32) -> i32,
    io: &mut R,
    mut delay_us: impl FnMut(u32),
) -> Result<XpLinkSwitchOutcome, NvStatus> {
    let bif = PcieBifState::new(device_max.min(PcieSpeed::Gen3));
    let mut res_pending = saved.pending_controls;
    let res = bif
        .switch_xp_link_with_pending(
            io,
            saved.before,
            Some(saved.before_width),
            XpDirectionPolicy::Any,
            &mut delay_us,
            Some(&mut res_pending),
        )
        .map_err(XpSwitchErr::status);
    let mut cleanup = Ok(());
    if let Some([cfg, xv0, b8c0]) = saved.saved_registers {
        let [ctrl_xv0, ctrl_b8c0] = res_pending.unwrap_or([xv0, b8c0]);
        cleanup = wait_xp_idle(io, &mut delay_us).and_then(|_| {
            let cfg_restore = write_xp_verified(io, NV_XP_PL_LINK_CONFIG_0, cfg);
            let dl = write_xp_verified(io, NV_XP_DL_CYA_1, ctrl_b8c0);
            let aspm = write_xp_verified(io, NV_XVE_PRIV_XV_0, ctrl_xv0);
            if dl.is_err() || aspm.is_err() {
                res_pending.get_or_insert([ctrl_xv0, ctrl_b8c0]);
            } else {
                res_pending = None;
            }
            cfg_restore.and(dl).and(aspm)
        });
    } else if let Some([ctrl_xv0, ctrl_b8c0]) = res_pending {
        cleanup = wait_xp_idle(io, &mut delay_us).and_then(|_| {
            let dl = write_xp_verified(io, NV_XP_DL_CYA_1, ctrl_b8c0);
            let aspm = write_xp_verified(io, NV_XVE_PRIV_XV_0, ctrl_xv0);
            if dl.is_ok() && aspm.is_ok() {
                res_pending = None;
            }
            dl.and(aspm)
        });
    }
    saved.pending_controls = res_pending;
    let cleanup = cleanup.map_err(|err| {
        if err == NvStatus(0x65) && saved.pending_controls.is_some() {
            NvStatus::STATE_IN_USE
        } else {
            err
        }
    });
    if let Some(prev_tls) = saved.saved_upstream_tls {
        if set_upstream_tls(prev_tls) != 0 {
            return Err(NvStatus(0x5b));
        }
    }
    cleanup?;
    let out = res?;
    wait_xp_idle(io, &mut delay_us)?;
    let lcs = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
    if lcs == u32::MAX
        || (lcs >> 16) & 0xf != saved.before as u32
        || (lcs >> 20) & 0x3f != u32::from(saved.before_width)
    {
        return Err(NvStatus(0x65));
    }
    Ok(XpLinkSwitchOutcome {
        width: saved.before_width,
        pending_controls: None,
        ..out
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum XpDirectionPolicy {
    Any,
    NoDownshift,
    RefuseUpshift(NvStatus),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum XpSwitchErr {
    PreflightRefusal(NvStatus),
    PreWrite(NvStatus),
    PostWrite(NvStatus),
}

impl XpSwitchErr {
    fn status(self) -> NvStatus {
        match self {
            Self::PreflightRefusal(s) | Self::PreWrite(s) | Self::PostWrite(s) => s,
        }
    }
}

fn read_live_link_status(io: &mut impl RegisterIo) -> Result<(PcieSpeed, u8), NvStatus> {
    let lcs = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
    if lcs == u32::MAX {
        return Err(NvStatus(0x5b)); // NV_ERR_OPERATING_SYSTEM
    }
    let speed = PcieSpeed::from_raw(((lcs >> 16) & 0xf) as u8).ok_or(NvStatus(0x40))?;
    let width = ((lcs >> 20) & 0x3f) as u8;
    xp_width_bits(width).ok_or(NvStatus(0x40))?;
    Ok((speed, width))
}

fn read_xp_probe_reg<R: RegisterIo>(
    io: &mut R,
    reg: u32,
    allow_skip: bool,
) -> Result<Option<u32>, NvStatus> {
    let err = match io.read32(reg) {
        Ok(v) if v != u32::MAX => return Ok(Some(v)),
        Ok(_) => NvStatus(0x5b),
        Err(e) => e,
    };
    if !allow_skip {
        return Err(err);
    }
    read_live_link_status(io)?;
    Ok(None)
}

fn write_xp_verified(io: &mut impl RegisterIo, reg: u32, value: u32) -> Result<(), NvStatus> {
    io.write32(reg, value)?;
    if io.read32(reg)? != value {
        return Err(NvStatus(0x5b));
    }
    Ok(())
}

fn wait_xp_idle(io: &mut impl RegisterIo, delay_us: &mut impl FnMut(u32)) -> Result<u32, NvStatus> {
    for _ in 0..200 {
        let cfg = io.read32(NV_XP_PL_LINK_CONFIG_0)?;
        if cfg != u32::MAX && cfg & XP_LINK_CONFIG_DIRECTIVE_MASK == 0 {
            return Ok(cfg);
        }
        delay_us(50);
    }
    Err(NvStatus(0x65))
}

/// PCIe Active State Power Management (ASPM) mode (`LINK_CONTROL[1:0]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AspmMode {
    Disabled = 0,
    L0s = 1,
    L1 = 2,
    L0sL1 = 3,
}

/// Live PCIe link telemetry (`0x208018*` `NV2080_CTRL_CMD_BUS_GET_PCI_INFO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcieLinkStatus {
    pub speed: PcieSpeed,
    pub width: u8,
    pub aspm: AspmMode,
}

/// Per-GPU `OBJBIF` PCIe link & ASPM state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcieBifState {
    pub max_speed: PcieSpeed,
    pub aspm_l1_war_3729821: bool,
    pub disable_aspm_flags: u32,
}

impl Default for PcieBifState {
    fn default() -> Self {
        Self::new(PcieSpeed::Gen3)
    }
}

impl PcieBifState {
    pub const fn new(max_speed: PcieSpeed) -> Self {
        Self {
            max_speed,
            aspm_l1_war_3729821: false,
            disable_aspm_flags: 0,
        }
    }

    /// Reads current PCIe link speed, negotiated lane width, and ASPM mode from `NV_XVE_LINK_CONTROL_STATUS`.
    pub fn read_link_status(&self, io: &mut impl RegisterIo) -> Result<PcieLinkStatus, NvStatus> {
        let reg = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
        let raw_speed = ((reg >> 16) & 0xf) as u8;
        let width = ((reg >> 20) & 0x3f) as u8;
        let aspm = match (reg & LINK_CTRL_ASPM_MASK) as u8 {
            1 => AspmMode::L0s,
            2 => AspmMode::L1,
            3 => AspmMode::L0sL1,
            _ => AspmMode::Disabled,
        };
        let speed = PcieSpeed::from_raw(raw_speed).unwrap_or(PcieSpeed::Gen1);
        Ok(PcieLinkStatus { speed, width, aspm })
    }

    /// Programs target PCIe generation in `NV_XVE_LINK_CONTROL_STATUS_2` and triggers link retrain.
    pub fn set_target_speed(
        &self,
        io: &mut impl RegisterIo,
        target: PcieSpeed,
    ) -> Result<(), NvStatus> {
        if target > self.max_speed {
            return Err(NvStatus(0x1f)); // NV_ERR_INVALID_ARGUMENT
        }
        let cur2 = io.read32(NV_XVE_LINK_CONTROL_STATUS_2)?;
        let next2 = (cur2 & !0xf) | (target as u32);
        io.write32(NV_XVE_LINK_CONTROL_STATUS_2, next2)?;
        let cur1 = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
        io.write32(NV_XVE_LINK_CONTROL_STATUS, cur1 | LINK_CTRL_RETRAIN_BIT)
    }

    /// Forces a target PCIe generation (`#168`: mining card Gen1->Gen2 / legacy host Gen3),
    /// clamping to `min(self.max_speed, upstream_max)`, polling `LINK_STATUS_TRAINING_BIT` to
    /// completion, and attempting to restore the original target on subsequent failure.
    pub fn force_link_speed_with_retrain(
        &self,
        io: &mut impl RegisterIo,
        requested: PcieSpeed,
        upstream_max: PcieSpeed,
        mut delay_us: impl FnMut(u32),
    ) -> Result<(PcieSpeed, PcieSpeed), NvStatus> {
        let before = self.read_link_status(io)?.speed;
        let effective = requested.min(self.max_speed).min(upstream_max);
        if before >= effective {
            return Ok((before, before));
        }
        let orig_lcs2 = io.read32(NV_XVE_LINK_CONTROL_STATUS_2)?;
        io.write32(
            NV_XVE_LINK_CONTROL_STATUS_2,
            (orig_lcs2 & !0xf) | (effective as u32),
        )?;
        let result = (|| {
            let cur1 = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
            io.write32(NV_XVE_LINK_CONTROL_STATUS, cur1 | LINK_CTRL_RETRAIN_BIT)?;
            for _ in 0..200 {
                let st = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
                if (st & LINK_STATUS_TRAINING_BIT) == 0 {
                    let after = self.read_link_status(io)?.speed;
                    return Ok((before, after));
                }
                delay_us(500);
            }
            Err(NvStatus(0x65)) // NV_ERR_TIMEOUT
        })();
        if result.is_err() {
            // Once the target write succeeds, restore the original target on
            // any subsequent error, not just a timeout. Preserve the original
            // failure even if the best-effort restoration also fails.
            let _ = io.write32(NV_XVE_LINK_CONTROL_STATUS_2, orig_lcs2);
        }
        result
    }

    /// Test-only direct wrapper around the XP physical-layer link switch
    /// (`NV_XP_PL_LINK_CONFIG_0` `0x8c040` LTSSM `CHANGE_SPEED` directive) without
    /// caller-owned recovery storage. Production callers must use
    /// `apply_xp_pcie_gen_override_with_upstream` and `restore_xp_pcie_link_with_upstream`
    /// so pending temporary controls and upstream bridge state remain recoverable
    /// (`gv100_link.rs:46-148`, Nouveau `nvkm/subdev/pci/gk104.c:127-147`).
    #[cfg(test)]
    fn switch_xp_link_speed(
        &self,
        io: &mut impl RegisterIo,
        target: PcieSpeed,
        mut delay_us: impl FnMut(u32),
    ) -> Result<XpLinkSwitchOutcome, NvStatus> {
        self.switch_xp_link_with_pending(
            io,
            target,
            None,
            XpDirectionPolicy::Any,
            &mut delay_us,
            None,
        )
        .map_err(XpSwitchErr::status)
    }

    fn switch_xp_link_with_pending(
        &self,
        io: &mut impl RegisterIo,
        target: PcieSpeed,
        target_width: Option<u8>,
        direction_policy: XpDirectionPolicy,
        delay_us: &mut impl FnMut(u32),
        pending_controls: Option<&mut Option<[u32; 2]>>,
    ) -> Result<XpLinkSwitchOutcome, XpSwitchErr> {
        if target > self.max_speed {
            return Err(XpSwitchErr::PreWrite(NvStatus(0x1f))); // NV_ERR_INVALID_ARGUMENT
        }
        let rate_bits = xp_rate_bits(target).ok_or(XpSwitchErr::PreWrite(NvStatus(0x1f)))?;
        let initial_cfg = wait_xp_idle(io, delay_us).map_err(XpSwitchErr::PreflightRefusal)?;
        let lcs = io
            .read32(NV_XVE_LINK_CONTROL_STATUS)
            .map_err(XpSwitchErr::PreWrite)?;
        if lcs == u32::MAX {
            return Err(XpSwitchErr::PreWrite(NvStatus(0x5b))); // NV_ERR_OPERATING_SYSTEM
        }
        let before = PcieSpeed::from_raw(((lcs >> 16) & 0xf) as u8)
            .ok_or(XpSwitchErr::PreWrite(NvStatus(0x40)))?;
        let width = ((lcs >> 20) & 0x3f) as u8;
        let requested_width = target_width.unwrap_or(width);
        let width_bits =
            xp_width_bits(requested_width).ok_or(XpSwitchErr::PreWrite(NvStatus(0x40)))?;
        let no_downshift = direction_policy == XpDirectionPolicy::NoDownshift;
        if (before == target || (no_downshift && before > target)) && width == requested_width {
            return Ok(XpLinkSwitchOutcome {
                before,
                target: if no_downshift {
                    target.max(before)
                } else {
                    target
                },
                after: before,
                width,
                before_width: width,
                changed: false,
                saved_upstream_tls: None,
                saved_registers: None,
                pending_controls: None,
            });
        }
        if let XpDirectionPolicy::RefuseUpshift(err) = direction_policy {
            if before < target {
                return Err(XpSwitchErr::PreWrite(err));
            }
        }

        let saved_xv0 = io
            .read32(NV_XVE_PRIV_XV_0)
            .map_err(XpSwitchErr::PreflightRefusal)?;
        let saved_b8c0 = io
            .read32(NV_XP_DL_CYA_1)
            .map_err(XpSwitchErr::PreflightRefusal)?;
        if saved_xv0 == u32::MAX || saved_b8c0 == u32::MAX {
            return Err(XpSwitchErr::PreflightRefusal(NvStatus(0x5b)));
        }
        let switch_res: Result<(PcieSpeed, u8), NvStatus> = (|| {
            io.write32(NV_XVE_PRIV_XV_0, saved_xv0 | XVE_PRIV_XV_0_CYA_ASPM_MASK)?;
            let xv0_now = io.read32(NV_XVE_PRIV_XV_0)?;
            if xv0_now == u32::MAX
                || (xv0_now & XVE_PRIV_XV_0_CYA_ASPM_MASK) != XVE_PRIV_XV_0_CYA_ASPM_MASK
            {
                return Err(NvStatus(0x5b));
            }
            io.write32(NV_XP_DL_CYA_1, saved_b8c0 | XP_DL_CYA_1_SPEED_CHANGE_BIT)?;
            let b8c0_now = io.read32(NV_XP_DL_CYA_1)?;
            if b8c0_now == u32::MAX
                || (b8c0_now & XP_DL_CYA_1_SPEED_CHANGE_BIT) != XP_DL_CYA_1_SPEED_CHANGE_BIT
            {
                return Err(NvStatus(0x5b));
            }
            let target_cfg = (initial_cfg
                & !(XP_LINK_CONFIG_MAX_LINK_RATE_MASK | XP_LINK_CONFIG_TARGET_WIDTH_MASK))
                | rate_bits
                | width_bits;
            let mut written = false;
            for _ in 0..200 {
                io.write32(NV_XP_PL_LINK_CONFIG_0, target_cfg)?;
                let actual = io.read32(NV_XP_PL_LINK_CONFIG_0)?;
                if actual == target_cfg {
                    written = true;
                    break;
                }
                delay_us(50);
            }
            if !written {
                return Err(NvStatus(0x65));
            }

            let trigger = (target_cfg & !XP_LINK_CONFIG_DIRECTIVE_MASK)
                | XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED;
            let mut observed = before;
            let mut reached = false;
            let mut final_width = width;
            for _ in 0..11 {
                wait_xp_idle(io, delay_us)?;
                io.write32(NV_XP_PL_LINK_CONFIG_0, trigger)?;
                let mut settled = false;
                for _ in 0..1000 {
                    let v = io.read32(NV_XP_PL_LINK_CONFIG_0)?;
                    if v != u32::MAX && (v & XP_LINK_CONFIG_DIRECTIVE_MASK) == 0 {
                        settled = true;
                        break;
                    }
                    delay_us(50);
                }
                if !settled {
                    return Err(NvStatus(0x65));
                }
                let st = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
                if st != u32::MAX {
                    if let Some(spd) = PcieSpeed::from_raw(((st >> 16) & 0xf) as u8) {
                        observed = spd;
                        let cur_width = ((st >> 20) & 0x3f) as u8;
                        if spd == target
                            && xp_width_bits(cur_width).is_some()
                            && target_width.is_none_or(|w| cur_width == w)
                        {
                            final_width = cur_width;
                            reached = true;
                            break;
                        }
                    }
                }
            }
            if !reached {
                return Err(NvStatus(0x65));
            }
            Ok((observed, final_width))
        })();

        if let Err(err) = wait_xp_idle(io, delay_us) {
            if let Some(pending) = pending_controls {
                pending.get_or_insert([saved_xv0, saved_b8c0]);
            }
            return Err(XpSwitchErr::PostWrite(if err == NvStatus(0x65) {
                NvStatus::STATE_IN_USE
            } else {
                err
            }));
        }
        let dl_restore = write_xp_verified(io, NV_XP_DL_CYA_1, saved_b8c0);
        let aspm_restore = write_xp_verified(io, NV_XVE_PRIV_XV_0, saved_xv0);
        if dl_restore.is_err() || aspm_restore.is_err() {
            if let Some(pending) = pending_controls {
                pending.get_or_insert([saved_xv0, saved_b8c0]);
            }
        }
        let rollback = if switch_res.is_err() || dl_restore.is_err() || aspm_restore.is_err() {
            wait_xp_idle(io, delay_us)
                .and_then(|_| write_xp_verified(io, NV_XP_PL_LINK_CONFIG_0, initial_cfg))
        } else {
            Ok(())
        };
        rollback
            .and(dl_restore)
            .and(aspm_restore)
            .map_err(XpSwitchErr::PostWrite)?;
        let (after, final_width) = switch_res.map_err(XpSwitchErr::PostWrite)?;
        Ok(XpLinkSwitchOutcome {
            before,
            target,
            after,
            width: final_width,
            before_width: width,
            changed: after != before || final_width != width,
            saved_upstream_tls: None,
            saved_registers: None,
            pending_controls: None,
        })
    }

    /// Configures PCIe ASPM mode while respecting `RMDisableGpuASPMFlags` and `RMAspmL1War3729821`.
    pub fn configure_aspm(
        &self,
        io: &mut impl RegisterIo,
        requested: AspmMode,
    ) -> Result<AspmMode, NvStatus> {
        let mut bits = requested as u32;
        if self.aspm_l1_war_3729821 || (self.disable_aspm_flags & 0x2) != 0 {
            bits &= !0x2; // mask L1
        }
        if (self.disable_aspm_flags & 0x1) != 0 {
            bits &= !0x1; // mask L0s
        }
        let cur = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
        io.write32(
            NV_XVE_LINK_CONTROL_STATUS,
            (cur & !LINK_CTRL_ASPM_MASK) | bits,
        )?;
        Ok(match bits {
            1 => AspmMode::L0s,
            2 => AspmMode::L1,
            3 => AspmMode::L0sL1,
            _ => AspmMode::Disabled,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBifRegs {
        lcs: u32,
        lcs2: u32,
    }

    impl RegisterIo for MockBifRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            match offset {
                NV_XVE_LINK_CONTROL_STATUS => Ok(self.lcs),
                NV_XVE_LINK_CONTROL_STATUS_2 => Ok(self.lcs2),
                _ => Ok(0),
            }
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            match offset {
                NV_XVE_LINK_CONTROL_STATUS => self.lcs = value,
                NV_XVE_LINK_CONTROL_STATUS_2 => self.lcs2 = value,
                _ => {}
            }
            Ok(())
        }
    }

    struct FaultBifRegs {
        inner: MockBifRegs,
        fail_at: usize,
        calls: usize,
        rollback_writes: usize,
        fail_rollback: bool,
    }

    impl FaultBifRegs {
        fn new(fail_at: usize) -> Self {
            Self {
                inner: MockBifRegs {
                    lcs: (16 << 20) | (1 << 16),
                    lcs2: 0xa1,
                },
                fail_at,
                calls: 0,
                rollback_writes: 0,
                fail_rollback: false,
            }
        }
        fn check(&mut self) -> Result<(), NvStatus> {
            self.calls += 1;
            if self.calls == self.fail_at {
                Err(NvStatus(0x56))
            } else {
                Ok(())
            }
        }
    }

    impl RegisterIo for FaultBifRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.check()?;
            self.inner.read32(offset)
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.check()?;
            if offset == NV_XVE_LINK_CONTROL_STATUS_2 && value == 0xa1 {
                self.rollback_writes += 1;
                if self.fail_rollback {
                    return Err(NvStatus(0x1f));
                }
            }
            self.inner.write32(offset, value)
        }
    }

    #[test]
    fn retrain_restores_endpoint_target_after_register_errors() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        // LCS read, retrain write, first poll read, final status read.
        for fail_at in 4..=7 {
            let mut regs = FaultBifRegs::new(fail_at);
            assert_eq!(
                bif.force_link_speed_with_retrain(
                    &mut regs,
                    PcieSpeed::Gen3,
                    PcieSpeed::Gen3,
                    |_| {},
                ),
                Err(NvStatus(0x56)),
            );
            assert_eq!(regs.inner.lcs2, 0xa1, "failure at operation {fail_at}");
            assert_eq!(regs.rollback_writes, 1);
        }
    }

    #[test]
    fn retrain_preserves_original_error_if_rollback_also_fails() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        let mut regs = FaultBifRegs::new(6);
        regs.fail_rollback = true;
        assert_eq!(
            bif.force_link_speed_with_retrain(&mut regs, PcieSpeed::Gen3, PcieSpeed::Gen3, |_| {},),
            Err(NvStatus(0x56)),
        );
        assert_eq!(regs.rollback_writes, 1);
    }

    #[test]
    fn retrain_does_not_rollback_before_target_write_succeeds() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        for fail_at in 1..=3 {
            let mut regs = FaultBifRegs::new(fail_at);
            assert_eq!(
                bif.force_link_speed_with_retrain(
                    &mut regs,
                    PcieSpeed::Gen3,
                    PcieSpeed::Gen3,
                    |_| {},
                ),
                Err(NvStatus(0x56)),
            );
            assert_eq!(regs.inner.lcs2, 0xa1);
            assert_eq!(regs.rollback_writes, 0);
        }
    }

    #[test]
    fn retrain_register_failure_restores_endpoint_and_bridge_targets() {
        let mut regs = FaultBifRegs::new(7);
        let mut bridge_tls = 1u32;
        let res = apply_pcie_gen_override_with_upstream(
            3,
            PcieSpeed::Gen3,
            3,
            || 1,
            |v| {
                bridge_tls = v;
                0
            },
            &mut regs,
            |_| {},
        );
        assert_eq!(res, None);
        assert_eq!(bridge_tls, 1);
        assert_eq!(regs.inner.lcs2, 0xa1);
        assert_eq!(regs.rollback_writes, 1);
    }

    #[test]
    fn bif_reads_gen3_x16_switches_speed_and_applies_aspm_war() {
        let mut regs = MockBifRegs {
            lcs: (16 << 20) | (3 << 16), // Gen3 x16
            lcs2: 3,
        };
        let mut bif = PcieBifState::new(PcieSpeed::Gen3);
        let st = bif.read_link_status(&mut regs).unwrap();
        assert_eq!(st.speed, PcieSpeed::Gen3);
        assert_eq!(st.width, 16);

        assert_eq!(
            bif.set_target_speed(&mut regs, PcieSpeed::Gen4),
            Err(NvStatus(0x1f))
        );
        bif.set_target_speed(&mut regs, PcieSpeed::Gen1).unwrap();
        assert_eq!(regs.lcs2 & 0xf, 1);
        assert_ne!(regs.lcs & LINK_CTRL_RETRAIN_BIT, 0);

        bif.aspm_l1_war_3729821 = true;
        let eff = bif.configure_aspm(&mut regs, AspmMode::L0sL1).unwrap();
        assert_eq!(eff, AspmMode::L0s); // L1 masked by WAR 3729821
    }

    #[test]
    fn force_link_speed_upgrades_gen1_to_gen2_and_rolls_back_on_timeout() {
        let mut regs = MockBifRegs {
            lcs: (16 << 20) | (1 << 16), // Gen1 x16
            lcs2: 1,
        };
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        let (before, _after) = bif
            .force_link_speed_with_retrain(&mut regs, PcieSpeed::Gen2, PcieSpeed::Gen2, |_| {})
            .unwrap();
        assert_eq!(before, PcieSpeed::Gen1);
        assert_eq!(regs.lcs2 & 0xf, 2);

        // Stuck LINK_STATUS_TRAINING_BIT must time out and roll back lcs2.
        let mut stuck = MockBifRegs {
            lcs: LINK_STATUS_TRAINING_BIT | (1 << 16),
            lcs2: 1,
        };
        assert_eq!(
            bif.force_link_speed_with_retrain(&mut stuck, PcieSpeed::Gen3, PcieSpeed::Gen3, |_| {}),
            Err(NvStatus(0x65))
        );
        assert_eq!(stuck.lcs2 & 0xf, 1);
    }

    #[test]
    fn upstream_cap_clamps_target_and_per_bdf_map_overrides_global() {
        // Upstream root port advertising Gen2 clamps a Gen4 request safely to Gen2 (#168).
        assert_eq!(
            resolve_upstream_max_speed(6, PcieSpeed::Gen3),
            PcieSpeed::Gen5
        );
        let upstream = resolve_upstream_max_speed(2, PcieSpeed::Gen4);
        assert_eq!(upstream, PcieSpeed::Gen2);
        assert_eq!(
            resolve_upstream_max_speed(0, PcieSpeed::Gen3),
            PcieSpeed::Gen3
        );
        assert_eq!(
            resolve_upstream_max_speed(99, PcieSpeed::Gen3),
            PcieSpeed::Gen3
        );

        let mut regs = MockBifRegs {
            lcs: (4 << 20) | (1 << 16), // Gen1 x4 mining card
            lcs2: 1,
        };
        let bif = PcieBifState::new(PcieSpeed::Gen4);
        let (before, _) = bif
            .force_link_speed_with_retrain(&mut regs, PcieSpeed::Gen4, upstream, |_| {})
            .unwrap();
        assert_eq!(before, PcieSpeed::Gen1);
        assert_eq!(regs.lcs2 & 0xf, 2);

        // Per-BDF force_pcie_gen_map overrides global setting, including explicit '=0' opt-out.
        let map = b"0000:01:00.0=2, 02:00.0=0, 0001:81:00.0=3";
        assert_eq!(effective_pcie_gen_for_bdf(3, map, 0, 0x01, 0, 0), 2);
        assert_eq!(
            effective_pcie_gen_for_bdf(3, map, 0, 0x02, 0, 0),
            PCIE_GEN_NO_TOUCH
        );
        assert_eq!(effective_pcie_gen_for_bdf(0, map, 1, 0x81, 0, 0), 3);
        assert_eq!(effective_pcie_gen_for_bdf(2, map, 0, 0x03, 0, 0), 2);
    }

    #[test]
    fn override_rejects_u32_overflow_and_restores_upstream_tls_on_retrain_timeout() {
        // Out-of-range u32 (258 -> 2 if truncated to u8) must be rejected without touching regs.
        let mut regs = MockBifRegs {
            lcs: (16 << 20) | (1 << 16),
            lcs2: 1,
        };
        let mut upstream_tls = 1u32;
        let mut writes = 0u32;
        let init_tls = upstream_tls;
        let res = apply_pcie_gen_override_with_upstream(
            258,
            PcieSpeed::Gen3,
            3,
            || init_tls,
            |v| {
                upstream_tls = v;
                writes += 1;
                0
            },
            &mut regs,
            |_| {},
        );
        assert_eq!(res, None);
        assert_eq!(writes, 0);
        assert_eq!(upstream_tls, 1);
        assert_eq!(regs.lcs2, 1);

        // Link already running faster than effective target (e.g. Gen5 with Gen4 device_max)
        // must not lower the upstream bridge target speed.
        let mut gen5_regs = MockBifRegs {
            lcs: (16 << 20) | (5 << 16), // Gen5 x16
            lcs2: 5,
        };
        let mut gen5_upstream_tls = 5u32;
        let mut gen5_writes = 0u32;
        let gen5_res = apply_pcie_gen_override_with_upstream(
            5,
            PcieSpeed::Gen4,
            5,
            || 5,
            |v| {
                gen5_upstream_tls = v;
                gen5_writes += 1;
                0
            },
            &mut gen5_regs,
            |_| {},
        );
        assert_eq!(
            gen5_res,
            Some((PcieSpeed::Gen5, PcieSpeed::Gen4, PcieSpeed::Gen5))
        );
        assert_eq!(gen5_writes, 0);
        assert_eq!(gen5_upstream_tls, 5);
        assert_eq!(gen5_regs.lcs2, 5);

        // Timed-out retrain must roll back both GPU lcs2 and upstream bridge TLS to Gen1.
        let mut stuck = MockBifRegs {
            lcs: LINK_STATUS_TRAINING_BIT | (1 << 16),
            lcs2: 1,
        };
        let mut bridge_tls = 1u32;
        let init_bridge = bridge_tls;
        let res = apply_pcie_gen_override_with_upstream(
            3,
            PcieSpeed::Gen3,
            3,
            || init_bridge,
            |v| {
                bridge_tls = v;
                0
            },
            &mut stuck,
            |_| {},
        );
        assert_eq!(res, None);
        assert_eq!(stuck.lcs2 & 0xf, 1);
        assert_eq!(bridge_tls, 1);

        // Successful retrain retains the new upstream bridge TLS.
        let mut ok_regs = MockBifRegs {
            lcs: (16 << 20) | (1 << 16),
            lcs2: 1,
        };
        let mut ok_bridge_tls = 1u32;
        let init_ok_bridge = ok_bridge_tls;
        let res = apply_pcie_gen_override_with_upstream(
            3,
            PcieSpeed::Gen3,
            3,
            || init_ok_bridge,
            |v| {
                ok_bridge_tls = v;
                0
            },
            &mut ok_regs,
            |_| {},
        );
        assert!(res.is_some());
        assert_eq!(ok_bridge_tls, 3);
        assert_eq!(ok_regs.lcs2 & 0xf, 3);
    }

    struct MockXpRegs {
        pbus_cap: u32,
        lnkcap: u32,
        lcs: u32,
        lcs2: u32,
        xv0: u32,
        b8c0: u32,
        link_cfg0: u32,
        dl_mgr0: u32,
        train_to: Option<u32>,
        train_width: Option<u8>,
        stuck_directive: bool,
        writes: usize,
        saw_aspm_masked: bool,
        saw_b8c0_bit2: bool,
        saw_trigger: bool,
        triggers: usize,
        fail_read_after_write: bool,
        fail_write: Option<(u32, u32)>,
        reject_cfg: bool,
        reject_write: Option<(u32, u32)>,
        fail_read_at: Option<(u32, usize)>,
        pending_completion: Option<(usize, u32)>,
        first_trigger_width: Option<u8>,
    }

    impl MockXpRegs {
        fn gp102_gen1_x16() -> Self {
            Self {
                pbus_cap: 0x0000_0081,
                lnkcap: 0x0045_3d03,
                lcs: 0x1101_0140,
                lcs2: 0x001f_0003,
                xv0: 0xe000_0015,
                b8c0: 0x0064_0003,
                link_cfg0: 0x8008_5800,
                dl_mgr0: 0x0003_0036,
                train_to: None,
                train_width: None,
                stuck_directive: false,
                writes: 0,
                saw_aspm_masked: false,
                saw_b8c0_bit2: false,
                saw_trigger: false,
                triggers: 0,
                fail_read_after_write: false,
                fail_write: None,
                reject_cfg: false,
                reject_write: None,
                fail_read_at: None,
                pending_completion: None,
                first_trigger_width: None,
            }
        }
    }

    impl RegisterIo for MockXpRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if self.fail_read_at == Some((offset, self.writes)) {
                self.fail_read_at = None;
                return Err(NvStatus(0x5b));
            }
            if self.fail_read_after_write && self.writes >= 3 && offset == NV_XP_PL_LINK_CONFIG_0 {
                self.fail_read_after_write = false;
                return Err(NvStatus(0x5b));
            }
            if offset == NV_XP_PL_LINK_CONFIG_0 {
                if let Some((remaining, speed)) = self.pending_completion {
                    if remaining == 0 {
                        self.link_cfg0 &= !XP_LINK_CONFIG_DIRECTIVE_MASK;
                        self.lcs = (self.lcs & !(0xf << 16)) | (speed << 16);
                        self.pending_completion = None;
                    } else {
                        self.pending_completion = Some((remaining - 1, speed));
                    }
                }
            }
            Ok(match offset {
                NV_PBUS_PCIE_CAP => self.pbus_cap,
                NV_XVE_LINK_CAPABILITIES => self.lnkcap,
                NV_XVE_LINK_CONTROL_STATUS => self.lcs,
                NV_XVE_LINK_CONTROL_STATUS_2 => self.lcs2,
                NV_XVE_PRIV_XV_0 => self.xv0,
                NV_XP_DL_CYA_1 => self.b8c0,
                NV_XP_PL_LINK_CONFIG_0 => self.link_cfg0,
                NV_XP_DL_MGR_0 => self.dl_mgr0,
                _ => 0,
            })
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.writes += 1;
            if self.fail_write == Some((offset, value)) {
                self.fail_write = None;
                return Err(NvStatus(0x5b));
            }
            if self.reject_write == Some((offset, value)) {
                return Ok(());
            }
            match offset {
                NV_XVE_PRIV_XV_0 => self.xv0 = value,
                NV_XP_DL_CYA_1 => self.b8c0 = value,
                NV_XP_PL_LINK_CONFIG_0 => {
                    if (value & XP_LINK_CONFIG_DIRECTIVE_MASK)
                        == XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED
                    {
                        self.saw_trigger = true;
                        self.triggers += 1;
                        self.saw_aspm_masked =
                            (self.xv0 & XVE_PRIV_XV_0_CYA_ASPM_MASK) == XVE_PRIV_XV_0_CYA_ASPM_MASK;
                        self.saw_b8c0_bit2 = (self.b8c0 & XP_DL_CYA_1_SPEED_CHANGE_BIT) != 0;
                        if self.stuck_directive {
                            self.link_cfg0 = value;
                        } else {
                            self.link_cfg0 = value & !XP_LINK_CONFIG_DIRECTIVE_MASK;
                            let rate_gen = match (value & XP_LINK_CONFIG_MAX_LINK_RATE_MASK) >> 18 {
                                0 => 3,
                                1 => 2,
                                _ => 1,
                            };
                            let next_gen = self.train_to.unwrap_or(rate_gen);
                            self.lcs = (self.lcs & !(0xf << 16)) | (next_gen << 16);
                            let width = if let Some(w) = self.first_trigger_width.take() {
                                w
                            } else {
                                self.train_width.unwrap_or({
                                    match (value & XP_LINK_CONFIG_TARGET_WIDTH_MASK) >> 20 {
                                        0 => 16,
                                        7 => 1,
                                        6 => 2,
                                        5 => 4,
                                        4 => 8,
                                        _ => 0,
                                    }
                                })
                            };
                            self.lcs = (self.lcs & !(0x3f << 20)) | (u32::from(width) << 20);
                        }
                    } else if !self.reject_cfg {
                        self.link_cfg0 = value;
                    }
                }
                _ => {}
            }
            Ok(())
        }
    }

    #[test]
    fn xp_auto_switches_gp102_gen1_to_gen3_and_restores_controls_and_link() {
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let mut up_writes = 0u32;
        let mut out = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            3,
            || 3,
            |_| {
                up_writes += 1;
                0
            },
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            out,
            XpLinkSwitchOutcome {
                before: PcieSpeed::Gen1,
                target: PcieSpeed::Gen3,
                after: PcieSpeed::Gen3,
                width: 16,
                before_width: 16,
                changed: true,
                saved_upstream_tls: None,
                saved_registers: Some([0x8008_5800, 0xe000_0015, 0x0064_0003]),
                pending_controls: None,
            }
        );
        assert_eq!(up_writes, 0);
        assert!(regs.saw_trigger);
        assert!(regs.saw_aspm_masked);
        assert!(regs.saw_b8c0_bit2);
        assert_eq!(regs.xv0, 0xe000_0015);
        assert_eq!(regs.b8c0, 0x0064_0003);
        assert_eq!(regs.link_cfg0, 0x8000_5800);
        assert_eq!((regs.lcs >> 16) & 0xf, 3);

        // Teardown downshift Gen3 -> Gen1 restores original link speed and controls.
        let down =
            restore_xp_pcie_link_with_upstream(&mut out, PcieSpeed::Gen3, |_| 0, &mut regs, |_| {})
                .unwrap();
        assert_eq!(down.before, PcieSpeed::Gen3);
        assert_eq!(down.after, PcieSpeed::Gen1);
        assert!(down.changed);
        assert_eq!(regs.link_cfg0, 0x8008_5800);
        assert_eq!(regs.xv0, 0xe000_0015);
        assert_eq!(regs.b8c0, 0x0064_0003);
    }

    #[test]
    fn xp_override_respects_auto_opt_out_clamps_and_upstream_tls_coordination() {
        // req_gen=0 with auto_max=false (Volta/Maxwell default) touches nothing.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let res = apply_xp_pcie_gen_override_with_upstream(
            0,
            false,
            PcieSpeed::Gen3,
            3,
            || 3,
            |_| 0,
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap();
        assert_eq!(res, None);
        assert_eq!(regs.writes, 0);

        // Out-of-range u32 (258) rejected without touching hardware or upstream bridge.
        let mut up_writes = 0u32;
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                258,
                true,
                PcieSpeed::Gen3,
                3,
                || 3,
                |_| {
                    up_writes += 1;
                    0
                },
                &mut regs,
                |_| {},
                &mut None,
            ),
            Err(NvStatus(0x1f))
        );
        assert_eq!(up_writes, 0);
        assert_eq!(regs.writes, 0);

        // Gen2 upstream LNKCAP clamps auto Gen3 card to Gen2.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let out = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            2,
            || 3,
            |_| 0,
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen2);
        assert_eq!(regs.link_cfg0, 0x8004_5800);

        // BIOS upstream LNKCTL2=2 clamps auto mode to Gen2 without writing upstream LNKCTL2.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let mut up_writes = 0u32;
        let out = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            3,
            || 2,
            |_| {
                up_writes += 1;
                0
            },
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen2);
        assert_eq!(up_writes, 0);

        // BIOS endpoint LnkCtl2=2 clamps auto mode to Gen2.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        regs.lcs2 = 0x001f_0002;
        let out = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            3,
            || 3,
            |_| 0,
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen2);

        // Explicit force_pcie_gen=1 keeps Gen1 with zero MMIO/bridge writes.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let out = apply_xp_pcie_gen_override_with_upstream(
            1,
            true,
            PcieSpeed::Gen3,
            3,
            || 3,
            |_| 0,
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert!(!out.changed);
        assert_eq!(regs.writes, 0);

        // Missing PBUS Gen2+ cap clamps to Gen1 with zero writes.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        regs.pbus_cap = 0x01;
        let out = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            3,
            || 3,
            |_| 0,
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen1);
        assert_eq!(regs.writes, 0);

        // Explicit force_pcie_gen=3 on a Gen3-capable slot whose upstream bridge LNKCTL2=1
        // raises upstream TLS to 3, switches via XP, and teardown restores both link and TLS=1.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let mut bridge_tls = 1u32;
        let init_tls = bridge_tls;
        let mut out = apply_xp_pcie_gen_override_with_upstream(
            3,
            false,
            PcieSpeed::Gen3,
            3,
            || init_tls,
            |v| {
                bridge_tls = v;
                0
            },
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen3);
        assert_eq!(out.saved_upstream_tls, Some(1));
        assert_eq!(bridge_tls, 3);
        let restored = restore_xp_pcie_link_with_upstream(
            &mut out,
            PcieSpeed::Gen3,
            |v| {
                bridge_tls = v;
                0
            },
            &mut regs,
            |_| {},
        )
        .unwrap();
        assert_eq!(restored.after, PcieSpeed::Gen1);
        assert_eq!(bridge_tls, 1);

        // Failed XP switch restores upstream bridge TLS to 1 and rolls back MAX_LINK_RATE.
        let mut stuck = MockXpRegs::gp102_gen1_x16();
        stuck.train_to = Some(2);
        let mut stuck_tls = 1u32;
        let init_stuck = stuck_tls;
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                3,
                false,
                PcieSpeed::Gen3,
                3,
                || init_stuck,
                |v| {
                    stuck_tls = v;
                    0
                },
                &mut stuck,
                |_| {},
                &mut None,
            ),
            Err(NvStatus(0x65))
        );
        assert_eq!(stuck_tls, 1);
        assert_eq!(
            stuck.link_cfg0 & XP_LINK_CONFIG_MAX_LINK_RATE_MASK,
            0x0008_0000
        );
        assert_eq!(stuck.xv0, 0xe000_0015);
        assert_eq!(stuck.b8c0, 0x0064_0003);
    }

    #[test]
    fn xp_switch_encodes_lane_widths_and_rejects_invalid_width() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        for (lanes, expected_bits) in [
            (1u8, 0x0070_0000u32),
            (2, 0x0060_0000),
            (4, 0x0050_0000),
            (8, 0x0040_0000),
            (16, 0x0000_0000),
        ] {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            regs.lcs = (u32::from(lanes) << 20) | (1 << 16);
            let out = bif
                .switch_xp_link_speed(&mut regs, PcieSpeed::Gen3, |_| {})
                .unwrap();
            assert_eq!(out.width, lanes);
            assert_eq!(
                regs.link_cfg0 & XP_LINK_CONFIG_TARGET_WIDTH_MASK,
                expected_bits
            );
        }

        let mut bad = MockXpRegs::gp102_gen1_x16();
        bad.lcs = (12 << 20) | (1 << 16);
        assert_eq!(
            bif.switch_xp_link_speed(&mut bad, PcieSpeed::Gen3, |_| {}),
            Err(NvStatus(0x40))
        );
        assert_eq!(bad.writes, 0);
    }

    #[test]
    fn xp_switch_fails_closed_on_busy_directive_and_dead_bar0() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);

        let mut busy = MockXpRegs::gp102_gen1_x16();
        busy.link_cfg0 = 0x8008_5801;
        assert_eq!(
            bif.switch_xp_link_speed(&mut busy, PcieSpeed::Gen3, |_| {}),
            Err(NvStatus(0x65))
        );
        assert_eq!(busy.writes, 0);

        let mut dead = MockXpRegs::gp102_gen1_x16();
        dead.lcs = u32::MAX;
        assert_eq!(
            bif.switch_xp_link_speed(&mut dead, PcieSpeed::Gen3, |_| {}),
            Err(NvStatus(0x5b))
        );
        assert_eq!(dead.writes, 0);
    }
    #[test]
    fn xp_failures_restore_original_fields_and_report_control_errors() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        for failure in 0..10 {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            // Original programmed width differs from negotiated width.
            regs.link_cfg0 |= 0x0040_0000;
            let original = regs.link_cfg0;
            match failure {
                0 => regs.fail_read_after_write = true,
                1 => regs.fail_write = Some((NV_XP_PL_LINK_CONFIG_0, 0x8000_5800)),
                2 => regs.reject_cfg = true,
                3 => regs.fail_write = Some((NV_XP_DL_CYA_1, regs.b8c0)),
                4 => regs.fail_write = Some((NV_XVE_PRIV_XV_0, regs.xv0)),
                5 => regs.fail_write = Some((NV_XP_DL_CYA_1, regs.b8c0 | 4)),
                6 => regs.reject_write = Some((NV_XP_DL_CYA_1, regs.b8c0)),
                7 => regs.reject_write = Some((NV_XVE_PRIV_XV_0, regs.xv0)),
                8 => regs.fail_read_at = Some((NV_XP_PL_LINK_CONFIG_0, 4)),
                _ => regs.fail_read_at = Some((NV_XVE_LINK_CONTROL_STATUS, 4)),
            }
            assert!(bif
                .switch_xp_link_speed(&mut regs, PcieSpeed::Gen3, |_| {})
                .is_err());
            assert_eq!(regs.link_cfg0, original, "failure {failure}");
            if failure != 3 && failure != 6 {
                assert_eq!(regs.b8c0, 0x0064_0003);
            }
            if failure != 4 && failure != 7 {
                assert_eq!(regs.xv0, 0xe000_0015);
            }
        }
    }

    #[test]
    fn xp_pending_directive_is_not_reissued_and_recovery_is_retained() {
        let mut regs = MockXpRegs::gp102_gen1_x16();
        regs.stuck_directive = true;
        let mut recovery = None;
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                3,
                false,
                PcieSpeed::Gen3,
                3,
                || 1,
                |_| 0,
                &mut regs,
                |_| {},
                &mut recovery
            ),
            Err(NvStatus::STATE_IN_USE)
        );
        assert_eq!(regs.triggers, 1);
        let mut saved = recovery.unwrap();
        assert_eq!(saved.before, PcieSpeed::Gen1);
        assert_eq!(saved.saved_upstream_tls, Some(1));
        assert_eq!(saved.saved_registers.unwrap()[0], 0x8008_5800);
        assert_eq!(saved.pending_controls, Some([0xe000_0015, 0x0064_0003]));
        let controls = (regs.xv0, regs.b8c0);
        assert_ne!(controls, (0xe000_0015, 0x0064_0003));
        assert_eq!(
            restore_xp_pcie_link_with_upstream(
                &mut saved,
                PcieSpeed::Gen3,
                |_| 0,
                &mut regs,
                |_| {}
            ),
            Err(NvStatus::STATE_IN_USE)
        );
        assert_eq!(saved.pending_controls, Some([0xe000_0015, 0x0064_0003]));
        assert_eq!((regs.xv0, regs.b8c0), controls);
        regs.stuck_directive = false;
        regs.link_cfg0 &= !XP_LINK_CONFIG_DIRECTIVE_MASK;
        let restored = restore_xp_pcie_link_with_upstream(
            &mut saved,
            PcieSpeed::Gen3,
            |_| 0,
            &mut regs,
            |_| {},
        )
        .unwrap();
        assert_eq!(saved.pending_controls, None);
        assert_eq!(restored.pending_controls, None);
        assert_eq!((regs.lcs >> 16) & 0xf, 1);
        assert_eq!(regs.link_cfg0, 0x8008_5800);
        assert_eq!((regs.xv0, regs.b8c0), (0xe000_0015, 0x0064_0003));
    }

    #[test]
    fn xp_partial_training_keeps_baseline_until_recovery_succeeds() {
        let mut regs = MockXpRegs::gp102_gen1_x16();
        regs.train_to = Some(2);
        let mut recovery = None;
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                3,
                false,
                PcieSpeed::Gen3,
                3,
                || 1,
                |_| 0,
                &mut regs,
                |_| {},
                &mut recovery
            ),
            Err(NvStatus(0x65))
        );
        assert_eq!((regs.lcs >> 16) & 0xf, 2);
        assert_eq!(regs.link_cfg0, 0x8008_5800);
        let mut saved = recovery.unwrap();
        assert_eq!(saved.before, PcieSpeed::Gen1);
        assert_eq!(saved.pending_controls, None);
        regs.train_to = None;
        restore_xp_pcie_link_with_upstream(&mut saved, PcieSpeed::Gen3, |_| 0, &mut regs, |_| {})
            .unwrap();
        assert_eq!((regs.lcs >> 16) & 0xf, 1);
    }

    #[test]
    fn xp_bridge_restore_errors_and_partial_setter_failures_retain_baseline() {
        for fail_initial in [false, true] {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            regs.train_to = Some(2);
            let mut recovery = None;
            assert_eq!(
                apply_xp_pcie_gen_override_with_upstream(
                    3,
                    false,
                    PcieSpeed::Gen3,
                    3,
                    || 1,
                    |v| if fail_initial || v == 1 { -1 } else { 0 },
                    &mut regs,
                    |_| {},
                    &mut recovery
                ),
                Err(NvStatus(0x5b))
            );
            let mut saved = recovery.unwrap();
            assert_eq!(saved.saved_upstream_tls, Some(1));
            regs.train_to = None;
            assert_eq!(
                restore_xp_pcie_link_with_upstream(
                    &mut saved,
                    PcieSpeed::Gen3,
                    |_| -1,
                    &mut regs,
                    |_| {}
                ),
                Err(NvStatus(0x5b))
            );
            restore_xp_pcie_link_with_upstream(
                &mut saved,
                PcieSpeed::Gen3,
                |_| 0,
                &mut regs,
                |_| {},
            )
            .unwrap();
            assert_eq!((regs.lcs >> 16) & 0xf, 1);
        }
    }

    #[test]
    fn xp_auto_skips_unknown_bridge_caps_and_map_zero_is_no_touch() {
        for (req, cap, tls) in [
            (0, u32::MAX, 3),
            (0, 3, u32::MAX),
            (PCIE_GEN_NO_TOUCH, 3, 3),
        ] {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            assert_eq!(
                apply_xp_pcie_gen_override_with_upstream(
                    req,
                    true,
                    PcieSpeed::Gen3,
                    cap,
                    || tls,
                    |_| panic!("bridge write"),
                    &mut regs,
                    |_| {},
                    &mut None
                ),
                Ok(None)
            );
            assert_eq!(regs.writes, 0);
        }
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let out = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            0,
            || 0,
            |_| panic!("bridge write"),
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen3);
    }
    #[test]
    fn gsp_timeout_restores_tls_even_when_setter_confirmation_failed() {
        let mut regs = MockBifRegs {
            lcs: LINK_STATUS_TRAINING_BIT | (1 << 16),
            lcs2: 1,
        };
        let mut bridge_writes = [0; 2];
        let mut write_count = 0;
        assert_eq!(
            apply_pcie_gen_override_with_upstream(
                3,
                PcieSpeed::Gen3,
                3,
                || 1,
                |value| {
                    bridge_writes[write_count] = value;
                    write_count += 1;
                    -1
                },
                &mut regs,
                |_| {},
            ),
            None
        );
        assert_eq!(bridge_writes, [3, 1]);
    }

    #[test]
    fn xp_explicit_requires_known_present_bridge_ceiling_except_gen1() {
        for speed in [1, 3] {
            for request in [2, 3] {
                let mut regs = MockXpRegs::gp102_gen1_x16();
                regs.lcs = (regs.lcs & !(0xf << 16)) | (speed << 16);
                assert_eq!(
                    apply_xp_pcie_gen_override_with_upstream(
                        request,
                        false,
                        PcieSpeed::Gen3,
                        u32::MAX,
                        || 3,
                        |_| panic!("bridge write"),
                        &mut regs,
                        |_| {},
                        &mut None,
                    ),
                    Err(NvStatus(0x5b))
                );
                assert_eq!(regs.writes, 0);
            }
        }
        for (request, cap, tls) in [(3, 0, 3), (3, 6, 3), (0, 6, 6)] {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            let out = apply_xp_pcie_gen_override_with_upstream(
                request,
                true,
                PcieSpeed::Gen3,
                cap,
                || tls,
                |_| 0,
                &mut regs,
                |_| {},
                &mut None,
            )
            .unwrap()
            .unwrap();
            assert_eq!(out.after, PcieSpeed::Gen3);
        }
        let mut regs = MockXpRegs::gp102_gen1_x16();
        regs.lcs = (regs.lcs & !(0xf << 16)) | (3 << 16);
        let out = apply_xp_pcie_gen_override_with_upstream(
            1,
            false,
            PcieSpeed::Gen3,
            u32::MAX,
            || 3,
            |_| panic!("bridge write"),
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen1);
    }

    #[test]
    fn xp_auto_selects_target_and_baseline_after_pending_directive() {
        for (settled, expected, changed) in
            [(1, PcieSpeed::Gen2, true), (3, PcieSpeed::Gen3, false)]
        {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            regs.link_cfg0 |= XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED;
            regs.pending_completion = Some((2, settled));
            let mut recovery = None;
            let out = apply_xp_pcie_gen_override_with_upstream(
                0,
                true,
                PcieSpeed::Gen3,
                2,
                || 2,
                |_| panic!("bridge write"),
                &mut regs,
                |_| {},
                &mut recovery,
            )
            .unwrap()
            .unwrap();
            assert_eq!(out.after, expected);
            assert_eq!(out.changed, changed);
            assert_eq!(out.before as u32, settled);
            assert_eq!(regs.triggers, usize::from(changed));
        }
    }

    #[test]
    fn xp_restore_waits_for_pending_upgrade_before_restoring_baseline() {
        for completes in [false, true] {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            let mut saved = XpLinkSwitchOutcome {
                before: PcieSpeed::Gen1,
                target: PcieSpeed::Gen3,
                after: PcieSpeed::Gen1,
                width: 16,
                before_width: 16,
                changed: true,
                saved_upstream_tls: Some(1),
                saved_registers: Some([regs.link_cfg0, regs.xv0, regs.b8c0]),
                pending_controls: None,
            };
            regs.link_cfg0 |= XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED;
            if completes {
                regs.pending_completion = Some((2, 3));
            }
            let mut bridge_tls = 3;
            let result = restore_xp_pcie_link_with_upstream(
                &mut saved,
                PcieSpeed::Gen3,
                |v| {
                    bridge_tls = v;
                    0
                },
                &mut regs,
                |_| {},
            );
            assert_eq!(bridge_tls, 1);
            if completes {
                assert_eq!(result.unwrap().after, PcieSpeed::Gen1);
                assert_eq!((regs.lcs >> 16) & 0xf, 1);
                assert_eq!(regs.triggers, 1);
            } else {
                assert_eq!(result, Err(NvStatus(0x65)));
                assert_eq!(regs.triggers, 0);
            }
        }
    }

    #[test]
    fn xp_setter_failure_restores_tls_before_return_and_retains_failed_restore() {
        for restore_fails in [false, true] {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            let mut recovery = None;
            let mut writes = [0; 2];
            let mut write_count = 0;
            let result = apply_xp_pcie_gen_override_with_upstream(
                3,
                false,
                PcieSpeed::Gen3,
                3,
                || 1,
                |v| {
                    writes[write_count] = v;
                    write_count += 1;
                    if v == 3 || restore_fails {
                        -1
                    } else {
                        0
                    }
                },
                &mut regs,
                |_| {},
                &mut recovery,
            );
            assert_eq!(result, Err(NvStatus(0x5b)));
            assert_eq!(writes, [3, 1]);
            assert_eq!(recovery.is_some(), restore_fails);
            assert_eq!(regs.writes, 0);
        }
    }
    #[test]
    fn xp_restore_rejects_narrower_link_with_or_without_retraining() {
        for already_at_baseline_speed in [false, true] {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            regs.train_width = Some(8);
            let mut recovery = None;
            let mut saved = apply_xp_pcie_gen_override_with_upstream(
                0,
                true,
                PcieSpeed::Gen3,
                3,
                || 3,
                |_| 0,
                &mut regs,
                |_| {},
                &mut recovery,
            )
            .unwrap()
            .unwrap();
            assert_eq!(saved.before_width, 16);
            assert_eq!(saved.width, 8);
            assert_eq!(recovery, Some(saved));
            if already_at_baseline_speed {
                regs.lcs = (regs.lcs & !(0xf << 16)) | (1 << 16);
            }
            let triggers = regs.triggers;
            assert_eq!(
                restore_xp_pcie_link_with_upstream(
                    &mut saved,
                    PcieSpeed::Gen3,
                    |_| 0,
                    &mut regs,
                    |_| {},
                ),
                Err(NvStatus(0x65))
            );
            assert_eq!(regs.triggers - triggers, 11);
            assert_eq!((regs.lcs >> 16) & 0xf, 1);
            assert_eq!((regs.lcs >> 20) & 0x3f, 8);
            assert_eq!(
                Some([regs.link_cfg0, regs.xv0, regs.b8c0]),
                saved.saved_registers
            );
            regs.train_width = None;
            assert!(restore_xp_pcie_link_with_upstream(
                &mut saved,
                PcieSpeed::Gen3,
                |_| 0,
                &mut regs,
                |_| {},
            )
            .is_ok());
        }
    }

    #[test]
    fn xp_restore_propagates_final_speed_read_failure() {
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let mut saved = XpLinkSwitchOutcome {
            before: PcieSpeed::Gen1,
            target: PcieSpeed::Gen3,
            after: PcieSpeed::Gen1,
            width: 16,
            before_width: 16,
            changed: true,
            saved_upstream_tls: None,
            saved_registers: Some([regs.link_cfg0, regs.xv0, regs.b8c0]),
            pending_controls: None,
        };
        regs.fail_read_at = Some((NV_XVE_LINK_CONTROL_STATUS, 3));
        assert_eq!(
            restore_xp_pcie_link_with_upstream(
                &mut saved,
                PcieSpeed::Gen3,
                |_| 0,
                &mut regs,
                |_| {},
            ),
            Err(NvStatus(0x5b))
        );
    }

    #[test]
    fn xp_skips_above_gen1_request_on_gen1_only_bridge_without_downshift() {
        let mut regs = MockXpRegs::gp102_gen1_x16();
        regs.lcs = (regs.lcs & !(0xf << 16)) | (2 << 16);
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                3,
                false,
                PcieSpeed::Gen3,
                1,
                || 1,
                |_| panic!("bridge write"),
                &mut regs,
                |_| {},
                &mut None,
            ),
            Ok(None)
        );
        assert_eq!(regs.writes, 0);
        assert_eq!((regs.lcs >> 16) & 0xf, 2);

        // Explicit Gen1 pin still downshifts even on a Gen1-only bridge.
        let out = apply_xp_pcie_gen_override_with_upstream(
            1,
            false,
            PcieSpeed::Gen3,
            1,
            || 1,
            |_| panic!("bridge write"),
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen1);
        assert!(out.changed);
    }

    #[test]
    fn xp_auto_checks_unreadable_bridge_tls_before_waiting_on_xp_idle() {
        let mut regs = MockXpRegs::gp102_gen1_x16();
        regs.link_cfg0 |= XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED;
        regs.stuck_directive = true;
        let mut delays = 0usize;
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                0,
                true,
                PcieSpeed::Gen3,
                3,
                || u32::MAX,
                |_| panic!("bridge write"),
                &mut regs,
                |_| delays += 1,
                &mut None,
            ),
            Ok(None)
        );
        assert_eq!(delays, 0);
        assert_eq!(regs.writes, 0);

        // Both unavailable bridge exits must reject a dead or invalid endpoint link.
        for (cap, tls) in [(u32::MAX, 3), (3, u32::MAX)] {
            let mut dead = MockXpRegs::gp102_gen1_x16();
            dead.lcs = u32::MAX;
            let mut dead_delays = 0usize;
            assert_eq!(
                apply_xp_pcie_gen_override_with_upstream(
                    0,
                    true,
                    PcieSpeed::Gen3,
                    cap,
                    || tls,
                    |_| panic!("bridge write"),
                    &mut dead,
                    |_| dead_delays += 1,
                    &mut None,
                ),
                Err(NvStatus(0x5b))
            );
            assert_eq!(dead_delays, 0);
            assert_eq!(dead.writes, 0);

            let mut zero_width = MockXpRegs::gp102_gen1_x16();
            zero_width.lcs &= !(0x3f << 20);
            assert_eq!(
                apply_xp_pcie_gen_override_with_upstream(
                    0,
                    true,
                    PcieSpeed::Gen3,
                    cap,
                    || tls,
                    |_| panic!("bridge write"),
                    &mut zero_width,
                    |_| {},
                    &mut None,
                ),
                Err(NvStatus(0x40))
            );
            assert_eq!(zero_width.writes, 0);
        }
    }

    #[test]
    fn xp_recovery_record_keeps_consistent_pre_change_sample_after_bridge_tls_write() {
        use core::cell::RefCell;
        struct RefMock<'a>(&'a RefCell<MockXpRegs>);
        impl RegisterIo for RefMock<'_> {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.0.borrow_mut().read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.0.borrow_mut().write32(offset, value)
            }
        }
        let shared = RefCell::new(MockXpRegs::gp102_gen1_x16());
        let mut io = RefMock(&shared);
        let mut recovery = None;
        // Simulate bridge TLS write causing an autonomous retrain from Gen1 x16 -> Gen2 x8
        // before switch_xp_link_speed samples NV_XVE_LINK_CONTROL_STATUS.
        let out = apply_xp_pcie_gen_override_with_upstream(
            3,
            false,
            PcieSpeed::Gen3,
            3,
            || 1,
            |_| {
                let mut regs = shared.borrow_mut();
                regs.lcs = (regs.lcs & !((0xf << 16) | (0x3f << 20))) | (2 << 16) | (8 << 20);
                0
            },
            &mut io,
            |_| {},
            &mut recovery,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.before, PcieSpeed::Gen1);
        assert_eq!(out.before_width, 16);
        assert_eq!(out.after, PcieSpeed::Gen3);
        assert_eq!(recovery, Some(out));
    }

    #[test]
    fn xp_verifies_temporary_controls_before_issuing_change_speed() {
        let base = MockXpRegs::gp102_gen1_x16();
        for (reg, rejected) in [
            (NV_XVE_PRIV_XV_0, base.xv0 | XVE_PRIV_XV_0_CYA_ASPM_MASK),
            (NV_XP_DL_CYA_1, base.b8c0 | XP_DL_CYA_1_SPEED_CHANGE_BIT),
        ] {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            regs.reject_write = Some((reg, rejected));
            let bif = PcieBifState::new(PcieSpeed::Gen3);
            assert_eq!(
                bif.switch_xp_link_speed(&mut regs, PcieSpeed::Gen3, |_| {}),
                Err(NvStatus(0x5b))
            );
            assert_eq!(regs.triggers, 0);
            assert_eq!(regs.xv0, base.xv0);
            assert_eq!(regs.b8c0, base.b8c0);
            assert_eq!(regs.link_cfg0, base.link_cfg0);
        }
    }

    #[test]
    fn xp_restore_retries_until_saved_width_is_reached_and_reports_verified_width() {
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let mut saved = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            3,
            || 3,
            |_| 0,
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(saved.before, PcieSpeed::Gen1);
        assert_eq!(saved.before_width, 16);

        // First restore directive settles at Gen1 x8; second reaches Gen1 x16.
        regs.first_trigger_width = Some(8);
        let before_triggers = regs.triggers;
        let restored = restore_xp_pcie_link_with_upstream(
            &mut saved,
            PcieSpeed::Gen3,
            |_| 0,
            &mut regs,
            |_| {},
        )
        .unwrap();
        assert_eq!(regs.triggers - before_triggers, 2);
        assert_eq!(restored.after, PcieSpeed::Gen1);
        assert_eq!(restored.width, 16);
    }

    #[test]
    fn xp_auto_skips_unavailable_capability_probe_but_fails_on_unsafe_link() {
        let probe_regs = [
            NV_XVE_LINK_CAPABILITIES,
            NV_XVE_LINK_CONTROL_STATUS_2,
            NV_XP_DL_MGR_0,
            NV_PBUS_PCIE_CAP,
            NV_XVE_PRIV_XV_0,
            NV_XP_DL_CYA_1,
        ];
        for reg in probe_regs {
            for use_err in [false, true] {
                let mut regs = MockXpRegs::gp102_gen1_x16();
                if use_err {
                    regs.fail_read_at = Some((reg, 0));
                } else {
                    match reg {
                        NV_XVE_LINK_CAPABILITIES => regs.lnkcap = u32::MAX,
                        NV_XVE_LINK_CONTROL_STATUS_2 => regs.lcs2 = u32::MAX,
                        NV_XP_DL_MGR_0 => regs.dl_mgr0 = u32::MAX,
                        NV_PBUS_PCIE_CAP => regs.pbus_cap = u32::MAX,
                        NV_XVE_PRIV_XV_0 => regs.xv0 = u32::MAX,
                        NV_XP_DL_CYA_1 => regs.b8c0 = u32::MAX,
                        _ => unreachable!(),
                    }
                }
                let mut recovery = None;
                assert_eq!(
                    apply_xp_pcie_gen_override_with_upstream(
                        0,
                        true,
                        PcieSpeed::Gen3,
                        3,
                        || 3,
                        |_| panic!("bridge write"),
                        &mut regs,
                        |_| {},
                        &mut recovery,
                    ),
                    Ok(None),
                    "default auto must skip unavailable probe reg {reg:#x} (err={use_err})"
                );
                assert_eq!(regs.writes, 0);
                assert!(recovery.is_none());

                // Explicit override still fails closed on the same unavailable register.
                let mut explicit = MockXpRegs::gp102_gen1_x16();
                if use_err {
                    explicit.fail_read_at = Some((reg, 0));
                } else {
                    match reg {
                        NV_XVE_LINK_CAPABILITIES => explicit.lnkcap = u32::MAX,
                        NV_XVE_LINK_CONTROL_STATUS_2 => explicit.lcs2 = u32::MAX,
                        NV_XP_DL_MGR_0 => explicit.dl_mgr0 = u32::MAX,
                        NV_PBUS_PCIE_CAP => explicit.pbus_cap = u32::MAX,
                        NV_XVE_PRIV_XV_0 => explicit.xv0 = u32::MAX,
                        NV_XP_DL_CYA_1 => explicit.b8c0 = u32::MAX,
                        _ => unreachable!(),
                    }
                }
                assert_eq!(
                    apply_xp_pcie_gen_override_with_upstream(
                        3,
                        false,
                        PcieSpeed::Gen3,
                        3,
                        || 3,
                        |_| panic!("bridge write"),
                        &mut explicit,
                        |_| {},
                        &mut None,
                    ),
                    Err(NvStatus(0x5b)),
                    "explicit override must fail closed on reg {reg:#x} (err={use_err})"
                );
                assert_eq!(explicit.writes, 0);
            }
        }

        // Evidence the current link itself is unsafe still fails closed on default policy.
        let mut dead_lcs = MockXpRegs::gp102_gen1_x16();
        dead_lcs.lcs = u32::MAX;
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                0,
                true,
                PcieSpeed::Gen3,
                3,
                || 3,
                |_| panic!("bridge write"),
                &mut dead_lcs,
                |_| {},
                &mut None,
            ),
            Err(NvStatus(0x5b))
        );

        let mut bad_speed = MockXpRegs::gp102_gen1_x16();
        bad_speed.lcs &= !(0xf << 16);
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                0,
                true,
                PcieSpeed::Gen3,
                3,
                || 3,
                |_| panic!("bridge write"),
                &mut bad_speed,
                |_| {},
                &mut None,
            ),
            Err(NvStatus(0x40))
        );

        // Link drops mid-probe (capability read fails and live-link recheck sees dead LCS).
        struct DropMidProbe {
            inner: MockXpRegs,
        }
        impl RegisterIo for DropMidProbe {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == NV_XP_DL_MGR_0 {
                    self.inner.lcs = u32::MAX;
                    return Ok(u32::MAX);
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }
        let mut drop_io = DropMidProbe {
            inner: MockXpRegs::gp102_gen1_x16(),
        };
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                0,
                true,
                PcieSpeed::Gen3,
                3,
                || 3,
                |_| panic!("bridge write"),
                &mut drop_io,
                |_| {},
                &mut None,
            ),
            Err(NvStatus(0x5b))
        );
        assert_eq!(drop_io.inner.writes, 0);
    }

    #[test]
    fn xp_busy_cleanup_wait_marks_pending_controls_until_settled_recovery() {
        // 1. Busy cleanup wait during apply: records pending temporary controls and returns
        //    STATE_IN_USE (distinct from ordinary retrain timeout where controls are unwound).
        for settled_speed in [1u32, 3u32] {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            let orig_cfg = regs.link_cfg0;
            let orig_xv0 = regs.xv0;
            let orig_b8c0 = regs.b8c0;
            regs.stuck_directive = true;
            let mut recovery = None;
            assert_eq!(
                apply_xp_pcie_gen_override_with_upstream(
                    0,
                    true,
                    PcieSpeed::Gen3,
                    3,
                    || 3,
                    |_| 0,
                    &mut regs,
                    |_| {},
                    &mut recovery,
                ),
                Err(NvStatus::STATE_IN_USE)
            );
            let mut saved = recovery.unwrap();
            assert_eq!(saved.pending_controls, Some([orig_xv0, orig_b8c0]));
            assert_eq!(regs.xv0, orig_xv0 | XVE_PRIV_XV_0_CYA_ASPM_MASK);
            assert_eq!(regs.b8c0, orig_b8c0 | XP_DL_CYA_1_SPEED_CHANGE_BIT);

            // Retry while directive is still busy keeps pending_controls and avoids touching them.
            assert_eq!(
                restore_xp_pcie_link_with_upstream(
                    &mut saved,
                    PcieSpeed::Gen3,
                    |_| 0,
                    &mut regs,
                    |_| {},
                ),
                Err(NvStatus::STATE_IN_USE)
            );
            assert_eq!(saved.pending_controls, Some([orig_xv0, orig_b8c0]));
            assert_eq!(regs.xv0, orig_xv0 | XVE_PRIV_XV_0_CYA_ASPM_MASK);
            assert_eq!(regs.b8c0, orig_b8c0 | XP_DL_CYA_1_SPEED_CHANGE_BIT);

            // Once directive settles (at Gen1 or Gen3), retry restores link + both temporary controls.
            regs.stuck_directive = false;
            regs.link_cfg0 &= !XP_LINK_CONFIG_DIRECTIVE_MASK;
            regs.lcs = (regs.lcs & !(0xf << 16)) | (settled_speed << 16);
            let restored = restore_xp_pcie_link_with_upstream(
                &mut saved,
                PcieSpeed::Gen3,
                |_| 0,
                &mut regs,
                |_| {},
            )
            .unwrap();
            assert_eq!(saved.pending_controls, None);
            assert_eq!(restored.pending_controls, None);
            assert_eq!((regs.lcs >> 16) & 0xf, 1);
            assert_eq!(regs.link_cfg0, orig_cfg);
            assert_eq!(regs.xv0, orig_xv0);
            assert_eq!(regs.b8c0, orig_b8c0);
        }

        // 2. Busy cleanup wait during teardown restore: updates retained baseline with pending
        //    temporary controls even if saved_registers was absent, and restores them once settled.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let orig_xv0 = regs.xv0;
        let orig_b8c0 = regs.b8c0;
        let mut saved = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            3,
            || 3,
            |_| 0,
            &mut regs,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(saved.pending_controls, None);
        saved.saved_registers = None;
        regs.stuck_directive = true;
        assert_eq!(
            restore_xp_pcie_link_with_upstream(
                &mut saved,
                PcieSpeed::Gen3,
                |_| 0,
                &mut regs,
                |_| {},
            ),
            Err(NvStatus::STATE_IN_USE)
        );
        assert_eq!(saved.pending_controls, Some([orig_xv0, orig_b8c0]));
        assert_eq!(regs.xv0, orig_xv0 | XVE_PRIV_XV_0_CYA_ASPM_MASK);
        assert_eq!(regs.b8c0, orig_b8c0 | XP_DL_CYA_1_SPEED_CHANGE_BIT);

        regs.stuck_directive = false;
        regs.link_cfg0 &= !XP_LINK_CONFIG_DIRECTIVE_MASK;
        let restored = restore_xp_pcie_link_with_upstream(
            &mut saved,
            PcieSpeed::Gen3,
            |_| 0,
            &mut regs,
            |_| {},
        )
        .unwrap();
        assert_eq!(saved.pending_controls, None);
        assert_eq!(restored.pending_controls, None);
        assert_eq!((regs.lcs >> 16) & 0xf, 1);
        assert_eq!(regs.xv0, orig_xv0);
        assert_eq!(regs.b8c0, orig_b8c0);
    }

    #[test]
    fn xp_rejects_invalid_live_width_before_noop_return() {
        for bad_width in [0u32, 12] {
            for (req_gen, auto_max) in [(0, true), (1, false)] {
                let mut regs = MockXpRegs::gp102_gen1_x16();
                regs.lcs = (bad_width << 20) | (1 << 16);
                regs.lcs2 = 0x001f_0001;
                assert_eq!(
                    apply_xp_pcie_gen_override_with_upstream(
                        req_gen,
                        auto_max,
                        PcieSpeed::Gen3,
                        3,
                        || 1,
                        |_| panic!("bridge write"),
                        &mut regs,
                        |_| {},
                        &mut None,
                    ),
                    Err(NvStatus(0x40))
                );
                assert_eq!(regs.writes, 0);
            }
        }

        // Valid Gen1 x16 with Gen1 BIOS cap still takes the zero-write no-op path.
        let mut healthy = MockXpRegs::gp102_gen1_x16();
        healthy.lcs2 = 0x001f_0001;
        let out = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            3,
            || 1,
            |_| panic!("bridge write"),
            &mut healthy,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert!(!out.changed);
        assert_eq!(out.before, PcieSpeed::Gen1);
        assert_eq!(out.after, PcieSpeed::Gen1);
        assert_eq!(out.width, 16);
        assert_eq!(healthy.writes, 0);
    }

    #[test]
    fn xp_switch_rejects_invalid_negotiated_width_after_retrain() {
        for bad_width in [0u8, 12] {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            let orig = (regs.link_cfg0, regs.xv0, regs.b8c0);
            regs.train_width = Some(bad_width);
            let mut recovery = None;
            assert_eq!(
                apply_xp_pcie_gen_override_with_upstream(
                    0,
                    true,
                    PcieSpeed::Gen3,
                    3,
                    || 3,
                    |_| 0,
                    &mut regs,
                    |_| {},
                    &mut recovery,
                ),
                Err(NvStatus(0x65))
            );
            assert_eq!(regs.triggers, 11);
            assert_eq!((regs.link_cfg0, regs.xv0, regs.b8c0), orig);
            let mut saved = recovery.unwrap();
            assert_eq!(saved.before, PcieSpeed::Gen1);
            assert_eq!(saved.before_width, 16);
            regs.train_width = None;
            let restored = restore_xp_pcie_link_with_upstream(
                &mut saved,
                PcieSpeed::Gen3,
                |_| 0,
                &mut regs,
                |_| {},
            )
            .unwrap();
            assert_eq!(restored.after, PcieSpeed::Gen1);
            assert_eq!(restored.width, 16);
        }

        // Valid narrower width (x8) is still accepted for an ordinary switch.
        let mut narrower = MockXpRegs::gp102_gen1_x16();
        narrower.train_width = Some(8);
        let out = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            3,
            || 3,
            |_| 0,
            &mut narrower,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen3);
        assert_eq!(out.width, 8);
    }

    #[test]
    fn xp_auto_does_not_downshift_link_trained_above_target_before_directive() {
        struct TrainUpAfterFirstLcs {
            inner: MockXpRegs,
            lcs_reads: usize,
            next_gen: u32,
        }
        impl RegisterIo for TrainUpAfterFirstLcs {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == NV_XVE_LINK_CONTROL_STATUS {
                    self.lcs_reads += 1;
                    if self.lcs_reads == 2 {
                        self.inner.lcs = (self.inner.lcs & !(0xf << 16)) | (self.next_gen << 16);
                    }
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }

        // Auto target is Gen2 (BIOS cap), link trains Gen1 -> Gen3 before directive: must skip.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        regs.lcs2 = 0x001f_0002;
        let mut io = TrainUpAfterFirstLcs {
            inner: regs,
            lcs_reads: 0,
            next_gen: 3,
        };
        let mut recovery = None;
        let out = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            3,
            || 2,
            |_| panic!("bridge write"),
            &mut io,
            |_| {},
            &mut recovery,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.before, PcieSpeed::Gen3);
        assert_eq!(out.target, PcieSpeed::Gen3);
        assert_eq!(out.after, PcieSpeed::Gen3);
        assert!(!out.changed);
        assert!(recovery.is_none());
        assert_eq!(io.inner.writes, 0);
        assert_eq!(io.inner.triggers, 0);
        assert_eq!((io.inner.lcs >> 16) & 0xf, 3);

        // Auto target is Gen3, link trains Gen1 -> Gen2 before directive: upgrades and records Gen2.
        let mut io2 = TrainUpAfterFirstLcs {
            inner: MockXpRegs::gp102_gen1_x16(),
            lcs_reads: 0,
            next_gen: 2,
        };
        let mut recovery2 = None;
        let out2 = apply_xp_pcie_gen_override_with_upstream(
            0,
            true,
            PcieSpeed::Gen3,
            3,
            || 3,
            |_| panic!("bridge write"),
            &mut io2,
            |_| {},
            &mut recovery2,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out2.before, PcieSpeed::Gen2);
        assert_eq!(out2.after, PcieSpeed::Gen3);
        assert!(out2.changed);
        assert_eq!(recovery2.unwrap().before, PcieSpeed::Gen2);

        // Explicit Gen1 pin still lowers a link that trained up to Gen3 before the directive.
        let mut pin_regs = MockXpRegs::gp102_gen1_x16();
        pin_regs.lcs = (pin_regs.lcs & !(0xf << 16)) | (2 << 16);
        let mut io3 = TrainUpAfterFirstLcs {
            inner: pin_regs,
            lcs_reads: 0,
            next_gen: 3,
        };
        let out3 = apply_xp_pcie_gen_override_with_upstream(
            1,
            false,
            PcieSpeed::Gen3,
            3,
            || 3,
            |_| panic!("bridge write"),
            &mut io3,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out3.before, PcieSpeed::Gen3);
        assert_eq!(out3.after, PcieSpeed::Gen1);
        assert!(out3.changed);
        assert_eq!(io3.inner.triggers, 1);
    }

    #[test]
    fn xp_explicit_upshift_refuses_unreadable_bridge_tls_keeping_no_bridge_and_gen1() {
        for req_gen in [2u32, 3] {
            for bad_tls in [u32::MAX, 0] {
                let mut regs = MockXpRegs::gp102_gen1_x16();
                let mut recovery = None;
                assert_eq!(
                    apply_xp_pcie_gen_override_with_upstream(
                        req_gen,
                        false,
                        PcieSpeed::Gen3,
                        3,
                        || bad_tls,
                        |_| panic!("bridge write"),
                        &mut regs,
                        |_| {},
                        &mut recovery,
                    ),
                    Err(XP_ERR_BRIDGE_TLS_READ)
                );
                assert_eq!(regs.writes, 0);
                assert_eq!(regs.triggers, 0);
                assert!(recovery.is_none());
            }
        }

        // No-bridge case still allows explicit upshift without bridge writes.
        let mut no_bridge = MockXpRegs::gp102_gen1_x16();
        let out = apply_xp_pcie_gen_override_with_upstream(
            3,
            false,
            PcieSpeed::Gen3,
            0,
            || 0,
            |_| panic!("bridge write"),
            &mut no_bridge,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen3);
        assert!(out.changed);

        // Explicit Gen1 pin stays unchanged even with unreadable bridge TLS.
        let mut gen1 = MockXpRegs::gp102_gen1_x16();
        let noop = apply_xp_pcie_gen_override_with_upstream(
            1,
            false,
            PcieSpeed::Gen3,
            3,
            || u32::MAX,
            |_| panic!("bridge write"),
            &mut gen1,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(noop.after, PcieSpeed::Gen1);
        assert!(!noop.changed);
        assert_eq!(gen1.writes, 0);

        let mut gen3 = MockXpRegs::gp102_gen1_x16();
        gen3.lcs = (gen3.lcs & !(0xf << 16)) | (3 << 16);
        let down = apply_xp_pcie_gen_override_with_upstream(
            1,
            false,
            PcieSpeed::Gen3,
            3,
            || u32::MAX,
            |_| panic!("bridge write"),
            &mut gen3,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(down.after, PcieSpeed::Gen1);
        assert!(down.changed);
    }

    #[test]
    fn xp_auto_skips_preflight_busy_directive_before_writes_but_blocks_dead_link() {
        // 1. Pre-existing busy directive at initial idle check with healthy link: auto skips.
        let mut busy = MockXpRegs::gp102_gen1_x16();
        busy.link_cfg0 |= XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED;
        let mut recovery = None;
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                0,
                true,
                PcieSpeed::Gen3,
                3,
                || 3,
                |_| panic!("bridge write"),
                &mut busy,
                |_| {},
                &mut recovery,
            ),
            Ok(None)
        );
        assert!(recovery.is_none());
        assert_eq!(busy.writes, 0);

        // 2. Same pre-existing busy directive on explicit request still fails closed.
        let mut explicit = MockXpRegs::gp102_gen1_x16();
        explicit.link_cfg0 |= XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED;
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                3,
                false,
                PcieSpeed::Gen3,
                3,
                || 3,
                |_| panic!("bridge write"),
                &mut explicit,
                |_| {},
                &mut None,
            ),
            Err(NvStatus(0x65))
        );
        assert_eq!(explicit.writes, 0);

        // 3. Pre-existing busy directive with dead/invalid live link still blocks admission.
        let mut dead = MockXpRegs::gp102_gen1_x16();
        dead.link_cfg0 |= XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED;
        dead.lcs = u32::MAX;
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                0,
                true,
                PcieSpeed::Gen3,
                3,
                || 3,
                |_| panic!("bridge write"),
                &mut dead,
                |_| {},
                &mut None,
            ),
            Err(NvStatus(0x5b))
        );
        assert_eq!(dead.writes, 0);

        // 4. Busy directive appearing after initial probe but before any XP write: auto skips.
        struct BusyOnSecondIdle {
            inner: MockXpRegs,
            cfg_reads: usize,
        }
        impl RegisterIo for BusyOnSecondIdle {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == NV_XP_PL_LINK_CONFIG_0 {
                    self.cfg_reads += 1;
                    if self.cfg_reads >= 2 {
                        return Ok(self.inner.link_cfg0 | XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED);
                    }
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }
        let mut late_busy = BusyOnSecondIdle {
            inner: MockXpRegs::gp102_gen1_x16(),
            cfg_reads: 0,
        };
        let mut late_recovery = None;
        assert_eq!(
            apply_xp_pcie_gen_override_with_upstream(
                0,
                true,
                PcieSpeed::Gen3,
                3,
                || 3,
                |_| panic!("bridge write"),
                &mut late_busy,
                |_| {},
                &mut late_recovery,
            ),
            Ok(None)
        );
        assert!(late_recovery.is_none());
        assert_eq!(late_busy.inner.writes, 0);
    }

    #[test]
    fn xp_auto_does_not_skip_observed_lost_or_invalid_live_link_after_later_healthy_read() {
        struct TransientFaultOnSecondRead {
            inner: MockXpRegs,
            reg: u32,
            reads: usize,
            lcs_reads: usize,
            fault: Result<u32, NvStatus>,
        }
        impl RegisterIo for TransientFaultOnSecondRead {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == NV_XVE_LINK_CONTROL_STATUS {
                    self.lcs_reads += 1;
                }
                if offset == self.reg {
                    self.reads += 1;
                    if self.reads == 2 {
                        return self.fault;
                    }
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }

        // An observed lost/invalid live link inside switch_xp_link_with_pending must fail
        // rather than re-reading LCS and skipping as Ok(None).
        for (fault, expected) in [
            (Ok(u32::MAX), NvStatus(0x5b)),
            (Err(NvStatus(0x5b)), NvStatus(0x5b)),
            (Ok(0), NvStatus(0x40)),
        ] {
            let mut io = TransientFaultOnSecondRead {
                inner: MockXpRegs::gp102_gen1_x16(),
                reg: NV_XVE_LINK_CONTROL_STATUS,
                reads: 0,
                lcs_reads: 0,
                fault,
            };
            let mut recovery = None;
            assert_eq!(
                apply_xp_pcie_gen_override_with_upstream(
                    0,
                    true,
                    PcieSpeed::Gen3,
                    3,
                    || 3,
                    |_| panic!("bridge write"),
                    &mut io,
                    |_| {},
                    &mut recovery,
                ),
                Err(expected)
            );
            assert!(recovery.is_none());
            assert_eq!(io.inner.writes, 0);
            assert_eq!(io.inner.triggers, 0);
            assert_eq!(io.lcs_reads, 2);
        }

        // Unreadable pre-write control registers inside switch_xp_link_with_pending still
        // keep the healthy-link auto skip.
        for reg in [NV_XVE_PRIV_XV_0, NV_XP_DL_CYA_1] {
            for fault in [Ok(u32::MAX), Err(NvStatus(0x5b))] {
                let mut io = TransientFaultOnSecondRead {
                    inner: MockXpRegs::gp102_gen1_x16(),
                    reg,
                    reads: 0,
                    lcs_reads: 0,
                    fault,
                };
                let mut recovery = None;
                assert_eq!(
                    apply_xp_pcie_gen_override_with_upstream(
                        0,
                        true,
                        PcieSpeed::Gen3,
                        3,
                        || 3,
                        |_| panic!("bridge write"),
                        &mut io,
                        |_| {},
                        &mut recovery,
                    ),
                    Ok(None)
                );
                assert!(recovery.is_none());
                assert_eq!(io.inner.writes, 0);
                assert_eq!(io.lcs_reads, 3);
            }
        }
    }

    #[test]
    fn xp_explicit_upshift_refuses_unreadable_bridge_tls_when_link_drops_before_switch() {
        struct DropSpeedOnSecondLcs {
            inner: MockXpRegs,
            lcs_reads: usize,
            next_gen: u32,
        }
        impl RegisterIo for DropSpeedOnSecondLcs {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == NV_XVE_LINK_CONTROL_STATUS {
                    self.lcs_reads += 1;
                    if self.lcs_reads == 2 {
                        self.inner.lcs = (self.inner.lcs & !(0xf << 16)) | (self.next_gen << 16);
                    }
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }

        // Outer sample is Gen3 (looks like Gen3->Gen2 downshift), inner sample drops to Gen1:
        // with a present bridge and unreadable TLS, the inner upshift must be refused with zero writes.
        for bad_tls in [u32::MAX, 0] {
            let mut regs = MockXpRegs::gp102_gen1_x16();
            regs.lcs = (regs.lcs & !(0xf << 16)) | (3 << 16);
            let mut io = DropSpeedOnSecondLcs {
                inner: regs,
                lcs_reads: 0,
                next_gen: 1,
            };
            let mut recovery = None;
            assert_eq!(
                apply_xp_pcie_gen_override_with_upstream(
                    2,
                    false,
                    PcieSpeed::Gen3,
                    3,
                    || bad_tls,
                    |_| panic!("bridge write"),
                    &mut io,
                    |_| {},
                    &mut recovery,
                ),
                Err(XP_ERR_BRIDGE_TLS_READ)
            );
            assert!(recovery.is_none());
            assert_eq!(io.inner.writes, 0);
            assert_eq!(io.inner.triggers, 0);
        }

        // Without an upstream bridge, the same Gen3 -> Gen1 drop still upshifts to Gen2.
        let mut no_bridge = MockXpRegs::gp102_gen1_x16();
        no_bridge.lcs = (no_bridge.lcs & !(0xf << 16)) | (3 << 16);
        let mut io_no_bridge = DropSpeedOnSecondLcs {
            inner: no_bridge,
            lcs_reads: 0,
            next_gen: 1,
        };
        let out = apply_xp_pcie_gen_override_with_upstream(
            2,
            false,
            PcieSpeed::Gen3,
            0,
            || 0,
            |_| panic!("bridge write"),
            &mut io_no_bridge,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.before, PcieSpeed::Gen1);
        assert_eq!(out.after, PcieSpeed::Gen2);
        assert!(out.changed);

        // Explicit Gen1 downshift with unreadable bridge TLS remains unchanged even if speed drops Gen3 -> Gen2.
        let mut gen1_regs = MockXpRegs::gp102_gen1_x16();
        gen1_regs.lcs = (gen1_regs.lcs & !(0xf << 16)) | (3 << 16);
        let mut io_gen1 = DropSpeedOnSecondLcs {
            inner: gen1_regs,
            lcs_reads: 0,
            next_gen: 2,
        };
        let down = apply_xp_pcie_gen_override_with_upstream(
            1,
            false,
            PcieSpeed::Gen3,
            3,
            || u32::MAX,
            |_| panic!("bridge write"),
            &mut io_gen1,
            |_| {},
            &mut None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(down.before, PcieSpeed::Gen2);
        assert_eq!(down.after, PcieSpeed::Gen1);
        assert!(down.changed);
    }
}
