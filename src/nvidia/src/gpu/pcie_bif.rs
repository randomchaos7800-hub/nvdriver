//! PCIe Gen1–Gen5 Link Speed Switching & ASPM Controller (`OBJBIF`).
//!
//! Implements GV100–Blackwell XVE/XP PCIe link status inspection, dynamic Gen1–Gen5
//! target link speed programming, and ASPM L0s/L1 control (`RMEnableASPMAtLoad`,
//! `RMDisableGpuASPMFlags`, `RMBifAggressiveAspm`, `RMAspmL1War3729821`).

use crate::gpu::registers::RegisterIo;
use nv_rs_abi::NvStatus;

/// `NV_PBUS_PCIE_CAP` (`gf100.c`: bit 0 = PCIe gen2+, bit 7 = full-speed cap).
pub const NV_PBUS_PCIE_CAP: u32 = 0x0002_241c;
/// `NV_XVE_LINK_CAPABILITIES` (PCIe capability Link Capabilities mirrored in BAR0; `[3:0]` = max speed).
pub const NV_XVE_LINK_CAPABILITIES: u32 = 0x0008_8084;
/// `NV_XVE_LINK_CONTROL_STATUS` (PCIe capability Link Control/Status mirrored in BAR0).
pub const NV_XVE_LINK_CONTROL_STATUS: u32 = 0x0008_8088;
/// `NV_XVE_LINK_CONTROL_STATUS_2` (Target Link Speed in bits `[3:0]`).
pub const NV_XVE_LINK_CONTROL_STATUS_2: u32 = 0x0008_80a8;
/// `NV_XVE_PRIV_XV_0` (ASPM CYAs / L0s & L1 hardware disables).
pub const NV_XVE_PRIV_XV_0: u32 = 0x0008_8150;
/// `NV_XP_DL_CYA_1` (bit 2 set while XP LTSSM speed switch is in flight).
pub const NV_XP_DL_CYA_1: u32 = 0x0008_b8c0;
/// `NV_XP_PL_LINK_CONFIG_0(0)` (Kepler–Volta XP physical-layer speed/width & LTSSM directive).
pub const NV_XP_PL_LINK_CONFIG_0: u32 = 0x0008_c040;
/// `NV_XP_DL_MGR_0` (`gk104.c`: bit 2 = gen2+, `[17:16]` = cap speed, `[21:20]` = hw max speed).
pub const NV_XP_DL_MGR_0: u32 = 0x0008_c1c0;

pub const LINK_CTRL_RETRAIN_BIT: u32 = 1 << 5;
pub const LINK_STATUS_TRAINING_BIT: u32 = 1 << 27;
pub const LINK_CTRL_ASPM_MASK: u32 = 0x3;
/// `NV_XVE_PRIV_XV_0` bits `[8:7]`: mask ASPM L0s/L1 while switching PCIe link rate.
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

/// PCIe Active State Power Management (ASPM) mode (`LINK_CONTROL[1:0]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AspmMode {
    Disabled = 0,
    L0s = 1,
    L1 = 2,
    L0sL1 = 3,
}

/// Result of an XP physical-layer PCIe link speed transition (`NV_XP_PL_LINK_CONFIG_0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XpLinkSwitchOutcome {
    pub before: PcieSpeed,
    pub after: PcieSpeed,
    pub width: u8,
    pub changed: bool,
}

/// Encodes `NV_XP_PL_LINK_CONFIG_0[19:18]` (`MAX_LINK_RATE`) for Gen1–Gen3.
pub const fn xp_rate_bits(speed: PcieSpeed) -> Option<u32> {
    match speed {
        PcieSpeed::Gen1 => Some(0x0008_0000),
        PcieSpeed::Gen2 => Some(0x0004_0000),
        PcieSpeed::Gen3 => Some(0x0000_0000),
        PcieSpeed::Gen4 | PcieSpeed::Gen5 => None,
    }
}

/// Encodes `NV_XP_PL_LINK_CONFIG_0[22:20]` (`TARGET_LINK_WIDTH`) for standard PCIe widths.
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
/// `NV_PBUS_PCIE_CAP` (`0x2241c`), matching Nouveau `gk104.c`/`gf100.c`.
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

/// Computes the safe effective Gen1–Gen3 XP link speed target by intersecting endpoint,
/// upstream bridge, XVE link-cap, BIOS `LnkCtl2`, and XP DL manager limits.
pub fn resolve_xp_target(
    requested: Option<PcieSpeed>,
    endpoint_lnkcap: u32,
    upstream_lnkcap: u32,
    xve_lnkcap: u32,
    xve_lnkctl2: u32,
    dl_mgr_0: u32,
    pbus_cap: u32,
) -> PcieSpeed {
    if endpoint_lnkcap == u32::MAX
        || upstream_lnkcap == u32::MAX
        || xve_lnkcap == u32::MAX
        || xve_lnkctl2 == u32::MAX
    {
        return PcieSpeed::Gen1;
    }
    let ep_cap = PcieSpeed::from_raw((endpoint_lnkcap & 0xf) as u8).unwrap_or(PcieSpeed::Gen1);
    let up_cap = PcieSpeed::from_raw((upstream_lnkcap & 0xf) as u8).unwrap_or(PcieSpeed::Gen1);
    let xve_cap = PcieSpeed::from_raw((xve_lnkcap & 0xf) as u8).unwrap_or(PcieSpeed::Gen1);
    let lnkctl2 = PcieSpeed::from_raw((xve_lnkctl2 & 0xf) as u8).unwrap_or(PcieSpeed::Gen1);
    let xp_cap = decode_xp_max_speed(dl_mgr_0, pbus_cap);
    let ceiling = PcieSpeed::Gen3
        .min(ep_cap)
        .min(up_cap)
        .min(xve_cap)
        .min(lnkctl2)
        .min(xp_cap);
    match requested {
        Some(req) => req.min(ceiling),
        None => ceiling,
    }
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
    /// completion, and rolling back to the original target speed if training times out.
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
        let cur1 = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
        io.write32(NV_XVE_LINK_CONTROL_STATUS, cur1 | LINK_CTRL_RETRAIN_BIT)?;
        let mut trained = false;
        for _ in 0..200 {
            let st = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
            if (st & LINK_STATUS_TRAINING_BIT) == 0 {
                trained = true;
                break;
            }
            delay_us(500);
        }
        if !trained {
            // Roll back target link speed on training timeout.
            let _ = io.write32(NV_XVE_LINK_CONTROL_STATUS_2, orig_lcs2);
            return Err(NvStatus(0x65)); // NV_ERR_TIMEOUT
        }
        let after = self.read_link_status(io)?.speed;
        Ok((before, after))
    }

    /// Switches PCIe Gen1–Gen3 link speed through the GPU's XP physical layer
    /// (`NV_XP_PL_LINK_CONFIG_0` `0x8c040` LTSSM `CHANGE_SPEED` directive), masking ASPM
    /// CYAs (`0x88150`) and setting `0x8b8c0` bit 2 for the duration of the transition.
    /// Restores `0x8b8c0` and `0x88150` on every exit path and rolls back `MAX_LINK_RATE`
    /// to the observed link speed if training fails.
    pub fn switch_xp_link_speed(
        &self,
        io: &mut impl RegisterIo,
        target: PcieSpeed,
        mut delay_us: impl FnMut(u32),
    ) -> Result<XpLinkSwitchOutcome, NvStatus> {
        if target > self.max_speed {
            return Err(NvStatus(0x1f)); // NV_ERR_INVALID_ARGUMENT
        }
        let rate_bits = xp_rate_bits(target).ok_or(NvStatus(0x1f))?;
        let lcs = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
        if lcs == u32::MAX {
            return Err(NvStatus(0x5b)); // NV_ERR_OPERATING_SYSTEM
        }
        let before = PcieSpeed::from_raw(((lcs >> 16) & 0xf) as u8).ok_or(NvStatus(0x40))?;
        let width = ((lcs >> 20) & 0x3f) as u8;
        let width_bits = xp_width_bits(width).ok_or(NvStatus(0x40))?;
        if before == target {
            return Ok(XpLinkSwitchOutcome {
                before,
                after: before,
                width,
                changed: false,
            });
        }

        let saved_xv0 = io.read32(NV_XVE_PRIV_XV_0)?;
        let saved_b8c0 = io.read32(NV_XP_DL_CYA_1)?;
        if saved_xv0 == u32::MAX || saved_b8c0 == u32::MAX {
            return Err(NvStatus(0x5b));
        }

        // Wait for any prior LTSSM directive to settle before mutating controls.
        let mut initial_cfg = u32::MAX;
        for _ in 0..200 {
            let v = io.read32(NV_XP_PL_LINK_CONFIG_0)?;
            if v != u32::MAX && (v & XP_LINK_CONFIG_DIRECTIVE_MASK) == 0 {
                initial_cfg = v;
                break;
            }
            delay_us(50);
        }
        if initial_cfg == u32::MAX {
            return Err(NvStatus(0x65)); // NV_ERR_TIMEOUT
        }

        io.write32(NV_XVE_PRIV_XV_0, saved_xv0 | XVE_PRIV_XV_0_CYA_ASPM_MASK)?;
        if let Err(err) = io.write32(NV_XP_DL_CYA_1, saved_b8c0 | XP_DL_CYA_1_SPEED_CHANGE_BIT) {
            let _ = io.write32(NV_XVE_PRIV_XV_0, saved_xv0);
            return Err(err);
        }

        let switch_res: Result<PcieSpeed, NvStatus> = (|| {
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
            for _ in 0..11 {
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
                    continue;
                }
                let st = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
                if st != u32::MAX {
                    if let Some(spd) = PcieSpeed::from_raw(((st >> 16) & 0xf) as u8) {
                        observed = spd;
                        if spd == target {
                            reached = true;
                            break;
                        }
                    }
                }
            }
            if !reached {
                if let (Ok(cur), Some(obs_bits)) =
                    (io.read32(NV_XP_PL_LINK_CONFIG_0), xp_rate_bits(observed))
                {
                    if cur != u32::MAX {
                        let _ = io.write32(
                            NV_XP_PL_LINK_CONFIG_0,
                            (cur & !XP_LINK_CONFIG_MAX_LINK_RATE_MASK) | obs_bits,
                        );
                    }
                }
                return Err(NvStatus(0x65));
            }
            Ok(observed)
        })();

        let _ = io.write32(NV_XP_DL_CYA_1, saved_b8c0);
        let _ = io.write32(NV_XVE_PRIV_XV_0, saved_xv0);

        let after = switch_res?;
        let final_width = io
            .read32(NV_XVE_LINK_CONTROL_STATUS)
            .ok()
            .filter(|&v| v != u32::MAX)
            .map_or(width, |v| ((v >> 20) & 0x3f) as u8);
        Ok(XpLinkSwitchOutcome {
            before,
            after,
            width: final_width,
            changed: after != before,
        })
    }

    /// Reads hardware/BIOS capability registers and switches the XP link to the highest safe
    /// generation (or `requested_override`, still clamped to hardware and upstream caps).
    pub fn negotiate_xp_link_speed(
        &self,
        io: &mut impl RegisterIo,
        requested_override: Option<PcieSpeed>,
        endpoint_lnkcap: u32,
        upstream_lnkcap: u32,
        delay_us: impl FnMut(u32),
    ) -> Result<XpLinkSwitchOutcome, NvStatus> {
        let xve_lnkcap = io.read32(NV_XVE_LINK_CAPABILITIES)?;
        let xve_lnkctl2 = io.read32(NV_XVE_LINK_CONTROL_STATUS_2)?;
        let dl_mgr_0 = io.read32(NV_XP_DL_MGR_0)?;
        let pbus_cap = io.read32(NV_PBUS_PCIE_CAP)?;
        let target = resolve_xp_target(
            requested_override,
            endpoint_lnkcap,
            upstream_lnkcap,
            xve_lnkcap,
            xve_lnkctl2,
            dl_mgr_0,
            pbus_cap,
        );
        self.switch_xp_link_speed(io, target, delay_us)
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
        stuck_directive: bool,
        writes: usize,
        saw_aspm_masked: bool,
        saw_b8c0_bit2: bool,
        saw_trigger: bool,
    }

    impl MockXpRegs {
        fn gp102_gen1_x16() -> Self {
            Self {
                pbus_cap: 0x0000_0081,
                lnkcap: 0x0045_3d03,
                lcs: 0x1101_0140,
                lcs2: 0x001f_0003,
                xv0: 0xe000_0015, // ASPM CYA bits 7/8 clear initially
                b8c0: 0x0064_0003,
                link_cfg0: 0x8008_5800,
                dl_mgr0: 0x0003_0036,
                train_to: None,
                stuck_directive: false,
                writes: 0,
                saw_aspm_masked: false,
                saw_b8c0_bit2: false,
                saw_trigger: false,
            }
        }
    }

    impl RegisterIo for MockXpRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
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
            match offset {
                NV_XVE_PRIV_XV_0 => self.xv0 = value,
                NV_XP_DL_CYA_1 => self.b8c0 = value,
                NV_XP_PL_LINK_CONFIG_0 => {
                    if (value & XP_LINK_CONFIG_DIRECTIVE_MASK)
                        == XP_LINK_CONFIG_DIRECTIVE_CHANGE_SPEED
                    {
                        self.saw_trigger = true;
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
                        }
                    } else {
                        self.link_cfg0 = value;
                    }
                }
                _ => {}
            }
            Ok(())
        }
    }

    #[test]
    fn xp_negotiate_switches_gp102_gen1_to_gen3_and_restores_controls() {
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        let out = bif
            .negotiate_xp_link_speed(&mut regs, None, 0x0045_3d03, 0x0045_3d03, |_| {})
            .unwrap();
        assert_eq!(
            out,
            XpLinkSwitchOutcome {
                before: PcieSpeed::Gen1,
                after: PcieSpeed::Gen3,
                width: 16,
                changed: true,
            }
        );
        assert!(regs.saw_trigger);
        assert!(regs.saw_aspm_masked);
        assert!(regs.saw_b8c0_bit2);
        // Hardware controls restored after transition.
        assert_eq!(regs.xv0, 0xe000_0015);
        assert_eq!(regs.b8c0, 0x0064_0003);
        assert_eq!(regs.link_cfg0, 0x8000_5800);
        assert_eq!((regs.lcs >> 16) & 0xf, 3);

        // Teardown downshift Gen3 -> Gen1 also works and leaves Gen1 encoded.
        let down = bif
            .switch_xp_link_speed(&mut regs, PcieSpeed::Gen1, |_| {})
            .unwrap();
        assert_eq!(down.before, PcieSpeed::Gen3);
        assert_eq!(down.after, PcieSpeed::Gen1);
        assert!(down.changed);
        assert_eq!(regs.link_cfg0, 0x8008_5800);
        assert_eq!(regs.xv0, 0xe000_0015);
        assert_eq!(regs.b8c0, 0x0064_0003);
    }

    #[test]
    fn xp_negotiate_clamps_to_upstream_bios_and_override_caps() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);

        // Gen2 upstream bridge clamps Gen3 card to Gen2.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let out = bif
            .negotiate_xp_link_speed(&mut regs, None, 0x0045_3d03, 0x0045_3d02, |_| {})
            .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen2);
        assert_eq!(regs.link_cfg0, 0x8004_5800);

        // BIOS LnkCtl2=2 clamps to Gen2 even when both LnkCaps say Gen3.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        regs.lcs2 = 0x001f_0002;
        let out = bif
            .negotiate_xp_link_speed(&mut regs, None, 0x0045_3d03, 0x0045_3d03, |_| {})
            .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen2);

        // Explicit force_pcie_gen=1 keeps Gen1 with zero MMIO writes.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        let out = bif
            .negotiate_xp_link_speed(
                &mut regs,
                Some(PcieSpeed::Gen1),
                0x0045_3d03,
                0x0045_3d03,
                |_| {},
            )
            .unwrap();
        assert!(!out.changed);
        assert_eq!(regs.writes, 0);

        // Missing PBUS Gen2+ cap or DL_MGR bit 2 clamps to Gen1 with zero writes.
        let mut regs = MockXpRegs::gp102_gen1_x16();
        regs.pbus_cap = 0x01;
        let out = bif
            .negotiate_xp_link_speed(&mut regs, None, 0x0045_3d03, 0x0045_3d03, |_| {})
            .unwrap();
        assert_eq!(out.after, PcieSpeed::Gen1);
        assert_eq!(regs.writes, 0);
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
    fn xp_switch_restores_controls_and_rolls_back_rate_on_failure() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);

        // Busy directive before start fails closed with zero writes.
        let mut busy = MockXpRegs::gp102_gen1_x16();
        busy.link_cfg0 = 0x8008_5801;
        assert_eq!(
            bif.switch_xp_link_speed(&mut busy, PcieSpeed::Gen3, |_| {}),
            Err(NvStatus(0x65))
        );
        assert_eq!(busy.writes, 0);

        // Link trains only to Gen2 when Gen3 was requested: rolls back MAX_LINK_RATE to Gen2
        // and restores 0x8b8c0 / 0x88150.
        let mut capped = MockXpRegs::gp102_gen1_x16();
        capped.train_to = Some(2);
        assert_eq!(
            bif.switch_xp_link_speed(&mut capped, PcieSpeed::Gen3, |_| {}),
            Err(NvStatus(0x65))
        );
        assert_eq!(
            capped.link_cfg0 & XP_LINK_CONFIG_MAX_LINK_RATE_MASK,
            0x0004_0000
        );
        assert_eq!(capped.xv0, 0xe000_0015);
        assert_eq!(capped.b8c0, 0x0064_0003);

        // Dead BAR0 (0xffffffff) fails closed without any writes.
        let mut dead = MockXpRegs::gp102_gen1_x16();
        dead.lcs = u32::MAX;
        assert_eq!(
            bif.switch_xp_link_speed(&mut dead, PcieSpeed::Gen3, |_| {}),
            Err(NvStatus(0x5b))
        );
        assert_eq!(dead.writes, 0);
    }
}
