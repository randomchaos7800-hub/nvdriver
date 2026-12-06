//! Offline GP10x PROM parser report for host testing (excluded from kernel builds).
//!
//! Usage:
//!   GP10X_PROM_ROM=/path/to/prom.bin cargo run -p nv-rs-core --example inspect_gp10x_prom
//! Optional overrides:
//!   GP10X_BOOT0=0x132000a1   (defaults to GP102 A01 `0x132000a1`)
//!   GP10X_PCI_ID=0x1b3810de  (defaults to PCIR device/vendor or checks P40 + 1080 Ti)
//!   GP10X_POWER_CAP_W=150    (optional gp10x_boost3_power_cap_w preview in decimal watts)

use nv_rs_core::gpu::{
    gp107_clock_domains::ClockDomains,
    gp107_clock_fll::{self, LUT_POINTS},
    gp107_clock_programs::{ClockPrograms, VfSource},
    gp107_clock_pstate::{BoostClock, ClockPstates},
    gp107_clock_thermal::ClockThermal,
    gp107_clock_transition::{BoostAnchor, GPC2CLK},
    gp107_clock_vfe::ClockVfe,
    gp107_voltage,
    gp10x_boost3::{
        boost_anchor_for_pci_id, Boost3Refusal, Boost3VbiosConfig, MAX_LADDER_POINTS,
        PCI_ID_TESLA_P40,
    },
    gp10x_mclk_p0::{ThermalGuard, PCI_ID_GTX_1080_TI},
};
use std::env;
use std::fs;
use std::process::ExitCode;

const DEFAULT_GP102_BOOT0: u32 = 0x1320_00a1;

fn parse_u32_env(name: &str) -> Option<u32> {
    let raw = env::var(name).ok()?;
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u32::from_str_radix(hex, 16).ok()
}

fn parse_dec_u32_env(name: &str) -> Option<u32> {
    env::var(name).ok()?.trim().parse::<u32>().ok()
}

fn print_fll_group(fll: &[u8]) {
    let slots = u16::from_le_bytes([fll[4], fll[5]]);
    let obj_mask = u32::from_le_bytes([fll[8], fll[9], fll[10], fll[11]]);
    let masters = u32::from_le_bytes([fll[0x0c], fll[0x0d], fll[0x0e], fll[0x0f]]);
    let lut_step_uv = u32::from_le_bytes([fll[0x10], fll[0x11], fll[0x12], fll[0x13]]);
    let lut_min_uv = u32::from_le_bytes([fll[0x14], fll[0x15], fll[0x16], fll[0x17]]);
    let lut_entries = fll[0x18];
    let max_min_freq_mhz = u16::from_le_bytes([fll[0x1a], fll[0x1b]]);
    let dvco_1x_mask = u32::from_le_bytes([fll[0x20], fll[0x21], fll[0x22], fll[0x23]]);
    println!(
        "ClockFll::serialize_group: Ok (slots={slots}, enabled={}, mask={obj_mask:#x}, masters={masters:#x}, max_min_freq={max_min_freq_mhz} MHz, lut={lut_entries} pts @ {lut_min_uv} uV +{lut_step_uv} uV, dvco_1x={dvco_1x_mask:#x})",
        obj_mask.count_ones()
    );
    for slot in 0..32usize {
        if obj_mask & (1u32 << slot) == 0 {
            continue;
        }
        let base = 0x30 + slot * 0x40;
        let row = &fll[base..base + 0x40];
        let id = row[4];
        let mdiv = row[5];
        let vin_logic = row[6];
        let vin_sram = row[7];
        let ref_mhz = u16::from_le_bytes([row[0x0a], row[0x0b]]);
        let clk_domain = u32::from_le_bytes([row[0x10], row[0x11], row[0x12], row[0x13]]);
        let ffr_mhz = u16::from_le_bytes([row[0x1e], row[0x1f]]);
        let skip_pldiv = row[0x23];
        let broadcast = u32::from_le_bytes([row[0x28], row[0x29], row[0x2a], row[0x2b]]);
        println!(
            "  FLL[{slot}]: id={id}, dom={clk_domain:#x}, mdiv={mdiv}, ref={ref_mhz} MHz, ffr={ffr_mhz} MHz, vin=({vin_logic},{vin_sram}), skip_pldiv={skip_pldiv}, broadcast={broadcast:#x}"
        );
    }
}

fn offline_fll_ladder_bound(fll_group: &[u8], anchor_mhz: u32, ceiling_mhz: u16) -> Option<usize> {
    let anchor_u16 = u16::try_from(anchor_mhz).ok()?;
    let scale = gp107_clock_fll::frequency_scale(fll_group, GPC2CLK, None).ok()?;
    let mut prev = scale.round_down(anchor_u16);
    let mut count = 1usize;
    if ceiling_mhz > anchor_u16 {
        for mhz in (anchor_u16 + 1)..=ceiling_mhz {
            let rounded = scale.round_down(mhz);
            if rounded > prev {
                prev = rounded;
                count += 1;
                if count >= MAX_LADDER_POINTS {
                    break;
                }
            }
        }
    }
    Some(count)
}

fn pcir_pci_id(raw: &[u8]) -> Option<u32> {
    let pcir_rel = usize::from(u16::from_le_bytes([*raw.get(0x18)?, *raw.get(0x19)?]));
    let hdr = raw.get(pcir_rel..pcir_rel + 8)?;
    if &hdr[0..4] != b"PCIR" {
        return None;
    }
    let vendor = u16::from_le_bytes([hdr[4], hdr[5]]);
    let device = u16::from_le_bytes([hdr[6], hdr[7]]);
    Some((u32::from(device) << 16) | u32::from(vendor))
}

fn select_anchor(pstates: &ClockPstates<'_>, anchor: BoostAnchor) -> Option<BoostClock> {
    match anchor {
        BoostAnchor::BaseOnly => pstates.boost_clock(0),
        BoostAnchor::TurboOrBase => pstates
            .turbo_boost_clock(0)
            .or_else(|| pstates.boost_clock(0)),
    }
}

fn fmt_refusal<T: core::fmt::Debug>(res: Result<T, Boost3Refusal>) -> String {
    match res {
        Ok(val) => format!("Ok({val:?})"),
        Err(reason) => format!("Err({reason:?}: {})", reason.reason()),
    }
}

#[allow(clippy::too_many_arguments)]
fn print_boost3_probe(
    label: &str,
    rom: &[u8],
    boot0: u32,
    pci_id: u32,
    pstates: Option<&ClockPstates<'_>>,
    fll_group: Option<&[u8]>,
    fll_lut_pts: u16,
    power_cap_param_w: u32,
) {
    let probe = Boost3VbiosConfig::probe_rom(rom, boot0, pci_id);
    let anchor = boost_anchor_for_pci_id(pci_id);
    let guard = ThermalGuard::for_pci_id(pci_id);
    println!("Boost3 [{label}] (boot0={boot0:#010x}, pci_id={pci_id:#010x}, anchor={anchor:?}):");
    match probe.profile {
        Some(p) => println!(
            "  profile: {} (anchor={:?}, max_gpc2={} MHz / {:.1} MHz SM, default_cap={} W, max_rated={} W, trust_opt_in={})",
            p.name,
            p.anchor,
            p.max_gpc2_mhz,
            f64::from(p.max_gpc2_mhz) / 2.0,
            p.default_power_cap_mw / 1000,
            p.max_rated_power_mw / 1000,
            p.requires_power_trust_opt_in
        ),
        None => println!("  profile: None"),
    }
    println!(
        "  factory_delta_khz: {}",
        fmt_refusal(probe.factory_delta_khz)
    );
    println!("  rel_vfe_idx:       {}", fmt_refusal(probe.rel_vfe_idx));
    println!(
        "  power_limits_mw:   {}",
        fmt_refusal(probe.power_limits_mw)
    );
    println!("  rated_power_mw:    {}", fmt_refusal(probe.rated_power_mw));
    println!(
        "  thermal_target_c:  {}",
        fmt_refusal(probe.thermal_target_c)
    );
    println!("  ina3221:           {}", fmt_refusal(probe.ina3221));
    println!("  from_rom:          {}", fmt_refusal(probe.config));

    if let Some(p) = probe.profile {
        println!("  decisions:");
        let rated_clk = pstates.and_then(|ps| select_anchor(ps, p.anchor));
        match rated_clk {
            Some(bc) => println!(
                "    rated point:    {} MHz GPC2 ({:.1} MHz SM, pstate P{}, anchor={:?})",
                bc.frequency_mhz,
                f64::from(bc.frequency_mhz) / 2.0,
                bc.pstate_id,
                p.anchor
            ),
            None => println!("    rated point:    unavailable (no VPState anchor)"),
        }
        let delta_mhz = probe
            .factory_delta_khz
            .ok()
            .and_then(|d| u16::try_from(d / 1000).ok())
            .unwrap_or(0);
        let p0_max_gpc2 = pstates
            .and_then(|ps| ps.state_by_id(0))
            .map(|p0| p0.clocks[0].max_mhz)
            .unwrap_or(p.max_gpc2_mhz);
        let eff_ceiling = p0_max_gpc2.saturating_add(delta_mhz).min(p.max_gpc2_mhz);
        match (rated_clk, fll_group) {
            (Some(bc), Some(fll)) => {
                if let Some(steps) = offline_fll_ladder_bound(fll, bc.frequency_mhz, eff_ceiling) {
                    let status = if steps >= 2 {
                        "admissible (>= 2)"
                    } else {
                        "refused (< 2)"
                    };
                    println!(
                        "    ladder length:  <= {steps} FLL grid points ({status}; {}..={eff_ceiling} MHz GPC2 / {:.1}..={:.1} MHz SM; LUT budget={fll_lut_pts}, max={MAX_LADDER_POINTS}; exact live count from PMU VF curve + V_rel(T))",
                        bc.frequency_mhz,
                        f64::from(bc.frequency_mhz) / 2.0,
                        f64::from(eff_ceiling) / 2.0
                    );
                } else {
                    println!("    ladder length:  unavailable (FLL frequency scale failed)");
                }
            }
            _ => println!(
                "    ladder length:  unavailable offline (ceiling={eff_ceiling} MHz GPC2, LUT budget={fll_lut_pts})"
            ),
        }
        match probe.thermal_target_c {
            Ok(target_c) => println!(
                "    thermal target: {target_c} C (guard soft={} C, cooldown={} C, hard={} C, always_active={})",
                guard.soft_trip_default_c(),
                guard.cooldown_default_c(),
                guard.hard_latch_c(),
                guard.always_active()
            ),
            Err(reason) => println!(
                "    thermal target: refused ({reason:?}); guard soft={} C / hard={} C",
                guard.soft_trip_default_c(),
                guard.hard_latch_c()
            ),
        }
        match probe.config {
            Ok(cfg) => {
                let cap_mw = cfg.effective_power_cap_mw(power_cap_param_w);
                let trust_note = if cfg.requires_power_trust_opt_in {
                    "telemetry-only until compared with stock (gp10x_boost3_p40_power_trust=0)"
                } else {
                    "trusted by default"
                };
                println!(
                    "    power cap:      {} W ({cap_mw} mW; param={power_cap_param_w} W, default={} W, bounds={}..={} W; power_trust: {trust_note})",
                    cap_mw / 1000,
                    cfg.default_power_cap_mw / 1000,
                    cfg.min_power_mw / 1000,
                    cfg.rated_power_mw / 1000
                );
            }
            Err(reason) => println!("    power cap:      refused ({reason:?})"),
        }
    }
}

fn main() -> ExitCode {
    let path = env::var_os("GP10X_PROM_ROM")
        .or_else(|| env::var_os("GP102_PROM_ROM"))
        .or_else(|| env::args_os().nth(1));
    let Some(path) = path else {
        eprintln!("Set GP10X_PROM_ROM=/path/to/prom.bin (or pass the path as argv[1]).");
        return ExitCode::FAILURE;
    };

    let raw = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("Failed to read {}: {err}", path.to_string_lossy());
            return ExitCode::FAILURE;
        }
    };

    let mut assembled = vec![0u8; raw.len()];
    let rom: &[u8] = match gp107_voltage::assemble_prom_image(&raw, &mut assembled) {
        Ok(len) => {
            println!(
                "PROM: raw={} B, assembled={} B (PCIR pci_id={:?})",
                raw.len(),
                len,
                pcir_pci_id(&raw).map(|id| format!("{id:#010x}"))
            );
            &assembled[..len]
        }
        Err(status) => {
            println!(
                "PROM: raw={} B, assemble_prom_image={status:?} (parsing raw buffer directly)",
                raw.len()
            );
            &raw
        }
    };

    let pstates = match ClockPstates::from_rom(rom) {
        Ok(pstates) => {
            println!(
                "ClockPstates: Ok (initial=P{}, highest_target={})",
                pstates.initial_id(),
                pstates.highest_target()
            );
            for id in (0..=15u8).rev() {
                if let Some(ps) = pstates.state_by_id(id) {
                    let gpc = ps.clocks[0];
                    let xbar = ps.clocks[1];
                    let mem = ps.clocks[2];
                    let sys = ps.clocks[3];
                    println!(
                        "  P{id}: GPC2={}/{}/{} XBAR2={}/{}/{} MCLK={}/{}/{} SYS2={}/{}/{} PCIe={}/{}/{}",
                        gpc.min_mhz,
                        gpc.nominal_mhz,
                        gpc.max_mhz,
                        xbar.min_mhz,
                        xbar.nominal_mhz,
                        xbar.max_mhz,
                        mem.min_mhz,
                        mem.nominal_mhz,
                        mem.max_mhz,
                        sys.min_mhz,
                        sys.nominal_mhz,
                        sys.max_mhz,
                        ps.pcie.min,
                        ps.pcie.nominal,
                        ps.pcie.max
                    );
                }
            }
            for slot in 0..4 {
                let base = pstates.boost_clock(slot);
                let turbo = pstates.turbo_boost_clock(slot);
                if base.is_some() || turbo.is_some() {
                    println!("  VPState slot {slot}: boost={base:?}, turbo={turbo:?}");
                }
            }
            let p40_anchor = select_anchor(&pstates, BoostAnchor::BaseOnly);
            let ti_anchor = select_anchor(&pstates, BoostAnchor::TurboOrBase);
            println!(
                "  Anchor preview: BaseOnly(P40)={p40_anchor:?}, TurboOrBase(1080Ti)={ti_anchor:?}"
            );
            Some(pstates)
        }
        Err(status) => {
            println!("ClockPstates: Err({status:?})");
            None
        }
    };

    let domains = match ClockDomains::from_rom(rom) {
        Ok(d) => {
            println!(
                "ClockDomains: Ok (programmable_mask={:#x})",
                d.programmable_mask()
            );
            for dom in d.domains() {
                println!(
                    "  dom {}: range={:?}, master={:?}",
                    dom.index, dom.program_range, dom.master_index
                );
            }
            Some(d)
        }
        Err(status) => {
            println!("ClockDomains: Err({status:?})");
            None
        }
    };

    let mut fll_lut_pts = 0u16;
    let programs = match ClockPrograms::from_rom(rom) {
        Ok(p) => {
            println!("ClockPrograms: Ok ({} entries)", p.len());
            if let Some(ref d) = domains {
                let mut total = 0u16;
                let mut fll_pts = 0u16;
                let mut freq_pts = 0u16;
                match p.visit_vf_programs(d, LUT_POINTS, |prog| {
                    let count = prog.last - prog.first + 1;
                    total += count;
                    match prog.source {
                        VfSource::FllVoltage => {
                            fll_pts += count;
                            println!(
                                "  VF prog {} (FLL): points {}..={} (count={}, xbar_ratio={:?}, sys_ratio={:?})",
                                prog.program_index,
                                prog.first,
                                prog.last,
                                count,
                                p.slave_ratio(prog.program_index, 1),
                                p.slave_ratio(prog.program_index, 3)
                            );
                        }
                        VfSource::Frequency { max_mhz, step_mhz } => {
                            freq_pts += count;
                            println!(
                                "  VF prog {} (FREQ max={} step={}): points {}..={} (count={})",
                                prog.program_index, prog.first, prog.last, max_mhz, step_mhz, count
                            );
                        }
                    }
                    Ok(())
                }) {
                    Ok(()) => {
                        fll_lut_pts = fll_pts;
                        println!(
                            "  visit_vf_programs: Ok (total={total}, fll={fll_pts}, freq={freq_pts})"
                        );
                    }
                    Err(status) => println!("  visit_vf_programs: Err({status:?})"),
                }
            }
            Some(p)
        }
        Err(status) => {
            println!("ClockPrograms: Err({status:?})");
            None
        }
    };

    match ClockVfe::from_rom(rom) {
        Ok(vfe) => {
            let vfe_check = programs.as_ref().map(|p| p.validate_vfe(&vfe));
            println!("ClockVfe: Ok (validate_vfe={vfe_check:?})");
        }
        Err(status) => println!("ClockVfe: Err({status:?})"),
    }

    match ClockThermal::from_rom(rom) {
        Ok(_) => println!("ClockThermal: Ok"),
        Err(status) => println!("ClockThermal: Err({status:?})"),
    }

    let fll_group = if let Some(ref d) = domains {
        let mut fll_buf = vec![0u8; gp107_clock_fll::GROUP_BYTES];
        match gp107_clock_fll::serialize_group(rom, d, &mut fll_buf) {
            Ok(()) => {
                print_fll_group(&fll_buf);
                Some(fll_buf)
            }
            Err(status) => {
                println!("ClockFll::serialize_group: Err({status:?})");
                None
            }
        }
    } else {
        None
    };

    let boot0 = parse_u32_env("GP10X_BOOT0").unwrap_or(DEFAULT_GP102_BOOT0);
    let power_cap_param_w = parse_dec_u32_env("GP10X_POWER_CAP_W").unwrap_or(0);
    if let Some(pci_id) = parse_u32_env("GP10X_PCI_ID") {
        print_boost3_probe(
            "override",
            rom,
            boot0,
            pci_id,
            pstates.as_ref(),
            fll_group.as_deref(),
            fll_lut_pts,
            power_cap_param_w,
        );
    } else {
        if let Some(detected) = pcir_pci_id(&raw) {
            if detected != PCI_ID_TESLA_P40 && detected != PCI_ID_GTX_1080_TI {
                print_boost3_probe(
                    "detected",
                    rom,
                    boot0,
                    detected,
                    pstates.as_ref(),
                    fll_group.as_deref(),
                    fll_lut_pts,
                    power_cap_param_w,
                );
            }
        }
        print_boost3_probe(
            "Tesla P40",
            rom,
            boot0,
            PCI_ID_TESLA_P40,
            pstates.as_ref(),
            fll_group.as_deref(),
            fll_lut_pts,
            power_cap_param_w,
        );
        print_boost3_probe(
            "GTX 1080 Ti",
            rom,
            boot0,
            PCI_ID_GTX_1080_TI,
            pstates.as_ref(),
            fll_group.as_deref(),
            fll_lut_pts,
            power_cap_param_w,
        );
    }

    ExitCode::SUCCESS
}
