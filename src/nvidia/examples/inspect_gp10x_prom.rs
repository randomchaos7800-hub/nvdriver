//! Offline GP10x PROM parser report for host testing (excluded from kernel builds).
//!
//! Usage:
//!   GP10X_PROM_ROM=/path/to/prom.bin cargo run -p nv-rs-core --example inspect_gp10x_prom
//! Optional overrides:
//!   GP10X_BOOT0=0x132000a1   (defaults to GP102 A01 `0x132000a1`)
//!   GP10X_PCI_ID=0x1b3810de  (defaults to PCIR device/vendor or checks P40 + 1080 Ti)

use nv_rs_core::gpu::{
    gp107_clock_domains::ClockDomains,
    gp107_clock_fll::{self, LUT_POINTS},
    gp107_clock_programs::{ClockPrograms, VfSource},
    gp107_clock_pstate::{BoostClock, ClockPstates},
    gp107_clock_thermal::ClockThermal,
    gp107_clock_transition::BoostAnchor,
    gp107_clock_vfe::ClockVfe,
    gp107_voltage,
    gp10x_boost3::{boost_anchor_for_pci_id, Boost3Refusal, Boost3VbiosConfig, PCI_ID_TESLA_P40},
    gp10x_mclk_p0::PCI_ID_GTX_1080_TI,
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

fn print_boost3_probe(label: &str, rom: &[u8], boot0: u32, pci_id: u32) {
    let probe = Boost3VbiosConfig::probe_rom(rom, boot0, pci_id);
    let anchor = boost_anchor_for_pci_id(pci_id);
    println!("Boost3 [{label}] (boot0={boot0:#010x}, pci_id={pci_id:#010x}, anchor={anchor:?}):");
    match probe.profile {
        Some(p) => println!(
            "  profile: {} (anchor={:?}, max_gpc2={} MHz, max_rated_power={} mW)",
            p.name, p.anchor, p.max_gpc2_mhz, p.max_rated_power_mw
        ),
        None => println!("  profile: None"),
    }
    println!(
        "  factory_delta_khz: {}",
        fmt_refusal(probe.factory_delta_khz)
    );
    println!("  rel_vfe_idx:       {}", fmt_refusal(probe.rel_vfe_idx));
    println!("  rated_power_mw:    {}", fmt_refusal(probe.rated_power_mw));
    println!(
        "  thermal_target_c:  {}",
        fmt_refusal(probe.thermal_target_c)
    );
    println!("  ina3221:           {}", fmt_refusal(probe.ina3221));
    println!("  from_rom:          {}", fmt_refusal(probe.config));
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

    match ClockPstates::from_rom(rom) {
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
        }
        Err(status) => println!("ClockPstates: Err({status:?})"),
    }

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
                    Ok(()) => println!(
                        "  visit_vf_programs: Ok (total={total}, fll={fll_pts}, freq={freq_pts})"
                    ),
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

    if let Some(ref d) = domains {
        let mut fll_buf = vec![0u8; gp107_clock_fll::GROUP_BYTES];
        match gp107_clock_fll::serialize_group(rom, d, &mut fll_buf) {
            Ok(()) => println!("ClockFll::serialize_group: Ok"),
            Err(status) => println!("ClockFll::serialize_group: Err({status:?})"),
        }
    }

    let boot0 = parse_u32_env("GP10X_BOOT0").unwrap_or(DEFAULT_GP102_BOOT0);
    if let Some(pci_id) = parse_u32_env("GP10X_PCI_ID") {
        print_boost3_probe("override", rom, boot0, pci_id);
    } else {
        if let Some(detected) = pcir_pci_id(&raw) {
            if detected != PCI_ID_TESLA_P40 && detected != PCI_ID_GTX_1080_TI {
                print_boost3_probe("detected", rom, boot0, detected);
            }
        }
        print_boost3_probe("Tesla P40", rom, boot0, PCI_ID_TESLA_P40);
        print_boost3_probe("GTX 1080 Ti", rom, boot0, PCI_ID_GTX_1080_TI);
    }

    ExitCode::SUCCESS
}
