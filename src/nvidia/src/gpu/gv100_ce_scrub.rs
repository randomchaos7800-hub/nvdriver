//! GV100 (`VOLTA_DMA_COPY_A` / `0xC3B5`) physical-VRAM scrubber and copier pushbuffer encoder.
//!
//! Pure, `no_std`, zero-allocation method-stream encoder matching stock 580.178.04
//! `uvm_volta_ce.c` (`uvm_hal_volta_ce_memset_8`, `uvm_hal_volta_ce_memset_1`,
//! `uvm_hal_volta_ce_memcopy`, `uvm_hal_volta_ce_semaphore_release`), `clc3b5.h`,
//! `clc36f.h`, `clb06f.h`, and `cla06fsubch.h` bit-for-bit.

/// Fixed hardware subchannel for Copy Engine (`NVA06F_SUBCHANNEL_COPY_ENGINE`, `cla06fsubch.h:30`).
pub const SUBCH_CE: u32 = 4;

/// Pascal Copy Engine classes (`PASCAL_DMA_COPY_A` on GP100, `PASCAL_DMA_COPY_B` on GP102..GP108).
/// Share the exact `SET_SEMAPHORE_*`, `SET_*_PHYS_MODE`, `OFFSET_*`, `LINE_LENGTH_IN`,
/// `LAUNCH_DMA`, and `SET_REMAP_*` method offsets and physical-copy flags with `0xC3B5`.
pub const CLASS_PASCAL_DMA_COPY_A: u32 = 0xc0b5;
pub const CLASS_PASCAL_DMA_COPY_B: u32 = 0xc1b5;

/// Volta Copy Engine class (`VOLTA_DMA_COPY_A`).
pub const CLASS_VOLTA_DMA_COPY_A: u32 = 0xc3b5;

/// `NVC36F_SET_OBJECT` (`clc36f.h:68`).
pub const METHOD_SET_OBJECT: u32 = 0x0000;
/// `NVC3B5_SET_SEMAPHORE_A/B/PAYLOAD` (`clc3b5.h:39-44`).
pub const METHOD_SET_SEMAPHORE_A: u32 = 0x0240;
pub const METHOD_SET_SEMAPHORE_B: u32 = 0x0244;
pub const METHOD_SET_SEMAPHORE_PAYLOAD: u32 = 0x0248;
/// `NVC3B5_SET_SRC_PHYS_MODE` / `SET_DST_PHYS_MODE` (`clc3b5.h:56-67`).
pub const METHOD_SET_SRC_PHYS_MODE: u32 = 0x0260;
pub const METHOD_SET_DST_PHYS_MODE: u32 = 0x0264;
/// `NVC3B5_SET_*_PHYS_MODE_TARGET_LOCAL_FB` (`0x0`).
pub const PHYS_MODE_LOCAL_FB: u32 = 0x0;
/// `NVC3B5_LAUNCH_DMA` (`clc3b5.h:68`).
pub const METHOD_LAUNCH_DMA: u32 = 0x0300;
/// `NVC3B5_OFFSET_IN_UPPER/LOWER` & `OFFSET_OUT_UPPER/LOWER` (`clc3b5.h:135-142`).
pub const METHOD_OFFSET_IN_UPPER: u32 = 0x0400;
pub const METHOD_OFFSET_OUT_UPPER: u32 = 0x0408;
/// `NVC3B5_LINE_LENGTH_IN` (`clc3b5.h:147`).
pub const METHOD_LINE_LENGTH_IN: u32 = 0x0418;
/// `NVC3B5_SET_REMAP_CONST_A/B/COMPONENTS` (`clc3b5.h:151-202`).
pub const METHOD_SET_REMAP_CONST_A: u32 = 0x0700;
pub const METHOD_SET_REMAP_CONST_B: u32 = 0x0704;
pub const METHOD_SET_REMAP_COMPONENTS: u32 = 0x0708;

/// `SET_REMAP_COMPONENTS` for 8-byte memset (`uvm_volta_ce.c:294-297`):
/// `DST_X=CONST_A (4) | DST_Y=CONST_B (5<<4) | COMPONENT_SIZE=FOUR (3<<16) | NUM_DST_COMPONENTS=TWO (1<<24)`.
pub const REMAP_COMPONENTS_8B: u32 = 4 | (5 << 4) | (3 << 16) | (1 << 24);

/// `SET_REMAP_COMPONENTS` for 1-byte memset (`uvm_volta_ce.c:263-265`):
/// `DST_X=CONST_B (5) | COMPONENT_SIZE=ONE (0) | NUM_DST_COMPONENTS=ONE (0)`.
pub const REMAP_COMPONENTS_1B: u32 = 5;

/// `LAUNCH_DMA` bitfields (`clc3b5.h:68-134`).
pub const LAUNCH_DMA_TRANSFER_NONE: u32 = 0;
pub const LAUNCH_DMA_TRANSFER_PIPELINED: u32 = 1;
pub const LAUNCH_DMA_TRANSFER_NON_PIPELINED: u32 = 2;
pub const LAUNCH_DMA_FLUSH_ENABLE: u32 = 1 << 2;
pub const LAUNCH_DMA_SEMAPHORE_ONE_WORD: u32 = 1 << 3;
pub const LAUNCH_DMA_SRC_PITCH: u32 = 1 << 7;
pub const LAUNCH_DMA_DST_PITCH: u32 = 1 << 8;
pub const LAUNCH_DMA_REMAP_ENABLE: u32 = 1 << 10;
pub const LAUNCH_DMA_SRC_PHYSICAL: u32 = 1 << 12;
pub const LAUNCH_DMA_DST_PHYSICAL: u32 = 1 << 13;
/// `NVC3B5_LAUNCH_DMA_FLUSH_TYPE_SYS` (`0 << 25`): full L2 + sysmem visibility.
pub const LAUNCH_DMA_FLUSH_TYPE_SYS: u32 = 0;

/// Physical `LOCAL_FB` memset flags (no flush / with SYS flush).
pub const LAUNCH_DMA_PHYS_MEMSET: u32 = LAUNCH_DMA_TRANSFER_NON_PIPELINED
    | LAUNCH_DMA_SRC_PITCH
    | LAUNCH_DMA_DST_PITCH
    | LAUNCH_DMA_REMAP_ENABLE
    | LAUNCH_DMA_DST_PHYSICAL;
pub const LAUNCH_DMA_PHYS_MEMSET_FLUSH: u32 =
    LAUNCH_DMA_PHYS_MEMSET | LAUNCH_DMA_FLUSH_ENABLE | LAUNCH_DMA_FLUSH_TYPE_SYS;

/// Physical `LOCAL_FB -> LOCAL_FB` memcopy flags (no flush / with SYS flush).
pub const LAUNCH_DMA_PHYS_MEMCOPY: u32 = LAUNCH_DMA_TRANSFER_NON_PIPELINED
    | LAUNCH_DMA_SRC_PITCH
    | LAUNCH_DMA_DST_PITCH
    | LAUNCH_DMA_SRC_PHYSICAL
    | LAUNCH_DMA_DST_PHYSICAL;
pub const LAUNCH_DMA_PHYS_MEMCOPY_FLUSH: u32 =
    LAUNCH_DMA_PHYS_MEMCOPY | LAUNCH_DMA_FLUSH_ENABLE | LAUNCH_DMA_FLUSH_TYPE_SYS;

/// 1-word semaphore release with SYS flush (`uvm_volta_ce.c:66-69`).
pub const LAUNCH_DMA_SEMAPHORE_RELEASE_SYS: u32 = LAUNCH_DMA_TRANSFER_NONE
    | LAUNCH_DMA_FLUSH_ENABLE
    | LAUNCH_DMA_FLUSH_TYPE_SYS
    | LAUNCH_DMA_SEMAPHORE_ONE_WORD;

/// Maximum bytes transferred per single `LAUNCH_DMA` chunk (256 MiB).
/// For 8-byte memset this is `0x0200_0000` elements (~3.5 ms on GV100 HBM2), keeping every
/// CE submission short and responsive.
pub const MAX_CHUNK_BYTES: u64 = 0x1000_0000;

/// Maximum bytes encoded in a single pushbuffer submission (1 GiB = 4 chunks, ~14 ms on GV100).
pub const MAX_PUSH_BYTES: u64 = 4 * MAX_CHUNK_BYTES;

/// Maximum dwords needed for any single push encoded by this module (<= 256 dwords = 1 KiB).
pub const MAX_PUSH_DWORDS: usize = 256;

/// Encodes a Type-1 incrementing method header (`UVM_METHOD_INC`, `uvm_push_macros.h:129-133`, `clb06f.h:193-208`).
#[inline]
pub const fn method_inc(subch: u32, method_byte_addr: u32, count: u32) -> u32 {
    (1u32 << 29)
        | ((count & 0x1fff) << 16)
        | ((subch & 0x7) << 13)
        | ((method_byte_addr >> 2) & 0xfff)
}

/// Encodes one 64-bit `NVC36F_GP_ENTRY` (`clc36f.h:262-278`) with `PRIV_KERNEL = 1`.
#[inline]
pub const fn encode_gpfifo_entry(pb_gpu_va: u64, dwords: u32) -> [u32; 2] {
    let gp0 = (pb_gpu_va as u32) & !3;
    let gp1 = (((pb_gpu_va >> 32) as u32) & 0xff) | (1u32 << 8) | ((dwords & 0x1f_ffff) << 10);
    [gp0, gp1]
}

#[inline]
fn push_word(out: &mut [u32], len: &mut usize, word: u32) -> bool {
    if *len >= out.len() {
        return false;
    }
    out[*len] = word;
    *len += 1;
    true
}

#[inline]
fn push_semaphore_release(out: &mut [u32], len: &mut usize, sem_va: u64, seq: u32) -> bool {
    push_word(out, len, method_inc(SUBCH_CE, METHOD_SET_SEMAPHORE_A, 3))
        && push_word(out, len, ((sem_va >> 32) as u32) & 0x1_ffff)
        && push_word(out, len, sem_va as u32)
        && push_word(out, len, seq)
        && push_word(out, len, method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1))
        && push_word(out, len, LAUNCH_DMA_SEMAPHORE_RELEASE_SYS)
}

/// Encodes channel initialization: `SET_OBJECT(ce_class)` on CE subchannel 4 + 1-word semaphore release.
pub fn encode_init_push_class(
    ce_class: u32,
    sem_va: u64,
    seq: u32,
    out: &mut [u32],
) -> Option<usize> {
    let mut len = 0usize;
    if !push_word(out, &mut len, method_inc(SUBCH_CE, METHOD_SET_OBJECT, 1))
        || !push_word(out, &mut len, ce_class)
        || !push_semaphore_release(out, &mut len, sem_va, seq)
    {
        return None;
    }
    Some(len)
}

/// Encodes channel initialization: `SET_OBJECT(0xC3B5)` on CE subchannel 4 + 1-word semaphore release.
pub fn encode_init_push(sem_va: u64, seq: u32, out: &mut [u32]) -> Option<usize> {
    encode_init_push_class(CLASS_VOLTA_DMA_COPY_A, sem_va, seq, out)
}

/// Selects a dedicated async Copy Engine runlist on Pascal from PTOP copy-engine
/// runlists and the `CeMapping::stubbed()` LCE bitmask.
///
/// Prefers the highest-numbered unstubbed async LCE (`lce >= 2`, `runlist != 0`)
/// so the internal CE channel avoids GRCE (runlist 0) and minimizes contention
/// with user CUDA's primary async CE (typically LCE 2 / runlist 5 on GP102..107).
/// Falls back to unstubbed async LCEs 0..2 with `runlist != 0` (GP100).
pub fn select_pascal_scrub_ce_runlist(
    copy_runlists: [Option<u8>; 9],
    stubbed_lce_mask: u32,
    max_runlists: usize,
) -> Option<u32> {
    let pick = |range: core::ops::Range<usize>| {
        for lce in range.rev() {
            if (stubbed_lce_mask & (1u32 << lce)) != 0 {
                continue;
            }
            if let Some(rl) = copy_runlists[lce] {
                let rl = u32::from(rl);
                if rl != 0 && (rl as usize) < max_runlists {
                    return Some(rl);
                }
            }
        }
        None
    };
    pick(2..9).or_else(|| pick(0..2))
}

/// Encodes a physical `LOCAL_FB` zero-fill (`uvm_hal_volta_ce_memset_8`, with 1-byte tail if needed)
/// followed by a SYS-flushed 1-word semaphore release.
///
/// Returns `(dwords_written, bytes_covered)`. Caller loops if `bytes > MAX_PUSH_BYTES`.
pub fn encode_memset_zero_push(
    dst_phys: u64,
    bytes: u64,
    sem_va: u64,
    seq: u32,
    out: &mut [u32],
) -> Option<(usize, u64)> {
    if bytes == 0 {
        return Some((0, 0));
    }
    let total = bytes.min(MAX_PUSH_BYTES);
    let aligned_bytes = if (dst_phys & 7) == 0 { total & !7 } else { 0 };
    let tail_bytes = total - aligned_bytes;

    let mut len = 0usize;
    if !push_word(
        out,
        &mut len,
        method_inc(SUBCH_CE, METHOD_SET_DST_PHYS_MODE, 1),
    ) || !push_word(out, &mut len, PHYS_MODE_LOCAL_FB)
    {
        return None;
    }

    let mut cur = dst_phys;
    let mut rem = aligned_bytes;
    if rem > 0 {
        if !push_word(
            out,
            &mut len,
            method_inc(SUBCH_CE, METHOD_SET_REMAP_CONST_A, 3),
        ) || !push_word(out, &mut len, 0)
            || !push_word(out, &mut len, 0)
            || !push_word(out, &mut len, REMAP_COMPONENTS_8B)
        {
            return None;
        }
        while rem > 0 {
            let chunk = rem.min(MAX_CHUNK_BYTES);
            let is_last = chunk == rem && tail_bytes == 0;
            let elems = (chunk / 8) as u32;
            let launch = if is_last {
                LAUNCH_DMA_PHYS_MEMSET_FLUSH
            } else {
                LAUNCH_DMA_PHYS_MEMSET
            };
            if !push_word(
                out,
                &mut len,
                method_inc(SUBCH_CE, METHOD_OFFSET_OUT_UPPER, 2),
            ) || !push_word(out, &mut len, ((cur >> 32) as u32) & 0x1_ffff)
                || !push_word(out, &mut len, cur as u32)
                || !push_word(
                    out,
                    &mut len,
                    method_inc(SUBCH_CE, METHOD_LINE_LENGTH_IN, 1),
                )
                || !push_word(out, &mut len, elems)
                || !push_word(out, &mut len, method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1))
                || !push_word(out, &mut len, launch)
            {
                return None;
            }
            cur = cur.wrapping_add(chunk);
            rem -= chunk;
        }
    }

    let mut rem_tail = tail_bytes;
    if rem_tail > 0 {
        if !push_word(
            out,
            &mut len,
            method_inc(SUBCH_CE, METHOD_SET_REMAP_CONST_B, 2),
        ) || !push_word(out, &mut len, 0)
            || !push_word(out, &mut len, REMAP_COMPONENTS_1B)
        {
            return None;
        }
        while rem_tail > 0 {
            let chunk = rem_tail.min(MAX_CHUNK_BYTES);
            let is_last = chunk == rem_tail;
            let launch = if is_last {
                LAUNCH_DMA_PHYS_MEMSET_FLUSH
            } else {
                LAUNCH_DMA_PHYS_MEMSET
            };
            if !push_word(
                out,
                &mut len,
                method_inc(SUBCH_CE, METHOD_OFFSET_OUT_UPPER, 2),
            ) || !push_word(out, &mut len, ((cur >> 32) as u32) & 0x1_ffff)
                || !push_word(out, &mut len, cur as u32)
                || !push_word(
                    out,
                    &mut len,
                    method_inc(SUBCH_CE, METHOD_LINE_LENGTH_IN, 1),
                )
                || !push_word(out, &mut len, chunk as u32)
                || !push_word(out, &mut len, method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1))
                || !push_word(out, &mut len, launch)
            {
                return None;
            }
            cur = cur.wrapping_add(chunk);
            rem_tail -= chunk;
        }
    }

    if !push_semaphore_release(out, &mut len, sem_va, seq) {
        return None;
    }
    Some((len, total))
}

/// Encodes a physical `LOCAL_FB -> LOCAL_FB` copy (`uvm_hal_volta_ce_memcopy`)
/// followed by a SYS-flushed 1-word semaphore release.
///
/// Returns `(dwords_written, bytes_covered)`.
pub fn encode_memcopy_push(
    dst_phys: u64,
    src_phys: u64,
    bytes: u64,
    sem_va: u64,
    seq: u32,
    out: &mut [u32],
) -> Option<(usize, u64)> {
    if bytes == 0 {
        return Some((0, 0));
    }
    let total = bytes.min(MAX_PUSH_BYTES);
    let mut len = 0usize;
    if !push_word(
        out,
        &mut len,
        method_inc(SUBCH_CE, METHOD_SET_SRC_PHYS_MODE, 2),
    ) || !push_word(out, &mut len, PHYS_MODE_LOCAL_FB)
        || !push_word(out, &mut len, PHYS_MODE_LOCAL_FB)
    {
        return None;
    }

    let mut cur_src = src_phys;
    let mut cur_dst = dst_phys;
    let mut rem = total;
    while rem > 0 {
        let chunk = rem.min(MAX_CHUNK_BYTES);
        let is_last = chunk == rem;
        let launch = if is_last {
            LAUNCH_DMA_PHYS_MEMCOPY_FLUSH
        } else {
            LAUNCH_DMA_PHYS_MEMCOPY
        };
        if !push_word(
            out,
            &mut len,
            method_inc(SUBCH_CE, METHOD_OFFSET_IN_UPPER, 4),
        ) || !push_word(out, &mut len, ((cur_src >> 32) as u32) & 0x1_ffff)
            || !push_word(out, &mut len, cur_src as u32)
            || !push_word(out, &mut len, ((cur_dst >> 32) as u32) & 0x1_ffff)
            || !push_word(out, &mut len, cur_dst as u32)
            || !push_word(
                out,
                &mut len,
                method_inc(SUBCH_CE, METHOD_LINE_LENGTH_IN, 1),
            )
            || !push_word(out, &mut len, chunk as u32)
            || !push_word(out, &mut len, method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1))
            || !push_word(out, &mut len, launch)
        {
            return None;
        }
        cur_src = cur_src.wrapping_add(chunk);
        cur_dst = cur_dst.wrapping_add(chunk);
        rem -= chunk;
    }

    if !push_semaphore_release(out, &mut len, sem_va, seq) {
        return None;
    }
    Some((len, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_clc3b5_constants_and_headers() {
        // NVB06F_DMA_SEC_OP_INC_METHOD (1<<29) | count=1 (1<<16) | subch=4 (4<<13) | addr=0
        assert_eq!(method_inc(SUBCH_CE, METHOD_SET_OBJECT, 1), 0x2001_8000);
        // SET_REMAP_CONST_A (0x700 >> 2 = 0x1c0), count=3, subch=4
        assert_eq!(
            method_inc(SUBCH_CE, METHOD_SET_REMAP_CONST_A, 3),
            0x2003_81c0
        );
        // SET_SEMAPHORE_A (0x240 >> 2 = 0x90), count=3, subch=4
        assert_eq!(method_inc(SUBCH_CE, METHOD_SET_SEMAPHORE_A, 3), 0x2003_8090);
        // Exact clc3b5.h / uvm_volta_ce.c bitmasks:
        assert_eq!(REMAP_COMPONENTS_8B, 0x0103_0054);
        assert_eq!(REMAP_COMPONENTS_1B, 0x0000_0005);
        assert_eq!(LAUNCH_DMA_PHYS_MEMSET, 0x0000_2582);
        assert_eq!(LAUNCH_DMA_PHYS_MEMSET_FLUSH, 0x0000_2586);
        assert_eq!(LAUNCH_DMA_PHYS_MEMCOPY, 0x0000_3182);
        assert_eq!(LAUNCH_DMA_PHYS_MEMCOPY_FLUSH, 0x0000_3186);
        assert_eq!(LAUNCH_DMA_SEMAPHORE_RELEASE_SYS, 0x0000_000c);
    }

    #[test]
    fn init_and_gpfifo_encoding() {
        let mut buf = [0u32; 32];
        let n = encode_init_push(0x1_0000_2000, 1, &mut buf).unwrap();
        assert_eq!(n, 8);
        assert_eq!(buf[0], 0x2001_8000); // SET_OBJECT subch 4
        assert_eq!(buf[1], 0x0000_c3b5);
        assert_eq!(buf[2], 0x2003_8090); // SET_SEMAPHORE_A..PAYLOAD
        assert_eq!(buf[3], 0x0000_0001);
        assert_eq!(buf[4], 0x0000_2000);
        assert_eq!(buf[5], 0x0000_0001);
        assert_eq!(buf[6], 0x2001_80c0); // LAUNCH_DMA (0x300 >> 2 = 0xc0)
        assert_eq!(buf[7], 0x0000_000c);

        // NVC36F_GP_ENTRY: VA 0x1_0000_1000, PRIV=1 (0x100), LENGTH=8 (8<<10 = 0x2000)
        assert_eq!(
            encode_gpfifo_entry(0x1_0000_1000, n as u32),
            [0x0000_1000, 0x0000_2101]
        );
    }

    #[test]
    fn memset_zero_2mib_and_multi_gib_exact() {
        let mut buf = [0u32; MAX_PUSH_DWORDS];
        // 2 MiB at 0x1_2000_0000 -> 262,144 (0x4_0000) 8-byte elements
        let (n, covered) =
            encode_memset_zero_push(0x1_2000_0000, 0x20_0000, 0x1_0000_2000, 7, &mut buf).unwrap();
        assert_eq!(covered, 0x20_0000);
        assert_eq!(n, 19);
        // SET_DST_PHYS_MODE = LOCAL_FB (0)
        assert_eq!(buf[0], method_inc(SUBCH_CE, METHOD_SET_DST_PHYS_MODE, 1));
        assert_eq!(buf[1], 0);
        // SET_REMAP_CONST_A/B/COMPONENTS
        assert_eq!(buf[2], method_inc(SUBCH_CE, METHOD_SET_REMAP_CONST_A, 3));
        assert_eq!(buf[3], 0);
        assert_eq!(buf[4], 0);
        assert_eq!(buf[5], 0x0103_0054);
        // OFFSET_OUT_UPPER/LOWER
        assert_eq!(buf[6], method_inc(SUBCH_CE, METHOD_OFFSET_OUT_UPPER, 2));
        assert_eq!(buf[7], 0x0000_0001);
        assert_eq!(buf[8], 0x2000_0000);
        // LINE_LENGTH_IN = 2 MiB / 8
        assert_eq!(buf[9], method_inc(SUBCH_CE, METHOD_LINE_LENGTH_IN, 1));
        assert_eq!(buf[10], 0x0004_0000);
        // LAUNCH_DMA with SYS flush
        assert_eq!(buf[11], method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1));
        assert_eq!(buf[12], 0x0000_2586);
        // Semaphore release seq=7
        assert_eq!(buf[16], 7);
        assert_eq!(buf[18], 0x0000_000c);

        // 640 MiB splits into 3 chunks (256 MiB + 256 MiB + 128 MiB), only last flushes.
        let (n2, cov2) =
            encode_memset_zero_push(0x2000_0000, 0x2800_0000, 0x1_0000_2000, 8, &mut buf).unwrap();
        assert_eq!(cov2, 0x2800_0000);
        assert!(n2 < MAX_PUSH_DWORDS);
        // First chunk LAUNCH_DMA has no flush, third has SYS flush:
        assert_eq!(buf[12], LAUNCH_DMA_PHYS_MEMSET);
        assert_eq!(buf[12 + 7], LAUNCH_DMA_PHYS_MEMSET);
        assert_eq!(buf[12 + 14], LAUNCH_DMA_PHYS_MEMSET_FLUSH);
    }

    #[test]
    fn memcopy_golden_ctx_1_5mib_exact() {
        let mut buf = [0u32; MAX_PUSH_DWORDS];
        let (n, covered) = encode_memcopy_push(
            0x3_f000_0000,
            0x3_e000_0000,
            0x18_0000,
            0x1_0000_2000,
            42,
            &mut buf,
        )
        .unwrap();
        assert_eq!(covered, 0x18_0000);
        assert_eq!(n, 18);
        assert_eq!(buf[0], method_inc(SUBCH_CE, METHOD_SET_SRC_PHYS_MODE, 2));
        assert_eq!(buf[1], 0);
        assert_eq!(buf[2], 0);
        assert_eq!(buf[3], method_inc(SUBCH_CE, METHOD_OFFSET_IN_UPPER, 4));
        assert_eq!(buf[4], 3);
        assert_eq!(buf[5], 0xe000_0000);
        assert_eq!(buf[6], 3);
        assert_eq!(buf[7], 0xf000_0000);
        assert_eq!(buf[9], 0x18_0000);
        assert_eq!(buf[11], LAUNCH_DMA_PHYS_MEMCOPY_FLUSH);
        assert_eq!(buf[15], 42);
        assert_eq!(buf[17], LAUNCH_DMA_SEMAPHORE_RELEASE_SYS);
    }

    #[test]
    fn pascal_init_push_classes_and_runlist_selection() {
        let mut buf = [0u32; 16];
        for class in [CLASS_PASCAL_DMA_COPY_A, CLASS_PASCAL_DMA_COPY_B] {
            let n = encode_init_push_class(class, 0x1_0000_2000, 1, &mut buf).unwrap();
            assert_eq!(n, 8);
            assert_eq!(buf[0], method_inc(SUBCH_CE, METHOD_SET_OBJECT, 1));
            assert_eq!(buf[1], class);
            assert_eq!(buf[5], 1);
            assert_eq!(buf[7], LAUNCH_DMA_SEMAPHORE_RELEASE_SYS);
        }

        // GP102/GP104: CE0=0, CE1=0, CE2=5, CE3=6; LCE 0..=3 active -> prefers CE3 (rl 6).
        let gp102 = [
            Some(0),
            Some(0),
            Some(5),
            Some(6),
            None,
            None,
            None,
            None,
            None,
        ];
        assert_eq!(select_pascal_scrub_ce_runlist(gp102, !0x0fu32, 16), Some(6));
        // GP107: LCE 3 stubbed (mask bit 3 set) -> falls back to CE2 (rl 5).
        assert_eq!(select_pascal_scrub_ce_runlist(gp102, !0x07u32, 16), Some(5));
        // GP100: CE0=6, CE1=7, CE2=0, CE3=8, CE4=9, CE5=10 -> prefers CE5 (rl 10).
        let gp100 = [
            Some(6),
            Some(7),
            Some(0),
            Some(8),
            Some(9),
            Some(10),
            None,
            None,
            None,
        ];
        assert_eq!(
            select_pascal_scrub_ce_runlist(gp100, !0x3fu32, 16),
            Some(10)
        );
        // GP100 if LCE 3..=5 stubbed -> falls back to LCE 1 (rl 7).
        assert_eq!(select_pascal_scrub_ce_runlist(gp100, !0x07u32, 16), Some(7));
        // GRCE-only (only rl 0 present) or all stubbed -> None.
        let grce_only = [Some(0), Some(0), None, None, None, None, None, None, None];
        assert_eq!(select_pascal_scrub_ce_runlist(grce_only, 0, 16), None);
        assert_eq!(select_pascal_scrub_ce_runlist(gp102, u32::MAX, 16), None);
    }
}
