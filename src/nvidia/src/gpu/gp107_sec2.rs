// SPDX-License-Identifier: MIT
//! GP107 SEC2 command transport after the signed ACR loader has started SEC2.
//! Register and queue formats follow Linux v6.8 Nouveau nvkm/engine/sec2/gp102.c,
//! nvkm/falcon/{cmdq,msgq,gp102}.c, and include/nvfw/sec2.h.

use super::gp107_acr::{
    bootstrap_command, check_bootstrap_reply, BootstrapReplyError, GraphicsFalcon,
};
use super::registers::RegisterIo;
use nv_rs_abi::NvStatus;

const EMEM_BASE: u32 = 0x100_0000;
pub const GP107_SEC2: u32 = 0x87000;
const IRQSCLR: u32 = GP107_SEC2 + 0x004;
const SWGEN0_INTR: u32 = 1 << 6;
const CMD_HEAD: u32 = GP107_SEC2 + 0xa00;
const CMD_TAIL: u32 = GP107_SEC2 + 0xa04;
const MSG_HEAD: u32 = GP107_SEC2 + 0xa30;
const MSG_TAIL: u32 = GP107_SEC2 + 0xa34;
const EMEM_CONTROL: u32 = GP107_SEC2 + 0xac0;
const EMEM_DATA: u32 = GP107_SEC2 + 0xac4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Io(NvStatus),
    Malformed,
    Timeout,
    Rejected(BootstrapReplyError),
}

impl From<NvStatus> for Error {
    fn from(status: NvStatus) -> Self {
        Self::Io(status)
    }
}

#[derive(Clone, Copy)]
struct Ring {
    start: u32,
    end: u32,
}

impl Ring {
    fn from_descriptor(entry: &[u8]) -> Result<Self, Error> {
        let start = u32::from_le_bytes(entry[..4].try_into().map_err(|_| Error::Malformed)?);
        let size = u32::from(u16::from_le_bytes([entry[4], entry[5]]));
        let end = start.checked_add(size).ok_or(Error::Malformed)?;
        if entry[6] != 0
            || start < EMEM_BASE
            || end > EMEM_BASE + 0x1_0000
            || size < 32
            || (start | size) & 3 != 0
        {
            return Err(Error::Malformed);
        }
        Ok(Self { start, end })
    }

    fn contains(self, position: u32) -> bool {
        position >= self.start && position < self.end && position & 3 == 0
    }
}

fn read_emem(io: &mut impl RegisterIo, address: u32, bytes: &mut [u8]) -> Result<(), Error> {
    io.write32(EMEM_CONTROL, (1 << 25) | (address - EMEM_BASE))?;
    for part in bytes.as_chunks_mut::<4>().0 {
        part.copy_from_slice(&io.read32(EMEM_DATA)?.to_le_bytes());
    }
    Ok(())
}

fn write_emem(io: &mut impl RegisterIo, address: u32, bytes: &[u8]) -> Result<(), Error> {
    io.write32(EMEM_CONTROL, (1 << 24) | (address - EMEM_BASE))?;
    for part in bytes.as_chunks::<4>().0 {
        io.write32(EMEM_DATA, u32::from_le_bytes(*part))?;
    }
    Ok(())
}

struct Queues {
    command: Ring,
    message: Ring,
}

impl Queues {
    fn initialize(
        io: &mut impl RegisterIo,
        polls: usize,
        mut wait: impl FnMut(),
    ) -> Result<Self, Error> {
        for _ in 0..polls {
            let head = io.read32(MSG_HEAD)?;
            let tail = io.read32(MSG_TAIL)?;
            if head == tail {
                wait();
                continue;
            }
            if tail < EMEM_BASE
                || tail & 3 != 0
                || head != tail.checked_add(32).ok_or(Error::Malformed)?
                || head > EMEM_BASE + 0x1_0000
            {
                return Err(Error::Malformed);
            }
            let mut init = [0u8; 32];
            read_emem(io, tail, &mut init)?;
            if init[0] != 1 || init[1] != 32 || init[4] != 0 || init[5] != 2 {
                return Err(Error::Malformed);
            }
            let first = Ring::from_descriptor(&init[8..16])?;
            let second = Ring::from_descriptor(&init[16..24])?;
            let (command, message) = match (init[15], init[23]) {
                (0, 1) => (first, second),
                (1, 0) => (second, first),
                _ => return Err(Error::Malformed),
            };
            // A 16-byte request needs a spare word on either side of
            // the wrap marker. Two 16-byte slots alone can deadlock on wrap.
            if command.end - command.start < 36
                || (command.start < message.end && message.start < command.end)
                || !message.contains(tail)
                || !message.contains(head)
            {
                return Err(Error::Malformed);
            }
            io.write32(MSG_TAIL, head)?;
            io.write32(IRQSCLR, SWGEN0_INTR)?;
            return Ok(Self { command, message });
        }
        Err(Error::Timeout)
    }

    fn send(
        &self,
        io: &mut impl RegisterIo,
        command: &[u8; 16],
        polls: usize,
        mut wait: impl FnMut(),
    ) -> Result<(), Error> {
        let bytes = command.len() as u32;
        for _ in 0..polls {
            let head = io.read32(CMD_HEAD)?;
            let tail = io.read32(CMD_TAIL)?;
            if !self.command.contains(head) || !self.command.contains(tail) {
                return Err(Error::Malformed);
            }
            if head < tail && tail - head > bytes
                || head >= tail && self.command.end - head >= bytes + 4
            {
                write_emem(io, head, command)?;
                let _ = io.read32(EMEM_CONTROL)?;
                io.write32(CMD_HEAD, head + bytes)?;
                return Ok(());
            }
            if head >= tail && head == tail && tail - self.command.start > bytes {
                write_emem(io, head, &[0, 4, 0, 0])?;
                let _ = io.read32(EMEM_CONTROL)?;
                io.write32(CMD_HEAD, self.command.start)?;
                for _ in 0..polls {
                    let rewound_tail = io.read32(CMD_TAIL)?;
                    if !self.command.contains(rewound_tail) {
                        return Err(Error::Malformed);
                    }
                    if rewound_tail == self.command.start {
                        write_emem(io, self.command.start, command)?;
                        let _ = io.read32(EMEM_CONTROL)?;
                        io.write32(CMD_HEAD, self.command.start + bytes)?;
                        return Ok(());
                    }
                    wait();
                }
                return Err(Error::Timeout);
            }
            wait();
        }
        Err(Error::Timeout)
    }

    fn receive(
        &self,
        io: &mut impl RegisterIo,
        falcon: GraphicsFalcon,
        sequence: u8,
        polls: usize,
        mut wait: impl FnMut(),
    ) -> Result<(), Error> {
        for _ in 0..polls {
            let head = io.read32(MSG_HEAD)?;
            let tail = io.read32(MSG_TAIL)?;
            if !self.message.contains(head) || !self.message.contains(tail) {
                return Err(Error::Malformed);
            }
            let position = if head < tail {
                self.message.start
            } else {
                tail
            };
            if head == position {
                wait();
                continue;
            }
            let mut reply = [0u8; 16];
            if head - position < reply.len() as u32 {
                return Err(Error::Malformed);
            }
            read_emem(io, position, &mut reply)?;
            check_bootstrap_reply(&reply, falcon, sequence).map_err(Error::Rejected)?;
            io.write32(MSG_TAIL, position + reply.len() as u32)?;
            io.write32(IRQSCLR, SWGEN0_INTR)?;
            return Ok(());
        }
        Err(Error::Timeout)
    }
}

/// Open SEC2 command/message queue session after the one-time INIT handshake.
/// Keeping the initialized rings allows subsequent FECS/GPCCS ACR bootstraps
/// after a runtime GR-only reset without re-reading the one-time INIT message.
pub struct Session {
    queues: Queues,
    next_sequence: u8,
}

impl Session {
    /// Consumes SEC2's one-time INIT message and performs the initial FECS/GPCCS
    /// ACR bootstrap.
    pub fn start(
        io: &mut impl RegisterIo,
        polls: usize,
        mut wait: impl FnMut(),
    ) -> Result<Self, Error> {
        let queues = Queues::initialize(io, polls, &mut wait)?;
        let mut session = Self {
            queues,
            next_sequence: 0,
        };
        session.bootstrap_graphics(io, polls, &mut wait)?;
        Ok(session)
    }

    /// Sends ACR `BOOTSTRAP_FALCON` (with reset) for FECS and GPCCS over the
    /// already-initialized SEC2 queues.
    pub fn bootstrap_graphics(
        &mut self,
        io: &mut impl RegisterIo,
        polls: usize,
        mut wait: impl FnMut(),
    ) -> Result<(), Error> {
        for falcon in [GraphicsFalcon::Fecs, GraphicsFalcon::Gpccs] {
            let sequence = self.next_sequence;
            self.queues
                .send(io, &bootstrap_command(falcon, sequence), polls, &mut wait)?;
            self.next_sequence = self.next_sequence.wrapping_add(1);
            self.queues
                .receive(io, falcon, sequence, polls, &mut wait)?;
        }
        Ok(())
    }
}

/// Requires exclusive access to SEC2 after ACR has installed the GP107 WPR.
/// `wait` is supplied by the hardware owner. After an error the owner must
/// stop the firmware before attempting to use the queues again.
pub fn bootstrap_graphics(
    io: &mut impl RegisterIo,
    polls: usize,
    wait: impl FnMut(),
) -> Result<(), Error> {
    Session::start(io, polls, wait).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Sec2 {
        memory: [u8; 256],
        position: usize,
        command_head: u32,
        command_tail: u32,
        command_pos: u32,
        pending_tail: Option<u32>,
        tail_delay_polls: usize,
        message_head: u32,
        message_tail: u32,
        started: u8,
        rewinds: u32,
        swgen0_clears: u32,
    }

    impl Sec2 {
        fn new() -> Self {
            let mut memory = [0; 256];
            let init = &mut memory[0x80..0xa0];
            init[..8].copy_from_slice(&[1, 32, 0, 0, 0, 2, 0, 0]);
            init[8..16].copy_from_slice(&[0, 0, 0, 1, 0x80, 0, 0, 0]);
            init[16..24].copy_from_slice(&[0x80, 0, 0, 1, 0x80, 0, 0, 1]);
            Self {
                memory,
                position: 0,
                command_head: EMEM_BASE,
                command_tail: EMEM_BASE,
                command_pos: EMEM_BASE,
                pending_tail: None,
                tail_delay_polls: 0,
                message_head: EMEM_BASE + 0xa0,
                message_tail: EMEM_BASE + 0x80,
                started: 0,
                rewinds: 0,
                swgen0_clears: 0,
            }
        }

        /// Mirrors GP102 `image-1.bin` `0x308c` (`cmdmgmt`) + `0x1c85` (`osCmdmgmtCmdQTailUpdate`),
        /// including standalone `REWIND` packets (`unit_id = 0`) and delayed `CMD_TAIL`
        /// updates after `MSG_HEAD` advances (`0x4ef9` before `0x4f03`).
        fn process_cmdq(&mut self, new_head: u32) {
            self.command_head = new_head;
            while self.command_pos != self.command_head {
                let off = (self.command_pos - EMEM_BASE) as usize;
                let unit_id = self.memory[off];
                if unit_id == 0 {
                    assert_eq!(&self.memory[off..off + 4], &[0, 4, 0, 0]);
                    self.memory[off + 2] |= 0x20;
                    self.command_pos = EMEM_BASE;
                    self.rewinds += 1;
                    self.command_tail = EMEM_BASE;
                    self.pending_tail = None;
                    continue;
                }
                let id = 2 + (self.started & 1);
                assert_eq!(
                    &self.memory[off..off + 16],
                    &[8, 16, 3, self.started, 0, 0, 0, 0, 0, 0, 0, 0, id, 0, 0, 0]
                );
                if self.message_head + 16 >= EMEM_BASE + 0x100 {
                    self.message_head = EMEM_BASE + 0x80;
                }
                let message = (self.message_head - EMEM_BASE) as usize;
                self.memory[message..message + 16].copy_from_slice(&[
                    8,
                    16,
                    0,
                    self.started,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    id,
                    0,
                    0,
                    0,
                ]);
                self.started = self.started.wrapping_add(1);
                self.message_head += 16;
                self.memory[off + 2] |= 0x20;
                self.command_pos += 16;
                if self.tail_delay_polls > 0 {
                    self.pending_tail = Some(self.command_pos);
                } else {
                    self.command_tail = self.command_pos;
                }
            }
        }
    }

    impl RegisterIo for Sec2 {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(match offset {
                CMD_HEAD => self.command_head,
                CMD_TAIL => {
                    if let Some(target) = self.pending_tail {
                        if self.tail_delay_polls == 0 {
                            self.command_tail = target;
                            self.pending_tail = None;
                        } else {
                            self.tail_delay_polls -= 1;
                        }
                    }
                    self.command_tail
                }
                MSG_HEAD => self.message_head,
                MSG_TAIL => self.message_tail,
                EMEM_CONTROL => (1 << 24) | (self.position as u32),
                EMEM_DATA => {
                    let value = u32::from_le_bytes(
                        self.memory[self.position..self.position + 4]
                            .try_into()
                            .unwrap(),
                    );
                    self.position += 4;
                    value
                }
                _ => return Err(NvStatus::INVALID_ARGUMENT),
            })
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            match offset {
                IRQSCLR => {
                    assert_eq!(value, SWGEN0_INTR);
                    self.swgen0_clears += 1;
                }
                MSG_TAIL => self.message_tail = value,
                EMEM_CONTROL => self.position = (value & 0xffff) as usize,
                EMEM_DATA => {
                    self.memory[self.position..self.position + 4]
                        .copy_from_slice(&value.to_le_bytes());
                    self.position += 4;
                }
                CMD_HEAD => self.process_cmdq(value),
                _ => return Err(NvStatus::INVALID_ARGUMENT),
            }
            Ok(())
        }
    }

    #[test]
    fn gp107_sec2_rejects_a_command_ring_without_wrap_space() {
        let mut controller = Sec2::new();
        controller.memory[0x8c] = 32;
        assert_eq!(
            bootstrap_graphics(&mut controller, 10, || {}),
            Err(Error::Malformed)
        );
        assert_eq!(controller.started, 0);
    }

    #[test]
    fn gp107_sec2_bootstraps_fecs_then_gpccs() {
        let mut controller = Sec2::new();
        assert_eq!(bootstrap_graphics(&mut controller, 10, || {}), Ok(()));
        assert_eq!(controller.started, 2);
        assert_eq!(controller.message_tail, controller.message_head);
        assert_eq!(controller.swgen0_clears, 3);

        let mut controller = Sec2::new();
        controller.memory[0x85] = 3;
        assert_eq!(
            bootstrap_graphics(&mut controller, 10, || {}),
            Err(Error::Malformed)
        );
        assert_eq!(controller.started, 0);
        assert_eq!(controller.message_tail, EMEM_BASE + 0x80);

        let mut controller = Sec2::new();
        controller.message_head = controller.message_tail;
        assert_eq!(
            bootstrap_graphics(&mut controller, 2, || {}),
            Err(Error::Timeout)
        );
    }

    #[test]
    fn gp107_sec2_session_rebootstraps_across_ring_wraps_with_delayed_tail() {
        let mut controller = Sec2::new();
        let mut session = Session::start(&mut controller, 10, || {}).expect("initial boot");
        assert_eq!(controller.started, 2);
        assert_eq!(controller.message_tail, controller.message_head);
        for round in 1..=20u8 {
            // Simulate GP102 ACR task advancing MSG_HEAD (0x4ef9) before osCmdmgmtCmdQTailUpdate (0x4f03),
            // specifically stressing the first CMDQ wrap at command #7 (round 3, GPCCS).
            controller.tail_delay_polls = 2;
            let prev_rewinds = controller.rewinds;
            assert_eq!(
                session.bootstrap_graphics(&mut controller, 20, || {}),
                Ok(())
            );
            assert_eq!(controller.started, 2 + round * 2);
            assert_eq!(controller.message_tail, controller.message_head);
            if controller.rewinds > prev_rewinds {
                assert_eq!(controller.tail_delay_polls, 0);
            }
            assert!(
                controller.command_tail == controller.command_head
                    || controller.pending_tail == Some(controller.command_head)
            );
        }
        assert!(controller.rewinds >= 5);
    }

    #[test]
    fn gp107_sec2_concurrent_two_gpu_sessions_wrap_independently() {
        extern crate std;
        use std::sync::{Arc, Barrier};
        use std::vec::Vec;
        let barrier = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for _gpu in 0..2 {
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let mut controller = Sec2::new();
                let mut session = Session::start(&mut controller, 20, || {}).expect("boot");
                barrier.wait();
                for round in 1..=16u8 {
                    controller.tail_delay_polls = usize::from(round % 3);
                    assert_eq!(
                        session.bootstrap_graphics(&mut controller, 20, || {}),
                        Ok(())
                    );
                    assert_eq!(controller.started, 2 + round * 2);
                    assert_eq!(controller.message_tail, controller.message_head);
                }
                (controller.started, controller.rewinds)
            }));
        }
        for h in handles {
            let (started, rewinds) = h.join().expect("gpu thread");
            assert_eq!(started, 34);
            assert!(rewinds >= 4);
        }
    }
}
