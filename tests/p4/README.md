# Compare stock and Rust CUDA runs on one Tesla P4

Use two disposable QEMU guests with the same kernel, userspace, firmware and
workloads. The tests run two seeded kernels, vector addition, SGEMM, CUDA
copies and libraries, cross-process memory and event IPC, and a single-GPU
LLM workload. Each guest queries NVML before and after the workloads.

## Offline checks

Run from the repository root. These checks require no guest files or GPU.

```sh
python3 tests/p4/test_compare_cuda_guest.py
sh tests/p4/check_matched_guest_teardown.sh
```

## Stage the guest

Supply these local inputs under `target/p4-validation/`. The builder snapshots
every input into a read-only, content-addressed generation under
`target/p4-acceptance/guest/generations/<sha256>/` (`inputs.sqfs`,
`initramfs.cpio.gz`, kernel, QEMU, BIOS, and `inputs.sha256`) and coordinates
staging via lock files so concurrent builds cannot alter a running guest's
inputs. The guest mounts `inputs.sqfs` read-only over `virtio-blk` and verifies
both the SquashFS image and every mounted `/lab` and `/accept` file against the
manifest embedded inside `initramfs.cpio.gz`.

| Path | Contents |
| --- | --- |
| `guest-sys/` | Extracted Ubuntu `5.15.0-204-generic` kernel, modules and headers |
| `qemu-root/usr/` | `bin/qemu-system-x86_64` and `share/seabios/bios-256k.bin` |
| `matched-vmfs/` | Static `bin/busybox` and `lib64/ld-linux-x86-64.so.2` matching the guest libc |
| `guest-share/modules/` | Guest `drm.ko`, stock 580.178.04 `nvidia.ko` and `nvidia-uvm.ko` |
| `guest-share/bin/` | Stock 580.178.04 `nvidia-smi` and the `native-hello` built below |
| `guest-share/lib/` | NVIDIA 580.178.04 user libraries, libc and other loader dependencies |
| `guest-share/cuda11/` | CUDA 11.8 shared libraries with their SONAME links |

Set `CUDA_HOME` to a CUDA 11.8 toolkit and `NV_RS_580_BINARY` to the local
580.178.04 `nv-kernel.o_binary`. The builder reads the unpacked GP104 blobs
from `/lib/firmware/nvidia/gp104` or `P4_GP104_FIRMWARE_DIR`. Only file hashes
are stored in this repository.

```bash
set -e
v="$PWD/target/p4-validation"
fw="$PWD/target/firmware/nvidia-rs/580.178.04"
mkdir -p "$fw"
python3 tools/extract_gv100_firmware.py --rm-object "$NV_RS_580_BINARY" \
    --family gp10x --out "$fw/gp10x.fw" --manifest "$fw/gp10x.json"
tests/p4/build_payloads.sh
rustc --edition 2024 -C opt-level=2 -L native="$v/guest-share/lib" \
    tests/hardware/native_hello.rs -o "$v/guest-share/bin/native-hello"
```

Build the guest module in a separate clean checkout of the same commit so
the host and guest object files stay separate. Set `GUEST_SRC` to that
checkout. The 5.15 headers declare `release_pages` in `linux/pagemap.h`.

```bash
set -e
version=5.15.0-204-generic
headers="$PWD/target/p4-validation/guest-sys/usr/src/linux-headers-$version"
NV_RS_KERNEL_IBT=1 make -C "$GUEST_SRC" modules CONFIG_DRM= \
    KERNEL_UNAME="$version" KERNEL_SOURCES="$headers" KERNEL_OUTPUT="$headers" \
    KCFLAGS="-fcf-protection=branch -include linux/pagemap.h"
rust_module="$GUEST_SRC/kernel-open/nvidia_rs.ko"
rust_sha256=$(sha256sum "$rust_module" | cut -d ' ' -f1)
unset P4_GENERATION P4_PAIR_TOKEN
generation_assignment=$(tests/p4/build_matched_guest.sh --pin \
    --rust-module "$rust_module" --rust-sha256 "$rust_sha256")
eval "$generation_assignment"
test -n "${P4_GENERATION:-}"
test -n "${P4_PAIR_TOKEN:-}"
tests/p4/run_matched_guest.sh --generation "$P4_GENERATION" cuda-preflight-stock
tests/p4/run_matched_guest.sh --generation "$P4_GENERATION" cuda-preflight-rust
```

The preflights attach no GPU. They check POSIX shared memory across exec,
generation image and mounted-input checksums, SysRq emergency-exit readiness,
payload and library loading, and module initialization. The stock module must
report no GPU. The Rust module uses an empty PCI target. Passing both preflights
pins `$P4_GENERATION` for `$P4_PAIR_TOKEN` across the paired sequence and records
generation-bound preflight receipts required before attaching a physical GPU.

## Physical P4

Follow the repository's hardware rules, including specific approval, a clean
`tools/validate_all.sh` run and host health checks. Set `P4_BDF` to the full
PCI address of an isolated Tesla P4 already on `vfio-pci`. The launcher
never changes the host binding. Run each command separately with the same
`$P4_GENERATION` and `$P4_PAIR_TOKEN` that passed both preflights (`run_matched_guest.sh`
requires an explicit pair token via `P4_PAIR_TOKEN` or `--pair-token`, and preflight
receipts are keyed to that pair token) and save the serial log path it prints. Before
the first physical run on a host, provision the shared state directory with trusted
ownership and restrictive permissions (`install -d -m 0700 -o "$USER" /var/tmp/nvdriver-p4`,
or `chmod 0700 /var/tmp/nvdriver-p4 /var/tmp/nvdriver-p4/quarantine` when upgrading); the
launcher rejects symlinks and directory ownership/permissions outside `0700` owned by
the running user. Neither `chmod 0700` nor `--migrate-legacy-quarantine` repairs an
existing shared marker whose `P4_LOG=` field was already truncated at `=` by an older
runner (for example, from a checkout directory containing `=`). Before running normal
clearance on such a truncated shared marker, verify the original serial log on disk and
repair `P4_LOG=` in `/var/tmp/nvdriver-p4/quarantine/$P4_BDF` atomically under
`/var/tmp/nvdriver-p4/ao-p4-guest.lock` (`flock -x`, write temp file with the verified
full `P4_LOG` path, `sync -f`, `mv -f`) so `--clear-quarantine` still performs all host
and `vfio-pci` checks. When upgrading from earlier checkouts that may hold unresolved
`target/p4-validation/quarantine/$P4_BDF` markers, stop all legacy physical runs first,
do not start new legacy physical runs during or after migration, and carry the markers
forward before resuming physical runs with
`tests/p4/run_matched_guest.sh --migrate-legacy-quarantine [prior-checkout...]` (which
verifies legacy lock quiescence, fences migrated legacy `ao-p4-guest.lock` files against
further legacy runs, resolves checkout and relative log paths physically, never discards
an existing shared record—moving the original record into a `.pending.*` file before
replacing the primary per-BDF marker with the `P4_STATUS=queued_reconcile_required` gate
marker—and queues conflicting per-BDF legacy markers under
`/var/tmp/nvdriver-p4/quarantine/$P4_BDF.pending.*` for sequential `--clear-quarantine`
acknowledgment, which requires the recorded absolute path for full-path records); the
launcher also rejects any
active-checkout legacy marker until migrated and resolved. Do not roll back to an older
shared-state checkout while queued records (`*.pending.*` or
`P4_STATUS=queued_reconcile_required`) or any shared quarantine records (including
`P4_LOG=` paths containing `=`) remain unresolved: older shared-state readers split
values at `=` or cannot reconcile queued records, and all remaining quarantine records must
be cleared with the current `--clear-quarantine` launcher first. Any interrupted run or
failed teardown leaves a shared host-level quarantine marker at
`/var/tmp/nvdriver-p4/quarantine/$P4_BDF` (and `/var/tmp/nvdriver-p4/ao-p4-guest.lock` across checkouts; override only for isolated offline tests via `P4_HOST_STATE_DIR`) and blocks further physical attachments across all checkouts until host health and `vfio-pci` binding are verified and the recorded log (plus any queued conflict records) is explicitly acknowledged with `tests/p4/run_matched_guest.sh --clear-quarantine "$P4_BDF" --ack-log <failed-log>`. If multiple queued records share the same log path (or a bare legacy basename collides with a queued full path), `--quarantine-status "$P4_BDF"` reports `P4_RECORD_ID` and `--clear-quarantine` requires `--record-id <id>` alongside the verified absolute `--ack-log`. Completed clearances persist a non-blocking `.$P4_BDF.ack-receipt` record that can be queried independently of the attachment gate via `tests/p4/run_matched_guest.sh --quarantine-status "$P4_BDF"`. That status command
displays a completed `committed` receipt only when no blocking quarantine state takes
precedence (for example, after clearing an earlier record promotes a queued record, status
reports `active` for the promoted record instead of the prior receipt, and clearing the
promoted record later replaces the per-BDF receipt). Because
`tools/vm/run_vfio_guest.py` (used by the standalone `tests/p4/run_guest.sh` smoke
workflow) does not consult `/var/tmp/nvdriver-p4/quarantine` or acquire
`/var/tmp/nvdriver-p4/ao-p4-guest.lock`, a `none` or `committed` status result is only a
point-in-time snapshot: operators must exclude any matched-guest runs for `$P4_BDF` from
before running `--quarantine-status "$P4_BDF"` until the standalone
`tools/vm/run_vfio_guest.py` guest exits, and must keep `$P4_BDF` out of
`tools/vm/run_vfio_guest.py` and other VFIO launchers unless `--quarantine-status "$P4_BDF"`
reported `none` or `committed`.
Stop on a timeout, bad baseline or failed teardown (to release this pair's pin on
an abandoned sequence, run
`tests/p4/build_matched_guest.sh --unpin "$P4_GENERATION" --pair-token "$P4_PAIR_TOKEN"`,
or `tests/p4/build_matched_guest.sh --retire-all-pairs "$P4_GENERATION"` to explicitly
retire all pairs for a generation).

```bash
tests/p4/run_matched_guest.sh --generation "$P4_GENERATION" cuda-stock "$P4_BDF"
```

After the stock run succeeds and the host is healthy, run the Rust guest.
Its teardown must successfully write `prepare_remove` before unbinding.

```bash
tests/p4/run_matched_guest.sh --generation "$P4_GENERATION" cuda-rust "$P4_BDF"
```

Compare the two original log files with
`python3 tests/p4/compare_cuda_guest.py "$STOCK_LOG" "$RUST_LOG"`.
The comparator rejects incomplete runs and mismatched PCI addresses,
generation IDs or input manifests. Workload differences give a nonzero exit.
Timing is ignored. A capacity-only difference leaves `compute_match` true and
sets `capacity_match` and `full_match` false. The report gives separate deltas
for NVML, CUDA runtime and driver memory queries.
