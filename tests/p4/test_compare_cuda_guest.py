#!/usr/bin/env python3
"""Check deterministic matching, capacity reporting, and rejection of bad evidence."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import select
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from compare_cuda_guest import CUDA_CHECKS, LLM_DIGESTS, SEEDS, main


def select_unpriv_tmp_base() -> str:
    """Return a base directory creatable by the test process and traversable by UID 65534."""
    candidates = [os.environ.get("TMPDIR"), "/tmp", "/var/tmp"]
    is_root = os.geteuid() == 0
    has_setpriv = bool(shutil.which("setpriv"))
    for cand in candidates:
        if not cand or not os.path.isdir(cand):
            continue
        try:
            with tempfile.TemporaryDirectory(dir=cand):
                pass
        except OSError:
            continue
        if is_root and has_setpriv:
            probe = subprocess.run(
                [
                    "setpriv",
                    "--reuid=65534",
                    "--regid=65534",
                    "--clear-groups",
                    "test",
                    "-x",
                    cand,
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if probe.returncode == 0:
                return cand
        elif os.access(cand, os.R_OK | os.W_OK | os.X_OK):
            return cand
    raise RuntimeError(f"No suitable temporary base directory among {candidates!r}")


def session_members(sid: int) -> list[tuple[int, int, str]]:
    """Return (pgid, pid, stat) for processes in session `sid` outside our own PGID."""
    res = subprocess.run(
        ["ps", "-eo", "sid=,pgid=,pid=,stat="],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ps exited {res.returncode}: {res.stderr.strip()}")
    own_pid = os.getpid()
    own_pgid = os.getpgrp()
    members: list[tuple[int, int, str]] = []
    for line in res.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        try:
            row_sid = int(parts[0])
            row_pgid = int(parts[1])
            row_pid = int(parts[2])
        except ValueError:
            continue
        if row_sid != sid or row_pid == own_pid or row_pgid == own_pgid:
            continue
        members.append((row_pgid, row_pid, parts[3].strip()))
    return members


def _leader_exited_unreaped(pid: int) -> object | None:
    """Poll session leader `pid` with WNOWAIT so its PID/SID stay reserved until cleanup finishes."""
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
    except ChildProcessError:
        return None


def _kill_session_member_pidfd(pid: int, expected_sid: int) -> None:
    """Send SIGKILL to `pid` only after a pidfd pins it and `/proc/<pid>/stat` confirms `sid`."""
    try:
        fd = os.pidfd_open(pid, 0)
    except OSError:
        return
    try:
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        rparen = stat_text.rfind(")")
        if rparen < 0:
            return
        fields = stat_text[rparen + 2 :].split()
        if len(fields) <= 3:
            return
        try:
            sid = int(fields[3])
        except ValueError:
            return
        if sid != expected_sid:
            return
        try:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        except OSError:
            pass
    finally:
        os.close(fd)


def wait_session_leader_unreaped(
    proc: subprocess.Popen[str],
    timeout: float,
    *,
    read_stderr: bool = False,
) -> tuple[bool, str]:
    """Wait for `proc` to exit without reaping it so `proc.pid` stays pinned as the session ID."""
    deadline = time.monotonic() + timeout
    err_chunks: list[bytes] = []
    err_fd = proc.stderr.fileno() if read_stderr and proc.stderr is not None else None
    if err_fd is not None:
        os.set_blocking(err_fd, False)
    si = None
    while time.monotonic() < deadline:
        if err_fd is not None:
            rlist, _, _ = select.select([err_fd], [], [], 0.02)
            if rlist:
                try:
                    chunk = os.read(err_fd, 65536)
                    if chunk:
                        err_chunks.append(chunk)
                except BlockingIOError:
                    pass
                except OSError:
                    err_fd = None
        else:
            time.sleep(0.02)
        si = _leader_exited_unreaped(proc.pid)
        if si is not None:
            break
    if si is None:
        raise subprocess.TimeoutExpired(proc.args, timeout)
    if err_fd is not None:
        while True:
            rlist, _, _ = select.select([err_fd], [], [], 0.0)
            if not rlist:
                break
            try:
                chunk = os.read(err_fd, 65536)
            except (BlockingIOError, OSError):
                break
            if not chunk:
                break
            err_chunks.append(chunk)
    nonzero = si.si_code != os.CLD_EXITED or si.si_status != 0
    return nonzero, b"".join(err_chunks).decode("utf-8", errors="replace")


def signal_session_leader_unreaped(proc: subprocess.Popen[str], sig: int) -> None:
    """Deliver `sig` to `proc` via pidfd without calling `Popen.poll()`, keeping `proc` un-reaped."""
    if proc.returncode is not None:
        raise RuntimeError(f"session leader {proc.pid} already reaped before signaling")
    if _leader_exited_unreaped(proc.pid) is not None:
        return
    try:
        fd = os.pidfd_open(proc.pid, 0)
    except OSError:
        return
    try:
        if _leader_exited_unreaped(proc.pid) is not None:
            return
        try:
            signal.pidfd_send_signal(fd, sig)
        except OSError:
            pass
    finally:
        os.close(fd)


def cleanup_test_session(proc: subprocess.Popen[str]) -> None:
    """Stop the test process and live members currently belonging to session `proc.pid`.

    `proc` stays un-reaped until session cleanup finishes so `proc.pid` (and therefore
    `sid == proc.pid`) cannot be recycled by another process while signaling targets.
    Fails closed without scanning `session_members` if `proc` was already reaped."""
    if proc.returncode is not None:
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()
        raise RuntimeError(
            f"cleanup_test_session refused to scan session {proc.pid}: leader already reaped (returncode={proc.returncode})"
        )
    if _leader_exited_unreaped(proc.pid) is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        _kill_session_member_pidfd(proc.pid, proc.pid)
    confirmed_stopped = False
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            cur_members = session_members(proc.pid)
        except RuntimeError:
            time.sleep(0.05)
            continue
        live = [(pg, pid) for pg, pid, st in cur_members if not st.startswith("Z")]
        if not live:
            confirmed_stopped = True
            break
        for _, pid in live:
            _kill_session_member_pidfd(pid, proc.pid)
        time.sleep(0.05)
    if proc.returncode is None:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _kill_session_member_pidfd(proc.pid, proc.pid)
            proc.wait(timeout=5)
        except ChildProcessError:
            pass
    for pipe in (proc.stdout, proc.stderr):
        if pipe is not None:
            pipe.close()
    if not confirmed_stopped:
        raise RuntimeError(f"cleanup_test_session could not confirm session {proc.pid} stopped before deadline")


def serial(arm, memory):
    lines = ["P4_HOST_BDF=0000:01:00.0", f"P4_GENERATION={'0' * 64}", f"P4_INPUTS_SHA256={'0' * 64}"]

    def step(name, *output):
        lines.extend((f"P4_STEP_BEGIN {name}", *output, f"P4_STEP_END {name} rc=0"))

    step("verify-inputs")
    step("verify-mounted-inputs")
    step("shm-reexec")
    step("drm-insmod")
    lines.extend((f"P4_MODE={arm} KERNEL=5.15.0-204-generic BDF=0000:01:00.0", "P4_WORKLOAD_SET=cuda"))
    step(f"{arm}-insmod")
    if arm == "stock":
        step("stock-uvm-insmod")
    step("nvidia-smi", f"Tesla P4, 580.178.04, {memory} MiB")
    for seed in SEEDS:
        step(f"native-hello-{seed}", json.dumps({"passed": True, "seed": seed, "verified_words": 64,
                                                 "context_destroyed": True, "driver_api_version": 13000}))
    timing = "1.000" if arm == "stock" else "2.000"
    step("cuda-smoke", "SMOKE: devices=1",
         'SMOKE: gpu="Tesla P4" cc=6.1 smem_per_block=49152 memclock=3003 MHz buswidth=256',
         f"SMOKE: totalGlobalMem={memory} MiB", "SMOKE: driver_api=13000 runtime=11080",
         f"SMOKE: vadd n=1048576 mismatches=0 time={timing} ms (1 GB/s)",
         f"SMOKE: sgemm 256x256 time={timing} ms 1 GFLOPS expect=256 got=256", "SMOKE: PASS")
    step("cuda-parity", json.dumps({"passed": True, "total_mem": memory << 20,
                                   "ipc_unsupported": False, "kernel_digests": ["0x12345678"] * 4,
                                   **dict.fromkeys(CUDA_CHECKS, True)}))
    step("cuda-llm", json.dumps({"passed": True, "device_count": 1, "tp_gpus": 1,
                                "workload": "nvcc_llama_4layer_llm_engine_parity",
                                "mp_all_gpus_synced": True, "generated_tokens": [1974],
                                **dict.fromkeys(LLM_DIGESTS, "0x123456789abcdef0")}))
    step("nvidia-smi-after", f"Tesla P4, 580.178.04, {memory} MiB")
    lines.append("P4_CUDA_PASS")
    if arm == "stock":
        step("stock-uvm-rmmod")
    else:
        step("rust-prepare-remove")
        step("rust-unbind")
    step(f"{arm}-rmmod")
    step("drm-rmmod")
    return "\r\n".join((*lines, "P4_TEARDOWN_EXIT=0", "P4_GUEST_EXIT=0", "P4_QEMU_EXIT=0", ""))


class ComparisonTest(unittest.TestCase):
    def compare(self, rust):
        with tempfile.TemporaryDirectory() as temporary:
            stock_path, rust_path = (Path(temporary) / arm for arm in ("stock", "rust"))
            stock_path.write_text(serial("stock", 7599))
            rust_path.write_text(rust)
            with patch("sys.argv", ["compare_cuda_guest.py", str(stock_path), str(rust_path)]), contextlib.redirect_stdout(io.StringIO()) as output:
                result = main()
        return result, json.loads(output.getvalue())

    def test_capacity_delta_separate_from_workload_match(self):
        status, report = self.compare(serial("rust", 7168))
        self.assertFalse(status)
        self.assertTrue(report["compute_match"])
        self.assertFalse(report["full_match"])
        self.assertEqual(report["memory"]["cuda_driver_bytes"]["rust_minus_stock"], -431 << 20)

    def test_distinct_deterministic_result_fails(self):
        status, report = self.compare(serial("rust", 7599).replace("0x12345678", "0x87654321"))
        self.assertTrue(status)
        self.assertFalse(report["compute_match"])
        self.assertTrue(report["capacity_match"])
        self.assertIn("cuda_parity", report["differences"])

    def test_launcher_checks_each_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            for arm in ("stock", "rust"):
                path = Path(temporary) / arm
                with self.subTest(arm=arm), patch("sys.argv", ["compare_cuda_guest.py", "--check", arm, str(path)]):
                    path.write_text(serial(arm, 7599))
                    self.assertFalse(main())
                    path.write_text(serial(arm, 7599).split("P4_TEARDOWN_EXIT")[0])
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        main()

    def test_matching_runs_ignore_timing(self):
        status, report = self.compare(serial("rust", 7599))
        self.assertFalse(status)
        self.assertTrue(report["full_match"])

    def test_invalid_evidence_rejected(self):
        original = serial("rust", 7599)
        for before, after in (
            ("P4_HOST_BDF=0000:01", "P4_HOST_BDF=0000:02"),
            ("P4_GENERATION=0", "P4_GENERATION=1"),
            ("P4_INPUTS_SHA256=0", "P4_INPUTS_SHA256=1"),
            ("P4_STEP_BEGIN verify-inputs", ""),
            ("verify-inputs rc=0", "verify-inputs rc=1"),
            ("P4_STEP_BEGIN verify-mounted-inputs", ""),
            ("verify-mounted-inputs rc=0", "verify-mounted-inputs rc=1"),
            ("P4_MODE=rust", "P4_MODE=preflight-rust"),
            ("P4_TEARDOWN_EXIT=0", "P4_TEARDOWN_EXIT=1"),
            ("P4_GUEST_EXIT=0", ""),
            ("P4_QEMU_EXIT=0", ""),
            ("P4_CUDA_PASS", "P4_CUDA_PASS\nP4_CUDA_PASS"),
            ("P4_STEP_BEGIN rust-prepare-remove", ""),
            ("rust-prepare-remove rc=0", "rust-prepare-remove rc=1"),
            ("rust-unbind rc=0", "rust-unbind rc=137"),
            ("P4_STEP_BEGIN rust-unbind", "P4_STEP_BEGIN rust-rmmod"),
            ("P4_STEP_END cuda-smoke rc=0", "P4_STEP_END cuda-smoke rc=124"),
            ("7599 MiB", "7000 MiB"),
            ('"ipc_event_ok": true', '"ipc_event_ok": false'),
            ('"ipc_unsupported": false', '"ipc_unsupported": true'),
            ('"verified_words": 64', '"verified_words": 63'),
            ('"generated_tokens": [1974]', '"generated_tokens": []'),
        ):
            with self.subTest(field=before), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.assertIn(before, original)
                self.compare(original.replace(before, after, 1))

    def test_loader_inputs_covers_full_trees_and_detects_unlisted_addition(self):
        script = Path(__file__).resolve().with_name("list_loader_inputs.sh")
        required_lib = (
            "libc.so.6",
            "libm.so.6",
            "libgcc_s.so.1",
            "libstdc++.so.6",
            "libcuda.so.1",
            "libnvidia-ml.so.1",
            "libnvidia-gpucomp.so.1",
            "libnvidia-ptxjitcompiler.so.1",
        )
        required_cuda11 = (
            "libcublas.so.11",
            "libcublasLt.so.11",
            "libcufft.so.10",
            "libcurand.so.10",
            "libnvrtc.so.11.2",
            "libnvrtc-builtins.so.11.8",
            "libcusparse.so.11",
            "libcusolver.so.11",
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy = root / "target" / "p4-validation"
            for name in required_lib:
                path = legacy / "guest-share" / "lib" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            for name in required_cuda11:
                path = legacy / "guest-share" / "cuda11" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            extra = legacy / "guest-share" / "lib" / "libcuda.so.580.178.04"
            extra.write_text("driver")

            listed = subprocess.check_output(
                ["bash", str(script), "target/p4-validation"],
                cwd=root,
                text=True,
            ).splitlines()
            self.assertIn("target/p4-validation/guest-share/lib/libcuda.so.580.178.04", listed)
            self.assertEqual(len(listed), len(required_lib) + len(required_cuda11) + 1)

            share_listed = subprocess.check_output(
                ["bash", str(script), "--share", "target/p4-validation/guest-share"],
                cwd=root,
                text=True,
            ).splitlines()
            self.assertIn("lib/libcuda.so.580.178.04", share_listed)
            self.assertEqual(len(share_listed), len(listed))

            shadow = legacy / "guest-share" / "cuda11" / "libcuda.so.1"
            shadow.write_text("unlisted")
            updated = subprocess.check_output(
                ["bash", str(script), "target/p4-validation"],
                cwd=root,
                text=True,
            ).splitlines()
            self.assertIn("target/p4-validation/guest-share/cuda11/libcuda.so.1", updated)
            self.assertNotEqual(listed, updated)

            escape_link = legacy / "guest-share" / "lib" / "escape.so"
            escape_link.symlink_to("/etc/passwd")
            escaping = subprocess.run(
                ["bash", str(script), "target/p4-validation"],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(escaping.returncode, 0)
            escape_link.unlink()

            extra_dir = legacy / "guest-share" / "cuda11" / "extra"
            extra_dir.mkdir()
            failed = subprocess.run(
                ["bash", str(script), "target/p4-validation"],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(failed.stdout, "")

    def test_verify_inputs_enforces_immutable_generation(self):
        p4_src = Path(__file__).resolve().parent
        runner = (p4_src / "run_matched_guest.sh").read_text()
        start = runner.index("verify_inputs() {")
        end = runner.index("\nhost_health() {", start)
        verify_fn = runner[start:end]

        guest_rel_paths = [
            "lab/lib/libc.so.6",
            "lab/lib/libm.so.6",
            "lab/lib/libgcc_s.so.1",
            "lab/lib/libstdc++.so.6",
            "lab/lib/libcuda.so.1",
            "lab/lib/libnvidia-ml.so.1",
            "lab/lib/libnvidia-gpucomp.so.1",
            "lab/lib/libnvidia-ptxjitcompiler.so.1",
            "lab/cuda11/libcublas.so.11",
            "lab/cuda11/libcublasLt.so.11",
            "lab/cuda11/libcufft.so.10",
            "lab/cuda11/libcurand.so.10",
            "lab/cuda11/libnvrtc.so.11.2",
            "lab/cuda11/libnvrtc-builtins.so.11.8",
            "lab/cuda11/libcusparse.so.11",
            "lab/cuda11/libcusolver.so.11",
            "accept/guest/modules/nvidia_rs.ko",
            "accept/bin/p4_smoke",
            "accept/bin/native_hello.sm61.cubin",
            "accept/bin/cuda_parity_suite",
            "accept/bin/cuda_llm_engine_parity",
        ]
        scripts = (
            "run_matched_guest.sh",
            "matched_guest_init.sh",
            "matched_guest_shm_probe.c",
            "firmware.sha256",
            "list_loader_inputs.sh",
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo_p4 = root / "tests" / "p4"
            repo_p4.mkdir(parents=True)
            gen_dir = root / "gen"
            (gen_dir / "scripts").mkdir(parents=True)

            try:
                for name in scripts:
                    shutil.copy2(p4_src / name, repo_p4 / name)
                    shutil.copy2(p4_src / name, gen_dir / "scripts" / name)
                for name in ("initramfs.cpio.gz", "inputs.sqfs", "nvidia_rs.parmtype", "vmlinuz", "qemu-system-x86_64", "bios-256k.bin"):
                    (gen_dir / name).write_text(name)

                guest_manifest = gen_dir / "guest-inputs.sha256"
                guest_manifest.write_text("".join(
                    f"{hashlib.sha256(rel.encode()).hexdigest()}  {rel}\n"
                    for rel in guest_rel_paths
                ))
                manifest_entries = [*(f"scripts/{s}" for s in scripts), "initramfs.cpio.gz", "inputs.sqfs",
                                    "guest-inputs.sha256", "nvidia_rs.parmtype", "vmlinuz", "qemu-system-x86_64", "bios-256k.bin"]
                inputs_manifest = gen_dir / "inputs.sha256"
                inputs_manifest.write_text("".join(
                    f"{hashlib.sha256((gen_dir / rel).read_bytes()).hexdigest()}  {rel}\n"
                    for rel in manifest_entries
                ))
                gen_id = hashlib.sha256(inputs_manifest.read_bytes()).hexdigest()

                def set_readonly(readonly):
                    for path in sorted(gen_dir.rglob("*"), reverse=True):
                        mode = path.stat().st_mode
                        path.chmod((mode & ~0o222) if readonly else (mode | 0o200))
                    mode = gen_dir.stat().st_mode
                    gen_dir.chmod((mode & ~0o222) if readonly else (mode | 0o200))

                def run_verify(expected_id=gen_id):
                    return subprocess.run(
                        [
                            "bash",
                            "-euo",
                            "pipefail",
                            "-c",
                            f"repo=$1; gen_dir=$2; gen_id=$3; inputs_digest=$3\n{verify_fn}\nverify_inputs --quiet",
                            "_",
                            str(root),
                            str(gen_dir),
                            expected_id,
                        ],
                        capture_output=True,
                        text=True,
                    )

                set_readonly(True)
                self.assertEqual(run_verify().returncode, 0)

                # Live staging files outside gen_dir have no effect on the immutable generation.
                live_dir = root / "target" / "p4-validation" / "guest-share" / "lib"
                live_dir.mkdir(parents=True)
                (live_dir / "libcuda.so.1").write_text("mutated-live-staging")
                self.assertEqual(run_verify().returncode, 0)

                # Writable permission bit inside the generation must fail even with matching hashes.
                set_readonly(False)
                self.assertNotEqual(run_verify().returncode, 0)
                set_readonly(True)
                self.assertEqual(run_verify().returncode, 0)

                # Changing a repo script relative to the built generation must fail.
                (repo_p4 / "matched_guest_init.sh").write_text("# drifted\n")
                self.assertNotEqual(run_verify().returncode, 0)
                shutil.copy2(p4_src / "matched_guest_init.sh", repo_p4 / "matched_guest_init.sh")
                self.assertEqual(run_verify().returncode, 0)

                # Tampering with the SquashFS image must fail.
                set_readonly(False)
                (gen_dir / "inputs.sqfs").write_text("tampered")
                set_readonly(True)
                self.assertNotEqual(run_verify().returncode, 0)
            finally:
                for path in sorted(gen_dir.rglob("*"), reverse=True):
                    os.chmod(path, stat.S_IRWXU)
                if gen_dir.exists():
                    os.chmod(gen_dir, stat.S_IRWXU)

    def test_generation_gc_preserves_lock_inodes_and_pins(self):
        p4_src = Path(__file__).resolve().parent
        builder = (p4_src / "build_matched_guest.sh").read_text()
        start = builder.index('for old_dir in "$guest"/generations/*; do')
        end = builder.index("\nprintf 'P4_GENERATION=%s\\n'", start)
        gc_loop = builder[start:end]

        with tempfile.TemporaryDirectory() as temporary:
            guest = Path(temporary)
            (guest / "generations").mkdir()
            (guest / "pins").mkdir()
            (guest / "preflights").mkdir()
            (guest / "runs").mkdir()

            gen_current = "a" * 64
            gen_pinned = "b" * 64
            gen_pair_pinned = "1" * 64
            gen_unpinned = "c" * 64
            for gid in (gen_current, gen_pinned, gen_pair_pinned, gen_unpinned):
                gdir = guest / "generations" / gid
                gdir.mkdir()
                (gdir / "inputs.sha256").write_text(gid)
                (guest / "generations" / f"{gid}.lock").touch()
                (guest / "preflights" / f"{gid}.tok1.stock").write_text(gid)
            (guest / "pins" / gen_pinned).write_text(f"P4_GENERATION={gen_pinned}\n")
            (guest / "pins" / f"{gen_pair_pinned}.seq2").write_text(
                f"P4_GENERATION={gen_pair_pinned}\nP4_PAIR_TOKEN=seq2\n"
            )
            unpinned_lock = guest / "generations" / f"{gen_unpinned}.lock"
            lock_inode = unpinned_lock.stat().st_ino

            res = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; gen_dir=$2\n{gc_loop}",
                    "_",
                    str(guest),
                    str(guest / "generations" / gen_current),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue((guest / "generations" / gen_current).is_dir())
            self.assertTrue((guest / "generations" / gen_pinned).is_dir())
            self.assertTrue((guest / "generations" / gen_pair_pinned).is_dir())
            self.assertFalse((guest / "generations" / gen_unpinned).exists())
            self.assertFalse((guest / "preflights" / f"{gen_unpinned}.tok1.stock").exists())
            self.assertTrue(unpinned_lock.exists())
            self.assertEqual(unpinned_lock.stat().st_ino, lock_inode)

            # A pin created before the exclusive lock is acquired must prevent deletion.
            gen_raced = "e" * 64
            raced_dir = guest / "generations" / gen_raced
            raced_dir.mkdir()
            (raced_dir / "inputs.sha256").write_text(gen_raced)
            (guest / "generations" / f"{gen_raced}.lock").touch()
            (guest / "preflights" / f"{gen_raced}.tok1.stock").write_text(gen_raced)
            raced_wrapper = (
                f'flock() {{ if [[ "${{1:-}}" == "-n" ]] && [[ "${{2:-}}" == "-x" ]]; then '
                f'printf "P4_GENERATION=%s\\n" "{gen_raced}" > "$guest/pins/{gen_raced}"; '
                f'fi; command flock "$@"; }}\n'
            )
            res_race = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; gen_dir=$2\n{raced_wrapper}{gc_loop}",
                    "_",
                    str(guest),
                    str(guest / "generations" / gen_current),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_race.returncode, 0, res_race.stderr)
            self.assertTrue(raced_dir.is_dir())
            self.assertTrue((guest / "preflights" / f"{gen_raced}.tok1.stock").exists())

    def test_preflight_gate_requires_matching_generation_receipts(self):
        p4_src = Path(__file__).resolve().parent
        runner = (p4_src / "run_matched_guest.sh").read_text()
        start = runner.index("pin_generation() {")
        end = runner.index("\nrun_matched_guest_main() {", start)
        helpers = runner[start:end]

        with tempfile.TemporaryDirectory(prefix="p4 gate ") as temporary:
            guest = Path(temporary)
            (guest / "log").mkdir()
            gen_id = "d" * 64
            inputs_digest = gen_id

            def run_gate(extra_cmd="verify_preflights_passed", *args):
                return subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        f"guest=$1; gen_id=$2; inputs_digest=$2\n{helpers}\n{extra_cmd}",
                        "_",
                        str(guest),
                        gen_id,
                        *[str(a) for a in args],
                    ],
                    capture_output=True,
                    text=True,
                )

            # Missing preflight receipts must fail.
            self.assertNotEqual(run_gate("pair_token=pair1; verify_preflights_passed").returncode, 0)

            for arm in ("stock", "rust"):
                log_path = guest / "log" / f"cuda-preflight-{arm}.123.log"
                log_path.write_text(
                    "\r\n".join(
                        (
                            f"P4_GENERATION={gen_id}",
                            f"P4_INPUTS_SHA256={inputs_digest}",
                            "P4_PREFLIGHT_PASS",
                            "P4_TEARDOWN_EXIT=0",
                            "P4_GUEST_EXIT=0",
                            "P4_QEMU_EXIT=0",
                            "",
                        )
                    )
                )
                rc = run_gate('pair_token=pair1; guest_mode="$3"; log="$4"; record_preflight', f"preflight-{arm}", log_path)
                self.assertEqual(rc.returncode, 0, rc.stderr)

            self.assertEqual(run_gate("pair_token=pair1; verify_preflights_passed").returncode, 0)
            # Token B cannot piggyback on token A's preflight receipts.
            self.assertNotEqual(run_gate("pair_token=pair2; verify_preflights_passed").returncode, 0)
            for arm in ("stock", "rust"):
                log_path = guest / "log" / f"cuda-preflight-{arm}.456.log"
                log_path.write_text(
                    "\r\n".join(
                        (
                            f"P4_GENERATION={gen_id}",
                            f"P4_INPUTS_SHA256={inputs_digest}",
                            "P4_PREFLIGHT_PASS",
                            "P4_TEARDOWN_EXIT=0",
                            "P4_GUEST_EXIT=0",
                            "P4_QEMU_EXIT=0",
                            "",
                        )
                    )
                )
                self.assertEqual(
                    run_gate('pair_token=pair2; guest_mode="$3"; log="$4"; record_preflight', f"preflight-{arm}", log_path).returncode,
                    0,
                )
            self.assertEqual(run_gate("pair_token=pair2; verify_preflights_passed").returncode, 0)

            # Tampering with one preflight log's exit marker must reject physical launch.
            (guest / "log" / "cuda-preflight-rust.123.log").write_text(
                f"P4_GENERATION={gen_id}\nP4_PREFLIGHT_PASS\nP4_TEARDOWN_EXIT=1\nP4_GUEST_EXIT=0\nP4_QEMU_EXIT=0\n"
            )
            self.assertNotEqual(run_gate("pair_token=pair1; verify_preflights_passed").returncode, 0)

            # Completing both physical runs consumes pair receipts and releases only that pair's pin.
            run_gate("pair_token=pair1; pin_generation").check_returncode()
            self.assertTrue((guest / "pins" / f"{gen_id}.pair1").exists())
            run_gate('pair_token=pair1; guest_mode=stock; log="$3"; record_physical_run', guest / "log" / "stock.log").check_returncode()
            self.assertTrue((guest / "pins" / f"{gen_id}.pair1").exists())
            run_gate('pair_token=pair1; guest_mode=rust; log="$3"; record_physical_run', guest / "log" / "rust.log").check_returncode()
            self.assertFalse((guest / "pins" / f"{gen_id}.pair1").exists())
            self.assertFalse((guest / "runs" / f"{gen_id}.pair1.stock").exists())
            self.assertFalse((guest / "runs" / f"{gen_id}.pair1.rust").exists())

            # Interleaved paired runs on the same generation keep each pair's pin isolated.
            run_gate("pair_token=seq1; pin_generation").check_returncode()
            run_gate('pair_token=seq1; guest_mode=stock; log="$3"; record_physical_run', guest / "log" / "stock1.log").check_returncode()
            run_gate("pair_token=seq2; pin_generation").check_returncode()
            run_gate('pair_token=seq2; guest_mode=stock; log="$3"; record_physical_run', guest / "log" / "stock2.log").check_returncode()
            self.assertTrue((guest / "pins" / f"{gen_id}.seq1").exists())
            self.assertTrue((guest / "pins" / f"{gen_id}.seq2").exists())
            run_gate('pair_token=seq1; guest_mode=rust; log="$3"; record_physical_run', guest / "log" / "rust1.log").check_returncode()
            self.assertFalse((guest / "pins" / f"{gen_id}.seq1").exists())
            self.assertTrue((guest / "pins" / f"{gen_id}.seq2").exists())
            # A mismatched owner token in seq2's pin must prevent deletion until its owning pair matches.
            (guest / "pins" / f"{gen_id}.seq2").write_text(f"P4_GENERATION={gen_id}\nP4_PAIR_TOKEN=other\n")
            run_gate('pair_token=seq2; guest_mode=rust; log="$3"; record_physical_run', guest / "log" / "rust2.log").check_returncode()
            self.assertTrue((guest / "pins" / f"{gen_id}.seq2").exists())
            (guest / "pins" / f"{gen_id}.seq2").write_text(f"P4_GENERATION={gen_id}\nP4_PAIR_TOKEN=seq2\n")
            run_gate('pair_token=seq2; guest_mode=stock; log="$3"; record_physical_run', guest / "log" / "stock2b.log").check_returncode()
            run_gate('pair_token=seq2; guest_mode=rust; log="$3"; record_physical_run', guest / "log" / "rust2b.log").check_returncode()
            self.assertFalse((guest / "pins" / f"{gen_id}.seq2").exists())

    def test_readme_build_handoff_fails_closed_on_error(self):
        readme = (Path(__file__).resolve().parent / "README.md").read_text()
        self.assertIn("unset P4_GENERATION P4_PAIR_TOKEN", readme)
        self.assertIn("generation_assignment=$(tests/p4/build_matched_guest.sh --pin", readme)
        self.assertIn('--rust-module "$rust_module" --rust-sha256 "$rust_sha256"', readme)
        self.assertIn('eval "$generation_assignment"', readme)
        self.assertIn('test -n "${P4_GENERATION:-}"', readme)
        self.assertIn('test -n "${P4_PAIR_TOKEN:-}"', readme)
        res = subprocess.run(
            [
                "bash",
                "-ec",
                'P4_GENERATION=stale; P4_PAIR_TOKEN=stale; unset P4_GENERATION P4_PAIR_TOKEN; '
                'generation_assignment=$(false); eval "$generation_assignment"',
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0)

    def test_unpin_scopes_to_pair_token_and_module_digest_is_validated(self):
        p4_src = Path(__file__).resolve().parent
        builder = (p4_src / "build_matched_guest.sh").read_text()
        start = builder.index('if [[ -n "$unpin_generation" ]]; then')
        end = builder.index("\nfor module in", start)
        unpin_block = builder[start:end]

        with tempfile.TemporaryDirectory() as temporary:
            guest = Path(temporary)
            gen_id = "f" * 64
            (guest / "generations").mkdir()
            (guest / "pins").mkdir()
            (guest / "preflights").mkdir()
            (guest / "runs").mkdir()
            (guest / "pins" / f"{gen_id}.pair1").write_text(f"P4_GENERATION={gen_id}\nP4_PAIR_TOKEN=pair1\n")
            (guest / "pins" / f"{gen_id}.pair2").write_text(f"P4_GENERATION={gen_id}\nP4_PAIR_TOKEN=pair2\n")
            (guest / "runs" / f"{gen_id}.pair1.stock").write_text("s1")
            (guest / "runs" / f"{gen_id}.pair2.stock").write_text("s2")
            (guest / "preflights" / f"{gen_id}.pair1.stock").write_text("p1")
            (guest / "preflights" / f"{gen_id}.pair2.stock").write_text("p2")

            # Tokenless --unpin must fail closed and leave both pairs untouched.
            no_tok = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; unpin_generation=$2; retire_generation=; pair_token=\n{unpin_block}",
                    "_",
                    str(guest),
                    gen_id,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(no_tok.returncode, 0)
            self.assertIn("Missing P4 pair token for --unpin", no_tok.stderr)
            self.assertTrue((guest / "pins" / f"{gen_id}.pair1").exists())
            self.assertTrue((guest / "pins" / f"{gen_id}.pair2").exists())

            res = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; unpin_generation=$2; retire_generation=; pair_token=$3\n{unpin_block}",
                    "_",
                    str(guest),
                    gen_id,
                    "pair1",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse((guest / "pins" / f"{gen_id}.pair1").exists())
            self.assertFalse((guest / "runs" / f"{gen_id}.pair1.stock").exists())
            self.assertFalse((guest / "preflights" / f"{gen_id}.pair1.stock").exists())
            self.assertTrue((guest / "pins" / f"{gen_id}.pair2").exists())
            self.assertTrue((guest / "runs" / f"{gen_id}.pair2.stock").exists())
            self.assertTrue((guest / "preflights" / f"{gen_id}.pair2.stock").exists())

            # --retire-all-pairs explicitly removes all remaining pair pins, runs, and preflights.
            retire = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; unpin_generation=; retire_generation=$2; pair_token=\n{unpin_block}",
                    "_",
                    str(guest),
                    gen_id,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(retire.returncode, 0, retire.stderr)
            self.assertFalse((guest / "pins" / f"{gen_id}.pair2").exists())
            self.assertFalse((guest / "runs" / f"{gen_id}.pair2.stock").exists())
            self.assertFalse((guest / "preflights" / f"{gen_id}.pair2.stock").exists())

            # Also verify CLI --unpin honors P4_PAIR_TOKEN in an isolated checkout.
            cli_repo = guest / "cli_repo"
            (cli_repo / "tests" / "p4").mkdir(parents=True)
            (cli_repo / "target" / "p4-acceptance" / "guest" / "pins").mkdir(parents=True)
            (cli_repo / "target" / "p4-acceptance" / "guest" / "runs").mkdir(parents=True)
            (cli_repo / "target" / "p4-acceptance" / "guest" / "preflights").mkdir(parents=True)
            shutil.copy2(p4_src / "build_matched_guest.sh", cli_repo / "tests/p4/build_matched_guest.sh")
            cli_guest = cli_repo / "target/p4-acceptance/guest"
            (cli_guest / "pins" / f"{gen_id}.envtok").write_text(f"P4_GENERATION={gen_id}\n")
            (cli_guest / "pins" / f"{gen_id}.keep").write_text(f"P4_GENERATION={gen_id}\n")
            cli_env = {k: v for k, v in os.environ.items() if k != "P4_PAIR_TOKEN"}
            self.assertNotEqual(
                subprocess.run(
                    ["bash", str(cli_repo / "tests/p4/build_matched_guest.sh"), "--unpin", gen_id],
                    env=cli_env,
                    capture_output=True,
                    text=True,
                ).returncode,
                0,
            )
            cli_env["P4_PAIR_TOKEN"] = "envtok"
            cli_res = subprocess.run(
                ["bash", str(cli_repo / "tests/p4/build_matched_guest.sh"), "--unpin", gen_id],
                env=cli_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(cli_res.returncode, 0, cli_res.stderr)
            self.assertFalse((cli_guest / "pins" / f"{gen_id}.envtok").exists())
            self.assertTrue((cli_guest / "pins" / f"{gen_id}.keep").exists())

            cap_start = builder.index("rust_module_src=")
            cap_end = builder.index("\nloader_output=", cap_start)
            capture_block = builder[cap_start:cap_end]
            rootfs = guest / "rootfs"
            rootfs.mkdir()
            mod_file = guest / "nvidia_rs.ko"
            mod_bytes = b"module-bytes"
            mod_file.write_bytes(mod_bytes)
            good_digest = hashlib.sha256(mod_bytes).hexdigest()
            bad_digest = "0" * 64

            good = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; rootfs=$2; rust_module=$3; rust_sha256=$4\n{capture_block}",
                    "_",
                    str(guest),
                    str(rootfs),
                    str(mod_file),
                    good_digest,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual((rootfs / "accept/guest/modules/nvidia_rs.ko").read_bytes(), mod_bytes)

            bad = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; rootfs=$2; rust_module=$3; rust_sha256=$4\n{capture_block}",
                    "_",
                    str(guest),
                    str(rootfs),
                    str(mod_file),
                    bad_digest,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)

    def test_explicit_pair_token_and_device_quarantine_enforcement(self):
        p4_src = Path(__file__).resolve().parent
        runner_path = p4_src / "run_matched_guest.sh"
        runner = runner_path.read_text()

        # CLI must fail closed when neither P4_PAIR_TOKEN nor --pair-token is provided.
        clean_env = {k: v for k, v in os.environ.items() if k not in ("P4_GENERATION", "P4_PAIR_TOKEN", "P4_HOST_STATE_DIR")}
        no_token = subprocess.run(
            ["bash", str(runner_path), "--generation", "0" * 64, "cuda-preflight-stock"],
            env=clean_env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(no_token.returncode, 0)
        self.assertIn("Missing P4 pair token", no_token.stderr)

        start = runner.index("pin_generation() {")
        end = runner.index("\nrun_matched_guest_main() {", start)
        helpers = runner[start:end]

        def stage_checkout(checkout: Path, host_state: Path, pair_token: str, qemu_exit: int, qemu_script: str = None):
            (checkout / "tests/p4").mkdir(parents=True)
            for name in (
                "run_matched_guest.sh",
                "matched_guest_init.sh",
                "matched_guest_shm_probe.c",
                "firmware.sha256",
                "list_loader_inputs.sh",
                "compare_cuda_guest.py",
            ):
                shutil.copy2(p4_src / name, checkout / "tests/p4" / name)
            guest_dir = checkout / "target/p4-acceptance/guest"
            (guest_dir / "generations").mkdir(parents=True)
            (guest_dir / "preflights").mkdir(parents=True)
            (guest_dir / "log").mkdir(parents=True)
            stage = guest_dir / "stage"
            (stage / "scripts").mkdir(parents=True)
            for name in (
                "run_matched_guest.sh",
                "matched_guest_init.sh",
                "matched_guest_shm_probe.c",
                "firmware.sha256",
                "list_loader_inputs.sh",
            ):
                shutil.copy2(checkout / "tests/p4" / name, stage / "scripts" / name)
            for blob in ("inputs.sqfs", "initramfs.cpio.gz", "vmlinuz", "bios-256k.bin"):
                (stage / blob).write_text(f"{checkout.name}-{blob}\n")
            (stage / "nvidia_rs.parmtype").write_text("")
            qemu_stub = stage / "qemu-system-x86_64"
            qemu_stub.write_text(qemu_script or f"#!/bin/bash\necho STUB_QEMU_ATTACHED\nexit {qemu_exit}\n")
            qemu_stub.chmod(0o755)
            required_inputs = [
                "lab/lib/libc.so.6",
                "lab/lib/libm.so.6",
                "lab/lib/libgcc_s.so.1",
                "lab/lib/libstdc++.so.6",
                "lab/lib/libcuda.so.1",
                "lab/lib/libnvidia-ml.so.1",
                "lab/lib/libnvidia-gpucomp.so.1",
                "lab/lib/libnvidia-ptxjitcompiler.so.1",
                "lab/cuda11/libcublas.so.11",
                "lab/cuda11/libcublasLt.so.11",
                "lab/cuda11/libcufft.so.10",
                "lab/cuda11/libcurand.so.10",
                "lab/cuda11/libnvrtc.so.11.2",
                "lab/cuda11/libnvrtc-builtins.so.11.8",
                "lab/cuda11/libcusparse.so.11",
                "lab/cuda11/libcusolver.so.11",
                "accept/guest/modules/nvidia_rs.ko",
                "accept/bin/p4_smoke",
                "accept/bin/native_hello.sm61.cubin",
                "accept/bin/cuda_parity_suite",
                "accept/bin/cuda_llm_engine_parity",
            ]
            (stage / "guest-inputs.sha256").write_text(
                "".join(f"{'0' * 64}  {item}\n" for item in required_inputs)
            )
            manifest_paths = [
                "scripts/run_matched_guest.sh",
                "scripts/matched_guest_init.sh",
                "scripts/matched_guest_shm_probe.c",
                "scripts/firmware.sha256",
                "scripts/list_loader_inputs.sh",
                "initramfs.cpio.gz",
                "inputs.sqfs",
                "guest-inputs.sha256",
                "nvidia_rs.parmtype",
                "vmlinuz",
                "qemu-system-x86_64",
                "bios-256k.bin",
            ]
            manifest_text = "".join(
                f"{hashlib.sha256((stage / rel).read_bytes()).hexdigest()}  {rel}\n"
                for rel in manifest_paths
            )
            (stage / "inputs.sha256").write_text(manifest_text)
            gen_id = hashlib.sha256(manifest_text.encode()).hexdigest()
            gen_dir = guest_dir / "generations" / gen_id
            stage.rename(gen_dir)
            for root_path, dirs, files in os.walk(gen_dir):
                for fname in files:
                    p = Path(root_path) / fname
                    p.chmod(p.stat().st_mode & ~0o222)
                for dname in dirs:
                    d = Path(root_path) / dname
                    d.chmod(d.stat().st_mode & ~0o222)
            gen_dir.chmod(gen_dir.stat().st_mode & ~0o222)
            for arm in ("stock", "rust"):
                plog = guest_dir / "log" / f"cuda-preflight-{arm}.{pair_token}.log"
                plog.write_text(
                    "\r\n".join(
                        (
                            f"P4_GENERATION={gen_id}",
                            f"P4_INPUTS_SHA256={gen_id}",
                            "P4_PREFLIGHT_PASS",
                            "P4_TEARDOWN_EXIT=0",
                            "P4_GUEST_EXIT=0",
                            "P4_QEMU_EXIT=0",
                            "",
                        )
                    )
                )
                (guest_dir / "preflights" / f"{gen_id}.{pair_token}.{arm}").write_text(
                    f"P4_GENERATION={gen_id}\n"
                    f"P4_INPUTS_SHA256={gen_id}\n"
                    f"P4_PAIR_TOKEN={pair_token}\n"
                    f"P4_PREFLIGHT_LOG={plog.name}\n"
                )
            return gen_id, guest_dir

        def run_cli_with_stubs(checkout: Path, host_state: Path, args, health_ok=True, vfio_ok=True, sync_ok=True):
            env = {**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"}
            sync_stub = "" if sync_ok else "sync() { return 1; }\n"
            cmd = (
                f'source "$1"\n'
                f'host_health() {{ return {0 if health_ok else 1}; }}\n'
                f'verify_vfio_device() {{ return {0 if vfio_ok else 1}; }}\n'
                f'{sync_stub}'
                f'ulimit() {{ :; }}\n'
                f'shift\n'
                f'run_matched_guest_main "$@"'
            )
            return subprocess.run(
                ["bash", "-euo", "pipefail", "-c", cmd, "_", str(checkout / "tests/p4/run_matched_guest.sh"), *args],
                env=env,
                capture_output=True,
                text=True,
            )

        with tempfile.TemporaryDirectory(prefix="p4 q state ") as temporary:
            root = Path(temporary)
            legacy = root / "legacy"
            guest = root / "guest"
            host_state = root / "host_state"
            (guest / "log").mkdir(parents=True)
            gen_id = "c" * 64
            inputs_digest = gen_id
            bdf = "0000:01:00.0"

            try:
                # Direct CLI invocation without --ack-log must dispatch clearance and report missing acknowledgement.
                missing_ack = subprocess.run(
                    ["bash", str(runner_path), "--clear-quarantine", bdf],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state)},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(missing_ack.returncode, 0)
                self.assertIn("Missing --ack-log", missing_ack.stderr)

                def run_q(cmd, *args, health_ok=True, vfio_ok=True):
                    stubs = (
                        f"host_health() {{ return {0 if health_ok else 1}; }}\n"
                        f"verify_vfio_device() {{ return {0 if vfio_ok else 1}; }}\n"
                    )
                    return subprocess.run(
                        [
                            "bash",
                            "-euo",
                            "pipefail",
                            "-c",
                            f"legacy=$1; guest=$2; host_state=$3; gen_id=$4; inputs_digest=$4\n{helpers}\n{stubs}\n{cmd}",
                            "_",
                            str(legacy),
                            str(guest),
                            str(host_state),
                            gen_id,
                            *[str(a) for a in args],
                        ],
                        capture_output=True,
                        text=True,
                    )

                # Helpers must also reject an empty pair_token / P4_PAIR_TOKEN.
                self.assertNotEqual(run_q("pair_token=; P4_PAIR_TOKEN=; pin_generation").returncode, 0)
                self.assertNotEqual(
                    run_q('pair_token=; P4_PAIR_TOKEN=; guest_mode=stock; log="$5"; record_physical_run', guest / "log" / "x.log").returncode,
                    0,
                )

                # Clean armed run releases quarantine only when recorded P4_LOG matches (even with spaces and '=' in paths).
                eq_log = guest / "log" / "lab=debug" / "cuda-rust.ok=1.log"
                eq_log.parent.mkdir(parents=True, exist_ok=True)
                ok_rel = run_q(
                    'arm_device_quarantine "$5" cuda-rust "$gen_id" tok1 "$6"\n'
                    'test -e "$host_state/quarantine/$5"\n'
                    'release_in_flight_quarantine "$5" "$6"\n'
                    'test ! -e "$host_state/quarantine/$5"',
                    bdf,
                    eq_log,
                )
                self.assertEqual(ok_rel.returncode, 0, ok_rel.stderr)

                # Write failure during mark_quarantine_unresolved must keep original in-flight marker and P4_LOG intact.
                orig_log = guest / "log" / "lab=debug" / "cuda-rust.orig=1.log"
                write_guard = run_q(
                    'arm_device_quarantine "$5" cuda-rust "$gen_id" tok1 "$6"\n'
                    '(trap "" XFSZ; ulimit -f 0; mark_quarantine_unresolved "$5" "disk full" || true)\n',
                    bdf,
                    orig_log,
                )
                self.assertEqual(write_guard.returncode, 0, write_guard.stderr)
                qfile = host_state / "quarantine" / bdf
                self.assertIn(f"P4_LOG={orig_log}", qfile.read_text())
                qfile.unlink()

                # Reject unsafe host_state permissions, symlinks, and world-writable non-sticky parents,
                # using an existing staged checkout so execution reaches directory validation.
                checkout_guard = root / "checkout_guard"
                stage_checkout(checkout_guard, host_state, "tok_guard", qemu_exit=1)
                bad_perm_state = root / "bad_perm_state"
                bad_perm_state.mkdir(mode=0o755)
                bad_perm_state.chmod(0o755)
                bad_perm_res = run_cli_with_stubs(
                    checkout_guard,
                    bad_perm_state,
                    ["--migrate-legacy-quarantine"],
                )
                self.assertNotEqual(bad_perm_res.returncode, 0)
                self.assertIn("must have 0700 permissions", bad_perm_res.stderr)

                sym_state = root / "sym_state"
                sym_state.symlink_to(bad_perm_state)
                sym_res = run_cli_with_stubs(
                    checkout_guard,
                    sym_state,
                    ["--migrate-legacy-quarantine"],
                )
                self.assertNotEqual(sym_res.returncode, 0)
                self.assertIn("must not be a symlink", sym_res.stderr)

                open_parent = root / "open_parent"
                open_parent.mkdir()
                open_parent.chmod(0o777)
                open_parent_res = run_cli_with_stubs(
                    checkout_guard,
                    open_parent / "state",
                    ["--migrate-legacy-quarantine"],
                )
                self.assertNotEqual(open_parent_res.returncode, 0)
                self.assertIn("writable by group/others without sticky bit", open_parent_res.stderr)

                private_state = root / "private_state"
                private_state.mkdir(mode=0o700)
                private_state.chmod(0o700)
                private_res = run_cli_with_stubs(
                    checkout_guard,
                    private_state,
                    ["--migrate-legacy-quarantine"],
                )
                self.assertEqual(private_res.returncode, 0, private_res.stderr)
                self.assertIn("No legacy quarantine markers found.", private_res.stdout)

                # Unreadable in-flight marker must fail release instead of returning success silently.
                # When running as root (CAP_DAC_OVERRIDE), drop privileges for the chmod 0000 read check.
                if os.geteuid() != 0 or shutil.which("setpriv"):
                    unpriv_base = select_unpriv_tmp_base()
                    with tempfile.TemporaryDirectory(prefix="p4-unpriv-", dir=unpriv_base) as unpriv_tmp:
                        unpriv_root = Path(unpriv_tmp)
                        unpriv_root.chmod(0o755)
                        u_host = unpriv_root / "host_state"
                        u_legacy = unpriv_root / "legacy"
                        u_guest = unpriv_root / "guest"
                        (u_host / "quarantine").mkdir(parents=True)
                        u_host.chmod(0o700)
                        (u_host / "quarantine").chmod(0o700)
                        u_legacy.mkdir(parents=True)
                        (u_guest / "log").mkdir(parents=True)
                        if os.geteuid() == 0:
                            for p in [u_host, u_host / "quarantine", u_legacy, u_guest, u_guest / "log"]:
                                os.chown(p, 65534, 65534)
                            cmd_prefix = ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups"]
                        else:
                            cmd_prefix = []
                        unpriv_precheck = subprocess.run(
                            [
                                *cmd_prefix,
                                "bash",
                                "-euo",
                                "pipefail",
                                "-c",
                                'test -x "$1" && test -r "$2" && test -w "$2"',
                                "_",
                                str(unpriv_root),
                                str(u_host / "quarantine"),
                            ],
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(unpriv_precheck.returncode, 0, unpriv_precheck.stderr)
                        unreadable_q = subprocess.run(
                            [
                                *cmd_prefix,
                                "bash",
                                "-euo",
                                "pipefail",
                                "-c",
                                f"legacy=$1; guest=$2; host_state=$3; gen_id=$4; inputs_digest=$4\n{helpers}\n"
                                'arm_device_quarantine "$5" cuda-rust "$gen_id" tok1 "$6"\n'
                                'test -r "$host_state/quarantine/$5"\n'
                                'chmod 0000 "$host_state/quarantine/$5"\n'
                                'release_in_flight_quarantine "$5" "$6"',
                                "_",
                                str(u_legacy),
                                str(u_guest),
                                str(u_host),
                                gen_id,
                                bdf,
                                str(u_guest / "log" / "u.log"),
                            ],
                            capture_output=True,
                            text=True,
                        )
                        self.assertNotEqual(unreadable_q.returncode, 0)
                        self.assertIn("cannot read quarantine marker", unreadable_q.stderr)
                        (u_host / "quarantine" / bdf).chmod(0o600)
                        (u_host / "quarantine" / bdf).unlink()

                        # Unreadable legacy marker must fail migration without deleting the legacy marker.
                        u_co = unpriv_root / "co"
                        u_lq = u_co / "target/p4-validation/quarantine"
                        u_scripts = u_co / "tests/p4"
                        u_lq.mkdir(parents=True)
                        u_scripts.mkdir(parents=True)
                        shutil.copy2(runner_path, u_scripts / "run_matched_guest.sh")
                        (u_lq / bdf).write_text("P4_STATUS=unresolved_teardown\nP4_LOG=u.log\n")
                        if os.geteuid() == 0:
                            for p in [u_co, *u_co.rglob("*")]:
                                os.chown(p, 65534, 65534)
                        legacy_precheck = subprocess.run(
                            [
                                *cmd_prefix,
                                "bash",
                                "-euo",
                                "pipefail",
                                "-c",
                                'test -r "$1" && test -r "$2"',
                                "_",
                                str(u_scripts / "run_matched_guest.sh"),
                                str(u_lq / bdf),
                            ],
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(legacy_precheck.returncode, 0, legacy_precheck.stderr)
                        (u_lq / bdf).chmod(0o000)
                        unreadable_leg = subprocess.run(
                            [
                                *cmd_prefix,
                                "bash",
                                "-euo",
                                "pipefail",
                                "-c",
                                'source "$1"; ulimit() { :; }; shift; run_matched_guest_main "$@"',
                                "_",
                                str(u_scripts / "run_matched_guest.sh"),
                                "--migrate-legacy-quarantine",
                                str(u_co),
                            ],
                            env={**clean_env, "P4_HOST_STATE_DIR": str(u_host), "P4_RUNNER_SOURCE_ONLY": "1"},
                            capture_output=True,
                            text=True,
                        )
                        self.assertNotEqual(unreadable_leg.returncode, 0)
                        self.assertIn("cannot read legacy quarantine marker", unreadable_leg.stderr)
                        self.assertTrue((u_lq / bdf).exists())
                        self.assertFalse((u_host / "quarantine" / bdf).exists())
                        (u_lq / bdf).chmod(0o600)

                # Exercise the real production launcher failure path in a lab=debug checkout, then verify
                # checkout B is blocked by the shared host-level quarantine until cleared via CLI.
                checkout_a = root / "lab=debug"
                checkout_b = root / "checkout_b"
                checkout_c = root / "checkout_c"
                gen_a, guest_a = stage_checkout(checkout_a, host_state, "tok_a", qemu_exit=1)
                gen_b, _ = stage_checkout(checkout_b, host_state, "tok_b", qemu_exit=1)
                gen_c, _ = stage_checkout(checkout_c, host_state, "tok_c", qemu_exit=1)

                # Failed durability flush (sync -f) must abort before attaching QEMU while keeping the marker.
                flush_fail = run_cli_with_stubs(
                    checkout_b,
                    host_state,
                    ["--generation", gen_b, "--pair-token", "tok_b", "cuda-stock", bdf],
                    sync_ok=False,
                )
                self.assertNotEqual(flush_fail.returncode, 0)
                self.assertIn("failed to flush quarantine marker", flush_fail.stderr)
                self.assertNotIn("STUB_QEMU_ATTACHED", flush_fail.stdout + flush_fail.stderr)
                self.assertTrue(qfile.is_file())
                qfile.unlink()

                fail_launch = run_cli_with_stubs(
                    checkout_a,
                    host_state,
                    ["--generation", gen_a, "--pair-token", "tok_a", "cuda-stock", bdf],
                )
                self.assertNotEqual(fail_launch.returncode, 0)
                self.assertTrue(qfile.is_file())
                qtext = qfile.read_text()
                self.assertIn("P4_STATUS=unresolved_teardown", qtext)
                recorded_log = next(
                    line.split("=", 1)[1] for line in qtext.splitlines() if line.startswith("P4_LOG=")
                )
                self.assertTrue(Path(recorded_log).is_file())
                self.assertIn("lab=debug", recorded_log)
                self.assertIn(str(guest_a / "log"), recorded_log)

                blocked_b = run_cli_with_stubs(
                    checkout_b,
                    host_state,
                    ["--generation", gen_b, "--pair-token", "tok_b", "cuda-stock", bdf],
                )
                self.assertNotEqual(blocked_b.returncode, 0)
                self.assertIn("quarantined", blocked_b.stderr)
                self.assertIn(recorded_log, blocked_b.stderr)
                def bash_printf_q(value: str) -> str:
                    return subprocess.check_output(
                        ["bash", "-c", 'printf "%q" "$1"', "_", value],
                        text=True,
                    )

                def assert_next_ack_command(output: str, expected_log: str) -> None:
                    expected_header = (
                        f"Inspect {expected_log}, verify host health and vfio-pci binding, then clear with:"
                    )
                    expected_command = (
                        f"  tests/p4/run_matched_guest.sh --clear-quarantine {bdf} "
                        f"--ack-log {bash_printf_q(expected_log)}"
                    )
                    lines = output.splitlines()
                    self.assertIn(expected_header, lines)
                    self.assertIn(expected_command, lines)

                clear_cmd = next(
                    line.strip() for line in blocked_b.stderr.splitlines() if "--clear-quarantine" in line
                )
                self.assertEqual(
                    clear_cmd,
                    f"tests/p4/run_matched_guest.sh --clear-quarantine {bdf} --ack-log {bash_printf_q(recorded_log)}",
                )
                self.assertNotIn("STUB_QEMU_ATTACHED", blocked_b.stdout + blocked_b.stderr)

                # CLI clearance must fail on wrong ack-log, unhealthy host, or non-vfio-pci device.
                self.assertNotEqual(
                    run_cli_with_stubs(
                        checkout_b, host_state, ["--clear-quarantine", bdf, "--ack-log", "wrong.log"]
                    ).returncode,
                    0,
                )
                self.assertNotEqual(
                    run_cli_with_stubs(
                        checkout_b, host_state, ["--clear-quarantine", bdf, "--ack-log", recorded_log], health_ok=False
                    ).returncode,
                    0,
                )
                self.assertNotEqual(
                    run_cli_with_stubs(
                        checkout_b, host_state, ["--clear-quarantine", bdf, "--ack-log", recorded_log], vfio_ok=False
                    ).returncode,
                    0,
                )
                self.assertTrue(qfile.is_file())

                # Verified CLI clearance from checkout B removes the shared marker and unblocks attachment.
                cleared = run_cli_with_stubs(
                    checkout_b,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", recorded_log],
                )
                self.assertEqual(cleared.returncode, 0, cleared.stderr)
                self.assertFalse(qfile.exists())

                # Active-checkout legacy marker must block attachment (with quoted recovery command) until migrated and cleared.
                legacy_qdir_b = checkout_b / "target/p4-validation/quarantine"
                legacy_qdir_b.mkdir(parents=True)
                legacy_log_b = checkout_b / "target/p4-acceptance/guest/log/legacy=old.log"
                legacy_log_b.write_text("legacy\n")
                (legacy_qdir_b / bdf).write_text(
                    "P4_STATUS=unresolved_teardown\n"
                    f"P4_HOST_BDF={bdf}\n"
                    "P4_MODE=cuda-rust\n"
                    f"P4_GENERATION={gen_b}\n"
                    "P4_PAIR_TOKEN=tok_b\n"
                    "P4_LOG=legacy=old.log\n"
                )
                blocked_legacy = run_cli_with_stubs(
                    checkout_b,
                    host_state,
                    ["--generation", gen_b, "--pair-token", "tok_b", "cuda-stock", bdf],
                )
                self.assertNotEqual(blocked_legacy.returncode, 0)
                self.assertIn("legacy quarantine marker", blocked_legacy.stderr)
                legacy_clear_cmd = next(
                    line.strip() for line in blocked_legacy.stderr.splitlines() if "--clear-quarantine" in line
                )
                self.assertEqual(
                    legacy_clear_cmd,
                    f"tests/p4/run_matched_guest.sh --clear-quarantine {bdf} --ack-log {bash_printf_q(str(legacy_log_b))}",
                )

                # Verify tab-containing paths in recovery output match Bash %q quoting without executing the command.
                tab_log = guest / "log" / "lab\tdebug" / "tabbed.log"
                tab_q = run_q(
                    'arm_device_quarantine "$5" cuda-rust "$gen_id" tok1 "$6"\n'
                    'check_device_quarantine "$5" || true',
                    bdf,
                    tab_log,
                )
                self.assertEqual(tab_q.returncode, 0, tab_q.stderr)
                tab_clear_cmd = next(
                    line.strip() for line in tab_q.stderr.splitlines() if "--clear-quarantine" in line
                )
                self.assertEqual(
                    tab_clear_cmd,
                    f"tests/p4/run_matched_guest.sh --clear-quarantine {bdf} --ack-log {bash_printf_q(str(tab_log))}",
                )
                qfile.unlink()
                self.assertNotIn("STUB_QEMU_ATTACHED", blocked_legacy.stdout + blocked_legacy.stderr)

                # Active legacy lock must block migration before fencing or reading/modifying markers.
                legacy_lock_b = checkout_b / "target/p4-validation/ao-p4-guest.lock"
                legacy_lock_b.write_text("")
                with open(legacy_lock_b, "r+", encoding="utf-8") as lfh:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    try:
                        active_legacy = run_cli_with_stubs(
                            checkout_b,
                            host_state,
                            ["--migrate-legacy-quarantine", str(checkout_b)],
                        )
                        self.assertNotEqual(active_legacy.returncode, 0)
                        self.assertIn("legacy launcher is active", active_legacy.stderr)
                        self.assertTrue((legacy_qdir_b / bdf).exists())
                        self.assertFalse(qfile.exists())
                    finally:
                        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

                # Empty-P4_LOG legacy marker must fail migration without deleting the legacy marker.
                saved_legacy_text = (legacy_qdir_b / bdf).read_text()
                (legacy_qdir_b / bdf).write_text("P4_STATUS=unresolved_teardown\nP4_LOG=\n")
                empty_log_legacy = run_cli_with_stubs(
                    checkout_b,
                    host_state,
                    ["--migrate-legacy-quarantine", str(checkout_b)],
                )
                self.assertNotEqual(empty_log_legacy.returncode, 0)
                self.assertTrue((legacy_qdir_b / bdf).exists())
                self.assertFalse(qfile.exists())
                (legacy_qdir_b / bdf).write_text(saved_legacy_text)

                # Interrupted migration (sync -f failure after write) must leave legacy marker and allow clean retry.
                interrupted_mig = run_cli_with_stubs(
                    checkout_b,
                    host_state,
                    ["--migrate-legacy-quarantine", str(checkout_b)],
                    sync_ok=False,
                )
                self.assertNotEqual(interrupted_mig.returncode, 0)
                self.assertTrue(qfile.is_file())
                self.assertTrue((legacy_qdir_b / bdf).is_file())
                self.assertTrue(legacy_lock_b.is_dir())
                # Fenced legacy lock must reject legacy launcher open (exec 9<>"$legacy/ao-p4-guest.lock").
                fenced_legacy_open = subprocess.run(
                    ["bash", "-ec", 'exec 9<>"$1"', "_", str(legacy_lock_b)],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fenced_legacy_open.returncode, 0)

                # Retrying migration through a physical path after an interrupted symlink-alias migration must
                # normalize to physical identity and flush the existing record rather than queueing a duplicate.
                sym_co = root / "sym_checkout_b"
                sym_co.symlink_to(checkout_b)
                sym_interrupted = run_cli_with_stubs(
                    checkout_b,
                    host_state,
                    ["--migrate-legacy-quarantine", str(sym_co)],
                    sync_ok=False,
                )
                self.assertNotEqual(sym_interrupted.returncode, 0)
                self.assertTrue(qfile.is_file())
                self.assertTrue((legacy_qdir_b / bdf).is_file())

                # Retrying migration from a different working directory with relative checkout resolves absolute P4_LOG
                # and completes the interrupted migration cleanly without duplicating the record.
                rel_checkout = os.path.relpath(checkout_b, start=root / "checkout_a_cwd")
                (root / "checkout_a_cwd").mkdir()
                retried_mig = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; ulimit() { :; }; shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_b / "tests/p4/run_matched_guest.sh"),
                        "--migrate-legacy-quarantine",
                        rel_checkout,
                    ],
                    cwd=root / "checkout_a_cwd",
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(retried_mig.returncode, 0, retried_mig.stderr)
                self.assertFalse((legacy_qdir_b / bdf).exists())
                self.assertTrue(qfile.is_file())
                self.assertEqual(list((host_state / "quarantine").glob(f"{bdf}.pending.*")), [])
                self.assertIn(f"P4_LOG={legacy_log_b.resolve()}", qfile.read_text())

                # A second legacy marker in another checkout (using the same log basename) must convert qfile into
                # a queue-gate sentinel (without P4_LOG=) and queue both records under $bdf.pending.*, blocking both
                # older shared-state launchers and basename-only acknowledgements until sequentially cleared.
                legacy_qdir_a = checkout_a / "target/p4-validation/quarantine"
                legacy_qdir_a.mkdir(parents=True)
                legacy_log_a = checkout_a / "target/p4-acceptance/guest/log/legacy=old.log"
                legacy_log_a.write_text("other\n")
                (legacy_qdir_a / bdf).write_text("P4_STATUS=unresolved_teardown\nP4_LOG=legacy=old.log\n")
                queued_mig = run_cli_with_stubs(
                    checkout_b,
                    host_state,
                    ["--migrate-legacy-quarantine", str(checkout_a)],
                )
                self.assertEqual(queued_mig.returncode, 0, queued_mig.stderr)
                self.assertFalse((legacy_qdir_a / bdf).exists())
                self.assertTrue((checkout_a / "target/p4-validation/ao-p4-guest.lock").is_dir())
                qtext_gate = qfile.read_text()
                gate_fields = dict(
                    ln.split("=", 1) for ln in qtext_gate.splitlines() if "=" in ln
                )
                self.assertEqual(gate_fields.get("P4_STATUS"), "queued_reconcile_required")
                self.assertNotIn("P4_LOG", gate_fields)
                self.assertFalse(any(ln.startswith("P4_LOG=") for ln in qtext_gate.splitlines()))
                pending_markers = sorted((host_state / "quarantine").glob(f"{bdf}.pending.*"))
                self.assertEqual(len(pending_markers), 2)
                pending_logs = {
                    next(ln.split("=", 1)[1] for ln in pm.read_text().splitlines() if ln.startswith("P4_LOG="))
                    for pm in pending_markers
                }
                self.assertEqual(pending_logs, {str(legacy_log_b.resolve()), str(legacy_log_a.resolve())})

                # Older shared-state launcher (requiring P4_LOG in $bdf and ignoring .pending.*) cannot clear or attach.
                old_launcher_probe = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'q=$1\n'
                        'test -e "$q"\n'
                        'if grep -q "^P4_LOG=" "$q"; then exit 0; else echo "ABORT: missing P4_LOG in $q" >&2; exit 1; fi',
                        "_",
                        str(qfile),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(old_launcher_probe.returncode, 0)
                self.assertIn("missing P4_LOG", old_launcher_probe.stderr)

                # Basename-only --ack-log must be rejected when queued records have full paths.
                basename_ack = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", "legacy=old.log"],
                )
                self.assertNotEqual(basename_ack.returncode, 0)
                self.assertEqual(len(list((host_state / "quarantine").glob(f"{bdf}.pending.*"))), 2)

                # Clear first record (promoted from P4_HEAD_PENDING = legacy_log_b) -> promotes remaining record into qfile.
                cleared_first = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", str(legacy_log_b.resolve())],
                )
                self.assertEqual(cleared_first.returncode, 0, cleared_first.stderr)
                self.assertTrue(qfile.is_file())
                self.assertIn(f"P4_LOG={legacy_log_a.resolve()}", qfile.read_text())
                self.assertEqual(list((host_state / "quarantine").glob(f"{bdf}.pending.*")), [])

                still_blocked_c = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--generation", gen_c, "--pair-token", "tok_c", "cuda-stock", bdf],
                )
                self.assertNotEqual(still_blocked_c.returncode, 0)
                self.assertIn(str(legacy_log_a.resolve()), still_blocked_c.stderr)
                self.assertNotIn("STUB_QEMU_ATTACHED", still_blocked_c.stdout + still_blocked_c.stderr)

                # Clear second (promoted) record -> qfile is now removed and checkout C launches cleanly.
                cleared_second = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", str(legacy_log_a.resolve())],
                )
                self.assertEqual(cleared_second.returncode, 0, cleared_second.stderr)
                self.assertFalse(qfile.exists())

                unblocked_c = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--generation", gen_c, "--pair-token", "tok_c", "cuda-stock", bdf],
                )
                self.assertIn("STUB_QEMU_ATTACHED", unblocked_c.stdout)
                # Clean up quarantine left by stub qemu exit 1.
                qfile.unlink(missing_ok=True)

                # Legacy basename-only record without '/' accepts basename only when unique across queued records.
                qfile.write_text("P4_STATUS=unresolved_teardown\nP4_LOG=unique_legacy.log\n")
                dup_pending = host_state / "quarantine" / f"{bdf}.pending.ffffffffffffffff"
                dup_pending.write_text(f"P4_STATUS=unresolved_teardown\nP4_LOG={checkout_a}/unique_legacy.log\n")
                ambig_res = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", "unique_legacy.log"],
                )
                self.assertNotEqual(ambig_res.returncode, 0)
                self.assertIn("ambiguous", ambig_res.stderr)
                dup_pending.unlink()
                uniq_res = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", "unique_legacy.log"],
                )
                self.assertEqual(uniq_res.returncode, 0, uniq_res.stderr)
                self.assertFalse(qfile.exists())

                # Verify 3-record queue transitions (3 -> 2 keeps queue-gate sentinel; 2 -> 1 promotes; 1 -> 0 removes).
                for idx, co_name in enumerate(("q3_a", "q3_b", "q3_c"), 1):
                    co = root / co_name
                    (co / "target/p4-validation/quarantine").mkdir(parents=True)
                    (co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                    (co / f"target/p4-acceptance/guest/log/q3_{idx}.log").write_text(f"{idx}\n")
                    (co / "target/p4-validation/quarantine" / bdf).write_text(
                        f"P4_STATUS=unresolved_teardown\nP4_LOG=q3_{idx}.log\n"
                    )
                mig3 = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--migrate-legacy-quarantine", str(root / "q3_a"), str(root / "q3_b"), str(root / "q3_c")],
                )
                self.assertEqual(mig3.returncode, 0, mig3.stderr)
                self.assertIn("P4_STATUS=queued_reconcile_required", qfile.read_text())
                self.assertIn("P4_PENDING_COUNT=3", qfile.read_text())
                self.assertEqual(len(list((host_state / "quarantine").glob(f"{bdf}.pending.*"))), 3)

                for expected_remaining in (2, 1, 0):
                    head_log = next(
                        ln.split("=", 1)[1]
                        for ln in qfile.read_text().splitlines()
                        if ln.startswith("P4_HEAD_LOG=") or ln.startswith("P4_LOG=")
                    )
                    clr = run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--clear-quarantine", bdf, "--ack-log", head_log],
                    )
                    self.assertEqual(clr.returncode, 0, clr.stderr)
                    if expected_remaining == 2:
                        self.assertIn("P4_STATUS=queued_reconcile_required", qfile.read_text())
                        self.assertIn("P4_PENDING_COUNT=2", qfile.read_text())
                        self.assertEqual(len(list((host_state / "quarantine").glob(f"{bdf}.pending.*"))), 2)
                    elif expected_remaining == 1:
                        promoted_text = qfile.read_text()
                        promoted_fields = dict(
                            ln.split("=", 1) for ln in promoted_text.splitlines() if "=" in ln
                        )
                        self.assertNotEqual(promoted_fields.get("P4_STATUS"), "queued_reconcile_required")
                        self.assertTrue(any(ln.startswith("P4_LOG=") for ln in promoted_text.splitlines()))
                        self.assertEqual(list((host_state / "quarantine").glob(f"{bdf}.pending.*")), [])
                    else:
                        self.assertFalse(qfile.exists())

                # Reject relative --ack-log paths for full-path records across checkouts with matching relative log paths.
                rel_a = root / "rel_a"
                rel_b = root / "rel_b"
                for idx, co in enumerate((rel_a, rel_b), 1):
                    (co / "target/p4-validation/quarantine").mkdir(parents=True)
                    (co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                    (co / "target/p4-acceptance/guest/log/shared-rel.log").write_text(f"{idx}\n")
                    (co / "target/p4-validation/quarantine" / bdf).write_text(
                        "P4_STATUS=unresolved_teardown\nP4_LOG=target/p4-acceptance/guest/log/shared-rel.log\n"
                    )
                rel_mig = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--migrate-legacy-quarantine", str(rel_a), str(rel_b)],
                )
                self.assertEqual(rel_mig.returncode, 0, rel_mig.stderr)
                rel_ack_from_a = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }; shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        "target/p4-acceptance/guest/log/shared-rel.log",
                    ],
                    cwd=rel_a,
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(rel_ack_from_a.returncode, 0)
                self.assertIn("does not match recorded P4_LOG", rel_ack_from_a.stderr)
                rel_ack_from_b = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }; shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        "target/p4-acceptance/guest/log/shared-rel.log",
                    ],
                    cwd=rel_b,
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(rel_ack_from_b.returncode, 0)
                self.assertIn("does not match recorded P4_LOG", rel_ack_from_b.stderr)
                self.assertEqual(len(list((host_state / "quarantine").glob(f"{bdf}.pending.*"))), 2)
                for _ in range(2):
                    head_log = next(
                        ln.split("=", 1)[1]
                        for ln in qfile.read_text().splitlines()
                        if ln.startswith("P4_HEAD_LOG=") or ln.startswith("P4_LOG=")
                    )
                    clr_abs = run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--clear-quarantine", bdf, "--ack-log", head_log],
                    )
                    self.assertEqual(clr_abs.returncode, 0, clr_abs.stderr)
                self.assertFalse(qfile.exists())

                # Leaf symlink replacement (old A log -> B log) must not clear B, while directory symlink aliases still work.
                log_a_leaf = (guest / "log" / "leaf-a.log").resolve()
                log_b_leaf = (guest / "log" / "leaf-b.log").resolve()
                log_b_leaf.write_text("b\n")
                if log_a_leaf.exists() or log_a_leaf.is_symlink():
                    log_a_leaf.unlink()
                log_a_leaf.symlink_to(log_b_leaf)
                self.assertEqual(
                    run_q('write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_leaf "$6" "teardown failed"', bdf, str(log_b_leaf)).returncode,
                    0,
                )
                stale_sym_ack = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", str(log_a_leaf)],
                )
                self.assertNotEqual(stale_sym_ack.returncode, 0)
                self.assertIn("must not be a symlink", stale_sym_ack.stderr)
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(log_b_leaf)]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())
                log_a_leaf.unlink()

                # Symlinked p4-validation directory migration must resolve the exact same log identity for all 3 source forms,
                # and ambiguous non-checkout directories with basename logs must fail.
                symval_co = root / "symval_co"
                (symval_co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                symval_log = symval_co / "target/p4-acceptance/guest/log/symval.log"
                symval_log.write_text("sv\n")
                scratch_val = root / "scratch_p4_validation"
                (scratch_val / "quarantine").mkdir(parents=True)
                (scratch_val / "quarantine" / bdf).write_text("P4_STATUS=unresolved_teardown\nP4_LOG=symval.log\n")
                (symval_co / "target/p4-validation").symlink_to(scratch_val)
                symval_mig = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--migrate-legacy-quarantine", str(symval_co / "target/p4-validation/quarantine")],
                )
                self.assertEqual(symval_mig.returncode, 0, symval_mig.stderr)
                self.assertIn(f"P4_LOG={symval_log.resolve()}", qfile.read_text())
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(symval_log.resolve())]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                ambig_dir = root / "ambig_standalone_val"
                (ambig_dir / "quarantine").mkdir(parents=True)
                (ambig_dir / "quarantine" / bdf).write_text("P4_STATUS=unresolved_teardown\nP4_LOG=missing-orphan.log\n")
                ambig_mig = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--migrate-legacy-quarantine", str(ambig_dir / "quarantine")],
                )
                self.assertNotEqual(ambig_mig.returncode, 0)
                self.assertIn("ambiguous legacy directory", ambig_mig.stderr)
                self.assertTrue((ambig_dir / "quarantine" / bdf).exists())
                self.assertFalse(qfile.exists())

                # Reject incomplete write_quarantine_file when P4_REASON is empty (ulimit -f 0).
                incomplete_write = run_q(
                    '(trap "" XFSZ; ulimit -f 0; write_quarantine_file "$host_state/quarantine/$5.pending.emptytest" unresolved_teardown "$5" cuda-rust "$gen_id" tok1 "$6" "" || echo WRITE_FAILED)\n'
                    'test ! -e "$host_state/quarantine/$5.pending.emptytest"',
                    bdf,
                    str(guest / "log" / "incomplete.log"),
                )
                self.assertEqual(incomplete_write.returncode, 0, incomplete_write.stderr)
                self.assertIn("WRITE_FAILED", incomplete_write.stdout)

                # Symlinked quarantine directory migration must fence lock and resolve basename logs in the checkout, not the symlink target.
                sym_co = root / "sym_co"
                (sym_co / "target/p4-validation").mkdir(parents=True)
                (sym_co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                sym_log = sym_co / "target/p4-acceptance/guest/log/sym-q.log"
                sym_log.write_text("sym\n")
                scratch_q = root / "scratch_quarantine"
                scratch_q.mkdir()
                (scratch_q / bdf).write_text("P4_STATUS=unresolved_teardown\nP4_LOG=sym-q.log\n")
                (sym_co / "target/p4-validation/quarantine").symlink_to(scratch_q)
                sym_mig = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--migrate-legacy-quarantine", str(sym_co / "target/p4-validation/quarantine")],
                )
                self.assertEqual(sym_mig.returncode, 0, sym_mig.stderr)
                self.assertTrue((sym_co / "target/p4-validation/ao-p4-guest.lock").is_dir())
                self.assertFalse((root / "ao-p4-guest.lock").exists())
                self.assertIn(f"P4_LOG={sym_log.resolve()}", qfile.read_text())
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(sym_log.resolve())]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # Staged pending copy matching primary must clear in a single acknowledgment (no double ack).
                staged_log = str((guest / "log" / "staged-dup.log").resolve())
                staged_dup = run_q(
                    'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok1 "$6" "teardown failed"\n'
                    'demote_primary_to_pending "$host_state/quarantine/$5" "$5" > /dev/null\n'
                    'clear_device_quarantine "$5" "$6"',
                    bdf,
                    staged_log,
                )
                self.assertEqual(staged_dup.returncode, 0, staged_dup.stderr)
                self.assertFalse(qfile.exists())
                self.assertEqual(list((host_state / "quarantine").glob(f"{bdf}.pending.*")), [])

                # Failed mv during queue advance (3->2 and 2->1) and final gate replacement must preserve retryability.
                for idx, co_name in enumerate(("failmv_a", "failmv_b", "failmv_c"), 1):
                    co = root / co_name
                    (co / "target/p4-validation/quarantine").mkdir(parents=True)
                    (co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                    (co / f"target/p4-acceptance/guest/log/fmv_{idx}.log").write_text(f"{idx}\n")
                    (co / "target/p4-validation/quarantine" / bdf).write_text(
                        f"P4_STATUS=unresolved_teardown\nP4_LOG=fmv_{idx}.log\n"
                    )
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--migrate-legacy-quarantine", str(root / "failmv_a"), str(root / "failmv_b"), str(root / "failmv_c")],
                    ).returncode,
                    0,
                )
                first_head_log = next(
                    ln.split("=", 1)[1] for ln in qfile.read_text().splitlines() if ln.startswith("P4_HEAD_LOG=")
                )
                # Simulate failed mv of staged gate onto qfile while active was moved to .clearing -> retry must succeed!
                fail_mv_3_2 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'mv() { if [[ $# -ge 2 && "$(basename -- "${@: -2:1}")" == *".stage."* ]]; then return 1; fi; command mv "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        first_head_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_mv_3_2.returncode, 0)
                self.assertTrue(any((host_state / "quarantine").glob(f"{bdf}.pending.*.clearing")))
                retry_3_2 = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", first_head_log],
                )
                self.assertEqual(retry_3_2.returncode, 0, retry_3_2.stderr)
                self.assertEqual(len(list((host_state / "quarantine").glob(f"{bdf}.pending.*"))), 2)

                # Clear remaining 2 records: simulate failed mv on 2->1 promotion too, then post-rename sync failure, then retry and clear final record.
                second_head_log = next(
                    ln.split("=", 1)[1] for ln in qfile.read_text().splitlines() if ln.startswith("P4_HEAD_LOG=")
                )
                assert_next_ack_command(retry_3_2.stdout, second_head_log)
                fail_mv_2_1 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'mv() { if [[ $# -ge 2 && "$(basename -- "${@: -2:1}")" == *".stage."* ]]; then return 1; fi; command mv "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        second_head_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_mv_2_1.returncode, 0)
                self.assertTrue(any((host_state / "quarantine").glob(f"{bdf}.pending.*.clearing")))
                # Also simulate post-rename sync -f "$qfile" failure in 2->1: device remains blocked, retry of second_head_log completes without acknowledging final_log.
                fail_sync_2_1 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        f'sync() {{ if [[ "${{@: -1}}" == */"{bdf}" ]]; then return 1; fi; command sync "$@"; }}\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        second_head_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_sync_2_1.returncode, 0)
                self.assertIn("failed to flush promoted quarantine marker", fail_sync_2_1.stderr)
                # Final record must still block physical attachment before retry completes.
                self.assertNotEqual(run_q('check_device_quarantine "$5"', bdf, second_head_log).returncode, 0)
                retry_sync_2_1 = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", second_head_log],
                )
                self.assertEqual(retry_sync_2_1.returncode, 0, retry_sync_2_1.stderr)
                final_log = next(
                    ln.split("=", 1)[1] for ln in qfile.read_text().splitlines() if ln.startswith("P4_LOG=")
                )
                assert_next_ack_command(retry_sync_2_1.stdout, final_log)
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--clear-quarantine", bdf, "--ack-log", final_log],
                    ).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())
                self.assertEqual(list((host_state / "quarantine").glob(f"{bdf}.pending*")), [])

                # Post-rename sync -f "$qfile" failure in 3->2 gate advance + interrupted staging copy cleanup must not reactivate cleared record.
                for idx, co_name in enumerate(("postsync_a", "postsync_b", "postsync_c"), 1):
                    co = root / co_name
                    (co / "target/p4-validation/quarantine").mkdir(parents=True)
                    (co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                    (co / f"target/p4-acceptance/guest/log/ps_{idx}.log").write_text(f"{idx}\n")
                    (co / "target/p4-validation/quarantine" / bdf).write_text(
                        f"P4_STATUS=unresolved_teardown\nP4_LOG=ps_{idx}.log\n"
                    )
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--migrate-legacy-quarantine", str(root / "postsync_a"), str(root / "postsync_b"), str(root / "postsync_c")],
                    ).returncode,
                    0,
                )
                ps_head_1 = next(
                    ln.split("=", 1)[1] for ln in qfile.read_text().splitlines() if ln.startswith("P4_HEAD_LOG=")
                )
                fail_sync_3_2 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        f'sync() {{ if [[ "${{@: -1}}" == */"{bdf}" ]]; then return 1; fi; command sync "$@"; }}\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        ps_head_1,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_sync_3_2.returncode, 0)
                self.assertIn("failed to flush queue-gate marker", fail_sync_3_2.stderr)
                self.assertNotEqual(run_q('check_device_quarantine "$5"', bdf, ps_head_1).returncode, 0)
                retry_ps_3_2 = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", ps_head_1])
                self.assertEqual(retry_ps_3_2.returncode, 0, retry_ps_3_2.stderr)
                ps_head_2 = next(
                    ln.split("=", 1)[1] for ln in qfile.read_text().splitlines() if ln.startswith("P4_HEAD_LOG=")
                )
                assert_next_ack_command(retry_ps_3_2.stdout, ps_head_2)
                self.assertEqual(len(list((host_state / "quarantine").glob(f"{bdf}.pending.*"))), 2)
                for _ in range(2):
                    ps_next = next(
                        ln.split("=", 1)[1]
                        for ln in qfile.read_text().splitlines()
                        if ln.startswith("P4_HEAD_LOG=") or ln.startswith("P4_LOG=")
                    )
                    self.assertEqual(
                        run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", ps_next]).returncode,
                        0,
                    )
                self.assertFalse(qfile.exists())

                # Staged duplicate copy of primary A + pending B (no gate yet) must move A's staging copy to .clearing before publishing B (no reactivation).
                dup_a_log = str((guest / "log" / "dup-react-a.log").resolve())
                dup_b_log = str((guest / "log" / "dup-react-b.log").resolve())
                Path(dup_b_log).write_text("b\n")
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_da "$6" "fail a"\n'
                        'demote_primary_to_pending "$host_state/quarantine/$5" "$5" > /dev/null\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.bbbbbbbbbbbbbbbb" unresolved_teardown "$5" cuda-rust "$gen_id" tok_db "$7" "fail b"',
                        bdf,
                        dup_a_log,
                        dup_b_log,
                    ).returncode,
                    0,
                )
                q_fields = dict(ln.split("=", 1) for ln in qfile.read_text().splitlines() if "=" in ln)
                self.assertNotEqual(q_fields.get("P4_STATUS"), "queued_reconcile_required")
                self.assertEqual(q_fields.get("P4_LOG"), dup_a_log)
                pending_texts = [p.read_text() for p in (host_state / "quarantine").glob(f"{bdf}.pending.*")]
                self.assertEqual(len(pending_texts), 2)
                self.assertTrue(any(f"P4_LOG={dup_a_log}" in txt for txt in pending_texts))
                self.assertTrue(any(f"P4_LOG={dup_b_log}" in txt for txt in pending_texts))
                # Interrupt after publishing B while A's staging copy would otherwise remain: simulate post-mv sync failure.
                # Verify A's staging copy was moved to .clearing before publishing B, so acknowledging B never reactivates A!
                dup_a_head = q_fields["P4_LOG"]
                fail_dup_sync = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        f'sync() {{ if [[ "${{@: -1}}" == */"{bdf}" ]]; then return 1; fi; command sync "$@"; }}\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        dup_a_head,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_dup_sync.returncode, 0)
                non_clearing_pending = [
                    p for p in (host_state / "quarantine").glob(f"{bdf}.pending.*") if not p.name.endswith(".clearing")
                ]
                # Only B's pending file (if not yet unlinked) may exist as non-.clearing; A's staging copy is .clearing.
                for p in non_clearing_pending:
                    self.assertNotIn(dup_a_head, p.read_text())
                # Successor B must be refused while A's unfinished transition journal remains;
                # retrying A finishes cleanly without reactivating A's .clearing staging copy, then B clears cleanly.
                dup_rem = next(
                    ln.split("=", 1)[1] for ln in qfile.read_text().splitlines() if ln.startswith("P4_LOG=")
                )
                self.assertNotEqual(dup_rem, dup_a_head)
                refuse_dup_b = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", dup_rem],
                )
                self.assertNotEqual(refuse_dup_b.returncode, 0)
                self.assertIn(f"expects --ack-log matching {dup_a_head}", refuse_dup_b.stderr)
                retry_dup_a = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", dup_a_head],
                )
                self.assertEqual(retry_dup_a.returncode, 0, retry_dup_a.stderr)
                assert_next_ack_command(retry_dup_a.stdout, dup_rem)
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", dup_rem]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())
                self.assertEqual(list((host_state / "quarantine").glob(f"{bdf}.pending*")), [])

                # Orphaned gate with 1 remaining pending record: interrupted final unlink after gate replacement stays retryable.
                orphan_log = str((guest / "log" / "orphan-last.log").resolve())
                (host_state / "quarantine" / f"{bdf}.pending.1111222233334444").write_text(
                    f"P4_STATUS=unresolved_teardown\nP4_HOST_BDF={bdf}\nP4_MODE=cuda-rust\nP4_GENERATION={gen_id}\nP4_PAIR_TOKEN=tok_o\nP4_LOG={orphan_log}\n"
                )
                qfile.write_text(
                    f"P4_STATUS=queued_reconcile_required\nP4_HOST_BDF={bdf}\nP4_QUEUE_FORMAT=2\nP4_PENDING_COUNT=1\nP4_HEAD_PENDING={bdf}.pending.1111222233334444\nP4_HEAD_LOG={orphan_log}\n"
                )
                fail_final_rm = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        f'rm() {{ if [[ "$*" == */"{bdf}" ]]; then return 1; fi; command rm "$@"; }}\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        orphan_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_final_rm.returncode, 0)
                self.assertTrue(qfile.is_file())
                self.assertIn(f"P4_LOG={orphan_log}", qfile.read_text())
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--clear-quarantine", bdf, "--ack-log", orphan_log],
                    ).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())
                self.assertEqual(list((host_state / "quarantine").glob(f"{bdf}.pending*")), [])

                # Symlinked checkout alias retargeted while quarantine active must not transfer ack to a different file or strand the original.
                ws_v1 = root / "ws_v1"
                ws_v2 = root / "ws_v2"
                for ws, tag in ((ws_v1, "v1"), (ws_v2, "v2")):
                    (ws / "target/p4-acceptance/guest/log").mkdir(parents=True)
                    (ws / "target/p4-acceptance/guest/log/alias-run.log").write_text(f"{tag}\n")
                ws_alias = root / "ws_alias"
                ws_alias.symlink_to(ws_v1)
                alias_log = ws_alias / "target/p4-acceptance/guest/log/alias-run.log"
                self.assertEqual(
                    run_q('arm_device_quarantine "$5" cuda-rust "$gen_id" tok_al "$6"', bdf, alias_log).returncode,
                    0,
                )
                self.assertIn(f"P4_LOG={(ws_v1 / 'target/p4-acceptance/guest/log/alias-run.log').resolve()}", qfile.read_text())
                ws_alias.unlink()
                ws_alias.symlink_to(ws_v2)
                self.assertNotEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(alias_log)]).returncode,
                    0,
                )
                self.assertTrue(qfile.is_file())
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--clear-quarantine", bdf, "--ack-log", str((ws_v1 / "target/p4-acceptance/guest/log/alias-run.log").resolve())],
                    ).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # Reject symlinked log leaves during legacy migration while leaving the legacy marker intact.
                symleaf_co = root / "symleaf_co"
                (symleaf_co / "target/p4-validation/quarantine").mkdir(parents=True)
                (symleaf_co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                symleaf_target = symleaf_co / "target/p4-acceptance/guest/log/real.log"
                symleaf_target.write_text("real\n")
                symleaf_link = symleaf_co / "target/p4-acceptance/guest/log/symleaf.log"
                symleaf_link.symlink_to(symleaf_target)
                (symleaf_co / "target/p4-validation/quarantine" / bdf).write_text(
                    "P4_STATUS=unresolved_teardown\nP4_LOG=symleaf.log\n"
                )
                symleaf_mig = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--migrate-legacy-quarantine", str(symleaf_co)],
                )
                self.assertNotEqual(symleaf_mig.returncode, 0)
                self.assertIn("names a symlinked log", symleaf_mig.stderr)
                self.assertTrue((symleaf_co / "target/p4-validation/quarantine" / bdf).is_file())
                self.assertFalse(qfile.exists())

                # Symlink hop/../target/p4-validation(/quarantine) must derive marker and basename log from the same physical checkout.
                hop_a = root / "hop_a"
                hop_b = root / "hop_b"
                (hop_a / "target/p4-acceptance/guest/log").mkdir(parents=True)
                (hop_a / "target/p4-acceptance/guest/log/same.log").write_text("a\n")
                (hop_b / "sub").mkdir(parents=True)
                (hop_b / "target/p4-validation/quarantine").mkdir(parents=True)
                (hop_b / "target/p4-acceptance/guest/log").mkdir(parents=True)
                (hop_b / "target/p4-acceptance/guest/log/same.log").write_text("b\n")
                (hop_b / "target/p4-validation/quarantine" / bdf).write_text(
                    "P4_STATUS=unresolved_teardown\nP4_LOG=same.log\n"
                )
                (hop_a / "hop").symlink_to(hop_b / "sub")
                hop_mig = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--migrate-legacy-quarantine", str(hop_a / "hop/../target/p4-validation/quarantine")],
                )
                self.assertEqual(hop_mig.returncode, 0, hop_mig.stderr)
                self.assertFalse((hop_b / "target/p4-validation/quarantine" / bdf).exists())
                self.assertIn(f"P4_LOG={(hop_b / 'target/p4-acceptance/guest/log/same.log').resolve()}", qfile.read_text())
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--clear-quarantine", bdf, "--ack-log", str((hop_b / "target/p4-acceptance/guest/log/same.log").resolve())],
                    ).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # Quarantine directory flush failures (3->2, 2->1, 1->0) must remain retryable and never confuse a later marker.
                for idx, co_name in enumerate(("dirsync_a", "dirsync_b", "dirsync_c"), 1):
                    co = root / co_name
                    (co / "target/p4-validation/quarantine").mkdir(parents=True)
                    (co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                    (co / f"target/p4-acceptance/guest/log/ds_{idx}.log").write_text(f"{idx}\n")
                    (co / "target/p4-validation/quarantine" / bdf).write_text(
                        f"P4_STATUS=unresolved_teardown\nP4_LOG=ds_{idx}.log\n"
                    )
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--migrate-legacy-quarantine", str(root / "dirsync_a"), str(root / "dirsync_b"), str(root / "dirsync_c")],
                    ).returncode,
                    0,
                )
                for step_idx in range(3):
                    cur_head = next(
                        ln.split("=", 1)[1]
                        for ln in qfile.read_text().splitlines()
                        if ln.startswith("P4_HEAD_LOG=") or ln.startswith("P4_LOG=")
                    )
                    fail_dir_sync = subprocess.run(
                        [
                            "bash",
                            "-euo",
                            "pipefail",
                            "-c",
                            'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                            'sync() { if [[ "${@: -1}" == */quarantine ]]; then return 1; fi; command sync "$@"; }\n'
                            'shift; run_matched_guest_main "$@"',
                            "_",
                            str(checkout_c / "tests/p4/run_matched_guest.sh"),
                            "--clear-quarantine",
                            bdf,
                            "--ack-log",
                            cur_head,
                        ],
                        env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(fail_dir_sync.returncode, 0)
                    self.assertIn("failed to flush quarantine directory", fail_dir_sync.stderr)
                    # Device must remain blocked while directory flush transition is pending.
                    self.assertNotEqual(run_q('check_device_quarantine "$5"', bdf, cur_head).returncode, 0)
                    if step_idx == 2:
                        self.assertFalse(qfile.exists())
                        # A later distinct marker written before retry must not be cleared by retrying cur_head!
                        later_log = str((guest / "log" / "later-distinct.log").resolve())
                        later_log_path = Path(later_log)
                        later_log_path.write_text("later\n")
                        self.assertEqual(
                            run_q('write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_lat "$6" "later"', bdf, later_log).returncode,
                            0,
                        )
                        stale_retry = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", cur_head])
                        self.assertNotEqual(stale_retry.returncode, 0)
                        self.assertIn("does not match recorded P4_LOG", stale_retry.stderr)
                        self.assertEqual(
                            run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", later_log]).returncode,
                            0,
                        )
                        self.assertFalse(qfile.exists())
                    else:
                        retry_dir = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", cur_head])
                        self.assertEqual(retry_dir.returncode, 0, retry_dir.stderr)
                        next_head = next(
                            ln.split("=", 1)[1]
                            for ln in qfile.read_text().splitlines()
                            if ln.startswith("P4_HEAD_LOG=") or ln.startswith("P4_LOG=")
                        )
                        assert_next_ack_command(retry_dir.stdout, next_head)
                # Also verify clean 1->0 directory flush retry directly.
                final_ds_log = str((guest / "log" / "final-dirsync.log").resolve())
                Path(final_ds_log).write_text("fds\n")
                self.assertEqual(
                    run_q('write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_fds "$6" "fds"', bdf, final_ds_log).returncode,
                    0,
                )
                fail_1_0_dir = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() { if [[ "${@: -1}" == */quarantine ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        final_ds_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_1_0_dir.returncode, 0)
                self.assertIn("failed to flush quarantine directory", fail_1_0_dir.stderr)
                self.assertFalse(qfile.exists())
                self.assertNotEqual(run_q('check_device_quarantine "$5"', bdf, final_ds_log).returncode, 0)
                retry_1_0 = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", final_ds_log])
                self.assertEqual(retry_1_0.returncode, 0, retry_1_0.stderr)
                self.assertFalse((host_state / "quarantine" / f".{bdf}.ack-transition").exists())

                # Equivalent target/./p4-validation and target//p4-validation/./quarantine/. spellings must resolve cleanly.
                for eq_name, suffix in (("eq_val", "target/./p4-validation"), ("eq_quar", "target//p4-validation/./quarantine/.")):
                    eq_co = root / eq_name
                    (eq_co / "target/p4-validation/quarantine").mkdir(parents=True)
                    (eq_co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                    (eq_co / "target/p4-acceptance/guest/log/failed.log").write_text("eq\n")
                    (eq_co / "target/p4-validation/quarantine" / bdf).write_text(
                        "P4_STATUS=unresolved_teardown\nP4_LOG=failed.log\n"
                    )
                    eq_mig = run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--migrate-legacy-quarantine", f"{eq_co}/{suffix}"],
                    )
                    self.assertEqual(eq_mig.returncode, 0, eq_mig.stderr)
                    self.assertFalse((eq_co / "target/p4-validation/quarantine" / bdf).exists())
                    eq_log_resolved = str((eq_co / "target/p4-acceptance/guest/log/failed.log").resolve())
                    self.assertIn(f"P4_LOG={eq_log_resolved}", qfile.read_text())
                    self.assertEqual(
                        run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", eq_log_resolved]).returncode,
                        0,
                    )
                    self.assertFalse(qfile.exists())

                # Legacy source-directory sync failure keeps .legacy-retire.* retryable and blocks attachment until retry succeeds.
                srcsync_co = root / "srcsync_co"
                (srcsync_co / "target/p4-validation/quarantine").mkdir(parents=True)
                (srcsync_co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                srcsync_log = srcsync_co / "target/p4-acceptance/guest/log/srcsync.log"
                srcsync_log.write_text("srcsync\n")
                (srcsync_co / "target/p4-validation/quarantine" / bdf).write_text(
                    "P4_STATUS=unresolved_teardown\nP4_LOG=srcsync.log\n"
                )
                fail_src_sync = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() { if [[ "${@: -1}" == */srcsync_co/target/p4-validation/quarantine ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--migrate-legacy-quarantine",
                        str(srcsync_co),
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_src_sync.returncode, 0)
                self.assertIn("failed to flush legacy quarantine directory", fail_src_sync.stderr)
                self.assertTrue(any((host_state / "quarantine").glob(f".{bdf}.legacy-retire.*")))
                # Clear the primary marker first so check_device_quarantine is tested against the retirement journal alone.
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(srcsync_log.resolve())]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())
                rj_guard = run_q('check_device_quarantine "$5"', bdf, str(srcsync_log.resolve()))
                self.assertNotEqual(rj_guard.returncode, 0)
                self.assertIn("un-flushed legacy quarantine retirement", rj_guard.stderr)
                self.assertIn("tests/p4/run_matched_guest.sh --migrate-legacy-quarantine\n", rj_guard.stderr)
                # No-argument recovery completes un-flushed retirement whose source marker was already unlinked.
                retry_src_sync = run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine"])
                self.assertEqual(retry_src_sync.returncode, 0, retry_src_sync.stderr)
                self.assertFalse(any((host_state / "quarantine").glob(f".{bdf}.legacy-retire.*")))
                self.assertEqual(run_q('check_device_quarantine "$5"', bdf, str(srcsync_log.resolve())).returncode, 0)

                # When a retirement journal's legacy source marker still exists, the guard must name that source and no-arg migration must refuse.
                src_rem_co = root / "src_rem_co"
                (src_rem_co / "target/p4-validation/quarantine").mkdir(parents=True)
                (src_rem_co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                src_rem_log = src_rem_co / "target/p4-acceptance/guest/log/srcrem.log"
                src_rem_log.write_text("srcrem\n")
                src_rem_marker = src_rem_co / "target/p4-validation/quarantine" / bdf
                src_rem_marker.write_text("P4_STATUS=unresolved_teardown\nP4_LOG=srcrem.log\n")
                src_rem_qdir = (src_rem_co / "target/p4-validation/quarantine").resolve()
                src_rem_hash = hashlib.sha256(str(src_rem_qdir).encode()).hexdigest()[:16]
                src_rem_journal = host_state / "quarantine" / f".{bdf}.legacy-retire.{src_rem_hash}"
                src_rem_journal.write_text(
                    f"P4_LEGACY_BDF={bdf}\n"
                    f"P4_LEGACY_SOURCE={src_rem_co.resolve()}\n"
                    f"P4_LEGACY_DIR={src_rem_qdir}\n"
                    f"P4_LEGACY_MARKER={src_rem_marker.resolve()}\n"
                )
                src_rem_guard = run_q('check_device_quarantine "$5"', bdf, str(src_rem_log.resolve()))
                self.assertNotEqual(src_rem_guard.returncode, 0)
                self.assertIn(f"--migrate-legacy-quarantine {bash_printf_q(str(src_rem_co.resolve()))}", src_rem_guard.stderr)
                noarg_refused = run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine"])
                self.assertNotEqual(noarg_refused.returncode, 0)
                self.assertNotIn("No legacy quarantine markers found.", noarg_refused.stdout)
                self.assertIn(f"--migrate-legacy-quarantine {bash_printf_q(str(src_rem_co.resolve()))}", noarg_refused.stderr)
                retry_with_src = run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine", str(src_rem_co)])
                self.assertEqual(retry_with_src.returncode, 0, retry_with_src.stderr)
                self.assertFalse(src_rem_marker.exists())
                self.assertFalse(src_rem_journal.exists())
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(src_rem_log.resolve())]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # Migration must refuse a BDF with an unfinished ack-transition until --clear-quarantine completes.
                for idx, co_name in enumerate(("ackprot_a", "ackprot_b", "ackprot_c"), 1):
                    co = root / co_name
                    (co / "target/p4-validation/quarantine").mkdir(parents=True)
                    (co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                    (co / f"target/p4-acceptance/guest/log/ap_{idx}.log").write_text(f"{idx}\n")
                    (co / "target/p4-validation/quarantine" / bdf).write_text(
                        f"P4_STATUS=unresolved_teardown\nP4_LOG=ap_{idx}.log\n"
                    )
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--migrate-legacy-quarantine", str(root / "ackprot_a"), str(root / "ackprot_b"), str(root / "ackprot_c")],
                    ).returncode,
                    0,
                )
                ap_head_1 = next(
                    ln.split("=", 1)[1] for ln in qfile.read_text().splitlines() if ln.startswith("P4_HEAD_LOG=")
                )
                fail_ap_dir = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() { if [[ "${@: -1}" == */quarantine ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        ap_head_1,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_ap_dir.returncode, 0)
                ap_fourth = root / "ackprot_d"
                (ap_fourth / "target/p4-validation/quarantine").mkdir(parents=True)
                (ap_fourth / "target/p4-acceptance/guest/log").mkdir(parents=True)
                (ap_fourth / "target/p4-acceptance/guest/log/ap_4.log").write_text("4\n")
                (ap_fourth / "target/p4-validation/quarantine" / bdf).write_text(
                    "P4_STATUS=unresolved_teardown\nP4_LOG=ap_4.log\n"
                )
                blocked_mig = run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine", str(ap_fourth)])
                self.assertNotEqual(blocked_mig.returncode, 0)
                self.assertIn("un-flushed quarantine clearance transition", blocked_mig.stderr)
                self.assertTrue((ap_fourth / "target/p4-validation/quarantine" / bdf).is_file())
                # Original retry succeeds without acknowledging B or C.
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", ap_head_1]).returncode,
                    0,
                )
                # Now migration of the 4th record succeeds, queues ap_4.log, and all 3 remaining records clear cleanly.
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine", str(ap_fourth)]).returncode,
                    0,
                )
                ap4_log_resolved = str((ap_fourth / "target/p4-acceptance/guest/log/ap_4.log").resolve())
                self.assertFalse((ap_fourth / "target/p4-validation/quarantine" / bdf).exists())
                pending_after_4 = list((host_state / "quarantine").glob(f"{bdf}.pending.*"))
                self.assertEqual(len(pending_after_4), 3)
                self.assertTrue(any(f"P4_LOG={ap4_log_resolved}" in p.read_text() for p in pending_after_4))
                for _ in range(3):
                    rem_log = next(
                        ln.split("=", 1)[1]
                        for ln in qfile.read_text().splitlines()
                        if ln.startswith("P4_HEAD_LOG=") or ln.startswith("P4_LOG=")
                    )
                    self.assertEqual(
                        run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", rem_log]).returncode,
                        0,
                    )
                self.assertFalse(qfile.exists())
                self.assertEqual(list((host_state / "quarantine").glob(f"{bdf}.pending*")), [])

                # Failing to retire a duplicate pending copy stops clearance instead of unlinking qfile, and post-journal-unlink sync failure aborts.
                stop_dup_log = str((guest / "log" / "stop-dup.log").resolve())
                Path(stop_dup_log).write_text("sd\n")
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_sd "$6" "sd"\n'
                        'demote_primary_to_pending "$host_state/quarantine/$5" "$5" > /dev/null',
                        bdf,
                        stop_dup_log,
                    ).returncode,
                    0,
                )
                fail_dup_mv = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        f'mv() {{ if [[ $# -ge 2 && "$(basename -- "${{@: -2:1}}")" == {bdf}.pending.* && "$(basename -- "${{@: -1}}")" == *.clearing ]]; then return 1; fi; command mv "$@"; }}\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        stop_dup_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_dup_mv.returncode, 0)
                self.assertIn("cannot retire duplicate pending quarantine marker", fail_dup_mv.stderr)
                self.assertTrue(qfile.is_file())
                # Also verify failure on the post-journal-unlink sync (2nd */quarantine sync) aborts rather than printing success.
                fail_post_journal_sync = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync_count=0\n'
                        'sync() { if [[ "${@: -1}" == */quarantine ]]; then sync_count=$((sync_count + 1)); if [[ "$sync_count" -eq 2 ]]; then return 1; fi; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        stop_dup_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_post_journal_sync.returncode, 0)
                self.assertIn("failed to flush quarantine directory after removing transition journal", fail_post_journal_sync.stderr)
                self.assertNotIn("Cleared quarantine for", fail_post_journal_sync.stdout)
                self.assertFalse(qfile.exists())
                self.assertEqual(list((host_state / "quarantine").glob(f"{bdf}.pending*")), [])
                # Transition journal must be replaced by committed marker before unlink so check blocks and same-log retry finishes cleanly.
                trans_file = host_state / "quarantine" / f".{bdf}.ack-transition"
                comm_file = host_state / "quarantine" / f".{bdf}.ack-committed"
                self.assertFalse(trans_file.exists())
                self.assertTrue(comm_file.is_file())
                self.assertIn("P4_ACK_COMMITTED=1", comm_file.read_text())
                self.assertNotEqual(run_q('check_device_quarantine "$5"', bdf, stop_dup_log).returncode, 0)
                wrong_committed_ack = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(guest / "log/other.log")])
                self.assertNotEqual(wrong_committed_ack.returncode, 0)
                self.assertIn("expects --ack-log matching", wrong_committed_ack.stderr)
                finish_committed_ack = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", stop_dup_log])
                self.assertEqual(finish_committed_ack.returncode, 0, finish_committed_ack.stderr)
                self.assertIn("Cleared quarantine for", finish_committed_ack.stdout)
                self.assertFalse(trans_file.exists())
                self.assertFalse(comm_file.exists())

                # Post-journal-unlink sync failure in 2->1 promotion must let retry of log A finish without acknowledging log B.
                comm_a_log = str((guest / "log" / "comm-2to1-a.log").resolve())
                comm_b_log = str((guest / "log" / "comm-2to1-b.log").resolve())
                Path(comm_a_log).write_text("ca\n")
                Path(comm_b_log).write_text("cb\n")
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_ca "$6" "ca"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.2222333344445555" unresolved_teardown "$5" cuda-rust "$gen_id" tok_cb "$7" "cb"',
                        bdf,
                        comm_a_log,
                        comm_b_log,
                    ).returncode,
                    0,
                )
                fail_2to1_post = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync_count=0\n'
                        'sync() { if [[ "${@: -1}" == */quarantine ]]; then sync_count=$((sync_count + 1)); if [[ "$sync_count" -eq 2 ]]; then return 1; fi; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        comm_a_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_2to1_post.returncode, 0)
                self.assertFalse(trans_file.exists())
                self.assertTrue(comm_file.is_file())
                self.assertIn(f"P4_LOG={comm_b_log}", qfile.read_text())
                # Attempting B before finishing A's committed completion must fail without clearing B.
                early_b = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", comm_b_log])
                self.assertNotEqual(early_b.returncode, 0)
                self.assertTrue(qfile.is_file())
                retry_a_2to1 = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", comm_a_log])
                self.assertEqual(retry_a_2to1.returncode, 0, retry_a_2to1.stderr)
                self.assertFalse(comm_file.exists())
                assert_next_ack_command(retry_a_2to1.stdout, comm_b_log)
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", comm_b_log]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # Post-unlink directory flush failure followed by mktemp/mv recreation failure must keep ack-committed intact (1->0 and 2->1),
                # and mktemp failure before removing transition_file must keep ack-transition intact.
                pre_comm_log = str((guest / "log" / "pre-comm-fail.log").resolve())
                Path(pre_comm_log).write_text("pc\n")
                self.assertEqual(
                    run_q('write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_pc "$6" "pc"', bdf, pre_comm_log).returncode,
                    0,
                )
                fail_pre_comm_mktemp = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'mktemp() { if [[ "$1" == */.ack-comm.* ]]; then return 1; fi; command mktemp "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        pre_comm_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_pre_comm_mktemp.returncode, 0)
                self.assertIn("failed to persist committed acknowledgement marker", fail_pre_comm_mktemp.stderr)
                self.assertTrue(trans_file.is_file())
                self.assertFalse(comm_file.exists())
                self.assertNotEqual(run_q('check_device_quarantine "$5"', bdf, pre_comm_log).returncode, 0)

                # Now simulate flush failure (sync_count == 2) followed by mktemp and mv failures during 1->0 completion.
                fail_flush_and_recreate_1to0 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync_count=0; after_flush=0\n'
                        'sync() { if [[ "${@: -1}" == */quarantine ]]; then sync_count=$((sync_count + 1)); if [[ "$sync_count" -eq 2 ]]; then after_flush=1; return 1; fi; fi; command sync "$@"; }\n'
                        'mktemp() { if [[ "$after_flush" -eq 1 ]]; then return 1; fi; command mktemp "$@"; }\n'
                        'mv() { if [[ "$after_flush" -eq 1 ]]; then return 1; fi; command mv "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        pre_comm_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_flush_and_recreate_1to0.returncode, 0)
                self.assertIn("failed to flush quarantine directory after removing transition journal", fail_flush_and_recreate_1to0.stderr)
                self.assertFalse(trans_file.exists())
                self.assertTrue(comm_file.is_file())
                self.assertIn("P4_ACK_COMMITTED=1", comm_file.read_text())
                self.assertNotEqual(run_q('check_device_quarantine "$5"', bdf, pre_comm_log).returncode, 0)
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", pre_comm_log]).returncode,
                    0,
                )
                self.assertFalse(comm_file.exists())
                self.assertEqual(run_q('check_device_quarantine "$5"', bdf, pre_comm_log).returncode, 0)

                # Same flush failure (sync_count == 2) + mktemp/mv failure during 2->1 must protect promoted B and allow retrying A.
                rec_a_log = str((guest / "log" / "rec-2to1-a.log").resolve())
                rec_b_log = str((guest / "log" / "rec-2to1-b.log").resolve())
                Path(rec_a_log).write_text("ra\n")
                Path(rec_b_log).write_text("rb\n")
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_ra "$6" "ra"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.4444555566667777" unresolved_teardown "$5" cuda-rust "$gen_id" tok_rb "$7" "rb"',
                        bdf,
                        rec_a_log,
                        rec_b_log,
                    ).returncode,
                    0,
                )
                fail_flush_and_recreate_2to1 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync_count=0; after_flush=0\n'
                        'sync() { if [[ "${@: -1}" == */quarantine ]]; then sync_count=$((sync_count + 1)); if [[ "$sync_count" -eq 2 ]]; then after_flush=1; return 1; fi; fi; command sync "$@"; }\n'
                        'mktemp() { if [[ "$after_flush" -eq 1 ]]; then return 1; fi; command mktemp "$@"; }\n'
                        'mv() { if [[ "$after_flush" -eq 1 ]]; then return 1; fi; command mv "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        rec_a_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_flush_and_recreate_2to1.returncode, 0)
                self.assertIn("failed to flush quarantine directory after removing transition journal", fail_flush_and_recreate_2to1.stderr)
                self.assertFalse(trans_file.exists())
                self.assertTrue(comm_file.is_file())
                self.assertNotEqual(run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", rec_b_log]).returncode, 0)
                self.assertTrue(qfile.is_file())
                retry_rec_a = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", rec_a_log])
                self.assertEqual(retry_rec_a.returncode, 0, retry_rec_a.stderr)
                assert_next_ack_command(retry_rec_a.stdout, rec_b_log)
                self.assertFalse(comm_file.exists())
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", rec_b_log]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # Lone pending record must write ack-transition BEFORE renaming to .clearing.
                lone_log = str((guest / "log" / "lone-pending.log").resolve())
                Path(lone_log).write_text("lone\n")
                lone_pending = host_state / "quarantine" / f"{bdf}.pending.9999aaaabbbbcccc"
                self.assertEqual(
                    run_q(
                        'write_quarantine_file "$host_state/quarantine/$5.pending.9999aaaabbbbcccc" unresolved_teardown "$5" cuda-rust "$gen_id" tok_lp "$6" "lp"',
                        bdf,
                        lone_log,
                    ).returncode,
                    0,
                )
                fail_journal_lone = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'write_ack_transition_file() { return 1; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        lone_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_journal_lone.returncode, 0)
                self.assertTrue(lone_pending.is_file())
                self.assertEqual(list((host_state / "quarantine").glob(f"{bdf}.pending.*.clearing")), [])
                self.assertNotEqual(run_q('check_device_quarantine "$5"', bdf, lone_log).returncode, 0)
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", lone_log]).returncode,
                    0,
                )
                self.assertFalse(lone_pending.exists())

                # Reject newline-containing migration source paths without touching sibling quarantine/ markers.
                nl_co = root / "nl_co"
                (nl_co / "target/p4-validation/quarantine").mkdir(parents=True)
                (nl_co / "target/p4-validation/quarantine\ncopy").mkdir(parents=True)
                (nl_co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                (nl_co / "target/p4-acceptance/guest/log/nl.log").write_text("nl\n")
                (nl_co / "target/p4-validation/quarantine" / bdf).write_text("P4_STATUS=unresolved_teardown\nP4_LOG=nl.log\n")
                nl_mig = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--migrate-legacy-quarantine", str(nl_co / "target/p4-validation/quarantine\ncopy")],
                )
                self.assertNotEqual(nl_mig.returncode, 0)
                self.assertIn("must not contain a newline", nl_mig.stderr)
                self.assertTrue((nl_co / "target/p4-validation/quarantine" / bdf).is_file())
                self.assertFalse(qfile.exists())

                # Failed rm on .legacy-retire.* journal must fail both retire_legacy_marker and reconcile_legacy_retire_journals.
                fail_rj_co = root / "fail_rj_co"
                (fail_rj_co / "target/p4-validation/quarantine").mkdir(parents=True)
                (fail_rj_co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                fail_rj_log = fail_rj_co / "target/p4-acceptance/guest/log/failrj.log"
                fail_rj_log.write_text("frj\n")
                (fail_rj_co / "target/p4-validation/quarantine" / bdf).write_text(
                    "P4_STATUS=unresolved_teardown\nP4_LOG=failrj.log\n"
                )
                fail_rm_retire = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'rm() { if [[ "$*" == *.legacy-retire.* ]]; then return 1; fi; command rm "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--migrate-legacy-quarantine",
                        str(fail_rj_co),
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_rm_retire.returncode, 0)
                self.assertIn("cannot remove legacy retirement journal", fail_rm_retire.stderr)
                fail_rm_reconcile = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'rm() { if [[ "$*" == *.legacy-retire.* ]]; then return 1; fi; command rm "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--migrate-legacy-quarantine",
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_rm_reconcile.returncode, 0)
                self.assertIn("cannot remove legacy retirement journal", fail_rm_reconcile.stderr)
                self.assertEqual(run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine"]).returncode, 0)
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(fail_rj_log.resolve())]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # 1) check_device_quarantine must print .ack-committed log BEFORE promoted record (2->1 and 3->2 queue gate),
                # and --quarantine-status must reflect committed_pending_flush vs committed vs none.
                rcpt_file = host_state / "quarantine" / f".{bdf}.ack-receipt"
                ord_a = str((guest / "log" / "ord-a.log").resolve())
                ord_b = str((guest / "log" / "ord-b.log").resolve())
                ord_c = str((guest / "log" / "ord-c.log").resolve())
                for lp, txt in ((ord_a, "oa\n"), (ord_b, "ob\n"), (ord_c, "oc\n")):
                    Path(lp).write_text(txt)
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_oa "$6" "oa"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.5555666677778888" unresolved_teardown "$5" cuda-rust "$gen_id" tok_ob "$7" "ob"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.6666777788889999" unresolved_teardown "$5" cuda-rust "$gen_id" tok_oc "$8" "oc"',
                        bdf,
                        ord_a,
                        ord_b,
                        ord_c,
                    ).returncode,
                    0,
                )
                # 3->2 transition journal flush failure leaves .ack-committed for ord_a while qfile is queue-gate for ord_b.
                fail_ord_3to2 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync_count=0\n'
                        'sync() { if [[ "${@: -1}" == */quarantine ]]; then sync_count=$((sync_count + 1)); if [[ "$sync_count" -eq 2 ]]; then return 1; fi; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        ord_a,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_ord_3to2.returncode, 0)
                chk_3to2 = run_q('check_device_quarantine "$5"', bdf, ord_a)
                self.assertNotEqual(chk_3to2.returncode, 0)
                self.assertIn(f"--clear-quarantine {bdf} --ack-log {bash_printf_q(ord_a)}", chk_3to2.stderr)
                self.assertNotIn(f"--ack-log {bash_printf_q(ord_b)}", chk_3to2.stderr)
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", ord_a]).returncode,
                    0,
                )
                # Now 2->1 receipt publication flush failure (sync_count == 3, BEFORE removing .ack-committed):
                # .ack-committed remains intact as authoritative blocking + identity record,
                # both check_device_quarantine and --quarantine-status stay blocked (committed_pending_flush),
                # ord_c is rejected, and retry ord_b finishes cleanly.
                fail_post_comm_2to1 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync_count=0\n'
                        'sync() { if [[ "${@: -1}" == */quarantine ]]; then sync_count=$((sync_count + 1)); if [[ "$sync_count" -eq 3 ]]; then return 1; fi; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        ord_b,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_post_comm_2to1.returncode, 0)
                self.assertIn("failed to finalize completion receipt", fail_post_comm_2to1.stderr)
                self.assertTrue(comm_file.is_file())
                self.assertTrue(rcpt_file.is_file())
                st_2to1 = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_2to1.returncode, 0)
                self.assertIn("P4_QUARANTINE_STATE=committed_pending_flush", st_2to1.stdout)
                chk_2to1 = run_q('check_device_quarantine "$5"', bdf, ord_b)
                self.assertNotEqual(chk_2to1.returncode, 0)
                self.assertIn(f"--clear-quarantine {bdf} --ack-log {bash_printf_q(ord_b)}", chk_2to1.stderr)
                self.assertNotIn(f"--ack-log {bash_printf_q(ord_c)}", chk_2to1.stderr)
                self.assertNotEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", ord_c]).returncode,
                    0,
                )
                retry_ord_b = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", ord_b])
                self.assertEqual(retry_ord_b.returncode, 0, retry_ord_b.stderr)
                assert_next_ack_command(retry_ord_b.stdout, ord_c)
                # Now 1->0 post-.ack-committed unlink flush failure (sync_count == 4):
                # best-effort restoration keeps .ack-committed intact, attachment & status stay blocked, and retry ord_c succeeds.
                fail_post_comm_1to0 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync_count=0\n'
                        'sync() { if [[ "${@: -1}" == */quarantine ]]; then sync_count=$((sync_count + 1)); if [[ "$sync_count" -eq 4 ]]; then return 1; fi; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        ord_c,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_post_comm_1to0.returncode, 0)
                self.assertIn("failed to flush quarantine directory after removing committed acknowledgement marker", fail_post_comm_1to0.stderr)
                self.assertTrue(comm_file.is_file())
                st_1to0_blocked = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_1to0_blocked.returncode, 0)
                self.assertIn("P4_QUARANTINE_STATE=committed_pending_flush", st_1to0_blocked.stdout)
                chk_1to0_blocked = run_q('check_device_quarantine "$5"', bdf, ord_c)
                self.assertNotEqual(chk_1to0_blocked.returncode, 0)
                self.assertIn(f"--clear-quarantine {bdf} --ack-log {bash_printf_q(ord_c)}", chk_1to0_blocked.stderr)
                retry_ord_c = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", ord_c])
                self.assertEqual(retry_ord_c.returncode, 0, retry_ord_c.stderr)
                self.assertIn(f"Cleared quarantine for {bdf}", retry_ord_c.stdout)
                self.assertIn("P4_ACK_STATUS=committed", rcpt_file.read_text())
                self.assertIn("P4_ACK_DIR_SYNCED=1", rcpt_file.read_text())
                self.assertEqual(run_q('check_device_quarantine "$5"', bdf, ord_c).returncode, 0)
                st_done = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_done.returncode, 0)
                self.assertIn("P4_QUARANTINE_STATE=committed", st_done.stdout)
                self.assertIn(f"P4_ACK_LOG={ord_c}", st_done.stdout)

                # If both post-unlink sync (sync_count == 4) and marker restoration fail after committed/1 receipt
                # is already durable, clearance must warn explicitly without disagreeing with admission/status.
                dbl_fail_log = str((guest / "log" / "dbl-fail-comm.log").resolve())
                Path(dbl_fail_log).write_text("df\n")
                self.assertEqual(
                    run_q('write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_df "$6" "df"', bdf, dbl_fail_log).returncode,
                    0,
                )
                fail_comm_and_restore = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync_count=0; after_flush=0\n'
                        'sync() { if [[ "${@: -1}" == */quarantine ]]; then sync_count=$((sync_count + 1)); if [[ "$sync_count" -eq 4 ]]; then after_flush=1; return 1; fi; fi; command sync "$@"; }\n'
                        'mktemp() { if [[ "$after_flush" -eq 1 ]]; then return 1; fi; command mktemp "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        dbl_fail_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(fail_comm_and_restore.returncode, 0, fail_comm_and_restore.stderr)
                self.assertIn("directory flush and marker restoration failed", fail_comm_and_restore.stderr)
                self.assertIn(f"Cleared quarantine for {bdf}", fail_comm_and_restore.stdout)
                self.assertFalse(comm_file.exists())
                self.assertEqual(run_q('check_device_quarantine "$5"', bdf, dbl_fail_log).returncode, 0)
                st_dbl = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_dbl.returncode, 0)
                self.assertIn("P4_QUARANTINE_STATE=committed", st_dbl.stdout)
                rcpt_file.unlink(missing_ok=True)

                # If post-unlink sync fails and restoration publishes .ack-committed via mv -f but its
                # own sync -f "$committed_file" fails, clearance must still fail and require retry.
                restore_sync_log = str((guest / "log" / "restore-sync-comm.log").resolve())
                Path(restore_sync_log).write_text("rs\n")
                self.assertEqual(
                    run_q('write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_rs "$6" "rs"', bdf, restore_sync_log).returncode,
                    0,
                )
                fail_restore_sync = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync_count=0; after_flush=0\n'
                        'sync() { if [[ "${@: -1}" == */quarantine ]]; then sync_count=$((sync_count + 1)); if [[ "$sync_count" -eq 4 ]]; then after_flush=1; return 1; fi; elif [[ "$after_flush" -eq 1 ]] && [[ "${@: -1}" == *.ack-committed ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        restore_sync_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_restore_sync.returncode, 0)
                self.assertIn("retry the same --clear-quarantine acknowledgement", fail_restore_sync.stderr)
                self.assertTrue(comm_file.exists())
                self.assertNotEqual(run_q('check_device_quarantine "$5"', bdf, restore_sync_log).returncode, 0)
                st_rs = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_rs.returncode, 0)
                self.assertIn("P4_QUARANTINE_STATE=committed_pending_flush", st_rs.stdout)
                retry_rs = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", restore_sync_log])
                self.assertEqual(retry_rs.returncode, 0, retry_rs.stderr)
                self.assertFalse(comm_file.exists())
                rcpt_file.unlink(missing_ok=True)

                # collect_bdf_queue_files must skip primary $qfile when an equivalent .pending.* copy exists,
                # so follow-up hints after completed receipt replay report a single remaining record.
                eq_log = str((guest / "log" / "eq-dup.log").resolve())
                Path(eq_log).write_text("eq\n")
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_eq "$6" "eq"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.aaaa1111bbbb2222" unresolved_teardown "$5" cuda-rust "$gen_id" tok_eq "$6" "eq"',
                        bdf,
                        eq_log,
                    ).returncode,
                    0,
                )
                collected = run_q('collect_bdf_queue_files "$5" "$(quarantine_path "$5")"', bdf)
                self.assertEqual(collected.returncode, 0, collected.stderr)
                self.assertEqual(len(collected.stdout.splitlines()), 1)
                self.assertIn(".pending.aaaa1111bbbb2222", collected.stdout)
                for fn in list((host_state / "quarantine").glob(f"{bdf}*")):
                    fn.unlink()

                # 2) Symlink to a trailing-newline physical checkout/validation/quarantine directory must be rejected
                # without touching a sibling directory whose name lacks the trailing newline.
                nl_phys_sib = root / "nl_phys_sib"
                nl_phys_real = root / "nl_phys_sib\n"
                for d in (nl_phys_sib, nl_phys_real):
                    (d / "target/p4-validation/quarantine").mkdir(parents=True)
                    (d / "target/p4-acceptance/guest/log").mkdir(parents=True)
                    (d / "target/p4-acceptance/guest/log/nlsib.log").write_text("nl\n")
                    (d / "target/p4-validation/quarantine" / bdf).write_text("P4_STATUS=unresolved_teardown\nP4_LOG=nlsib.log\n")
                nl_sym_co = root / "nl_sym_co"
                nl_sym_co.symlink_to(nl_phys_real)
                for form in (
                    nl_sym_co,
                    nl_sym_co / "target/p4-validation",
                    nl_sym_co / "target/p4-validation/quarantine",
                ):
                    nl_res = run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine", str(form)])
                    self.assertNotEqual(nl_res.returncode, 0)
                    self.assertIn("must not contain a newline", nl_res.stderr)
                self.assertTrue((nl_phys_sib / "target/p4-validation/quarantine" / bdf).is_file())
                self.assertTrue((nl_phys_real / "target/p4-validation/quarantine" / bdf).is_file())
                self.assertFalse(qfile.exists())

                # 3) Mixed legacy retirement recovery: when one journal finishes (migrated > 0) and another still
                # has its source marker, --migrate-legacy-quarantine must still report the remaining source and fail.
                mix_done_co = root / "mix_done_co"
                mix_rem_co = root / "mix_rem_co"
                for d, lname in ((mix_done_co, "mixd.log"), (mix_rem_co, "mixr.log")):
                    (d / "target/p4-validation/quarantine").mkdir(parents=True)
                    (d / "target/p4-acceptance/guest/log").mkdir(parents=True)
                    (d / "target/p4-acceptance/guest/log" / lname).write_text("mix\n")
                    (d / "target/p4-validation/quarantine" / bdf).write_text(f"P4_STATUS=unresolved_teardown\nP4_LOG={lname}\n")
                # Interrupt retirement on mix_done_co after source unlink (sync -f $qdir fails), then also create
                # an un-unlinked journal + source marker for mix_rem_co.
                mix_done_fail = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() { if [[ "${@: -1}" == */mix_done_co/target/p4-validation/quarantine ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--migrate-legacy-quarantine",
                        str(mix_done_co),
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(mix_done_fail.returncode, 0)
                mix_rem_fail = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'rm() { if [[ "$*" == */mix_rem_co/target/p4-validation/quarantine/* ]]; then return 1; fi; command rm "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--migrate-legacy-quarantine",
                        str(mix_rem_co),
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(mix_rem_fail.returncode, 0)
                self.assertIn("cannot remove legacy quarantine marker", mix_rem_fail.stderr)
                self.assertTrue((mix_rem_co / "target/p4-validation/quarantine" / bdf).is_file())
                # Also test direct leftover journal with intact source marker alongside finished mix_done_co journal.
                mix_rem_qdir = str((mix_rem_co / "target/p4-validation/quarantine").resolve())
                mix_rem_marker = str((mix_rem_co / "target/p4-validation/quarantine" / bdf).resolve())
                self.assertEqual(
                    run_q(
                        'dir_hash=$(printf "%s" "$6" | sha256sum | cut -d " " -f1)\n'
                        'printf "P4_LEGACY_BDF=%s\\nP4_LEGACY_SOURCE=%s\\nP4_LEGACY_DIR=%s\\nP4_LEGACY_MARKER=%s\\n" "$5" "$7" "$6" "$8" > "$host_state/quarantine/.$5.legacy-retire.${dir_hash:0:16}"',
                        bdf,
                        mix_rem_qdir,
                        str(mix_rem_co.resolve()),
                        mix_rem_marker,
                    ).returncode,
                    0,
                )
                mix_recovery = run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine"])
                self.assertNotEqual(mix_recovery.returncode, 0)
                self.assertIn("Completed interrupted legacy quarantine retirement", mix_recovery.stdout)
                self.assertIn(f"--migrate-legacy-quarantine {bash_printf_q(str(mix_rem_co.resolve()))}", mix_recovery.stderr)
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine", str(mix_rem_co)]).returncode,
                    0,
                )
                # Clear both migrated mix records cleanly.
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str((mix_done_co / "target/p4-acceptance/guest/log/mixd.log").resolve())]).returncode,
                    0,
                )
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str((mix_rem_co / "target/p4-acceptance/guest/log/mixr.log").resolve())]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # 4) Unfinished transition journal (2->1 interrupted before .ack-committed) must refuse successor log
                # without overwriting the original clearance journal, and final .ack-receipt destination flush failure
                # must stay retryable on both 2->1 (reporting current target) and 1->0.
                trans_a = str((guest / "log" / "trans-a.log").resolve())
                trans_b = str((guest / "log" / "trans-b.log").resolve())
                trans_c = str((guest / "log" / "trans-c.log").resolve())
                for lp, txt in ((trans_a, "ta\n"), (trans_b, "tb\n"), (trans_c, "tc\n")):
                    Path(lp).write_text(txt)
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_ta "$6" "ta"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.1111aaaa2222bbbb" unresolved_teardown "$5" cuda-rust "$gen_id" tok_tb "$7" "tb"',
                        bdf,
                        trans_a,
                        trans_b,
                    ).returncode,
                    0,
                )
                fail_qsync_2to1 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() { if [[ "${@: -1}" == */quarantine/0000:* ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        trans_a,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_qsync_2to1.returncode, 0)
                self.assertIn("failed to flush promoted quarantine marker", fail_qsync_2to1.stderr)
                self.assertIn(f"P4_LOG={trans_b}", qfile.read_text())
                self.assertTrue(trans_file.is_file())
                self.assertFalse(comm_file.exists())
                refuse_b = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", trans_b])
                self.assertNotEqual(refuse_b.returncode, 0)
                self.assertIn(f"expects --ack-log matching {trans_a}", refuse_b.stderr)
                self.assertTrue(trans_file.is_file())
                self.assertIn(f"P4_ACK_LOG={trans_a}", trans_file.read_text())
                # Now finish trans_a, injecting persistent failures on the final sync -f "$dest" of .ack-receipt (committed/1).
                fail_rcpt_flush_2to1 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() { if [[ "${@: -1}" == *.ack-receipt ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        trans_a,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_rcpt_flush_2to1.returncode, 0)
                self.assertIn("failed to finalize completion receipt", fail_rcpt_flush_2to1.stderr)
                self.assertTrue(comm_file.is_file())
                self.assertIn(f"P4_ACK_LOG={trans_a}", comm_file.read_text())
                # Add a new queued legacy record trans_c so trans_b is demoted behind queue-gate (changing current target/count),
                # then retry trans_a: it must finish the flush without clearing trans_b/trans_c and report the current recovery command.
                extra_co = root / "extra_co"
                (extra_co / "target/p4-validation/quarantine").mkdir(parents=True)
                (extra_co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                extra_log = extra_co / "target/p4-acceptance/guest/log/trans-c.log"
                extra_log.write_text("tc\n")
                (extra_co / "target/p4-validation/quarantine" / bdf).write_text("P4_STATUS=unresolved_teardown\nP4_LOG=trans-c.log\n")
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine", str(extra_co)]).returncode,
                    0,
                )
                retry_rcpt_a = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", trans_a])
                self.assertEqual(retry_rcpt_a.returncode, 0, retry_rcpt_a.stderr)
                self.assertNotIn("promoted remaining pending record (1 remaining", retry_rcpt_a.stdout)
                extra_log_res = str(extra_log.resolve())
                if f"--ack-log {bash_printf_q(trans_b)}" in retry_rcpt_a.stdout:
                    head_log, tail_log = trans_b, extra_log_res
                else:
                    head_log, tail_log = extra_log_res, trans_b
                assert_next_ack_command(retry_rcpt_a.stdout, head_log)
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", head_log]).returncode,
                    0,
                )
                # On 1->0 final .ack-receipt flush failure, .ack-committed remains on disk and blocks until retry succeeds.
                fail_rcpt_flush_1to0 = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() { if [[ "${@: -1}" == *.ack-receipt ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        tail_log,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_rcpt_flush_1to0.returncode, 0)
                self.assertIn("failed to finalize completion receipt", fail_rcpt_flush_1to0.stderr)
                self.assertTrue(comm_file.is_file())
                self.assertIn(f"P4_ACK_LOG={tail_log}", comm_file.read_text())
                st_pending_1to0 = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_pending_1to0.returncode, 0, st_pending_1to0.stderr)
                self.assertIn("P4_QUARANTINE_STATE=committed_pending_flush", st_pending_1to0.stdout)
                guard_pending_1to0 = run_q('check_device_quarantine "$5"', bdf)
                self.assertNotEqual(guard_pending_1to0.returncode, 0)
                self.assertIn("un-flushed quarantine clearance transition", guard_pending_1to0.stderr)
                retry_rcpt_tail = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", tail_log],
                )
                self.assertEqual(retry_rcpt_tail.returncode, 0, retry_rcpt_tail.stderr)
                self.assertIn(f"Cleared quarantine for {bdf}", retry_rcpt_tail.stdout)
                self.assertFalse(qfile.exists())

                # 5) Bootstrap must reject newline-ending checkout root for --quarantine-status and no-arg --migrate-legacy-quarantine
                # without falling back to a sibling checkout lacking the newline.
                boot_sib = root / "boot_sib"
                boot_nl = root / "boot_sib\n"
                for d in (boot_sib, boot_nl):
                    (d / "tests/p4").mkdir(parents=True)
                    (d / "target/p4-validation/quarantine").mkdir(parents=True)
                    (d / "target/p4-acceptance/guest/log").mkdir(parents=True)
                shutil.copy2(checkout_c / "tests/p4/run_matched_guest.sh", boot_nl / "tests/p4/run_matched_guest.sh")
                (boot_sib / "target/p4-acceptance/guest/log/bsib.log").write_text("bs\n")
                (boot_sib / "target/p4-validation/quarantine" / bdf).write_text("P4_STATUS=unresolved_teardown\nP4_LOG=bsib.log\n")
                for args in (["--quarantine-status", bdf], ["--migrate-legacy-quarantine"]):
                    boot_res = subprocess.run(
                        ["bash", str(boot_nl / "tests/p4/run_matched_guest.sh"), *args],
                        env={**clean_env, "P4_HOST_STATE_DIR": str(host_state)},
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(boot_res.returncode, 0)
                    self.assertIn("must not contain a newline", boot_res.stderr)
                self.assertTrue((boot_sib / "target/p4-validation/quarantine" / bdf).is_file())

                # 6) Two unresolved log directory aliases pointing to newline-containing dirs must not compare equal,
                # and trailing-x directory names (e.g. labx) must be preserved by canonical_log_path.
                labx_co = root / "labx_co"
                (labx_co / "target/p4-validation/quarantine").mkdir(parents=True)
                (labx_co / "target/p4-acceptance/guest/log/labx").mkdir(parents=True)
                labx_log = labx_co / "target/p4-acceptance/guest/log/labx/failed.log"
                labx_log.write_text("labx\n")
                (labx_co / "target/p4-validation/quarantine" / bdf).write_text(
                    "P4_STATUS=unresolved_teardown\nP4_LOG=target/p4-acceptance/guest/log/labx/failed.log\n"
                )
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine", str(labx_co)]).returncode,
                    0,
                )
                self.assertIn(f"P4_LOG={labx_log.resolve()}", qfile.read_text())
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(labx_log.resolve())]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                good_parent_a = root / "good_par_a"
                nl_parent_a = root / "nl_par_a\ndir"
                nl_parent_b = root / "nl_par_b\ndir"
                good_parent_a.mkdir()
                nl_parent_a.mkdir()
                nl_parent_b.mkdir()
                alias_dir_a = root / "alias_dir_a"
                alias_dir_b = root / "alias_dir_b"
                alias_dir_a.symlink_to(nl_parent_a)
                alias_dir_b.symlink_to(nl_parent_b)
                (good_parent_a / "a.log").write_text("a\n")
                (nl_parent_a / "a.log").write_text("a\n")
                (nl_parent_b / "b.log").write_text("b\n")
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_nl "$6" "nl"',
                        bdf,
                        str(alias_dir_a / "a.log"),
                    ).returncode,
                    0,
                )
                bad_alias_ack = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", str(alias_dir_b / "b.log")],
                )
                self.assertNotEqual(bad_alias_ack.returncode, 0)
                self.assertTrue(qfile.is_file())
                alias_dir_a.unlink()
                alias_dir_a.symlink_to(good_parent_a)
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c,
                        host_state,
                        ["--clear-quarantine", bdf, "--ack-log", str(alias_dir_a / "a.log")],
                    ).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # 7) Exporting CDPATH must not break relative invocation or phys_dir_path resolution.
                cdpath_decoy = root / "cdpath_decoy"
                (cdpath_decoy / "tests/p4").mkdir(parents=True)
                shutil.copy2(checkout_c / "tests/p4/run_matched_guest.sh", cdpath_decoy / "tests/p4/run_matched_guest.sh")
                decoy_sib = cdpath_decoy / "checkout_sib"
                (decoy_sib / "target/p4-validation/quarantine").mkdir(parents=True)
                (decoy_sib / "target/p4-acceptance/guest/log").mkdir(parents=True)
                (decoy_sib / "target/p4-acceptance/guest/log/decoy-cdpath.log").write_text("decoy\n")
                (decoy_sib / "target/p4-validation/quarantine" / bdf).write_text(
                    "P4_STATUS=unresolved_teardown\nP4_LOG=decoy-cdpath.log\n"
                )
                rel_sib = checkout_c / "checkout_sib"
                (rel_sib / "target/p4-validation/quarantine").mkdir(parents=True)
                (rel_sib / "target/p4-acceptance/guest/log").mkdir(parents=True)
                rel_sib_log = rel_sib / "target/p4-acceptance/guest/log/rel-cdpath.log"
                rel_sib_log.write_text("rel\n")
                (rel_sib / "target/p4-validation/quarantine" / bdf).write_text(
                    "P4_STATUS=unresolved_teardown\nP4_LOG=rel-cdpath.log\n"
                )
                cdpath_env = {**clean_env, "CDPATH": f"{cdpath_decoy}{os.pathsep}.", "P4_HOST_STATE_DIR": str(host_state)}
                cdpath_rel_status = subprocess.run(
                    ["bash", "tests/p4/run_matched_guest.sh", "--quarantine-status", bdf],
                    cwd=str(checkout_c),
                    env=cdpath_env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(cdpath_rel_status.returncode, 0, cdpath_rel_status.stderr)
                self.assertIn("P4_QUARANTINE_STATE=committed", cdpath_rel_status.stdout)
                cdpath_rel_mig = subprocess.run(
                    ["bash", "tests/p4/run_matched_guest.sh", "--migrate-legacy-quarantine", "checkout_sib"],
                    cwd=str(checkout_c),
                    env=cdpath_env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(cdpath_rel_mig.returncode, 0, cdpath_rel_mig.stderr)
                self.assertIn(f"P4_LOG={rel_sib_log.resolve()}", qfile.read_text())
                self.assertNotIn("decoy-cdpath.log", qfile.read_text())
                self.assertTrue((decoy_sib / "target/p4-validation/quarantine" / bdf).is_file())
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(rel_sib_log.resolve())]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # 8) A completed legacy basename receipt (failed.log) must not shadow an active or queued record
                # with a full path sharing that basename (/new/guest/log/failed.log), and an unfinished transition
                # journal must take precedence over replaying an older completed receipt.
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_old1 "failed.log" "old1"',
                        bdf,
                    ).returncode,
                    0,
                )
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", "failed.log"]).returncode,
                    0,
                )
                self.assertIn("P4_ACK_LOG=failed.log", rcpt_file.read_text())
                self.assertIn("P4_ACK_BASENAME_OK=1", rcpt_file.read_text())
                new_same_base_log = str((root / "new_guest" / "log" / "failed.log").resolve())
                Path(new_same_base_log).parent.mkdir(parents=True, exist_ok=True)
                Path(new_same_base_log).write_text("new failed log\n")
                # 8a) Single active record with matching basename: full-path --ack-log must clear active record.
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_sb "$6" "sb"',
                        bdf,
                        new_same_base_log,
                    ).returncode,
                    0,
                )
                clear_new_single = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", new_same_base_log],
                )
                self.assertEqual(clear_new_single.returncode, 0, clear_new_single.stderr)
                self.assertIn(f"acknowledged {new_same_base_log}", clear_new_single.stdout)
                self.assertFalse(qfile.exists())

                # Reset receipt to legacy basename failed.log for queued test 8b + transition precedence test 8c.
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_old2 "failed.log" "old2"',
                        bdf,
                    ).returncode,
                    0,
                )
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", "failed.log"]).returncode,
                    0,
                )
                # 8b) Queued behind queue-gate where first pending filename is /new/guest/log/failed.log
                # and the queue-gate explicitly records other-q.log (.pending.2222bbbb3333cccc) as head.
                other_q_log = str((guest / "log" / "other-q.log").resolve())
                Path(other_q_log).write_text("oq\n")
                self.assertEqual(
                    run_q(
                        'write_quarantine_file "$host_state/quarantine/$5.pending.1111aaaa2222bbbb" unresolved_teardown "$5" cuda-rust "$gen_id" tok_q2 "$6" "q2"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.2222bbbb3333cccc" unresolved_teardown "$5" cuda-rust "$gen_id" tok_q1 "$7" "q1"\n'
                        'write_queue_gate_file "$host_state/quarantine/$5" "$5" "$host_state/quarantine/$5.pending.2222bbbb3333cccc" 2',
                        bdf,
                        new_same_base_log,
                        other_q_log,
                    ).returncode,
                    0,
                )
                st_qg = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_qg.returncode, 0, st_qg.stderr)
                head_log_qg = [ln.split("=", 1)[1] for ln in st_qg.stdout.splitlines() if ln.startswith("P4_HEAD_LOG=")][0]
                self.assertEqual(head_log_qg, other_q_log)
                second_log_qg = new_same_base_log
                # Out-of-order full path must NOT falsely replay legacy basename failed.log receipt.
                ooo_res = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", new_same_base_log]
                )
                self.assertNotEqual(ooo_res.returncode, 0)
                self.assertIn("does not match recorded P4_LOG", ooo_res.stderr)
                # 8c) Interrupt transition of head_log_qg before receipt update; retrying older completed receipt (failed.log)
                # must abort expecting head_log_qg, then retrying head_log_qg finishes the transition cleanly.
                fail_mid_b = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() { if [[ "${@: -1}" == */quarantine/0000:* ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        head_log_qg,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(fail_mid_b.returncode, 0)
                stale_receipt_attempt = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", "failed.log"]
                )
                self.assertNotEqual(stale_receipt_attempt.returncode, 0)
                self.assertIn(f"expects --ack-log matching {head_log_qg}", stale_receipt_attempt.stderr)
                finish_b = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", head_log_qg]
                )
                self.assertEqual(finish_b.returncode, 0, finish_b.stderr)
                self.assertIn(f"acknowledged {head_log_qg}", finish_b.stdout)
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", second_log_qg]).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # 8d) Completed receipt replay for an unrelated log (old.log) still succeeds when active
                # queued records have an ambiguous legacy basename (failed.log + /new/guest/log/failed.log),
                # while bare --ack-log failed.log and un-disambiguated absolute logs abort, and --record-id
                # with the verified original absolute log recovers both queued holds sequentially.
                old_same_base_log = str((root / "old_guest" / "log" / "failed.log").resolve())
                Path(old_same_base_log).parent.mkdir(parents=True, exist_ok=True)
                Path(old_same_base_log).write_text("old failed log\n")
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_old3 "old.log" "old3"',
                        bdf,
                    ).returncode,
                    0,
                )
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", "old.log"]).returncode,
                    0,
                )
                self.assertEqual(
                    run_q(
                        'write_quarantine_file "$host_state/quarantine/$5.pending.1111aaaa2222bbbb" unresolved_teardown "$5" cuda-rust "$gen_id" tok_amb1 "failed.log" "amb1"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.2222bbbb3333cccc" unresolved_teardown "$5" cuda-rust "$gen_id" tok_amb2 "$6" "amb2"\n'
                        'shopt -s nullglob; pfs=("$host_state/quarantine/$5.pending."*); shopt -u nullglob\n'
                        'write_queue_gate_file "$host_state/quarantine/$5" "$5" "${pfs[0]}" "${#pfs[@]}"',
                        bdf,
                        new_same_base_log,
                    ).returncode,
                    0,
                )
                st_amb = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_amb.returncode, 0, st_amb.stderr)
                amb_head_id = [ln.split("=", 1)[1] for ln in st_amb.stdout.splitlines() if ln.startswith("P4_RECORD_ID=")][0]
                replay_old = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", "old.log"]
                )
                self.assertEqual(replay_old.returncode, 0, replay_old.stderr)
                self.assertIn("acknowledged old.log", replay_old.stdout)
                self.assertIn("next P4_LOG=failed.log", replay_old.stdout)
                amb_res = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", "failed.log"]
                )
                self.assertNotEqual(amb_res.returncode, 0)
                self.assertIn("is ambiguous across 2 queued records", amb_res.stderr)
                self.assertIn(f"--record-id {amb_head_id}", amb_res.stderr)
                amb_no_id_abs = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", old_same_base_log]
                )
                self.assertNotEqual(amb_no_id_abs.returncode, 0)
                self.assertIn("is ambiguous across 2 queued records", amb_no_id_abs.stderr)
                amb_wrong_target = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", new_same_base_log, "--record-id", amb_head_id]
                )
                self.assertNotEqual(amb_wrong_target.returncode, 0)
                self.assertIn("matches another queued quarantine record", amb_wrong_target.stderr)
                clear_amb_head = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", old_same_base_log, "--record-id", amb_head_id]
                )
                self.assertEqual(clear_amb_head.returncode, 0, clear_amb_head.stderr)
                self.assertTrue(qfile.is_file())
                self.assertIn(f"P4_LOG={new_same_base_log}", qfile.read_text())
                clear_amb_second = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", new_same_base_log]
                )
                self.assertEqual(clear_amb_second.returncode, 0, clear_amb_second.stderr)
                self.assertFalse(qfile.exists())

                # 9) --quarantine-status on bdf_a uses only its per-device lock so it succeeds while
                # ao-p4-guest.lock + ao-p4-device.<bdf_b>.lock are held, while bdf_b fails with busy;
                # owner-read-only device lock open failure names the lock file instead of reporting busy.
                bdf_b = "0000:02:00.0"
                guest_lock_path = host_state / "ao-p4-guest.lock"
                dev_b_lock_path = host_state / f"ao-p4-device.{bdf_b}.lock"
                for lp in (guest_lock_path, dev_b_lock_path):
                    fd = os.open(str(lp), os.O_CREAT | os.O_RDWR, 0o600)
                    os.close(fd)
                with open(guest_lock_path, "r+", encoding="utf-8") as gfh, open(dev_b_lock_path, "r+", encoding="utf-8") as dfh:
                    fcntl.flock(gfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(dfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    try:
                        status_a = subprocess.run(
                            ["bash", str(checkout_c / "tests/p4/run_matched_guest.sh"), "--quarantine-status", bdf],
                            env={**clean_env, "P4_HOST_STATE_DIR": str(host_state)},
                            capture_output=True,
                            text=True,
                            timeout=15,
                        )
                        self.assertEqual(status_a.returncode, 0, status_a.stderr)
                        self.assertIn("P4_QUARANTINE_STATE=committed", status_a.stdout)
                        status_b = subprocess.run(
                            ["bash", str(checkout_c / "tests/p4/run_matched_guest.sh"), "--quarantine-status", bdf_b],
                            env={**clean_env, "P4_HOST_STATE_DIR": str(host_state)},
                            capture_output=True,
                            text=True,
                            timeout=15,
                        )
                        self.assertNotEqual(status_b.returncode, 0)
                        self.assertIn(f"P4 device lock busy for {bdf_b}", status_b.stderr)
                    finally:
                        fcntl.flock(dfh.fileno(), fcntl.LOCK_UN)
                        fcntl.flock(gfh.fileno(), fcntl.LOCK_UN)
                if os.geteuid() != 0 or shutil.which("setpriv"):
                    unpriv_base = select_unpriv_tmp_base()
                    with tempfile.TemporaryDirectory(prefix="p4-ro-lock-", dir=unpriv_base) as ro_tmp:
                        ro_root = Path(ro_tmp)
                        ro_root.chmod(0o755)
                        ro_co = ro_root / "co"
                        ro_host = ro_root / "host_state"
                        (ro_co / "tests/p4").mkdir(parents=True)
                        (ro_co / "target/p4-validation/quarantine").mkdir(parents=True)
                        (ro_co / "target/p4-acceptance/guest/log").mkdir(parents=True)
                        shutil.copy2(checkout_c / "tests/p4/run_matched_guest.sh", ro_co / "tests/p4/run_matched_guest.sh")
                        (ro_co / "target/p4-acceptance/guest/log/ro.log").write_text("ro\n")
                        (ro_co / "target/p4-validation/quarantine" / bdf_b).write_text(
                            "P4_STATUS=unresolved_teardown\nP4_LOG=ro.log\n"
                        )
                        (ro_host / "quarantine").mkdir(parents=True)
                        ro_host.chmod(0o700)
                        (ro_host / "quarantine").chmod(0o700)
                        ro_lock = ro_host / f"ao-p4-device.{bdf_b}.lock"
                        ro_lock.write_text("")
                        ro_lock.chmod(0o400)
                        ro_guest_lock = ro_host / "ao-p4-guest.lock"
                        ro_guest_lock.write_text("")
                        ro_guest_lock.chmod(0o600)
                        if os.geteuid() == 0:
                            for p in ro_root.rglob("*"):
                                os.chown(p, 65534, 65534)
                            ro_prefix = ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups"]
                        else:
                            ro_prefix = []
                        ro_status_res = subprocess.run(
                            [*ro_prefix, "bash", str(ro_co / "tests/p4/run_matched_guest.sh"), "--quarantine-status", bdf_b],
                            env={**clean_env, "P4_HOST_STATE_DIR": str(ro_host)},
                            capture_output=True,
                            text=True,
                            timeout=15,
                        )
                        self.assertNotEqual(ro_status_res.returncode, 0)
                        self.assertIn(f"cannot open device lock {ro_lock}", ro_status_res.stderr)
                        ro_batch_res = subprocess.run(
                            [*ro_prefix, "bash", str(ro_co / "tests/p4/run_matched_guest.sh"), "--migrate-legacy-quarantine", str(ro_co)],
                            env={**clean_env, "P4_HOST_STATE_DIR": str(ro_host)},
                            capture_output=True,
                            text=True,
                            timeout=15,
                        )
                        self.assertNotEqual(ro_batch_res.returncode, 0)
                        self.assertIn(f"cannot open device lock {ro_lock}", ro_batch_res.stderr)

                # 10) Two distinct migrated records with the same absolute P4_LOG and different reasons:
                # if clearing A promotes B and then the final .ack-receipt flush fails, retrying A with
                # --ack-log alone must abort without clearing B, retrying with A's --record-id finishes
                # A's receipt flush while preserving B, and clearing B with B's --record-id succeeds.
                same_abs_log = str((root / "shared_same" / "guest.log").resolve())
                Path(same_abs_log).parent.mkdir(parents=True, exist_ok=True)
                Path(same_abs_log).write_text("shared same log\n")
                mig_a = root / "mig_same_a"
                mig_b = root / "mig_same_b"
                for mco, reason in ((mig_a, "reason_same_A"), (mig_b, "reason_same_B")):
                    (mco / "target/p4-validation/quarantine").mkdir(parents=True)
                    (mco / "target/p4-validation/quarantine" / bdf).write_text(
                        f"P4_STATUS=unresolved_teardown\nP4_LOG={same_abs_log}\nP4_REASON={reason}\n"
                    )
                    self.assertEqual(
                        run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine", str(mco)]).returncode,
                        0,
                    )
                st_same_1 = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_same_1.returncode, 0, st_same_1.stderr)
                id_first = [ln.split("=", 1)[1] for ln in st_same_1.stdout.splitlines() if ln.startswith("P4_RECORD_ID=")][0]
                guard_same_res = run_q('check_device_quarantine "$5"', bdf)
                self.assertNotEqual(guard_same_res.returncode, 0)
                self.assertIn(f"--record-id {id_first}", guard_same_res.stderr)
                same_no_id = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", same_abs_log]
                )
                self.assertNotEqual(same_no_id.returncode, 0)
                self.assertIn("queued quarantine records", same_no_id.stderr)
                self.assertIn(f"--record-id {id_first}", same_no_id.stderr)
                fail_same_rcpt = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() { if [[ "${@: -1}" == *.ack-receipt ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        same_abs_log,
                        "--record-id",
                        id_first,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertNotEqual(fail_same_rcpt.returncode, 0)
                self.assertIn("failed to finalize completion receipt", fail_same_rcpt.stderr)
                self.assertIn(f"--record-id {id_first}", fail_same_rcpt.stderr)
                self.assertTrue(qfile.is_file())
                st_same_pending = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_same_pending.returncode, 0, st_same_pending.stderr)
                self.assertIn("P4_QUARANTINE_STATE=committed_pending_flush", st_same_pending.stdout)
                id_second = [
                    ln.split("=", 1)[1] for ln in st_same_pending.stdout.splitlines() if ln.startswith("P4_ACK_NEXT_RECORD_ID=")
                ][0]
                self.assertNotEqual(id_first, id_second)
                path_only_retry = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", same_abs_log]
                )
                self.assertNotEqual(path_only_retry.returncode, 0)
                self.assertIn("matches both completed receipt", path_only_retry.stderr)
                self.assertIn("finish the pending receipt first", path_only_retry.stderr)
                self.assertIn(f"--record-id {id_first}", path_only_retry.stderr)
                self.assertNotIn("Clear active record:", path_only_retry.stderr)
                self.assertTrue(qfile.is_file())
                retry_first_receipt = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", same_abs_log, "--record-id", id_first]
                )
                self.assertEqual(retry_first_receipt.returncode, 0, retry_first_receipt.stderr)
                self.assertIn(f"--record-id {id_second}", retry_first_receipt.stdout)
                self.assertTrue(qfile.is_file())
                st_same_2 = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_same_2.returncode, 0, st_same_2.stderr)
                self.assertIn(f"P4_RECORD_ID={id_second}", st_same_2.stdout)
                clear_second_rec = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", same_abs_log, "--record-id", id_second]
                )
                self.assertEqual(clear_second_rec.returncode, 0, clear_second_rec.stderr)
                self.assertFalse(qfile.exists())

                # 11) Legacy basename acknowledged by absolute path (/old/log/failed.log) preserves that
                # absolute path in .ack-receipt (P4_ACK_BASENAME_OK=0) so a subsequent migrated record with
                # the same absolute path triggers conflict disambiguation instead of clearing B;
                # .clearing queue head counts in check_device_quarantine basename ambiguity; and explicit
                # --record-id is rejected when a legacy recovery file lacks P4_ACK_RECORD_ID.
                abs_base_a = str((root / "abs_legacy_a" / "failed.log").resolve())
                Path(abs_base_a).parent.mkdir(parents=True, exist_ok=True)
                Path(abs_base_a).write_text("abs legacy a\n")
                self.assertEqual(
                    run_q(
                        'write_device_quarantine "$5" unresolved_teardown cuda-rust "$gen_id" tok_abs_a "failed.log" "abs_a"',
                        bdf,
                    ).returncode,
                    0,
                )
                st_abs_a = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                id_abs_a = [ln.split("=", 1)[1] for ln in st_abs_a.stdout.splitlines() if ln.startswith("P4_RECORD_ID=")][0]
                fail_abs_a = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() { if [[ "${@: -1}" == *.ack-receipt ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        abs_base_a,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertNotEqual(fail_abs_a.returncode, 0)
                self.assertTrue(comm_file.is_file())
                self.assertIn(f"P4_ACK_LOG={abs_base_a}", comm_file.read_text())
                self.assertIn("P4_ACK_BASENAME_OK=0", comm_file.read_text())
                mig_abs_b = root / "mig_abs_b"
                (mig_abs_b / "target/p4-validation/quarantine").mkdir(parents=True)
                (mig_abs_b / "target/p4-validation/quarantine" / bdf).write_text(
                    f"P4_STATUS=unresolved_teardown\nP4_LOG={abs_base_a}\nP4_REASON=abs_b\n"
                )
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine", str(mig_abs_b)]).returncode,
                    0,
                )
                conflict_abs = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", abs_base_a]
                )
                self.assertNotEqual(conflict_abs.returncode, 0)
                self.assertIn("matches both completed receipt", conflict_abs.stderr)
                self.assertTrue(qfile.is_file())
                finish_abs_a = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", abs_base_a, "--record-id", id_abs_a]
                )
                self.assertEqual(finish_abs_a.returncode, 0, finish_abs_a.stderr)
                self.assertTrue(qfile.is_file())
                st_abs_b = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                id_abs_b = [ln.split("=", 1)[1] for ln in st_abs_b.stdout.splitlines() if ln.startswith("P4_RECORD_ID=")][0]
                self.assertIn(f"--record-id {id_abs_b}", finish_abs_a.stdout)
                self.assertNotEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", abs_base_a]).returncode,
                    0,
                )
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", abs_base_a, "--record-id", id_abs_b]
                    ).returncode,
                    0,
                )
                self.assertFalse(qfile.exists())

                # .clearing queue head counts in both check_device_quarantine and replay_completed_ack_receipt ambiguity check
                self.assertEqual(
                    run_q(
                        'write_quarantine_file "$host_state/quarantine/$5.pending.1111aaaa2222bbbb.clearing" unresolved_teardown "$5" cuda-rust "$gen_id" tok_clr1 "failed.log" "clr1"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.2222bbbb3333cccc" unresolved_teardown "$5" cuda-rust "$gen_id" tok_clr2 "$6" "clr2"\n'
                        'write_queue_gate_file "$host_state/quarantine/$5" "$5" "$host_state/quarantine/$5.pending.1111aaaa2222bbbb" 1\n'
                        'write_ack_receipt_file "$host_state/quarantine/.$5.ack-receipt" committed 1 "$7" 0 "done"',
                        bdf,
                        new_same_base_log,
                        str((root / "other_unrelated.log").resolve()),
                    ).returncode,
                    0,
                )
                clr_guard = run_q('check_device_quarantine "$5"', bdf)
                self.assertNotEqual(clr_guard.returncode, 0)
                self.assertIn("collides with another queued record", clr_guard.stderr)
                self.assertIn("--record-id", clr_guard.stderr)
                clr_replay = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str((root / "other_unrelated.log").resolve())]
                )
                self.assertEqual(clr_replay.returncode, 0, clr_replay.stderr)
                self.assertIn("collides with another queued record", clr_replay.stdout)
                self.assertIn("--ack-log <verified-absolute-log-path> --record-id", clr_replay.stdout)
                for fn in list((host_state / "quarantine").glob(f"{bdf}*")):
                    fn.unlink()
                rcpt_file.unlink(missing_ok=True)

                # Pending records without a queue gate must print the clearance hint under set -u.
                self.assertEqual(
                    run_q(
                        'write_quarantine_file "$host_state/quarantine/$5.pending.1111aaaa2222bbbb" unresolved_teardown "$5" cuda-rust "$gen_id" tok_p1 "$6" "p1"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.2222bbbb3333cccc" unresolved_teardown "$5" cuda-rust "$gen_id" tok_p2 "$6" "p2"',
                        bdf,
                        new_same_base_log,
                    ).returncode,
                    0,
                )
                st_pend_only = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_pend_only.returncode, 0, st_pend_only.stderr)
                pend_head_id = [
                    ln.split("=", 1)[1] for ln in st_pend_only.stdout.splitlines() if ln.startswith("P4_RECORD_ID=")
                ][0]
                pend_only = run_q('check_device_quarantine "$5"', bdf)
                self.assertNotEqual(pend_only.returncode, 0)
                self.assertNotIn("unbound variable", pend_only.stderr)
                self.assertIn("has queued unresolved quarantine marker", pend_only.stderr)
                self.assertIn(
                    f"  tests/p4/run_matched_guest.sh --clear-quarantine {bdf} --ack-log {bash_printf_q(new_same_base_log)} --record-id {pend_head_id}",
                    pend_only.stderr,
                )
                for fn in list((host_state / "quarantine").glob(f"{bdf}*")):
                    fn.unlink()
                rcpt_file.unlink(missing_ok=True)

                # Explicit --record-id rejected when legacy recovery file lacks P4_ACK_RECORD_ID
                (host_state / "quarantine" / f".{bdf}.ack-committed").write_text(
                    "P4_ACK_COMMITTED=1\nP4_ACK_LOG=legacy-no-id.log\nP4_ACK_BASENAME_OK=1\nP4_ACK_MSG=cleared\n"
                )
                no_id_rec = run_cli_with_stubs(
                    checkout_c,
                    host_state,
                    ["--clear-quarantine", bdf, "--ack-log", "legacy-no-id.log", "--record-id", "a" * 64],
                )
                self.assertNotEqual(no_id_rec.returncode, 0)
                self.assertIn("has no stored P4_ACK_RECORD_ID", no_id_rec.stderr)
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", "legacy-no-id.log"]
                    ).returncode,
                    0,
                )

                # 12) SIGTERM stops stubbed QEMU (and descendants) before returning and records terminated by signal TERM;
                #     also verify resume hints recompute shared/ambiguous IDs and pending-only rename failure preserves old head A.
                sig_co = root / "sig_co"
                sig_pid_file = root / "sig_qemu.pid"
                sig_pid_quoted = shlex.quote(str(sig_pid_file))
                sig_gen, _ = stage_checkout(
                    sig_co,
                    host_state,
                    "tok_sig",
                    qemu_exit=0,
                    qemu_script=(
                        "#!/bin/bash\n"
                        f"printf '%s\\n' \"$$\" > {sig_pid_quoted}\n"
                        "( trap 'sleep 0.2; exit 0' TERM; sleep 60 ) &\n"
                        "child=$!\n"
                        f"printf '%s %s\\n' \"$$\" \"$child\" > {sig_pid_quoted}.tmp && mv -f {sig_pid_quoted}.tmp {sig_pid_quoted}\n"
                        "wait\n"
                    ),
                )
                sig_proc = subprocess.Popen(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(sig_co / "tests/p4/run_matched_guest.sh"),
                        "--generation",
                        sig_gen,
                        "--pair-token",
                        "tok_sig",
                        "cuda-rust",
                        bdf,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                q_pid = None
                child_pid = None
                q_pgid = None
                try:
                    deadline = time.monotonic() + 10.0
                    while not sig_pid_file.is_file() or len(sig_pid_file.read_text().split()) < 2:
                        if time.monotonic() > deadline:
                            self.fail("stubbed qemu did not start in time")
                        time.sleep(0.05)
                    q_pid, child_pid = (int(tok) for tok in sig_pid_file.read_text().split()[:2])
                    try:
                        q_pgid = os.getpgid(q_pid)
                    except OSError:
                        q_pgid = None
                    signal_session_leader_unreaped(sig_proc, signal.SIGTERM)
                    sig_nonzero, _ = wait_session_leader_unreaped(sig_proc, timeout=10)
                    self.assertTrue(sig_nonzero)
                    live_pids = {pid for _, pid, st in session_members(sig_proc.pid) if not st.startswith("Z")}
                    for pid_check, label in ((q_pid, "stubbed qemu"), (child_pid, "qemu descendant")):
                        self.assertNotIn(pid_check, live_pids, f"{label} PID {pid_check} still live after runner return")
                    self.assertTrue(qfile.is_file())
                    q_text = qfile.read_text()
                    self.assertIn("P4_REASON=terminated by signal TERM", q_text)
                    q_log = [ln.split("=", 1)[1] for ln in q_text.splitlines() if ln.startswith("P4_LOG=")][0]
                    self.assertEqual(
                        run_cli_with_stubs(sig_co, host_state, ["--clear-quarantine", bdf, "--ack-log", q_log]).returncode,
                        0,
                    )
                    rcpt_file.unlink(missing_ok=True)
                finally:
                    cleanup_test_session(sig_proc)

                # Readiness timeout before stub writes any PID file: session cleanup must still stop
                # the separate-PGID QEMU job and its descendants without relying on a PID file.
                delay_co = root / "delay_co"
                delay_pid_file = root / "delay_qemu.pid"
                delay_pid_quoted = shlex.quote(str(delay_pid_file))
                delay_started_file = root / "delay_qemu.started"
                delay_started_quoted = shlex.quote(str(delay_started_file))
                delay_gen, _ = stage_checkout(
                    delay_co,
                    host_state,
                    "tok_delay",
                    qemu_exit=0,
                    qemu_script=(
                        "#!/bin/bash\n"
                        "( trap '' TERM; sleep 60 ) &\n"
                        f": > {delay_started_quoted}\n"
                        "sleep 30\n"
                        f"printf '%s\\n' \"$$\" > {delay_pid_quoted}\n"
                        "wait\n"
                    ),
                )
                delay_proc = subprocess.Popen(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(delay_co / "tests/p4/run_matched_guest.sh"),
                        "--generation",
                        delay_gen,
                        "--pair-token",
                        "tok_delay",
                        "cuda-rust",
                        bdf,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                try:
                    deadline = time.monotonic() + 5.0
                    while not delay_started_file.is_file():
                        if time.monotonic() > deadline:
                            self.fail("delayed QEMU stub never wrote started marker")
                        time.sleep(0.02)
                    self.assertTrue(
                        any(
                            pg != delay_proc.pid and not st.startswith("Z")
                            for pg, _, st in session_members(delay_proc.pid)
                        ),
                        "expected stubbed QEMU job in separate session PGID",
                    )
                    self.assertFalse(delay_pid_file.exists(), "stubbed QEMU wrote PID file before delayed cleanup")
                finally:
                    cleanup_test_session(delay_proc)
                self.assertEqual(
                    [(pg, pid, st) for pg, pid, st in session_members(delay_proc.pid) if not st.startswith("Z")],
                    [],
                )
                self.assertFalse(delay_pid_file.exists())
                if qfile.is_file():
                    delay_log = [ln.split("=", 1)[1] for ln in qfile.read_text().splitlines() if ln.startswith("P4_LOG=")][0]
                    self.assertEqual(
                        run_cli_with_stubs(
                            delay_co, host_state, ["--clear-quarantine", bdf, "--ack-log", delay_log]
                        ).returncode,
                        0,
                    )
                    rcpt_file.unlink(missing_ok=True)

                # SIGTERM during GPU-free preflight must also stop the separate-PGID QEMU job.
                pf_co = root / "pf_sig_co"
                pf_pid_file = root / "pf_qemu.pid"
                pf_pid_quoted = shlex.quote(str(pf_pid_file))
                pf_gen, _ = stage_checkout(
                    pf_co,
                    host_state,
                    "tok_pf",
                    qemu_exit=0,
                    qemu_script=(
                        "#!/bin/bash\n"
                        f"printf '%s\\n' \"$$\" > {pf_pid_quoted}\n"
                        "( trap 'sleep 0.2; exit 0' TERM; sleep 60 ) &\n"
                        "child=$!\n"
                        f"printf '%s %s\\n' \"$$\" \"$child\" > {pf_pid_quoted}.tmp && mv -f {pf_pid_quoted}.tmp {pf_pid_quoted}\n"
                        "wait\n"
                    ),
                )
                pf_proc = subprocess.Popen(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(pf_co / "tests/p4/run_matched_guest.sh"),
                        "--generation",
                        pf_gen,
                        "--pair-token",
                        "tok_pf",
                        "cuda-preflight-rust",
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                pf_pid = None
                pf_child = None
                try:
                    deadline = time.monotonic() + 10.0
                    while not pf_pid_file.is_file() or len(pf_pid_file.read_text().split()) < 2:
                        if time.monotonic() > deadline:
                            self.fail("preflight stubbed qemu did not start in time")
                        time.sleep(0.05)
                    pf_pid, pf_child = (int(tok) for tok in pf_pid_file.read_text().split()[:2])
                    signal_session_leader_unreaped(pf_proc, signal.SIGTERM)
                    pf_nonzero, _ = wait_session_leader_unreaped(pf_proc, timeout=10)
                    self.assertTrue(pf_nonzero)
                    live_pids = {pid for _, pid, st in session_members(pf_proc.pid) if not st.startswith("Z")}
                    for pid_check, label in ((pf_pid, "preflight qemu"), (pf_child, "preflight descendant")):
                        self.assertNotIn(pid_check, live_pids, f"{label} PID {pid_check} still live after SIGTERM")
                    self.assertFalse(qfile.exists(), "GPU-free preflight must not arm quarantine")
                finally:
                    cleanup_test_session(pf_proc)

                # SIGTERM ignored -> SIGKILL escalation must wait for >25 post-KILL polls (~1.25s)
                # even when kill -0 and ps report live group members tearing down after leader exit.
                kill_co = root / "kill_co"
                kill_pid_file = root / "kill_qemu.pid"
                kill_pid_quoted = shlex.quote(str(kill_pid_file))
                kill_cnt_file = root / "kill0.count"
                kill_cnt_quoted = shlex.quote(str(kill_cnt_file))
                kill_seen_file = root / "kill_seen.flag"
                kill_seen_quoted = shlex.quote(str(kill_seen_file))
                kill_early_wait_file = root / "kill_early_wait.flag"
                kill_early_wait_quoted = shlex.quote(str(kill_early_wait_file))
                kill_gen, _ = stage_checkout(
                    kill_co,
                    host_state,
                    "tok_kill",
                    qemu_exit=0,
                    qemu_script=(
                        "#!/bin/bash\n"
                        f"printf '%s\\n' \"$$\" > {kill_pid_quoted}\n"
                        "trap '' TERM\n"
                        "( trap '' TERM; sleep 60 ) &\n"
                        "child=$!\n"
                        f"printf '%s %s\\n' \"$$\" \"$child\" > {kill_pid_quoted}.tmp && mv -f {kill_pid_quoted}.tmp {kill_pid_quoted}\n"
                        "wait\n"
                    ),
                )
                kill_proc = subprocess.Popen(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'kill() {\n'
                        '  if [[ "${1:-}" == "-KILL" ]] && [[ "${2:-}" == "--" ]] && [[ -n "${run_pgid:-}" ]] && [[ "${3:-}" == "-$run_pgid" ]]; then\n'
                        f'    : > {kill_seen_quoted}\n'
                        '  fi\n'
                        '  if [[ "${1:-}" == "-0" ]] && [[ "${2:-}" == "--" ]] && [[ -n "${run_pgid:-}" ]] && [[ "${3:-}" == "-$run_pgid" ]] && [[ -f '
                        + kill_seen_quoted
                        + ' ]]; then\n'
                        f'    local c=0; [[ -f {kill_cnt_quoted} ]] && c=$(<{kill_cnt_quoted}); c=$((c + 1)); printf "%s\\n" "$c" > {kill_cnt_quoted}\n'
                        '    if (( c <= 50 )); then return 0; fi\n'
                        '  fi\n'
                        '  command kill "$@"\n'
                        '}\n'
                        'ps() {\n'
                        '  if [[ "$*" == "-eLo pgid=,stat=" ]] && [[ -n "${run_pgid:-}" ]] && [[ -f '
                        + kill_seen_quoted
                        + ' ]]; then\n'
                        f'    local c=0; [[ -f {kill_cnt_quoted} ]] && c=$(<{kill_cnt_quoted})\n'
                        '    if (( c <= 50 )); then printf "%s S\\n" "$run_pgid"; return 0; fi\n'
                        '  fi\n'
                        '  command ps "$@"\n'
                        '}\n'
                        'wait() {\n'
                        '  if [[ "${1:-}" == "${run_pgid:-}" ]] && [[ -f '
                        + kill_seen_quoted
                        + ' ]]; then\n'
                        f'    local c=0; [[ -f {kill_cnt_quoted} ]] && c=$(<{kill_cnt_quoted})\n'
                        f'    if (( c <= 50 )); then : > {kill_early_wait_quoted}; fi\n'
                        '  fi\n'
                        '  builtin wait "$@"\n'
                        '}\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(kill_co / "tests/p4/run_matched_guest.sh"),
                        "--generation",
                        kill_gen,
                        "--pair-token",
                        "tok_kill",
                        "cuda-rust",
                        bdf,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                kq_pid = None
                kchild_pid = None
                kq_pgid = None
                try:
                    deadline = time.monotonic() + 10.0
                    while not kill_pid_file.is_file() or len(kill_pid_file.read_text().split()) < 2:
                        if time.monotonic() > deadline:
                            self.fail("TERM-ignoring stubbed qemu did not start in time")
                        time.sleep(0.05)
                    kq_pid, kchild_pid = (int(tok) for tok in kill_pid_file.read_text().split()[:2])
                    try:
                        kq_pgid = os.getpgid(kq_pid)
                    except OSError:
                        kq_pgid = None
                    signal_session_leader_unreaped(kill_proc, signal.SIGTERM)
                    kill_nonzero, _ = wait_session_leader_unreaped(kill_proc, timeout=15)
                    self.assertTrue(kill_nonzero)
                    # Post-KILL window stays live for 25 poll iterations (2 probes/iter = 50 probes) before exiting.
                    self.assertGreaterEqual(int(kill_cnt_file.read_text().strip()), 51)
                    self.assertFalse(kill_early_wait_file.exists(), "stop_run_process_group reaped run_pgid while probes were still active")
                    live_pids = {pid for _, pid, st in session_members(kill_proc.pid) if not st.startswith("Z")}
                    for pid_check, label in ((kq_pid, "TERM-ignoring qemu"), (kchild_pid, "qemu descendant")):
                        self.assertNotIn(pid_check, live_pids, f"{label} PID {pid_check} still live after SIGKILL wait")
                    self.assertTrue(qfile.is_file())
                    kq_text = qfile.read_text()
                    self.assertIn("P4_REASON=terminated by signal TERM", kq_text)
                    kq_log = [ln.split("=", 1)[1] for ln in kq_text.splitlines() if ln.startswith("P4_LOG=")][0]
                    self.assertEqual(
                        run_cli_with_stubs(kill_co, host_state, ["--clear-quarantine", bdf, "--ack-log", kq_log]).returncode,
                        0,
                    )
                    rcpt_file.unlink(missing_ok=True)
                finally:
                    cleanup_test_session(kill_proc)

                # Zombie-only process group after SIGKILL must return promptly instead of hanging,
                # while D-state members keep waiting until cleared.
                z_co = root / "z_co"
                z_pid_file = root / "z_qemu.pid"
                z_pid_quoted = shlex.quote(str(z_pid_file))
                z_gen, _ = stage_checkout(
                    z_co,
                    host_state,
                    "tok_z",
                    qemu_exit=0,
                    qemu_script=(
                        "#!/bin/bash\n"
                        f"printf '%s\\n' \"$$\" > {z_pid_quoted}\n"
                        "sleep 60\n"
                    ),
                )
                z_proc = subprocess.Popen(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'kill() {\n'
                        '  if [[ "${1:-}" == "-0" ]] && [[ "${2:-}" == "--" ]] && [[ "${3:-}" == -* ]] && [[ -n "${run_pgid:-}" ]] && [[ "$3" == "-$run_pgid" ]]; then\n'
                        '    return 0\n'
                        '  fi\n'
                        '  command kill "$@"\n'
                        '}\n'
                        'ps() {\n'
                        '  if [[ "$*" == "-eLo pgid=,stat=" ]] && [[ -n "${run_pgid:-}" ]]; then\n'
                        '    printf "%s Z\\n" "$run_pgid"; return 0\n'
                        '  fi\n'
                        '  command ps "$@"\n'
                        '}\n'
                        'wait() {\n'
                        '  if [[ "${1:-}" == "${run_pgid:-}" ]] && [[ -f '
                        + kill_seen_quoted
                        + ' ]]; then\n'
                        f'    local c=0; [[ -f {kill_cnt_quoted} ]] && c=$(<{kill_cnt_quoted})\n'
                        f'    if (( c <= 50 )); then : > {kill_early_wait_quoted}; fi\n'
                        '  fi\n'
                        '  builtin wait "$@"\n'
                        '}\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(z_co / "tests/p4/run_matched_guest.sh"),
                        "--generation",
                        z_gen,
                        "--pair-token",
                        "tok_z",
                        "cuda-rust",
                        bdf,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                zq_pid = None
                zq_pgid = None
                try:
                    deadline = time.monotonic() + 10.0
                    while not z_pid_file.is_file() or not z_pid_file.read_text().split():
                        if time.monotonic() > deadline:
                            self.fail("zombie-test stubbed qemu did not start in time")
                        time.sleep(0.05)
                    zq_pid = int(z_pid_file.read_text().split()[0])
                    try:
                        zq_pgid = os.getpgid(zq_pid)
                    except OSError:
                        zq_pgid = None
                    signal_session_leader_unreaped(z_proc, signal.SIGTERM)
                    z_nonzero, z_stderr = wait_session_leader_unreaped(z_proc, timeout=10, read_stderr=True)
                    self.assertTrue(z_nonzero)
                    self.assertIn("has only zombie members left; returning", z_stderr)
                    z_log = [ln.split("=", 1)[1] for ln in qfile.read_text().splitlines() if ln.startswith("P4_LOG=")][0]
                    self.assertEqual(
                        run_cli_with_stubs(z_co, host_state, ["--clear-quarantine", bdf, "--ack-log", z_log]).returncode,
                        0,
                    )
                    rcpt_file.unlink(missing_ok=True)
                finally:
                    cleanup_test_session(z_proc)

                d_co = root / "d_co"
                d_pid_file = root / "d_qemu.pid"
                d_pid_quoted = shlex.quote(str(d_pid_file))
                d_cnt_file = root / "dstate.count"
                d_cnt_quoted = shlex.quote(str(d_cnt_file))
                d_gen, _ = stage_checkout(
                    d_co,
                    host_state,
                    "tok_d",
                    qemu_exit=0,
                    qemu_script=(
                        "#!/bin/bash\n"
                        f"printf '%s\\n' \"$$\" > {d_pid_quoted}\n"
                        "sleep 60\n"
                    ),
                )
                d_proc = subprocess.Popen(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'kill() {\n'
                        '  if [[ "${1:-}" == "-0" ]] && [[ "${2:-}" == "--" ]] && [[ "${3:-}" == -* ]] && [[ -n "${run_pgid:-}" ]] && [[ "$3" == "-$run_pgid" ]]; then\n'
                        f'    local c=0; [[ -f {d_cnt_quoted} ]] && c=$(<{d_cnt_quoted}); if (( c < 10 )); then return 0; fi\n'
                        '  fi\n'
                        '  command kill "$@"\n'
                        '}\n'
                        'ps() {\n'
                        '  if [[ "$*" == "-eLo pgid=,stat=" ]] && [[ -n "${run_pgid:-}" ]]; then\n'
                        f'    local c=0; [[ -f {d_cnt_quoted} ]] && c=$(<{d_cnt_quoted}); c=$((c + 1)); printf "%s\\n" "$c" > {d_cnt_quoted}\n'
                        '    if (( c <= 10 )); then printf "%s D\\n" "$run_pgid"; return 0; fi\n'
                        '  fi\n'
                        '  command ps "$@"\n'
                        '}\n'
                        'wait() {\n'
                        '  if [[ "${1:-}" == "${run_pgid:-}" ]] && [[ -f '
                        + kill_seen_quoted
                        + ' ]]; then\n'
                        f'    local c=0; [[ -f {kill_cnt_quoted} ]] && c=$(<{kill_cnt_quoted})\n'
                        f'    if (( c <= 50 )); then : > {kill_early_wait_quoted}; fi\n'
                        '  fi\n'
                        '  builtin wait "$@"\n'
                        '}\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(d_co / "tests/p4/run_matched_guest.sh"),
                        "--generation",
                        d_gen,
                        "--pair-token",
                        "tok_d",
                        "cuda-rust",
                        bdf,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                dq_pid = None
                dq_pgid = None
                try:
                    deadline = time.monotonic() + 10.0
                    while not d_pid_file.is_file() or not d_pid_file.read_text().split():
                        if time.monotonic() > deadline:
                            self.fail("D-state-test stubbed qemu did not start in time")
                        time.sleep(0.05)
                    dq_pid = int(d_pid_file.read_text().split()[0])
                    try:
                        dq_pgid = os.getpgid(dq_pid)
                    except OSError:
                        dq_pgid = None
                    signal_session_leader_unreaped(d_proc, signal.SIGTERM)
                    d_nonzero, d_stderr = wait_session_leader_unreaped(d_proc, timeout=15, read_stderr=True)
                    self.assertTrue(d_nonzero)
                    self.assertNotIn("has only zombie members left", d_stderr)
                    self.assertGreaterEqual(int(d_cnt_file.read_text().strip()), 10)
                    d_log = [ln.split("=", 1)[1] for ln in qfile.read_text().splitlines() if ln.startswith("P4_LOG=")][0]
                    self.assertEqual(
                        run_cli_with_stubs(d_co, host_state, ["--clear-quarantine", bdf, "--ack-log", d_log]).returncode,
                        0,
                    )
                    rcpt_file.unlink(missing_ok=True)
                finally:
                    cleanup_test_session(d_proc)

                # Pending-only stage->qfile rename failure must preserve head A for retry without advancing to B;
                # resume hints must also recompute shared/ambiguous follow-up record IDs.
                phead_a = root / "phead_a.log"
                phead_b = root / "phead_b.log"
                phead_c = root / "phead_b.log"
                phead_a.write_text("a\n")
                phead_b.write_text("b\n")
                self.assertEqual(
                    run_q(
                        'write_quarantine_file "$host_state/quarantine/$5.pending.1111aaaa1111aaaa" unresolved_teardown "$5" cuda-rust "$gen_id" tok_pa "$6" "pa"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.2222bbbb2222bbbb" unresolved_teardown "$5" cuda-rust "$gen_id" tok_pb "$7" "pb"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.3333cccc3333cccc" unresolved_teardown "$5" cuda-rust "$gen_id" tok_pc "phead_c.log" "pc"',
                        bdf,
                        str(phead_a),
                        str(phead_b),
                    ).returncode,
                    0,
                )
                fail_pend_mv = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'mv() { if [[ $# -ge 2 && "${@: -1}" == *"/0000:01:00.0" ]]; then return 1; fi; command mv "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        str(phead_a),
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertNotEqual(fail_pend_mv.returncode, 0)
                self.assertTrue((host_state / "quarantine" / f"{bdf}.pending.1111aaaa1111aaaa").is_file())
                refuse_pb = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(phead_b)])
                self.assertNotEqual(refuse_pb.returncode, 0)
                self.assertIn(f"does not match recorded P4_LOG ({phead_a})", refuse_pb.stderr)
                # Retrying A must succeed without advancing to B; resume paths must also recompute
                # ambiguous legacy-basename and shared-path hints from the locked queue.
                retry_pa = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(phead_a)])
                self.assertEqual(retry_pa.returncode, 0, retry_pa.stderr)
                self.assertIn(f"acknowledged {phead_a}", retry_pa.stdout)
                for fn in list((host_state / "quarantine").glob(f"{bdf}*")):
                    fn.unlink()
                rcpt_file.unlink(missing_ok=True)
                # Verify resume paths recompute shared-path --record-id and ambiguous-basename instructions.
                (host_state / "quarantine" / f".{bdf}.ack-committed").write_text(
                    f"P4_ACK_COMMITTED=1\nP4_ACK_LOG={phead_a}\nP4_ACK_RECORD_ID={'1' * 64}\nP4_ACK_BASENAME_OK=0\n"
                    f"P4_ACK_MSG=resumed\nP4_ACK_NEXT_LOG={phead_b}\nP4_ACK_NEXT_RECORD_ID={'2' * 64}\n"
                )
                self.assertEqual(
                    run_q(
                        'write_quarantine_file "$host_state/quarantine/$5.pending.4444dddd4444dddd" unresolved_teardown "$5" cuda-rust "$gen_id" tok_sh1 "$6" "sh1"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.5555eeee5555eeee" unresolved_teardown "$5" cuda-rust "$gen_id" tok_sh2 "$6" "sh2"',
                        bdf,
                        str(phead_b),
                    ).returncode,
                    0,
                )
                res_shared = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(phead_a), "--record-id", "1" * 64]
                )
                self.assertEqual(res_shared.returncode, 0, res_shared.stderr)
                self.assertIn(f"--ack-log {bash_printf_q(str(phead_b))} --record-id {'2' * 64}", res_shared.stdout)
                for fn in list((host_state / "quarantine").glob(f"{bdf}*")):
                    fn.unlink()
                rcpt_file.unlink(missing_ok=True)
                (host_state / "quarantine" / f".{bdf}.ack-committed").write_text(
                    f"P4_ACK_COMMITTED=1\nP4_ACK_LOG={phead_a}\nP4_ACK_RECORD_ID={'3' * 64}\nP4_ACK_BASENAME_OK=0\n"
                    f"P4_ACK_MSG=resumed_amb\nP4_ACK_NEXT_LOG=failed.log\nP4_ACK_NEXT_RECORD_ID={'4' * 64}\n"
                )
                self.assertEqual(
                    run_q(
                        'write_quarantine_file "$host_state/quarantine/$5.pending.6666ffff6666ffff" unresolved_teardown "$5" cuda-rust "$gen_id" tok_amb1 "failed.log" "amb1"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.7777aaaa7777aaaa" unresolved_teardown "$5" cuda-rust "$gen_id" tok_amb2 "$6" "amb2"',
                        bdf,
                        new_same_base_log,
                    ).returncode,
                    0,
                )
                res_amb = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(phead_a), "--record-id", "3" * 64]
                )
                self.assertEqual(res_amb.returncode, 0, res_amb.stderr)
                self.assertIn("collides with another queued record", res_amb.stdout)
                self.assertIn(f"--ack-log <verified-absolute-log-path> --record-id {'4' * 64}", res_amb.stdout)
                for fn in list((host_state / "quarantine").glob(f"{bdf}*")):
                    fn.unlink()
                rcpt_file.unlink(missing_ok=True)
                # Empty migration check must still flush $host_state/quarantine.
                empty_mig_sync = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() { if [[ "${@: -1}" == *"/quarantine" ]]; then return 1; fi; command sync "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--migrate-legacy-quarantine",
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertNotEqual(empty_mig_sync.returncode, 0)
                self.assertIn("failed to flush quarantine directory after legacy migration check", empty_mig_sync.stderr)

                # Pending-only replacement mv + rollback mv double failure must keep transition journal
                # and .clearing A so B is refused and retrying A restores A.clearing and clears A cleanly.
                for fn in list((host_state / "quarantine").glob(f"{bdf}*")):
                    fn.unlink()
                rcpt_file.unlink(missing_ok=True)
                dbl_a = root / "dbl_a.log"
                dbl_b = root / "dbl_b.log"
                dbl_c = root / "dbl_c.log"
                dbl_a.write_text("da\n")
                dbl_b.write_text("db\n")
                dbl_c.write_text("dc\n")
                self.assertEqual(
                    run_q(
                        'write_quarantine_file "$host_state/quarantine/$5.pending.1111aaaa1111aaaa" unresolved_teardown "$5" cuda-rust "$gen_id" tok_da "$6" "da"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.2222bbbb2222bbbb" unresolved_teardown "$5" cuda-rust "$gen_id" tok_db "$7" "db"\n'
                        'write_quarantine_file "$host_state/quarantine/$5.pending.3333cccc3333cccc" unresolved_teardown "$5" cuda-rust "$gen_id" tok_dc "$8" "dc"',
                        bdf,
                        str(dbl_a),
                        str(dbl_b),
                        str(dbl_c),
                    ).returncode,
                    0,
                )
                dbl_mv = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'mv() {\n'
                        '  local src="${@: -2:1}" dst="${@: -1}"\n'
                        '  if [[ $# -ge 2 && "$dst" == *"/0000:01:00.0" ]]; then return 1; fi\n'
                        '  if [[ $# -ge 2 && "$src" == *.clearing && "$dst" != *.clearing ]]; then return 1; fi\n'
                        '  command mv "$@"\n'
                        '}\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        str(dbl_a),
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertNotEqual(dbl_mv.returncode, 0)
                self.assertIn("preserving", dbl_mv.stderr)
                self.assertTrue((host_state / "quarantine" / f"{bdf}.pending.1111aaaa1111aaaa.clearing").is_file())
                self.assertTrue((host_state / "quarantine" / f".{bdf}.ack-transition").is_file())
                self.assertFalse(qfile.exists())
                guard_dbl = run_q('check_device_quarantine "$5"', bdf)
                self.assertNotEqual(guard_dbl.returncode, 0)
                self.assertIn(str(dbl_a), guard_dbl.stderr)
                refuse_db = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(dbl_b)])
                self.assertNotEqual(refuse_db.returncode, 0)
                self.assertIn(f"expects --ack-log matching {dbl_a}", refuse_db.stderr)
                retry_da = run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(dbl_a)])
                self.assertEqual(retry_da.returncode, 0, retry_da.stderr)
                self.assertIn(f"acknowledged {dbl_a}", retry_da.stdout)
                self.assertIn("P4_STATUS=queued_reconcile_required", qfile.read_text())
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(dbl_b)]).returncode,
                    0,
                )
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(dbl_c)]).returncode,
                    0,
                )

                # Receipt publication failure (both dir sync after writing committed/1 receipt AND fallback write failures):
                # .ack-committed must stay intact as the authoritative blocking + identity record for BOTH
                # check_device_quarantine and --quarantine-status, and retrying the exact same command without
                # editing state files must succeed cleanly. Also verify 1->0 committed-marker recovery reports
                # a newly migrated record B.
                for fn in list((host_state / "quarantine").glob(f"{bdf}*")):
                    fn.unlink()
                rcpt_file.unlink(missing_ok=True)
                rcpt_dbl_log = root / "rcpt_dbl.log"
                rcpt_dbl_log.write_text("rd\n")
                self.assertEqual(
                    run_q(
                        'write_quarantine_file "$host_state/quarantine/$5" unresolved_teardown "$5" cuda-rust "$gen_id" tok_rd "$6" "rd"',
                        bdf,
                        str(rcpt_dbl_log),
                    ).returncode,
                    0,
                )
                st_rd = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                rd_id = [ln.split("=", 1)[1] for ln in st_rd.stdout.splitlines() if ln.startswith("P4_RECORD_ID=")][0]
                rcpt_sync_cnt = root / "rcpt_sync.count"
                rcpt_sync_quoted = shlex.quote(str(rcpt_sync_cnt))
                fail_rcpt_both = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'sync() {\n'
                        '  if [[ "${@: -1}" == *"/quarantine" ]]; then\n'
                        f'    local c=0; [[ -f {rcpt_sync_quoted} ]] && c=$(<{rcpt_sync_quoted}); c=$((c + 1)); printf "%s\\n" "$c" > {rcpt_sync_quoted}\n'
                        '    if (( c == 3 )); then return 1; fi\n'
                        '  fi\n'
                        '  command sync "$@"\n'
                        '}\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        str(rcpt_dbl_log),
                        "--record-id",
                        rd_id,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertNotEqual(fail_rcpt_both.returncode, 0)
                self.assertIn("failed to finalize completion receipt", fail_rcpt_both.stderr)
                # Even though .ack-receipt now contains committed/1 on disk, .ack-committed remains authoritative
                # so BOTH check_device_quarantine and --quarantine-status stay blocked.
                self.assertTrue(rcpt_file.is_file())
                self.assertIn("P4_ACK_STATUS=committed", rcpt_file.read_text())
                self.assertTrue(comm_file.is_file())
                self.assertIn(f"P4_ACK_LOG={rcpt_dbl_log}", comm_file.read_text())
                self.assertIn(f"P4_ACK_RECORD_ID={rd_id}", comm_file.read_text())
                st_both = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                self.assertEqual(st_both.returncode, 0)
                self.assertIn("P4_QUARANTINE_STATE=committed_pending_flush", st_both.stdout)
                guard_both = run_q('check_device_quarantine "$5"', bdf)
                self.assertNotEqual(guard_both.returncode, 0)
                self.assertIn("un-flushed quarantine clearance transition", guard_both.stderr)
                retry_both = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(rcpt_dbl_log), "--record-id", rd_id]
                )
                self.assertEqual(retry_both.returncode, 0, retry_both.stderr)
                self.assertFalse(comm_file.exists())
                self.assertEqual(run_q('check_device_quarantine "$5"', bdf).returncode, 0)

                # Simulate mktemp failure on .ack-rcpt.* AND verify .ack-committed keeps identity intact
                # so retrying the exact same command succeeds without editing state files; also verify
                # migrating B while A is in .ack-committed reports B on A's retry.
                rcpt_file.unlink(missing_ok=True)
                rcpt_trunc_log = root / "rcpt_trunc.log"
                rcpt_trunc_log.write_text("rt\n")
                self.assertEqual(
                    run_q(
                        'write_quarantine_file "$host_state/quarantine/$5" unresolved_teardown "$5" cuda-rust "$gen_id" tok_rt "$6" "rt"',
                        bdf,
                        str(rcpt_trunc_log),
                    ).returncode,
                    0,
                )
                st_rt = run_cli_with_stubs(checkout_c, host_state, ["--quarantine-status", bdf])
                rt_id = [ln.split("=", 1)[1] for ln in st_rt.stdout.splitlines() if ln.startswith("P4_RECORD_ID=")][0]
                fail_rcpt_mktemp = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        'source "$1"; host_health() { return 0; }; verify_vfio_device() { return 0; }; ulimit() { :; }\n'
                        'mktemp() { if [[ "${1:-}" == *".ack-rcpt."* ]]; then return 1; fi; command mktemp "$@"; }\n'
                        'shift; run_matched_guest_main "$@"',
                        "_",
                        str(checkout_c / "tests/p4/run_matched_guest.sh"),
                        "--clear-quarantine",
                        bdf,
                        "--ack-log",
                        str(rcpt_trunc_log),
                        "--record-id",
                        rt_id,
                    ],
                    env={**clean_env, "P4_HOST_STATE_DIR": str(host_state), "P4_RUNNER_SOURCE_ONLY": "1"},
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertNotEqual(fail_rcpt_mktemp.returncode, 0)
                self.assertTrue(comm_file.is_file())
                self.assertIn(f"P4_ACK_LOG={rcpt_trunc_log}", comm_file.read_text())
                self.assertIn(f"P4_ACK_RECORD_ID={rt_id}", comm_file.read_text())
                guard_mktemp = run_q('check_device_quarantine "$5"', bdf)
                self.assertNotEqual(guard_mktemp.returncode, 0)
                self.assertIn("un-flushed quarantine clearance transition", guard_mktemp.stderr)
                # Migrate a new record B while A's 1->0 clearance is pending in .ack-committed, then retry A:
                # A's recovery must succeed without editing state files and report B's clearance command.
                mig_after_comm = root / "mig_after_comm"
                (mig_after_comm / "target/p4-validation/quarantine").mkdir(parents=True)
                (mig_after_comm / "target/p4-acceptance/guest/log").mkdir(parents=True)
                after_comm_b_log = mig_after_comm / "target/p4-acceptance/guest/log/after-comm-b.log"
                after_comm_b_log.write_text("acb\n")
                (mig_after_comm / "target/p4-validation/quarantine" / bdf).write_text(
                    "P4_STATUS=unresolved_teardown\nP4_LOG=after-comm-b.log\n"
                )
                self.assertEqual(
                    run_cli_with_stubs(checkout_c, host_state, ["--migrate-legacy-quarantine", str(mig_after_comm)]).returncode,
                    0,
                )
                retry_rt_with_b = run_cli_with_stubs(
                    checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(rcpt_trunc_log), "--record-id", rt_id]
                )
                self.assertEqual(retry_rt_with_b.returncode, 0, retry_rt_with_b.stderr)
                self.assertFalse(comm_file.exists())
                assert_next_ack_command(retry_rt_with_b.stdout, str(after_comm_b_log.resolve()))
                self.assertEqual(
                    run_cli_with_stubs(
                        checkout_c, host_state, ["--clear-quarantine", bdf, "--ack-log", str(after_comm_b_log.resolve())]
                    ).returncode,
                    0,
                )
                self.assertEqual(run_q('check_device_quarantine "$5"', bdf).returncode, 0)
            finally:
                for p in root.rglob("*"):
                    try:
                        p.chmod(p.stat().st_mode | stat.S_IWUSR)
                    except OSError:
                        pass

    def test_session_cleanup_exited_leader_stays_unreaped_and_reaped_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            child_pid_file = root / "child.pid"
            child_pid_quoted = shlex.quote(str(child_pid_file))
            proc = subprocess.Popen(
                [
                    "bash",
                    "-c",
                    f"sleep 60 & echo $! > {child_pid_quoted}; exit 0",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            child_pid = None
            try:
                deadline = time.monotonic() + 5.0
                while not child_pid_file.is_file() or not child_pid_file.read_text().strip():
                    if time.monotonic() > deadline:
                        self.fail("background child did not write PID file")
                    time.sleep(0.02)
                child_pid = int(child_pid_file.read_text().strip())
                nonzero, _ = wait_session_leader_unreaped(proc, timeout=5)
                self.assertFalse(nonzero)
                # Signaling an already-exited leader via signal_session_leader_unreaped must
                # never call Popen.poll() or reap the zombie leader before cleanup_test_session.
                signal_session_leader_unreaped(proc, signal.SIGTERM)
                self.assertIsNone(proc.returncode)
                self.assertIsNotNone(_leader_exited_unreaped(proc.pid))
                self.assertTrue(any(pid == child_pid for _, pid, _ in session_members(proc.pid)))
            finally:
                cleanup_test_session(proc)
            self.assertIsNotNone(proc.returncode)
            if child_pid is not None:
                stat_path = Path(f"/proc/{child_pid}/stat")
                try:
                    stat_text = stat_path.read_text(encoding="utf-8", errors="replace")
                except (FileNotFoundError, ProcessLookupError):
                    stat_text = ""
                if stat_text:
                    rparen = stat_text.rfind(")")
                    fields = stat_text[rparen + 2 :].split() if rparen >= 0 else []
                    self.assertTrue(
                        len(fields) > 3 and fields[0] == "Z" and int(fields[3]) == proc.pid,
                        f"expected child {child_pid} absent or zombie in session {proc.pid}, got {stat_text!r}",
                    )

        reaped = subprocess.Popen(["true"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        reaped.wait(timeout=5)
        with patch(f"{__name__}.session_members", side_effect=AssertionError("must not scan")), patch(
            f"{__name__}._kill_session_member_pidfd", side_effect=AssertionError("must not signal")
        ):
            with self.assertRaisesRegex(RuntimeError, "leader already reaped"):
                cleanup_test_session(reaped)


if __name__ == "__main__":
    unittest.main()
