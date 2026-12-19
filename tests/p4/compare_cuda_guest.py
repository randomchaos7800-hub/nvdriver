#!/usr/bin/env python3
"""Compare the deterministic results of matched Tesla P4 CUDA guest runs."""

import argparse
import json
from pathlib import Path
import re


SEEDS = (317735713, 3630928240)
STEPS = ("nvidia-smi", *(f"native-hello-{seed}" for seed in SEEDS),
         "cuda-smoke", "cuda-parity", "cuda-llm", "nvidia-smi-after")
BDF = r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]"
CUDA_CHECKS = ("h2d_d2h_ok", "d2d_16m_ok", "cublas_ok", "cublaslt_ok", "cufft_ok",
               "curand_ok", "nvrtc_ok", "cusparse_ok", "cusolver_ok", "mp_ipc_ok", "ipc_event_ok")
LLM_DIGESTS = ("prefill_logits_digest", "decode_logits_digest", "kv_cache_digest", "mp_allreduce_digest")


def unique(matches, description):
    values = list(matches)
    if len(values) != 1:
        raise ValueError(f"Expected one {description}, found {len(values)}")
    return values[0]


def workload_json(lines, label):
    line = unique((line for line in lines if line.startswith("{")), f"{label} JSON result")
    data = json.loads(line)
    if not isinstance(data, dict) or data.get("passed") is not True:
        raise ValueError(f"{label} did not report success")
    return data


def smoke_result(lines):
    def match(pattern):
        return unique((m.groups() for line in lines if (m := re.fullmatch(pattern, line))), pattern)

    unique((line for line in lines if line == "SMOKE: PASS"), "smoke success")
    (devices,) = match(r"SMOKE: devices=(\d+)")
    gpu = match(r'SMOKE: gpu="([^"]+)" cc=(\d+\.\d+) smem_per_block=(\d+) memclock=([\d.]+) MHz buswidth=(\d+)')
    (capacity,) = match(r"SMOKE: totalGlobalMem=(\d+) MiB")
    versions = match(r"SMOKE: driver_api=(\d+) runtime=(\d+)")
    size, mismatches = match(r"SMOKE: vadd n=(\d+) mismatches=(\d+) time=.+")
    rows, cols, expected, actual = match(r"SMOKE: sgemm (\d+)x(\d+) time=.* expect=(-?[\d.]+) got=(-?[\d.]+)")
    if devices != "1" or gpu[:2] != ("Tesla P4", "6.1") or mismatches != "0" or expected != actual:
        raise ValueError("Smoke workload reported unexpected identity or results")
    return {"gpu": gpu, "versions": versions, "vadd_elements": int(size),
            "sgemm": [int(rows), int(cols), actual]}, int(capacity)


def parse_arm(path, arm):
    lines = Path(path).read_text(errors="replace").splitlines()
    def field(name):
        return unique((line.split("=", 1)[1] for line in lines if line.startswith(name + "=")), name)

    mode = re.fullmatch(rf"{arm} KERNEL=5\.15\.0-204-generic BDF=({BDF})", field("P4_MODE"))
    host_bdf = field("P4_HOST_BDF")
    if not mode or not re.fullmatch(BDF, host_bdf):
        raise ValueError(f"Unexpected {arm} guest identity, kernel or PCI address")
    generation = field("P4_GENERATION")
    manifest = field("P4_INPUTS_SHA256")
    if not re.fullmatch(r"[0-9a-f]{64}", generation) or not re.fullmatch(r"[0-9a-f]{64}", manifest):
        raise ValueError("Invalid generation or input manifest digest")
    if generation != manifest:
        raise ValueError("Generation identifier does not match input manifest digest")

    # Accept exactly one complete transaction. Ignoring extra or failed steps
    # could let a successful retry hide an earlier failure in the same log.
    events = iter((i, line) for i, line in enumerate(lines) if line.startswith((
        "P4_STEP_BEGIN", "P4_STEP_END", "P4_WORKLOAD_SET", "P4_CUDA_PASS",
        "P4_TEARDOWN_EXIT", "P4_GUEST_EXIT", "P4_QEMU_EXIT", "P4_PREFLIGHT_PASS", "P4_UNHEALTHY")))

    def expect(marker):
        index, event = next(events, (None, "end of log"))
        if event != marker:
            raise ValueError(f"Expected {marker}, got {event}")
        return index

    def step(label):
        begin = expect(f"P4_STEP_BEGIN {label}")
        end = expect(f"P4_STEP_END {label} rc=0")
        return lines[begin + 1:end]

    step("verify-inputs")
    step("verify-mounted-inputs")
    step("shm-reexec")
    step("drm-insmod")
    expect("P4_WORKLOAD_SET=cuda")
    step(f"{arm}-insmod")
    if arm == "stock":
        step("stock-uvm-insmod")
    outputs = {label: step(label) for label in STEPS}
    expect("P4_CUDA_PASS")
    if arm == "stock":
        step("stock-uvm-rmmod")
    else:
        step("rust-prepare-remove")
        step("rust-unbind")
    step(f"{arm}-rmmod")
    step("drm-rmmod")
    expect("P4_TEARDOWN_EXIT=0")
    expect("P4_GUEST_EXIT=0")
    expect("P4_QEMU_EXIT=0")
    if next(events, None) is not None:
        raise ValueError("Extra events after guest exit")

    def baseline(label):
        return unique((m.groups() for line in outputs[label]
                       if (m := re.fullmatch(r"(Tesla P4), (580\.178\.04), (\d+) MiB", line))), label)

    nvml = baseline("nvidia-smi")
    if nvml != baseline("nvidia-smi-after") or int(nvml[2]) <= 0:
        raise ValueError(f"Invalid or changed {arm} NVML baseline")
    hello = []
    for seed in SEEDS:
        name = f"native-hello-{seed}"
        data = workload_json(outputs[name], name)
        if data.get("seed") != seed or data.get("verified_words") != 64 or data.get("context_destroyed") is not True:
            raise ValueError(f"Missing seed, word count or context destroy evidence in {name}")
        hello.append(data)
    smoke, smoke_mib = smoke_result(outputs["cuda-smoke"])
    parity = workload_json(outputs["cuda-parity"], "cuda-parity")
    digests = parity.get("kernel_digests", [])
    if (any(parity.get(key) is not True for key in CUDA_CHECKS)
            or parity.get("ipc_unsupported") is not False or not isinstance(digests, list)
            or len(digests) != 4 or any(not re.fullmatch(r"0x[0-9a-f]{8}", str(d)) for d in digests)):
        raise ValueError("Missing CUDA copy, library, IPC or kernel results")
    total = parity.pop("total_mem", None)
    if type(total) is not int or total <= 0:
        raise ValueError("Invalid CUDA total memory")
    llm = workload_json(outputs["cuda-llm"], "cuda-llm")
    if (llm.get("workload") != "nvcc_llama_4layer_llm_engine_parity" or llm.get("device_count") != 1
            or llm.get("tp_gpus") != 1 or llm.get("mp_all_gpus_synced") is not True
            or not llm.get("generated_tokens")
            or any(not re.fullmatch(r"0x[0-9a-f]{16}", str(llm.get(key))) for key in LLM_DIGESTS)):
        raise ValueError("Missing single-GPU LLM output or synchronization")
    return {"host_bdf": host_bdf, "guest_bdf": mode[1], "generation": generation,
            "input_manifest_sha256": manifest, "nvml_identity": nvml[:2],
            "native_hello": hello, "smoke": smoke, "cuda_parity": parity, "llm": llm}, {
                "nvml_mib": int(nvml[2]), "cuda_smoke_mib": smoke_mib, "cuda_driver_bytes": total,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=["stock", "rust"], help="Validate one guest before continuing")
    parser.add_argument("stock_log", metavar="LOG")
    parser.add_argument("rust_log", metavar="RUST_LOG", nargs="?")
    args = parser.parse_args()
    if bool(args.check) == bool(args.rust_log):
        parser.error("supply two logs to compare or --check with one log")
    try:
        if args.check:
            parse_arm(args.stock_log, args.check)
            return False
        stock, stock_memory = parse_arm(args.stock_log, "stock")
        rust, rust_memory = parse_arm(args.rust_log, "rust")
        for field in ("host_bdf", "guest_bdf", "generation", "input_manifest_sha256"):
            if stock[field] != rust[field]:
                raise ValueError(f"Mismatched {field}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Invalid comparison input: {error}\n")
    differences = {key: {"stock": stock[key], "rust": rust[key]} for key in stock if stock[key] != rust[key]}
    memory = {key: {"stock": stock_memory[key], "rust": rust_memory[key],
                    "rust_minus_stock": rust_memory[key] - stock_memory[key]} for key in stock_memory}
    capacity_equal = stock_memory == rust_memory
    print(json.dumps({"compute_match": not differences, "capacity_match": capacity_equal,
                      "full_match": not differences and capacity_equal,
                      "differences": differences, "memory": memory,
                      "stock_results": stock}, indent=2, sort_keys=True))
    return bool(differences)


if __name__ == "__main__":
    raise SystemExit(main())
