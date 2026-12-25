#!/bin/bash
set -euo pipefail
repo=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd && printf x)
repo=${repo%$'\nx'}
if [[ "$repo" == *$'\n'* ]]; then
    echo "ABORT: repository root path must not contain a newline" >&2
    return 1 2>/dev/null || exit 1
fi
accept="$repo/target/p4-acceptance"
legacy="$repo/target/p4-validation"
guest="$accept/guest"
host_state=${P4_HOST_STATE_DIR:-/var/tmp/nvdriver-p4}

manifest_digest() {
    local manifest=$1 path=$2 digest
    digest=$(awk -v path="$path" 'NF == 2 && $2 == path {print $1}' "$manifest")
    if [[ ! $digest =~ ^[0-9a-f]{64}$ ]]; then
        printf 'Expected one SHA-256 for %s in %s\n' "$path" "$manifest" >&2
        return 1
    fi
    printf '%s' "$digest"
}

verify_inputs() {
    local quiet=${1:-}
    local current_inputs writable manifest_libs script
    current_inputs=$(sha256sum < "$gen_dir/inputs.sha256" | cut -d ' ' -f1)
    if [[ "$current_inputs" != "$inputs_digest" ]] || [[ "$current_inputs" != "$gen_id" ]]; then
        echo "ABORT: generation inputs manifest changed or does not match $gen_id" >&2
        return 1
    fi
    writable=$(find "$gen_dir" -perm /0222)
    if [[ -n "$writable" ]]; then
        echo "ABORT: generation directory must remain read-only:" >&2
        printf '%s\n' "$writable" >&2
        return 1
    fi
    manifest_libs=$(awk 'NF == 2 && $2 ~ /^lab\/(lib|cuda11)\// { print $2 }' "$gen_dir/guest-inputs.sha256" | LC_ALL=C sort)
    if [[ -z "$manifest_libs" ]]; then
        echo "ABORT: empty loader-visible library inventory in guest-inputs.sha256" >&2
        return 1
    fi
    for required in \
        lab/lib/{libc.so.6,libm.so.6,libgcc_s.so.1,libstdc++.so.6} \
        lab/lib/{libcuda.so.1,libnvidia-ml.so.1,libnvidia-gpucomp.so.1,libnvidia-ptxjitcompiler.so.1} \
        lab/cuda11/{libcublas.so.11,libcublasLt.so.11,libcufft.so.10,libcurand.so.10,libnvrtc.so.11.2,libnvrtc-builtins.so.11.8,libcusparse.so.11,libcusolver.so.11} \
        accept/guest/modules/nvidia_rs.ko \
        accept/bin/{p4_smoke,native_hello.sm61.cubin,cuda_parity_suite,cuda_llm_engine_parity}; do
        if ! grep -Fxq "$required" <<<"$(awk 'NF == 2 { print $2 }' "$gen_dir/guest-inputs.sha256")"; then
            echo "ABORT: missing required guest input $required in guest-inputs.sha256" >&2
            return 1
        fi
    done
    for script in run_matched_guest.sh matched_guest_init.sh matched_guest_shm_probe.c firmware.sha256 list_loader_inputs.sh; do
        if ! cmp -s "$repo/tests/p4/$script" "$gen_dir/scripts/$script"; then
            echo "ABORT: host script $script differs from built generation $gen_id" >&2
            return 1
        fi
    done
    (
        CDPATH='' cd -- "$gen_dir"
        if [[ "$quiet" = --quiet ]]; then
            sha256sum -c --strict --quiet inputs.sha256
        else
            sha256sum -c --strict inputs.sha256
        fi
    )
}

host_health() {
    local taint tasks
    taint=$(cat /proc/sys/kernel/tainted) || return 1
    tasks=$(ps -eLo stat,comm) || return 1
    if (( taint & 128 )) || grep -Eq '^D[^[:space:]]*[[:space:]]+(nv_open_q|nvidia)' <<<"$tasks"; then
        echo 'ABORT: host oops or blocked NVIDIA task' >&2
        return 1
    fi
}

verify_vfio_device() {
    local bdf=$1 p
    [[ "$bdf" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]
    p=/sys/bus/pci/devices/$bdf
    test "$(cat "$p/vendor")" = 0x10de
    test "$(cat "$p/device")" = 0x1bb3
    test -L "$p/driver"
    test "$(basename "$(readlink "$p/driver")")" = vfio-pci
    test -c /dev/kvm
    PYTHONDONTWRITEBYTECODE=1 python3 - "$repo/tools/vm" "$bdf" <<'PYTHON'
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from run_vfio_guest import bindable_members, validate_iommu_group

bdf = sys.argv[2]
devices = Path("/sys/bus/pci/devices")
members = [entry.name for entry in (devices / bdf / "iommu_group/devices").iterdir()]
transfer = bindable_members(bdf, validate_iommu_group(bdf, members))
if transfer != [bdf]:
    raise SystemExit(f"Expected one GPU endpoint for this run, would transfer {transfer}")
print(f"IOMMU members {sorted(members)}; transferring {transfer}")
PYTHON
}

pin_generation() {
    local token=${pair_token:-${P4_PAIR_TOKEN:-}} pin_lock tmp
    if [[ -z "$token" ]] || [[ ! $token =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "Missing or invalid P4 pair token: $token" >&2
        return 1
    fi
    mkdir -p "$guest/pins"
    pin_lock="$guest/pins/.$gen_id.lock"
    exec 7<>"$pin_lock"
    flock -x 7
    if [[ ! -e "$guest/pins/$gen_id.$token" ]]; then
        tmp=$(mktemp "$guest/pins/.$gen_id.$token.XXXXXX")
        printf 'P4_GENERATION=%s\nP4_PAIR_TOKEN=%s\n' "$gen_id" "$token" > "$tmp"
        mv "$tmp" "$guest/pins/$gen_id.$token"
    fi
    flock -u 7
    exec 7>&-
}

record_preflight() {
    local arm=${guest_mode#preflight-} token=${pair_token:-${P4_PAIR_TOKEN:-}} tmp
    if [[ -z "$token" ]] || [[ ! $token =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "Missing or invalid P4 pair token: $token" >&2
        return 1
    fi
    mkdir -p "$guest/preflights"
    tmp=$(mktemp "$guest/preflights/.$gen_id.$token.$arm.XXXXXX")
    printf 'P4_GENERATION=%s\nP4_INPUTS_SHA256=%s\nP4_PAIR_TOKEN=%s\nP4_PREFLIGHT_LOG=%s\n' \
        "$gen_id" "$inputs_digest" "$token" "$(basename "$log")" > "$tmp"
    mv "$tmp" "$guest/preflights/$gen_id.$token.$arm"
}

record_physical_run() {
    local token=${pair_token:-${P4_PAIR_TOKEN:-}} pin_lock pin_file tmp
    if [[ -z "$token" ]] || [[ ! $token =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "Missing or invalid P4 pair token: $token" >&2
        return 1
    fi
    mkdir -p "$guest/pins" "$guest/runs"
    pin_lock="$guest/pins/.$gen_id.lock"
    exec 7<>"$pin_lock"
    flock -x 7
    tmp=$(mktemp "$guest/runs/.$gen_id.$token.$guest_mode.XXXXXX")
    printf 'P4_GENERATION=%s\nP4_INPUTS_SHA256=%s\nP4_PAIR_TOKEN=%s\nP4_LOG=%s\n' \
        "$gen_id" "$inputs_digest" "$token" "$(basename "$log")" > "$tmp"
    mv "$tmp" "$guest/runs/$gen_id.$token.$guest_mode"
    if [[ -r "$guest/runs/$gen_id.$token.stock" ]] &&
        [[ -r "$guest/runs/$gen_id.$token.rust" ]]; then
        rm -f -- "$guest/runs/$gen_id.$token.stock" "$guest/runs/$gen_id.$token.rust"
        pin_file="$guest/pins/$gen_id.$token"
        if [[ "${P4_KEEP_PIN:-0}" != 1 ]] && [[ -r "$pin_file" ]] &&
            grep -Fxq "P4_GENERATION=$gen_id" "$pin_file" &&
            grep -Fxq "P4_PAIR_TOKEN=$token" "$pin_file"; then
            rm -f -- "$pin_file"
        fi
    fi
    flock -u 7
    exec 7>&-
}

is_readable_regular_file() {
    local file=$1 mode
    [[ ! -L "$file" ]] && [[ -f "$file" ]] && [[ -r "$file" ]] || return 1
    mode=$(stat -c '%a' "$file" 2>/dev/null || true)
    [[ -n "$mode" ]] && [[ "$mode" != "0" ]] && [[ "$mode" != "000" ]] && [[ "$mode" != "0000" ]]
}

read_kv_field() {
    local file=$1 key=$2 line
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" == "$key="* ]]; then
            printf '%s\n' "${line#"$key="}"
            return 0
        fi
    done < "$file"
    return 1
}

verify_private_dir() {
    local dir=$1 uid_expected mode_dec uid owner_mode
    uid_expected=$(id -u)
    if [[ -L "$dir" ]] || [[ ! -d "$dir" ]]; then
        echo "ABORT: host state path $dir must be a real directory (not a symlink)" >&2
        return 1
    fi
    uid=$(stat -c '%u' "$dir") || return 1
    owner_mode=$(stat -c '%a' "$dir") || return 1
    if [[ "$uid" != "$uid_expected" ]]; then
        echo "ABORT: host state directory $dir must be owned by uid $uid_expected (found uid=$uid)" >&2
        return 1
    fi
    mode_dec=$((8#$owner_mode))
    if (( (mode_dec & 0077) != 0 )); then
        echo "ABORT: host state directory $dir must have 0700 permissions (found mode=$owner_mode); fix with chmod 0700 $dir" >&2
        return 1
    fi
}

ensure_host_state_dir() {
    local parent real_parent parent_uid parent_mode parent_dec uid_expected lock_file lock_uid
    uid_expected=$(id -u)
    if [[ -L "$host_state" ]]; then
        echo "ABORT: host state path $host_state must not be a symlink" >&2
        return 1
    fi
    parent=$(dirname -- "$host_state")
    real_parent=$(readlink -f -- "$parent" 2>/dev/null || true)
    if [[ -z "$real_parent" ]] || [[ ! -d "$real_parent" ]]; then
        echo "ABORT: parent of host state path $host_state ($parent) must be an existing directory" >&2
        return 1
    fi
    parent_uid=$(stat -c '%u' "$real_parent") || return 1
    parent_mode=$(stat -c '%a' "$real_parent") || return 1
    parent_dec=$((8#$parent_mode))
    if [[ "$parent_uid" != "$uid_expected" ]] && [[ "$parent_uid" != 0 ]]; then
        echo "ABORT: parent directory $real_parent must be owned by root or uid $uid_expected (found uid=$parent_uid)" >&2
        return 1
    fi
    if (( (parent_dec & 0022) != 0 )) && (( (parent_dec & 01000) == 0 )); then
        echo "ABORT: parent directory $real_parent is writable by group/others without sticky bit (mode=$parent_mode)" >&2
        return 1
    fi
    if [[ ! -e "$host_state" ]]; then
        install -d -m 0700 "$host_state" || return 1
    fi
    verify_private_dir "$host_state" || return 1
    if [[ -L "$host_state/quarantine" ]]; then
        echo "ABORT: quarantine directory $host_state/quarantine must not be a symlink" >&2
        return 1
    fi
    if [[ ! -e "$host_state/quarantine" ]]; then
        install -d -m 0700 "$host_state/quarantine" || return 1
    fi
    verify_private_dir "$host_state/quarantine" || return 1
    lock_file="$host_state/ao-p4-guest.lock"
    if [[ -L "$lock_file" ]]; then
        echo "ABORT: host lock $lock_file must not be a symlink" >&2
        return 1
    fi
    if [[ -e "$lock_file" ]]; then
        if [[ ! -f "$lock_file" ]]; then
            echo "ABORT: host lock $lock_file must be a regular file" >&2
            return 1
        fi
        lock_uid=$(stat -c '%u' "$lock_file") || return 1
        if [[ "$lock_uid" != "$uid_expected" ]]; then
            echo "ABORT: host lock $lock_file must be owned by uid $uid_expected (found uid=$lock_uid)" >&2
            return 1
        fi
    else
        (umask 077 && : > "$lock_file") || return 1
    fi
}

validate_device_lock_file() {
    local bdf=$1 dev_lock=$2 uid_expected lock_uid
    uid_expected=$(id -u)
    if [[ -L "$dev_lock" ]]; then
        echo "ABORT: device lock $dev_lock must not be a symlink" >&2
        return 1
    fi
    if [[ -e "$dev_lock" ]]; then
        if [[ ! -f "$dev_lock" ]]; then
            echo "ABORT: device lock $dev_lock must be a regular file" >&2
            return 1
        fi
        lock_uid=$(stat -c '%u' "$dev_lock") || return 1
        if [[ "$lock_uid" != "$uid_expected" ]]; then
            echo "ABORT: device lock $dev_lock must be owned by uid $uid_expected (found uid=$lock_uid)" >&2
            return 1
        fi
    else
        (umask 077 && : > "$dev_lock") || return 1
    fi
}

acquire_device_lock() {
    local bdf=$1 dev_lock
    if [[ ! "$bdf" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]; then
        echo "Invalid PCI BDF: $bdf" >&2
        return 1
    fi
    dev_lock="$host_state/ao-p4-device.$bdf.lock"
    validate_device_lock_file "$bdf" "$dev_lock" || return 1
    if ! exec 6<>"$dev_lock"; then
        echo "ABORT: cannot open device lock $dev_lock for read/write" >&2
        return 1
    fi
    flock -n 6 || { exec 6>&-; echo "P4 device lock busy for $bdf" >&2; return 1; }
}

acquire_batch_device_lock() {
    local bdf=$1 dev_lock dev_fd
    if [[ ! "$bdf" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]; then
        echo "Invalid PCI BDF: $bdf" >&2
        return 1
    fi
    if [[ -n "${locked_bdfs[$bdf]+x}" ]]; then
        return 0
    fi
    dev_lock="$host_state/ao-p4-device.$bdf.lock"
    validate_device_lock_file "$bdf" "$dev_lock" || return 1
    if ! exec {dev_fd}<>"$dev_lock"; then
        echo "ABORT: cannot open device lock $dev_lock for read/write" >&2
        return 1
    fi
    if ! flock -n "$dev_fd"; then
        exec {dev_fd}>&-
        echo "P4 device lock busy for $bdf" >&2
        return 1
    fi
    locked_bdfs[$bdf]=$dev_fd
}

verify_preflights_passed() {
    local token=${pair_token:-${P4_PAIR_TOKEN:-}} arm receipt preflight_log
    if [[ -z "$token" ]] || [[ ! $token =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "Missing or invalid P4 pair token: $token" >&2
        return 1
    fi
    for arm in stock rust; do
        receipt="$guest/preflights/$gen_id.$token.$arm"
        if [[ ! -r "$receipt" ]]; then
            echo "ABORT: missing $arm preflight receipt for generation $gen_id and pair token $token; run tests/p4/run_matched_guest.sh --generation $gen_id --pair-token $token cuda-preflight-$arm" >&2
            return 1
        fi
        if ! grep -Fxq "P4_GENERATION=$gen_id" "$receipt" ||
            ! grep -Fxq "P4_INPUTS_SHA256=$inputs_digest" "$receipt" ||
            ! grep -Fxq "P4_PAIR_TOKEN=$token" "$receipt"; then
            echo "ABORT: preflight receipt $receipt does not match generation $gen_id and pair token $token" >&2
            return 1
        fi
        preflight_log=$(read_kv_field "$receipt" P4_PREFLIGHT_LOG 2>/dev/null || true)
        if [[ -z "$preflight_log" ]] || [[ "$preflight_log" == */* ]] ||
            [[ ! -r "$guest/log/$preflight_log" ]]; then
            echo "ABORT: missing preflight log for generation $gen_id ($arm)" >&2
            return 1
        fi
        if ! grep -Eq $'^P4_GENERATION='"$gen_id"$'\r?$' "$guest/log/$preflight_log" ||
            ! grep -Eq $'^P4_PREFLIGHT_PASS\r?$' "$guest/log/$preflight_log" ||
            ! grep -Eq $'^P4_TEARDOWN_EXIT=0\r?$' "$guest/log/$preflight_log" ||
            ! grep -Eq $'^P4_GUEST_EXIT=0\r?$' "$guest/log/$preflight_log" ||
            ! grep -Eq $'^P4_QEMU_EXIT=0\r?$' "$guest/log/$preflight_log"; then
            echo "ABORT: preflight log $guest/log/$preflight_log did not pass cleanly for generation $gen_id" >&2
            return 1
        fi
    done
}

quarantine_path() {
    printf '%s/quarantine/%s' "$host_state" "$1"
}

legacy_quarantine_path() {
    printf '%s/quarantine/%s' "$legacy" "$1"
}

phys_dir_path() {
    local dir=$1 out
    out=$(CDPATH='' cd -P -- "$dir" && pwd -P && printf x) || return 1
    out=${out%$'\nx'}
    if [[ "$out" == *$'\n'* ]]; then
        echo "ABORT: physical path must not contain a newline" >&2
        return 1
    fi
    printf '%s' "$out"
}

phys_dir_path_if_exists() {
    local dir=$1
    [[ -d "$dir" ]] || return 0
    phys_dir_path "$dir"
}

canonical_log_path() {
    local p=$1 dir base resolved_dir
    if [[ "$p" == *$'\n'* ]]; then
        echo "ABORT: log path must not contain a newline" >&2
        return 1
    fi
    if [[ "$p" == */* ]]; then
        dir=$(dirname -- "$p")
        base=$(basename -- "$p")
        if [[ "$p" == */ ]] || [[ "$base" == "." ]] || [[ "$base" == ".." ]]; then
            if resolved_dir=$(realpath -ms -- "$p" 2>/dev/null && printf x); then
                resolved_dir=${resolved_dir%$'\nx'}
            else
                resolved_dir=$p
            fi
            if [[ "$resolved_dir" == *$'\n'* ]]; then
                echo "ABORT: resolved log path must not contain a newline" >&2
                return 1
            fi
            printf '%s' "$resolved_dir"
            return 0
        fi
        if resolved_dir=$(realpath -m -- "$dir" 2>/dev/null && printf x); then
            resolved_dir=${resolved_dir%$'\nx'}
        elif resolved_dir=$(readlink -f -- "$dir" 2>/dev/null && printf x); then
            resolved_dir=${resolved_dir%$'\nx'}
        else
            resolved_dir=$dir
        fi
        if [[ "$resolved_dir" == *$'\n'* ]]; then
            echo "ABORT: resolved log directory must not contain a newline" >&2
            return 1
        fi
        if [[ "$resolved_dir" == "/" ]]; then
            printf '/%s' "$base"
        else
            printf '%s/%s' "$resolved_dir" "$base"
        fi
    else
        printf '%s' "$p"
    fi
}

log_paths_equivalent() {
    local a=$1 b=$2 ca cb
    if [[ -L "$a" ]] || [[ -L "$b" ]]; then
        return 1
    fi
    if [[ "$a" == */* ]] && [[ "$b" == */* ]]; then
        ca=$(canonical_log_path "$a") || return 1
        cb=$(canonical_log_path "$b") || return 1
        [[ "$ca" == "$cb" ]]
        return $?
    fi
    [[ "$a" == "$b" ]]
}

is_queue_gate_file() {
    local qfile=$1
    [[ -f "$qfile" ]] && [[ ! -L "$qfile" ]] && [[ -r "$qfile" ]] &&
        [[ "$(read_kv_field "$qfile" P4_STATUS 2>/dev/null || true)" == "queued_reconcile_required" ]]
}

quarantine_record_hash() {
    printf '%s\n%s\n%s\n%s\n%s\n%s\n%s\n%s\n%s\n' \
        "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" |
        sha256sum | cut -d ' ' -f1
}

quarantine_record_id() {
    local qfile=$1 fallback_bdf=${2:-unknown}
    local f_status f_bdf f_mode f_gen f_token f_log f_boot f_ts f_reason
    [[ -f "$qfile" ]] && [[ ! -L "$qfile" ]] && [[ -r "$qfile" ]] || return 1
    f_status=$(read_kv_field "$qfile" P4_STATUS 2>/dev/null || true)
    f_bdf=$(read_kv_field "$qfile" P4_HOST_BDF 2>/dev/null || true)
    f_mode=$(read_kv_field "$qfile" P4_MODE 2>/dev/null || true)
    f_gen=$(read_kv_field "$qfile" P4_GENERATION 2>/dev/null || true)
    f_token=$(read_kv_field "$qfile" P4_PAIR_TOKEN 2>/dev/null || true)
    f_log=$(read_kv_field "$qfile" P4_LOG 2>/dev/null || true)
    f_boot=$(read_kv_field "$qfile" P4_BOOT_ID 2>/dev/null || true)
    f_ts=$(read_kv_field "$qfile" P4_RECORDED_AT 2>/dev/null || true)
    f_reason=$(read_kv_field "$qfile" P4_REASON 2>/dev/null || true)
    [[ -n "$f_status" ]] || f_status=unresolved_teardown
    [[ -n "$f_bdf" ]] || f_bdf=$fallback_bdf
    [[ -n "$f_mode" ]] || f_mode=unknown
    [[ -n "$f_gen" ]] || f_gen=unknown
    [[ -n "$f_token" ]] || f_token=unknown
    [[ -n "$f_log" ]] || return 1
    quarantine_record_hash "$f_status" "$f_bdf" "$f_mode" "$f_gen" "$f_token" "$f_log" "$f_boot" "$f_ts" "$f_reason"
}

records_share_ack_path() {
    local a=$1 b=$2
    if [[ "$a" == */* ]] && [[ "$b" == */* ]]; then
        log_paths_equivalent "$a" "$b"
        return $?
    elif [[ "$a" != */* ]] && [[ "$b" != */* ]]; then
        [[ "$a" == "$b" ]]
        return $?
    fi
    return 1
}

records_conflict_ack_path() {
    local active_log=$1 receipt_log=$2
    records_share_ack_path "$active_log" "$receipt_log" ||
        { [[ "$receipt_log" == */* ]] && [[ "$active_log" != */* ]] && [[ "$(basename -- "$receipt_log")" == "$active_log" ]]; }
}

completed_receipt_conflicts_with_log() {
    local receipt_file=$1 qlog=$2
    local r_status r_synced r_ack_log
    [[ -f "$receipt_file" ]] && [[ ! -L "$receipt_file" ]] && [[ -r "$receipt_file" ]] || return 1
    r_status=$(read_kv_field "$receipt_file" P4_ACK_STATUS 2>/dev/null || true)
    r_synced=$(read_kv_field "$receipt_file" P4_ACK_DIR_SYNCED 2>/dev/null || true)
    r_ack_log=$(read_kv_field "$receipt_file" P4_ACK_LOG 2>/dev/null || true)
    [[ "$r_synced" == "1" ]] && [[ "$r_status" == "committed" ]] && [[ -n "$r_ack_log" ]] || return 1
    records_conflict_ack_path "$qlog" "$r_ack_log"
}

is_log_shared_in_files() {
    local target_log=$1
    shift
    local f rec_log count=0
    [[ -n "$target_log" ]] || return 1
    for f in "$@"; do
        [[ -f "$f" ]] && [[ ! -L "$f" ]] && [[ -r "$f" ]] || continue
        rec_log=$(read_kv_field "$f" P4_LOG 2>/dev/null || true)
        [[ -n "$rec_log" ]] || continue
        if records_share_ack_path "$target_log" "$rec_log" ||
            { [[ "$target_log" == */* ]] && [[ "$rec_log" != */* ]] && [[ "$(basename -- "$target_log")" == "$rec_log" ]]; } ||
            { [[ "$target_log" != */* ]] && [[ "$rec_log" == */* ]] && [[ "$(basename -- "$rec_log")" == "$target_log" ]]; }; then
            count=$((count + 1))
        fi
    done
    [[ "$count" -gt 1 ]]
}

is_basename_ambiguous_in_files() {
    local target_base=$1
    shift
    local f rec_log count=0
    [[ "$target_base" != */* ]] || return 1
    for f in "$@"; do
        [[ -f "$f" ]] && [[ ! -L "$f" ]] && [[ -r "$f" ]] || continue
        rec_log=$(read_kv_field "$f" P4_LOG 2>/dev/null || true)
        [[ -n "$rec_log" ]] || continue
        if [[ "$(basename -- "$rec_log")" == "$target_base" ]]; then
            count=$((count + 1))
        fi
    done
    [[ "$count" -gt 1 ]]
}

resolve_queue_head() {
    local bdf=$1 qfile=$2 head_name
    local -a pending_files=()
    shopt -s nullglob
    pending_files=("$host_state/quarantine/$bdf.pending."*)
    shopt -u nullglob
    # Exclude *.clearing files from normal pending glob matches.
    local -a active_pending=()
    local pf
    for pf in "${pending_files[@]}"; do
        [[ "$pf" == *.clearing ]] || active_pending+=("$pf")
    done
    if is_queue_gate_file "$qfile"; then
        head_name=$(read_kv_field "$qfile" P4_HEAD_PENDING 2>/dev/null || true)
        if [[ -n "$head_name" ]] && [[ "$head_name" != */* ]]; then
            if [[ -f "$host_state/quarantine/$head_name" ]] && [[ ! -L "$host_state/quarantine/$head_name" ]]; then
                printf '%s' "$host_state/quarantine/$head_name"
                return 0
            fi
            if [[ -f "$host_state/quarantine/${head_name}.clearing" ]] && [[ ! -L "$host_state/quarantine/${head_name}.clearing" ]]; then
                printf '%s' "$host_state/quarantine/${head_name}.clearing"
                return 0
            fi
        fi
    fi
    if [[ ${#active_pending[@]} -gt 0 ]]; then
        printf '%s' "${active_pending[0]}"
        return 0
    fi
    return 1
}

records_equivalent_files() {
    local ref_file=$1 cand_file=$2
    local r_status r_bdf r_mode r_gen r_token r_log r_reason r_boot r_ts
    [[ -f "$ref_file" ]] && [[ ! -L "$ref_file" ]] && [[ -r "$ref_file" ]] || return 1
    r_status=$(read_kv_field "$ref_file" P4_STATUS 2>/dev/null || true)
    r_bdf=$(read_kv_field "$ref_file" P4_HOST_BDF 2>/dev/null || true)
    r_mode=$(read_kv_field "$ref_file" P4_MODE 2>/dev/null || true)
    r_gen=$(read_kv_field "$ref_file" P4_GENERATION 2>/dev/null || true)
    r_token=$(read_kv_field "$ref_file" P4_PAIR_TOKEN 2>/dev/null || true)
    r_log=$(read_kv_field "$ref_file" P4_LOG 2>/dev/null || true)
    r_reason=$(read_kv_field "$ref_file" P4_REASON 2>/dev/null || true)
    r_boot=$(read_kv_field "$ref_file" P4_BOOT_ID 2>/dev/null || true)
    r_ts=$(read_kv_field "$ref_file" P4_RECORDED_AT 2>/dev/null || true)
    [[ -n "$r_status" ]] || r_status=unresolved_teardown
    [[ -n "$r_mode" ]] || r_mode=unknown
    [[ -n "$r_gen" ]] || r_gen=unknown
    [[ -n "$r_token" ]] || r_token=unknown
    [[ -n "$r_bdf" ]] || return 1
    [[ -n "$r_log" ]] || return 1
    quarantine_record_matches "$cand_file" "$r_status" "$r_bdf" "$r_mode" "$r_gen" "$r_token" "$r_log" "$r_reason" "$r_boot" "$r_ts"
}

collect_bdf_queue_files() {
    local bdf=$1 qfile=$2 pf head_file=
    local -a raw_pending=() files=()
    shopt -s nullglob
    raw_pending=("$host_state/quarantine/$bdf.pending."*)
    shopt -u nullglob
    if is_queue_gate_file "$qfile"; then
        head_file=$(resolve_queue_head "$bdf" "$qfile" 2>/dev/null || true)
    elif [[ -f "$qfile" ]] && [[ ! -L "$qfile" ]]; then
        local dup_primary=0
        for pf in "${raw_pending[@]}"; do
            [[ "$pf" == *.clearing ]] && continue
            if records_equivalent_files "$qfile" "$pf"; then
                dup_primary=1
                break
            fi
        done
        [[ "$dup_primary" -eq 1 ]] || files+=("$qfile")
    fi
    for pf in "${raw_pending[@]}"; do
        [[ "$pf" == *.clearing ]] || files+=("$pf")
    done
    if [[ -n "$head_file" ]] && [[ "$head_file" == *.clearing ]] && [[ -f "$head_file" ]] && [[ ! -L "$head_file" ]]; then
        files+=("$head_file")
    fi
    [[ ${#files[@]} -eq 0 ]] || printf '%s\n' "${files[@]}"
}

print_next_ack_hint() {
    local bdf=$1 next_log=$2 next_record_id=${3:-} quoted_next_log
    [[ -n "$next_log" ]] || return 0
    printf -v quoted_next_log '%q' "$next_log"
    if [[ -n "$next_record_id" ]]; then
        printf 'Inspect %s, verify host health and vfio-pci binding, then clear with:\n  tests/p4/run_matched_guest.sh --clear-quarantine %s --ack-log %s --record-id %s\n' \
            "$next_log" "$bdf" "$quoted_next_log" "$next_record_id"
    else
        printf 'Inspect %s, verify host health and vfio-pci binding, then clear with:\n  tests/p4/run_matched_guest.sh --clear-quarantine %s --ack-log %s\n' \
            "$next_log" "$bdf" "$quoted_next_log"
    fi
}

print_followup_ack_hint() {
    local bdf=$1 qfile=$2 next_log=$3 next_record_id=${4:-} ack_log=${5:-}
    local hint_id=
    local -a queue_files=()
    [[ -n "$next_log" ]] || return 0
    mapfile -t queue_files < <(collect_bdf_queue_files "$bdf" "$qfile")
    if [[ -n "$next_record_id" ]] && is_basename_ambiguous_in_files "$next_log" "${queue_files[@]}"; then
        printf 'Legacy basename P4_LOG (%s) collides with another queued record; verify the original absolute log path on disk for P4_RECORD_ID=%s and clear with:\n' \
            "$next_log" "$next_record_id"
        printf '  tests/p4/run_matched_guest.sh --clear-quarantine %s --ack-log <verified-absolute-log-path> --record-id %s\n' \
            "$bdf" "$next_record_id"
        return 0
    fi
    if [[ -n "$next_record_id" ]] &&
        { is_log_shared_in_files "$next_log" "${queue_files[@]}" ||
            { [[ -n "$ack_log" ]] && records_conflict_ack_path "$next_log" "$ack_log"; }; }; then
        hint_id=$next_record_id
    fi
    print_next_ack_hint "$bdf" "$next_log" "$hint_id"
}

print_quarantine_clear_hint() {
    local bdf=$1 qlog=$2 head_id=$3 receipt_file=$4 mode=$5
    shift 5
    local quoted_qlog
    [[ -n "$qlog" ]] || return 0
    if [[ "$mode" != "retry" ]] && is_basename_ambiguous_in_files "$qlog" "$@"; then
        echo "Legacy basename P4_LOG ($qlog) collides with another queued record; verify the original absolute log path on disk for P4_RECORD_ID=$head_id and clear with:" >&2
        echo "  tests/p4/run_matched_guest.sh --clear-quarantine $bdf --ack-log <verified-absolute-log-path> --record-id $head_id" >&2
        return 0
    fi
    if [[ "$qlog" == */* ]]; then
        echo "Inspect $qlog, verify host health and vfio-pci binding, then ${mode} with:" >&2
    else
        echo "Inspect $guest/log/$qlog, verify host health and vfio-pci binding, then ${mode} with:" >&2
    fi
    printf -v quoted_qlog '%q' "$qlog"
    if [[ -n "$head_id" ]] && { [[ "$mode" == "retry clearance" ]] || completed_receipt_conflicts_with_log "$receipt_file" "$qlog" || is_log_shared_in_files "$qlog" "$@"; }; then
        echo "  tests/p4/run_matched_guest.sh --clear-quarantine $bdf --ack-log $quoted_qlog --record-id $head_id" >&2
    else
        echo "  tests/p4/run_matched_guest.sh --clear-quarantine $bdf --ack-log $quoted_qlog" >&2
    fi
}

check_device_quarantine() {
    local bdf=$1 qfile legacy_qfile transition_file committed_file receipt_file qlog quoted_qlog pfile head_file pf head_id
    local r_status r_synced r_ack_log
    local -a raw_pending=() pending_files=() distinct_pending=()
    qfile=$(quarantine_path "$bdf")
    transition_file="$host_state/quarantine/.$bdf.ack-transition"
    committed_file="$host_state/quarantine/.$bdf.ack-committed"
    receipt_file="$host_state/quarantine/.$bdf.ack-receipt"
    shopt -s nullglob
    raw_pending=("$host_state/quarantine/$bdf.pending."*)
    shopt -u nullglob
    for pf in "${raw_pending[@]}"; do
        [[ "$pf" == *.clearing ]] || pending_files+=("$pf")
    done
    if [[ -e "$committed_file" ]] || [[ -L "$committed_file" ]]; then
        qlog=$(read_kv_field "$committed_file" P4_ACK_LOG 2>/dev/null || true)
        head_id=$(read_kv_field "$committed_file" P4_ACK_RECORD_ID 2>/dev/null || true)
        echo "ABORT: device $bdf has an un-flushed quarantine clearance transition ($committed_file):" >&2
        cat "$committed_file" >&2 || true
        print_quarantine_clear_hint "$bdf" "$qlog" "$head_id" "$receipt_file" "retry clearance"
        echo "Keep $bdf out of tools/vm/run_vfio_guest.py and other VFIO launchers until clearance completes." >&2
        return 1
    fi
    if [[ -L "$receipt_file" ]]; then
        echo "ABORT: quarantine completion receipt $receipt_file must not be a symlink" >&2
        return 1
    fi
    if [[ -e "$receipt_file" ]]; then
        if ! is_readable_regular_file "$receipt_file"; then
            echo "ABORT: cannot read quarantine completion receipt $receipt_file" >&2
            return 1
        fi
        r_status=$(read_kv_field "$receipt_file" P4_ACK_STATUS 2>/dev/null || true)
        r_synced=$(read_kv_field "$receipt_file" P4_ACK_DIR_SYNCED 2>/dev/null || true)
        r_ack_log=$(read_kv_field "$receipt_file" P4_ACK_LOG 2>/dev/null || true)
        head_id=$(read_kv_field "$receipt_file" P4_ACK_RECORD_ID 2>/dev/null || true)
        if [[ "$r_synced" != "1" ]] || [[ "$r_status" != "committed" ]]; then
            echo "ABORT: device $bdf has an un-flushed quarantine clearance receipt ($receipt_file):" >&2
            cat "$receipt_file" >&2 || true
            print_quarantine_clear_hint "$bdf" "$r_ack_log" "$head_id" "$receipt_file" "retry clearance"
            echo "Keep $bdf out of tools/vm/run_vfio_guest.py and other VFIO launchers until clearance completes." >&2
            return 1
        fi
    fi
    if [[ -e "$transition_file" ]] || [[ -L "$transition_file" ]]; then
        qlog=$(read_kv_field "$transition_file" P4_ACK_LOG 2>/dev/null || true)
        head_id=$(read_kv_field "$transition_file" P4_ACK_RECORD_ID 2>/dev/null || true)
        echo "ABORT: device $bdf has an un-flushed quarantine clearance transition ($transition_file):" >&2
        cat "$transition_file" >&2 || true
        print_quarantine_clear_hint "$bdf" "$qlog" "$head_id" "$receipt_file" "retry clearance"
        echo "Keep $bdf out of tools/vm/run_vfio_guest.py and other VFIO launchers until clearance completes." >&2
        return 1
    fi
    if is_queue_gate_file "$qfile"; then
        if ! head_file=$(resolve_queue_head "$bdf" "$qfile"); then
            echo "ABORT: device $bdf has queue-gate marker $qfile with no pending records; inspect $host_state/quarantine" >&2
            cat "$qfile" >&2 || true
            return 1
        fi
        qlog=$(read_kv_field "$head_file" P4_LOG 2>/dev/null || true)
        head_id=$(quarantine_record_id "$head_file" "$bdf" 2>/dev/null || true)
        echo "ABORT: device $bdf has queued unresolved quarantine records (${#pending_files[@]} pending; gate $qfile, active $head_file):" >&2
        cat "$head_file" >&2 || true
        local -a ambiguity_files=("${pending_files[@]}")
        [[ "$head_file" != *.clearing ]] || ambiguity_files+=("$head_file")
        print_quarantine_clear_hint "$bdf" "$qlog" "$head_id" "$receipt_file" "clear" "${ambiguity_files[@]}"
        echo "Keep $bdf out of tools/vm/run_vfio_guest.py and other VFIO launchers until clearance completes." >&2
        return 1
    fi
    if [[ -e "$qfile" ]] || [[ -L "$qfile" ]]; then
        qlog=$(read_kv_field "$qfile" P4_LOG 2>/dev/null || true)
        head_id=$(quarantine_record_id "$qfile" "$bdf" 2>/dev/null || true)
        for pf in "${pending_files[@]}"; do
            if ! records_equivalent_files "$qfile" "$pf"; then
                distinct_pending+=("$pf")
            fi
        done
        echo "ABORT: device $bdf is quarantined due to an unresolved teardown or interrupted run ($qfile):" >&2
        cat "$qfile" >&2 || true
        if [[ ${#distinct_pending[@]} -gt 0 ]]; then
            echo "Additional queued quarantine markers (${#distinct_pending[@]}) remain for $bdf and will require sequential acknowledgment after clearing $qfile." >&2
        fi
        print_quarantine_clear_hint "$bdf" "$qlog" "$head_id" "$receipt_file" "clear" "$qfile" "${distinct_pending[@]}"
        echo "Keep $bdf out of tools/vm/run_vfio_guest.py and other VFIO launchers until clearance completes." >&2
        return 1
    fi
    if [[ ${#pending_files[@]} -gt 0 ]]; then
        pfile=${pending_files[0]}
        qlog=$(read_kv_field "$pfile" P4_LOG 2>/dev/null || true)
        head_id=$(quarantine_record_id "$pfile" "$bdf" 2>/dev/null || true)
        echo "ABORT: device $bdf has queued unresolved quarantine marker ($pfile):" >&2
        cat "$pfile" >&2 || true
        print_quarantine_clear_hint "$bdf" "$qlog" "$head_id" "$receipt_file" "clear" "${pending_files[@]}"
        echo "Keep $bdf out of tools/vm/run_vfio_guest.py and other VFIO launchers until clearance completes." >&2
        return 1
    fi
    legacy_qfile=$(legacy_quarantine_path "$bdf")
    if [[ -e "$legacy_qfile" ]] || [[ -L "$legacy_qfile" ]]; then
        qlog=$(read_kv_field "$legacy_qfile" P4_LOG 2>/dev/null || true)
        echo "ABORT: legacy quarantine marker exists for $bdf at $legacy_qfile:" >&2
        cat "$legacy_qfile" >&2 || true
        echo "Carry it forward to $qfile before resuming physical runs:" >&2
        echo "  tests/p4/run_matched_guest.sh --migrate-legacy-quarantine" >&2
        if [[ -n "$qlog" ]]; then
            if [[ "$qlog" != */* ]]; then
                qlog="$guest/log/$qlog"
            fi
            printf -v quoted_qlog '%q' "$qlog"
            echo "Then inspect $qlog, verify host health and vfio-pci binding, and clear with:" >&2
            echo "  tests/p4/run_matched_guest.sh --clear-quarantine $bdf --ack-log $quoted_qlog" >&2
        fi
        echo "Keep $bdf out of tools/vm/run_vfio_guest.py and other VFIO launchers until migration and clearance complete." >&2
        return 1
    fi
    shopt -s nullglob
    local -a retire_journals=("$host_state/quarantine/.$bdf.legacy-retire."*)
    shopt -u nullglob
    for rj in "${retire_journals[@]}"; do
        local r_source r_dir r_marker quoted_src
        r_source=$(read_kv_field "$rj" P4_LEGACY_SOURCE 2>/dev/null || true)
        r_dir=$(read_kv_field "$rj" P4_LEGACY_DIR 2>/dev/null || true)
        r_marker=$(read_kv_field "$rj" P4_LEGACY_MARKER 2>/dev/null || true)
        echo "ABORT: device $bdf has an un-flushed legacy quarantine retirement ($rj):" >&2
        cat "$rj" >&2 || true
        echo "Finish legacy retirement before resuming physical runs:" >&2
        if [[ -n "$r_marker" ]] && { [[ -e "$r_marker" ]] || [[ -L "$r_marker" ]]; } && [[ -n "${r_source:-$r_dir}" ]]; then
            printf -v quoted_src '%q' "${r_source:-$r_dir}"
            echo "  tests/p4/run_matched_guest.sh --migrate-legacy-quarantine $quoted_src" >&2
        else
            echo "  tests/p4/run_matched_guest.sh --migrate-legacy-quarantine" >&2
        fi
        echo "Keep $bdf out of tools/vm/run_vfio_guest.py and other VFIO launchers until migration and clearance complete." >&2
        return 1
    done
}

stage_queue_gate_file() {
    local tmp=$1 bdf=$2 head_pending=$3 pending_count=$4
    local head_log head_base
    head_base=$(basename -- "$head_pending")
    head_base=${head_base%.clearing}
    head_log=$(read_kv_field "$head_pending" P4_LOG 2>/dev/null || true)
    if ! {
        printf 'P4_STATUS=queued_reconcile_required\n' &&
        printf 'P4_HOST_BDF=%s\n' "$bdf" &&
        printf 'P4_QUEUE_FORMAT=2\n' &&
        printf 'P4_PENDING_COUNT=%s\n' "$pending_count" &&
        printf 'P4_HEAD_PENDING=%s\n' "$head_base" &&
        printf 'P4_HEAD_LOG=%s\n' "${head_log:-unknown}" &&
        printf 'P4_REASON=Multiple queued quarantine records require the queue-aware launcher (--clear-quarantine) to reconcile\n'
    } > "$tmp" || ! chmod 0600 "$tmp" || ! sync -f "$tmp"; then
        return 1
    fi
}

write_queue_gate_file() {
    local dest=$1 bdf=$2 head_pending=$3 pending_count=$4
    local tmp
    ensure_host_state_dir || return 1
    if [[ -L "$dest" ]]; then
        echo "ABORT: quarantine marker $dest must not be a symlink" >&2
        return 1
    fi
    tmp=$(umask 077 && mktemp "$host_state/quarantine/.$bdf.gate.XXXXXX") || return 1
    if ! stage_queue_gate_file "$tmp" "$bdf" "$head_pending" "$pending_count"; then
        rm -f -- "$tmp"
        return 1
    fi
    if ! mv -f -- "$tmp" "$dest"; then
        rm -f -- "$tmp"
        return 1
    fi
    if ! sync -f "$dest"; then
        echo "ABORT: failed to flush queue-gate marker $dest to durable storage" >&2
        return 1
    fi
}

stage_quarantine_copy() {
    local src=$1 tmp=$2
    if ! cp -f -- "$src" "$tmp" || [[ ! -s "$tmp" ]] || ! chmod 0600 "$tmp" || ! sync -f "$tmp"; then
        return 1
    fi
}

write_quarantine_file() {
    local dest=$1 status=$2 bdf=$3 mode_val=$4 gen_val=$5 token_val=$6 log_ref=$7 reason=${8:-}
    local boot_id=${9:-} ts=${10:-}
    local tmp
    ensure_host_state_dir || return 1
    if [[ -L "$dest" ]]; then
        echo "ABORT: quarantine marker $dest must not be a symlink" >&2
        return 1
    fi
    [[ -n "$boot_id" ]] || boot_id=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null || echo unknown)
    [[ -n "$ts" ]] || ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    tmp=$(umask 077 && mktemp "$host_state/quarantine/.$bdf.XXXXXX") || return 1
    if ! {
        printf 'P4_STATUS=%s\n' "$status" &&
        printf 'P4_HOST_BDF=%s\n' "$bdf" &&
        printf 'P4_MODE=%s\n' "$mode_val" &&
        printf 'P4_GENERATION=%s\n' "$gen_val" &&
        printf 'P4_PAIR_TOKEN=%s\n' "$token_val" &&
        printf 'P4_LOG=%s\n' "$log_ref" &&
        printf 'P4_BOOT_ID=%s\n' "$boot_id" &&
        printf 'P4_RECORDED_AT=%s\n' "$ts" &&
        { [[ -z "$reason" ]] || printf 'P4_REASON=%s\n' "$reason"; }
    } > "$tmp" || ! chmod 0600 "$tmp"; then
        rm -f -- "$tmp"
        return 1
    fi
    if ! mv -f -- "$tmp" "$dest"; then
        rm -f -- "$tmp"
        return 1
    fi
    if ! sync -f "$dest"; then
        echo "ABORT: failed to flush quarantine marker $dest to durable storage" >&2
        return 1
    fi
}

write_device_quarantine() {
    local bdf=$1 status=$2 mode_val=$3 gen_val=$4 token_val=$5 log_ref=$6 reason=${7:-}
    local boot_id=${8:-} ts=${9:-}
    write_quarantine_file "$(quarantine_path "$bdf")" "$status" "$bdf" "$mode_val" "$gen_val" "$token_val" "$log_ref" "$reason" "$boot_id" "$ts"
}

arm_device_quarantine() {
    local bdf=$1 mode_val=$2 gen_val=$3 token_val=$4 log_ref=$5
    if [[ -L "$log_ref" ]]; then
        echo "ABORT: log path $log_ref must not be a symlink" >&2
        return 1
    fi
    if [[ "$log_ref" == */* ]]; then
        log_ref=$(canonical_log_path "$log_ref") || return 1
    fi
    write_device_quarantine "$bdf" in_flight "$mode_val" "$gen_val" "$token_val" "$log_ref" "attached to guest"
}

mark_quarantine_unresolved() {
    local bdf=$1 reason=$2 qfile mode_val gen_val token_val log_ref
    qfile=$(quarantine_path "$bdf")
    mode_val=$(read_kv_field "$qfile" P4_MODE 2>/dev/null || true)
    gen_val=$(read_kv_field "$qfile" P4_GENERATION 2>/dev/null || true)
    token_val=$(read_kv_field "$qfile" P4_PAIR_TOKEN 2>/dev/null || true)
    log_ref=$(read_kv_field "$qfile" P4_LOG 2>/dev/null || true)
    [[ -n "$mode_val" ]] || mode_val=${mode:-unknown}
    [[ -n "$gen_val" ]] || gen_val=${gen_id:-unknown}
    [[ -n "$token_val" ]] || token_val=${pair_token:-unknown}
    [[ -n "$log_ref" ]] || log_ref=${log:-unknown}
    write_device_quarantine "$bdf" unresolved_teardown "$mode_val" "$gen_val" "$token_val" "$log_ref" "$reason"
}

release_in_flight_quarantine() {
    local bdf=$1 expected_log=$2 qfile recorded_log
    qfile=$(quarantine_path "$bdf")
    [[ -e "$qfile" ]] || [[ -L "$qfile" ]] || return 0
    if [[ -L "$qfile" ]]; then
        echo "ABORT: quarantine marker $qfile must not be a symlink" >&2
        return 1
    fi
    if [[ ! -f "$qfile" ]]; then
        echo "ABORT: quarantine marker $qfile must be a regular file" >&2
        return 1
    fi
    if [[ ! -r "$qfile" ]]; then
        echo "ABORT: cannot read quarantine marker $qfile" >&2
        return 1
    fi
    recorded_log=$(read_kv_field "$qfile" P4_LOG 2>/dev/null || true)
    if [[ -z "$recorded_log" ]]; then
        echo "ABORT: missing P4_LOG in $qfile" >&2
        return 1
    fi
    if [[ "$recorded_log" != "$expected_log" ]] &&
        ! log_paths_equivalent "$recorded_log" "$expected_log" &&
        ! { [[ "$recorded_log" != */* ]] && [[ "$recorded_log" == "$(basename -- "$expected_log")" ]]; }; then
        echo "ABORT: quarantine log mismatch for $bdf (expected $expected_log, found $recorded_log)" >&2
        return 1
    fi
    rm -f -- "$qfile"
}

fence_legacy_launcher() {
    local legacy_dir=$1 legacy_lock tmp_fence
    legacy_lock="$legacy_dir/ao-p4-guest.lock"
    if [[ -L "$legacy_lock" ]]; then
        echo "ABORT: legacy lock $legacy_lock must not be a symlink" >&2
        return 1
    fi
    if [[ -d "$legacy_lock" ]]; then
        return 0
    fi
    if [[ -e "$legacy_lock" ]] && [[ ! -f "$legacy_lock" ]]; then
        echo "ABORT: legacy lock $legacy_lock must be a regular file or fenced directory" >&2
        return 1
    fi
    if ! exec 8<>"$legacy_lock"; then
        echo "ABORT: cannot open legacy lock $legacy_lock" >&2
        return 1
    fi
    if ! flock -n -x 8; then
        exec 8>&-
        echo "ABORT: legacy launcher is active on $legacy_lock; wait for legacy runs to finish before migrating" >&2
        return 1
    fi
    tmp_fence=$(mktemp -d "$legacy_dir/.ao-p4-guest.lock.fenced.XXXXXX") || {
        exec 8>&-
        return 1
    }
    if ! printf 'Fenced after migrating legacy quarantine to %s\n' "$host_state" > "$tmp_fence/README" ||
        ! chmod 0700 "$tmp_fence"; then
        rm -rf -- "$tmp_fence"
        exec 8>&-
        return 1
    fi
    rm -f -- "$legacy_lock"
    if ! mv -T -- "$tmp_fence" "$legacy_lock"; then
        rm -rf -- "$tmp_fence"
        exec 8>&-
        echo "ABORT: failed to fence legacy lock $legacy_lock (concurrent legacy launcher?)" >&2
        return 1
    fi
    exec 8>&-
}

quarantine_record_matches() {
    local qfile=$1 status_val=$2 bdf=$3 mode_val=$4 gen_val=$5 token_val=$6 log_ref=$7 reason_val=$8 boot_val=$9 ts_val=${10}
    local f_status f_bdf f_mode f_gen f_token f_log f_reason f_boot f_ts
    [[ -f "$qfile" ]] && [[ ! -L "$qfile" ]] && [[ -r "$qfile" ]] || return 1
    f_status=$(read_kv_field "$qfile" P4_STATUS 2>/dev/null || true)
    f_bdf=$(read_kv_field "$qfile" P4_HOST_BDF 2>/dev/null || true)
    f_mode=$(read_kv_field "$qfile" P4_MODE 2>/dev/null || true)
    f_gen=$(read_kv_field "$qfile" P4_GENERATION 2>/dev/null || true)
    f_token=$(read_kv_field "$qfile" P4_PAIR_TOKEN 2>/dev/null || true)
    f_log=$(read_kv_field "$qfile" P4_LOG 2>/dev/null || true)
    f_reason=$(read_kv_field "$qfile" P4_REASON 2>/dev/null || true)
    f_boot=$(read_kv_field "$qfile" P4_BOOT_ID 2>/dev/null || true)
    f_ts=$(read_kv_field "$qfile" P4_RECORDED_AT 2>/dev/null || true)
    [[ "$f_status" == "$status_val" ]] || return 1
    [[ "$f_bdf" == "$bdf" ]] || return 1
    [[ "$f_mode" == "$mode_val" ]] || return 1
    [[ "$f_gen" == "$gen_val" ]] || return 1
    [[ "$f_token" == "$token_val" ]] || return 1
    log_paths_equivalent "$f_log" "$log_ref" || return 1
    [[ "$f_reason" == "$reason_val" ]] || return 1
    if [[ -n "$boot_val" ]] && [[ "$f_boot" != "$boot_val" ]]; then
        return 1
    fi
    if [[ -n "$ts_val" ]] && [[ "$f_ts" != "$ts_val" ]]; then
        return 1
    fi
    return 0
}

demote_primary_to_pending() {
    local qfile=$1 bdf=$2
    local p_status p_mode p_gen p_token p_log p_boot p_ts p_reason p_hash p_pending existing
    local -a existing_pending=()
    p_status=$(read_kv_field "$qfile" P4_STATUS 2>/dev/null || true)
    p_mode=$(read_kv_field "$qfile" P4_MODE 2>/dev/null || true)
    p_gen=$(read_kv_field "$qfile" P4_GENERATION 2>/dev/null || true)
    p_token=$(read_kv_field "$qfile" P4_PAIR_TOKEN 2>/dev/null || true)
    p_log=$(read_kv_field "$qfile" P4_LOG 2>/dev/null || true)
    p_boot=$(read_kv_field "$qfile" P4_BOOT_ID 2>/dev/null || true)
    p_ts=$(read_kv_field "$qfile" P4_RECORDED_AT 2>/dev/null || true)
    p_reason=$(read_kv_field "$qfile" P4_REASON 2>/dev/null || true)
    [[ -n "$p_status" ]] || p_status=unresolved_teardown
    [[ -n "$p_mode" ]] || p_mode=unknown
    [[ -n "$p_gen" ]] || p_gen=unknown
    [[ -n "$p_token" ]] || p_token=unknown
    if [[ -z "$p_log" ]]; then
        echo "ABORT: missing P4_LOG in existing quarantine marker $qfile" >&2
        return 1
    fi
    shopt -s nullglob
    existing_pending=("$host_state/quarantine/$bdf.pending."*)
    shopt -u nullglob
    for existing in "${existing_pending[@]}"; do
        [[ "$existing" == *.clearing ]] && continue
        if quarantine_record_matches "$existing" "$p_status" "$bdf" "$p_mode" "$p_gen" "$p_token" "$p_log" "$p_reason" "$p_boot" "$p_ts"; then
            if ! sync -f "$existing"; then
                echo "ABORT: failed to flush pending quarantine marker $existing to durable storage" >&2
                return 1
            fi
            printf '%s' "$existing"
            return 0
        fi
    done
    p_hash=$(quarantine_record_hash "$p_status" "$bdf" "$p_mode" "$p_gen" "$p_token" "$p_log" "$p_boot" "$p_ts" "$p_reason")
    p_pending="$host_state/quarantine/$bdf.pending.${p_hash:0:16}"
    if [[ -e "$p_pending" ]] || [[ -L "$p_pending" ]]; then
        echo "ABORT: pending quarantine hash collision at $p_pending" >&2
        return 1
    fi
    write_quarantine_file "$p_pending" "$p_status" "$bdf" "$p_mode" "$p_gen" "$p_token" "$p_log" "$p_reason" "$p_boot" "$p_ts" || return 1
    printf '%s' "$p_pending"
}

normalize_dot_slashes() {
    local p=$1
    local abs=0 comp joined
    local -a parts=() out=()
    if [[ "$p" == *$'\n'* ]]; then
        echo "ABORT: path must not contain a newline" >&2
        return 1
    fi
    if [[ "$p" == /* ]]; then
        abs=1
    fi
    IFS='/' read -r -a parts <<< "$p"
    for comp in "${parts[@]}"; do
        if [[ -z "$comp" ]] || [[ "$comp" == "." ]]; then
            continue
        fi
        out+=("$comp")
    done
    if [[ ${#out[@]} -eq 0 ]]; then
        if [[ "$abs" -eq 1 ]]; then
            printf '/'
        else
            printf '.'
        fi
        return 0
    fi
    joined=$(IFS=/; printf '%s' "${out[*]}")
    if [[ "$abs" -eq 1 ]]; then
        printf '/%s' "$joined"
    else
        printf '%s' "$joined"
    fi
}

retire_legacy_marker() {
    local bdf=$1 lf=$2 qdir=$3 src_hint=${4:-$3}
    local dir_hash journal tmp
    ensure_host_state_dir || return 1
    dir_hash=$(printf '%s' "$qdir" | sha256sum | cut -d ' ' -f1)
    journal="$host_state/quarantine/.$bdf.legacy-retire.${dir_hash:0:16}"
    if [[ -L "$journal" ]]; then
        echo "ABORT: legacy retirement journal $journal must not be a symlink" >&2
        return 1
    fi
    tmp=$(umask 077 && mktemp "$host_state/quarantine/.legacy-retire.XXXXXX") || return 1
    if ! {
        printf 'P4_LEGACY_BDF=%s\n' "$bdf" &&
        printf 'P4_LEGACY_SOURCE=%s\n' "$src_hint" &&
        printf 'P4_LEGACY_DIR=%s\n' "$qdir" &&
        printf 'P4_LEGACY_MARKER=%s\n' "$lf"
    } > "$tmp" || ! chmod 0600 "$tmp" || ! sync -f "$tmp"; then
        rm -f -- "$tmp"
        return 1
    fi
    if ! mv -f -- "$tmp" "$journal" || ! sync -f "$journal"; then
        rm -f -- "$tmp"
        return 1
    fi
    if ! rm -f -- "$lf"; then
        echo "ABORT: cannot remove legacy quarantine marker $lf" >&2
        rm -f -- "$journal"
        return 1
    fi
    if ! sync -f "$qdir"; then
        echo "ABORT: failed to flush legacy quarantine directory $qdir after retiring $lf" >&2
        return 1
    fi
    if ! rm -f -- "$journal"; then
        echo "ABORT: cannot remove legacy retirement journal $journal" >&2
        return 1
    fi
    if ! sync -f "$host_state/quarantine"; then
        echo "ABORT: failed to flush quarantine directory after retiring $lf" >&2
        return 1
    fi
}

reconcile_legacy_retire_journals() {
    local filter_qdir=${1:-}
    local rj r_bdf r_dir r_marker
    local -a journals=()
    shopt -s nullglob
    journals=("$host_state/quarantine/."*".legacy-retire."*)
    shopt -u nullglob
    for rj in "${journals[@]}"; do
        if [[ -L "$rj" ]] || [[ ! -f "$rj" ]] || [[ ! -r "$rj" ]]; then
            echo "ABORT: invalid legacy retirement journal $rj" >&2
            return 1
        fi
        r_bdf=$(read_kv_field "$rj" P4_LEGACY_BDF 2>/dev/null || true)
        r_dir=$(read_kv_field "$rj" P4_LEGACY_DIR 2>/dev/null || true)
        r_marker=$(read_kv_field "$rj" P4_LEGACY_MARKER 2>/dev/null || true)
        if [[ -z "$r_dir" ]] || [[ -z "$r_marker" ]]; then
            echo "ABORT: malformed legacy retirement journal $rj" >&2
            return 1
        fi
        if [[ -n "$filter_qdir" ]] && [[ "$r_dir" != "$filter_qdir" ]]; then
            continue
        fi
        if [[ "$r_bdf" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]; then
            acquire_batch_device_lock "$r_bdf" || return 1
        fi
        if [[ -e "$r_marker" ]] || [[ -L "$r_marker" ]]; then
            continue
        fi
        if ! sync -f "$r_dir"; then
            echo "ABORT: failed to flush legacy quarantine directory $r_dir after retiring $r_marker" >&2
            return 1
        fi
        if ! rm -f -- "$rj"; then
            echo "ABORT: cannot remove legacy retirement journal $rj" >&2
            return 1
        fi
        if ! sync -f "$host_state/quarantine"; then
            echo "ABORT: failed to flush quarantine directory after retiring $r_marker" >&2
            return 1
        fi
        printf 'Completed interrupted legacy quarantine retirement for %s in %s\n' "${r_bdf:-unknown}" "$r_dir"
        migrated=$((migrated + 1))
    done
}

_migrate_legacy_quarantine_locked() {
    local -a roots=("$@")
    local src legacy_dir qdir lf bdf qfile pending_file rec_hash pf matched_pending head_pending
    local status_val mode_val gen_val token_val log_ref boot_val ts_val reason_val transition_file committed_file receipt_file
    local abs_src accept_root src_clean target_prefix phys_target ambiguous_dir=0 err=0 migrated=0
    local explicit_roots=$#
    local -a pending_files=()
    if [[ "$explicit_roots" -eq 0 ]]; then
        reconcile_legacy_retire_journals "" || err=1
        roots=("$repo")
    fi
    for src in "${roots[@]}"; do
        accept_root=
        abs_src=
        ambiguous_dir=0
        if [[ "$src" == *$'\n'* ]]; then
            echo "ABORT: legacy migration source path must not contain a newline" >&2
            return 1
        fi
        if [[ "$src" != /* ]]; then
            local phys_cwd
            phys_cwd=$(phys_dir_path .) || return 1
            src_clean="$phys_cwd/$src"
        else
            src_clean=$src
        fi
        src_clean=$(normalize_dot_slashes "$src_clean") || return 1
        if [[ -d "$src/target/p4-validation/quarantine" ]]; then
            abs_src=$(phys_dir_path "$src") || return 1
            legacy_dir=$(phys_dir_path "$abs_src/target/p4-validation") || return 1
            qdir=$(phys_dir_path "$legacy_dir/quarantine") || return 1
            accept_root=$(phys_dir_path_if_exists "$abs_src/target/p4-acceptance") || return 1
            [[ -n "$accept_root" ]] || accept_root="$abs_src/target/p4-acceptance"
        elif [[ -d "$src/quarantine" ]]; then
            if [[ "$src_clean" == */target/p4-validation ]]; then
                target_prefix=${src_clean%/p4-validation}
                phys_target=$(phys_dir_path_if_exists "$target_prefix") || return 1
                if [[ -n "$phys_target" ]] && [[ "$(basename -- "$phys_target")" == "target" ]] &&
                    [[ -d "$phys_target/p4-validation/quarantine" ]]; then
                    abs_src=$(dirname -- "$phys_target")
                    legacy_dir=$(phys_dir_path "$phys_target/p4-validation") || return 1
                    qdir=$(phys_dir_path "$legacy_dir/quarantine") || return 1
                    accept_root=$(phys_dir_path_if_exists "$abs_src/target/p4-acceptance") || return 1
                    [[ -n "$accept_root" ]] || accept_root="$abs_src/target/p4-acceptance"
                else
                    ambiguous_dir=1
                    legacy_dir=$(phys_dir_path "$src") || return 1
                    qdir=$(phys_dir_path "$legacy_dir/quarantine") || return 1
                fi
            else
                ambiguous_dir=1
                legacy_dir=$(phys_dir_path "$src") || return 1
                qdir=$(phys_dir_path "$legacy_dir/quarantine") || return 1
            fi
        elif [[ "$(basename -- "$src_clean")" == "quarantine" ]] && [[ -d "$src" ]]; then
            if [[ "$src_clean" == */target/p4-validation/quarantine ]]; then
                target_prefix=${src_clean%/p4-validation/quarantine}
                phys_target=$(phys_dir_path_if_exists "$target_prefix") || return 1
                if [[ -n "$phys_target" ]] && [[ "$(basename -- "$phys_target")" == "target" ]] &&
                    [[ -d "$phys_target/p4-validation/quarantine" ]]; then
                    abs_src=$(dirname -- "$phys_target")
                    legacy_dir=$(phys_dir_path "$phys_target/p4-validation") || return 1
                    qdir=$(phys_dir_path "$phys_target/p4-validation/quarantine") || return 1
                    accept_root=$(phys_dir_path_if_exists "$abs_src/target/p4-acceptance") || return 1
                    [[ -n "$accept_root" ]] || accept_root="$abs_src/target/p4-acceptance"
                else
                    ambiguous_dir=1
                    legacy_dir=$(phys_dir_path "$(dirname -- "$src")") || return 1
                    qdir=$(phys_dir_path "$src") || return 1
                fi
            else
                ambiguous_dir=1
                legacy_dir=$(phys_dir_path "$(dirname -- "$src")") || return 1
                qdir=$(phys_dir_path "$src") || return 1
            fi
        elif [[ ! -e "$src" ]]; then
            echo "Missing path for --migrate-legacy-quarantine: $src" >&2
            return 1
        else
            continue
        fi
        fence_legacy_launcher "$legacy_dir" || return 1
        reconcile_legacy_retire_journals "$qdir" || err=1
        shopt -s nullglob
        for lf in "$qdir"/*; do
            shopt -u nullglob
            bdf=$(basename -- "$lf")
            if [[ ! "$bdf" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]; then
                continue
            fi
            acquire_batch_device_lock "$bdf" || return 1
            if [[ -L "$lf" ]] || [[ ! -f "$lf" ]]; then
                echo "ABORT: legacy quarantine marker $lf must be a regular file (not a symlink)" >&2
                err=1
                continue
            fi
            if [[ ! -r "$lf" ]]; then
                echo "ABORT: cannot read legacy quarantine marker $lf" >&2
                err=1
                continue
            fi
            if ! log_ref=$(read_kv_field "$lf" P4_LOG 2>/dev/null) || [[ -z "$log_ref" ]]; then
                echo "ABORT: missing or unreadable P4_LOG in legacy quarantine marker $lf" >&2
                err=1
                continue
            fi
            status_val=$(read_kv_field "$lf" P4_STATUS 2>/dev/null || true)
            mode_val=$(read_kv_field "$lf" P4_MODE 2>/dev/null || true)
            gen_val=$(read_kv_field "$lf" P4_GENERATION 2>/dev/null || true)
            token_val=$(read_kv_field "$lf" P4_PAIR_TOKEN 2>/dev/null || true)
            boot_val=$(read_kv_field "$lf" P4_BOOT_ID 2>/dev/null || true)
            ts_val=$(read_kv_field "$lf" P4_RECORDED_AT 2>/dev/null || true)
            reason_val=$(read_kv_field "$lf" P4_REASON 2>/dev/null || true)
            [[ -n "$status_val" ]] || status_val=unresolved_teardown
            [[ -n "$mode_val" ]] || mode_val=unknown
            [[ -n "$gen_val" ]] || gen_val=unknown
            [[ -n "$token_val" ]] || token_val=unknown
            if [[ "$log_ref" != /* ]]; then
                if [[ "$ambiguous_dir" -eq 1 ]]; then
                    echo "ABORT: ambiguous legacy directory $src cannot tie relative/basename P4_LOG ($log_ref) unambiguously to one checkout; pass the originating checkout root" >&2
                    err=1
                    continue
                fi
                if [[ "$log_ref" != */* ]] && [[ -n "$accept_root" ]]; then
                    log_ref="$accept_root/guest/log/$log_ref"
                elif [[ -n "$abs_src" ]]; then
                    log_ref="$abs_src/$log_ref"
                fi
            fi
            if [[ "$log_ref" == *$'\n'* ]]; then
                echo "ABORT: legacy quarantine marker $lf P4_LOG must not contain a newline" >&2
                err=1
                continue
            fi
            if [[ "$log_ref" == */* ]]; then
                log_ref=$(canonical_log_path "$log_ref") || { err=1; continue; }
            fi
            if [[ -L "$log_ref" ]]; then
                echo "ABORT: legacy quarantine marker $lf names a symlinked log ($log_ref); repair the legacy marker before migrating" >&2
                err=1
                continue
            fi
            qfile=$(quarantine_path "$bdf")
            transition_file="$host_state/quarantine/.$bdf.ack-transition"
            committed_file="$host_state/quarantine/.$bdf.ack-committed"
            receipt_file="$host_state/quarantine/.$bdf.ack-receipt"
            local pending_ack=0
            if [[ -e "$transition_file" ]] || [[ -L "$transition_file" ]]; then
                echo "ABORT: device $bdf has an un-flushed quarantine clearance transition ($transition_file); finish --clear-quarantine before migrating" >&2
                err=1
                pending_ack=1
            elif [[ -L "$committed_file" ]] || { [[ -e "$committed_file" ]] && { [[ ! -f "$committed_file" ]] || [[ ! -r "$committed_file" ]] || [[ "$(read_kv_field "$committed_file" P4_ACK_COMMITTED 2>/dev/null || true)" != "1" ]]; }; }; then
                echo "ABORT: device $bdf has an un-flushed quarantine clearance transition ($committed_file); finish --clear-quarantine before migrating" >&2
                err=1
                pending_ack=1
            fi
            if [[ "$pending_ack" -eq 0 ]]; then
                local r_mig_status r_mig_synced
                if [[ -L "$receipt_file" ]]; then
                    echo "ABORT: device $bdf has an un-flushed quarantine clearance receipt ($receipt_file); finish --clear-quarantine before migrating" >&2
                    err=1
                    pending_ack=1
                elif [[ -e "$receipt_file" ]]; then
                    if ! is_readable_regular_file "$receipt_file"; then
                        echo "ABORT: device $bdf has an un-flushed quarantine clearance receipt ($receipt_file); finish --clear-quarantine before migrating" >&2
                        err=1
                        pending_ack=1
                    else
                        r_mig_status=$(read_kv_field "$receipt_file" P4_ACK_STATUS 2>/dev/null || true)
                        r_mig_synced=$(read_kv_field "$receipt_file" P4_ACK_DIR_SYNCED 2>/dev/null || true)
                        if [[ "$r_mig_status" != "committed_receipt_unflushed" ]] && { [[ "$r_mig_synced" != "1" ]] || [[ "$r_mig_status" != "committed" ]]; }; then
                            echo "ABORT: device $bdf has an un-flushed quarantine clearance receipt ($receipt_file); finish --clear-quarantine before migrating" >&2
                            err=1
                            pending_ack=1
                        fi
                    fi
                fi
            fi
            if [[ "$pending_ack" -eq 1 ]]; then
                continue
            fi
            shopt -s nullglob
            raw_pending=("$host_state/quarantine/$bdf.pending."*)
            shopt -u nullglob
            pending_files=()
            for pf in "${raw_pending[@]}"; do
                [[ "$pf" == *.clearing ]] || pending_files+=("$pf")
            done
            if [[ -L "$qfile" ]]; then
                echo "ABORT: shared quarantine $qfile must not be a symlink" >&2
                err=1
                continue
            fi
            if [[ ! -e "$qfile" ]] && [[ ${#pending_files[@]} -eq 0 ]]; then
                if ! write_quarantine_file "$qfile" "$status_val" "$bdf" "$mode_val" "$gen_val" "$token_val" "$log_ref" "$reason_val" "$boot_val" "$ts_val"; then
                    err=1
                    continue
                fi
                if ! retire_legacy_marker "$bdf" "$lf" "$qdir" "${abs_src:-$qdir}"; then
                    err=1
                    continue
                fi
                printf 'Migrated legacy quarantine for %s from %s to %s (P4_LOG=%s)\n' "$bdf" "$lf" "$qfile" "$log_ref"
                migrated=$((migrated + 1))
                continue
            fi
            if [[ -e "$qfile" ]] && ! is_queue_gate_file "$qfile" && [[ ${#pending_files[@]} -eq 0 ]] &&
                quarantine_record_matches "$qfile" "$status_val" "$bdf" "$mode_val" "$gen_val" "$token_val" "$log_ref" "$reason_val" "$boot_val" "$ts_val"; then
                if ! sync -f "$qfile"; then
                    echo "ABORT: failed to flush quarantine marker $qfile to durable storage" >&2
                    err=1
                    continue
                fi
                if ! retire_legacy_marker "$bdf" "$lf" "$qdir" "${abs_src:-$qdir}"; then
                    err=1
                    continue
                fi
                printf 'Completed interrupted quarantine migration for %s from %s to %s (P4_LOG=%s)\n' "$bdf" "$lf" "$qfile" "$log_ref"
                migrated=$((migrated + 1))
                continue
            fi
            head_pending=
            if [[ -e "$qfile" ]] && ! is_queue_gate_file "$qfile"; then
                if ! head_pending=$(demote_primary_to_pending "$qfile" "$bdf"); then
                    err=1
                    continue
                fi
                shopt -s nullglob
                raw_pending=("$host_state/quarantine/$bdf.pending."*)
                shopt -u nullglob
                pending_files=()
                for pf in "${raw_pending[@]}"; do
                    [[ "$pf" == *.clearing ]] || pending_files+=("$pf")
                done
            fi
            matched_pending=
            for pf in "${pending_files[@]}"; do
                if [[ -L "$pf" ]]; then
                    echo "ABORT: pending quarantine marker $pf must not be a symlink" >&2
                    err=1
                    matched_pending=error
                    break
                fi
                if quarantine_record_matches "$pf" "$status_val" "$bdf" "$mode_val" "$gen_val" "$token_val" "$log_ref" "$reason_val" "$boot_val" "$ts_val"; then
                    matched_pending=$pf
                    break
                fi
            done
            if [[ "$matched_pending" == "error" ]]; then
                continue
            fi
            if [[ -n "$matched_pending" ]]; then
                if ! sync -f "$matched_pending"; then
                    echo "ABORT: failed to flush pending quarantine marker $matched_pending to durable storage" >&2
                    err=1
                    continue
                fi
                if [[ -z "$head_pending" ]]; then
                    if ! head_pending=$(resolve_queue_head "$bdf" "$qfile"); then
                        err=1
                        continue
                    fi
                fi
                if ! write_queue_gate_file "$qfile" "$bdf" "$head_pending" "${#pending_files[@]}"; then
                    err=1
                    continue
                fi
                if ! retire_legacy_marker "$bdf" "$lf" "$qdir" "${abs_src:-$qdir}"; then
                    err=1
                    continue
                fi
                printf 'Completed interrupted queued quarantine migration for %s from %s to %s (P4_LOG=%s)\n' "$bdf" "$lf" "$matched_pending" "$log_ref"
                migrated=$((migrated + 1))
                continue
            fi
            rec_hash=$(quarantine_record_hash "$status_val" "$bdf" "$mode_val" "$gen_val" "$token_val" "$log_ref" "$boot_val" "$ts_val" "$reason_val")
            pending_file="$host_state/quarantine/$bdf.pending.${rec_hash:0:16}"
            if [[ -L "$pending_file" ]] || [[ -e "$pending_file" ]]; then
                echo "ABORT: pending quarantine hash collision at $pending_file" >&2
                err=1
                continue
            fi
            if ! write_quarantine_file "$pending_file" "$status_val" "$bdf" "$mode_val" "$gen_val" "$token_val" "$log_ref" "$reason_val" "$boot_val" "$ts_val"; then
                err=1
                continue
            fi
            shopt -s nullglob
            raw_pending=("$host_state/quarantine/$bdf.pending."*)
            shopt -u nullglob
            pending_files=()
            for pf in "${raw_pending[@]}"; do
                [[ "$pf" == *.clearing ]] || pending_files+=("$pf")
            done
            if [[ -z "$head_pending" ]]; then
                if ! head_pending=$(resolve_queue_head "$bdf" "$qfile"); then
                    head_pending=$pending_file
                fi
            fi
            if ! write_queue_gate_file "$qfile" "$bdf" "$head_pending" "${#pending_files[@]}"; then
                err=1
                continue
            fi
            if ! retire_legacy_marker "$bdf" "$lf" "$qdir" "${abs_src:-$qdir}"; then
                err=1
                continue
            fi
            printf 'Queued additional legacy quarantine for %s from %s at %s (gate %s; P4_LOG=%s)\n' \
                "$bdf" "$lf" "$pending_file" "$qfile" "$log_ref"
            migrated=$((migrated + 1))
        done
        shopt -u nullglob
    done
    if [[ "$err" -ne 0 ]]; then
        return 1
    fi
    local -a leftover_journals=()
    local lj lj_source lj_dir lj_marker quoted_lj_src
    shopt -s nullglob
    leftover_journals=("$host_state/quarantine/."*".legacy-retire."*)
    shopt -u nullglob
    for lj in "${leftover_journals[@]}"; do
        if [[ -L "$lj" ]] || [[ ! -f "$lj" ]] || [[ ! -r "$lj" ]]; then
            echo "ABORT: invalid legacy retirement journal $lj" >&2
            return 1
        fi
        lj_source=$(read_kv_field "$lj" P4_LEGACY_SOURCE 2>/dev/null || true)
        lj_dir=$(read_kv_field "$lj" P4_LEGACY_DIR 2>/dev/null || true)
        lj_marker=$(read_kv_field "$lj" P4_LEGACY_MARKER 2>/dev/null || true)
        if [[ -n "$lj_marker" ]] && { [[ -e "$lj_marker" ]] || [[ -L "$lj_marker" ]]; }; then
            printf -v quoted_lj_src '%q' "${lj_source:-$lj_dir}"
            echo "ABORT: legacy quarantine retirement journal $lj still has source marker $lj_marker; retry with:" >&2
            echo "  tests/p4/run_matched_guest.sh --migrate-legacy-quarantine $quoted_lj_src" >&2
            return 1
        fi
    done
    if [[ -d "$host_state/quarantine" ]] && ! sync -f "$host_state/quarantine"; then
        echo "ABORT: failed to flush quarantine directory after legacy migration check" >&2
        return 1
    fi
    if [[ "$migrated" -eq 0 ]]; then
        printf 'No legacy quarantine markers found.\n'
    fi
}

migrate_legacy_quarantine() {
    local -A locked_bdfs=()
    local rc=0 dev_fd
    if ! _migrate_legacy_quarantine_locked "$@"; then
        rc=1
    fi
    for dev_fd in "${locked_bdfs[@]}"; do
        exec {dev_fd}>&-
    done
    return "$rc"
}

write_ack_transition_file() {
    local dest=$1 ack_log=$2 basename_ok=$3 new_sha=$4 old_sha=$5 final_unlink=$6 unlink_next=$7 ack_msg=$8 next_log=${9:-} staged_sha=${10:-} ack_record_id=${11:-} next_record_id=${12:-}
    local tmp
    tmp=$(umask 077 && mktemp "$host_state/quarantine/.ack-trans.XXXXXX") || return 1
    if ! {
        printf 'P4_ACK_LOG=%s\n' "$ack_log" &&
        { [[ -z "$ack_record_id" ]] || printf 'P4_ACK_RECORD_ID=%s\n' "$ack_record_id"; } &&
        printf 'P4_ACK_BASENAME_OK=%s\n' "$basename_ok" &&
        printf 'P4_ACK_NEW_QFILE_SHA256=%s\n' "$new_sha" &&
        printf 'P4_ACK_OLD_QFILE_SHA256=%s\n' "$old_sha" &&
        { [[ -z "$staged_sha" ]] || printf 'P4_ACK_STAGED_QFILE_SHA256=%s\n' "$staged_sha"; } &&
        printf 'P4_ACK_FINAL_UNLINK=%s\n' "$final_unlink" &&
        printf 'P4_ACK_UNLINK_NEXT=%s\n' "$unlink_next" &&
        printf 'P4_ACK_MSG=%s\n' "$ack_msg" &&
        { [[ -z "$next_log" ]] || printf 'P4_ACK_NEXT_LOG=%s\n' "$next_log"; } &&
        { [[ -z "$next_record_id" ]] || printf 'P4_ACK_NEXT_RECORD_ID=%s\n' "$next_record_id"; }
    } > "$tmp" || ! chmod 0600 "$tmp" || ! sync -f "$tmp"; then
        rm -f -- "$tmp"
        return 1
    fi
    if ! mv -f -- "$tmp" "$dest" || ! sync -f "$dest"; then
        rm -f -- "$tmp"
        return 1
    fi
}

write_committed_ack_file() {
    local dest=$1 ack_log=$2 basename_ok=$3 ack_msg=$4 next_log=${5:-} ack_record_id=${6:-} next_record_id=${7:-}
    local tmp
    tmp=$(umask 077 && mktemp "$host_state/quarantine/.ack-comm.XXXXXX") || return 1
    if ! {
        printf 'P4_ACK_COMMITTED=1\n' &&
        printf 'P4_ACK_LOG=%s\n' "$ack_log" &&
        { [[ -z "$ack_record_id" ]] || printf 'P4_ACK_RECORD_ID=%s\n' "$ack_record_id"; } &&
        printf 'P4_ACK_BASENAME_OK=%s\n' "$basename_ok" &&
        printf 'P4_ACK_MSG=%s\n' "$ack_msg" &&
        { [[ -z "$next_log" ]] || printf 'P4_ACK_NEXT_LOG=%s\n' "$next_log"; } &&
        { [[ -z "$next_record_id" ]] || printf 'P4_ACK_NEXT_RECORD_ID=%s\n' "$next_record_id"; }
    } > "$tmp" || ! chmod 0600 "$tmp" || ! sync -f "$tmp"; then
        rm -f -- "$tmp"
        return 1
    fi
    if ! mv -f -- "$tmp" "$dest" || ! sync -f "$dest"; then
        rm -f -- "$tmp"
        return 1
    fi
}

format_ack_receipt_fields() {
    local ack_status=$1 dir_synced=$2 ack_log=$3 basename_ok=$4 ack_msg=$5 next_log=${6:-} ack_record_id=${7:-} next_record_id=${8:-}
    local ack_ts
    ack_ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    printf 'P4_ACK_STATUS=%s\n' "$ack_status" &&
    printf 'P4_ACK_DIR_SYNCED=%s\n' "$dir_synced" &&
    printf 'P4_ACK_COMMITTED=1\n' &&
    printf 'P4_ACK_LOG=%s\n' "$ack_log" &&
    { [[ -z "$ack_record_id" ]] || printf 'P4_ACK_RECORD_ID=%s\n' "$ack_record_id"; } &&
    printf 'P4_ACK_BASENAME_OK=%s\n' "$basename_ok" &&
    printf 'P4_ACK_MSG=%s\n' "$ack_msg" &&
    printf 'P4_ACK_RECORDED_AT=%s\n' "$ack_ts" &&
    { [[ -z "$next_log" ]] || printf 'P4_ACK_NEXT_LOG=%s\n' "$next_log"; } &&
    { [[ -z "$next_record_id" ]] || printf 'P4_ACK_NEXT_RECORD_ID=%s\n' "$next_record_id"; }
}

write_ack_receipt_file() {
    local dest=$1 ack_status=$2 dir_synced=$3 ack_log=$4 basename_ok=$5 ack_msg=$6 next_log=${7:-} ack_record_id=${8:-} next_record_id=${9:-}
    local tmp
    tmp=$(umask 077 && mktemp "$host_state/quarantine/.ack-rcpt.XXXXXX") || return 1
    if ! format_ack_receipt_fields "$ack_status" "$dir_synced" "$ack_log" "$basename_ok" "$ack_msg" "$next_log" "$ack_record_id" "$next_record_id" > "$tmp" ||
        ! chmod 0600 "$tmp" || ! sync -f "$tmp"; then
        rm -f -- "$tmp"
        return 1
    fi
    if ! mv -f -- "$tmp" "$dest" || ! sync -f "$dest"; then
        rm -f -- "$tmp"
        return 1
    fi
}

finalize_ack_transition() {
    local bdf=$1 transition_file=$2 committed_file=$3 receipt_file=$4 ack_log=$5 basename_ok=$6 ack_msg=$7 next_log=${8:-} ack_record_id=${9:-} next_record_id=${10:-} quiet=${11:-0}
    local quoted_retry_log qfile legacy_qfile pf
    local -a raw_pending=() pending_files=()
    qfile=$(quarantine_path "$bdf")
    legacy_qfile=$(legacy_quarantine_path "$bdf")
    # Persist and flush the committed-completion marker BEFORE unlinking
    # transition_file and KEEP it on disk until the committed/1 completion
    # receipt is installed and directory-flushed, so neither consumer ever sees
    # committed/1 before durability is confirmed and retry identity is never lost.
    if [[ ! -f "$committed_file" ]] || [[ ! -r "$committed_file" ]] || [[ "$(read_kv_field "$committed_file" P4_ACK_COMMITTED 2>/dev/null || true)" != "1" ]]; then
        if ! write_committed_ack_file "$committed_file" "$ack_log" "$basename_ok" "$ack_msg" "$next_log" "$ack_record_id" "$next_record_id"; then
            echo "ABORT: failed to persist committed acknowledgement marker $committed_file for $bdf" >&2
            return 1
        fi
        if [[ ! -e "$transition_file" ]] && [[ ! -L "$transition_file" ]]; then
            if ! sync -f "$host_state/quarantine"; then
                echo "ABORT: failed to flush quarantine directory after persisting committed acknowledgement marker $committed_file for $bdf" >&2
                return 1
            fi
        fi
    fi
    if [[ -e "$transition_file" ]] || [[ -L "$transition_file" ]]; then
        if ! sync -f "$committed_file"; then
            echo "ABORT: failed to flush committed acknowledgement marker $committed_file for $bdf" >&2
            return 1
        fi
        if ! rm -f -- "$transition_file"; then
            echo "ABORT: cannot remove transition journal $transition_file for $bdf" >&2
            return 1
        fi
        if ! sync -f "$host_state/quarantine"; then
            echo "ABORT: failed to flush quarantine directory after removing transition journal for $bdf" >&2
            return 1
        fi
    fi
    # Publish and directory-flush committed/1 receipt while $committed_file remains
    # on disk as the authoritative blocking and identity recovery record.
    if ! write_ack_receipt_file "$receipt_file" committed 1 "$ack_log" "$basename_ok" "$ack_msg" "$next_log" "$ack_record_id" "$next_record_id" ||
        ! sync -f "$host_state/quarantine"; then
        if [[ -n "$ack_record_id" ]]; then
            printf -v quoted_retry_log '%q' "$ack_log"
            echo "ABORT: primary quarantine clearance for $bdf was committed and flushed, but failed to finalize completion receipt $receipt_file; retry receipt flush with --ack-log $quoted_retry_log --record-id $ack_record_id (any remaining record still requires its own --clear-quarantine)" >&2
        else
            echo "ABORT: primary quarantine clearance for $bdf was committed and flushed, but failed to finalize completion receipt $receipt_file; any remaining record still requires its own --clear-quarantine" >&2
        fi
        return 1
    fi
    if ! rm -f -- "$committed_file"; then
        echo "ABORT: cannot remove committed acknowledgement marker $committed_file for $bdf" >&2
        return 1
    fi
    if ! sync -f "$host_state/quarantine"; then
        write_committed_ack_file "$committed_file" "$ack_log" "$basename_ok" "$ack_msg" "$next_log" "$ack_record_id" "$next_record_id" >/dev/null 2>&1 || true
        if [[ -e "$committed_file" ]] || [[ -L "$committed_file" ]]; then
            echo "ABORT: failed to flush quarantine directory after removing committed acknowledgement marker for $bdf; retry the same --clear-quarantine acknowledgement" >&2
            return 1
        fi
        echo "WARNING: primary quarantine clearance for $bdf is committed and marker $committed_file was unlinked, but directory flush and marker restoration failed; verify filesystem durability" >&2
    fi
    if [[ "$quiet" -ne 1 ]]; then
        if [[ -z "$next_log" ]] || is_queue_gate_file "$qfile"; then
            shopt -s nullglob
            raw_pending=("$host_state/quarantine/$bdf.pending."*)
            shopt -u nullglob
            for pf in "${raw_pending[@]}"; do
                [[ "$pf" == *.clearing ]] || pending_files+=("$pf")
            done
            if [[ -n "$next_log" ]] || [[ -e "$qfile" ]] || [[ -L "$qfile" ]] || [[ ${#pending_files[@]} -gt 0 ]] || [[ -e "$legacy_qfile" ]] || [[ -L "$legacy_qfile" ]]; then
                report_completed_ack_receipt "$bdf" "$qfile" "$legacy_qfile" "$ack_log" "$ack_msg" "${pending_files[@]}"
                return $?
            fi
        fi
        printf '%s\n' "$ack_msg"
        print_followup_ack_hint "$bdf" "$qfile" "$next_log" "$next_record_id" "$ack_log"
    fi
}

ack_log_matches_record() {
    local ack=$1 recorded_log=$2 basename_ok=$3
    if [[ "$recorded_log" == /* ]]; then
        [[ "$ack" == /* ]] && log_paths_equivalent "$ack" "$recorded_log"
        return $?
    elif [[ "$recorded_log" == */* ]]; then
        [[ "$ack" == "$recorded_log" ]]
        return $?
    else
        [[ "$basename_ok" -eq 1 ]] || return 1
        [[ "$ack" == "$recorded_log" ]] || [[ "$(basename -- "$ack")" == "$recorded_log" ]]
        return $?
    fi
}

report_completed_ack_receipt() {
    local bdf=$1 qfile=$2 legacy_qfile=$3 r_ack_log=$4 r_msg=$5
    shift 5
    local -a pending_files=("$@")
    local rem_file= rem_log= rem_record_id=
    if is_queue_gate_file "$qfile"; then
        if ! rem_file=$(resolve_queue_head "$bdf" "$qfile"); then
            echo "ABORT: queue-gate marker $qfile has no pending quarantine records for $bdf" >&2
            return 1
        fi
        rem_log=$(read_kv_field "$rem_file" P4_LOG 2>/dev/null || true)
        if [[ -z "$rem_log" ]]; then
            echo "ABORT: missing P4_LOG in remaining quarantine marker $rem_file" >&2
            return 1
        fi
        rem_record_id=$(quarantine_record_id "$rem_file" "$bdf" 2>/dev/null || true)
    elif [[ -e "$qfile" ]] || [[ -L "$qfile" ]]; then
        if [[ -L "$qfile" ]] || [[ ! -f "$qfile" ]] || [[ ! -r "$qfile" ]]; then
            echo "ABORT: cannot read remaining quarantine marker $qfile" >&2
            return 1
        fi
        rem_log=$(read_kv_field "$qfile" P4_LOG 2>/dev/null || true)
        if [[ -z "$rem_log" ]]; then
            echo "ABORT: missing P4_LOG in remaining quarantine marker $qfile" >&2
            return 1
        fi
        rem_record_id=$(quarantine_record_id "$qfile" "$bdf" 2>/dev/null || true)
    elif [[ ${#pending_files[@]} -gt 0 ]]; then
        if [[ -L "${pending_files[0]}" ]] || [[ ! -f "${pending_files[0]}" ]] || [[ ! -r "${pending_files[0]}" ]]; then
            echo "ABORT: cannot read remaining quarantine marker ${pending_files[0]}" >&2
            return 1
        fi
        rem_log=$(read_kv_field "${pending_files[0]}" P4_LOG 2>/dev/null || true)
        if [[ -z "$rem_log" ]]; then
            echo "ABORT: missing P4_LOG in remaining quarantine marker ${pending_files[0]}" >&2
            return 1
        fi
        rem_record_id=$(quarantine_record_id "${pending_files[0]}" "$bdf" 2>/dev/null || true)
    fi
    if [[ -n "$rem_log" ]]; then
        if [[ ${#pending_files[@]} -gt 1 ]] || is_queue_gate_file "$qfile"; then
            printf 'Cleared quarantine for %s (acknowledged %s); %s queued records remain (next P4_LOG=%s)\n' \
                "$bdf" "$r_ack_log" "${#pending_files[@]}" "$rem_log"
        else
            printf 'Cleared quarantine for %s (acknowledged %s); remaining quarantine record requires clearance (next P4_LOG=%s)\n' \
                "$bdf" "$r_ack_log" "$rem_log"
        fi
        print_followup_ack_hint "$bdf" "$qfile" "$rem_log" "$rem_record_id" "$r_ack_log"
    elif [[ -e "$legacy_qfile" ]] || [[ -L "$legacy_qfile" ]]; then
        printf 'Cleared quarantine for %s (acknowledged %s); legacy quarantine marker remains at %s (run tests/p4/run_matched_guest.sh --migrate-legacy-quarantine before clearing)\n' \
            "$bdf" "$r_ack_log" "$legacy_qfile"
    else
        printf '%s\n' "${r_msg:-Cleared quarantine for $bdf (acknowledged $r_ack_log)}"
    fi
    return 0
}

replay_completed_ack_receipt() {
    local bdf=$1 receipt_file=$2 qfile=$3 legacy_qfile=$4 r_ack_log=$5 r_msg=$6
    shift 6
    host_health
    verify_vfio_device "$bdf"
    if ! sync -f "$receipt_file"; then
        echo "ABORT: failed to flush quarantine completion receipt $receipt_file for $bdf" >&2
        return 1
    fi
    if ! sync -f "$host_state/quarantine"; then
        echo "ABORT: failed to flush quarantine directory for completion receipt $receipt_file for $bdf" >&2
        return 1
    fi
    report_completed_ack_receipt "$bdf" "$qfile" "$legacy_qfile" "$r_ack_log" "$r_msg" "$@"
}

check_pending_ack_ambiguity() {
    local bdf=$1 qfile=$2 ack=$3 record_id=$4 pending_ack_log=$5 pending_record_id=$6
    local conf_file= conf_log= conf_id= quoted_rcpt_log=
    local -a queue_files=()
    [[ -z "$record_id" ]] && [[ -n "$pending_record_id" ]] || return 0
    mapfile -t queue_files < <(collect_bdf_queue_files "$bdf" "$qfile")
    for conf_file in "${queue_files[@]}"; do
        [[ -f "$conf_file" ]] && [[ ! -L "$conf_file" ]] && [[ -r "$conf_file" ]] || continue
        conf_log=$(read_kv_field "$conf_file" P4_LOG 2>/dev/null || true)
        [[ -n "$conf_log" ]] || continue
        if ack_log_matches_record "$ack" "$conf_log" 1; then
            conf_id=$(quarantine_record_id "$conf_file" "$bdf" 2>/dev/null || true)
            if [[ -n "$conf_id" ]] && [[ "$conf_id" != "$pending_record_id" ]]; then
                printf -v quoted_rcpt_log '%q' "$pending_ack_log"
                echo "ABORT: --ack-log ($ack) matches both completed receipt (P4_RECORD_ID=$pending_record_id) and active quarantine record (P4_RECORD_ID=$conf_id) for $bdf; finish the pending receipt first with --record-id (any remaining record will be reported after completion):" >&2
                echo "  Retry/finish receipt: tests/p4/run_matched_guest.sh --clear-quarantine $bdf --ack-log $quoted_rcpt_log --record-id $pending_record_id" >&2
                return 1
            fi
        fi
    done
    return 0
}

verify_recovery_record_id() {
    local bdf=$1 record_id=$2 stored_id=$3 expected_log=$4 label=$5 quoted_log
    [[ -n "$record_id" ]] || return 0
    if [[ -z "$stored_id" ]]; then
        printf -v quoted_log '%q' "$expected_log"
        echo "ABORT: $label for $bdf has no stored P4_ACK_RECORD_ID; cannot verify --record-id $record_id (retry with --ack-log $quoted_log without --record-id)" >&2
        return 1
    fi
    if [[ "$record_id" != "$stored_id" ]]; then
        echo "ABORT: $label for $bdf expects --record-id $stored_id (got $record_id)" >&2
        return 1
    fi
}

rollback_clearing_renames() {
    local orig_active=$1 active_clearing=$2 moved_active=$3
    shift 3
    local cf rc=0
    if [[ "$moved_active" -eq 1 ]] && [[ -n "$active_clearing" ]] && [[ -e "$active_clearing" ]]; then
        if ! mv -f -- "$active_clearing" "$orig_active" 2>/dev/null; then
            rc=1
        fi
    fi
    for cf in "$@"; do
        if [[ -e "$cf" ]] && ! mv -f -- "$cf" "${cf%.clearing}" 2>/dev/null; then
            rc=1
        fi
    done
    return "$rc"
}

commit_staged_queue_advance() {
    local bdf=$1 active_file=$2 qfile=$3 stage_file=$4 transition_file=$5
    local committed_file=$6 receipt_file=$7 ack_save_log=$8 ack_save_basename_ok=$9
    local ack_msg=${10} next_log=${11} active_record_id=${12} next_record_id=${13}
    local sync_label=${14} unlink_extra=${15:-}
    shift 15
    local pf active_clearing= moved_active=0 rollback_ok=1
    local -a moved_dup_clearing=()
    if [[ "$active_file" != "$qfile" ]]; then
        if [[ "$active_file" == *.clearing ]]; then
            active_clearing=$active_file
        else
            active_clearing="${active_file}.clearing"
            if ! mv -f -- "$active_file" "$active_clearing"; then
                rm -f -- "$stage_file" "$transition_file"
                return 1
            fi
            moved_active=1
        fi
    fi
    for pf in "$@"; do
        if [[ "$pf" == *.clearing ]]; then
            clearing_files+=("$pf")
            continue
        fi
        if ! mv -f -- "$pf" "${pf}.clearing"; then
            if ! rollback_clearing_renames "$active_file" "$active_clearing" "$moved_active" "${moved_dup_clearing[@]}"; then
                rollback_ok=0
            fi
            rm -f -- "$stage_file"
            if [[ "$rollback_ok" -eq 1 ]]; then
                rm -f -- "$transition_file"
            else
                echo "ABORT: failed to roll back .clearing quarantine markers for $bdf; preserving $transition_file for retry" >&2
            fi
            return 1
        fi
        moved_dup_clearing+=("${pf}.clearing")
        clearing_files+=("${pf}.clearing")
    done
    if ! mv -f -- "$stage_file" "$qfile"; then
        if ! is_queue_gate_file "$qfile"; then
            if ! rollback_clearing_renames "$active_file" "$active_clearing" "$moved_active" "${moved_dup_clearing[@]}"; then
                rollback_ok=0
            fi
        fi
        rm -f -- "$stage_file"
        if [[ "$rollback_ok" -eq 1 ]]; then
            rm -f -- "$transition_file"
        else
            echo "ABORT: failed to roll back .clearing quarantine markers for $bdf; preserving $transition_file for retry" >&2
        fi
        return 1
    fi
    if ! sync -f "$qfile"; then
        echo "ABORT: failed to flush ${sync_label} $qfile to durable storage" >&2
        return 1
    fi
    if [[ -n "$active_clearing" ]]; then
        rm -f -- "$active_clearing"
    fi
    if [[ ${#clearing_files[@]} -gt 0 ]]; then
        rm -f -- "${clearing_files[@]}"
    fi
    if [[ -n "$unlink_extra" ]]; then
        rm -f -- "$unlink_extra"
    fi
    if ! sync -f "$host_state/quarantine"; then
        echo "ABORT: failed to flush quarantine directory after clearing $bdf" >&2
        return 1
    fi
    finalize_ack_transition "$bdf" "$transition_file" "$committed_file" "$receipt_file" "$ack_save_log" "$ack_save_basename_ok" "$ack_msg" "$next_log" "$active_record_id" "$next_record_id"
}

clear_device_quarantine() {
    local bdf=$1 ack=$2 record_id=${3:-} qfile legacy_qfile active_file recorded_log ack_matched=0 receipt_matched=0
    local next_pending next_log pf rec_log basename_count=0 basename_ok=0 recorded_basename_ambiguous=0 stage_file active_clearing
    local ack_save_log ack_save_basename_ok next_shared=0
    local transition_file committed_file receipt_file t_committed t_ack_log t_basename_ok t_new_sha t_old_sha t_staged_sha t_final_unlink t_unlink_next t_msg t_next_log t_record_id t_next_record_id current_q_sha new_sha old_q_sha staged_sha ack_msg
    local c_committed c_ack_log c_basename_ok c_msg c_next_log c_record_id c_next_record_id r_status r_synced r_ack_log= r_basename_ok=0 r_msg= r_next_log r_record_id= r_next_record_id= last_committed_log= completed_receipt_present=0 ack_targets_queued=0 queued_log
    local active_record_id= next_record_id=
    local -a raw_pending=() pending_files=() remaining_files=() dup_staging_files=() all_logs=() clearing_files=()
    if [[ ! "$bdf" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]; then
        echo "Invalid PCI BDF: $bdf" >&2
        return 1
    fi
    if [[ -z "$ack" ]]; then
        echo "Missing --ack-log for --clear-quarantine $bdf" >&2
        return 1
    fi
    if [[ -n "$record_id" ]] && [[ ! "$record_id" =~ ^[0-9a-f]{64}$ ]]; then
        echo "Invalid --record-id: $record_id" >&2
        return 1
    fi
    if [[ -L "$ack" ]]; then
        echo "ABORT: --ack-log ($ack) must not be a symlink" >&2
        return 1
    fi
    if [[ "$ack" == /* ]] && { [[ "$ack" == */ ]] || [[ "$(basename -- "$ack")" == "." ]] || [[ "$(basename -- "$ack")" == ".." ]]; }; then
        echo "ABORT: --ack-log ($ack) must name a log file" >&2
        return 1
    fi
    qfile=$(quarantine_path "$bdf")
    legacy_qfile=$(legacy_quarantine_path "$bdf")
    transition_file="$host_state/quarantine/.$bdf.ack-transition"
    committed_file="$host_state/quarantine/.$bdf.ack-committed"
    receipt_file="$host_state/quarantine/.$bdf.ack-receipt"
    if [[ -L "$qfile" ]]; then
        echo "ABORT: quarantine marker $qfile must not be a symlink" >&2
        return 1
    fi
    if [[ -L "$transition_file" ]]; then
        echo "ABORT: transition marker $transition_file must not be a symlink" >&2
        return 1
    fi
    if [[ -L "$committed_file" ]]; then
        echo "ABORT: committed acknowledgement marker $committed_file must not be a symlink" >&2
        return 1
    fi
    if [[ -L "$receipt_file" ]]; then
        echo "ABORT: quarantine completion receipt $receipt_file must not be a symlink" >&2
        return 1
    fi
    shopt -s nullglob
    raw_pending=("$host_state/quarantine/$bdf.pending."*)
    shopt -u nullglob
    for pf in "${raw_pending[@]}"; do
        if [[ "$pf" == *.clearing ]]; then
            clearing_files+=("$pf")
        else
            pending_files+=("$pf")
        fi
    done
    if [[ -e "$committed_file" ]]; then
        if [[ ! -f "$committed_file" ]] || [[ ! -r "$committed_file" ]]; then
            echo "ABORT: cannot read committed acknowledgement marker $committed_file" >&2
            return 1
        fi
        c_committed=$(read_kv_field "$committed_file" P4_ACK_COMMITTED 2>/dev/null || true)
        c_ack_log=$(read_kv_field "$committed_file" P4_ACK_LOG 2>/dev/null || true)
        c_basename_ok=$(read_kv_field "$committed_file" P4_ACK_BASENAME_OK 2>/dev/null || true)
        c_msg=$(read_kv_field "$committed_file" P4_ACK_MSG 2>/dev/null || true)
        c_next_log=$(read_kv_field "$committed_file" P4_ACK_NEXT_LOG 2>/dev/null || true)
        c_record_id=$(read_kv_field "$committed_file" P4_ACK_RECORD_ID 2>/dev/null || true)
        c_next_record_id=$(read_kv_field "$committed_file" P4_ACK_NEXT_RECORD_ID 2>/dev/null || true)
        if [[ "${c_committed:-0}" -ne 1 ]] || [[ -z "$c_ack_log" ]]; then
            echo "ABORT: invalid committed acknowledgement marker $committed_file" >&2
            return 1
        fi
        verify_recovery_record_id "$bdf" "$record_id" "$c_record_id" "$c_ack_log" "pending quarantine clearance completion" || return 1
        if ack_log_matches_record "$ack" "$c_ack_log" "${c_basename_ok:-0}"; then
            check_pending_ack_ambiguity "$bdf" "$qfile" "$ack" "$record_id" "$c_ack_log" "$c_record_id" || return 1
            host_health
            verify_vfio_device "$bdf"
            finalize_ack_transition "$bdf" "$transition_file" "$committed_file" "$receipt_file" "$c_ack_log" "${c_basename_ok:-0}" "$c_msg" "$c_next_log" "$c_record_id" "$c_next_record_id"
            return $?
        fi
        echo "ABORT: pending quarantine clearance completion for $bdf expects --ack-log matching $c_ack_log (got $ack)" >&2
        return 1
    fi
    if [[ -e "$receipt_file" ]]; then
        if ! is_readable_regular_file "$receipt_file"; then
            echo "ABORT: cannot read quarantine completion receipt $receipt_file" >&2
            return 1
        fi
        r_status=$(read_kv_field "$receipt_file" P4_ACK_STATUS 2>/dev/null || true)
        r_synced=$(read_kv_field "$receipt_file" P4_ACK_DIR_SYNCED 2>/dev/null || true)
        r_ack_log=$(read_kv_field "$receipt_file" P4_ACK_LOG 2>/dev/null || true)
        r_basename_ok=$(read_kv_field "$receipt_file" P4_ACK_BASENAME_OK 2>/dev/null || true)
        r_msg=$(read_kv_field "$receipt_file" P4_ACK_MSG 2>/dev/null || true)
        r_next_log=$(read_kv_field "$receipt_file" P4_ACK_NEXT_LOG 2>/dev/null || true)
        r_record_id=$(read_kv_field "$receipt_file" P4_ACK_RECORD_ID 2>/dev/null || true)
        r_next_record_id=$(read_kv_field "$receipt_file" P4_ACK_NEXT_RECORD_ID 2>/dev/null || true)
        if [[ "$r_synced" != "1" ]] || [[ "$r_status" != "committed" ]]; then
            if [[ -z "$r_ack_log" ]]; then
                echo "ABORT: invalid quarantine completion receipt $receipt_file" >&2
                return 1
            fi
            verify_recovery_record_id "$bdf" "$record_id" "$r_record_id" "$r_ack_log" "pending quarantine clearance completion" || return 1
            if ack_log_matches_record "$ack" "$r_ack_log" "${r_basename_ok:-0}"; then
                check_pending_ack_ambiguity "$bdf" "$qfile" "$ack" "$record_id" "$r_ack_log" "$r_record_id" || return 1
                host_health
                verify_vfio_device "$bdf"
                finalize_ack_transition "$bdf" "$transition_file" "$committed_file" "$receipt_file" "$r_ack_log" "${r_basename_ok:-0}" "$r_msg" "$r_next_log" "$r_record_id" "$r_next_record_id" 1 || return 1
                replay_completed_ack_receipt "$bdf" "$receipt_file" "$qfile" "$legacy_qfile" "$r_ack_log" "$r_msg" "${pending_files[@]}"
                return $?
            fi
            echo "ABORT: pending quarantine clearance completion for $bdf expects --ack-log matching $r_ack_log (got $ack)" >&2
            return 1
        fi
        completed_receipt_present=1
        last_committed_log=$r_ack_log
    fi
    if [[ -e "$transition_file" ]]; then
        if [[ ! -f "$transition_file" ]] || [[ ! -r "$transition_file" ]]; then
            echo "ABORT: cannot read transition journal $transition_file" >&2
            return 1
        fi
        t_committed=$(read_kv_field "$transition_file" P4_ACK_COMMITTED 2>/dev/null || true)
        t_ack_log=$(read_kv_field "$transition_file" P4_ACK_LOG 2>/dev/null || true)
        t_basename_ok=$(read_kv_field "$transition_file" P4_ACK_BASENAME_OK 2>/dev/null || true)
        t_new_sha=$(read_kv_field "$transition_file" P4_ACK_NEW_QFILE_SHA256 2>/dev/null || true)
        t_old_sha=$(read_kv_field "$transition_file" P4_ACK_OLD_QFILE_SHA256 2>/dev/null || true)
        t_staged_sha=$(read_kv_field "$transition_file" P4_ACK_STAGED_QFILE_SHA256 2>/dev/null || true)
        t_final_unlink=$(read_kv_field "$transition_file" P4_ACK_FINAL_UNLINK 2>/dev/null || true)
        t_unlink_next=$(read_kv_field "$transition_file" P4_ACK_UNLINK_NEXT 2>/dev/null || true)
        t_msg=$(read_kv_field "$transition_file" P4_ACK_MSG 2>/dev/null || true)
        t_next_log=$(read_kv_field "$transition_file" P4_ACK_NEXT_LOG 2>/dev/null || true)
        t_record_id=$(read_kv_field "$transition_file" P4_ACK_RECORD_ID 2>/dev/null || true)
        t_next_record_id=$(read_kv_field "$transition_file" P4_ACK_NEXT_RECORD_ID 2>/dev/null || true)
        if [[ -z "$t_ack_log" ]]; then
            echo "ABORT: invalid transition journal $transition_file" >&2
            return 1
        fi
        if [[ "${t_committed:-0}" -eq 1 ]]; then
            verify_recovery_record_id "$bdf" "$record_id" "$t_record_id" "$t_ack_log" "pending quarantine clearance completion" || return 1
            if ack_log_matches_record "$ack" "$t_ack_log" "${t_basename_ok:-0}"; then
                check_pending_ack_ambiguity "$bdf" "$qfile" "$ack" "$record_id" "$t_ack_log" "$t_record_id" || return 1
                host_health
                verify_vfio_device "$bdf"
                finalize_ack_transition "$bdf" "$transition_file" "$committed_file" "$receipt_file" "$t_ack_log" "${t_basename_ok:-0}" "$t_msg" "$t_next_log" "$t_record_id" "$t_next_record_id"
                return $?
            fi
            echo "ABORT: pending quarantine clearance completion for $bdf expects --ack-log matching $t_ack_log (got $ack)" >&2
            return 1
        fi
        if [[ "${t_final_unlink:-0}" -eq 1 ]]; then
            if [[ ${#pending_files[@]} -eq 0 ]]; then
                if [[ ! -e "$qfile" ]] && [[ ! -L "$qfile" ]]; then
                    verify_recovery_record_id "$bdf" "$record_id" "$t_record_id" "$t_ack_log" "pending quarantine clearance completion" || return 1
                    if ! ack_log_matches_record "$ack" "$t_ack_log" "${t_basename_ok:-0}"; then
                        echo "ABORT: pending quarantine clearance completion for $bdf expects --ack-log matching $t_ack_log (got $ack)" >&2
                        return 1
                    fi
                    host_health
                    verify_vfio_device "$bdf"
                    if [[ ${#clearing_files[@]} -gt 0 ]]; then
                        rm -f -- "${clearing_files[@]}"
                    fi
                    if [[ -n "$t_unlink_next" ]]; then
                        rm -f -- "$t_unlink_next"
                    fi
                    if ! sync -f "$host_state/quarantine"; then
                        echo "ABORT: failed to flush quarantine directory after clearing $bdf" >&2
                        return 1
                    fi
                    finalize_ack_transition "$bdf" "$transition_file" "$committed_file" "$receipt_file" "$t_ack_log" "${t_basename_ok:-0}" "$t_msg" "" "$t_record_id" ""
                    return $?
                elif [[ -f "$qfile" ]] && [[ -r "$qfile" ]] && { [[ -n "$t_old_sha" ]] || [[ -n "$t_staged_sha" ]]; }; then
                    current_q_sha=$(sha256sum < "$qfile" | cut -d ' ' -f1)
                    if { [[ -n "$t_old_sha" ]] && [[ "$current_q_sha" == "$t_old_sha" ]]; } ||
                        { [[ -n "$t_staged_sha" ]] && [[ "$current_q_sha" == "$t_staged_sha" ]]; }; then
                        verify_recovery_record_id "$bdf" "$record_id" "$t_record_id" "$t_ack_log" "pending quarantine clearance completion" || return 1
                        if ! ack_log_matches_record "$ack" "$t_ack_log" "${t_basename_ok:-0}"; then
                            echo "ABORT: pending quarantine clearance completion for $bdf expects --ack-log matching $t_ack_log (got $ack)" >&2
                            return 1
                        fi
                        host_health
                        verify_vfio_device "$bdf"
                        if [[ ${#clearing_files[@]} -gt 0 ]]; then
                            rm -f -- "${clearing_files[@]}"
                        fi
                        if [[ -n "$t_unlink_next" ]]; then
                            rm -f -- "$t_unlink_next"
                        fi
                        rm -f -- "$qfile"
                        if ! sync -f "$host_state/quarantine"; then
                            echo "ABORT: failed to flush quarantine directory after clearing $bdf" >&2
                            return 1
                        fi
                        finalize_ack_transition "$bdf" "$transition_file" "$committed_file" "$receipt_file" "$t_ack_log" "${t_basename_ok:-0}" "$t_msg" "" "$t_record_id" ""
                        return $?
                    fi
                fi
            fi
        elif [[ -f "$qfile" ]] && [[ -r "$qfile" ]]; then
            current_q_sha=$(sha256sum < "$qfile" | cut -d ' ' -f1)
            if [[ -n "$t_new_sha" ]] && [[ "$current_q_sha" == "$t_new_sha" ]]; then
                verify_recovery_record_id "$bdf" "$record_id" "$t_record_id" "$t_ack_log" "pending quarantine clearance completion" || return 1
                if ! ack_log_matches_record "$ack" "$t_ack_log" "${t_basename_ok:-0}"; then
                    echo "ABORT: pending quarantine clearance completion for $bdf expects --ack-log matching $t_ack_log (got $ack)" >&2
                    return 1
                fi
                host_health
                verify_vfio_device "$bdf"
                if ! sync -f "$qfile"; then
                    echo "ABORT: failed to flush quarantine marker $qfile to durable storage" >&2
                    return 1
                fi
                if [[ ${#clearing_files[@]} -gt 0 ]]; then
                    rm -f -- "${clearing_files[@]}"
                fi
                if [[ -n "$t_unlink_next" ]]; then
                    rm -f -- "$t_unlink_next"
                fi
                if ! sync -f "$host_state/quarantine"; then
                    echo "ABORT: failed to flush quarantine directory after clearing $bdf" >&2
                    return 1
                fi
                finalize_ack_transition "$bdf" "$transition_file" "$committed_file" "$receipt_file" "$t_ack_log" "${t_basename_ok:-0}" "$t_msg" "$t_next_log" "$t_record_id" "$t_next_record_id"
                return $?
            fi
        fi
        if [[ "${t_final_unlink:-0}" -eq 0 ]] && [[ ${#clearing_files[@]} -gt 0 ]] && { [[ ! -e "$qfile" ]] || is_queue_gate_file "$qfile"; }; then
            verify_recovery_record_id "$bdf" "$record_id" "$t_record_id" "$t_ack_log" "pending quarantine clearance completion" || return 1
            if ! ack_log_matches_record "$ack" "$t_ack_log" "${t_basename_ok:-0}"; then
                echo "ABORT: pending quarantine clearance completion for $bdf expects --ack-log matching $t_ack_log (got $ack)" >&2
                return 1
            fi
            local cf
            for cf in "${clearing_files[@]}"; do
                if [[ -L "$cf" ]] || [[ ! -f "$cf" ]]; then
                    echo "ABORT: invalid .clearing quarantine marker $cf" >&2
                    return 1
                fi
                if ! mv -f -- "$cf" "${cf%.clearing}"; then
                    echo "ABORT: cannot restore pending quarantine marker $cf" >&2
                    return 1
                fi
            done
            if ! sync -f "$host_state/quarantine"; then
                echo "ABORT: failed to flush quarantine directory after restoring .clearing markers for $bdf" >&2
                return 1
            fi
            if ! rm -f -- "$transition_file" || ! sync -f "$host_state/quarantine"; then
                echo "ABORT: cannot clear transition journal $transition_file after restoring .clearing markers for $bdf" >&2
                return 1
            fi
            clearing_files=()
            pending_files=()
            shopt -s nullglob
            raw_pending=("$host_state/quarantine/$bdf.pending."*)
            shopt -u nullglob
            for pf in "${raw_pending[@]}"; do
                if [[ "$pf" == *.clearing ]]; then
                    clearing_files+=("$pf")
                else
                    pending_files+=("$pf")
                fi
            done
        fi
    fi
    if is_queue_gate_file "$qfile"; then
        if ! active_file=$(resolve_queue_head "$bdf" "$qfile"); then
            echo "ABORT: queue-gate marker $qfile has no pending quarantine records for $bdf" >&2
            return 1
        fi
    elif [[ -e "$qfile" ]]; then
        active_file=$qfile
    elif [[ ${#pending_files[@]} -gt 0 ]]; then
        active_file=${pending_files[0]}
    elif [[ "$completed_receipt_present" -eq 1 ]] && [[ -n "$r_ack_log" ]] && ack_log_matches_record "$ack" "$r_ack_log" "${r_basename_ok:-0}"; then
        verify_recovery_record_id "$bdf" "$record_id" "$r_record_id" "$r_ack_log" "completed receipt" || return 1
        replay_completed_ack_receipt "$bdf" "$receipt_file" "$qfile" "$legacy_qfile" "$r_ack_log" "$r_msg" "${pending_files[@]}"
        return $?
    elif [[ -e "$legacy_qfile" ]] || [[ -L "$legacy_qfile" ]]; then
        echo "Legacy quarantine marker exists at $legacy_qfile; run tests/p4/run_matched_guest.sh --migrate-legacy-quarantine before clearing" >&2
        return 1
    else
        if [[ -n "$last_committed_log" ]]; then
            echo "No active quarantine record for $bdf at $qfile (last committed clearance: $last_committed_log)" >&2
        else
            echo "No active quarantine record for $bdf at $qfile" >&2
        fi
        return 1
    fi
    if [[ -L "$active_file" ]] || [[ ! -f "$active_file" ]] || [[ ! -r "$active_file" ]]; then
        echo "ABORT: cannot read quarantine marker $active_file" >&2
        return 1
    fi
    recorded_log=$(read_kv_field "$active_file" P4_LOG 2>/dev/null || true)
    if [[ -z "$recorded_log" ]]; then
        echo "ABORT: missing P4_LOG in $active_file" >&2
        return 1
    fi
    active_record_id=$(quarantine_record_id "$active_file" "$bdf") || return 1
    if [[ -e "$qfile" ]] && ! is_queue_gate_file "$qfile" && [[ -r "$qfile" ]]; then
        rec_log=$(read_kv_field "$qfile" P4_LOG 2>/dev/null || true)
        [[ -z "$rec_log" ]] || all_logs+=("$rec_log")
    fi
    if [[ "$active_file" == *.clearing ]]; then
        all_logs+=("$recorded_log")
    fi
    for pf in "${pending_files[@]}"; do
        if [[ -L "$pf" ]] || [[ ! -r "$pf" ]]; then
            echo "ABORT: invalid pending quarantine marker $pf" >&2
            return 1
        fi
        if [[ "$pf" != "$active_file" ]] && records_equivalent_files "$active_file" "$pf"; then
            dup_staging_files+=("$pf")
            continue
        fi
        if [[ "$pf" != "$active_file" ]]; then
            remaining_files+=("$pf")
        fi
        rec_log=$(read_kv_field "$pf" P4_LOG 2>/dev/null || true)
        [[ -z "$rec_log" ]] || all_logs+=("$rec_log")
    done
    if [[ "$recorded_log" != /* ]] && [[ "$recorded_log" != */* ]]; then
        for rec_log in "${all_logs[@]}"; do
            if [[ "$(basename -- "$rec_log")" == "$recorded_log" ]]; then
                basename_count=$((basename_count + 1))
            fi
        done
        if [[ "$basename_count" -ne 1 ]]; then
            recorded_basename_ambiguous=1
        else
            basename_ok=1
        fi
    fi
    if ack_log_matches_record "$ack" "$recorded_log" "$basename_ok"; then
        ack_matched=1
    fi
    if [[ "$completed_receipt_present" -eq 1 ]] && [[ -n "$r_ack_log" ]] &&
        ack_log_matches_record "$ack" "$r_ack_log" "${r_basename_ok:-0}"; then
        receipt_matched=1
    fi
    if [[ -n "$record_id" ]]; then
        if [[ "$receipt_matched" -eq 1 ]] && [[ -n "$r_record_id" ]] &&
            [[ "$record_id" == "$r_record_id" ]] && [[ "$record_id" != "$active_record_id" ]]; then
            replay_completed_ack_receipt "$bdf" "$receipt_file" "$qfile" "$legacy_qfile" "$r_ack_log" "$r_msg" "${pending_files[@]}"
            return $?
        fi
        if [[ "$record_id" != "$active_record_id" ]]; then
            echo "ABORT: --record-id ($record_id) does not match active quarantine record ($active_record_id) for $bdf" >&2
            return 1
        fi
        if [[ "$recorded_basename_ambiguous" -eq 1 ]]; then
            if [[ "$ack" != /* ]] || [[ -L "$ack" ]] || [[ ! -f "$ack" ]] || [[ "$(basename -- "$ack")" != "$recorded_log" ]]; then
                echo "ABORT: disambiguating legacy basename P4_LOG ($recorded_log) with --record-id $active_record_id requires an existing absolute non-symlink regular file path with basename $recorded_log (got $ack)" >&2
                return 1
            fi
            for queued_log in "${all_logs[@]}"; do
                if [[ "$queued_log" == */* ]] && log_paths_equivalent "$ack" "$queued_log"; then
                    echo "ABORT: --ack-log ($ack) matches another queued quarantine record, not legacy basename head $active_record_id" >&2
                    return 1
                fi
            done
            recorded_log=$(canonical_log_path "$ack") || return 1
            basename_ok=0
            ack_matched=1
        fi
    elif [[ "$ack_matched" -eq 1 ]] && [[ "$receipt_matched" -eq 1 ]] &&
        records_conflict_ack_path "$recorded_log" "$r_ack_log"; then
        local quoted_rec_log quoted_rcpt_log
        printf -v quoted_rec_log '%q' "$recorded_log"
        printf -v quoted_rcpt_log '%q' "$r_ack_log"
        echo "ABORT: --ack-log ($ack) matches both completed receipt (P4_RECORD_ID=${r_record_id:-unknown}) and active quarantine record (P4_RECORD_ID=$active_record_id) for $bdf; re-run with --record-id:" >&2
        if [[ -n "$r_record_id" ]]; then
            echo "  Retry/finish receipt: tests/p4/run_matched_guest.sh --clear-quarantine $bdf --ack-log $quoted_rcpt_log --record-id $r_record_id" >&2
        fi
        echo "  Clear active record:  tests/p4/run_matched_guest.sh --clear-quarantine $bdf --ack-log $quoted_rec_log --record-id $active_record_id" >&2
        return 1
    elif [[ -z "$record_id" ]] && [[ "$ack_matched" -eq 1 ]] && [[ ${#remaining_files[@]} -gt 0 ]]; then
        local shared_count=1
        for pf in "${remaining_files[@]}"; do
            rec_log=$(read_kv_field "$pf" P4_LOG 2>/dev/null || true)
            [[ -n "$rec_log" ]] || continue
            if records_share_ack_path "$recorded_log" "$rec_log" ||
                { [[ "$recorded_log" == */* ]] && [[ "$rec_log" != */* ]] && [[ "$(basename -- "$recorded_log")" == "$rec_log" ]]; } ||
                { [[ "$recorded_log" != */* ]] && [[ "$rec_log" == */* ]] && [[ "$(basename -- "$rec_log")" == "$recorded_log" ]]; }; then
                shared_count=$((shared_count + 1))
            fi
        done
        if [[ "$shared_count" -gt 1 ]]; then
            local quoted_rec_log
            printf -v quoted_rec_log '%q' "$recorded_log"
            echo "ABORT: --ack-log ($ack) matches $shared_count queued quarantine records for $bdf; re-run with the head's --record-id:" >&2
            echo "  tests/p4/run_matched_guest.sh --clear-quarantine $bdf --ack-log $quoted_rec_log --record-id $active_record_id" >&2
            return 1
        fi
    fi
    if [[ "$ack_matched" -ne 1 ]]; then
        if [[ "$receipt_matched" -eq 1 ]]; then
            for queued_log in "${all_logs[@]}"; do
                if [[ "$queued_log" == */* ]] && ack_log_matches_record "$ack" "$queued_log" 0; then
                    ack_targets_queued=1
                    break
                elif [[ "$queued_log" != /* ]] && [[ "$queued_log" != */* ]] && ack_log_matches_record "$ack" "$queued_log" 1; then
                    ack_targets_queued=1
                    break
                fi
            done
            if [[ "$ack_targets_queued" -eq 0 ]]; then
                replay_completed_ack_receipt "$bdf" "$receipt_file" "$qfile" "$legacy_qfile" "$r_ack_log" "$r_msg" "${pending_files[@]}"
                return $?
            fi
        fi
        if [[ "$recorded_basename_ambiguous" -eq 1 ]]; then
            echo "ABORT: legacy basename P4_LOG ($recorded_log) is ambiguous across $basename_count queued records for $bdf (P4_RECORD_ID=$active_record_id); verify the head record's original absolute log path and clear with:" >&2
            echo "  tests/p4/run_matched_guest.sh --clear-quarantine $bdf --ack-log <verified-absolute-log-path> --record-id $active_record_id" >&2
            return 1
        fi
        echo "ABORT: --ack-log ($ack) does not match recorded P4_LOG ($recorded_log) in $active_file" >&2
        return 1
    fi
    host_health
    verify_vfio_device "$bdf"
    ack_save_log=$recorded_log
    ack_save_basename_ok=$basename_ok
    if [[ "$recorded_log" != */* ]] && [[ "$ack" == /* ]]; then
        ack_save_log=$(canonical_log_path "$ack") || return 1
        ack_save_basename_ok=0
    fi
    if [[ ${#remaining_files[@]} -ge 2 ]]; then
        next_pending=${remaining_files[0]}
        if [[ -L "$next_pending" ]] || [[ ! -r "$next_pending" ]]; then
            echo "ABORT: invalid pending quarantine marker $next_pending" >&2
            return 1
        fi
        next_log=$(read_kv_field "$next_pending" P4_LOG 2>/dev/null || true)
        next_record_id=$(quarantine_record_id "$next_pending" "$bdf" 2>/dev/null || true)
        stage_file=$(umask 077 && mktemp "$host_state/quarantine/.$bdf.stage.XXXXXX") || return 1
        if ! stage_queue_gate_file "$stage_file" "$bdf" "$next_pending" "${#remaining_files[@]}"; then
            rm -f -- "$stage_file"
            return 1
        fi
        new_sha=$(sha256sum < "$stage_file" | cut -d ' ' -f1)
        printf -v ack_msg 'Cleared quarantine for %s (acknowledged %s); %s queued records remain (next P4_LOG=%s)' \
            "$bdf" "$ack_save_log" "${#remaining_files[@]}" "${next_log:-unknown}"
        if ! write_ack_transition_file "$transition_file" "$ack_save_log" "$ack_save_basename_ok" "$new_sha" "" 0 "" "$ack_msg" "$next_log" "" "$active_record_id" "$next_record_id"; then
            rm -f -- "$stage_file"
            return 1
        fi
        commit_staged_queue_advance "$bdf" "$active_file" "$qfile" "$stage_file" "$transition_file" "$committed_file" "$receipt_file" \
            "$ack_save_log" "$ack_save_basename_ok" "$ack_msg" "$next_log" "$active_record_id" "$next_record_id" \
            "queue-gate marker" "" "${dup_staging_files[@]}"
        return $?
    fi
    if [[ ${#remaining_files[@]} -eq 1 ]]; then
        next_pending=${remaining_files[0]}
        if [[ -L "$next_pending" ]] || [[ ! -r "$next_pending" ]]; then
            echo "ABORT: invalid pending quarantine marker $next_pending" >&2
            return 1
        fi
        next_log=$(read_kv_field "$next_pending" P4_LOG 2>/dev/null || true)
        next_record_id=$(quarantine_record_id "$next_pending" "$bdf" 2>/dev/null || true)
        stage_file=$(umask 077 && mktemp "$host_state/quarantine/.$bdf.stage.XXXXXX") || return 1
        if ! stage_quarantine_copy "$next_pending" "$stage_file"; then
            rm -f -- "$stage_file"
            return 1
        fi
        new_sha=$(sha256sum < "$stage_file" | cut -d ' ' -f1)
        printf -v ack_msg 'Cleared quarantine for %s (acknowledged %s); promoted remaining pending record (1 remaining, next P4_LOG=%s)' \
            "$bdf" "$ack_save_log" "${next_log:-unknown}"
        if ! write_ack_transition_file "$transition_file" "$ack_save_log" "$ack_save_basename_ok" "$new_sha" "" 0 "$next_pending" "$ack_msg" "$next_log" "" "$active_record_id" "$next_record_id"; then
            rm -f -- "$stage_file"
            return 1
        fi
        commit_staged_queue_advance "$bdf" "$active_file" "$qfile" "$stage_file" "$transition_file" "$committed_file" "$receipt_file" \
            "$ack_save_log" "$ack_save_basename_ok" "$ack_msg" "$next_log" "$active_record_id" "$next_record_id" \
            "promoted quarantine marker" "$next_pending" "${dup_staging_files[@]}"
        return $?
    fi
    old_q_sha=
    if [[ -f "$qfile" ]] && [[ -r "$qfile" ]]; then
        old_q_sha=$(sha256sum < "$qfile" | cut -d ' ' -f1)
    fi
    staged_sha=
    stage_file=
    local replace_gate=0 moved_any=0
    if [[ "$active_file" != "$qfile" ]] && is_queue_gate_file "$qfile"; then
        replace_gate=1
        stage_file=$(umask 077 && mktemp "$host_state/quarantine/.$bdf.stage.XXXXXX") || return 1
        if ! stage_quarantine_copy "$active_file" "$stage_file"; then
            rm -f -- "$stage_file"
            return 1
        fi
        staged_sha=$(sha256sum < "$stage_file" | cut -d ' ' -f1)
    fi
    printf -v ack_msg 'Cleared quarantine for %s (acknowledged %s)' "$bdf" "$ack_save_log"
    if ! write_ack_transition_file "$transition_file" "$ack_save_log" "$ack_save_basename_ok" "" "$old_q_sha" 1 "" "$ack_msg" "" "$staged_sha" "$active_record_id" ""; then
        [[ -z "$stage_file" ]] || rm -f -- "$stage_file"
        return 1
    fi
    for pf in "${dup_staging_files[@]}"; do
        if [[ -e "$pf" ]]; then
            if ! mv -f -- "$pf" "${pf}.clearing"; then
                [[ -z "$stage_file" ]] || rm -f -- "$stage_file"
                [[ "$moved_any" -ne 0 ]] || rm -f -- "$transition_file"
                echo "ABORT: cannot retire duplicate pending quarantine marker $pf" >&2
                return 1
            fi
            clearing_files+=("${pf}.clearing")
            moved_any=1
        fi
    done
    if [[ "$replace_gate" -eq 1 ]]; then
        if ! mv -f -- "$stage_file" "$qfile"; then
            rm -f -- "$stage_file"
            [[ "$moved_any" -ne 0 ]] || rm -f -- "$transition_file"
            return 1
        fi
        moved_any=1
        if ! sync -f "$qfile"; then
            echo "ABORT: failed to flush final quarantine marker $qfile to durable storage" >&2
            return 1
        fi
    fi
    if [[ "$active_file" != "$qfile" ]]; then
        if [[ "$active_file" == *.clearing ]]; then
            clearing_files+=("$active_file")
        elif [[ -e "$active_file" ]]; then
            if ! mv -f -- "$active_file" "${active_file}.clearing"; then
                [[ "$moved_any" -ne 0 ]] || rm -f -- "$transition_file"
                echo "ABORT: cannot retire pending quarantine marker $active_file" >&2
                return 1
            fi
            clearing_files+=("${active_file}.clearing")
        fi
    fi
    if [[ ${#clearing_files[@]} -gt 0 ]]; then
        rm -f -- "${clearing_files[@]}"
    fi
    if [[ -e "$qfile" ]] || [[ -L "$qfile" ]]; then
        rm -f -- "$qfile"
    fi
    if ! sync -f "$host_state/quarantine"; then
        echo "ABORT: failed to flush quarantine directory after clearing $bdf" >&2
        return 1
    fi
    finalize_ack_transition "$bdf" "$transition_file" "$committed_file" "$receipt_file" "$ack_save_log" "$ack_save_basename_ok" "$ack_msg" "" "$active_record_id" ""
    return $?
}

quarantine_status() {
    local bdf=$1 qfile legacy_qfile transition_file committed_file receipt_file
    local -a raw_pending=() pending_files=() retire_journals=()
    local pf r_status r_synced head_file= rec_id=
    if [[ ! "$bdf" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]; then
        echo "Invalid PCI BDF: $bdf" >&2
        return 1
    fi
    qfile=$(quarantine_path "$bdf")
    legacy_qfile=$(legacy_quarantine_path "$bdf")
    transition_file="$host_state/quarantine/.$bdf.ack-transition"
    committed_file="$host_state/quarantine/.$bdf.ack-committed"
    receipt_file="$host_state/quarantine/.$bdf.ack-receipt"
    shopt -s nullglob
    raw_pending=("$host_state/quarantine/$bdf.pending."*)
    retire_journals=("$host_state/quarantine/.$bdf.legacy-retire."*)
    shopt -u nullglob
    for pf in "${raw_pending[@]}"; do
        [[ "$pf" == *.clearing ]] || pending_files+=("$pf")
    done
    if [[ -e "$committed_file" ]] || [[ -L "$committed_file" ]]; then
        printf 'P4_QUARANTINE_STATE=committed_pending_flush\nP4_QUARANTINE_FILE=%s\n' "$committed_file"
        cat "$committed_file" 2>/dev/null || true
        return 0
    fi
    if [[ -e "$receipt_file" ]] || [[ -L "$receipt_file" ]]; then
        if ! is_readable_regular_file "$receipt_file"; then
            printf 'P4_QUARANTINE_STATE=invalid_receipt\nP4_QUARANTINE_FILE=%s\n' "$receipt_file"
            return 1
        fi
        r_status=$(read_kv_field "$receipt_file" P4_ACK_STATUS 2>/dev/null || true)
        r_synced=$(read_kv_field "$receipt_file" P4_ACK_DIR_SYNCED 2>/dev/null || true)
        if [[ "$r_synced" != "1" ]] || [[ "$r_status" != "committed" ]]; then
            printf 'P4_QUARANTINE_STATE=committed_pending_flush\nP4_QUARANTINE_FILE=%s\n' "$receipt_file"
            cat "$receipt_file" 2>/dev/null || true
            return 0
        fi
    fi
    if [[ -e "$transition_file" ]] || [[ -L "$transition_file" ]]; then
        printf 'P4_QUARANTINE_STATE=transition\nP4_QUARANTINE_FILE=%s\n' "$transition_file"
        cat "$transition_file" 2>/dev/null || true
        return 0
    fi
    if is_queue_gate_file "$qfile"; then
        printf 'P4_QUARANTINE_STATE=queued\nP4_QUARANTINE_FILE=%s\n' "$qfile"
        head_file=$(resolve_queue_head "$bdf" "$qfile" 2>/dev/null || true)
        if [[ -n "$head_file" ]]; then
            rec_id=$(quarantine_record_id "$head_file" "$bdf" 2>/dev/null || true)
            [[ -z "$rec_id" ]] || printf 'P4_RECORD_ID=%s\n' "$rec_id"
        fi
        cat "$qfile" 2>/dev/null || true
        return 0
    fi
    if [[ -e "$qfile" ]] || [[ -L "$qfile" ]]; then
        printf 'P4_QUARANTINE_STATE=active\nP4_QUARANTINE_FILE=%s\n' "$qfile"
        rec_id=$(quarantine_record_id "$qfile" "$bdf" 2>/dev/null || true)
        [[ -z "$rec_id" ]] || printf 'P4_RECORD_ID=%s\n' "$rec_id"
        cat "$qfile" 2>/dev/null || true
        return 0
    fi
    if [[ ${#pending_files[@]} -gt 0 ]]; then
        printf 'P4_QUARANTINE_STATE=queued\nP4_QUARANTINE_FILE=%s\n' "${pending_files[0]}"
        rec_id=$(quarantine_record_id "${pending_files[0]}" "$bdf" 2>/dev/null || true)
        [[ -z "$rec_id" ]] || printf 'P4_RECORD_ID=%s\n' "$rec_id"
        cat "${pending_files[0]}" 2>/dev/null || true
        return 0
    fi
    if [[ -e "$legacy_qfile" ]] || [[ -L "$legacy_qfile" ]]; then
        printf 'P4_QUARANTINE_STATE=legacy\nP4_QUARANTINE_FILE=%s\n' "$legacy_qfile"
        cat "$legacy_qfile" 2>/dev/null || true
        return 0
    fi
    if [[ ${#retire_journals[@]} -gt 0 ]]; then
        printf 'P4_QUARANTINE_STATE=legacy_retire\nP4_QUARANTINE_FILE=%s\n' "${retire_journals[0]}"
        cat "${retire_journals[0]}" 2>/dev/null || true
        return 0
    fi
    if [[ -f "$receipt_file" ]] && [[ -r "$receipt_file" ]]; then
        printf 'P4_QUARANTINE_STATE=committed\nP4_QUARANTINE_FILE=%s\n' "$receipt_file"
        cat "$receipt_file" 2>/dev/null || true
        return 0
    fi
    printf 'P4_QUARANTINE_STATE=none\n'
}

run_matched_guest_main() {
local gen_id=${P4_GENERATION:-}
local pair_token=${P4_PAIR_TOKEN:-}
local clear_quarantine_bdf=
local status_quarantine_bdf=
local ack_log=
local record_id=
local migrate_legacy=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --generation)
            gen_id=${2:?expected generation SHA-256 after --generation}
            shift 2
            ;;
        --pair-token)
            pair_token=${2:?expected pair token after --pair-token}
            shift 2
            ;;
        --clear-quarantine)
            clear_quarantine_bdf=${2:?expected PCI BDF after --clear-quarantine}
            shift 2
            ;;
        --quarantine-status)
            status_quarantine_bdf=${2:?expected PCI BDF after --quarantine-status}
            shift 2
            ;;
        --ack-log)
            ack_log=${2:?expected log path or basename after --ack-log}
            shift 2
            ;;
        --record-id)
            record_id=${2:?expected quarantine record ID after --record-id}
            shift 2
            ;;
        --migrate-legacy-quarantine)
            migrate_legacy=1
            shift
            ;;
        --)
            shift
            break
            ;;
        *)
            break
            ;;
    esac
done
if [[ "$migrate_legacy" -eq 1 ]] && [[ -n "${clear_quarantine_bdf:-}" || -n "${status_quarantine_bdf:-}" || -n "${ack_log:-}" || -n "${record_id:-}" ]]; then
    echo "Cannot combine --migrate-legacy-quarantine with --clear-quarantine, --quarantine-status, --ack-log, or --record-id" >&2
    exit 2
fi
if [[ -n "${status_quarantine_bdf:-}" ]] && [[ -n "${clear_quarantine_bdf:-}" || -n "${ack_log:-}" || -n "${record_id:-}" ]]; then
    echo "Cannot combine --quarantine-status with --clear-quarantine, --ack-log, or --record-id" >&2
    exit 2
fi
if [[ -n "${status_quarantine_bdf:-}" ]]; then
    test "$#" -eq 0
    ensure_host_state_dir
    acquire_device_lock "$status_quarantine_bdf" || return 1
    quarantine_status "$status_quarantine_bdf"
    return $?
fi
if [[ "$migrate_legacy" -eq 1 ]]; then
    ensure_host_state_dir
    exec 9<>"$host_state/ao-p4-guest.lock"
    flock -n 9 || { echo 'P4 guest lock busy' >&2; exit 1; }
    migrate_legacy_quarantine "$@"
    return 0
fi
if [[ -n "${clear_quarantine_bdf:-}" ]]; then
    test "$#" -eq 0
    ensure_host_state_dir
    exec 9<>"$host_state/ao-p4-guest.lock"
    flock -n 9 || { echo 'P4 guest lock busy' >&2; exit 1; }
    acquire_device_lock "$clear_quarantine_bdf" || return 1
    clear_device_quarantine "$clear_quarantine_bdf" "$ack_log" "$record_id"
    return 0
fi
if [[ -n "$ack_log" ]]; then
    echo "--ack-log requires --clear-quarantine" >&2
    exit 2
fi
if [[ -n "$record_id" ]]; then
    echo "--record-id requires --clear-quarantine" >&2
    exit 2
fi

if [[ -z "$pair_token" ]]; then
    echo "Missing P4 pair token; export P4_PAIR_TOKEN from build_matched_guest.sh --pin or pass --pair-token" >&2
    exit 1
fi
if [[ ! $pair_token =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Invalid P4 pair token: $pair_token" >&2
    exit 1
fi

mode=${1:?expected cuda-stock, cuda-rust, cuda-preflight-stock or cuda-preflight-rust}
case "$mode" in
    cuda-stock|cuda-rust|cuda-preflight-stock|cuda-preflight-rust) guest_mode=${mode#cuda-} ;;
    *) exit 2 ;;
esac

if [[ -z "$gen_id" ]]; then
    if [[ ! -r "$guest/current-generation" ]]; then
        echo "Build the selected guest directory with tests/p4/build_matched_guest.sh" >&2
        exit 1
    fi
    gen_id=$(tr -d '[:space:]' < "$guest/current-generation")
fi
if [[ ! $gen_id =~ ^[0-9a-f]{64}$ ]]; then
    echo "Invalid P4 generation identifier: $gen_id" >&2
    exit 1
fi
gen_dir="$guest/generations/$gen_id"
gen_lock="$guest/generations/$gen_id.lock"
if [[ ! -d "$gen_dir" ]] || [[ ! -r "$gen_dir/inputs.sha256" ]]; then
    echo "Missing built generation $gen_dir; rebuild with tests/p4/build_matched_guest.sh" >&2
    exit 1
fi

exec 8<>"$gen_lock"
flock -s 8
if [[ ! -d "$gen_dir" ]] || [[ ! -r "$gen_dir/inputs.sha256" ]]; then
    echo "Missing built generation $gen_dir; rebuild with tests/p4/build_matched_guest.sh" >&2
    exit 1
fi

inputs_digest=$(sha256sum < "$gen_dir/inputs.sha256" | cut -d ' ' -f1)
sqfs_digest=$(manifest_digest "$gen_dir/inputs.sha256" inputs.sqfs)
guest_inputs_digest=$(manifest_digest "$gen_dir/inputs.sha256" guest-inputs.sha256)
rust_digest=$(manifest_digest "$gen_dir/guest-inputs.sha256" accept/guest/modules/nvidia_rs.ko)
verify_inputs --quiet
pin_generation
case "$guest_mode" in
    preflight-stock|preflight-rust)
        test "$#" -eq 1
        if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
            accel=kvm cpu=host
        else
            accel=tcg cpu=max
        fi
        vfio=()
        ;;
    stock|rust)
        test "$#" -eq 2
        verify_preflights_passed
        ensure_host_state_dir
        exec 9<>"$host_state/ao-p4-guest.lock"
        flock -n 9 || { echo 'P4 guest lock busy' >&2; exit 1; }
        host_health
        bdf=$2
        acquire_device_lock "$bdf" || return 1
        verify_vfio_device "$bdf"
        check_device_quarantine "$bdf"
        p=/sys/bus/pci/devices/$bdf
        ulimit -l 8388608
        accel=kvm cpu=host
        vfio=(-device pcie-root-port,id=rp1,slot=1,chassis=1 -device "vfio-pci,host=$bdf,bus=rp1")
        ;;
    *) exit 2 ;;
esac
rust_args=
case "$guest_mode" in
    preflight-rust|rust)
        trace=0
        if grep -Fxq 'open_trace:bool' "$gen_dir/nvidia_rs.parmtype"; then
            trace=1
        fi
        rust_args=" loglevel=8 p4_open_trace=$trace p4_rust_sha256=$rust_digest"
        ;;
esac
mkdir -p "$guest/log"
log=$(mktemp "$guest/log/$mode.XXXXXX.log")
printf 'Serial log %s\n' "$log"
if (( ${#vfio[@]} )); then
    printf 'P4_HOST_BDF=%s\n' "$bdf" >> "$log"
fi
printf 'P4_GENERATION=%s\n' "$gen_id" >> "$log"
printf 'P4_INPUTS_SHA256=%s\n' "$inputs_digest" >> "$log"
verify_inputs | tee -a "$log"
active_quarantine_bdf=
active_quarantine_reason=
run_pgid=
run_launching=0
pending_signal=
run_status=
stop_run_process_group() {
    local i stat_val warned=0 ps_out live
    if [[ -n "${run_pgid:-}" ]]; then
        kill -TERM -- "-$run_pgid" 2>/dev/null || true
        for (( i = 0; i < 40; i++ )); do
            stat_val=$(ps -o stat= -p "$run_pgid" 2>/dev/null || true)
            if [[ -z "$stat_val" ]] || [[ "$stat_val" == Z* ]]; then
                if ps_out=$(ps -eLo pgid=,stat= 2>/dev/null) && [[ -n "$ps_out" ]]; then
                    if live=$(printf '%s\n' "$ps_out" | awk -v g="$run_pgid" '$1 == g && $2 !~ /^Z/ { n++ } END { print n + 0 }' 2>/dev/null) &&
                        [[ "$live" =~ ^[0-9]+$ ]] && [[ "$live" -eq 0 ]]; then
                        if kill -0 -- "-$run_pgid" 2>/dev/null; then
                            echo "Process group -$run_pgid has only zombie members left; returning" >&2
                        fi
                        wait "$run_pgid" 2>/dev/null || true
                        return 0
                    fi
                fi
            fi
            if ! kill -0 -- "-$run_pgid" 2>/dev/null; then
                wait "$run_pgid" 2>/dev/null || true
                return 0
            fi
            sleep 0.05
        done
        kill -KILL -- "-$run_pgid" 2>/dev/null || true
        i=0
        while kill -0 -- "-$run_pgid" 2>/dev/null; do
            if (( i >= 2 )); then
                if ps_out=$(ps -eLo pgid=,stat= 2>/dev/null) && [[ -n "$ps_out" ]]; then
                    if live=$(printf '%s\n' "$ps_out" | awk -v g="$run_pgid" '$1 == g && $2 !~ /^Z/ { n++ } END { print n + 0 }' 2>/dev/null) &&
                        [[ "$live" =~ ^[0-9]+$ ]] && [[ "$live" -eq 0 ]]; then
                        echo "Process group -$run_pgid has only zombie members left; returning" >&2
                        wait "$run_pgid" 2>/dev/null || true
                        return 0
                    fi
                fi
            fi
            if (( i > 0 && i % 10 == 0 )); then
                kill -KILL -- "-$run_pgid" 2>/dev/null || true
            fi
            if (( i >= 40 && warned == 0 )); then
                warned=1
                echo "Waiting for QEMU process group -$run_pgid to exit after SIGKILL..." >&2
            fi
            sleep 0.05
            i=$((i + 1))
        done
        wait "$run_pgid" 2>/dev/null || true
    fi
}
on_exit_quarantine() {
    if [[ -n "${run_status:-}" ]]; then
        rm -f -- "$run_status"
    fi
    if [[ -n "${active_quarantine_bdf:-}" ]]; then
        mark_quarantine_unresolved "$active_quarantine_bdf" "$active_quarantine_reason" || true
    fi
}
on_signal_quarantine() {
    local sig=$1
    active_quarantine_reason="terminated by signal $sig"
    if [[ "${run_launching:-0}" -eq 1 ]] && [[ -z "${run_pgid:-}" ]]; then
        pending_signal=$sig
        return 0
    fi
    if [[ -n "${active_quarantine_bdf:-}" ]]; then
        mark_quarantine_unresolved "$active_quarantine_bdf" "$active_quarantine_reason" || true
    fi
    stop_run_process_group
    exit 1
}
if (( ${#vfio[@]} )); then
    arm_device_quarantine "$bdf" "$mode" "$gen_id" "$pair_token" "$log"
    active_quarantine_bdf=$bdf
    active_quarantine_reason="interrupted or failed before teardown verification"
fi
trap on_exit_quarantine EXIT
trap 'on_signal_quarantine INT' INT
trap 'on_signal_quarantine TERM' TERM
run_status=$(mktemp "$guest/log/.run-status.XXXXXX")
set +e
run_launching=1
set -m
(
    set +e
    timeout --foreground -k 5 330 "$gen_dir/qemu-system-x86_64" \
        -machine "q35,accel=$accel" -cpu "$cpu" -m 3072 -smp 3 \
        -nodefaults -display none -serial stdio -monitor none -no-reboot -nic none \
        -bios "$gen_dir/bios-256k.bin" \
        -kernel "$gen_dir/vmlinuz" \
        -initrd "$gen_dir/initramfs.cpio.gz" \
        -append "console=ttyS0 rdinit=/init panic=-1 nokaslr pci=realloc p4_mode=$guest_mode p4_gen_sha256=$gen_id p4_sqfs_sha256=$sqfs_digest p4_guest_inputs_sha256=$guest_inputs_digest$rust_args" \
        -drive "file=$gen_dir/inputs.sqfs,if=virtio,format=raw,readonly=on" \
        "${vfio[@]}" </dev/null 2>&1 | tee -a "$log"
    printf '%s %s\n' "${PIPESTATUS[0]}" "${PIPESTATUS[1]}" > "$run_status"
) &
run_pgid=$!
set +m
run_launching=0
if [[ -n "${pending_signal:-}" ]]; then
    active_quarantine_reason="terminated by signal $pending_signal"
    if [[ -n "${active_quarantine_bdf:-}" ]]; then
        mark_quarantine_unresolved "$active_quarantine_bdf" "$active_quarantine_reason" || true
    fi
    stop_run_process_group
    exit 1
fi
wait "$run_pgid"
run_pgid=
set -e
if [[ -s "$run_status" ]]; then
    read -r -a results < "$run_status"
else
    results=(1 1)
fi
rm -f -- "$run_status"
run_status=
if (( ${#vfio[@]} )); then
    active_quarantine_reason="host health or vfio-pci check failed after guest exit"
    host_health
    test -L "$p/driver"
    test "$(basename "$(readlink "$p/driver")")" = vfio-pci
fi
if [ "${results[0]}" -ne 0 ] || [ "${results[1]}" -ne 0 ]; then
    active_quarantine_reason="qemu=${results[0]} serial=${results[1]}"
    printf 'QEMU exit %s, serial recorder exit %s. See %s\n' "${results[@]}" "$log" >&2
    exit 1
fi
active_quarantine_reason="input verification failed after guest exit"
verify_inputs --quiet
echo 'P4_QEMU_EXIT=0' >> "$log"
if ! grep -Eq $'^P4_TEARDOWN_EXIT=0\r?$' "$log" || ! grep -Eq $'^P4_GUEST_EXIT=0\r?$' "$log"; then
    active_quarantine_reason="guest or teardown exit non-zero"
    printf 'Guest or teardown failed. Last recorded steps from %s\n' "$log" >&2
    grep -E '^P4_(MODE|STEP|TEARDOWN_EXIT|GUEST_EXIT)' "$log" | tail -12 >&2
    exit 1
fi
case "$mode" in
    cuda-preflight-*)
        grep -Eq $'^P4_PREFLIGHT_PASS\r?$' "$log"
        record_preflight
        ;;
    cuda-stock|cuda-rust)
        active_quarantine_reason="guest log verification or run recording failed"
        python3 "$repo/tests/p4/compare_cuda_guest.py" --check "$guest_mode" "$log"
        record_physical_run
        release_in_flight_quarantine "$bdf" "$log"
        active_quarantine_bdf=
        trap - EXIT INT TERM
        ;;
esac
}

if [[ "${P4_RUNNER_SOURCE_ONLY:-0}" != 1 ]]; then
    run_matched_guest_main "$@"
fi
