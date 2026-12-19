#!/bin/busybox sh
# This init installs BusyBox links and powers off its disposable guest.
if [ "${1:-}" != --verify-squashfs ] && [ "${1:-}" != --verify-mounted ]; then
    [ "$$" -eq 1 ] || { echo 'Run only as the matched guest init' >&2; exit 1; }
    /bin/busybox --install -s /bin
    mount -t proc proc /proc
    mount -t sysfs sysfs /sys
    mount -t devtmpfs devtmpfs /dev
fi
export LD_LIBRARY_PATH=/lab/cuda11:/lab/lib
bdf=
healthy() {
    taint=$(cat /proc/sys/kernel/tainted) || return 1
    [ "$((taint & 128))" -eq 0 ] || return 1
    # Tasks can exit between glob expansion and reading their stat files.
    if cat /proc/[0-9]*/task/*/stat 2>/dev/null |
        awk '$3 == "D" && $2 ~ /^\((nv_open_q|nvidia)/ { found=1 } END { exit !found }'; then
        return 1
    fi
}

step_with() {
    healthy || { echo P4_UNHEALTHY >&2; return 125; }
    runner=$1; label=$2; limit=$3; shift 3
    printf 'P4_STEP_BEGIN %s\n' "$label"
    read -r step_start _ < /proc/uptime
    rc=0
    "$runner" -s KILL "$limit" "$@" || rc=$?
    read -r step_end _ < /proc/uptime
    printf 'P4_STEP_ELAPSED %s seconds=%s\n' "$label" "$((${step_end%.*} - ${step_start%.*}))"
    printf 'P4_STEP_END %s rc=%s\n' "$label" "$rc"
    return "$rc"
}

step() {
    # Kill the whole process group, including CUDA IPC and worker children.
    step_with /bin/p4-timeout "$@"
}

cmdline_digest() {
    digest=$(tr ' ' '\n' < /proc/cmdline | sed -n "s/^$1=//p")
    if [ "${#digest}" -ne 64 ] || [ -n "$(printf '%s' "$digest" | tr -d '0-9a-f')" ]; then
        printf 'Missing or invalid digest for %s\n' "$1" >&2
        return 1
    fi
    printf '%s' "$digest"
}

verify_squashfs_image() {
    gen_cmd=$(cmdline_digest p4_gen_sha256)
    sqfs_cmd=$(cmdline_digest p4_sqfs_sha256)
    guest_cmd=$(cmdline_digest p4_guest_inputs_sha256)
    sqfs_etc=$(cat /etc/p4-sqfs.sha256)
    guest_etc=$(cat /etc/p4-guest-inputs.sha256)
    guest_actual=$(sha256sum /etc/p4-inputs.sha256 | awk '{print $1}')
    [ "$sqfs_cmd" = "$sqfs_etc" ] || { echo 'SquashFS manifest digest mismatch' >&2; return 1; }
    [ "$guest_cmd" = "$guest_etc" ] && [ "$guest_cmd" = "$guest_actual" ] || {
        echo 'Guest inputs manifest digest mismatch' >&2
        return 1
    }
    sqfs_actual=$(sha256sum /dev/vda | awk '{print $1}')
    [ "$sqfs_actual" = "$sqfs_cmd" ] || {
        printf 'Generation %s block image mismatch: got %s expected %s\n' "$gen_cmd" "$sqfs_actual" "$sqfs_cmd" >&2
        return 1
    }
}

verify_mounted_inputs() {
    (cd / && sha256sum -c -s /etc/p4-inputs.sha256) || return 1
    manifest_libs=$(awk 'NF == 2 && $2 ~ /^lab\/(lib|cuda11)\// { print $2 }' /etc/p4-inputs.sha256 | LC_ALL=C sort)
    unexpected=$(find -H /lab/lib /lab/cuda11 -mindepth 1 ! -type f ! -type l)
    [ -z "$unexpected" ] || {
        echo 'Unexpected non-file entry in mounted loader tree' >&2
        return 1
    }
    live_libs=$(find /lab/lib /lab/cuda11 -mindepth 1 \( -type f -o -type l \) | sed 's|^/||' | LC_ALL=C sort)
    [ -n "$manifest_libs" ] && [ "$manifest_libs" = "$live_libs" ] || {
        echo 'Mounted loader inventory mismatch' >&2
        return 1
    }
}

case "${1:-}" in
    --verify-squashfs) set -e; verify_squashfs_image; exit 0 ;;
    --verify-mounted) set -e; verify_mounted_inputs; exit 0 ;;
esac

load_stock() {
    step stock-insmod 20 insmod /lab/modules/nvidia.ko "$@"
    step stock-uvm-insmod 10 insmod /lab/modules/nvidia-uvm.ko
}

verify_rust_input() {
    digest=$(cmdline_digest "$1")
    printf '%s  %s\n' "$digest" "$2" | sha256sum -c -
}

load_rust() {
    module=/accept/guest/modules/nvidia_rs.ko
    (cd /lib/firmware && sha256sum -c /etc/p4-firmware.sha256)
    verify_rust_input p4_rust_sha256 "$module"
    trace_option=$(tr ' ' '\n' < /proc/cmdline | sed -n 's/^p4_open_trace=//p')
    trace=unavailable
    case "$trace_option" in
        1) set -- "$@" open_trace=1; trace=Y ;;
        0) ;;
        *) return 1 ;;
    esac
    step rust-insmod 25 insmod "$module" "$@" \
        runtime_engines=1 bringup=0 driver_version=580.178.04
    params=/sys/module/nvidia_rs/parameters
    runtime=$(cat "$params/runtime_engines")
    bringup=$(cat "$params/bringup")
    if [ "$trace" = Y ]; then
        trace=$(cat "$params/open_trace") || return 1
        [ "$trace" = Y ] || return 1
    fi
    version=$(cat "$params/driver_version")
    printf 'P4_RUST_PARAMS runtime_engines=%s bringup=%s open_trace=%s driver_version=%s\n' \
        "$runtime" "$bringup" "$trace" "$version"
    [ "$runtime" = Y ] && [ "$bringup" = 0 ] &&
        [ "$version" = 580.178.04 ]
}

remove_rust() {
    # Never unbind or unload after a failed prepare_remove, including timeout.
    pci_devices_dir=${P4_PCI_DEVICES_DIR:-/sys/bus/pci/devices}
    pci_driver_dir=${P4_PCI_DRIVER_DIR:-/sys/bus/pci/drivers/nvidia_rs}
    if [ -n "$bdf" ]; then
        if [ "$pci_devices_dir" != /sys/bus/pci/devices ] || [ "$$" -eq 1 ]; then
            step rust-prepare-remove 12 sh -c 'printf "1\n" > "$1/$2/prepare_remove"' sh "$pci_devices_dir" "$bdf" || return 1
        else
            return 1
        fi
        if [ "$pci_driver_dir" != /sys/bus/pci/drivers/nvidia_rs ] || [ "$$" -eq 1 ]; then
            step rust-unbind 12 sh -c 'printf "%s\n" "$2" > "$1/unbind"' sh "$pci_driver_dir" "$bdf" || return 1
        else
            return 1
        fi
    fi
    step rust-rmmod 12 rmmod nvidia_rs
}

cleanup() {
    status=0
    proc_modules=${P4_PROC_MODULES:-/proc/modules}
    proc_mounts=${P4_PROC_MOUNTS:-/proc/mounts}
    pci_devices_dir=${P4_PCI_DEVICES_DIR:-/sys/bus/pci/devices}
    if grep -q '^nvidia_rs ' "$proc_modules"; then
        for node in /sys/module /proc/driver /dev/nvidia-uvm /dev/nvidia0 /dev/nvidiactl; do
            if grep -q " $node " "$proc_mounts"; then
                if [ "$proc_mounts" != /proc/mounts ] || [ "$$" -eq 1 ]; then
                    umount "$node" || status=1
                else
                    status=1
                fi
            fi
        done
        if [ "$status" -ne 0 ] || ! remove_rust; then
            echo P4_TEARDOWN_EXIT=1
            return 1
        fi
    fi
    if grep -q '^nvidia_uvm ' "$proc_modules"; then
        step stock-uvm-rmmod 10 rmmod nvidia_uvm || status=1
    fi
    if [ "$status" -eq 0 ] && grep -q '^nvidia ' "$proc_modules"; then
        step stock-rmmod 12 rmmod nvidia || status=1
    fi
    if [ "$status" -eq 0 ] && grep -q '^drm ' "$proc_modules"; then
        step drm-rmmod 10 rmmod drm || status=1
    fi
    if grep -Eq '^(nvidia_uvm|nvidia|nvidia_rs) ' "$proc_modules" ||
        { [ -n "$bdf" ] && [ -e "$pci_devices_dir/$bdf/driver" ]; }; then
        status=1
    fi
    # PCI unbind can succeed even when the driver's void remove callback reports an error.
    if dmesg | grep -Eiq 'NVRM: Xid|runtime quarantined|Devinit DMA (retained|drain failed)|unload:.*(failed|retained|all-ones)|runtime worker teardown (failed|reported error)|retaining GP104 DMA mappings after an unverified stop|BUG:|Oops:|Kernel panic'; then
        status=1
    fi
    printf 'P4_TEARDOWN_EXIT=%s\n' "$status"
    return "$status"
}

baseline() {
    step "$1" 15 sh -c '
        /lab/bin/nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > /tmp/nvml || exit $?
        cat /tmp/nvml
        grep -Eq "^Tesla P4, 580\.178\.04, [1-9][0-9]* MiB$" /tmp/nvml
    '
}

main() {
    set -e
    insmod /virtio_blk.ko
    i=0
    while [ ! -b /dev/vda ] && [ "$i" -lt 20 ]; do
        usleep 100000
        i=$((i + 1))
    done
    test -b /dev/vda
    mkdir -p /dev/shm
    mount -t tmpfs -o mode=1777,nosuid,nodev tmpfs /dev/shm
    grep -q ' /dev/shm tmpfs rw,' /proc/mounts
    step_with /bin/timeout verify-inputs 90 /init --verify-squashfs
    mkdir -p /mnt/gen /lab /accept
    mount -t squashfs -o ro /dev/vda /mnt/gen
    mount --bind /mnt/gen/lab /lab
    mount --bind /mnt/gen/accept /accept
    step verify-mounted-inputs 90 /init --verify-mounted
    step shm-reexec 10 /bin/p4-shm-probe
    test "$(uname -r)" = 5.15.0-204-generic
    test -w /proc/sysrq-trigger
    sysrq_state=$(cat /proc/sys/kernel/sysrq)
    test "$sysrq_state" -eq 1 || test "$((sysrq_state & 128))" -ne 0
    step drm-insmod 10 insmod /lab/modules/drm.ko
    for p in /sys/bus/pci/devices/*; do
        if [ "$(cat "$p/vendor")" = 0x10de ] && [ "$(cat "$p/device")" = 0x1bb3 ]; then
            test -z "$bdf"
            bdf=${p##*/}
        fi
    done
    mode=$(tr ' ' '\n' < /proc/cmdline | sed -n 's/^p4_mode=//p')
    printf 'P4_MODE=%s KERNEL=%s BDF=%s\n' "$mode" "$(uname -r)" "$bdf"
    echo P4_WORKLOAD_SET=cuda
    case "$mode" in
        preflight-stock|preflight-rust)
            test -z "$bdf"
            case "$mode" in
                preflight-stock)
                    # The stock module reaches module_init and returns ENODEV
                    # on a guest with no GPU. UVM cannot load without nvidia.
                    attempt=0
                    step stock-no-device-insmod 90 insmod /lab/modules/nvidia.ko NVreg_RegisterPCIDriver=0 || attempt=$?
                    test "$attempt" -eq 19
                    dmesg | grep -Fq 'NVRM: No NVIDIA GPU found.'
                    echo P4_STOCK_EXPECTED_ENODEV
                    ;;
                preflight-rust) load_rust pci_target= ;;
            esac
            for payload in /lab/bin/nvidia-smi /lab/bin/native-hello /accept/bin/p4_smoke /accept/bin/cuda_parity_suite /accept/bin/cuda_llm_engine_parity; do
                step loaders 30 /lib64/ld-linux-x86-64.so.2 --list "$payload"
            done
            for library in /lab/lib/libcuda.so.1 /lab/lib/libnvidia-ptxjitcompiler.so.1 \
                /lab/cuda11/libcublas.so.11 /lab/cuda11/libcublasLt.so.11 /lab/cuda11/libcufft.so.10 \
                /lab/cuda11/libcurand.so.10 /lab/cuda11/libnvrtc.so.11.2 /lab/cuda11/libnvrtc-builtins.so.11.8 \
                /lab/cuda11/libcusparse.so.11 /lab/cuda11/libcusolver.so.11; do
                step loaders 30 /lib64/ld-linux-x86-64.so.2 --list "$library"
            done
            echo P4_PREFLIGHT_PASS
            return
            ;;
        stock|rust) test -n "$bdf" ;;
        *) return 2 ;;
    esac
    if [ "$mode" = stock ]; then
        load_stock
        cat /proc/driver/nvidia/version
        for item in nvidiactl:195:255 nvidia0:195:0; do
            name=${item%%:*}; nums=${item#*:}
            [ -e "/dev/$name" ] || mknod "/dev/$name" c "${nums%:*}" "${nums#*:}"
        done
        major=$(awk '$2=="nvidia-uvm"{print $1}' /proc/devices)
        [ -e /dev/nvidia-uvm ] || mknod /dev/nvidia-uvm c "$major" 0
        driver=nvidia
    else
        load_rust pci_target="$bdf"
        mkdir -p /dev/char
        for pair in nvidiactl:nvidia-rs-rmapi-ctl nvidia0:nvidia-rs-rmapi-gpu0 nvidia-uvm:nvidia-rs-uvm; do
            node=${pair%:*}; replacement=${pair#*:}
            test -c "/dev/$replacement"
            touch "/dev/$node"
            mount --bind "/dev/$replacement" "/dev/$node"
        done
        ln -sf ../nvidiactl /dev/char/195:255
        ln -sf ../nvidia0 /dev/char/195:0
        mkdir -p "/tmp/proc_driver/nvidia/gpus/$bdf" /tmp/sys_module/nvidia /tmp/sys_module/nvidia_uvm
        printf 'ModifyDeviceFiles: 0\nDeviceFileUID: 0\nDeviceFileGID: 0\nDeviceFileMode: 438\n' > /tmp/proc_driver/nvidia/params
        printf 'NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.178.04\n' > /tmp/proc_driver/nvidia/version
        printf 'live\n' > /tmp/sys_module/nvidia/initstate
        printf 'live\n' > /tmp/sys_module/nvidia_uvm/initstate
        mount --bind /tmp/proc_driver /proc/driver
        mount --bind /tmp/sys_module /sys/module
        driver=nvidia_rs
    fi
    test "$(basename "$(readlink "/sys/bus/pci/devices/$bdf/driver")")" = "$driver"
    baseline nvidia-smi
    for irq in "/sys/bus/pci/devices/$bdf"/msi_irqs/*; do
        [ -r "$irq" ] || continue
        printf 'P4_IRQ vector=%s mode=%s\n' "${irq##*/}" "$(cat "$irq")"
    done
    for seed in 317735713 3630928240; do
        step "native-hello-$seed" 30 /lab/bin/native-hello /accept/bin/native_hello.sm61.cubin "$bdf" "$seed"
    done
    step cuda-smoke 30 /accept/bin/p4_smoke
    # Include library shutdown and file release in the CUDA suite deadline.
    step cuda-parity 90 /accept/bin/cuda_parity_suite /accept/bin/native_hello.sm61.cubin "$bdf"
    step cuda-llm 60 /accept/bin/cuda_llm_engine_parity
    baseline nvidia-smi-after
    echo P4_CUDA_PASS
}
finish_guest() {
    skip_device_shutdown=$1
    proc_modules=${P4_PROC_MODULES:-/proc/modules}
    pci_devices_dir=${P4_PCI_DEVICES_DIR:-/sys/bus/pci/devices}
    if [ "$skip_device_shutdown" -ne 0 ] && {
        grep -Eq '^(nvidia_uvm|nvidia|nvidia_rs) ' "$proc_modules" ||
            { [ -n "$bdf" ] && [ -e "$pci_devices_dir/$bdf/driver" ]; }
    }; then
        # Emergency restart exits QEMU (-no-reboot) without calling device_shutdown()
        # or PCI .shutdown callbacks on a failed/unsafe driver state. If SysRq is
        # unavailable or returns, halt here until QEMU times out instead of poweroff.
        sync
        usleep 200000
        sysrq_trigger=${P4_SYSRQ_TRIGGER:-/proc/sysrq-trigger}
        # Never write real /proc/sysrq-trigger unless running as guest PID 1
        # (guards host-side unit tests that eval finish_guest as root).
        if [ "$sysrq_trigger" != /proc/sysrq-trigger ] || [ "$$" -eq 1 ]; then
            if [ -w "$sysrq_trigger" ]; then
                echo b > "$sysrq_trigger" || true
                usleep 500000
            fi
        fi
        echo 'P4_EMERGENCY_EXIT_HALT=1'
        while :; do sleep 60; done
    fi
    poweroff -f
}
# Run set -e in a subshell, and always perform bounded teardown in PID 1.
(main)
result=$?
# Rediscover the device for the teardown assertion. The cold modes have none.
for p in /sys/bus/pci/devices/*; do
    if [ "$(cat "$p/vendor")" = 0x10de ] && [ "$(cat "$p/device")" = 0x1bb3 ]; then bdf=${p##*/}; fi
done
# No further driver calls after a timeout, forced kill, unhealthy kernel, or
# failed driver teardown.
skip_device_shutdown=0
case "$result" in
    124|125|137)
        echo P4_TEARDOWN_EXIT=1
        skip_device_shutdown=1
        ;;
    *)
        if ! cleanup; then
            [ "$result" -ne 0 ] || result=1
            skip_device_shutdown=1
        fi
        ;;
esac
dmesg | grep -Ei 'nvidia_rs|NVRM|BUG:|Oops:|Xid|DMAR' | tail -80
echo "P4_GUEST_EXIT=$result"
finish_guest "$skip_device_shutdown"
