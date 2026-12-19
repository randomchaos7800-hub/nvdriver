#!/bin/sh
# Exercise the matched guest's cleanup verdict with no devices or loaded modules.
set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
eval "$(sed -n '/^remove_rust() {$/,/^}$/p; /^cleanup() {$/,/^}$/p; /^finish_guest() {$/,/^}$/p' "$script_dir/matched_guest_init.sh")"

# Stub every privileged command and isolate kernel/sysfs paths before invoking extracted functions.
poweroff() { echo 'POWEROFF_CALLED'; exit 0; }
reboot() { echo 'REBOOT_CALLED'; return 1; }
halt() { echo 'HALT_CMD_CALLED'; return 1; }
sync() { :; }
usleep() { :; }
insmod() { return 1; }
rmmod() { return 1; }
mount() { return 1; }
umount() { return 1; }
mknod() { return 1; }
sleep() { echo 'HALT_CALLED'; exit 0; }

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "${tmp_dir:-}"' EXIT
: > "$tmp_dir/modules"
: > "$tmp_dir/mounts"
mkdir -p "$tmp_dir/pci_devices" "$tmp_dir/pci_driver"
export P4_PROC_MODULES="$tmp_dir/modules"
export P4_PROC_MOUNTS="$tmp_dir/mounts"
export P4_PCI_DEVICES_DIR="$tmp_dir/pci_devices"
export P4_PCI_DRIVER_DIR="$tmp_dir/pci_driver"

bdf=
grep() {
    # Simulate a guest whose modules have already been removed.
    for arg do
        if [ "$arg" = "$P4_PROC_MODULES" ] || [ "$arg" = /proc/modules ]; then
            return 1
        fi
    done
    command grep "$@"
}
dmesg() {
    printf '%s\n' "$diagnostic"
}

expect_teardown() {
    expected=$1
    diagnostic=$2
    status=0
    receipt=$(cleanup) || status=$?
    if [ "$status" != "$expected" ] || [ "$receipt" != "P4_TEARDOWN_EXIT=$expected" ]; then
        printf 'Unexpected teardown status %s and receipt [%s] for [%s]\n' \
            "$status" "$receipt" "$diagnostic" >&2
        return 1
    fi
}

expect_teardown 0 'nvidia_rs: module unloaded'
expect_teardown 1 'nvidia_rs: runtime worker teardown failed (-5); GPU session quarantined'
expect_teardown 1 'runtime worker teardown reported error during remove (-5)'
expect_teardown 1 'nvidia_rs: retaining GP104 DMA mappings after an unverified stop'
expect_teardown 1 'Devinit DMA drain failed'
expect_teardown 1 'nvidia_rs: GP107 runtime quarantined'

# Stub the command runner. No module or sysfs operation is executed.
step() {
    echo "$1"
    [ "$1" != "$failure" ]
}
expect_removal() {
    failure=$1
    rc=0
    steps=$(remove_rust) || rc=$?
    if [ "$rc" != "$2" ] || [ "$steps" != "$3" ]; then
        printf 'Unexpected removal after [%s], exit %s, steps [%s]\n' "$failure" "$rc" "$steps" >&2
        return 1
    fi
}

expect_removal none 0 'rust-rmmod'
bdf=0000:01:00.0
expect_removal rust-prepare-remove 1 'rust-prepare-remove'
expect_removal rust-unbind 1 'rust-prepare-remove
rust-unbind'
expect_removal none 0 'rust-prepare-remove
rust-unbind
rust-rmmod'

# Verify emergency exit path never falls back to poweroff -f when driver remains loaded.
modules_loaded=0
grep() {
    for arg do
        if [ "$arg" = "$P4_PROC_MODULES" ] || [ "$arg" = /proc/modules ]; then
            [ "$modules_loaded" -eq 1 ] && return 0 || return 1
        fi
    done
    command grep "$@"
}

bdf=
out=$(modules_loaded=0; finish_guest 0)
[ "$out" = 'POWEROFF_CALLED' ] || {
    printf 'Expected poweroff on clean exit, got [%s]\n' "$out" >&2
    exit 1
}

tmp_sysrq="$tmp_dir/sysrq-trigger"
: > "$tmp_sysrq"

out=$(modules_loaded=1; P4_SYSRQ_TRIGGER="$tmp_sysrq"; finish_guest 1)
[ "$(cat "$tmp_sysrq")" = b ] || {
    printf 'Expected SysRq b written to stub trigger, got [%s]\n' "$(cat "$tmp_sysrq")" >&2
    exit 1
}
case "$out" in
    *POWEROFF_CALLED*)
        printf 'Unsafe poweroff reached with loaded driver: [%s]\n' "$out" >&2
        exit 1
        ;;
    *P4_EMERGENCY_EXIT_HALT=1*HALT_CALLED*) ;;
    *)
        printf 'Expected emergency halt after stub sysrq returns, got [%s]\n' "$out" >&2
        exit 1
        ;;
esac

out=$(modules_loaded=1; P4_SYSRQ_TRIGGER=/nonexistent/sysrq-trigger; finish_guest 1)
case "$out" in
    *POWEROFF_CALLED*)
        printf 'Unsafe poweroff reached with loaded driver: [%s]\n' "$out" >&2
        exit 1
        ;;
    *P4_EMERGENCY_EXIT_HALT=1*HALT_CALLED*) ;;
    *)
        printf 'Expected emergency halt when sysrq unavailable, got [%s]\n' "$out" >&2
        exit 1
        ;;
esac

out=$(modules_loaded=1; unset P4_SYSRQ_TRIGGER; finish_guest 1)
case "$out" in
    *POWEROFF_CALLED*)
        printf 'Unsafe poweroff reached with loaded driver: [%s]\n' "$out" >&2
        exit 1
        ;;
    *P4_EMERGENCY_EXIT_HALT=1*HALT_CALLED*) ;;
    *)
        printf 'Expected emergency halt when non-PID-1 guards /proc/sysrq-trigger, got [%s]\n' "$out" >&2
        exit 1
        ;;
esac
