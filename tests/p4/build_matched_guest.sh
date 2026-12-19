#!/bin/bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo"

pin_generation=0
unpin_generation=
retire_generation=
pair_token=
pair_token_cli=
rust_module=${P4_RUST_MODULE:-}
rust_sha256=${P4_RUST_SHA256:-}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --pin)
            pin_generation=1
            shift
            ;;
        --unpin)
            unpin_generation=${2:?expected generation SHA-256 after --unpin}
            shift 2
            ;;
        --retire-all-pairs)
            retire_generation=${2:?expected generation SHA-256 after --retire-all-pairs}
            shift 2
            ;;
        --pair-token)
            pair_token=${2:?expected pair token after --pair-token}
            pair_token_cli=$pair_token
            shift 2
            ;;
        --rust-module)
            rust_module=${2:?expected module path after --rust-module}
            shift 2
            ;;
        --rust-sha256)
            rust_sha256=${2:?expected module SHA-256 after --rust-sha256}
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -n "$unpin_generation" ]] && [[ -n "$retire_generation" ]]; then
    echo "Cannot combine --unpin with --retire-all-pairs" >&2
    exit 2
fi
if [[ "$pin_generation" -eq 1 ]] && [[ -n "$unpin_generation" || -n "$retire_generation" ]]; then
    echo "Cannot combine --pin with --unpin or --retire-all-pairs" >&2
    exit 2
fi
if [[ -n "$retire_generation" ]] && [[ -n "$pair_token_cli" ]]; then
    echo "Cannot combine --retire-all-pairs with --pair-token" >&2
    exit 2
fi
if [[ -z "$pair_token" ]] && [[ -n "$unpin_generation" ]]; then
    pair_token=${P4_PAIR_TOKEN:-}
fi
if [[ -n "$pair_token" ]] && [[ ! $pair_token =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Invalid P4 pair token: $pair_token" >&2
    exit 1
fi
if [[ -n "$rust_sha256" ]] && [[ ! $rust_sha256 =~ ^[0-9a-f]{64}$ ]]; then
    echo "Invalid Rust module SHA-256: $rust_sha256" >&2
    exit 1
fi

accept="$repo/target/p4-acceptance"
legacy="$repo/target/p4-validation"
guest="$accept/guest"
base="$legacy/matched-vmfs"
kernel="$legacy/guest-sys/lib/modules/5.15.0-204-generic/kernel"

if [[ -n "$unpin_generation" ]]; then
    if [[ ! $unpin_generation =~ ^[0-9a-f]{64}$ ]]; then
        echo "Invalid P4 generation identifier: $unpin_generation" >&2
        exit 1
    fi
    if [[ -z "$pair_token" ]]; then
        echo "Missing P4 pair token for --unpin; pass --pair-token or export P4_PAIR_TOKEN (use --retire-all-pairs $unpin_generation to remove all pair pins)" >&2
        exit 1
    fi
    mkdir -p "$guest/generations" "$guest/pins" "$guest/preflights" "$guest/runs"
    exec 9<>"$guest/.build.lock"
    flock 9
    exec 7<>"$guest/generations/$unpin_generation.lock"
    flock -x 7
    exec 5<>"$guest/pins/.$unpin_generation.lock"
    flock -x 5
    rm -f -- "$guest/pins/$unpin_generation.$pair_token" \
        "$guest/runs/$unpin_generation.$pair_token".{stock,rust} \
        "$guest/preflights/$unpin_generation.$pair_token".{stock,rust}
    flock -u 5
    exec 5>&-
    flock -u 7
    exec 7>&-
    exit 0
fi

if [[ -n "$retire_generation" ]]; then
    if [[ ! $retire_generation =~ ^[0-9a-f]{64}$ ]]; then
        echo "Invalid P4 generation identifier: $retire_generation" >&2
        exit 1
    fi
    mkdir -p "$guest/generations" "$guest/pins" "$guest/preflights" "$guest/runs"
    exec 9<>"$guest/.build.lock"
    flock 9
    exec 7<>"$guest/generations/$retire_generation.lock"
    flock -x 7
    exec 5<>"$guest/pins/.$retire_generation.lock"
    flock -x 5
    rm -f -- "$guest/pins/$retire_generation" \
        "$guest/pins/$retire_generation".* \
        "$guest/runs/$retire_generation".* \
        "$guest/preflights/$retire_generation".*
    flock -u 5
    exec 5>&-
    flock -u 7
    exec 7>&-
    exit 0
fi

for module in "$legacy"/guest-share/modules/{nvidia,nvidia-uvm}.ko; do
    if [[ $(modinfo -F version "$module") != 580.178.04 ]]; then
        echo "Expected NVIDIA 580.178.04 in $module" >&2
        exit 1
    fi
done
timeout_program=$(command -v timeout)
if [[ $("$timeout_program" --version) != "timeout (GNU coreutils)"* ]]; then
    echo "GNU coreutils timeout is required to bound guest process groups" >&2
    exit 1
fi
if ! command -v mksquashfs >/dev/null 2>&1; then
    echo "mksquashfs is required to build an immutable guest generation" >&2
    exit 1
fi

mkdir -p "$guest" "$guest/generations" "$guest/pins" "$guest/preflights" "$guest/runs" "$accept/bin"
exec 8<>"$accept/bin/.staging.lock"
flock -s 8
exec 9<>"$guest/.build.lock"
flock 9

stage=$(mktemp -d "$guest/.stage.XXXXXX")
cleanup_stage() {
    chmod -R u+w -- "$stage" 2>/dev/null || true
    rm -rf -- "$stage"
}
trap cleanup_stage EXIT

gen_stage="$stage/gen"
rootfs="$gen_stage/rootfs"
init_stage="$stage/initramfs"
mkdir -p "$gen_stage/scripts" "$rootfs" "$init_stage"/{dev,proc,sys,tmp,lab,accept,mnt/gen,bin,lib64}

# Snapshot all host-supplied guest inputs into a private tree before hashing so
# concurrent staging writes cannot race with manifest computation or execution.
for module in drm.ko nvidia.ko nvidia-uvm.ko; do
    install -D -m 0644 "$legacy/guest-share/modules/$module" "$rootfs/lab/modules/$module"
done
for binary in nvidia-smi native-hello; do
    install -D -m 0755 "$legacy/guest-share/bin/$binary" "$rootfs/lab/bin/$binary"
done
mkdir -p "$rootfs/lab/lib" "$rootfs/lab/cuda11"
cp -a "$legacy/guest-share/lib/." "$rootfs/lab/lib/"
cp -a "$legacy/guest-share/cuda11/." "$rootfs/lab/cuda11/"

for payload in p4_smoke cuda_parity_suite cuda_llm_engine_parity; do
    install -D -m 0755 "$accept/bin/$payload" "$rootfs/accept/bin/$payload"
done
install -D -m 0644 "$accept/bin/native_hello.sm61.cubin" "$rootfs/accept/bin/native_hello.sm61.cubin"
rust_module_src=${rust_module:-$guest/modules/nvidia_rs.ko}
if [[ ! -r "$rust_module_src" ]]; then
    echo "Missing readable Rust module at $rust_module_src" >&2
    exit 1
fi
install -D -m 0644 "$rust_module_src" "$rootfs/accept/guest/modules/nvidia_rs.ko"
if [[ -n "$rust_sha256" ]]; then
    captured_rust_sha256=$(sha256sum "$rootfs/accept/guest/modules/nvidia_rs.ko" | cut -d ' ' -f1)
    if [[ "$captured_rust_sha256" != "$rust_sha256" ]]; then
        echo "Captured Rust module digest $captured_rust_sha256 does not match expected $rust_sha256" >&2
        exit 1
    fi
fi

loader_output=$(tests/p4/list_loader_inputs.sh --share "$rootfs/lab")
if [[ -z "$loader_output" ]]; then
    echo "Expected non-empty loader-visible library inventory" >&2
    exit 1
fi
mapfile -t loader_libs <<<"$loader_output"
loader_libs=("${loader_libs[@]/#/lab/}")

(
    cd "$rootfs"
    sha256sum \
        lab/modules/{drm,nvidia,nvidia-uvm}.ko \
        accept/guest/modules/nvidia_rs.ko \
        lab/bin/{nvidia-smi,native-hello} \
        "${loader_libs[@]}" \
        accept/bin/{p4_smoke,native_hello.sm61.cubin,cuda_parity_suite,cuda_llm_engine_parity}
) > "$gen_stage/guest-inputs.sha256"
(cd "$rootfs" && sha256sum -c --strict --quiet "$gen_stage/guest-inputs.sha256")

modinfo -F parmtype "$rootfs/accept/guest/modules/nvidia_rs.ko" > "$gen_stage/nvidia_rs.parmtype"

mksquashfs "$rootfs" "$gen_stage/inputs.sqfs" \
    -noI -noD -noF -noX -reproducible -mkfs-time 0 -all-time 0 -all-root -no-exports -no-progress -quiet
rm -rf -- "$rootfs"

sqfs_sha256=$(sha256sum "$gen_stage/inputs.sqfs" | cut -d ' ' -f1)
guest_inputs_sha256=$(sha256sum "$gen_stage/guest-inputs.sha256" | cut -d ' ' -f1)

install -m 0755 "$base/bin/busybox" "$init_stage/bin/"
install -m 0755 "$base/lib64/ld-linux-x86-64.so.2" "$init_stage/lib64/"
install -m 0644 "$kernel/drivers/block/virtio_blk.ko" "$init_stage/"
install -m 0755 tests/p4/matched_guest_init.sh "$init_stage/init"
install -m 0755 "$timeout_program" "$init_stage/bin/p4-timeout"
"${CC:-cc}" -O2 -Wall -Wextra -Werror tests/p4/matched_guest_shm_probe.c -o "$init_stage/bin/p4-shm-probe"
# Follow linux-firmware symlinks so the guest needs only the listed blobs.
while read -r _ file; do
    case "$file" in
        nvidia/gp104/*) source="${P4_GP104_FIRMWARE_DIR:-/lib/firmware/nvidia/gp104}/${file#nvidia/gp104/}" ;;
        nvidia-rs/*) source="$repo/target/firmware/$file" ;;
        *) exit 1 ;;
    esac
    install -D -m 0644 "$source" "$init_stage/lib/firmware/$file"
done < tests/p4/firmware.sha256
install -D -m 0644 tests/p4/firmware.sha256 "$init_stage/etc/p4-firmware.sha256"
(cd "$init_stage/lib/firmware" && sha256sum -c --strict --quiet "$repo/tests/p4/firmware.sha256")

install -D -m 0644 "$gen_stage/guest-inputs.sha256" "$init_stage/etc/p4-inputs.sha256"
printf '%s\n' "$sqfs_sha256" > "$init_stage/etc/p4-sqfs.sha256"
printf '%s\n' "$guest_inputs_sha256" > "$init_stage/etc/p4-guest-inputs.sha256"
chmod 0644 "$init_stage/etc/p4-sqfs.sha256" "$init_stage/etc/p4-guest-inputs.sha256"

find "$init_stage" -exec touch -h -d '@0' {} +
(
    cd "$init_stage"
    LC_ALL=C find . -print0 | LC_ALL=C sort -z |
        cpio --null --reproducible -o -H newc --owner=0:0 2>/dev/null |
        gzip -n -1
) > "$gen_stage/initramfs.cpio.gz"

install -m 0644 "$legacy/guest-sys/boot/vmlinuz-5.15.0-204-generic" "$gen_stage/vmlinuz"
install -m 0755 "$legacy/qemu-root/usr/bin/qemu-system-x86_64" "$gen_stage/qemu-system-x86_64"
install -m 0644 "$legacy/qemu-root/usr/share/seabios/bios-256k.bin" "$gen_stage/bios-256k.bin"
for script in run_matched_guest.sh matched_guest_init.sh matched_guest_shm_probe.c firmware.sha256 list_loader_inputs.sh; do
    install -m 0644 "tests/p4/$script" "$gen_stage/scripts/$script"
done

(
    cd "$gen_stage"
    sha256sum \
        scripts/run_matched_guest.sh \
        scripts/matched_guest_init.sh \
        scripts/matched_guest_shm_probe.c \
        scripts/firmware.sha256 \
        scripts/list_loader_inputs.sh \
        initramfs.cpio.gz \
        inputs.sqfs \
        guest-inputs.sha256 \
        nvidia_rs.parmtype \
        vmlinuz \
        qemu-system-x86_64 \
        bios-256k.bin
) > "$gen_stage/inputs.sha256"

gen_id=$(sha256sum "$gen_stage/inputs.sha256" | cut -d ' ' -f1)
gen_dir="$guest/generations/$gen_id"
gen_lock="$guest/generations/$gen_id.lock"

exec 7<>"$gen_lock"
flock -x 7
if [[ -d "$gen_dir" ]]; then
    if [[ -n $(find "$gen_dir" -perm /0222) ]] || ! (cd "$gen_dir" && sha256sum -c --strict --quiet inputs.sha256); then
        chmod -R u+w -- "$gen_dir"
        rm -rf -- "$gen_dir"
    fi
fi
if [[ ! -d "$gen_dir" ]]; then
    chmod -R a-w -- "$gen_stage"/*
    mv "$gen_stage" "$gen_dir"
    chmod a-w -- "$gen_dir"
fi
if [[ "$pin_generation" -eq 1 ]]; then
    pair_token="$(date -u +%Y%m%dT%H%M%SZ)-$$-$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')"
    pin_lock="$guest/pins/.$gen_id.lock"
    exec 5<>"$pin_lock"
    flock -x 5
    pin_tmp=$(mktemp "$guest/pins/.$gen_id.$pair_token.XXXXXX")
    printf 'P4_GENERATION=%s\nP4_PAIR_TOKEN=%s\n' "$gen_id" "$pair_token" > "$pin_tmp"
    mv "$pin_tmp" "$guest/pins/$gen_id.$pair_token"
    flock -u 5
    exec 5>&-
fi
flock -u 7
exec 7>&-

printf '%s\n' "$gen_id" > "$guest/current-generation.new"
mv "$guest/current-generation.new" "$guest/current-generation"

for old_dir in "$guest"/generations/*; do
    [[ -d "$old_dir" ]] || continue
    [[ "$old_dir" != "$gen_dir" ]] || continue
    old_id=${old_dir##*/}
    old_pinned=0
    for pin_path in "$guest/pins/$old_id" "$guest/pins/$old_id".*; do
        if [[ -e "$pin_path" ]]; then
            old_pinned=1
            break
        fi
    done
    if [[ "$old_pinned" -eq 1 ]]; then
        continue
    fi
    old_lock="$old_dir.lock"
    exec 6<>"$old_lock"
    if flock -n -x 6; then
        old_pin_lock="$guest/pins/.$old_id.lock"
        exec 5<>"$old_pin_lock"
        flock -x 5
        old_pinned=0
        for pin_path in "$guest/pins/$old_id" "$guest/pins/$old_id".*; do
            if [[ -e "$pin_path" ]]; then
                old_pinned=1
                break
            fi
        done
        if [[ "$old_pinned" -eq 0 ]]; then
            chmod -R u+w -- "$old_dir" 2>/dev/null || true
            rm -rf -- "$old_dir"
            rm -f -- "$guest/preflights/$old_id".* "$guest/runs/$old_id".*
        fi
        flock -u 5
        exec 5>&-
        flock -u 6
        exec 6>&-
    else
        exec 6>&-
    fi
done

printf 'P4_GENERATION=%s\n' "$gen_id"
if [[ "$pin_generation" -eq 1 ]]; then
    printf 'export P4_GENERATION P4_PAIR_TOKEN=%s\n' "$pair_token"
fi
