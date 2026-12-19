#!/bin/bash
set -euo pipefail

if [[ ${1:-} == --share ]]; then
    if [[ $# -ne 2 ]]; then
        echo "Usage: $0 [--share <share-dir> | <legacy-dir>]" >&2
        exit 2
    fi
    share_dir=${2%/}
    prefix=
else
    if [[ $# -gt 1 ]]; then
        echo "Usage: $0 [--share <share-dir> | <legacy-dir>]" >&2
        exit 2
    fi
    legacy=${1:-target/p4-validation}
    legacy=${legacy%/}
    share_dir="$legacy/guest-share"
    prefix="$legacy/guest-share/"
fi

for required in \
    "$share_dir"/lib/{libc.so.6,libm.so.6,libgcc_s.so.1,libstdc++.so.6} \
    "$share_dir"/lib/{libcuda.so.1,libnvidia-ml.so.1,libnvidia-gpucomp.so.1,libnvidia-ptxjitcompiler.so.1} \
    "$share_dir"/cuda11/{libcublas.so.11,libcublasLt.so.11,libcufft.so.10,libcurand.so.10,libnvrtc.so.11.2,libnvrtc-builtins.so.11.8,libcusparse.so.11,libcusolver.so.11}; do
    if [[ ! -e "$required" ]]; then
        echo "Missing required loader library: $required" >&2
        exit 1
    fi
done

unexpected=$(find -H "$share_dir/lib" "$share_dir/cuda11" -mindepth 1 ! -type f ! -type l)
if [[ -n "$unexpected" ]]; then
    echo "Unexpected non-file entry in loader-visible library tree:" >&2
    printf '%s\n' "$unexpected" >&2
    exit 1
fi

for dir in lib cuda11; do
    base_real=$(realpath -e "$share_dir/$dir")
    while IFS= read -r link_path; do
        target_real=$(realpath -e "$link_path" 2>/dev/null) || {
            echo "Broken symlink in loader-visible library tree: $link_path" >&2
            exit 1
        }
        if [[ ! -f "$target_real" ]] || [[ "$target_real" != "$base_real/"* ]]; then
            echo "Symlink escapes $dir directory: $link_path -> $target_real" >&2
            exit 1
        fi
    done < <(find "$share_dir/$dir" -mindepth 1 -type l | LC_ALL=C sort)
done

entries=$(find "$share_dir/lib" "$share_dir/cuda11" -mindepth 1 \( -type f -o -type l \) | LC_ALL=C sort)
if grep -q '[[:space:]]' <<<"$entries"; then
    echo "Whitespace is not allowed in loader-visible library paths" >&2
    exit 1
fi

if [[ -z "$prefix" ]]; then
    entries=${entries//"$share_dir/"/}
fi
printf '%s\n' "$entries"
