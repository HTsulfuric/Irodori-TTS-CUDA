#!/usr/bin/env bash
# Optional helper for versioned NVIDIA shared libraries outside system paths.
irodori_cuda_libs() {
    if [[ $# -lt 1 ]]; then
        echo "Usage: source tools/cuda-libs.sh LIB_DIR [LIB_DIR ...]" >&2
        return 1
    fi
    local target="$PWD/target/cuda-libs" dir name lib found search=""
    mkdir -p "$target" || return 1
    local -a dirs=()
    for dir in "$@"; do
        dir=$(cd "$dir" && pwd -P) || return 1
        dirs+=("$dir")
        search="${search:+$search:}$dir"
    done
    for dir in /usr/lib/wsl/lib /usr/lib/x86_64-linux-gnu; do
        if [[ -d "$dir" ]]; then dirs+=("$dir"); fi
    done
    for name in cuda cublas cublasLt cudnn; do
        found=""
        for dir in "${dirs[@]}"; do
            for lib in "$dir/lib$name.so" "$dir/lib$name.so."[0-9]*; do
                if [[ -f "$lib" ]]; then found=$lib; break 2; fi
            done
        done
        if [[ -z "$found" ]]; then echo "Missing lib$name.so" >&2; return 1; fi
        ln -sfn "$found" "$target/lib$name.so" || return 1
    done
    if [[ -d /usr/lib/wsl/lib ]]; then search="$search:/usr/lib/wsl/lib"; fi
    export LIBRARY_PATH="$target${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$search${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}
irodori_cuda_libs "$@"
