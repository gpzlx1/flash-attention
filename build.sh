#!/usr/bin/env bash
# Wheel build matrix (set to 1 to enable, 0 to disable where noted):
#   CUSTOM_ENABLE_FA2=1     - build flash_attn (FA2) wheel from repo root setup.py
#   CUSTOM_ENABLE_FA3=0     - skip FA3 (flash_attn_3 / hopper). Default: build FA3 unless set to 0.
#   CUSTOM_ENABLE_FA4=1     - build flash-attn-cute (FA4, pure Python + runtime JIT) under flash_attn/cute
# When both FA2 and FA3 are disabled, FA4 is built automatically unless CUSTOM_ENABLE_FA4=0.
#   CUSTOM_ENABLE_FA4=0     - never build FA4 (overrides the auto FA4-only mode above).

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

pip3 install packaging ninja -i http://bytedpypi.byted.org/simple --trusted-host bytedpypi.byted.org

export http_proxy="http://sys-proxy-rd-relay.byted.org:8118"
export https_proxy="http://sys-proxy-rd-relay.byted.org:8118"

source "$REPO_ROOT"/setup_ccache.sh

export MAX_JOBS=${CUSTOM_MAX_JOBS:-32}

git -C "$REPO_ROOT" submodule update --init --recursive

if [ "$CUSTOM_TORCH_27" == "1" ]; then
    pip3 install pip==24.0
    python3 -m pip install --no-cache-dir numpy requests
    python3 -m pip install \
        --no-cache-dir \
        --no-build-isolation \
        byted-torch==2.7.1.post1
    cat /usr/local/lib/python3.11/dist-packages/torch/scm_version.py
    python3 -m pip install --no-cache-dir \
        torchaudio==2.7.1+cu128 \
        torchvision==0.22.1+cu128 \
        --index-url https://download.pytorch.org/whl/cu128
fi

if [ "$CUSTOM_TORCH_29" == "1" ]; then
    python3 -m pip install --no-cache-dir "numpy" && \
    python3 -m pip install \
        --no-cache-dir \
        --no-build-isolation \
        byted-torch==2.9.1.post1 && \
    python3 -m pip install --no-cache-dir \
        triton==3.5.1 \
        torchaudio==2.9.1+cu129 \
        torchvision==0.24.1+cu129 \
        --index-url https://download.pytorch.org/whl/cu129
fi

export MAX_JOBS=${CUSTOM_MAX_JOBS:-8}
echo "MAX_JOBS ${MAX_JOBS}"
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export LDFLAGS=-L/usr/local/cuda/lib64/stubs
mkdir -p "$REPO_ROOT/output"
cp -f "$REPO_ROOT/scm_setup.py" "$REPO_ROOT/output/setup.py"

built_any=false

# fa2
if [ "$CUSTOM_ENABLE_FA2" == "1" ]; then
    NVCC=$(which nvcc 2>/dev/null || echo "/usr/local/cuda/bin/nvcc")
    if [ -x "$NVCC" ] && "$NVCC" --list-gpu-arch 2>/dev/null | grep -q "compute_100"; then
        export FLASH_ATTN_CUDA_ARCHS="80;90;100"
    else
        export FLASH_ATTN_CUDA_ARCHS="80;90"
    fi
    export MAX_JOBS=${CUSTOM_FA2_MAX_JOBS:-20}
    export MAX_NVCC_THREADS=${CUSTOM_FA2_NVCC_THTREADS:=2}
    python3 "$REPO_ROOT/setup.py" bdist_wheel
    mv "$REPO_ROOT/dist"/*.whl "$REPO_ROOT/output/"
    built_any=true
fi

# fa3 (hopper / flash_attn_3). Default: build unless CUSTOM_ENABLE_FA3=0
if [ "${CUSTOM_ENABLE_FA3:-1}" != "0" ]; then
    export FLASH_ATTENTION_DISABLE_FP16="TRUE"
    export MAX_JOBS=${CUSTOM_FA3_MAX_JOBS:-12}
    export MAX_NVCC_THREADS=${CUSTOM_FA3_NVCC_THTREADS:=8}
    (cd "$REPO_ROOT/hopper" && python3 setup.py bdist_wheel)
    cp -f "$REPO_ROOT/hopper/dist"/*.whl "$REPO_ROOT/output/"
    built_any=true
fi

# fa4: flash-attn-cute (Python package; Cutlass DSL JIT at runtime — no CUDA compile in this step)
build_fa4=false
if [ "${CUSTOM_ENABLE_FA4:-0}" == "1" ]; then
    build_fa4=true
elif [ "${CUSTOM_ENABLE_FA4:-}" != "0" ] && [ "$CUSTOM_ENABLE_FA2" != "1" ] && [ "${CUSTOM_ENABLE_FA3:-1}" == "0" ]; then
    # FA2 off, FA3 off -> produce at least the FA4 wheel
    build_fa4=true
fi

if [ "$build_fa4" = true ]; then
    pip3 install build -i http://bytedpypi.byted.org/simple --trusted-host bytedpypi.byted.org
    (cd "$REPO_ROOT/flash_attn/cute" && python3 -m build --wheel -o dist)
    cp -f "$REPO_ROOT/flash_attn/cute/dist"/*.whl "$REPO_ROOT/output/"
    built_any=true
fi

if [ "$built_any" != true ]; then
    echo "build.sh: no wheel was built. Enable FA2 (CUSTOM_ENABLE_FA2=1), leave FA3 enabled (default), enable FA4 (CUSTOM_ENABLE_FA4=1), or use FA4-only by setting CUSTOM_ENABLE_FA3=0 and leaving FA2 unset/off." >&2
    exit 1
fi
