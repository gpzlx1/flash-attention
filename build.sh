#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

export no_proxy=code.byted.org,anaconda.org,bytedpypi.byted.org,luban-source.byted.org,bytedance.cn,byted.org,tosv.boe.byted.org
export http_proxy="http://sys-proxy-rd-relay.byted.org:8118"
export https_proxy="http://sys-proxy-rd-relay.byted.org:8118"

ARCH=$(uname -m)
if [ "$ARCH" == "x86_64" ]; then
    MACHINE_TYPE="x86"
    export FLASH_ATTN_CUDA_ARCHS="80;90"
    export TORCH_CUDA_ARCH_LIST="8.0;9.0"
    DEFAULT_MAX_JOBS=${CUSTOM_X86_MAX_JOBS:-56}
elif [ "$ARCH" == "aarch64" ]; then
    MACHINE_TYPE="arm"
    export FLASH_ATTN_CUDA_ARCHS="100"
    export TORCH_CUDA_ARCH_LIST="10.0"
    DEFAULT_MAX_JOBS=${CUSTOM_ARM_MAX_JOBS:-20}
else
    echo "build.sh: unsupported architecture: $ARCH" >&2
    exit 1
fi

ENABLE_FA2=${CUSTOM_ENABLE_FA2:-1}
ENABLE_FA3=${CUSTOM_ENABLE_FA3:-1}
ENABLE_FA4=${CUSTOM_ENABLE_FA4:-1}
ENABLE_FA4_AOT=${CUSTOM_ENABLE_FA4_AOT:-1}

if [ "$ENABLE_FA2" == "0" ] && [ "$ENABLE_FA3" == "0" ] && [ "$ENABLE_FA4" == "0" ]; then
    echo "build.sh: all of CUSTOM_ENABLE_FA2, CUSTOM_ENABLE_FA3, CUSTOM_ENABLE_FA4 are set to 0. Nothing to build." >&2
    exit 1
fi

if [ -n "${CUSTOM_BYTED_TORCH_VERSION:-}" ]; then
    echo "build.sh: CUSTOM_BYTED_TORCH_VERSION=${CUSTOM_BYTED_TORCH_VERSION}, installing byted-torch ..."
    
    # Clean up corrupted packages to prevent "uninstall-no-record-file" errors
    pip3 show torch byted-torch 2>/dev/null | awk '/^Location:/ {print $2}' | sort -u | while read -r loc; do
        rm -rf "$loc"/torch "$loc"/torch-[0-9]* "$loc"/byted_torch "$loc"/byted_torch-[0-9]* "$loc"/byted-torch-[0-9]*
    done
    
    pip3 uninstall -y torch byted-torch 2>/dev/null || true
    pip3 install requests -i http://bytedpypi.byted.org/simple --trusted-host bytedpypi.byted.org
    pip3 install --no-cache-dir --no-build-isolation "byted-torch==${CUSTOM_BYTED_TORCH_VERSION}" \
        -i http://bytedpypi.byted.org/simple --trusted-host bytedpypi.byted.org
fi

if ! python3 -c "import torch" 2>/dev/null; then
    echo "build.sh: torch is not installed and CUSTOM_BYTED_TORCH_VERSION is not set." >&2
    echo "Please either install torch manually or set CUSTOM_BYTED_TORCH_VERSION to install byted-torch automatically." >&2
    exit 1
fi

echo "========== Build Environment =========="
echo "Machine architecture: $ARCH ($MACHINE_TYPE)"
python3 -c "import torch; print(f'Torch version: {torch.__version__}')"
python3 -c "import torch; print(f'Torch CUDA version: {torch.version.cuda}')"
NVCC_BIN=$(which nvcc 2>/dev/null || echo "/usr/local/cuda/bin/nvcc")
if [ -x "$NVCC_BIN" ]; then
    echo "NVCC version: $($NVCC_BIN --version | grep 'release' | sed 's/.*release //' | sed 's/,.*//')"
else
    echo "NVCC: not found"
fi
echo "FLASH_ATTN_CUDA_ARCHS: $FLASH_ATTN_CUDA_ARCHS"
echo "ENABLE_FA2=$ENABLE_FA2, ENABLE_FA3=$ENABLE_FA3, ENABLE_FA4=$ENABLE_FA4, ENABLE_FA4_AOT=$ENABLE_FA4_AOT"
echo "======================================="

pip3 install packaging ninja -i http://bytedpypi.byted.org/simple --trusted-host bytedpypi.byted.org

source "$REPO_ROOT"/setup_ccache.sh

export MAX_JOBS=$DEFAULT_MAX_JOBS
echo "MAX_JOBS ${MAX_JOBS}"

if [ "$ENABLE_FA2" == "1" ] || [ "$ENABLE_FA3" == "1" ]; then
    git -C "$REPO_ROOT" submodule update --init --recursive csrc/cutlass
fi

export FLASH_ATTENTION_FORCE_BUILD=TRUE
export LDFLAGS=-L/usr/local/cuda/lib64/stubs
mkdir -p "$REPO_ROOT/output"
cp -f "$REPO_ROOT/scm_setup.py" "$REPO_ROOT/output/setup.py"

built_any=false

# fa2
if [ "$ENABLE_FA2" == "1" ]; then
    export NVCC_THREADS=4
    python3 "$REPO_ROOT/setup.py" bdist_wheel
    mv "$REPO_ROOT/dist"/*.whl "$REPO_ROOT/output/"
    built_any=true
fi

# fa3 (hopper / flash_attn_3)
if [ "$ENABLE_FA3" == "1" ]; then
    export FLASH_ATTENTION_DISABLE_FP16="TRUE"
    export NVCC_THREADS=16
    (cd "$REPO_ROOT/hopper" && python3 setup.py bdist_wheel)
    cp -f "$REPO_ROOT/hopper/dist"/*.whl "$REPO_ROOT/output/"
    built_any=true
fi

# fa4: flash-attn-cute (Python package; Cutlass DSL JIT at runtime)
if [ "$ENABLE_FA4" == "1" ]; then
    pip3 install build -i http://bytedpypi.byted.org/simple --trusted-host bytedpypi.byted.org
    AOT_BUNDLE_DIR="$REPO_ROOT/flash_attn/cute/aot/bundle-artifacts"
    rm -rf "$AOT_BUNDLE_DIR"
    if [ "$ENABLE_FA4_AOT" == "1" ]; then
        AOT_CONFIG="${CUSTOM_FA4_AOT_CONFIG:-$REPO_ROOT/tools/aot/config.toml}"
        echo "Building bundled FA4 AOT artifacts from $AOT_CONFIG"
        python3 -m flash_attn.cute.aot build "$AOT_CONFIG"
        if [ ! -f "$AOT_BUNDLE_DIR/manifest.json" ]; then
            echo "build.sh: AOT config must write its bundle to $AOT_BUNDLE_DIR." >&2
            exit 1
        fi
    fi
    (cd "$REPO_ROOT/flash_attn/cute" && python3 -m build --wheel -o dist)
    cp -f "$REPO_ROOT/flash_attn/cute/dist"/*.whl "$REPO_ROOT/output/"
    built_any=true
fi

if [ "$built_any" != true ]; then
    echo "build.sh: no wheel was built." >&2
    exit 1
fi

# pip checks zipfile.is_zipfile() before tarfile.is_tarfile(). Since wheels are
# zip files and may sit near the end of the generated .tar.gz, pip can mistake
# the whole source archive for a zip file. Keep an incompressible tail after the
# wheels so the embedded wheel zip footer is outside zipfile's end-of-file scan.
python3 - <<'PY'
from hashlib import sha256
from pathlib import Path

out = Path("output/zzzz_pip_archive_padding.bin")
seed = b"flash-attention-v3-pip-archive-padding"
size = 256 * 1024
chunks = []
written = 0
counter = 0
while written < size:
    chunk = sha256(seed + counter.to_bytes(8, "little")).digest()
    chunks.append(chunk)
    written += len(chunk)
    counter += 1
out.write_bytes(b"".join(chunks)[:size])
PY
