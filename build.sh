pip3 install packaging ninja -i http://bytedpypi.byted.org/simple --trusted-host bytedpypi.byted.org

export http_proxy="http://sys-proxy-rd-relay.byted.org:8118"
export https_proxy="http://sys-proxy-rd-relay.byted.org:8118"

source "$(dirname "$0")"/setup_ccache.sh

export MAX_JOBS=${CUSTOM_MAX_JOBS:-32}

git submodule update --init --recursive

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
        byted-torch==2.9.0.post2 && \
    python3 -m pip install --no-cache-dir \
        triton==3.5.0 \
        torchaudio==2.9.0+cu129 \
        torchvision==0.24.0+cu129 \
        --index-url https://download.pytorch.org/whl/cu129
fi

mkdir -p output
cp -f scm_setup.py output/setup.py

cd hopper
python3 setup.py bdist_wheel
cp -f dist/*.whl ../output/