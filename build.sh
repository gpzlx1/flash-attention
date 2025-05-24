pip3 install packaging ninja -i http://bytedpypi.byted.org/simple --trusted-host bytedpypi.byted.org

export http_proxy="http://sys-proxy-rd-relay.byted.org:8118"
export https_proxy="http://sys-proxy-rd-relay.byted.org:8118"

source "$(dirname "$0")"/setup_ccache.sh

export MAX_JOBS=${CUSTOM_MAX_JOBS:-32}

git submodule update --init --recursive

mkdir -p output
cp -f scm_setup.py output/setup.py

cd hopper
python3 setup.py bdist_wheel
cp -f dist/*.whl ../output/