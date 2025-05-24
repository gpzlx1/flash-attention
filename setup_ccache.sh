# Copyright 2023 ByteDance Inc. All rights reserved.
# Author: Gao Lu (gaolu.e820@bytedance.com)

if [ "$EUID" -eq 0 ]; then
    # cmake
    wget -qO- http://luban-source.byted.org/repository/scm/data.speech.toolchains_1.0.0.21.tar.gz | tar xvz -C /usr
    # ccache
    wget -qO- http://luban-source.byted.org/repository/scm/data.speech.toolchains_1.0.0.20.tar.gz | tar xvz -C /usr/bin
fi

if [ -f /usr/bin/ccache ]; then
    export CMAKE_C_COMPILER_LAUNCHER=/usr/bin/ccache \
        CMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/ccache \
        CMAKE_CUDA_COMPILER_LAUNCHER=/usr/bin/ccache \
        CCACHE_COMPRESS=1 \
        CCACHE_REMOTE_STORAGE='redis://speech-CCACHE-redis-auTH-12345-random-9e280a94040@[fdbd:dc03:13:913::224]' \
        CCACHE_REMOTE_ONLY=1
fi
