# FlashAttention-4 (CuTeDSL)

FlashAttention-4 is a CuTeDSL-based implementation of FlashAttention for Hopper and Blackwell GPUs.

## Installation

```sh
pip install flash-attn-4
```

If you're on CUDA 13, install with the `cu13` extra for best performance:

```sh
pip install "flash-attn-4[cu13]"
```

## Usage

```python
from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

out = flash_attn_func(q, k, v, causal=True)
```

## Development

```sh
git clone https://github.com/Dao-AILab/flash-attention.git
cd flash-attention
pip install -e "flash_attn/cute[dev]"       # CUDA 12.x
pip install -e "flash_attn/cute[dev,cu13]"  # CUDA 13.x (e.g. B200)
pytest tests/cute/
```

## CuTe AOT

FA4 can precompile its CuTe forward, backward, and auxiliary kernels for
Hopper (SM90) and Blackwell (SM100) using the TVM FFI ABI. A bundle is a
direct mapping from raw JIT compile keys to exported CuTe objects; attention
entry points share this same AOT layer.

Load a bundle before calling the existing attention API:

```python
from flash_attn.cute import load_aot_bundle

load_aot_bundle("/path/to/bundle", mode="require")
```

Alternatively set:

```sh
export FLASH_ATTENTION_AOT_BUNDLE=/path/to/bundle
```

Release wheels include a default bundle at
`flash_attn/cute/aot/bundle-artifacts/`. It is loaded automatically when its
manifest is present; `FLASH_ATTENTION_AOT_BUNDLE` overrides that packaged
location. The release config builds SM90 and SM100 artifacts into this one
bundle on the packaging machine.

Modes:

- `prefer` (default): use AOT when an AOT bundle is configured, then persistent
  cache, then JIT. Each unique JIT fallback emits its exact raw compile key,
  including when no bundle is configured.
- `off`: ignore configured bundles and use the existing cache/JIT path.
- `require`: require an exact artifact from the validated bundle and never
  silently fall back to persistent cache or JIT.

For each `prefer` miss, the warning prints the raw compile key and its TOML
table, for example `kernels.sm_90.fwd.compile_keys`. Add that tuple as one
string in the named table:

```toml
[kernels.sm_90.fwd]
compile_keys = [
  '(Float16, 64, 64, 4, True, False, ...)',
]
```

Each tuple maps to exactly one AOT artifact. AOT logs are enabled in `prefer`
and `require` modes and include matched family, artifact path, and compile key.
`off` disables AOT logging.

Building a bundle does not require a visible GPU. The builder uses fake tensors
and the target architecture from the TOML table path, so a packaging machine
can run:

```sh
CUDA_VISIBLE_DEVICES="" FA_LOG_LEVEL=0 fa4-aot build tools/aot/config.toml
```

The build machine still needs the CUDA toolkit and `ptxas`; executing the
bundle requires a compatible target GPU.

Bundles include a versioned manifest, source/runtime compatibility stamps,
codegen settings (`FA_CLC`, `FA_DISABLE_2CTA`, and device logging level),
per-object symbols, sizes, and SHA-256 checksums. A bundle built for another GPU
architecture or a different Python/CuTe DSL/TVM FFI/CUDA/codegen environment
is rejected before launch.
