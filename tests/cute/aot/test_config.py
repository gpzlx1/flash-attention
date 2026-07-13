import cutlass
import pytest

from flash_attn.cute.aot.config import load_config
from flash_attn.cute.aot.spec import AOTKernelKey


COMPILE_KEY = AOTKernelKey.from_compile_key(
    target_arch="sm_90",
    family="fwd",
    compile_key=(cutlass.Float16, 64, 64),
).literal

BASE_CONFIG = f"""
schema_version = 1

[kernels.sm_90.fwd]
compile_keys = ['{COMPILE_KEY}']

[output]
directory = "bundle"
"""


def test_config_parses_raw_compile_keys(tmp_path):
    path = tmp_path / "aot.toml"
    path.write_text(BASE_CONFIG)

    config = load_config(path)

    assert config.target_archs == ("sm_90",)
    assert len(config.kernel_keys) == 1
    assert config.kernel_keys[0].family == "fwd"
    assert config.kernel_keys[0].literal == COMPILE_KEY
    assert config.output_directory == tmp_path / "bundle"


@pytest.mark.parametrize(
    "replacement,match",
    [
        ("[kernels.sm_80.fwd]", "Unsupported target architecture"),
        ("compile_keys = ['not a tuple']", "Invalid AOT compile key"),
    ],
)
def test_config_rejects_invalid_raw_keys(tmp_path, replacement, match):
    path = tmp_path / "aot.toml"
    if replacement.startswith("[kernels"):
        raw = BASE_CONFIG.replace("[kernels.sm_90.fwd]", replacement)
    else:
        raw = BASE_CONFIG.replace(f"compile_keys = ['{COMPILE_KEY}']", replacement)
    path.write_text(raw)

    with pytest.raises(ValueError, match=match):
        load_config(path)


def test_config_rejects_unknown_fields(tmp_path):
    path = tmp_path / "aot.toml"
    path.write_text(BASE_CONFIG + "\nunknown = true\n")

    with pytest.raises(ValueError, match="Unknown output fields"):
        load_config(path)
