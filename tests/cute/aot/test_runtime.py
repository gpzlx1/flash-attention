import logging
from pathlib import Path
from types import SimpleNamespace

import cutlass
import pytest
import torch

import flash_attn.cute.aot.runtime as aot_runtime
import flash_attn.cute.fa_logging as fa_logging
from flash_attn.cute.aot.manifest import (
    ArtifactRecord,
    create_manifest,
    load_manifest,
    sha256_file,
    write_manifest_atomic,
)
from flash_attn.cute.aot.runtime import AOTBundle, configure_aot
from flash_attn.cute.cache_utils import (
    ArtifactIdentity,
    JITCache,
    capture_compiled_artifacts,
    compile_key_digest,
)
from flash_attn.cute.compile_context import compile_only, is_compile_only
from flash_attn.cute.aot.spec import AOTKernelKey


def _runtime_arch():
    if not torch.cuda.is_available():
        return "sm_90"
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}"


def _make_integrity_bundle(
    tmp_path: Path,
    *,
    compile_key_digest_value: str = "0" * 64,
) -> AOTBundle:
    target_arch = _runtime_arch()
    artifact_path = tmp_path / target_arch / "fwd" / "test.o"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_bytes(b"not-a-real-object")
    record = ArtifactRecord(
        target_arch=target_arch,
        family="fwd",
        compile_key="('test',)",
        compile_key_digest=compile_key_digest_value,
        relative_path=artifact_path.relative_to(tmp_path).as_posix(),
        symbol="test_func",
        size_bytes=artifact_path.stat().st_size,
        sha256=sha256_file(artifact_path),
    )
    manifest = create_manifest(
        target_archs=(_runtime_arch(),),
        artifacts=(record,),
    )
    write_manifest_atomic(manifest, tmp_path)
    return AOTBundle(tmp_path, load_manifest(tmp_path))


def test_manifest_round_trip_and_integrity(tmp_path):
    bundle = _make_integrity_bundle(tmp_path)
    bundle.validate()

    assert bundle.manifest.artifacts[0].compile_key == "('test',)"


def test_bundle_rejects_corrupt_artifact(tmp_path):
    bundle = _make_integrity_bundle(tmp_path)
    artifact_path = tmp_path / bundle.manifest.artifacts[0].relative_path
    artifact_path.write_bytes(b"corrupt")

    with pytest.raises(RuntimeError, match="size mismatch|checksum mismatch"):
        bundle.validate()


def test_require_mode_rejects_cache_miss(caplog):
    caplog.set_level(logging.WARNING, logger="flash_attn_aot")
    configure_aot(mode="require", bundle=None)
    try:
        with pytest.raises(RuntimeError, match="no AOT bundle") as error:
            ("missing",) in JITCache(name="fwd")
        assert "compile_key=('missing',)" in str(error.value)
    finally:
        configure_aot(mode="off")
    assert "FA4 AOT miss" in caplog.text


def test_environment_defaults_to_prefer_mode(monkeypatch):
    monkeypatch.delenv("FLASH_ATTENTION_AOT_MODE", raising=False)
    monkeypatch.delenv("FLASH_ATTENTION_AOT_BUNDLE", raising=False)
    monkeypatch.setattr(aot_runtime, "_mode", "off")
    monkeypatch.setattr(aot_runtime, "_bundle", None)
    monkeypatch.setattr(aot_runtime, "_environment_checked", False)

    try:
        assert aot_runtime.aot_mode_generation()[0] == "prefer"
    finally:
        configure_aot(mode="off")


def test_environment_loads_packaged_bundle_by_default(monkeypatch, tmp_path):
    bundle_path = tmp_path / "bundle"
    bundle_path.mkdir()
    (bundle_path / "manifest.json").write_text("{}", encoding="utf-8")
    loaded_paths = []

    def fake_load(path, mode):
        loaded_paths.append((Path(path), mode))
        configure_aot(mode=mode)

    monkeypatch.delenv("FLASH_ATTENTION_AOT_MODE", raising=False)
    monkeypatch.delenv("FLASH_ATTENTION_AOT_BUNDLE", raising=False)
    monkeypatch.setattr(aot_runtime, "_DEFAULT_BUNDLE_PATH", bundle_path)
    monkeypatch.setattr(aot_runtime, "load_aot_bundle", fake_load)
    monkeypatch.setattr(aot_runtime, "_mode", "off")
    monkeypatch.setattr(aot_runtime, "_bundle", None)
    monkeypatch.setattr(aot_runtime, "_environment_checked", False)

    try:
        assert aot_runtime.aot_mode_generation()[0] == "prefer"
    finally:
        configure_aot(mode="off")

    assert loaded_paths == [(bundle_path, "prefer")]


def test_off_mode_skips_packaged_bundle(monkeypatch, tmp_path):
    bundle_path = tmp_path / "bundle"
    bundle_path.mkdir()
    (bundle_path / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("FLASH_ATTENTION_AOT_MODE", "off")
    monkeypatch.delenv("FLASH_ATTENTION_AOT_BUNDLE", raising=False)
    monkeypatch.setattr(aot_runtime, "_DEFAULT_BUNDLE_PATH", bundle_path)
    monkeypatch.setattr(
        aot_runtime,
        "load_aot_bundle",
        lambda *_args, **_kwargs: pytest.fail("off mode loaded the packaged bundle"),
    )
    monkeypatch.setattr(aot_runtime, "_mode", "prefer")
    monkeypatch.setattr(aot_runtime, "_bundle", None)
    monkeypatch.setattr(aot_runtime, "_environment_checked", False)

    assert aot_runtime.aot_mode_generation()[0] == "off"


def test_require_mode_rejects_preexisting_jit_cache_entry():
    key = ("already-compiled",)
    cache = JITCache(name="fwd")
    cache[key] = object()

    configure_aot(mode="require", bundle=None)
    try:
        with pytest.raises(RuntimeError, match="no AOT bundle"):
            key in cache
    finally:
        configure_aot(mode="off")


def test_prefer_mode_replaces_preexisting_jit_cache_entry():
    key = ("already-compiled",)
    jit_function = object()
    aot_function = object()

    class PresentBundle:
        @staticmethod
        def lookup(family, lookup_key):
            return aot_function if (family, lookup_key) == ("fwd", key) else None

    cache = JITCache(name="fwd")
    cache[key] = jit_function
    configure_aot(mode="prefer", bundle=PresentBundle())
    try:
        assert key in cache
        assert cache[key] is aot_function
    finally:
        configure_aot(mode="off")


def test_off_mode_memory_hit_skips_aot_lookup(monkeypatch):
    key = ("memory",)
    cache = JITCache(name="fwd")
    cache[key] = object()
    monkeypatch.setattr(
        cache,
        "_try_load_from_aot",
        lambda *_args, **_kwargs: pytest.fail("off mode queried AOT"),
    )

    configure_aot(mode="off")
    try:
        assert key in cache
    finally:
        configure_aot(mode="off")


def test_off_mode_suppresses_aot_logs(caplog):
    caplog.set_level(logging.INFO, logger="flash_attn_aot")
    configure_aot(mode="off")

    aot_runtime._log_aot(logging.INFO, "AOT log must be suppressed")

    assert "AOT log must be suppressed" not in caplog.text


def test_aot_resident_hit_skips_repeated_bundle_lookup():
    key = ("resident",)

    class CountingBundle:
        calls = 0
        function = object()

        @classmethod
        def lookup(cls, family, lookup_key):
            cls.calls += 1
            return cls.function if (family, lookup_key) == ("fwd", key) else None

    cache = JITCache(name="fwd")
    configure_aot(mode="prefer", bundle=CountingBundle())
    try:
        assert key in cache
        for _ in range(10):
            assert key in cache
    finally:
        configure_aot(mode="off")

    assert CountingBundle.calls == 1


def test_capture_includes_new_compiles_and_cache_hits():
    cache = JITCache(name="fwd")
    function = object()
    key = ("key",)

    with capture_compiled_artifacts() as first:
        cache[key] = function
    with capture_compiled_artifacts() as second:
        assert key in cache

    assert [(item.family, item.key, item.function) for item in first] == [
        ("fwd", key, function)
    ]
    assert [(item.family, item.key, item.function) for item in second] == [
        ("fwd", key, function)
    ]


def test_artifact_identity_matches_compile_key_digest():
    key = ("exact", 42)

    identity = ArtifactIdentity.from_compile_key("fwd", key, target_arch="sm_90")

    assert identity.family == "fwd"
    assert identity.compile_key_digest == compile_key_digest(key)
    assert identity.target_arch == "sm_90"


def test_multi_arch_bundle_keeps_same_auxiliary_key_per_arch(tmp_path, monkeypatch):
    key = ("shared-auxiliary-key",)
    digest = compile_key_digest(key)
    records = []
    for target_arch in ("sm_90", "sm_100"):
        artifact_path = tmp_path / target_arch / "bwd_pre" / f"{target_arch}.o"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_bytes(target_arch.encode())
        records.append(
            ArtifactRecord(
                target_arch=target_arch,
                family="bwd_pre",
                compile_key=repr(key),
                compile_key_digest=digest,
                relative_path=artifact_path.relative_to(tmp_path).as_posix(),
                symbol="test_func",
                size_bytes=artifact_path.stat().st_size,
                sha256=sha256_file(artifact_path),
            )
        )
    manifest = create_manifest(
        target_archs=("sm_90", "sm_100"),
        artifacts=tuple(records),
    )
    bundle = AOTBundle(tmp_path, manifest)
    loaded_paths = []
    monkeypatch.setenv("FLASH_ATTENTION_ARCH", "sm_100")
    monkeypatch.setattr(
        aot_runtime.cute.runtime,
        "load_module",
        lambda path, **_kwargs: loaded_paths.append(path)
        or SimpleNamespace(test_func=object()),
    )

    assert bundle.lookup("bwd_pre", key) is not None
    assert loaded_paths[0].endswith("sm_100/bwd_pre/sm_100.o")


def test_compile_only_context_is_nested_and_restored():
    assert not is_compile_only()
    with compile_only(fake_tensor_mode=False):
        assert is_compile_only()
        with compile_only(fake_tensor_mode=False):
            assert is_compile_only()
        assert is_compile_only()
    assert not is_compile_only()


def test_compile_key_literal_describes_one_forward_artifact():
    key = (
        cutlass.Float16,
        64,
        64,
        4,
        True,
        False,
        False,
        False,
        None,
        None,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        128,
        128,
        1,
        384,
        False,
        True,
        90,
        False,
        False,
        None,
        False,
        True,
        True,
        True,
        True,
        False,
        False,
        None,
        None,
        None,
        0,
    )

    literal = aot_runtime._compile_key_literal("fwd", key)

    assert literal.startswith("(Float16, 64, 64, 4, True")
    parsed = AOTKernelKey.parse_literal(
        target_arch="sm_90",
        family="fwd",
        value=literal,
    )
    assert parsed.target_arch == "sm_90"
    assert parsed.family == "fwd"
    assert parsed.compile_key == key


def test_prefer_mode_logs_each_missing_key_once(caplog):
    class MissingBundle:
        @staticmethod
        def lookup(_family, _key):
            return None

    caplog.set_level(logging.WARNING, logger="flash_attn_aot")
    configure_aot(mode="prefer", bundle=MissingBundle())
    try:
        assert ("first",) not in JITCache(name="fwd")
        assert ("first",) not in JITCache(name="fwd")
        assert ("second",) not in JITCache(name="bwd")
    finally:
        configure_aot(mode="off")

    messages = [
        record.message for record in caplog.records if "FA4 AOT miss" in record.message
    ]
    assert len(messages) == 2
    assert "family=fwd" in messages[0]
    assert "compile_key=('first',)" in messages[0]
    assert "family=bwd" in messages[1]
    assert "compile_key=('second',)" in messages[1]


def test_prefer_mode_without_bundle_logs_each_missing_key_once(caplog):
    key = ("no-bundle-first",)
    caplog.set_level(logging.WARNING, logger="flash_attn_aot")
    configure_aot(mode="prefer", bundle=None)
    try:
        assert key not in JITCache(name="fwd")
        assert key not in JITCache(name="fwd")
    finally:
        configure_aot(mode="off")

    messages = [
        record.message for record in caplog.records if "FA4 AOT miss" in record.message
    ]
    assert len(messages) == 1
    assert "family=fwd" in messages[0]
    assert "compile_key=('no-bundle-first',)" in messages[0]


def test_aot_hit_log_includes_compile_key_and_artifact(caplog, monkeypatch, tmp_path):
    key = ("hit",)
    function = object()

    caplog.set_level(logging.INFO, logger="flash_attn_aot")
    bundle = _make_integrity_bundle(
        tmp_path,
        compile_key_digest_value=compile_key_digest(key),
    )
    target_arch = bundle.manifest.target_archs[0]
    monkeypatch.setenv("FLASH_ATTENTION_ARCH", target_arch)
    monkeypatch.setattr(
        aot_runtime.cute.runtime,
        "load_module",
        lambda *_args, **_kwargs: SimpleNamespace(test_func=function),
    )
    configure_aot(mode="prefer", bundle=bundle)
    try:
        assert key in JITCache(name="fwd")
    finally:
        configure_aot(mode="off")

    assert any(
        "FA4 AOT hit family=fwd" in record.message
        and f"artifact={target_arch}/fwd/test.o" in record.message
        and "compile_key=('hit',)" in record.message
        for record in caplog.records
    )


def test_bundle_rejects_codegen_settings_mismatch(tmp_path, monkeypatch):
    bundle = _make_integrity_bundle(tmp_path)
    expected = aot_runtime.current_environment()
    mismatched = dict(expected)
    mismatched["codegen_settings"] = dict(expected["codegen_settings"])
    mismatched["codegen_settings"]["fa_clc"] = (
        "False" if mismatched["codegen_settings"]["fa_clc"] == "True" else "True"
    )
    monkeypatch.setattr(aot_runtime, "current_environment", lambda: mismatched)

    with pytest.raises(RuntimeError, match="codegen_settings"):
        bundle.validate()


def test_bundle_allows_host_log_level_change(tmp_path, monkeypatch):
    original_level = fa_logging.get_fa_log_level()
    monkeypatch.setattr(fa_logging, "_fa_log_level", 0)
    bundle = _make_integrity_bundle(tmp_path)
    monkeypatch.setattr(fa_logging, "_fa_log_level", 1)
    try:
        bundle.validate()
    finally:
        monkeypatch.setattr(fa_logging, "_fa_log_level", original_level)
