"""Regression tests for deploy_adapter.py - pins the fixes from the
ec-converge review of the deploy pipeline:
  - every subprocess step (convert / create / smoke) fails closed on
    nonzero exit or timeout,
  - the GGUF artifact is verified to exist and be non-empty,
  - the modelfile test asserts BOS positionally (the template must open
    with BOS; a bare `BOS in content` check is vacuous because the stop
    line carries the same token),
  - the template is pinned to a golden string (markers + newlines),
  - failed deploys roll back partial {name}.gguf / {name}.modelfile,
  - failure paths (converter, create, missing dirs) are covered.

Deliberate deviation from the repo's "no test framework / flat scripts"
norm: this pytest suite exists to lock in the review fixes; it is not the
repo's general testing pattern (see NORMS.md).
Run: python3 -m pytest tests/ -q
All external boundaries (torch, transformers, peft, subprocess,
shutil.which) are mocked; no real model, converter, or ollama is needed.
Coverage is limited to the mocked boundaries - the live deploy is manual.
"""
import os
import subprocess
import sys
import types
from unittest import mock

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

BOS_TOKEN = "<|endoftext|>"
EOS_TOKEN = "<|endoftext|>"
SYS_MARKER = "<|system|>"
USER_MARKER = "<|user|>"
ASSISTANT_MARKER = "<|assistant|>"

# Golden template: newline-terminated system/user turns, generation prompt
# ends at the assistant marker with no trailing newline.
EXPECTED_TEMPLATE = ('TEMPLATE """' + BOS_TOKEN
                     + '{{ if .System }}<|system|>\n{{ .System }}\n{{ end }}'
                     + '{{ if .Prompt }}<|user|>\n{{ .Prompt }}\n{{ end }}'
                     + '<|assistant|>{{ .Response }}"""')


@pytest.fixture
def deploy(monkeypatch, tmp_path):
    fake_model = mock.MagicMock()
    transformers_mod = types.SimpleNamespace(
        AutoModelForCausalLM=mock.MagicMock(return_value=fake_model),
        AutoTokenizer=mock.MagicMock(return_value=mock.MagicMock()),
    )
    peft_mod = types.SimpleNamespace(PeftModel=types.SimpleNamespace(
        from_pretrained=mock.MagicMock(return_value=mock.MagicMock(
            merge_and_unload=mock.MagicMock(return_value=fake_model)))))
    torch_mod = types.SimpleNamespace(bfloat16="bfloat16")
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    monkeypatch.setitem(sys.modules, "peft", peft_mod)
    # Force a fresh import so module-level names bind to this test's mocks.
    monkeypatch.delitem(sys.modules, "deploy_adapter", raising=False)

    base_dir = tmp_path / "base"; adapter_dir = tmp_path / "adapter"
    base_dir.mkdir(); adapter_dir.mkdir()
    (tmp_path / "convert_hf_to_gguf.py").write_text("# stub")
    monkeypatch.setattr("shutil.which", lambda b: "/usr/bin/ollama" if b == "ollama" else None)

    import deploy_adapter as mod
    mod.CONVERTER = str(tmp_path / "convert_hf_to_gguf.py")
    mod.GGUF_DIR = str(tmp_path / "ggufs")
    return mod, str(base_dir), str(adapter_dir), tmp_path


def run_main(mod, base, adapter, name="ok-name"):
    sys.argv = ["deploy_adapter.py", base, adapter, name]
    mod.main()


def fake_subprocess_run(monkeypatch, create_gguf=True, fail_at=None, timeout_at=None):
    """Mock subprocess.run to emulate converter / ollama create / ollama run.

    fail_at / timeout_at: one of "convert", "create", "smoke" - makes that
    step return rc=1 / raise TimeoutExpired. The converter step writes a
    non-empty GGUF at --outfile (unless create_gguf=False); on conversion
    failure a partial file is left behind so cleanup can be exercised.
    """
    def fake_run(cmd, *args, **kwargs):
        joined = " ".join(str(c) for c in cmd)
        if "convert_hf_to_gguf" in joined:
            step = "convert"
        elif list(cmd[:2]) == ["ollama", "create"]:
            step = "create"
        elif list(cmd[:2]) == ["ollama", "run"]:
            step = "smoke"
        else:
            step = None
        if timeout_at == step:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 0))
        r = subprocess.CompletedProcess(cmd, 1 if fail_at == step else 0)
        r.stdout = "fail" if fail_at == step else "ok"
        r.stderr = "boom" if fail_at == step else ""
        if step == "convert" and create_gguf:
            with open(cmd[cmd.index("--outfile") + 1], "wb") as fh:
                fh.write(b"GGUF-stub")
        return r
    monkeypatch.setattr(subprocess, "run", mock.MagicMock(side_effect=fake_run))


def gguf_path(mod, name="ok-name"):
    return os.path.join(mod.GGUF_DIR, f"{name}.gguf")


def modelfile_path(mod, name="ok-name"):
    return os.path.join(mod.GGUF_DIR, f"{name}.modelfile")


def test_smoke_failure_exits_nonzero(deploy, monkeypatch, capsys):
    """MAJOR-1 (round 1): smoke test must fail closed on nonzero returncode."""
    mod, base, adapter, _ = deploy
    fake_subprocess_run(monkeypatch, fail_at="smoke")
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    captured = capsys.readouterr()
    assert e.value.code not in (0, None)
    assert "smoke test failed" in (captured.out + captured.err + str(e.value))
    # failed deploy rolls back its published artifacts
    assert not os.path.exists(gguf_path(mod))
    assert not os.path.exists(modelfile_path(mod))


def test_smoke_timeout_exits_nonzero(deploy, monkeypatch, capsys):
    """MAJOR-2 (round 1): smoke timeout must be caught."""
    mod, base, adapter, _ = deploy
    fake_subprocess_run(monkeypatch, timeout_at="smoke")
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    captured = capsys.readouterr()
    assert e.value.code not in (0, None)
    assert "timed out" in (captured.out + captured.err + str(e.value))
    assert not os.path.exists(gguf_path(mod))
    assert not os.path.exists(modelfile_path(mod))


def test_conversion_timeout_exits_nonzero(deploy, monkeypatch, capsys):
    """MAJOR-1 (fix): converter step must have a timeout and fail closed."""
    mod, base, adapter, _ = deploy
    fake_subprocess_run(monkeypatch, timeout_at="convert")
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    captured = capsys.readouterr()
    assert e.value.code not in (0, None)
    assert "timed out" in (captured.out + captured.err + str(e.value))


def test_conversion_failure_exits_nonzero(deploy, monkeypatch, capsys):
    """Claim (4): conversion failure must abort the deploy loudly."""
    mod, base, adapter, _ = deploy
    fake_subprocess_run(monkeypatch, fail_at="convert")
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    captured = capsys.readouterr()
    assert e.value.code not in (0, None)
    assert "conversion failed" in (captured.out + captured.err + str(e.value))
    assert not os.path.exists(gguf_path(mod))


def test_conversion_missing_gguf_exits_nonzero(deploy, monkeypatch):
    """MINOR: converter exiting 0 but producing no GGUF must abort the deploy."""
    mod, base, adapter, _ = deploy
    fake_subprocess_run(monkeypatch, create_gguf=False)
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    assert "no GGUF" in str(e.value)


def test_ollama_create_timeout_exits_nonzero(deploy, monkeypatch, capsys):
    """MAJOR-1 (fix): ollama create must have a timeout and fail closed."""
    mod, base, adapter, _ = deploy
    fake_subprocess_run(monkeypatch, timeout_at="create")
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    captured = capsys.readouterr()
    assert e.value.code not in (0, None)
    assert "timed out" in (captured.out + captured.err + str(e.value))
    assert not os.path.exists(gguf_path(mod))
    assert not os.path.exists(modelfile_path(mod))


def test_ollama_create_failure_exits_nonzero(deploy, monkeypatch, capsys):
    """Claim (4): ollama create failure must abort before the smoke test."""
    mod, base, adapter, _ = deploy
    fake_subprocess_run(monkeypatch, fail_at="create")
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    captured = capsys.readouterr()
    assert e.value.code not in (0, None)
    assert "ollama create failed" in (captured.out + captured.err + str(e.value))
    assert not os.path.exists(gguf_path(mod))
    assert not os.path.exists(modelfile_path(mod))


def test_modelfile_has_bos_markers_stop(deploy, monkeypatch):
    """MAJOR-3 (round 2): Ollama modelfile must carry BOS + markers + stop.

    The BOS assert is positional (the template must open with BOS) - a bare
    `BOS_TOKEN in content` check is implied by the stop line and by the
    template suffix, so it cannot catch a dropped leading BOS. A golden
    assert pins the full template (markers + newlines).
    """
    mod, base, adapter, _ = deploy
    paths = {}
    real_open = open
    def spy_open(path, mode="r", *a, **k):
        if str(path).endswith(".modelfile") and "w" in mode:
            paths["modelfile"] = str(path)
        return real_open(path, mode, *a, **k)
    monkeypatch.setattr("builtins.open", spy_open)
    fake_subprocess_run(monkeypatch)
    run_main(mod, base, adapter)
    content = real_open(paths["modelfile"]).read()
    template_body = content.split('TEMPLATE """', 1)[1]
    assert template_body.startswith(BOS_TOKEN), "template does not open with BOS token"
    assert EXPECTED_TEMPLATE in content, "template drifted from the OLMoE markers/newlines"
    assert SYS_MARKER in content and USER_MARKER in content and ASSISTANT_MARKER in content
    assert ('PARAMETER stop "%s"' % EOS_TOKEN) in content


@pytest.mark.parametrize("bad", ["../evil", "a/b", "", "-lead", "name:"])
def test_rejects_bad_names(deploy, monkeypatch, bad):
    """MINOR (rounds 1-2): ollama name validation."""
    mod, base, adapter, _ = deploy
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter, bad)
    assert "invalid ollama model name" in str(e.value)


def test_accepts_valid_tagged_name(deploy, monkeypatch):
    mod, base, adapter, _ = deploy
    fake_subprocess_run(monkeypatch)
    run_main(mod, base, adapter, "model-name:tag")


def test_rejects_missing_base_dir(deploy):
    mod, base, adapter, _ = deploy
    with pytest.raises(SystemExit) as e:
        run_main(mod, "/nonexistent/base", adapter)
    assert "base model dir not found" in str(e.value)


def test_rejects_missing_adapter_dir(deploy):
    mod, base, adapter, _ = deploy
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, "/nonexistent/adapter")
    assert "adapter dir not found" in str(e.value)


def test_rejects_missing_converter(deploy):
    mod, base, adapter, _ = deploy
    mod.CONVERTER = "/nonexistent/convert.py"
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    assert "converter not found" in str(e.value)


def test_rejects_missing_ollama_binary(deploy, monkeypatch):
    mod, base, adapter, _ = deploy
    monkeypatch.setattr("shutil.which", lambda b: None)
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    assert "ollama not found" in str(e.value)
