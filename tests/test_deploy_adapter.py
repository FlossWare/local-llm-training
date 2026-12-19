"""Regression tests for deploy_adapter.py - each encodes an ec-converge
confirmed finding. Run: python3 -m pytest tests/ -q
All external boundaries (transformers, subprocess, shutil.which) are mocked.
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

    base_dir = tmp_path / "base"; adapter_dir = tmp_path / "adapter"
    base_dir.mkdir(); adapter_dir.mkdir()
    (tmp_path / "convert_hf_to_gguf.py").write_text("# stub")
    monkeypatch.setattr("shutil.which", lambda b: "/usr/bin/ollama" if b == "ollama" else None)

    import deploy_adapter as mod
    mod.CONVERTER = str(tmp_path / "convert_hf_to_gguf.py")
    mod.GGUF_DIR = str(tmp_path / "ggufs")
    return mod, str(base_dir), str(adapter_dir)


def run_main(mod, base, adapter, name="ok-name"):
    sys.argv = ["deploy_adapter.py", base, adapter, name]
    mod.main()


def ok_run():
    r = subprocess.CompletedProcess([], 0)
    r.stdout = "ok"; r.stderr = ""
    return r


def test_smoke_failure_exits_nonzero(deploy, monkeypatch, capsys):
    """MAJOR-1 (round 1): smoke test must fail closed on nonzero returncode."""
    mod, base, adapter = deploy
    ok, fail = ok_run(), ok_run()
    fail.returncode = 1
    monkeypatch.setattr(subprocess, "run", mock.MagicMock(side_effect=[ok, ok, fail]))
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    captured = capsys.readouterr()
    assert e.value.code not in (0, None)
    assert "smoke test failed" in (captured.out + captured.err + str(e.value))


def test_smoke_timeout_exits_nonzero(deploy, monkeypatch, capsys):
    """MAJOR-2 (round 1): smoke timeout must be caught."""
    mod, base, adapter = deploy
    ok = ok_run()
    timeout_exc = subprocess.TimeoutExpired(cmd="ollama", timeout=120)
    monkeypatch.setattr(subprocess, "run", mock.MagicMock(side_effect=[ok, ok, timeout_exc]))
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    captured = capsys.readouterr()
    assert e.value.code not in (0, None)
    assert "timed out" in (captured.out + captured.err + str(e.value))


def test_modelfile_has_bos_markers_stop(deploy, monkeypatch):
    """MAJOR-3 (round 2): Ollama modelfile must carry BOS + markers + stop."""
    mod, base, adapter = deploy
    paths = {}
    real_open = open
    def spy_open(path, mode="r", *a, **k):
        if str(path).endswith(".modelfile") and "w" in mode:
            paths["modelfile"] = str(path)
        return real_open(path, mode, *a, **k)
    monkeypatch.setattr("builtins.open", spy_open)
    monkeypatch.setattr(subprocess, "run", mock.MagicMock(return_value=ok_run()))
    run_main(mod, base, adapter)
    content = real_open(paths["modelfile"]).read()
    assert BOS_TOKEN in content, "template missing BOS token"
    assert SYS_MARKER in content and USER_MARKER in content and ASSISTANT_MARKER in content
    assert ('PARAMETER stop "%s"' % EOS_TOKEN) in content


@pytest.mark.parametrize("bad", ["../evil", "a/b", "", "-lead", "name:"])
def test_rejects_bad_names(deploy, monkeypatch, bad):
    """MINOR (rounds 1-2): ollama name validation."""
    mod, base, adapter = deploy
    monkeypatch.setattr(subprocess, "run", mock.MagicMock(return_value=ok_run()))
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter, bad)
    assert "invalid ollama model name" in str(e.value)


def test_accepts_valid_tagged_name(deploy, monkeypatch):
    mod, base, adapter = deploy
    monkeypatch.setattr(subprocess, "run", mock.MagicMock(return_value=ok_run()))
    run_main(mod, base, adapter, "model-name:tag")


def test_rejects_missing_converter(deploy, monkeypatch):
    mod, base, adapter = deploy
    mod.CONVERTER = "/nonexistent/convert.py"
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    assert "converter not found" in str(e.value)


def test_rejects_missing_ollama_binary(deploy, monkeypatch):
    mod, base, adapter = deploy
    monkeypatch.setattr("shutil.which", lambda b: None)
    with pytest.raises(SystemExit) as e:
        run_main(mod, base, adapter)
    assert "ollama not found" in str(e.value)
