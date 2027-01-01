from pathlib import Path
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("translator", Path("pipeline/translator.py").resolve())
translator = importlib.util.module_from_spec(spec)
sys.modules["translator"] = translator
spec.loader.exec_module(translator)


def test_load_glossary_flattens_and_filters():
    out = translator._load_glossary("zh", "\u8fdb\u6765\u4e86")
    assert "Jin" in out
    assert "terms ->" not in out


def test_translate_single_rejects_cjk(monkeypatch):
    monkeypatch.setattr(
        translator,
        "_call_ollama",
        lambda prompt, temperature=0.1, model=None: "Bonjour \u4f60\u597d",
    )
    assert translator.translate_single("\u4f60\u597d", source_lang="zh", max_retries=1) == ""
