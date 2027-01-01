"""Traduction sans Ollama : le modèle est remplacé par des réponses écrites d'avance."""
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

import translator


def answers(monkeypatch, *values):
    """Simule Ollama ; renvoie la liste des appels reçus."""
    calls, queue = [], list(values)

    def fake(prompt, **options):
        calls.append({"prompt": prompt, **options})
        value = queue.pop(0) if len(queue) > 1 else queue[0]
        return value if value.startswith("RAW:") else json.dumps({"fr": value})

    monkeypatch.setattr(translator, "_call_ollama", fake)
    return calls


@pytest.mark.parametrize("source,expected", [
    ("！？", "!?"), ("。。。", "..."), ("・・・", "..."), ("……", "..."), ("100%", "100%"),
])
def test_punctuation_never_reaches_the_model(monkeypatch, source, expected):
    calls = answers(monkeypatch, "inutile")
    assert translator.translate_single(source, "ja") == expected and not calls


@pytest.mark.parametrize("bad", [
    "RAW:Voici la traduction : Oui", "Oui 。 はい", "ㅋㅋ", "Traduction : Oui", "Oui (ou : Ouais)",
    "What are you doing?", "Oui, " * 30, "",
])
def test_bad_output_is_retried_then_refused(monkeypatch, bad):
    calls = answers(monkeypatch, bad)
    assert translator.translate_single("はい", "ja", max_retries=2) == ""
    assert len(calls) == 3 and "rejetée" in calls[-1]["prompt"]
    assert {c["temperature"] for c in calls} == {0.1}


def test_retry_keeps_glossary_and_context(monkeypatch):
    calls = answers(monkeypatch, "进", "Jin, attends !")
    result = translator.translate_single("进，等等！", "zh", context=[("走吧", "On y va.")])
    assert result == "Jin, attends !"
    assert "进 -> Jin" in calls[1]["prompt"] and "On y va." in calls[1]["prompt"]


@pytest.mark.parametrize("source,french", [("네", "Oui !"), ("OK!", "OK !"), ("JIN!", "Jin !")])
def test_short_lines_are_accepted(monkeypatch, source, french):
    answers(monkeypatch, french)
    lang = "ko" if source == "네" else "en"
    assert translator.translate_single(source, lang) == french


def test_english_echo_is_refused_and_split_words_are_joined(monkeypatch):
    calls = answers(monkeypatch, "THIS IS IMPORTANT")
    assert translator.translate_single("THIS IS IMPOR- TANT", "en", max_retries=0) == ""
    assert "IMPORTANT" in calls[0]["prompt"]


def test_wrapping_quotes_only_are_removed(monkeypatch):
    answers(monkeypatch, "Il a dit « non »")
    assert translator.translate_single("「いや」と言った", "ja") == "Il a dit « non »"


def test_glossary_matches_whole_words_and_skips_false_names():
    assert not translator.glossary_matches("zh", "我们前进，开始进攻")
    assert translator.glossary_matches("zh", "进，前进！")[0][1] == "Jin"
    assert not translator.glossary_matches("ko", "인형")
    assert translator.glossary_matches("ko", "형은 어디야?")
    assert translator.glossary_matches("en", "THE GUILD MASTERS")
    assert not translator.glossary_matches("en", "GUILD MASTERPIECE")
    assert translator.missing_names("进！", "Avance !", "zh") == ["Jin"]


def test_lines_receive_previous_and_next(monkeypatch):
    calls = answers(monkeypatch, "Un.", "Deux.", "Trois.")
    assert translator.translate_lines(["一", "二", "三"], "zh") == ["Un.", "Deux.", "Trois."]
    assert "一 => Un." in calls[1]["prompt"] and "- 三" in calls[1]["prompt"]


def test_unreachable_server_stops_the_run(monkeypatch):
    def down(*_, **__):
        raise urllib.error.URLError("refus")

    monkeypatch.setattr(translator, "_call_ollama", down)
    monkeypatch.setattr(translator.time, "sleep", lambda _: None)
    with pytest.raises(translator.TranslationError):
        translator.translate_single("はい", "ja", max_retries=1)
