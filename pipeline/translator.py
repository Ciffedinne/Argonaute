import re
import json
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:7b"

# Détecte les caractères chinois, japonais (hiragana/katakana) ou coréens (hangul)
CJK_PATTERN = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

SYSTEM_PROMPT = (
    "Tu es un traducteur professionnel de mangas, manhuas et webtoons vers le français. "
    "Tu réponds EXCLUSIVEMENT en français naturel et fluide. "
    "Il est STRICTEMENT INTERDIT d'inclure le moindre caractère chinois, japonais ou coréen dans ta réponse. "
    "Translittère les noms propres et surnoms en alphabet latin (ex: 进 -> Jin, 枫酱 -> Kaede-chan). "
    "Ne donne que la traduction finale, sans guillemets ni explication."
)

FEW_SHOT_EXAMPLES = {
    "zh": (
        "Exemples de traductions naturelles en français :\n"
        "- 「是」 (en réponse à un rapport ou un ordre) -> Oui !\n"
        "- 「请多多关照」 -> Je compte sur vous !\n"
        "- 「我情况是听说了 但你真的来了」 -> J'avais entendu parler de la situation, mais tu es vraiment venu.\n"
        "- 「我会帮忙的」 -> Je vais donner un coup de main !\n"
    ),
    "ja": (
        "Exemples de traductions naturelles en français :\n"
        "- 「はい」 -> Oui !\n"
        "- 「よろしくお願いします」 -> Je compte sur vous !\n"
        "- 「そんな泣かないで」 -> Ne pleure pas comme ça…\n"
    ),
    "ko": (
        "Exemples de traductions naturelles en français :\n"
        "- 「네」 -> Oui !\n"
        "- 「잘 부탁해요」 -> Je compte sur vous !\n"
    ),
    "en": (
        "Exemples de traductions naturelles en français :\n"
        "- \"I'm counting on you!\" -> Je compte sur vous !\n"
    ),
}


def _load_glossary(source_lang: str) -> str:
    glossary_path = Path(f"databases/glossaries/{source_lang}_fr.json")
    if not glossary_path.exists():
        return ""
    try:
        data = json.loads(glossary_path.read_text(encoding="utf-8"))
        if not data:
            return ""
        lines = [f"- {k} -> {v}" for k, v in data.items()]
        return "Glossaire à respecter :\n" + "\n".join(lines) + "\n"
    except Exception:
        return ""


def _call_ollama(prompt: str, temperature: float = 0.15) -> str:
    payload = {
        "model": MODEL_NAME,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
        },
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("response", "").strip()


def _build_prompt(
    text: str,
    source_lang: str,
    context: list[str] | None = None,
    strict_retry: bool = False,
) -> str:
    lang_names = {
        "ja": "japonais",
        "ko": "coréen",
        "en": "anglais",
        "zh": "chinois",
    }
    lang_label = lang_names.get(source_lang, source_lang)

    # En cas de relance : prompt ultra-court sans contexte étranger pour éviter la contamination CJK
    if strict_retry:
        return (
            f"Traduis cette phrase du {lang_label} vers un français naturel et intégral. "
            "ZÉRO caractère étranger (chinois, japonais ou coréen). Translittère les noms propres.\n\n"
            f"Phrase : {text}\n"
            "Français :"
        )

    few_shot = FEW_SHOT_EXAMPLES.get(source_lang, "")
    glossary = _load_glossary(source_lang)

    context_block = ""
    if context:
        ctx_lines = "\n".join(f"- {c}" for c in context if c.strip())
        if ctx_lines:
            context_block = (
                "Contexte des autres bulles de la page (à utiliser uniquement pour comprendre "
                "qui parle, les noms propres et les réponses courtes comme 'Oui', NE PAS les traduire) :\n"
                f"{ctx_lines}\n\n"
            )

    return (
        f"Traduis cette réplique de manga/manhua du {lang_label} vers le français.\n"
        "Règles :\n"
        "1. Réponds 100 % en français naturel et fluide (dialogue de BD).\n"
        "2. ZÉRO caractère chinois, japonais ou coréen dans ta réponse.\n"
        "3. Traduis INTÉGRALEMENT toute la réplique sans rien couper, sans guillemets, sans explication.\n"
        "4. Garde les noms propres cohérents (ex: 进 = Jin).\n\n"
        f"{glossary}"
        f"{few_shot}\n"
        f"{context_block}"
        f"Réplique à traduire :\n{text}\n\n"
        "Traduction française :"
    )


def translate_single(
    text: str,
    source_lang: str = "ja",
    context: list[str] | None = None,
    max_retries: int = 3,
) -> str:
    clean_text = text.strip()
    if not clean_text:
        return ""

    result = ""
    for attempt in range(max_retries + 1):
        strict_retry = attempt > 0
        prompt = _build_prompt(
            clean_text,
            source_lang=source_lang,
            context=context,
            strict_retry=strict_retry,
        )
        temp = 0.15 if attempt == 0 else 0.5
        result = _call_ollama(prompt, temperature=temp).strip()
        result = result.strip('"«»“”').strip()

        if not CJK_PATTERN.search(result):
            return result

    return result


def translate_lines(
    lines: list[str],
    source_lang: str = "ja",
    context: list[str] | None = None,
) -> list[str]:
    """Traduit une liste de bulles en français avec contexte optionnel."""
    return [
        translate_single(line, source_lang=source_lang, context=context)
        for line in lines
    ]
