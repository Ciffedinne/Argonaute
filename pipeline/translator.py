import re
import json
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:14b"

CJK_PATTERN = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
HAS_WORD_CHAR = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

SYSTEM_PROMPT = (
    "Tu es un traducteur professionnel de mangas, manhuas et webtoons vers le français. "
    "Tu réponds EXCLUSIVEMENT par la traduction française finale, sur une seule ligne, sans commentaire ni alternative. "
    "Il est STRICTEMENT INTERDIT d'inclure le moindre caractère chinois, japonais ou coréen. "
    "Translittère les noms propres et surnoms en alphabet latin (ex: 进 -> Jin, 枫酱 -> Kaede-chan). "
    "Respecte la grammaire française (accord au masculin pluriel pour un groupe mixte, "
    "une information/situation est « transmise » ou « relayée », pas « informée »)."
)

FEW_SHOT_EXAMPLES = {
    "zh": (
        "Exemples :\n"
        "- 「是」 -> Oui !\n"
        "- 「那么」 -> Alors\n"
        "- 「请多多关照」 -> Je compte sur vous !\n"
        "- 「我会帮忙的」 -> Je vais donner un coup de main !\n"
    ),
    "ja": (
        "Exemples :\n"
        "- 「はい」 -> Oui !\n"
        "- 「よろしくお願いします」 -> Je compte sur vous !\n"
        "- 「部のこと」 -> le club\n"
    ),
    "ko": (
        "Exemples :\n"
        "- 「네」 -> Oui !\n"
        "- 「잘 부탁해요」 -> Je compte sur vous !\n"
    ),
    "en": (
        "Exemples :\n"
        "- \"I'm counting on you!\" -> Je compte sur vous !\n"
    ),
}


def _load_glossary(source_lang: str, source_text: str = "") -> str:
    root = Path(__file__).resolve().parent.parent
    glossary_path = root / "databases" / "glossaries" / f"{source_lang}_fr.json"
    if not glossary_path.exists():
        return ""
    try:
        data = json.loads(glossary_path.read_text(encoding="utf-8-sig"))
        if not data:
            return ""
        entries = {}
        for section in ("terms", "characters", "places"):
            entries.update(data.get(section, {}))
        lines = [f"- {k} -> {v}" for k, v in entries.items() if not source_text or k in source_text]
        if data.get("notes"):
            lines.append(f"Consigne : {data['notes']}")
        if not lines:
            return ""
        return "Glossaire à respecter :\n" + "\n".join(lines) + "\n"
    except Exception as e:
        print(f"[AVERTISSEMENT] Glossaire ignor? ({glossary_path}) : {e}")
        return ""


def _clean_response(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    # Si le modèle a quand même ajouté une explication, ne garde que la première ligne utile
    result = lines[0].strip('"«»“”').strip()
    return result


def _call_ollama(prompt: str, temperature: float = 0.1, model: str | None = None) -> str:
    payload = {
        "model": model or MODEL_NAME,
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
    strict_retry: bool = False,
) -> str:
    lang_names = {
        "ja": "japonais",
        "ko": "coréen",
        "en": "anglais",
        "zh": "chinois",
    }
    lang_label = lang_names.get(source_lang, source_lang)

    if strict_retry:
        return (
            f"Traduis intégralement et fidèlement cette phrase du {lang_label} vers le français naturel. "
            "ZÉRO caractère chinois, japonais ou coréen. Translittère les noms propres. "
            "Réponds uniquement par la traduction.\n\n"
            f"Phrase : {text}\n"
            "Français :"
        )

    few_shot = FEW_SHOT_EXAMPLES.get(source_lang, "")
    glossary = _load_glossary(source_lang, text)

    return (
        f"Traduis cette réplique de manga/manhua du {lang_label} vers le français.\n"
        "Règles strictes :\n"
        "1. 100 % en français naturel, oral et fluide.\n"
        "2. ZÉRO caractère chinois, japonais ou coréen dans la réponse.\n"
        "3. Traduis chaque proposition intégralement sans rien omettre ni ajouter.\n"
        "4. Ne traduis pas systématiquement « 就 » par « déjà ».\n"
        "5. « avant-garde » est invariable au singulier (« à l'avant-garde »).\n\n"
        f"{glossary}"
        f"{few_shot}\n"
        f"Réplique :\n{text}\n\n"
        "Traduction française :"
    )


def translate_single(
    text: str,
    source_lang: str = "ja",
    context: list[str] | None = None,
    max_retries: int = 3,
    model: str | None = None,
    temperature: float = 0.1,
) -> str:
    clean_text = text.strip()
    if not clean_text:
        return ""

    if not HAS_WORD_CHAR.search(clean_text):
        return "..." if any(c in clean_text for c in (".", "．", "…")) else clean_text

    result = ""
    for attempt in range(max_retries + 1):
        strict_retry = attempt > 0
        prompt = _build_prompt(
            clean_text,
            source_lang=source_lang,
            strict_retry=strict_retry,
        )
        temp = temperature if attempt == 0 else 0.4
        raw = _call_ollama(prompt, temperature=temp, model=model)
        result = _clean_response(raw)

        if result and not CJK_PATTERN.search(result):
            return result

    if result and CJK_PATTERN.search(result):
        return ""
    return result


def translate_lines(
    lines: list[str],
    source_lang: str = "ja",
    context: list[str] | None = None,
) -> list[str]:
    return [
        translate_single(line, source_lang=source_lang, context=context)
        for line in lines
    ]

