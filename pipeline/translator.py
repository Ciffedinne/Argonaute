"""Traduction d'une réplique par Ollama : sortie JSON, validation stricte, contexte et glossaire."""
from __future__ import annotations

import json
import re
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:14b"
GLOSSARY_DIR = Path(__file__).resolve().parent.parent / "databases" / "glossaries"
LANG_NAMES = {"ja": "japonais", "ko": "coréen", "en": "anglais", "zh": "chinois"}
RESPONSE_SCHEMA = {"type": "object", "properties": {"fr": {"type": "string"}}, "required": ["fr"]}

# Écritures qui ne doivent jamais apparaître dans le français (CJK, kana, hangul, cyrillique...)
FOREIGN_SCRIPT = re.compile(
    "[\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u1100-\u11ff\u3000-\u30ff\u3130-\u318f"
    "\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7ff\uf900-\ufaff\uff00-\uffef"
    "\U00020000-\U0003ffff]"
)
PUNCTUATION = str.maketrans({"。": ".", "、": ",", "「": "«", "」": "»", "『": "«", "』": "»",
                             "【": "[", "】": "]", "〜": "~"})
META = re.compile(
    r"^\W*(traduction( française)?|réplique|voici (la|une|ma) traduction[^:]{0,30}) ?:"
    r"|\((ou|note|ndt|litt)\b",
    re.IGNORECASE,
)
ENGLISH_WORDS = frozenset(
    "the you and is what don't i'm it's you're can't this that with have your they "
    "we're was will not of be my".split()
)
ENGLISH_ECHOES = frozenset("no yes what why how wait".split())

SYSTEM_PROMPT = (
    "Tu es traducteur professionnel de mangas, manhuas et webtoons vers le français. "
    "Tu traduis le sens d'une réplique en français oral et naturel, sans rien ajouter ni omettre. "
    "Une réplique courte reste courte. "
    "Tu gardes le même tutoiement ou vouvoiement et la même orthographe des noms que dans "
    "les répliques précédentes. Tu écris uniquement en alphabet latin et tu translittères les noms. "
    'Tu réponds par un objet JSON {"fr": "..."} et rien d\'autre.'
)

EXAMPLES = {
    "ja": [("えっ！？", "Hein ?!"), ("行くぞ！", "On y va !")],
    "zh": [("什么！？", "Quoi ?!"), ("我们走吧。", "Allons-y.")],
    "ko": [("뭐라고?!", "Quoi ?!"), ("가자!", "On y va !")],
    "en": [("HUH?!", "Hein ?!"), ("LET'S GO.", "Allons-y.")],
}


class TranslationError(RuntimeError):
    """Ollama injoignable ou mal configuré : le run doit s'arrêter, pas produire du vide."""


# --- Glossaire -------------------------------------------------------------

def _term_pattern(term: str) -> str:
    escaped = re.escape(term)
    if re.search("[\uac00-\ud7af]", term):  # les particules coréennes suivent le mot
        return "(?<![\uac00-\ud7af])" + escaped
    if re.search(r"[A-Za-z]", term):  # mot entier : « King » n'est pas dans « looking »
        return r"(?<!\w)" + escaped + r"(?:s|es){0,1}(?!\w)"
    return escaped


def _read_glossary(source_lang: str) -> dict:
    path = GLOSSARY_DIR / f"{source_lang}_fr.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError) as error:
        print(f"[AVERTISSEMENT] Glossaire ignoré ({path}) : {error}")
        return {}


def glossary_matches(source_lang: str, source_text: str) -> list[tuple[str, str, str]]:
    """[(terme, français, section)] présents dans le texte, le plus long terme d'abord.

    Une entrée vaut "français" ou {"fr": "français", "not_in": ["mot à ignorer"]}.
    """
    data = _read_glossary(source_lang)
    entries = []
    for section in ("terms", "characters", "places"):
        for term, value in data.get(section, {}).items():
            value = value if isinstance(value, dict) else {"fr": value}
            entries.append((term, value["fr"], section, value.get("not_in", [])))
    remaining, found = source_text, []
    for term, french, section, not_in in sorted(entries, key=lambda e: -len(e[0])):
        searched = remaining
        for word in not_in:
            searched = searched.replace(word, "\0")
        if re.search(_term_pattern(term), searched, re.IGNORECASE):
            found.append((term, french, section))
            remaining = re.sub(_term_pattern(term), "\0", remaining, flags=re.IGNORECASE)
    return found


def _load_glossary(source_lang: str, source_text: str = "") -> str:
    lines = [f"- {term} -> {french}" for term, french, _ in glossary_matches(source_lang, source_text)]
    notes = _read_glossary(source_lang).get("notes")
    if notes:
        lines.append(f"Consigne : {notes}")
    return "Glossaire à respecter :\n" + "\n".join(lines) + "\n" if lines else ""


def missing_names(source: str, french: str, source_lang: str) -> list[str]:
    """Noms propres du glossaire présents dans la source mais absents du français (à relire)."""
    return [fr for _, fr, section in glossary_matches(source_lang, source)
            if section != "terms" and fr.casefold() not in french.casefold()]


# --- Nettoyage et validation ----------------------------------------------

def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(PUNCTUATION)
    text = re.sub(r"[・·‥⋯]+|\.{2,}", "...", text)
    return " ".join(text.split())


def _parse_response(raw: str) -> str:
    """Le champ "fr" de la réponse JSON ; tout autre format est rejeté."""
    try:
        value = json.loads(raw)["fr"]
    except (ValueError, KeyError, TypeError):
        return ""
    if not isinstance(value, str):
        return ""
    value = _normalize(value)
    for left, right in (('"', '"'), ("«", "»"), ("“", "”")):  # guillemets qui englobent tout
        inner = value[1:-1]
        if value.startswith(left) and value.endswith(right) and left not in inner and right not in inner:
            value = inner.strip()
    return value


def rejection_reason(source: str, french: str, source_lang: str) -> str | None:
    if not french:
        return "réponse vide ou format JSON non respecté"
    if FOREIGN_SCRIPT.search(french):
        return "caractères non latins"
    if META.search(french):
        return "commentaire ou alternative au lieu de la seule traduction"
    if len(french) > 40 + len(source) * (3 if source_lang == "en" else 6):
        return "beaucoup trop long : ne rien ajouter à la réplique"
    words = re.findall(r"[a-z']+", french.casefold().replace("’", "'"))
    if len(ENGLISH_WORDS.intersection(words)) >= 2:
        return "anglais au lieu du français"
    same = french.casefold().strip(" .!?") == source.casefold().strip(" .!?")
    if source_lang == "en" and same and (len(words) > 2 or ENGLISH_ECHOES.intersection(words)):
        return "réplique recopiée sans être traduite"
    return None


# --- Appel du modèle -------------------------------------------------------

def _call_ollama(prompt: str, temperature: float = 0.1, model: str | None = None,
                 seed: int = 42, num_ctx: int = 4096, timeout: float = 120) -> str:
    payload = {
        "model": model or MODEL_NAME,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False,
        "format": RESPONSE_SCHEMA,
        "options": {"temperature": temperature, "seed": seed, "num_ctx": num_ctx,
                    "num_predict": 400},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("response", "").strip()


def _build_prompt(text: str, source_lang: str, context: list[tuple[str, str]] | None = None,
                  following: list[str] | None = None, rejected: str | None = None) -> str:
    language = LANG_NAMES.get(source_lang, source_lang)
    parts = [_load_glossary(source_lang, text)]
    parts.append("Exemples :\n" + "".join(
        f'{source} => {json.dumps({"fr": french}, ensure_ascii=False)}\n'
        for source, french in EXAMPLES.get(source_lang, [])))
    if context:
        parts.append("Répliques précédentes (contexte, ne pas retraduire) :\n"
                     + "".join(f"- {source} => {french}\n" for source, french in context))
    if following:
        parts.append("Répliques suivantes (contexte, ne pas traduire) :\n"
                     + "".join(f"- {source}\n" for source in following))
    if rejected:
        parts.append(f"Ta réponse précédente a été rejetée : {rejected}.\n")
    parts.append(f"Traduis du {language} UNIQUEMENT cette réplique :\n{text}\n")
    return "\n".join(part for part in parts if part)


def translate_single(
    text: str,
    source_lang: str = "ja",
    context: list[tuple[str, str]] | None = None,
    max_retries: int = 3,
    model: str | None = None,
    temperature: float = 0.1,
    following: list[str] | None = None,
    seed: int = 42,
    num_ctx: int = 4096,
    timeout: float = 120,
) -> str:
    """Traduction validée, ou "" si aucune tentative n'est acceptable."""
    clean_text = " ".join(text.split())
    if source_lang == "en":  # mots coupés en fin de ligne : « IMPOR- TANT »
        clean_text = re.sub(r"(?<=[A-Za-z])- (?=[A-Za-z])", "", clean_text)
    if not clean_text:
        return ""
    if not any(c.isalpha() for c in clean_text):  # ponctuation ou nombre seul
        return _normalize(clean_text)

    reason = None
    for attempt in range(max_retries + 1):
        prompt = _build_prompt(clean_text, source_lang, context, following, reason)
        try:
            raw = _call_ollama(prompt, temperature=temperature, model=model,
                               seed=seed + attempt, num_ctx=num_ctx, timeout=timeout)
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == max_retries:
                raise TranslationError(f"Ollama : HTTP {error.code} {error.reason}") from error
            time.sleep(attempt + 1)
            continue
        except (OSError, ValueError) as error:  # connexion, délai, enveloppe illisible
            if attempt == max_retries:
                raise TranslationError(f"Ollama injoignable : {error}") from error
            time.sleep(attempt + 1)
            continue
        french = _parse_response(raw)
        reason = rejection_reason(clean_text, french, source_lang)
        if reason is None:
            return french
    return ""


def translate_lines(lines: list[str], source_lang: str = "ja", context_lines: int = 3,
                    **options) -> list[str]:
    """Traduit des répliques dans l'ordre de lecture, chacune avec ses voisines."""
    history: list[tuple[str, str]] = []
    results = []
    for index, line in enumerate(lines):
        french = translate_single(
            line, source_lang=source_lang,
            context=history[-context_lines:] if context_lines else None,
            following=lines[index + 1:index + 2] if context_lines else None,
            **options)
        results.append(french)
        if french:
            history.append((line, french))
    return results
