import json
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:7b"
GLOSSARY_DIR = Path(__file__).resolve().parent.parent / "databases" / "glossaries"

FEW_SHOTS = {
    "ja": (
        "Exemples d'adaptation naturelle (japonais -> français manga) :\n"
        "JA: 行くぞ！\n"
        "FR: On y va !\n"
        "JA: 毎日同じ事の繰り返し…つまらねー\n"
        "FR: Tous les jours la même routine… c'est trop barbant.\n"
        "JA: ふざけんなよ！\n"
        "FR: Tu te fous de moi ?!"
    ),
    "ko": (
        "Exemples d'adaptation naturelle (coréen -> français webtoon) :\n"
        "KO: 진짜 미쳤어?\n"
        "FR: T'es sérieux ou t'es complètement fou ?\n"
        "KO: 가자!\n"
        "FR: Allez, on y va !"
    ),
    "en": (
        "Exemples d'adaptation naturelle (anglais -> français manga) :\n"
        "EN: looks like we're the only ones on board.\n"
        "FR: On dirait qu'on est les seuls à bord.\n"
        "EN: guess this isn't exactly tourist country...\n"
        "FR: Faut croire que c'est pas vraiment un coin touristique..."
    ),
    "zh": (
        "Exemples d'adaptation naturelle (chinois -> français manhua) :\n"
        "ZH: 走吧！\n"
        "FR: On y va !\n"
        "ZH: 你疯了吗？\n"
        "FR: T'es devenu fou ou quoi ?\n"
        "ZH: 别废话了！\n"
        "FR: Arrête de blablater !"
    ),
}


def load_glossary(source_lang: str) -> dict:
    path = GLOSSARY_DIR / f"{source_lang}_fr.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def build_glossary_prompt(text: str, glossary: dict) -> str:
    if not glossary:
        return ""
    lines = []
    for section in ("characters", "places", "terms"):
        for src, tgt in glossary.get(section, {}).items():
            if src in text:
                lines.append(f"- « {src} » -> « {tgt} »")
    notes = glossary.get("notes", "")
    parts = []
    if lines:
        parts.append("Glossaire obligatoire :\n" + "\n".join(lines))
    if notes:
        parts.append(f"Notes : {notes}")
    return "\n\n".join(parts)


def _normalize_input(text: str, source_lang: str) -> str:
    text = text.strip()
    if source_lang == "en" and text.isupper():
        return text.lower()
    return text


def translate_lines(lines: list[str], source_lang: str = "ja") -> list[str]:
    if not lines:
        return []

    glossary = load_glossary(source_lang)
    results: list[str] = []

    lang_label = {
        "ja": "japonais",
        "ko": "coréen",
        "en": "anglais",
        "zh": "chinois",
    }.get(source_lang, source_lang)
    examples = FEW_SHOTS.get(source_lang, "")

    system_prompt = (
        f"Tu es un traducteur/adaptateur professionnel de mangas, manhuas et webtoons ({lang_label} -> français). "
        "Traduis chaque réplique en français naturel, idiomatique et vivant, tel qu'on le lit dans une vraie bulle de dialogue.\n"
        "Règles strictes :\n"
        "- Évite le mot-à-mot : privilégie les tournures naturelles et le vrai sens des expressions.\n"
        "- Respecte le niveau de langue et le ton du personnage.\n"
        "- Ne rajoute aucun mot inventé, commentaire ni explication.\n"
        "- Corrige mentalement les petites erreurs d'OCR avant de traduire.\n"
        "- Renvoie uniquement la traduction française, rien d'autre."
    )
    if examples:
        system_prompt = f"{system_prompt}\n\n{examples}"

    for raw_line in lines:
        clean_line = _normalize_input(raw_line, source_lang)
        glossary_block = build_glossary_prompt(raw_line, glossary)

        user_content = clean_line
        if glossary_block:
            user_content = f"{glossary_block}\n\nRéplique à traduire :\n{clean_line}"

        payload = {
            "model": MODEL_NAME,
            "stream": False,
            "options": {
                "temperature": 0.15,
                "top_p": 0.9,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }

        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            translated = data["message"]["content"].strip()
            results.append(translated)

    return results


if __name__ == "__main__":
    sample_zh = ["走吧！", "别废话了！"]
    print("ZH -> FR :", translate_lines(sample_zh, source_lang="zh"))
