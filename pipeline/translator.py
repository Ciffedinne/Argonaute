import json
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:7b"
GLOSSARY_DIR = Path(__file__).resolve().parent.parent / "databases" / "glossaries"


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
        parts.append(f"Consignes de style : {notes}")
    return "\n\n".join(parts)


def translate_lines(lines: list[str], source_lang: str = "ja") -> list[str]:
    lang_names = {"ja": "japonais", "ko": "coréen", "en": "anglais"}
    lang_label = lang_names.get(source_lang, source_lang)

    glossary = load_glossary(source_lang)
    full_text = "\n".join(lines)
    glossary_block = build_glossary_prompt(full_text, glossary)

    system_prompt = (
        f"Tu es un traducteur professionnel de mangas et webtoons ({lang_label} -> français). "
        "Traduis chaque dialogue de façon naturelle, orale et concise pour tenir dans une bulle. "
        "Respecte le registre de langue (familier vs poli). "
        "Réponds uniquement avec un objet JSON de la forme {\"translations\": [\"...\", ...]} "
        "contenant exactement autant d'éléments que l'entrée, dans le même ordre."
    )
    if glossary_block:
        system_prompt += f"\n\n{glossary_block}"

    payload = {
        "model": MODEL_NAME,
        "stream": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps({"lines": lines}, ensure_ascii=False)},
        ],
    }

    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    result = json.loads(data["message"]["content"])
    return result.get("translations", [])


if __name__ == "__main__":
    sample_ja = ["行くぞ！", "せんぱい、待ってよ！"]
    print("JA -> FR :", translate_lines(sample_ja, source_lang="ja"))

