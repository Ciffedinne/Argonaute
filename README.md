@'
# Argonaute

IA **100 % locale et hors ligne** de traduction de mangas et de webtoons (**JA / KO / EN → FR**).

## Pipeline
1. **Détection** : repérage des bulles et découpage intelligent des bandes webtoon (`Comic Text Detector`).
2. **OCR** : extraction du texte par langue (`manga-ocr` pour le japonais, `PaddleOCR` pour le coréen et l'anglais).
3. **Bases & RAG local** : injection des glossaires (`databases/glossaries/`) et mémoire de traduction (`databases/vector_db/`).
4. **Traduction** : LLM local via Ollama (ex. `Qwen 7B/8B Q4` dimensionné pour 8 Go de VRAM).
5. **Inpainting & Typesetting** : effacement du texte (`LaMa`) et réinsertion de la traduction en français (`Pillow`).

## Structure du projet
```text
Argonaute/
├── models/          # Poids OCR, détection, inpainting, LLM (exclus de Git)
├── databases/
│   ├── glossaries/  # Dictionnaires stricts (ja_fr.json, ko_fr.json, en_fr.json)
│   └── vector_db/   # Base vectorielle RAG locale (exclue de Git)
├── input/           # Planches ou webtoons bruts
├── output/          # Images traduites
└── pipeline/        # Scripts Python du pipeline