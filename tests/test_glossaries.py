import glob, json

def test_glossaries_utf8_no_bom_and_schema():
    paths = sorted(glob.glob("databases/glossaries/*.json"))
    assert paths, "Aucun glossaire trouv?"
    for p in paths:
        raw = open(p, "rb").read()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM d?tect? dans {p}"
        text = raw.decode("utf-8")
        for bad in ("?", "??", "???"):
            assert bad not in text, f"Mojibake/artefact {bad!r} dans {p}"
        data = json.loads(text)
        assert isinstance(data, dict) and data
