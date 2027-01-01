import glob, json

def test_glossaries_utf8_no_bom_and_schema():
    paths = sorted(glob.glob("databases/glossaries/*.json"))
    assert paths, "Aucun glossaire trouve"
    for p in paths:
        raw = open(p, "rb").read()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM detecte dans {p}"
        text = raw.decode("utf-8")
        for bad in ("\u00c3", "\u00e2\u20ac", "\ufffd"):
            assert bad not in text, f"Mojibake {bad!r} dans {p}"
        data = json.loads(text)
        assert isinstance(data, dict) and data
