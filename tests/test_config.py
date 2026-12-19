import json

from imlscout.config import DEFAULT_CONFIG, load_config, strip_json_comments

OAI_CONFIG = """{
  // OAI mandatory parameters
  "ClassName" : "IMLScout",
  "NegativeFilters": { "SeriesDescription": ["IMLSCOUT"] },
  "imlscoutmodel": "/root/iml-scout-model.pth",
  "url": "http://example.org/a",  /* block comment */
  "AgeLRF": 0.5,
  "minimal_row_number": 100, // 2000
  "control_for_aet": false
}"""


def test_strip_comments_keeps_strings():
    data = json.loads(strip_json_comments(OAI_CONFIG))
    assert data["url"] == "http://example.org/a"
    assert data["minimal_row_number"] == 100


def test_load_original_oai_config(tmp_path, monkeypatch):
    monkeypatch.delenv("IMLSCOUT_MODEL", raising=False)
    path = tmp_path / "oai_imlscout.json"
    path.write_text(OAI_CONFIG)
    cfg = load_config(path)
    assert cfg["AgeLRF"] == 0.5
    assert cfg["imlscoutmodel"] == "/root/iml-scout-model.pth"
    assert "ClassName" not in cfg
    assert cfg["SexLRF"] == DEFAULT_CONFIG["SexLRF"]


def test_precedence(tmp_path, monkeypatch):
    path = tmp_path / "c.json"
    path.write_text('{"imlscoutmodel": "m.pth"}')
    assert load_config(path)["imlscoutmodel"] == str(tmp_path / "m.pth")
    monkeypatch.setenv("IMLSCOUT_MODEL", "/env/m.pth")
    assert load_config(path)["imlscoutmodel"] == "/env/m.pth"
    assert load_config(path, {"imlscoutmodel": "/cli/m.pth"})["imlscoutmodel"] == "/cli/m.pth"
