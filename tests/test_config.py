from blogsearch.config import load_config


def test_config_has_required_keys():
    config = load_config()
    assert config["blog"]["permalink"]
    assert config["chunking"]["max_tokens"] == 512
    assert config["models"]["large"]["name"]
    assert config["models"]["small"]["onnx_file"]


def test_ollama_url_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://example:1234")
    assert load_config()["ollama_url"] == "http://example:1234"
