import os
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    # Ollama 주소는 실행 환경마다 달라서 config.yaml이 아니라 환경 변수로 받는다
    config["ollama_url"] = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    return config
