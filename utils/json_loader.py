# utils/json_loader.py

import json
from pathlib import Path

class JsonLoader:

    @staticmethod
    def load(path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found"
            )

        with open(path, encoding="utf-8") as f:
            return json.load(f)