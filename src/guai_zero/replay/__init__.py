"""Self-contained HTML export for recorded games."""
import json
from pathlib import Path


def write_html(game, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    path.write_text(template.replace("__GAME__", json.dumps(game, ensure_ascii=False)), encoding="utf-8")
    print(f"{len(game['steps'])} 步 · 队伍得分 {game['scores']} · {path.resolve().as_uri()}")
