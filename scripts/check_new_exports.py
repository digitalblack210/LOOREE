"""Check Hugging Face for new NVIDIA speech ONNX exports not yet in models.json.

Usage:
    python scripts/check_new_exports.py
    python scripts/check_new_exports.py --format json
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "src" / "looree" / "models.json"

PUBLISHERS = {
    "istupakov": "onnx-asr",
    "csukuangfj2": "sherpa-onnx",
}
INCLUDE_TOKENS = ("parakeet", "nemotron", "canary")
# Exclude non-US models and US models built on non-US bases.
EXCLUDE_TOKENS = ("canary-qwen", "qwen", "whisper", "sensevoice", "funasr", "gigaam", "firered", "zipformer")


def fetch_publisher_models(author: str, limit: int = 100, timeout: float = 15.0) -> list[dict]:
    params = urllib.parse.urlencode(
        {"author": author, "limit": limit, "sort": "lastModified", "direction": -1}
    )
    url = f"https://huggingface.co/api/models?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "looree-export-checker/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def is_candidate(repo_id: str) -> bool:
    low = repo_id.lower()
    if any(tok in low for tok in EXCLUDE_TOKENS):
        return False
    return any(tok in low for tok in INCLUDE_TOKENS) and "onnx" in low


def find_new_exports(registry_path: Path = REGISTRY_PATH) -> list[dict]:
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    known_repos = {entry["repo"].lower() for entry in data.get("models", [])}

    found: list[dict] = []
    for author, backend in PUBLISHERS.items():
        for item in fetch_publisher_models(author):
            repo_id = item.get("id", "")
            if not repo_id or not is_candidate(repo_id):
                continue
            if repo_id.lower() in known_repos:
                continue
            found.append(
                {
                    "repo": repo_id,
                    "backend": backend,
                    "last_modified": (item.get("lastModified") or "")[:10],
                    "downloads": item.get("downloads", 0),
                    "url": f"https://huggingface.co/{repo_id}",
                }
            )
    found.sort(key=lambda entry: entry["last_modified"], reverse=True)
    return found


def format_markdown(items: list[dict]) -> str:
    if not items:
        return "No new NVIDIA speech ONNX exports found."
    lines = [
        f"Found **{len(items)}** NVIDIA speech ONNX export(s) not yet in `src/looree/models.json`:",
        "",
        "| Repo | Backend | Updated | Downloads |",
        "|---|---|---|---:|",
    ]
    for item in items:
        lines.append(
            f"| [{item['repo']}]({item['url']}) | `{item['backend']}` | "
            f"{item['last_modified']} | {item['downloads']} |"
        )
    lines.append("")
    lines.append("Review any candidate before adding it to `src/looree/models.json`.")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--fail-on-new", action="store_true", help="exit 1 when new exports are found")
    args = parser.parse_args()

    items = find_new_exports()
    if args.format == "json":
        print(json.dumps(items, indent=2))
    else:
        print(format_markdown(items))
    return 1 if (args.fail_on_new and items) else 0


if __name__ == "__main__":
    sys.exit(main())
