"""Measures retrieval: does the first passage come from the right document?

    python -m eval.run
"""
import json
from pathlib import Path

from app import store

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    store.init()
    for path in sorted((ROOT / "sample_docs").glob("*.md")):
        store.add_document(path.name, path.read_text(encoding="utf-8"))
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    correct = 0
    for q in questions:
        found = store.search(q["question"], limit=1)[0]["document"]
        correct += found == q["document"]
        print("OK  " if found == q["document"] else "MISS", q["question"], "->", found)
    print(f"Right document first: {correct}/{len(questions)}")


if __name__ == "__main__":
    main()
