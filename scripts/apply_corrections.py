"""Apply documented label corrections (data/tower_corrections.json) to corpus.jsonl and rebuild the index.

Idempotent: labels already corrected are skipped. Original labels are kept in
``tbm_tower_original`` / ``vendor_original`` so the change is auditable and reversible.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import CORPUS_PATH, DATA_DIR  # noqa: E402

CORRECTIONS_PATH = DATA_DIR / "tower_corrections.json"


def _match(product_id: str, table: dict[str, dict]) -> dict | None:
    for prefix, rule in table.items():
        if product_id.startswith(prefix):
            return rule
    return None


def main() -> None:
    corr = json.loads(CORRECTIONS_PATH.read_text(encoding="utf-8"))
    records = [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    changed = 0
    for r in records:
        rule = _match(r["product_id"], corr["tower"])
        if rule and r["tbm_tower"] == rule["from"]:
            r["tbm_tower_original"] = r["tbm_tower"]
            r["tbm_tower"] = rule["to"]
            r["tbm_mapping_rule"] = f"manual:{corr['version']}"
            r["tbm_mapping_confidence"] = "high"
            changed += 1
        rule = _match(r["product_id"], corr["vendor"])
        if rule and r["vendor"] == rule["from"]:
            r["vendor_original"] = r["vendor"]
            r["vendor"] = rule["to"]
            changed += 1

    with open(CORPUS_PATH, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Fields corrected: {changed}")

    if changed or "--rebuild" in sys.argv:
        from src.ingest import build_index

        print("Rebuilding FAISS + BM25 index (tower labels are part of indexed text)...")
        build_index(force=True)
        print("Index rebuilt.")


if __name__ == "__main__":
    main()
