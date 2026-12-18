"""TBM Taxonomy v5.0.1 loader and zero-shot query-to-tower router."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import TAXONOMY_PATH


@dataclass(frozen=True)
class TBMRouteResult:
    """Predicted TBM Tower(s) for a user query."""

    predicted_towers: list[str]
    scores: dict[str, float]
    confidence: float


# Lightweight domain keyword hints complementing semantic similarity.
# Only generic, vendor-neutral domain terms derived from the TBM tower definitions are
# allowed here: brand/product names would leak benchmark answers into the router.
_TOWER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Compute": ("server", "cpu", "gpu", "vm", "virtualisasi", "virtualization", "hpc", "compute", "hyperconverged", "hiperkonvergen", "hci", "akselerator"),
    "Storage": ("storage", "penyimpanan", "all-flash", "nvme", "san", "nas", "backup", "archive", "object storage"),
    "Network": ("switch", "router", "wifi", "wi-fi", "access point", "lan", "wan", "sd-wan", "6 ghz", "optics", "cabling", "nirkabel"),
    "Security": ("firewall", "edr", "xdr", "siem", "soc", "zero trust", "ransomware", "vpn", "ips", "ids", "disaster recovery", "kerentanan"),
    "Data Center": ("ups", "cooling", "pendingin", "pdu", "rack power", "data center", "datacenter", "kva", "daya", "kebakaran"),
    "Application": ("kubernetes", "container", "kontainer", "middleware", "api", "microservices", "devops", "ci/cd", "licensing", "ai model"),
    "Data": ("database", "sql", "nosql", "data warehouse", "etl", "data management", "governance", "analytics"),
    "Delivery": ("monitoring", "observability", "itsm", "service desk", "project management", "operations center", "apm", "kvm", "konsol"),
    "Tech Management": ("finops", "showback", "chargeback", "biaya cloud", "cost", "enterprise architecture", "vendor management"),
    "Risk & Compliance": ("iam", "identity", "identitas", "access governance", "pam", "audit", "compliance", "kepatuhan", "gdpr", "iso", "kata sandi", "password"),
    "Smart Devices": ("iot", "sensor", "industrial", "scada", "ot", "edge device", "smart device", "cctv", "nvr", "kamera"),
    "End User": ("vdi", "desktop virtual", "thin client", "laptop", "workstation", "conferencing", "av", "printer", "workspace"),
}


def load_taxonomy(path: Path = TAXONOMY_PATH) -> dict[str, Any]:
    """Load TBM Taxonomy v5.0.1 JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_tower_names(path: Path = TAXONOMY_PATH) -> list[str]:
    """Return ordered list of TBM Tower names."""
    data = load_taxonomy(path)
    return [t["name"] for t in data.get("towers", [])]


class TBMRouter:
    """Routes a query to relevant TBM Towers using embeddings + domain keywords."""

    def __init__(self, embed_fn: Any, taxonomy_path: Path = TAXONOMY_PATH, use_keywords: bool = True) -> None:
        self.use_keywords = use_keywords  # False = semantic-only router (ablation)
        self.taxonomy = load_taxonomy(taxonomy_path)
        self.towers = self.taxonomy.get("towers", [])
        self.tower_names = [t["name"] for t in self.towers]
        self._embed_fn = embed_fn

        # Build rich semantic descriptions for each tower
        descriptions = []
        for t in self.towers:
            sub = ", ".join(t.get("sub_towers", []))
            descriptions.append(f"{t['name']}: {t['definition']} Sub-towers: {sub}.")
        self._tower_embeddings = self._embed_fn(descriptions)

    def route(self, query: str, top_n: int = 2, min_score: float = 0.28) -> TBMRouteResult:
        """Predict the most relevant TBM Tower(s) for a query."""
        q_emb = self._embed_fn([query])[0]
        sem_scores = np.dot(self._tower_embeddings, q_emb)

        q_lower = query.lower()
        combined: dict[str, float] = {}
        for idx, name in enumerate(self.tower_names):
            score = float(sem_scores[idx])
            kws = _TOWER_KEYWORDS.get(name, ()) if self.use_keywords else ()
            hits = sum(1 for kw in kws if re.search(rf"\b{re.escape(kw)}\b", q_lower))
            if hits > 0:
                score += min(0.35, 0.18 * hits)
            combined[name] = round(score, 4)

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        top_score = ranked[0][1] if ranked else 0.0
        predicted = [name for name, sc in ranked[:top_n] if sc >= min_score and sc >= top_score * 0.72]
        if not predicted and ranked and top_score >= min_score:
            predicted = [ranked[0][0]]

        return TBMRouteResult(
            predicted_towers=predicted,
            scores=combined,
            confidence=top_score,
        )
