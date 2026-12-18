"""Grounded answer generator with Groq/Gemini support and extractive fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from src.config import GEMINI_API_KEY, GEMINI_MODEL, GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL


@dataclass
class GenerationResult:
    """Generated answer with citations, provider used, and latency."""

    answer: str
    cited_chunk_ids: list[str]
    provider: str
    latency_ms: float
    errors: list[str] = field(default_factory=list)


_SYSTEM_PROMPT = (
    "Anda adalah asisten riset produk infrastruktur TI berbasis TBM Taxonomy. "
    "Jawablah pertanyaan HANYA berdasarkan konteks dokumen yang diberikan. "
    "Sebutkan chunk_id sumber dalam format [chunk_id] untuk setiap klaim fakta. "
    "Jika konteks tidak cukup untuk menjawab, nyatakan dengan jujur bahwa dokumen tidak mendukung jawaban tersebut."
)


def _describe_error(name: str, exc: Exception, secrets: list[str]) -> str:
    """Short, key-free description of a provider failure for display in the UI."""
    msg = f"{type(exc).__name__}: {exc}".replace(chr(10), " ")
    for secret in secrets:
        if secret:
            msg = msg.replace(secret, "***")
    status = getattr(exc, "status_code", None)
    prefix = f"{name} (HTTP {status})" if status else name
    return f"{prefix}: {msg[:220]}"


def _format_context(chunks: list[dict[str, Any]]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(
            f"[{c['chunk_id']}] Produk: {c.get('product_name')} | Vendor: {c.get('vendor')} | "
            f"TBM Tower: {c.get('tbm_tower')} | Halaman: {c.get('page')}\n{c.get('text', '')}"
        )
    return "\n\n---\n\n".join(blocks)


def _extractive_fallback(query: str, chunks: list[dict[str, Any]], reason: str) -> tuple[str, list[str]]:
    if not chunks:
        return (
            "Maaf, tidak ditemukan dokumen produk yang relevan di korpus untuk menjawab pertanyaan tersebut.",
            [],
        )
    lines = [
        f"**Ringkasan Ekstraktif** *(mode fallback: {reason})*\n",
        f"Berdasarkan dokumen teratas yang ditemukan untuk pertanyaan *\"{query}\"*:\n",
    ]
    cited = []
    for c in chunks[:3]:
        cid = c["chunk_id"]
        cited.append(cid)
        snippet = c.get("text", "").replace("\n", " ").strip()[:320]
        lines.append(
            f"- **{c.get('product_name')}** ({c.get('vendor')} — *{c.get('tbm_tower')}*) "
            f"`[{cid}]`: {snippet}..."
        )
    return "\n".join(lines), cited


def generate_answer(query: str, chunks: list[dict[str, Any]]) -> GenerationResult:
    """Generate a grounded answer using Groq, Gemini, or extractive fallback."""
    t0 = time.perf_counter()
    if not chunks:
        ans, cited = _extractive_fallback(query, chunks, "tidak ada bukti relevan")
        return GenerationResult(ans, cited, "abstention", round((time.perf_counter() - t0) * 1000, 2))

    context = _format_context(chunks)
    user_prompt = f"Pertanyaan:\n{query}\n\nKonteks Dokumen:\n{context}"
    valid_ids = {c["chunk_id"] for c in chunks}
    errors: list[str] = []
    secrets = [GROQ_API_KEY, GEMINI_API_KEY]
    if not GROQ_API_KEY and not GEMINI_API_KEY:
        errors.append("Tidak ada GROQ_API_KEY / GEMINI_API_KEY yang terbaca (cek Secrets atau .env).")

    # 1. Try Groq
    if GROQ_API_KEY:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL, timeout=20.0)
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=700,
            )
            text = (resp.choices[0].message.content or "").strip()
            cited = [cid for cid in valid_ids if cid in text]
            if not text:
                raise ValueError("respons kosong dari model")
            return GenerationResult(text, cited, f"groq:{GROQ_MODEL}", round((time.perf_counter() - t0) * 1000, 2))
        except Exception as exc:
            errors.append(_describe_error(f"Groq [{GROQ_MODEL}]", exc, secrets))

    # 2. Try Gemini
    if GEMINI_API_KEY:
        try:
            from google import genai

            client = genai.Client(api_key=GEMINI_API_KEY)
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=f"{_SYSTEM_PROMPT}\n\n{user_prompt}",
            )
            text = (resp.text or "").strip()
            cited = [cid for cid in valid_ids if cid in text]
            if not text:
                raise ValueError("respons kosong dari model")
            return GenerationResult(text, cited, f"gemini:{GEMINI_MODEL}", round((time.perf_counter() - t0) * 1000, 2))
        except Exception as exc:
            errors.append(_describe_error(f"Gemini [{GEMINI_MODEL}]", exc, secrets))

    # 3. Extractive fallback (no API key or quota exhausted)
    ans, cited = _extractive_fallback(query, chunks, "API key tidak tersedia / kuota habis")
    return GenerationResult(
        ans, cited, "extractive_fallback", round((time.perf_counter() - t0) * 1000, 2), errors
    )
