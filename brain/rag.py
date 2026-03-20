"""RAG over synthetic patient history using FAISS + NIM embeddings.

Lightweight implementation: no LlamaIndex dependency. Uses the NIM
embedding endpoint directly via the OpenAI client and faiss-cpu for
vector search.

Usage:
    from brain.rag import query_patient_history
    result = query_patient_history("dizziness episodes")
"""

import os
import re
import time
import numpy as np
from pathlib import Path
from openai import OpenAI
from brain.config import NVIDIA_NIM_API_KEY, NVIDIA_NIM_BASE_URL

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "data" / "patient_history"
EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"
CHUNK_SIZE = 300        # characters per chunk
CHUNK_OVERLAP = 80      # overlap between chunks
TOP_K = 6               # number of chunks to retrieve

# ── Module state ──────────────────────────────────────────────────────────────

_client = OpenAI(base_url=NVIDIA_NIM_BASE_URL, api_key=NVIDIA_NIM_API_KEY)
_index = None           # FAISS index (built lazily)
_chunks: list[dict] = []  # [{text, source_file, section}, ...]
_ready = False


# ── Chunking ──────────────────────────────────────────────────────────────────

def _split_into_sections(text: str, filename: str) -> list[dict]:
    """Split a daily record into section-based chunks.

    Splits on '## ' headers. Each chunk carries metadata about its
    source file and section name for display in the dashboard.
    """
    chunks = []
    # Try section-based splitting first
    parts = re.split(r"(?=^## )", text, flags=re.MULTILINE)

    for part in parts:
        part = part.strip()
        if not part:
            continue

        # Extract section name from header
        header_match = re.match(r"^## (.+)$", part, re.MULTILINE)
        section = header_match.group(1) if header_match else "Header"

        # If chunk is too long, split further by character count
        if len(part) > CHUNK_SIZE * 2:
            words = part.split()
            current = []
            current_len = 0
            for word in words:
                if current_len + len(word) + 1 > CHUNK_SIZE and current:
                    chunks.append({
                        "text": " ".join(current),
                        "source_file": filename,
                        "section": section,
                    })
                    # Keep overlap
                    overlap_words = current[-(len(current) // 4):]
                    current = overlap_words + [word]
                    current_len = sum(len(w) for w in current) + len(current)
                else:
                    current.append(word)
                    current_len += len(word) + 1
            if current:
                chunks.append({
                    "text": " ".join(current),
                    "source_file": filename,
                    "section": section,
                })
        else:
            chunks.append({
                "text": part,
                "source_file": filename,
                "section": section,
            })

    return chunks


def _load_and_chunk() -> list[dict]:
    """Load all patient history files and split into chunks."""
    all_chunks = []

    if not DATA_DIR.exists():
        print("[rag] WARNING: data/patient_history/ not found. Run: python -m brain.generate_patient_history")
        return all_chunks

    for filepath in sorted(DATA_DIR.glob("*.txt")):
        text = filepath.read_text(encoding="utf-8")
        file_chunks = _split_into_sections(text, filepath.name)
        all_chunks.extend(file_chunks)

    print(f"[rag] Loaded {len(all_chunks)} chunks from {len(list(DATA_DIR.glob('*.txt')))} files")
    return all_chunks


# ── Embedding ─────────────────────────────────────────────────────────────────

def _embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a batch of texts via the NIM embedding endpoint."""
    # NIM embedding endpoint supports batches; process in groups of 50
    all_embeddings = []
    batch_size = 50

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = _client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
            encoding_format="float",
            extra_body={"input_type": "passage", "truncate": "END"},
        )
        for item in resp.data:
            all_embeddings.append(item.embedding)

    return np.array(all_embeddings, dtype="float32")


def _embed_query(text: str) -> np.ndarray:
    """Embed a single query text."""
    resp = _client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[text],
        encoding_format="float",
        extra_body={"input_type": "query", "truncate": "END"},
    )
    return np.array([resp.data[0].embedding], dtype="float32")


# ── Index ─────────────────────────────────────────────────────────────────────

def build_index():
    """Build the FAISS index from patient history documents.

    Called lazily on first query, or can be called at startup.
    """
    global _index, _chunks, _ready

    import faiss

    t0 = time.perf_counter()
    _chunks = _load_and_chunk()
    if not _chunks:
        print("[rag] No chunks to index.")
        return

    texts = [c["text"] for c in _chunks]
    embeddings = _embed_texts(texts)

    dim = embeddings.shape[1]
    _index = faiss.IndexFlatL2(dim)
    _index.add(embeddings)

    _ready = True
    elapsed = time.perf_counter() - t0
    print(f"[rag] FAISS index built: {_index.ntotal} vectors, dim={dim}, {elapsed:.1f}s")


# ── Query ─────────────────────────────────────────────────────────────────────

def query_patient_history(query: str, top_k: int = TOP_K) -> dict:
    """Retrieve relevant patient history chunks for a query.

    Returns:
        {
            "chunks": [{"text", "source_file", "section", "score"}, ...],
            "query": str,
        }
    """
    global _ready

    if not _ready:
        build_index()
    if not _ready or _index is None:
        return {"chunks": [], "query": query}

    query_vec = _embed_query(query)
    distances, indices = _index.search(query_vec, top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(_chunks):
            continue
        chunk = _chunks[idx].copy()
        chunk["score"] = float(dist)
        results.append(chunk)

    return {"chunks": results, "query": query}


def format_chunks_for_caregiver(chunks: list[dict]) -> list[dict]:
    """Format retrieved chunks as clean, readable entries for a family caregiver.

    No LLM call — deterministic, instant, and never fails.
    Groups by date, picks the most relevant sections, cleans up
    technical artifacts, and returns {date, summary} dicts.
    """
    if not chunks:
        return []

    # Skip the day-header chunks and sections a caregiver doesn't need
    SKIP_SECTIONS = {"Header", "Alerts Generated"}

    # Group chunks by source file (date) and deduplicate
    by_date: dict[str, list[dict]] = {}
    for c in chunks:
        section = c.get("section", "")
        if section in SKIP_SECTIONS:
            continue
        key = c["source_file"]
        if key not in by_date:
            by_date[key] = []
        by_date[key].append(c)

    entries = []
    for filename, file_chunks in by_date.items():
        date_label = _filename_to_date_label(filename)
        summaries = []
        for c in file_chunks:
            section = c.get("section", "")
            text = c["text"].strip()
            # Strip the ## header line
            text = re.sub(r"^## .+\n?", "", text).strip()
            if not text:
                continue
            text = _clean_section_text(section, text)
            if text:
                summaries.append(text)

        if summaries:
            entries.append({"date": date_label, "summary": " ".join(summaries)})

    return entries


def _clean_section_text(section: str, text: str) -> str:
    """Clean a single section's text for caregiver readability."""

    if section == "Conversation Summary":
        # Remove the trailing "Sentiment: negative/positive/neutral" line
        text = re.sub(r"\s*Sentiment:\s*\w+\s*$", "", text)
        # Collapse newlines
        text = re.sub(r"\n\s*", " ", text).strip()
        return text

    if section == "Heart Rate Trend":
        # Extract just the notable event if there is one, skip raw stats
        notable_match = re.search(r"Notable:\s*(.+)", text)
        if notable_match:
            notable = notable_match.group(1).strip()
            if "no notable" in notable.lower() or "minor fluctuations" in notable.lower():
                return ""
            # Also grab average HR
            avg_match = re.search(r"Average:\s*(\d+)\s*bpm", text)
            avg = f"Average HR {avg_match.group(1)} bpm. " if avg_match else ""
            return f"{avg}{notable}"
        return ""

    if section == "Medication Compliance":
        # Extract compliance rate and any missed meds
        rate_match = re.search(r"Compliance rate:\s*(\d+%)", text)
        rate = rate_match.group(1) if rate_match else None
        # Find missed windows
        missed = re.findall(r"(\w+)\s*\([^)]+\):\s*missed", text)
        if not missed and rate and rate == "100%":
            return ""  # all good, not interesting
        parts = []
        if missed:
            parts.append(f"{', '.join(w.title() for w in missed)} medication missed")
        if rate and rate != "100%":
            parts.append(f"compliance {rate}")
        return ". ".join(parts) + "." if parts else ""

    # Fallback: collapse whitespace, strip bullets
    text = re.sub(r"\n\s*", " ", text)
    text = re.sub(r"\s*-\s+", " ", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    if len(text) > 200:
        text = text[:197].rsplit(" ", 1)[0] + "..."
    return text


def _filename_to_date_label(filename: str) -> str:
    """Convert 'day_18_2026-03-05.txt' to 'Mar 5'."""
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", filename)
    if m:
        try:
            from datetime import datetime
            d = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return d.strftime("%b %d").replace(" 0", " ")
        except ValueError:
            pass
    return filename.replace(".txt", "").replace("_", " ")
