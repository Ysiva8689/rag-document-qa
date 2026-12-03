"""RAG document question-answering pipeline.

Pipeline stages:
  1. Ingest   - read a .txt / .md / .pdf document into plain text
  2. Chunk    - split text into overlapping word windows
  3. Embed    - encode chunks with a Hugging Face sentence-transformer
  4. Index    - store vectors in a FAISS index (cosine similarity)
  5. Retrieve - find the chunks most relevant to a question
  6. Answer   - extractive answer: rank sentences inside the retrieved
                chunks against the question and return the best one(s),
                with the source chunks shown for transparency.

The extractive answer step needs no external API and no large generative
model, so the whole demo runs locally on CPU.

Usage:
    python rag_qa.py --doc data/sample_doc.txt --question "What is RAG?"
    python rag_qa.py --doc data/sample_doc.txt            # interactive mode
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------------------------------
# 1. Ingest
# --------------------------------------------------------------------------
def load_document(path: str | Path) -> str:
    """Read a .txt/.md file directly, or extract text from a .pdf."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    raise ValueError(f"Unsupported file type: {suffix} (use .txt, .md or .pdf)")


# --------------------------------------------------------------------------
# 2. Chunk
# --------------------------------------------------------------------------
def find_headings(text: str) -> set[str]:
    """Lines that look like headings: short, on their own line, unpunctuated."""
    return {
        line.strip()
        for line in text.splitlines()
        if 0 < len(line.strip()) <= 60
        and not line.strip().endswith((".", "!", "?", ":", ","))
    }


def _normalize(text: str) -> str:
    """Terminate heading-like lines with a period.

    Documents often put a heading on its own line with no punctuation.
    Without this step, word-window chunking glues the heading onto the
    next sentence, which corrupts sentence-level answer extraction.
    """
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if 0 < len(stripped) <= 60 and not stripped.endswith((".", "!", "?", ":", ",")):
            out.append(stripped + ".")
        else:
            out.append(line)
    return "\n".join(out)


def chunk_text(text: str, chunk_words: int = 120, overlap: int = 30) -> list[str]:
    """Split text into overlapping word windows."""
    words = _normalize(text).split()
    if not words:
        return []
    step = max(1, chunk_words - overlap)
    chunks = [
        " ".join(words[i : i + chunk_words])
        for i in range(0, len(words), step)
    ]
    return [c for c in chunks if c.strip()]


# --------------------------------------------------------------------------
# 3-4. Embed + index
# --------------------------------------------------------------------------
class RagIndex:
    """FAISS index over sentence-transformer embeddings of text chunks."""

    def __init__(self, model_name: str = EMBED_MODEL):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.faiss = faiss
        self.chunks: list[str] = []
        self.headings: set[str] = set()
        self.index = None

    def build(self, chunks: list[str], headings: set[str] | None = None) -> None:
        if not chunks:
            raise ValueError("No chunks to index.")
        self.headings = headings or set()
        embeddings = self.model.encode(
            chunks, convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        self.index = self.faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.chunks = chunks

    # ----------------------------------------------------------------------
    # 5. Retrieve
    # ----------------------------------------------------------------------
    def retrieve(self, question: str, top_k: int = 3) -> list[tuple[str, float]]:
        q = self.model.encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        scores, ids = self.index.search(q, min(top_k, len(self.chunks)))
        return [
            (self.chunks[i], float(s))
            for s, i in zip(scores[0], ids[0])
            if i >= 0
        ]

    # ----------------------------------------------------------------------
    # 6. Answer (extractive)
    # ----------------------------------------------------------------------
    def answer(self, question: str, top_k: int = 3) -> dict:
        """Return the best-matching sentence(s) from the retrieved chunks."""
        hits = self.retrieve(question, top_k=top_k)
        if not hits:
            return {"answer": "", "sources": []}

        sentences: list[str] = []
        for chunk, _ in hits:
            for s in re.split(r"(?<=[.!?])\s+", chunk):
                s = s.strip()
                # Skip headings, and skip fragments that start lowercase:
                # a chunk window can begin mid-sentence, and its first
                # fragment is a continuation, not a standalone answer.
                if len(s) <= 20 or s.rstrip(".") in self.headings:
                    continue
                if s[0].islower():
                    continue
                sentences.append(s)
        if not sentences:
            return {"answer": hits[0][0], "sources": hits}

        sent_emb = self.model.encode(
            sentences, convert_to_numpy=True, normalize_embeddings=True
        )
        q_emb = self.model.encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        )
        sims = (sent_emb @ q_emb.T).ravel()
        best = sentences[int(np.argmax(sims))]
        return {"answer": best, "sources": hits}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG document QA demo")
    parser.add_argument("--doc", required=True, help="Path to .txt/.md/.pdf document")
    parser.add_argument("--question", help="Question to ask (omit for interactive mode)")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)

    text = load_document(args.doc)
    chunks = chunk_text(text)
    print(f"Loaded {args.doc}: {len(text.split())} words -> {len(chunks)} chunks")

    rag = RagIndex()
    rag.build(chunks, headings=find_headings(text))
    print(f"Indexed {len(chunks)} chunks with {EMBED_MODEL}\n")

    def ask(question: str) -> None:
        result = rag.answer(question, top_k=args.top_k)
        print(f"Q: {question}")
        print(f"A: {result['answer']}")
        print("Top source chunks:")
        for chunk, score in result["sources"]:
            print(f"  [{score:.3f}] {chunk[:110]}...")
        print()

    if args.question:
        ask(args.question)
    else:
        print("Interactive mode - type a question, or 'quit' to exit.")
        while True:
            try:
                q = input("> ").strip()
            except EOFError:
                break
            if q.lower() in {"quit", "exit", "q"}:
                break
            if q:
                ask(q)
    return 0


if __name__ == "__main__":
    sys.exit(main())
