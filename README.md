# rag-document-qa

A small, working Retrieval-Augmented Generation (RAG) pipeline in Python.
It ingests a document, chunks it, embeds the chunks with a Hugging Face
sentence-transformer, indexes them in FAISS, retrieves the passages most
relevant to a question, and answers extractively — the best-matching
sentence from the retrieved chunks, with sources shown.

No external API keys and no large generative model are required: the whole
demo runs locally on CPU.

## Architecture

```
 document (.txt / .md / .pdf)
        |
   load_document()          pypdf for PDFs, plain read for text
        |
   chunk_text()             overlapping word windows (120 words, 30 overlap)
        |
   SentenceTransformer      sentence-transformers/all-MiniLM-L6-v2
        |
   FAISS IndexFlatIP        cosine similarity over normalized vectors
        |
   retrieve(question)       top-k chunks for the embedded question
        |
   answer()                 sentence-level re-scoring inside the top
                            chunks -> best sentence + source chunks
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The embedding model (~90 MB) downloads from Hugging Face on first run and
is cached afterwards.

## Usage

One question:

```bash
python rag_qa.py --doc data/sample_doc.txt --question "Why is chunk overlap used?"
```

Interactive mode:

```bash
python rag_qa.py --doc data/sample_doc.txt
> What are the limitations of RAG?
```

Example output (abridged):

```
Loaded data/sample_doc.txt: 399 words -> 5 chunks
Indexed 5 chunks with sentence-transformers/all-MiniLM-L6-v2

Q: Why is chunk overlap used?
A: Overlapping chunks repeat the last few words of one chunk at the start
   of the next, which reduces the chance that important context is lost
   at a boundary.
Top source chunks:
  [0.609] model, and the index returns the chunks whose vectors are...
  [0.469] in half at a chunk boundary. Overlapping chunks repeat the...
```

## Design notes

- **Extractive answering** keeps the demo self-contained and verifiable:
  every answer is a literal sentence from the source document. Swapping in
  a generative step (e.g. a `transformers` pipeline) only changes the
  `answer()` method — retrieval stays the same.
- **Cosine similarity** is implemented as an inner-product FAISS index
  over L2-normalized embeddings.
- Chunk size/overlap are CLI-free constants in `chunk_text()`; tune them
  there for longer documents.

## License

MIT — see [LICENSE](LICENSE).
