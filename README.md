# RAG Document Intelligence

A multi-user, terminal-based Retrieval-Augmented Generation (RAG) application.

Users can create accounts, maintain isolated document collections, ingest PDF/TXT/DOCX files, and ask questions grounded in their own documents with source references.

## Implemented capabilities

- Local account registration and login with Argon2id password hashing
- Per-user document folders and FAISS vector indexes
- PDF, TXT, and DOCX text extraction
- Word-based chunking with overlap
- Local embeddings using Sentence Transformers
- FAISS cosine-similarity retrieval using normalized vectors and inner product
- SQLite persistence for users, documents, and chunk metadata
- Ollama-backed answer generation with source labels
- Document listing, duplicate detection, and deletion
- Tests for chunking, database isolation, and password verification

## Requirements

- Python 3.11
- Ollama installed locally
- An Ollama model pulled locally (default: llama3.2)

The embedding model is downloaded by Sentence Transformers on first use. An internet connection is required once unless the model is already cached.

## Installation

```bash
git clone https://github.com/Nis03-ui/RAG_LAB.git
cd RAG_LAB
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Configure Ollama

```bash
ollama pull llama3.2
ollama serve
```

Optional environment variables are listed in `.env.example`. They must be exported in the shell or loaded with a dotenv utility; the application does not automatically load `.env` files.

## Run

```bash
rag-lab menu
```

Or run the commands individually:

```bash
rag-lab register
rag-lab login
```

After login, use the interactive menu to upload documents, list documents, ask questions, and delete documents.

## Storage layout

Runtime data is created under `storage/` by default:

```text
storage/
├── rag_lab.sqlite3
└── users/
    └── <generated-user-id>/
        ├── documents/
        └── vector_index.faiss
```

SQLite stores user, document, and chunk metadata. FAISS stores vectors. Original uploaded files are stored separately. Runtime data and credentials are excluded from Git.

## Tests

```bash
pytest
```

## Current limitations

- This is an educational local-first implementation, not a hardened multi-tenant production service.
- Authentication protects application operations, but direct local OS access to the storage directory is outside the application's security boundary.
- Chunk sizes are measured in words rather than model tokens.
- Retrieval currently uses dense semantic similarity only; hybrid search, reranking, and systematic retrieval evaluation are future improvements.
- Scanned PDFs require OCR, which is not implemented yet.
- Ollama must be running for answer generation.
- Recovery from interrupted ingestion and automatic index reconciliation still need stronger handling.

## License

MIT