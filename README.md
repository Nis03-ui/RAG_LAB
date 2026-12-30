# RAG Document Intelligence

A multi-user, terminal-based Retrieval-Augmented Generation (RAG) application.

Users can create accounts, maintain isolated document collections, ingest PDF/TXT/DOCX files, and ask questions grounded in their own documents with source references.

## Status

Under active development. Python 3.11 is the target runtime.

## Planned capabilities

- User registration and login
- Per-user document collections and vector indexes
- PDF, TXT, and DOCX ingestion
- Text chunking and metadata tracking
- Local semantic embeddings
- FAISS similarity search
- SQLite metadata persistence
- LLM-backed answers with source attribution
- Tests for authentication, ingestion, retrieval, and user isolation
