# PDF RAG Chat — FastAPI + Mistral + ChromaDB

A local RAG (Retrieval-Augmented Generation) web app. Upload any PDF, index it into ChromaDB, and chat with it via Mistral.

## Project Structure

```
rag-app/
├── main.py              # FastAPI app — routes: /, /upload, /chat, /status
├── database.py          # PDF loading, chunking, embedding, ChromaDB storage
├── rag.py               # Retriever + Mistral prompt chain
├── requirements.txt
├── .env.example
├── uploads/             # Auto-created — stores uploaded PDFs
├── chroma-db/           # Auto-created — persisted vector store
└── static/
    └── index.html       # Web UI served by FastAPI
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure your API key
```bash
cp .env.example .env
# Edit .env and add your Mistral API key:
# MISTRAL_API_KEY=your_key_here
```

### 3. Run the server
```bash
uvicorn main:app --reload
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## How It Works

| Step | File | What happens |
|------|------|---|
| Upload PDF | `database.py` | `PyPDFLoader` extracts text, `RecursiveCharacterTextSplitter` cuts it into 1000-char chunks (200 overlap), `HuggingFaceEmbeddings` embeds each chunk, stored in ChromaDB |
| Ask a question | `rag.py` | MMR retriever fetches top-4 relevant chunks, Mistral answers using only that context |
| Web UI | `static/index.html` | Talks to the FastAPI backend via `/upload` and `/chat` endpoints |

## API Endpoints

| Method | Path | Description |
|--------|------|---|
| `GET` | `/` | Serves the web UI |
| `POST` | `/upload` | Upload a PDF and index it |
| `GET` | `/status` | Check if a document is indexed |
| `POST` | `/chat` | Ask a question (`{"question": "..."}`) |

## Notes

- Uploading a new PDF **replaces** the existing index.
- The ChromaDB index is persisted to `chroma-db/` — it survives server restarts.
- The HuggingFace embedding model (`all-MiniLM-L6-v2`) downloads ~90MB on first run.
