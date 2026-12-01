# SEBI Policy RAG

---
Off Campus Verification Code: HQRZJB
---
A Retrieval-Augmented Generation (RAG) application that enables semantic search and question answering over SEBI  regulations and policy documents using local embeddings and vector search.

## Features

1) PDF document ingestion
2) Document chunking
3) Local embeddings using Ollama (`nomic-embed-text`,1024 dimensions)
4) ChromaDB vector store for efficient retrieval
5) LLM-powered question answering with Groq Llama 3.3

## Tech Stack
- Python
- LangChain
- ChromaDB
- Ollama 
- Groq

## Project Structure

```
SEBI-RAG/
│
├── docs/                  # Source PDF documents
├── db/
│   └── chroma_db/         # Persisted Chroma vector database
│
├── ingestion_pipeline.py  # PDF ingestion & vectorization
├── retrieval.py           # Document retrieval
├── requirements.txt
├── .env
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/53rao/SEBI-Policy-RAG.git
cd SEBI-RAG
```

### 2. Create a virtual environment

```bash
python -m venv venv
```
and activate it 

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Ollama Setup

Ollama is needed for retrieval pipeline but instead of OllamaEmbeddings ,OpenAIEmbeddings or GeminiEmbeddings 


## Environment Variables

Create a `.env` file and paste the contents of example.env and place the api key

```env
GROQ_API_KEY=your_groq_api_key
```

## Building the Vector Database

Place SEBI PDF documents inside the `docs/` directory.

Run:

```bash
python3 ingestion_pipeline.py
```

This will:

- Load PDFs
- Split them into chunks
- Generate embeddings
- Store vectors in ChromaDB

## Running Retrieval

```bash
python retrieval.py
```

Example query:

```
What does the balance sheet provide?
```

## Architecture

```
SEBI PDFs
     │
     ▼
PDF Loader
     │
     ▼
Text Splitter
     │
     ▼
Ollama Embeddings
(nomic-embed-text)
     │
     ▼
ChromaDB
     │
     ▼
Retriever
     │
     ▼
Groq LLM
     │
     ▼
Generated Answer
```

## Future Improvements

- FastAPI backend
- Next.js web interface
- Citation-aware responses
- Metadata filtering
- Multi-document support
- Conversation memory
- Source highlighting 

## Status

🚧 This project is currently under active development.
