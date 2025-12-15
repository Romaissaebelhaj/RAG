# Document Q&A System with RAG

A document question-answering system built using Retrieval-Augmented Generation (RAG) architecture. This project leverages local language models through Ollama to create an intelligent chatbot that can answer questions based on your documents.

## Overview

This application implements a RAG pipeline that processes documents, stores them in a vector database, and enables semantic search to provide contextual answers to user queries. The system runs entirely locally using Ollama models.

## Features

- 📄 Document ingestion from local files
- 🔍 Vector-based semantic search using Chroma DB
- 💬 Interactive question-answering interface
- 🚀 Local LLM inference with Ollama
- 📊 Support for multiple document formats

## Installation

### Prerequisites

- Python 3.8+
- Ollama installed on your system

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Romaissaebelhaj/RAG.git
cd RAG
```

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Download required Ollama models:
```bash
ollama pull mistral
ollama pull mxbai-embed-large
```

## Usage

### 1. Document Ingestion

Place your documents in the `documents/` folder, then run:

```bash
python ingest.py
```

This script will:
- Load documents from the documents folder
- Split text into manageable chunks
- Generate embeddings using mxbai-embed-large
- Store vectors in Chroma database

### 2. Running the Application

Launch the Streamlit interface:

```bash
streamlit run RAG.py
```

The application will open in your browser where you can ask questions about your documents.

## Project Structure

```
RAG/
├── ingest.py              # Document processing and vector storage
├── RAG.py                 # Main application with Streamlit UI
├── requirements.txt       # Python dependencies
├── documents/            # Place your documents here
└── TP_db/               # Chroma vector database storage
```

## How It Works

1. **Document Processing**: Documents are loaded and split into chunks for optimal retrieval
2. **Embedding Generation**: Text chunks are converted to vector embeddings
3. **Vector Storage**: Embeddings are stored in Chroma database for fast similarity search
4. **Query Processing**: User questions are embedded and matched against stored vectors
5. **Answer Generation**: Relevant context is passed to Mistral LLM to generate accurate answers

## Technologies Used

- **Ollama**: Local LLM inference
- **Mistral**: Language model for answer generation
- **mxbai-embed-large**: Embedding model for semantic search
- **Chroma**: Vector database for document storage
- **LangChain**: Framework for RAG pipeline
- **Streamlit**: Web interface

## License

MIT License

## Acknowledgments

Built with open-source tools and models from the AI community.
