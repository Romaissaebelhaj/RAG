import os
import pdfplumber
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document

pdf_file = "./documents"

def read_pdf(file_path):
    """Extract text from a PDF file."""
    print(f"Reading PDF: {file_path}")
    try:
        with pdfplumber.open(file_path) as pdf:
            text = ""
            total_pages = len(pdf.pages)
            print(f"Processing {total_pages} pages...")
            for i, page in enumerate(pdf.pages, 1):
                if i % 10 == 0:
                    print(f"  Processed {i}/{total_pages} pages...")
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            print(f"Completed reading {file_path}")
        return text
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return ""

def load_documents_from_directory(directory_path):
    """Load PDF documents from a specified directory."""
    files = [os.path.join(directory_path, file) for file in os.listdir(directory_path) if file.endswith(".pdf")]
    print(f"Found {len(files)} PDF file(s) in {directory_path}")
    documents = []
    for file in files:
        text = read_pdf(file)
        if text.strip():
            documents.append(Document(page_content=text))
        else:
            print(f"Warning: No text extracted from {file}")
    return documents

def load_all_documents():
    """Load all documents from the directory."""
    pdf_documents = load_documents_from_directory(pdf_file)
    return pdf_documents

# Use this function to process all documents
all_documents = load_all_documents()
texts = [doc.page_content for doc in all_documents]

def ingest_into_vector_store(combined_texts):
    """Ingest processed text into the Chroma vector store."""
    print("\nStarting text splitting...")
    # Process combined documents
    text_splitter = CharacterTextSplitter.from_tiktoken_encoder(chunk_size=2000, chunk_overlap=200, separator=".")
    doc_splits = text_splitter.split_documents([Document(page_content=text) for text in combined_texts])
    print(f"Split into {len(doc_splits)} chunks")
    
    print("\nInitializing vector store...")
    # Initialize the Chroma vector store with a specific collection name
    db = Chroma(persist_directory="./TP_db", embedding_function=OllamaEmbeddings(model="mxbai-embed-large:latest"), collection_name="rag-chroma")

    print("Adding documents to vector store...")
    # Add documents to Chroma (auto-persisted in newer versions)
    db.add_documents(doc_splits)

    print("\n✓ Data has been ingested into vector database.")

def initialize_vector_store():
    """Initialize the Chroma vector store for retrieval."""
    db = Chroma(persist_directory="./TP_db", embedding_function=OllamaEmbeddings(model="mxbai-embed-large:latest"), collection_name="rag-chroma")
    return db

def main():
    all_documents = load_all_documents()
    if all_documents:
        combined_texts = [doc.page_content for doc in all_documents]
        ingest_into_vector_store(combined_texts)
    else:
        print("No data to process.")

if __name__ == "__main__":
    main()
