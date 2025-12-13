import streamlit as st
import os 
import PyPDF2


from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from ingest import initialize_vector_store


# function to read the pdf file
def read_pdf(file):
    pdfReader = PyPDF2.PdfReader(file)
    all_page_text = ""
    for page in pdfReader.pages:
        all_page_text += page.extract_text() + "\n"
    return all_page_text


def retrieve_from_db(question):
    # get the model with lower memory settings
    model = ChatOllama(
        model="mistral",
        num_ctx=2048,  # Reduced context window
        num_gpu=0  # Use CPU to avoid GPU memory issues
    )
    # initialize the vector store
    db = initialize_vector_store()

    retriever = db.similarity_search(question, k=2)
    after_rag_template = """Answer the question based only on the following context:
    {context}
    Question: {question}
    if there is no answer, please answer with "I m sorry, the context is not enough to answer the question."
    """

    after_rag_prompt = ChatPromptTemplate.from_template(after_rag_template)

    after_rag_chain = (
        {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
        | after_rag_prompt
        | model
        | StrOutputParser()
    )

    return after_rag_chain.invoke({"context": retriever, "question": question})


def retriever(doc, question):
    model_local = ChatOllama(
        model="mistral",
        num_ctx=2048,  # Reduced context window
        num_gpu=0  # Use CPU to avoid GPU memory issues
    )
    doc = Document(page_content=doc)
    doc = [doc]
    text_splitter = CharacterTextSplitter.from_tiktoken_encoder(chunk_size=800, chunk_overlap=0)
    doc_splits = text_splitter.split_documents(doc)

    vectorstore = Chroma.from_documents(
        documents=doc_splits,
        collection_name="rag-chroma",
        embedding=OllamaEmbeddings(model="mxbai-embed-large:latest"),
    )
    retriever = vectorstore.as_retriever(k=2)
    after_rag_template = """Answer the question based only on the following context:
    {context}
    Question: {question}
    if there is no answer, please answer with "I m sorry, the context is not enough to answer the question."
    """
    after_rag_prompt = ChatPromptTemplate.from_template(after_rag_template)
    after_rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | after_rag_prompt
        | model_local
        | StrOutputParser()
    )

    return after_rag_chain.invoke(question)









st.title("RAG Chatbot")
st.write("This is a RAG chatbot that can answer questions based on a given context.")

# Initialize session state for tracking errors
if 'ollama_available' not in st.session_state:
    st.session_state.ollama_available = True

file = st.file_uploader("Upload a PDF file", type=["pdf"])

if file:
    doc = read_pdf(file)
    question = st.text_input("Ask a question about the uploaded PDF", key="question_with_file")
    if st.button("Ask", key="ask_with_file"):
        if question:
            try:
                with st.spinner("Generating answer..."):
                    answer = retriever(doc, question)
                st.success("Answer:")
                st.write(answer)
            except Exception as e:
                st.error(f"Error: {str(e)}")
                if "CUDA" in str(e) or "allocate" in str(e):
                    st.warning("⚠️ GPU memory error. Make sure Ollama is running and the model is loaded. You can try restarting Ollama or using CPU mode.")
        else:
            st.warning("Please enter a question.")
else:
    question = st.text_input("Ask a question about the ingested documents", key="question_no_file")
    if st.button("Ask", key="ask_no_file"):
        if question:
            try:
                with st.spinner("Searching and generating answer..."):
                    answer = retrieve_from_db(question)
                st.success("Answer:")
                st.write(answer)
            except Exception as e:
                st.error(f"Error: {str(e)}")
                if "CUDA" in str(e) or "allocate" in str(e):
                    st.warning("⚠️ GPU memory error. Make sure Ollama is running and the model is loaded. You can try restarting Ollama or using CPU mode.")
                elif "No such collection" in str(e):
                    st.warning("⚠️ Vector database not found. Please run `python ingest.py` first to process documents.")
        else:
            st.warning("Please enter a question.")



