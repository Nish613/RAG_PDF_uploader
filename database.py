import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = "chroma-db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_embedding_model = None
_vectorstore = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embedding_model


def create_database(pdf_path: str) -> dict:
    """
    Load a PDF, split into chunks, embed, and persist to Chroma.
    Returns a dict with chunk count.
    """
    global _vectorstore

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    embedding_model = get_embedding_model()

    # Wipe and recreate the vectorstore for the new document
    if os.path.exists(CHROMA_DIR):
        import shutil
        shutil.rmtree(CHROMA_DIR)

    _vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_DIR
    )

    return {"chunks": len(chunks)}


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None and os.path.exists(CHROMA_DIR):
        embedding_model = get_embedding_model()
        _vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embedding_model
        )
    return _vectorstore


def get_retriever_status() -> dict:
    vs = get_vectorstore()
    if vs is None:
        return {"ready": False, "chunks": 0}
    try:
        count = vs._collection.count()
        return {"ready": count > 0, "chunks": count}
    except Exception:
        return {"ready": False, "chunks": 0}


def get_retriever():
    vs = get_vectorstore()
    if vs is None:
        return None
    return vs.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )
