
import os
import hashlib
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.embeddings import JinaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
CHROMA_DIR = BASE_DIR / "vector_db"
ACTIVE_COLLECTION_FILE = CHROMA_DIR / "active_collection.txt"

LEGACY_COLLECTION_NAME = "video_transcript"

load_dotenv(ENV_PATH)

jina_api_key = os.getenv("JINA_API_KEY")

if not jina_api_key:
    raise ValueError(
        f"JINA_API_KEY not found in {ENV_PATH}"
    )

embeddings = JinaEmbeddings(
    jina_api_key=jina_api_key,
    model_name="jina-embeddings-v3"
)


def get_embedding():
    return embeddings


def get_transcript_id(transcript: str) -> str:
    return hashlib.sha256(
        transcript.encode("utf-8")
    ).hexdigest()


def get_collection_name(transcript: str) -> str:
    transcript_id = get_transcript_id(transcript)
    return f"video_{transcript_id[:32]}"


def get_vectorstore(transcript: str) -> Chroma:
    if not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(transcript)

    transcript_id = get_transcript_id(transcript)
    collection_name = get_collection_name(transcript)

    docs = [
        Document(
            page_content=chunk,
            metadata={
                "chunk_index": i,
                "transcript_id": transcript_id
            }
        )
        for i, chunk in enumerate(chunks)
    ]

    ids = [
        f"{transcript_id}_{i}"
        for i in range(len(chunks))
    ]

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    existing_ids = set(
        vector_store.get(
            ids=ids,
            include=[]
        )["ids"]
    )

    new_docs = [
        doc
        for doc, doc_id in zip(docs, ids)
        if doc_id not in existing_ids
    ]

    new_ids = [
        doc_id
        for doc_id in ids
        if doc_id not in existing_ids
    ]

    if new_docs:
        vector_store.add_documents(
            documents=new_docs,
            ids=new_ids
        )

        print(f"Indexed {len(new_docs)} new transcript chunks.")

    else:
        print("Transcript already indexed. Reusing vector store.")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    ACTIVE_COLLECTION_FILE.write_text(
        collection_name,
        encoding="utf-8"
    )

    return vector_store


def load_vectorstore_from_db(
    transcript: str = None
) -> Chroma:

    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            f"Vector database not found at {CHROMA_DIR}"
        )

    if transcript is not None:
        if not transcript.strip():
            raise ValueError("Transcript cannot be empty.")

        collection_name = get_collection_name(transcript)

    elif ACTIVE_COLLECTION_FILE.exists():
        collection_name = (
            ACTIVE_COLLECTION_FILE.read_text(
                encoding="utf-8"
            ).strip()
        )

        if not collection_name:
            collection_name = LEGACY_COLLECTION_NAME

    else:
        collection_name = LEGACY_COLLECTION_NAME

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    if not vector_store.get(limit=1, include=[])["ids"]:
        raise FileNotFoundError(
            f"No indexed documents found in collection: "
            f"{collection_name}"
        )

    return vector_store


def get_retriever(
    vector_store: Chroma,
    k: int = 4,
    search_type: str = "mmr",
    fetch_k: int = 12,
    lambda_mult: float = 0.7
):
    if k < 1:
        raise ValueError("k must be at least 1.")

    if search_type not in ("mmr", "similarity"):
        raise ValueError(
            "search_type must be 'mmr' or 'similarity'."
        )

    if search_type == "similarity":
        return vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )

    if fetch_k < k:
        raise ValueError("fetch_k must be greater than or equal to k.")

    if not 0 <= lambda_mult <= 1:
        raise ValueError("lambda_mult must be between 0 and 1.")

    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": fetch_k,
            "lambda_mult": lambda_mult
        }
    )
