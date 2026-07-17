from typing import Any

import chromadb
from chromadb.config import Settings

from core.config import CHROMA_DIR


def get_chroma_client():
    try:
        return chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(allow_reset=True))
    except Exception:
        return None


def get_collection(name: str = "idamp_memory"):
    try:
        client = get_chroma_client()
        if client is None:
            return None
        return client.get_or_create_collection(name=name)
    except Exception:
        return None


def store_document(doc_id: str, text: str, metadata: dict | None = None):
    try:
        collection = get_collection()
        if collection is None:
            return None
        collection.upsert(
            ids=[doc_id],
            documents=[text],
            metadatas=[metadata or {}],
        )
        return True
    except Exception:
        return False


def query_memory(query_text: str, n_results: int = 5):
    try:
        collection = get_collection()
        if collection is None:
            return []
        result = collection.get(include=["documents", "metadatas"])
        documents = result.get("documents", []) or []
        metadatas = result.get("metadatas", []) or []
        ids = result.get("ids", []) or []

        items = []
        for doc_id, document, metadata in zip(ids, documents, metadatas):
            if query_text.lower() in str(document).lower():
                items.append(
                    {
                        "id": doc_id,
                        "document": document,
                        "metadata": metadata,
                    }
                )

        return items[:n_results]
    except Exception:
        return []
