from __future__ import annotations

from typing import Any, Callable

from .chunking import _dot, compute_similarity
from .embeddings import _mock_embed
from .models import Document


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

        try:
            import chromadb  # noqa: F401

            # Initialize chromadb client + collection
            self._client = chromadb.Client()
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            self._use_chroma = True
        except Exception:
            self._use_chroma = False
            self._collection = None

    def _make_record(self, doc: Document) -> dict[str, Any]:
        """Build a normalized stored record for one document."""
        embedding = self._embedding_fn(doc.content)
        
        record = {
            "id": str(self._next_index),
            "doc_id": doc.id,
            "content": doc.content,
            "embedding": embedding,
            "metadata": doc.metadata.copy() if doc.metadata else {}
        }
        self._next_index += 1
        
        return record

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        """Run in-memory similarity search over provided records."""
        if not records:
            return []
        
        # Embed query
        query_embedding = self._embedding_fn(query)
        
        # Compute similarity with all records
        scored_records = []
        for record in records:
            similarity = compute_similarity(query_embedding, record["embedding"])
            scored_records.append((similarity, record))
        
        # Sort by similarity descending, take top_k
        scored_records.sort(key=lambda x: x[0], reverse=True)
        return [record for _, record in scored_records[:top_k]]

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.

        For ChromaDB: use collection.add(ids=[...], documents=[...], embeddings=[...])
        For in-memory: append dicts to self._store
        """
        for doc in docs:
            record = self._make_record(doc)
            self._store.append(record)
            
            # Also add to ChromaDB if available
            if self._use_chroma and self._collection:
                try:
                    self._collection.add(
                        ids=[record["id"]],
                        documents=[record["content"]],
                        embeddings=[record["embedding"]],
                        metadatas=[record["metadata"]]
                    )
                except Exception:
                    # Silently fall back to in-memory if ChromaDB fails
                    pass

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.

        For in-memory: compute dot product of query embedding vs all stored embeddings.
        """
        if self._use_chroma and self._collection:
            try:
                results = self._collection.query(
                    query_embeddings=[self._embedding_fn(query)],
                    n_results=top_k
                )
                # Convert ChromaDB results to our format
                output = []
                if results and results["ids"] and results["ids"][0]:
                    for i, doc_id in enumerate(results["ids"][0]):
                        output.append({
                            "id": doc_id,
                            "content": results["documents"][0][i] if results["documents"] else "",
                            "metadata": results["metadatas"][0][i] if results["metadatas"] else {}
                        })
                return output
            except Exception:
                # Fall back to in-memory search
                pass
        
        # In-memory search
        return self._search_records(query, self._store, top_k)

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        # Always return in-memory store size (source of truth)
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        if metadata_filter is None:
            metadata_filter = {}
        
        # Filter records by metadata
        filtered_records = []
        for record in self._store:
            match = True
            for key, value in metadata_filter.items():
                if record["metadata"].get(key) != value:
                    match = False
                    break
            if match:
                filtered_records.append(record)
        
        # Search among filtered records
        return self._search_records(query, filtered_records, top_k)

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        original_count = len(self._store)
        
        # Remove from in-memory store
        self._store = [r for r in self._store if r["doc_id"] != doc_id]
        
        removed_count = original_count - len(self._store)
        
        # Also remove from ChromaDB if available
        if self._use_chroma and self._collection:
            try:
                # Get IDs to delete
                ids_to_delete = [r["id"] for r in self._store if r["doc_id"] == doc_id]
                if ids_to_delete:
                    self._collection.delete(ids=ids_to_delete)
            except Exception:
                pass
        
        return removed_count > 0