"""Chunk and index extracted document text in Qdrant."""

import os
import re
import uuid

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "meddocs_chunks")
EMBEDDING_MODEL = os.getenv(
    "RAG_EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180
PAGE_MARKER = re.compile(r"(?m)^--- Page (\d+) ---\s*$")

_client = None
_qdrant_models = None


def _get_client():
    global _client, _qdrant_models
    if _qdrant_models is None:
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as error:
            raise RuntimeError(
                "Install the RAG dependencies with: pip install -r requirements-rag.txt"
            ) from error
        _qdrant_models = models
    if _client is None:
        url = os.getenv("QDRANT_URL")
        if not url:
            raise RuntimeError("QDRANT_URL is not configured")
        _client = QdrantClient(
            url=url,
            api_key=os.getenv("QDRANT_API_KEY") or None,
            timeout=30,
        )
    return _client, _qdrant_models


def _page_texts(text: str) -> list[tuple[int, str]]:
    markers = list(PAGE_MARKER.finditer(text))
    if not markers:
        return [(1, text.strip())] if text.strip() else []

    pages = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        page_text = text[marker.end():end].strip()
        if page_text:
            pages.append((int(marker.group(1)), page_text))
    return pages


def _chunks_for_page(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + CHUNK_SIZE // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


def _ensure_collection(client, qdrant_models) -> None:
    if client.collection_exists(COLLECTION_NAME):
        return
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=qdrant_models.VectorParams(
            size=client.get_embedding_size(EMBEDDING_MODEL),
            distance=qdrant_models.Distance.COSINE,
        ),
    )


def index_document(
    *,
    document_id: str,
    user_id: str,
    filename: str,
    document_type: str | None,
    extracted_text: str,
) -> int:
    """Replace a document's vectors and return the number of indexed chunks."""
    client, qdrant_models = _get_client()
    _ensure_collection(client, qdrant_models)

    points = []
    for page_number, page_text in _page_texts(extracted_text):
        for chunk_number, chunk in enumerate(_chunks_for_page(page_text)):
            point_id = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"meddocs:{document_id}:{page_number}:{chunk_number}:{chunk}",
            ))
            points.append((point_id, page_number, chunk_number, chunk))

    selector = qdrant_models.FilterSelector(
        filter=qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="document_id",
                    match=qdrant_models.MatchValue(value=document_id),
                ),
                qdrant_models.FieldCondition(
                    key="user_id",
                    match=qdrant_models.MatchValue(value=user_id),
                ),
            ]
        )
    )
    client.delete(collection_name=COLLECTION_NAME, points_selector=selector)

    if points:
        client.upload_collection(
            collection_name=COLLECTION_NAME,
            vectors=[
                qdrant_models.Document(text=chunk, model=EMBEDDING_MODEL)
                for _, _, _, chunk in points
            ],
            payload=[
                {
                    "document_id": document_id,
                    "user_id": user_id,
                    "filename": filename,
                    "document_type": document_type,
                    "page_number": page_number,
                    "chunk_number": chunk_number,
                    "text": chunk,
                }
                for _, page_number, chunk_number, chunk in points
            ],
            ids=[point_id for point_id, _, _, _ in points],
            batch_size=64,
        )

    return len(points)


def delete_document_vectors(*, document_id: str, user_id: str) -> None:
    """Remove all indexed chunks for one user's document."""
    client, qdrant_models = _get_client()
    if not client.collection_exists(COLLECTION_NAME):
        return
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=qdrant_models.FilterSelector(
            filter=qdrant_models.Filter(
                must=[
                    qdrant_models.FieldCondition(
                        key="document_id",
                        match=qdrant_models.MatchValue(value=document_id),
                    ),
                    qdrant_models.FieldCondition(
                        key="user_id",
                        match=qdrant_models.MatchValue(value=user_id),
                    ),
                ]
            )
        ),
    )




def search_document_chunks(
    *,
    question: str,
    user_id: str,
    limit: int = 5,
) -> list[dict]:
    """Find relevant document chunks belonging to one user."""
    client, qdrant_models = _get_client()

    if not client.collection_exists(COLLECTION_NAME):
        return []

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=qdrant_models.Document(
            text=question,
            model=EMBEDDING_MODEL,
        ),
        query_filter=qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="user_id",
                    match=qdrant_models.MatchValue(value=user_id),
                )
            ]
        ),
        limit=limit,
        with_payload=True,
    )

    chunks = []

    for point in results.points:
        payload = point.payload or {}

        chunks.append({
            "text": payload.get("text", ""),
            "filename": payload.get("filename", "Nepoznat dokument"),
            "document_id": payload.get("document_id"),
            "page_number": payload.get("page_number"),
            "score": point.score,
        })

    return chunks
