from sqlalchemy.orm import Session

from app.ai.embedding import EmbeddingTaskType, text_to_embed
from app.repositories.chunks import search_chunks


def search(db: Session, question: str, top_k: int = 3):
    vector = text_to_embed([question], task_type=EmbeddingTaskType.RETRIEVAL_QUERY)[-1]
    return search_chunks(db, vector, top_k)


def get_context(db: Session, question: str):
    chunks = search(db, question)
    print(chunks)
    return [{"id": id, "content": content} for id, content, _ in chunks]
