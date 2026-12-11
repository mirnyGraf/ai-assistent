from enum import StrEnum

from google import genai

from app.config import settings


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def text_to_embed(text: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    with genai.Client(api_key=settings.chat_model_api_key) as client:
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=text,
            config={
                "task_type": task_type,
                "output_dimensionality": settings.embedding_dimensions,
            },
        )
        if response.embeddings is None:
            raise ValueError("Embeddings not received")

        result: list[list[float]] = []

        for embedding in response.embeddings:
            if embedding.values is None:
                raise ValueError("Embedding values not received")

            result.append(embedding.values)

        return result
