from enum import StrEnum
from functools import cache

from google import genai
from langchain.embeddings import init_embeddings
from langfuse import observe

from app.config import settings


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


@cache
def get_embeddings():
    return init_embeddings(
        settings.embedding_model,
        api_key=settings.chat_model_api_key,
        dimensions=settings.embedding_dimensions,
    )


@observe()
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
