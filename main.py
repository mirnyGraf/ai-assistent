import os
import sys
from enum import StrEnum
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pgvector import Vector
from pgvector.psycopg import register_vector

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSION = 768

DATABASE_URL = os.environ["DATABASE_URL"]


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def text_to_embed(text: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config=types.EmbedContentConfig(
                task_type=task_type, output_dimensionality=DIMENSION
            ),
        )
        if response.embeddings is None:
            raise ValueError("Embeddings not received")

        result: list[list[float]] = []

        for embedding in response.embeddings:
            if embedding.values is None:
                raise ValueError("Embedding values not received")

            result.append(embedding.values)

        return result


def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*")
    doc_text = [path.read_text() for path in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL ,
                    embedding vector({DIMENSION}) NOT NULL
                )
            """)  # type: ignore
        register_vector(conn)

        vectors = text_to_embed(
            text=doc_text, task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT
        )

        for text, vector in zip(doc_text, vectors, strict=True):
            conn.execute(
                """
                INSERT INTO chunks (content, embedding)
                VALUES (%s,%s)
            """,
                (text, Vector(vector)),
            )


def search(question: str, top_k: int = 3):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        question_vector = Vector(
            text_to_embed([question], task_type=EmbeddingTaskType.RETRIEVAL_QUERY)[0]
        )

        return conn.execute(
            """
            SELECT id,content,embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
            """,
            (question_vector, top_k),
        ).fetchall()


def main():
    if "index" in sys.argv:
        index_documents()
        print("Документы проиндексированы")
        return

    while True:
        question = input("Введите запрос:")

        for id, content, distance in search(question):
            print(f"ID: {id} | Distance: {distance:.4f}")
            print(content)
            print("----------------------------")


if __name__ == "__main__":
    main()
