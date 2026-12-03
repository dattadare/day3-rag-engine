import os
import numpy as np
from fastapi import FastAPI
from openai import AsyncOpenAI
from pydantic import BaseModel

app = FastAPI(title="Day 3 RAG Engine")

client = AsyncOpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
    api_key="ollama",
)

VECTOR_STORE: list[dict] = []


class IngestRequest(BaseModel):
    texts: list[str]


class AskRequest(BaseModel):
    question: str
    top_k: int = 2


class RAGResponse(BaseModel):
    answer: str
    is_answerable: bool
    cited_source: str


async def get_embedding(text: str) -> list[float]:
    response = await client.embeddings.create(
        model="nomic-embed-text",
        input=text,
    )
    return response.data[0].embedding


def cosine_similarity(a: list[float], b: list[float]) -> float:
    vec_a = np.array(a)
    vec_b = np.array(b)
    return float(np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)))


@app.post("/ingest")
async def ingest_documents(request: IngestRequest):
    for text in request.texts:
        vector = await get_embedding(text)
        VECTOR_STORE.append({"text": text, "embedding": vector})
    return {"saved_count": len(request.texts), "total_in_store": len(VECTOR_STORE)}


@app.post("/ask", response_model=RAGResponse)
async def ask_question(request: AskRequest):
    if not VECTOR_STORE:
        return RAGResponse(
            answer="The knowledge base is empty. Please ingest documents first.",
            is_answerable=False,
            cited_source="None",
        )

    query_embedding = await get_embedding(request.question)

    scored_docs = []
    for item in VECTOR_STORE:
        score = cosine_similarity(query_embedding, item["embedding"])
        scored_docs.append((score, item["text"]))

    scored_docs.sort(key=lambda x: x[0], reverse=True)
    top_texts = [text for _, text in scored_docs[: request.top_k]]
    context_text = "\n".join(top_texts)

    completion = await client.beta.chat.completions.parse(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict enterprise assistant. Answer ONLY using the Context below. "
                    "If the answer is not in the Context, set is_answerable=False and state that you don't know. "
                    f"\n\nContext:\n{context_text}"
                ),
            },
            {"role": "user", "content": request.question},
        ],
        response_format=RAGResponse,
    )
    return completion.choices[0].message.parsed
