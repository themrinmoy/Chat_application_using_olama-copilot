import json
import os
from functools import lru_cache
from typing import Annotated

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk, AnyMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import START, MessagesState, StateGraph
from pydantic import BaseModel, Field


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://140.238.231.213:3010").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "180"))
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:8501").split(",")
    if origin.strip()
]

checkpointer = InMemorySaver()
SYSTEM_PROMPT = "You are a helpful assistant. Provide a clear, accurate final answer."


@lru_cache(maxsize=32)
def get_chat_graph(model_name: str):
    model = ChatOllama(
        model=model_name,
        base_url=OLLAMA_BASE_URL,
        temperature=0.7,
        timeout=OLLAMA_TIMEOUT,
        reasoning=True,
    )

    def respond(state: MessagesState) -> dict[str, list[AnyMessage]]:
        prompt = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        writer = get_stream_writer()
        response: AIMessageChunk | None = None

        for chunk in model.stream(prompt, reasoning=True):
            reasoning = chunk.additional_kwargs.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                writer({"type": "reasoning", "content": reasoning})

            answer = content_as_text(chunk.content)
            if answer:
                writer({"type": "answer", "content": answer})

            response = chunk if response is None else response + chunk

        if response is None:
            raise RuntimeError("Ollama ended the stream without returning a response.")
        return {"messages": [response]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("respond", respond)
    workflow.add_edge(START, "respond")
    return workflow.compile(checkpointer=checkpointer)

app = FastAPI(title="Localmind Chat API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    thread_id: Annotated[str, Field(min_length=1, max_length=128)]
    message: Annotated[str, Field(min_length=1, max_length=20_000)]
    model: Annotated[str | None, Field(min_length=1, max_length=256)] = None


class ChatResponse(BaseModel):
    thread_id: str
    response: str
    reasoning: str = ""
    model: str


def content_as_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item["text"]
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    return ""


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": OLLAMA_MODEL}


@app.get("/models")
async def list_models() -> dict[str, list[str]]:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise HTTPException(
            status_code=502,
            detail=f"Could not load models from Ollama at {OLLAMA_BASE_URL}: {error}",
        ) from error

    models = payload.get("models")
    if not isinstance(models, list):
        raise HTTPException(status_code=502, detail="Ollama returned an invalid model list.")
    return {
        "models": [
            item["name"]
            for item in models
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        ]
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    model_name = request.model or OLLAMA_MODEL
    try:
        result = get_chat_graph(model_name).invoke(
            {"messages": [HumanMessage(content=request.message)]},
            config={"configurable": {"thread_id": request.thread_id}},
        )
        message = result["messages"][-1]
        response = content_as_text(message.content)
        reasoning = message.additional_kwargs.get("reasoning_content", "")
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Ollama chat request failed: {error}") from error

    if not response:
        raise HTTPException(status_code=502, detail="Ollama returned an empty response.")
    return ChatResponse(
        thread_id=request.thread_id,
        response=response,
        reasoning=reasoning if isinstance(reasoning, str) else "",
        model=model_name,
    )


@app.post("/chat/stream")
def stream_chat(request: ChatRequest) -> StreamingResponse:
    model_name = request.model or OLLAMA_MODEL

    def generate_events():
        try:
            graph = get_chat_graph(model_name)
            for event in graph.stream(
                {"messages": [HumanMessage(content=request.message)]},
                config={"configurable": {"thread_id": request.thread_id}},
                stream_mode="custom",
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            yield 'data: {"type":"done"}\n\n'
        except Exception as error:
            event = {"type": "error", "message": str(error)}
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
