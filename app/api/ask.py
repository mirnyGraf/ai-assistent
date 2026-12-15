from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain.chat_models import BaseChatModel
from langchain.messages import HumanMessage
from langfuse.langchain import CallbackHandler
from sqlalchemy.orm import Session

from app.ai.agent import build_agent
from app.ai.llm import get_llm
from app.ai.workflow import build_workflow
from app.db.session import get_db
from app.schemas.ask import Agent_request, ChatRequest, ChatResponse, WorkflowResponse
from app.services.chat import answer, answer_stream

router = APIRouter()

langfuse_handler = CallbackHandler()


@router.post("/ask")
def ask(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)],
) -> ChatResponse:
    response = answer(db, payload.question, llm)
    if response.needs_human_support:
        print("Зовем поддержку!")
    return response


@router.post("/ask/stream", response_class=EventSourceResponse)
def ask_stream(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)],
):
    for text in answer_stream(db, payload.question, llm):
        yield ServerSentEvent(raw_data=text)
    yield ServerSentEvent(event="done", data="done")


@router.post("/agent")
def ask_agent(
    payload: Agent_request,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
):
    agent = build_agent(llm)
    result = agent.invoke(
        {"messages": [HumanMessage(content=payload.question)]},
        config={
            "configurable": {"thread_id": payload.thread_id},
            "callbacks": [langfuse_handler],
        },
    )
    for message in result["messages"]:
        message.pretty_print()
    return result["structured_response"]


@router.post("/workflow")
def ask_agent_graph(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)],
):
    workflow = build_workflow(db, llm)
    print(workflow.get_graph().draw_mermaid())
    result = workflow.invoke({"question": payload.question})
    return WorkflowResponse(answer=result["answer"], category=result["category"])
