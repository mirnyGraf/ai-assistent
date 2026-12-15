from typing import Annotated

from fastapi import APIRouter, Depends
from langchain.chat_models import BaseChatModel
from langchain.messages import HumanMessage
from sqlalchemy.orm import Session

from app.ai.agent import build_agent
from app.ai.llm import get_llm
from app.db.session import get_db
from app.schemas.ask import Agent_request, ChatRequest, ChatResponse
from app.services.chat import answer

router = APIRouter()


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


@router.post("/agent")
def ask_agent(
    payload: Agent_request,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
):
    agent = build_agent(llm)
    result = agent.invoke(
        {"messages": [HumanMessage(content=payload.question)]},
        config={"configurable": {"thread_id": payload.thread_id}},
    )
    for message in result["messages"]:
        message.pretty_print()
    return result["structured_response"]
