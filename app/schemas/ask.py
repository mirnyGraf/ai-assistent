from pydantic import BaseModel, Field

from app.ai.workflow import Category


class ChatRequest(BaseModel):
    question: str


class Agent_request(BaseModel):
    question: str
    thread_id: int


class ChatResponse(BaseModel):
    answer: str
    source_ids: list[int] = Field(description="ID  использованных Документов")
    needs_human_support: bool = Field(description="Требуется ли помощь поддержки")


class AgentResponse(BaseModel):
    answer: str
    ticket_id: int | None


class WorkflowResponse(BaseModel):
    answer: str
    category: Category
