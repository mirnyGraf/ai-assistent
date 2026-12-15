from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import BaseChatModel
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver

from app.ai.prompts import AGENT_SYSTEM_PROMPT
from app.db.session import SessionLocal
from app.repositories.support_tickets import save_ticket
from app.schemas.ask import AgentResponse
from app.services.knowledge import get_context

memory_saver = InMemorySaver()
BILLING_ID = "demo-billing-1"


@tool
def get_subscription():
    """Возвращаем тариф,статус и инедтификатор платежного аккаунта"""
    return {
        "plan": "Pro",
        "status": "active",
        "billing_id": BILLING_ID,
    }


@tool
def get_payment_history(billing_id):
    """возвращаем платежи для billing_account_id из результата get_subscription"""
    if billing_id != BILLING_ID:
        return "Аккаунт не найден"
    return [{"date": "2026-11-15", "amount": 1490, "currency": "RUB", "status": "paid"}]


@tool
def create_support_ticket(discription: str, runtime: ToolRuntime):
    """Создать обращение в поддержкус описанием проблемы пользователя."""

    print(type(runtime))
    print(hasattr(runtime, "config"))

    thread_id = runtime.config["configurable"]["thread_id"]
    with SessionLocal.begin() as db:
        ticket_id = save_ticket(db, thread_id, discription)

    return {"ticket_id": ticket_id}


@tool
def search_base(question: str):
    """Ищет документы векторным посиком"""
    with SessionLocal() as db:
        return get_context(db, question)


def build_agent(llm: BaseChatModel):
    return create_agent(
        model=llm,
        tools=[
            search_base,
            get_subscription,
            get_payment_history,
            create_support_ticket,
        ],
        system_prompt=AGENT_SYSTEM_PROMPT,
        checkpointer=memory_saver,
        response_format=ToolStrategy(AgentResponse),
    )
