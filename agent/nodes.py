"""LangGraph node implementations for the SupportQI customer-support agent."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable

from agent.state import AgentState, QueryClassification, SourcePayload
from agent.tools import create_support_ticket, lookup_order
from rag.retriever import (
    DEFAULT_MAX_DISTANCE,
    create_chat_model,
    generate_answer_with_sources,
    retrieve_relevant_chunks,
)
from rag.vector_store import DEFAULT_PERSIST_DIRECTORY


CLASSIFICATION_PROMPT_TEMPLATE = (
    "You are a customer-support query classifier. "
    "Classify the customer query into exactly one intent and extract an order ID if present.\n\n"
    "Valid intents:\n"
    "- knowledge_query: Questions about policies, shipping, returns, products, or general FAQs.\n"
    "- order_tracking: Questions asking for the status, location, or delivery estimate of an order.\n"
    "- complaint: Reports of damaged/wrong/missing items, service issues, or dissatisfaction.\n"
    "- human_escalation: Explicit requests to speak to a human agent, supervisor, or manager.\n\n"
    "Extraction rules:\n"
    "- Set order_id to the exact order identifier mentioned in the query (e.g. 'ORD1024').\n"
    "- Set order_id to null if no order identifier is mentioned.\n\n"
    "Customer query:\n{query}"
)


def _coerce_classification(result: Any) -> QueryClassification:
    """Validate structured model output into a QueryClassification instance."""
    if isinstance(result, QueryClassification):
        return result
    if isinstance(result, dict):
        return QueryClassification.model_validate(result)
    raise TypeError(
        "Expected QueryClassification or dict from structured classifier, "
        f"got {type(result).__name__}"
    )


def classify_query_node(
    state: AgentState,
    *,
    chat_model: Any = None,
) -> AgentState:
    """Classify a customer query into an intent and optional order_id."""
    query = state.get("query", "")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must contain text")

    model = chat_model if chat_model is not None else create_chat_model()
    structured_model: Runnable = (
        model.with_structured_output(QueryClassification)
        if hasattr(model, "with_structured_output")
        else model
    )

    prompt = CLASSIFICATION_PROMPT_TEMPLATE.format(query=query.strip())
    raw_result = structured_model.invoke(prompt)
    if raw_result is None:
        raise RuntimeError("Query classification returned no structured output")

    classification = _coerce_classification(raw_result)
    return {
        "intent": classification.intent,
        "order_id": classification.order_id,
    }


def make_classify_query_node(
    chat_model: Any = None,
) -> Callable[[AgentState], AgentState]:
    """Create a LangGraph-compatible classification node with optional model injection."""

    def _node(state: AgentState) -> AgentState:
        return classify_query_node(state, chat_model=chat_model)

    return _node


def rag_node(
    state: AgentState,
    *,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    embeddings: Embeddings | None = None,
    chat_model: Runnable | None = None,
    k: int = 4,
    max_distance: float = DEFAULT_MAX_DISTANCE,
) -> AgentState:
    """Retrieve relevant knowledge-base chunks and generate a grounded answer."""
    query = state.get("query", "")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must contain text")

    cleaned_query = query.strip()
    chunks = retrieve_relevant_chunks(
        cleaned_query,
        persist_directory,
        embeddings=embeddings,
        k=k,
        max_distance=max_distance,
    )
    result = generate_answer_with_sources(
        cleaned_query,
        chunks,
        chat_model=chat_model,
    )
    sources: list[SourcePayload] = [
        {"source": ref.source, "page": ref.page} for ref in result.sources
    ]
    return {
        "answer": result.answer,
        "sources": sources,
    }


def make_rag_node(
    *,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    embeddings: Embeddings | None = None,
    chat_model: Runnable | None = None,
    k: int = 4,
    max_distance: float = DEFAULT_MAX_DISTANCE,
) -> Callable[[AgentState], AgentState]:
    """Create a LangGraph-compatible RAG node with optional dependency injection."""

    def _node(state: AgentState) -> AgentState:
        return rag_node(
            state,
            persist_directory=persist_directory,
            embeddings=embeddings,
            chat_model=chat_model,
            k=k,
            max_distance=max_distance,
        )

    return _node


def order_lookup_node(
    state: AgentState,
    *,
    orders_store: Mapping[str, Mapping[str, Any]] | None = None,
) -> AgentState:
    """Look up order details using state['order_id'] and format a status response."""
    raw_order_id = state.get("order_id")
    if not isinstance(raw_order_id, str) or not raw_order_id.strip():
        return {
            "order_details": None,
            "answer": (
                "Please provide your order ID (for example, ORD1024) "
                "so I can check your order status."
            ),
        }

    normalized_id = raw_order_id.strip().upper()
    order = lookup_order(normalized_id, orders_store=orders_store)
    if order is None:
        return {
            "order_details": None,
            "answer": (
                f"I could not find any order matching '{normalized_id}'. "
                "Please double-check your order ID."
            ),
        }

    answer = (
        f"Order {order['order_id']} ({order.get('item', 'Item')}) is currently "
        f"{order.get('status', 'Unknown')} via {order.get('carrier', 'carrier')}. "
        f"Estimated delivery: {order.get('estimated_delivery', 'TBD')}."
    )
    return {
        "order_details": order,
        "answer": answer,
    }


def make_order_lookup_node(
    *,
    orders_store: Mapping[str, Mapping[str, Any]] | None = None,
) -> Callable[[AgentState], AgentState]:
    """Create a LangGraph-compatible order-lookup node."""

    def _node(state: AgentState) -> AgentState:
        return order_lookup_node(state, orders_store=orders_store)

    return _node


def _create_ticket_response(
    state: AgentState,
    *,
    category: str,
    escalated: bool,
    answer_template: str,
    ticket_store: list[dict[str, Any]] | None = None,
) -> AgentState:
    """Shared ticket-creation flow for complaints and human escalations."""
    query = state.get("query", "")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must contain text")

    ticket = create_support_ticket(
        query,
        category=category,
        order_id=state.get("order_id"),
        ticket_store=ticket_store,
    )
    return {
        "ticket": ticket,
        "escalated": escalated,
        "answer": answer_template.format(ticket_id=ticket["ticket_id"]),
    }


def complaint_node(
    state: AgentState,
    *,
    ticket_store: list[dict[str, Any]] | None = None,
) -> AgentState:
    """Log a customer complaint ticket and return a confirmation message."""
    return _create_ticket_response(
        state,
        category="complaint",
        escalated=False,
        answer_template=(
            "I'm sorry about the issue. I have created support ticket {ticket_id} "
            "for your complaint, and our support team will follow up shortly."
        ),
        ticket_store=ticket_store,
    )


def make_complaint_node(
    *,
    ticket_store: list[dict[str, Any]] | None = None,
) -> Callable[[AgentState], AgentState]:
    """Create a LangGraph-compatible complaint node."""

    def _node(state: AgentState) -> AgentState:
        return complaint_node(state, ticket_store=ticket_store)

    return _node


def human_escalation_node(
    state: AgentState,
    *,
    ticket_store: list[dict[str, Any]] | None = None,
) -> AgentState:
    """Create a high-priority escalation ticket and mark the state as escalated."""
    return _create_ticket_response(
        state,
        category="human_escalation",
        escalated=True,
        answer_template=(
            "I have escalated your request to a human support specialist under "
            "ticket {ticket_id}. A representative will assist you shortly."
        ),
        ticket_store=ticket_store,
    )


def make_human_escalation_node(
    *,
    ticket_store: list[dict[str, Any]] | None = None,
) -> Callable[[AgentState], AgentState]:
    """Create a LangGraph-compatible human-escalation node."""

    def _node(state: AgentState) -> AgentState:
        return human_escalation_node(state, ticket_store=ticket_store)

    return _node
