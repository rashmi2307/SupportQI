"""LangGraph node implementations for the SupportQI customer-support agent."""

from collections.abc import Callable, Mapping
from pathlib import Path
import re
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable

from agent.state import AgentState, QueryClassification, SourcePayload
from agent.tools import create_support_ticket, lookup_order
from database.operations import validate_order_id
from rag.retriever import (
    DEFAULT_MAX_DISTANCE,
    create_chat_model,
    generate_answer_with_sources,
    retrieve_relevant_chunks,
)
from rag.vector_store import DEFAULT_PERSIST_DIRECTORY


CLASSIFICATION_PROMPT_TEMPLATE = (
    "You are a customer-support query classifier. "
    "Classify the customer query into exactly one intent, extract an order ID if present, "
    "and detect whether the customer is asking for a consequential action.\n\n"
    "Valid intents:\n"
    "- knowledge_query: Questions about policies, shipping, returns, products, or general FAQs.\n"
    "- order_tracking: Questions asking for the status, location, or delivery estimate of an order.\n"
    "- complaint: Reports of damaged/wrong/missing items, delayed orders, service issues, or dissatisfaction.\n"
    "- human_escalation: Explicit requests to speak to a human agent, supervisor, or manager.\n\n"
    "Extraction rules:\n"
    "- Set order_id to the exact order identifier mentioned in the query (e.g. 'ORD1024'), or null.\n"
    "- Set requested_action to 'cancel_order' for cancellation requests, 'refund' for refund requests, or 'none' otherwise.\n\n"
    "Customer query:\n{query}"
)

_ORDER_COMPLAINT_KEYWORDS = ("order", "delivery", "delayed", "shipment", "shipping")
_GENERIC_COMPLAINT_WORDS = {
    "i",
    "want",
    "to",
    "raise",
    "file",
    "make",
    "log",
    "submit",
    "a",
    "an",
    "have",
    "complaint",
    "issue",
    "problem",
    "about",
    "my",
}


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
    """Classify a customer query into an intent, order_id, and requested_action."""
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
    resolved_order_id = (
        classification.order_id
        if classification.order_id is not None
        else state.get("order_id")
    )
    return {
        "intent": classification.intent,
        "order_id": resolved_order_id,
        "requested_action": classification.requested_action,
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
    db_path: str | Path | None = None,
    orders_store: Mapping[str, Mapping[str, Any]] | None = None,
) -> AgentState:
    """Validate order_id and customer ownership, then look up order status."""
    raw_order_id = state.get("order_id")
    if not isinstance(raw_order_id, str) or not raw_order_id.strip():
        return {
            "order_details": None,
            "missing_info": ["order_id"],
            "answer": (
                "Please provide your order ID (for example, ORD1024) "
                "so I can check your order status."
            ),
        }

    try:
        normalized_id = validate_order_id(raw_order_id)
    except ValueError:
        return {
            "order_details": None,
            "missing_info": ["order_id"],
            "answer": (
                "That does not look like a valid order ID. "
                "Please provide an order ID in a format like ORD1024."
            ),
        }

    customer_id = state.get("customer_id")
    if orders_store is None and (
        not isinstance(customer_id, str) or not customer_id.strip()
    ):
        return {
            "order_details": None,
            "missing_info": ["customer_id"],
            "answer": (
                "Please verify your customer ID before I can look up "
                "your order details."
            ),
        }

    order = lookup_order(
        normalized_id,
        customer_id=customer_id,
        db_path=db_path,
        orders_store=orders_store,
    )
    if order is None:
        return {
            "order_details": None,
            "missing_info": [],
            "answer": (
                f"I could not find an accessible order matching '{normalized_id}' "
                "for your account."
            ),
        }

    product_name = order.get("product") or order.get("item") or "Item"
    answer = (
        f"Order {order['order_id']} ({product_name}) is currently "
        f"{order.get('status', 'Unknown')}."
    )
    if order.get("carrier"):
        answer += (
            f" Carrier: {order['carrier']}. "
            f"Estimated delivery: {order.get('estimated_delivery', 'TBD')}."
        )

    return {
        "order_details": order,
        "missing_info": [],
        "answer": answer,
    }


def make_order_lookup_node(
    *,
    db_path: str | Path | None = None,
    orders_store: Mapping[str, Mapping[str, Any]] | None = None,
) -> Callable[[AgentState], AgentState]:
    """Create a LangGraph-compatible order-lookup node."""

    def _node(state: AgentState) -> AgentState:
        return order_lookup_node(
            state,
            db_path=db_path,
            orders_store=orders_store,
        )

    return _node


def _find_missing_complaint_info(query: str, order_id: Any) -> list[str]:
    """Determine if a complaint needs an order ID or clearer issue details first."""
    if isinstance(order_id, str) and order_id.strip():
        return []

    tokens = re.findall(r"[a-z0-9]+", query.lower())
    if any(keyword in tokens for keyword in _ORDER_COMPLAINT_KEYWORDS):
        return ["order_id"]

    substantive_words = [
        token for token in tokens if token not in _GENERIC_COMPLAINT_WORDS
    ]
    if not substantive_words:
        return ["issue_details"]
    return []


def _check_consequential_action_gate(state: AgentState) -> AgentState | None:
    """Require explicit confirmation for cancellation or refund requests."""
    requested_action = state.get("requested_action", "none")
    if requested_action not in ("cancel_order", "refund"):
        return None
    if state.get("confirmed") is True:
        return None

    if requested_action == "refund":
        prompt = (
            "Automated refunds are not executed in this MVP. "
            "Please confirm if you would like me to create a support ticket "
            "for our team to review your refund request."
        )
    else:
        prompt = (
            "Order cancellations require your confirmation before proceeding. "
            "Please confirm if you would like me to log a cancellation request."
        )

    return {
        "ticket": None,
        "escalated": False,
        "needs_confirmation": True,
        "missing_info": [],
        "answer": prompt,
    }


def _create_ticket_response(
    state: AgentState,
    *,
    category: str,
    escalated: bool,
    answer_template: str,
    db_path: str | Path | None = None,
    ticket_store: list[dict[str, Any]] | None = None,
) -> AgentState:
    """Shared controlled ticket-creation flow for complaints and escalations."""
    query = state.get("query", "")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must contain text")

    confirmation_block = _check_consequential_action_gate(state)
    if confirmation_block is not None:
        return confirmation_block

    raw_order_id = state.get("order_id")
    normalized_order_id: str | None = None
    if isinstance(raw_order_id, str) and raw_order_id.strip():
        try:
            normalized_order_id = validate_order_id(raw_order_id)
        except ValueError:
            return {
                "ticket": None,
                "escalated": False,
                "needs_confirmation": False,
                "missing_info": ["order_id"],
                "answer": (
                    "That does not look like a valid order ID. "
                    "Please provide an order ID in a format like ORD1024."
                ),
            }

    try:
        ticket = create_support_ticket(
            query,
            category=category,
            order_id=normalized_order_id,
            customer_id=state.get("customer_id"),
            db_path=db_path,
            ticket_store=ticket_store,
        )
    except PermissionError:
        return {
            "ticket": None,
            "escalated": False,
            "needs_confirmation": False,
            "missing_info": ["order_id"],
            "answer": (
                "I could not verify that order ID for your account. "
                "Please check your order ID and try again."
            ),
        }

    requested_action = state.get("requested_action", "none")
    if requested_action == "refund":
        answer = (
            "Automated refunds are not executed in this MVP, so I have created "
            f"support ticket {ticket['ticket_id']} for our team to review your refund request."
        )
    else:
        answer = answer_template.format(ticket_id=ticket["ticket_id"])

    return {
        "ticket": ticket,
        "escalated": escalated,
        "needs_confirmation": False,
        "missing_info": [],
        "answer": answer,
    }


def complaint_node(
    state: AgentState,
    *,
    db_path: str | Path | None = None,
    ticket_store: list[dict[str, Any]] | None = None,
) -> AgentState:
    """Validate missing details/confirmation, save complaint in SQLite, and reply."""
    query = state.get("query", "")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must contain text")

    confirmation_block = _check_consequential_action_gate(state)
    if confirmation_block is not None:
        return confirmation_block

    missing = _find_missing_complaint_info(query, state.get("order_id"))
    if missing:
        if "order_id" in missing:
            answer = (
                "I can help raise a complaint about your order. "
                "Please provide your order ID (for example, ORD1024) so I can create your ticket."
            )
        else:
            answer = (
                "I can help log your complaint. Please share a brief description "
                "of the issue (and your order ID, if applicable)."
            )
        return {
            "ticket": None,
            "escalated": False,
            "needs_confirmation": False,
            "missing_info": missing,
            "answer": answer,
        }

    return _create_ticket_response(
        state,
        category="complaint",
        escalated=False,
        answer_template=(
            "I'm sorry about the issue. I have created support ticket {ticket_id} "
            "for your complaint, and our support team will follow up shortly."
        ),
        db_path=db_path,
        ticket_store=ticket_store,
    )


def make_complaint_node(
    *,
    db_path: str | Path | None = None,
    ticket_store: list[dict[str, Any]] | None = None,
) -> Callable[[AgentState], AgentState]:
    """Create a LangGraph-compatible complaint node."""

    def _node(state: AgentState) -> AgentState:
        return complaint_node(
            state,
            db_path=db_path,
            ticket_store=ticket_store,
        )

    return _node


def human_escalation_node(
    state: AgentState,
    *,
    db_path: str | Path | None = None,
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
        db_path=db_path,
        ticket_store=ticket_store,
    )


def make_human_escalation_node(
    *,
    db_path: str | Path | None = None,
    ticket_store: list[dict[str, Any]] | None = None,
) -> Callable[[AgentState], AgentState]:
    """Create a LangGraph-compatible human-escalation node."""

    def _node(state: AgentState) -> AgentState:
        return human_escalation_node(
            state,
            db_path=db_path,
            ticket_store=ticket_store,
        )

    return _node
