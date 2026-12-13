"""LangGraph node implementations for the SupportQI customer-support agent."""

from collections.abc import Callable
from typing import Any

from langchain_core.runnables import Runnable

from agent.state import AgentState, QueryClassification
from rag.retriever import create_chat_model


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
