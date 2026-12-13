"""Conditional routing helpers for the SupportQI LangGraph agent."""

from typing import Final, Literal

from agent.state import AgentState, IntentType


CLASSIFY_QUERY_NODE: Final[str] = "classify_query"
RAG_NODE: Final[str] = "rag_retrieval"
ORDER_LOOKUP_NODE: Final[str] = "order_lookup"
COMPLAINT_NODE: Final[str] = "complaint_ticket"
HUMAN_ESCALATION_NODE: Final[str] = "human_escalation"

RouteTarget = Literal[
    "rag_retrieval",
    "order_lookup",
    "complaint_ticket",
    "human_escalation",
]

INTENT_TO_NODE: Final[dict[IntentType, RouteTarget]] = {
    "knowledge_query": RAG_NODE,
    "order_tracking": ORDER_LOOKUP_NODE,
    "complaint": COMPLAINT_NODE,
    "human_escalation": HUMAN_ESCALATION_NODE,
}


def route_query(state: AgentState) -> RouteTarget:
    """Return the destination node name for the classified customer intent."""
    intent = state.get("intent")
    target = INTENT_TO_NODE.get(intent)  # type: ignore[arg-type]
    if target is None:
        raise ValueError(f"Unsupported or missing intent: {intent!r}")
    return target
