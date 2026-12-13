"""Shared LangGraph state and structured query-classification schema."""

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator


IntentType = Literal[
    "knowledge_query",
    "order_tracking",
    "complaint",
    "human_escalation",
]

VALID_INTENTS: tuple[IntentType, ...] = (
    "knowledge_query",
    "order_tracking",
    "complaint",
    "human_escalation",
)

RequestedAction = Literal["none", "cancel_order", "refund"]


class QueryClassification(BaseModel):
    """Structured output returned by the query classification model."""

    intent: IntentType = Field(
        description=(
            "Primary customer intent: 'knowledge_query', 'order_tracking', "
            "'complaint', or 'human_escalation'."
        )
    )
    order_id: str | None = Field(
        default=None,
        description="Order identifier extracted from the query (e.g., 'ORD1024'), if present.",
    )
    requested_action: RequestedAction = Field(
        default="none",
        description=(
            "Consequential action requested by the customer: "
            "'cancel_order', 'refund', or 'none'."
        ),
    )

    @field_validator("order_id", mode="before")
    @classmethod
    def _normalize_order_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("order_id must be a string or None")
        cleaned = value.strip()
        return cleaned if cleaned else None


class SourcePayload(TypedDict):
    """JSON-serializable source reference stored in agent state."""

    source: str
    page: int


class AgentState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes during query handling."""

    query: str
    customer_id: str | None
    intent: IntentType
    order_id: str | None
    requested_action: RequestedAction
    confirmed: bool
    needs_confirmation: bool
    missing_info: list[str]
    answer: str
    sources: list[SourcePayload]
    order_details: dict[str, Any] | None
    ticket: dict[str, Any] | None
    escalated: bool
