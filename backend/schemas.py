"""Pydantic request and response schemas for the SupportQI FastAPI backend."""

from typing import Any

from pydantic import BaseModel, Field, field_validator

from agent.state import IntentType


def _strip_required_text(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must contain non-whitespace text")
    return cleaned


def _strip_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


class HealthResponse(BaseModel):
    """Response returned by the backend health-check endpoint."""

    status: str
    database: str


class SourceReferenceSchema(BaseModel):
    """PDF page citation returned from RAG retrieval."""

    source: str
    page: int


class OrderResponse(BaseModel):
    """Order record returned by GET /orders/{order_id}."""

    order_id: str
    customer_id: str
    product: str
    status: str
    updated_at: str


class CreateTicketRequest(BaseModel):
    """Request payload for creating a support ticket."""

    customer_issue: str = Field(..., min_length=1)
    category: str = Field(default="complaint", min_length=1)
    order_id: str | None = None
    customer_id: str | None = None

    @field_validator("customer_issue")
    @classmethod
    def _validate_customer_issue(cls, value: str) -> str:
        return _strip_required_text(value, "customer_issue")

    @field_validator("category")
    @classmethod
    def _validate_category(cls, value: str) -> str:
        return _strip_required_text(value, "category")

    @field_validator("order_id", "customer_id")
    @classmethod
    def _normalize_optional_fields(cls, value: str | None) -> str | None:
        return _strip_optional_text(value)


class TicketResponse(BaseModel):
    """Support ticket record returned by ticket endpoints."""

    ticket_id: str
    customer_id: str | None = None
    order_id: str | None = None
    customer_issue: str
    category: str
    status: str
    created_at: str


class ChatRequest(BaseModel):
    """Request payload for invoking the SupportQI LangGraph agent."""

    query: str = Field(..., min_length=1)
    customer_id: str | None = None
    order_id: str | None = None
    confirmed: bool = False

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        return _strip_required_text(value, "query")

    @field_validator("customer_id", "order_id")
    @classmethod
    def _normalize_optional_fields(cls, value: str | None) -> str | None:
        return _strip_optional_text(value)


class ChatResponse(BaseModel):
    """Structured response produced by POST /chat."""

    query: str
    answer: str
    intent: IntentType | None = None
    order_id: str | None = None
    sources: list[SourceReferenceSchema] = Field(default_factory=list)
    order_details: dict[str, Any] | None = None
    ticket: dict[str, Any] | None = None
    escalated: bool = False
    needs_confirmation: bool = False
    missing_info: list[str] = Field(default_factory=list)
