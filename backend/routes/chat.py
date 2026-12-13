"""Chat route wiring customer queries to the compiled LangGraph workflow."""

from fastapi import APIRouter, Header, HTTPException, Request

from agent.graph import run_agent
from backend.dependencies import resolve_customer_id
from backend.schemas import ChatRequest, ChatResponse, SourceReferenceSchema


router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    request: Request,
    x_customer_id: str | None = Header(default=None, alias="X-Customer-Id"),
) -> ChatResponse:
    """Process a customer query through the compiled LangGraph support agent."""
    effective_customer_id = resolve_customer_id(
        payload.customer_id,
        x_customer_id,
        required=False,
    )

    try:
        final_state = run_agent(
            payload.query,
            customer_id=effective_customer_id,
            order_id=payload.order_id,
            confirmed=payload.confirmed,
            compiled_graph=request.app.state.agent_graph,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ChatResponse(
        query=final_state.get("query", payload.query),
        answer=final_state.get("answer", ""),
        intent=final_state.get("intent"),
        order_id=final_state.get("order_id"),
        sources=[
            SourceReferenceSchema(**source)
            for source in final_state.get("sources", [])
        ],
        order_details=final_state.get("order_details"),
        ticket=final_state.get("ticket"),
        escalated=bool(final_state.get("escalated", False)),
        needs_confirmation=bool(final_state.get("needs_confirmation", False)),
        missing_info=list(final_state.get("missing_info", [])),
    )
