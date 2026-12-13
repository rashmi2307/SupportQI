"""Support ticket creation and status lookup routes."""

from fastapi import APIRouter, Header, HTTPException, Query, Request, status

from backend.dependencies import resolve_customer_id
from backend.schemas import CreateTicketRequest, TicketResponse
from database.operations import create_ticket, get_ticket, list_tickets


router = APIRouter(tags=["tickets"])


@router.get("/tickets", response_model=list[TicketResponse])
def list_support_tickets_route(
    request: Request,
    customer_id: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    category: str | None = Query(default=None),
    x_customer_id: str | None = Header(default=None, alias="X-Customer-Id"),
) -> list[TicketResponse]:
    """List support tickets for the admin dashboard or a specific customer."""
    effective_customer_id = resolve_customer_id(
        customer_id,
        x_customer_id,
        required=False,
    )
    tickets = list_tickets(
        customer_id=effective_customer_id,
        status=status_filter,
        category=category,
        db_path=request.app.state.db_path,
    )
    return [TicketResponse(**ticket) for ticket in tickets]


@router.post(
    "/tickets",
    response_model=TicketResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_support_ticket_route(
    payload: CreateTicketRequest,
    request: Request,
    x_customer_id: str | None = Header(default=None, alias="X-Customer-Id"),
) -> TicketResponse:
    """Create and persist a new support ticket in SQLite."""
    effective_customer_id = resolve_customer_id(
        payload.customer_id,
        x_customer_id,
        required=False,
    )

    try:
        saved = create_ticket(
            payload.customer_issue,
            category=payload.category,
            order_id=payload.order_id,
            customer_id=effective_customer_id,
            db_path=request.app.state.db_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    return TicketResponse(**saved)


@router.get("/tickets/{ticket_id}", response_model=TicketResponse)
def read_ticket(
    ticket_id: str,
    request: Request,
    customer_id: str | None = Query(default=None),
    x_customer_id: str | None = Header(default=None, alias="X-Customer-Id"),
) -> TicketResponse:
    """Retrieve ticket status by ID, optionally scoped to customer ownership."""
    effective_customer_id = resolve_customer_id(
        customer_id,
        x_customer_id,
        required=False,
    )

    try:
        ticket = get_ticket(
            ticket_id,
            customer_id=effective_customer_id,
            db_path=request.app.state.db_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")

    return TicketResponse(**ticket)
