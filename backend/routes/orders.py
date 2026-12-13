"""Order lookup route enforcing strict customer ownership."""

from fastapi import APIRouter, Header, HTTPException, Query, Request

from backend.schemas import OrderResponse
from database.operations import get_order_details


router = APIRouter(tags=["orders"])


def _clean_optional(value: str | None) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


@router.get("/orders/{order_id}", response_model=OrderResponse)
def read_order(
    order_id: str,
    request: Request,
    customer_id: str | None = Query(default=None),
    x_customer_id: str | None = Header(default=None, alias="X-Customer-Id"),
) -> OrderResponse:
    """Retrieve order details only when owned by the requesting customer."""
    cleaned_query_customer = _clean_optional(customer_id)
    cleaned_header_customer = _clean_optional(x_customer_id)

    if (
        cleaned_query_customer is not None
        and cleaned_header_customer is not None
        and cleaned_query_customer != cleaned_header_customer
    ):
        raise HTTPException(
            status_code=400,
            detail="Conflicting customer_id values in query parameter and X-Customer-Id header.",
        )

    effective_customer_id = cleaned_header_customer or cleaned_query_customer
    if effective_customer_id is None:
        raise HTTPException(
            status_code=401,
            detail="customer_id is required via X-Customer-Id header or customer_id query parameter.",
        )

    try:
        order = get_order_details(
            order_id,
            customer_id=effective_customer_id,
            db_path=request.app.state.db_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if order is None:
        raise HTTPException(status_code=404, detail="Order not found.")

    return OrderResponse(**order)
