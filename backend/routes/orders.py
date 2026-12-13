"""Order lookup route enforcing strict customer ownership."""

from fastapi import APIRouter, Header, HTTPException, Query, Request

from backend.dependencies import resolve_customer_id
from backend.schemas import OrderResponse
from database.operations import (
    admin_get_order_details,
    get_order_details,
    list_orders,
)


router = APIRouter(tags=["orders"])


@router.get("/orders/{order_id}", response_model=OrderResponse)
def read_order(
    order_id: str,
    request: Request,
    customer_id: str | None = Query(default=None),
    x_customer_id: str | None = Header(default=None, alias="X-Customer-Id"),
) -> OrderResponse:
    """Retrieve order details only when owned by the requesting customer."""
    effective_customer_id = resolve_customer_id(
        customer_id,
        x_customer_id,
        required=True,
    )
    assert effective_customer_id is not None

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


@router.get("/admin/orders", response_model=list[OrderResponse])
def admin_list_orders(
    request: Request,
    customer_id: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
) -> list[OrderResponse]:
    """List orders across all customers for the admin dashboard."""
    cleaned_customer = (
        customer_id.strip()
        if isinstance(customer_id, str) and customer_id.strip()
        else None
    )
    orders = list_orders(
        customer_id=cleaned_customer,
        status=status_filter,
        db_path=request.app.state.db_path,
    )
    return [OrderResponse(**order) for order in orders]


@router.get("/admin/orders/{order_id}", response_model=OrderResponse)
def admin_read_order(
    order_id: str,
    request: Request,
) -> OrderResponse:
    """Retrieve any customer's order by ID for the admin dashboard."""
    try:
        order = admin_get_order_details(
            order_id,
            db_path=request.app.state.db_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if order is None:
        raise HTTPException(status_code=404, detail="Order not found.")

    return OrderResponse(**order)
