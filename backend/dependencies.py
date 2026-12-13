"""Shared FastAPI request helpers for customer identity resolution."""

from fastapi import HTTPException


def _clean_optional(value: str | None) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def resolve_customer_id(
    provided_id: str | None,
    header_id: str | None,
    *,
    required: bool = False,
) -> str | None:
    """Resolve customer_id from query/body and X-Customer-Id header safely."""
    cleaned_provided = _clean_optional(provided_id)
    cleaned_header = _clean_optional(header_id)

    if (
        cleaned_provided is not None
        and cleaned_header is not None
        and cleaned_provided != cleaned_header
    ):
        raise HTTPException(
            status_code=400,
            detail="Conflicting customer_id values in request and X-Customer-Id header.",
        )

    effective = cleaned_header or cleaned_provided
    if required and effective is None:
        raise HTTPException(
            status_code=401,
            detail=(
                "customer_id is required via X-Customer-Id header "
                "or customer_id query parameter."
            ),
        )
    return effective
