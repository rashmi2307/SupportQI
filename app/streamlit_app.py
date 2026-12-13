"""Streamlit customer-support portal for SupportQI powered by the FastAPI backend."""

from pathlib import Path
import re
from typing import Any

import streamlit as st

from app.api_client import DEFAULT_BACKEND_URL, SupportQIApiClient, SupportQIApiError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_DIRECTORY = PROJECT_ROOT / "data" / "knowledge_base"


DEMO_CUSTOMERS: dict[str, str] = {
    "CUST100": "Orders: ORD1024 (Shipped), ORD1026 (Processing)",
    "CUST101": "Orders: ORD1025 (Delivered), ORD1028 (Out for Delivery)",
    "CUST102": "Orders: ORD1027 (Delayed), ORD1029 (Cancelled)",
}

QUICK_PROMPTS: tuple[tuple[str, str], ...] = (
    ("Return policy (RAG)", "What is your return policy?"),
    ("Track ORD1024", "Where is my order ORD1024?"),
    (
        "Delayed order complaint",
        "I want to raise a complaint about my delayed order.",
    ),
    ("Human escalation", "I want to speak to a human manager."),
)

INTENT_LABELS: dict[str, str] = {
    "knowledge_query": "Knowledge Base (RAG)",
    "order_tracking": "Order Tracking",
    "complaint": "Complaint",
    "human_escalation": "Human Escalation",
}

_ORDER_ID_ONLY_RE = re.compile(r"^ORD\d{4,}$")


def save_uploaded_pdfs(uploaded_files: list[object]) -> None:
    """Save uploaded PDFs to the project's knowledge-base directory."""
    PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for uploaded_file in uploaded_files:
        file_name = Path(uploaded_file.name).name
        if not file_name.lower().endswith(".pdf"):
            raise ValueError(f"Only PDF files are supported: {file_name}")
        destination = PDF_DIRECTORY / file_name
        destination.write_bytes(uploaded_file.getvalue())


def index_existing_pdfs() -> int:
    """Ingest the PDFs already stored in the knowledge-base directory."""
    from rag.ingestion import ingest_pdfs

    return ingest_pdfs()


def index_uploaded_pdfs(uploaded_files: list[object]) -> int:
    """Save and ingest PDFs selected in the uploader."""
    from rag.ingestion import ingest_pdfs

    save_uploaded_pdfs(uploaded_files)
    return ingest_pdfs()


def build_api_client(base_url: str) -> SupportQIApiClient:
    """Return an injected test client if present, or construct a live client."""
    injected = st.session_state.get("_test_api_client")
    if isinstance(injected, SupportQIApiClient):
        return injected
    return SupportQIApiClient(base_url=base_url)


def _init_session_state() -> None:
    st.session_state.setdefault("backend_url", DEFAULT_BACKEND_URL)
    st.session_state.setdefault("customer_id", "CUST100")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_confirmation", None)
    st.session_state.setdefault("pending_complaint_query", None)


def _submit_chat_message(
    client: SupportQIApiClient,
    user_text: str,
    *,
    customer_id: str,
    confirmed: bool = False,
    explicit_order_id: str | None = None,
) -> None:
    """Send a chat turn to FastAPI and record both user and assistant messages."""
    cleaned = user_text.strip()
    if not cleaned:
        return

    st.session_state.messages.append(
        {"role": "user", "content": cleaned, "payload": None}
    )

    outbound_query = cleaned
    outbound_order_id = explicit_order_id
    pending_complaint = st.session_state.get("pending_complaint_query")
    if (
        pending_complaint
        and outbound_order_id is None
        and _ORDER_ID_ONLY_RE.fullmatch(cleaned.upper())
    ):
        outbound_order_id = cleaned.upper()
        outbound_query = f"{pending_complaint} (Order ID: {outbound_order_id})"

    try:
        response = client.send_chat(
            outbound_query,
            customer_id=customer_id,
            order_id=outbound_order_id,
            confirmed=confirmed,
        )
    except SupportQIApiError as exc:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": f"Request failed: {exc}",
                "payload": {"error": str(exc)},
            }
        )
        return

    missing_info = response.get("missing_info") or []
    if "order_id" in missing_info and response.get("intent") == "complaint":
        st.session_state.pending_complaint_query = outbound_query
    else:
        st.session_state.pending_complaint_query = None

    if response.get("needs_confirmation"):
        st.session_state.pending_confirmation = {
            "query": outbound_query,
            "order_id": response.get("order_id"),
        }
    else:
        st.session_state.pending_confirmation = None

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.get("answer", ""),
            "payload": response,
        }
    )


def _render_assistant_message(content: str, payload: dict[str, Any] | None) -> None:
    """Render AI response text alongside badges, citations, orders, and tickets."""
    if payload and payload.get("error"):
        st.error(payload["error"])
        return

    if payload:
        intent = payload.get("intent")
        order_id = payload.get("order_id")
        meta_parts: list[str] = []
        if intent:
            meta_parts.append(
                f"Workflow: **{INTENT_LABELS.get(intent, intent)}**"
            )
        if order_id:
            meta_parts.append(f"Order ID: `{order_id}`")
        if meta_parts:
            st.caption("  |  ".join(meta_parts))

    st.markdown(content)

    if not payload:
        return

    if payload.get("escalated"):
        st.warning(
            "Escalation Status: **Escalated to Human Support Specialist**",
            icon="🚨",
        )

    ticket = payload.get("ticket")
    if isinstance(ticket, dict):
        ticket_id = ticket.get("ticket_id", "Unknown")
        ticket_status = ticket.get("status", "Open")
        category = ticket.get("category", "complaint")
        linked_order = ticket.get("order_id")
        details = f"Ticket Confirmed: **{ticket_id}** | Status: **{ticket_status}** | Category: `{category}`"
        if linked_order:
            details += f" | Order: `{linked_order}`"
        st.success(details, icon="🎫")

    order_details = payload.get("order_details")
    if isinstance(order_details, dict):
        col1, col2, col3 = st.columns(3)
        col1.metric("Order ID", str(order_details.get("order_id", "-")))
        col2.metric("Product", str(order_details.get("product", "-")))
        col3.metric("Status", str(order_details.get("status", "-")))

    sources = payload.get("sources") or []
    if sources:
        with st.expander(f"Source references ({len(sources)})", expanded=True):
            for ref in sources:
                st.write(f"- `{ref.get('source', 'unknown')}`, page {ref.get('page', '?')}")

    missing_info = payload.get("missing_info") or []
    if missing_info:
        st.info(
            "Waiting for missing information: "
            + ", ".join(f"`{item}`" for item in missing_info)
        )


def _render_sidebar(client: SupportQIApiClient) -> str | None:
    """Render sidebar controls and return any clicked quick prompt."""
    clicked_prompt: str | None = None

    with st.sidebar:
        st.header("SupportQI Controls")

        st.text_input("FastAPI Backend URL", key="backend_url")
        try:
            health = client.check_health()
            st.success(
                f"Backend: {health.get('status', 'ok').upper()} "
                f"(DB: {health.get('database', 'connected')})"
            )
        except SupportQIApiError:
            st.error("Backend Offline")
            st.caption(
                "Start API with:\n"
                "`.venv\\Scripts\\python.exe -m uvicorn backend.main:app --reload`"
            )

        st.divider()
        st.subheader("Customer Session")
        customer_id = st.selectbox(
            "Active Customer ID",
            options=list(DEMO_CUSTOMERS.keys()),
            key="customer_id",
        )
        st.caption(DEMO_CUSTOMERS[customer_id])

        st.divider()
        st.subheader("Quick Demo Prompts")
        for label, prompt_text in QUICK_PROMPTS:
            if st.button(label, width="stretch"):
                clicked_prompt = prompt_text

        if st.button("Clear conversation", width="stretch"):
            st.session_state.messages = []
            st.session_state.pending_confirmation = None
            st.session_state.pending_complaint_query = None

        st.divider()
        with st.expander("Knowledge base PDFs", expanded=False):
            existing_pdfs = sorted(PDF_DIRECTORY.glob("*.pdf"))
            if existing_pdfs:
                st.write("Available PDFs:")
                for pdf_path in existing_pdfs:
                    st.write(f"- `{pdf_path.name}`")
            else:
                st.info("No PDFs found in data/knowledge_base.")

            if st.button("Index existing PDFs", width="stretch"):
                try:
                    with st.spinner("Indexing existing PDFs..."):
                        count = index_existing_pdfs()
                    st.success(f"Indexed {count} chunks.")
                except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                    st.error(str(error))

            uploaded_files = st.file_uploader(
                "Upload PDF files",
                type=["pdf"],
                accept_multiple_files=True,
            )
            if st.button("Save and index uploaded PDFs", width="stretch"):
                if not uploaded_files:
                    st.warning("Select at least one PDF.")
                else:
                    try:
                        with st.spinner("Saving and indexing uploaded PDFs..."):
                            count = index_uploaded_pdfs(uploaded_files)
                        st.success(f"Indexed {count} chunks from uploaded PDFs.")
                    except (OSError, RuntimeError, ValueError) as error:
                        st.error(str(error))

    return clicked_prompt


def _handle_confirm_request(
    client: SupportQIApiClient,
    customer_id: str,
) -> None:
    """Confirm a pending consequential request and create the review ticket."""
    pending = st.session_state.get("pending_confirmation")
    if not pending:
        return
    _submit_chat_message(
        client,
        pending["query"],
        customer_id=customer_id,
        confirmed=True,
        explicit_order_id=pending.get("order_id"),
    )


def _handle_cancel_request() -> None:
    """Cancel a pending consequential request without creating a ticket."""
    st.session_state.pending_confirmation = None
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": "Okay, I cancelled that request and did not create a ticket.",
            "payload": None,
        }
    )


def render_chat_tab(
    client: SupportQIApiClient,
    *,
    customer_id: str,
    quick_prompt: str | None = None,
) -> None:
    """Render the interactive customer-support chat interface."""
    chat_prompt = st.chat_input(
        "Ask a policy question, track an order (e.g., ORD1024), or raise a complaint..."
    )
    active_prompt = quick_prompt or chat_prompt

    if active_prompt:
        _submit_chat_message(client, active_prompt, customer_id=customer_id)

    if not st.session_state.messages:
        st.info(
            "Welcome to SupportQI. Ask about return/shipping policies, track an order "
            "owned by the selected customer, file a complaint, or request a human agent."
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                _render_assistant_message(message["content"], message.get("payload"))
            else:
                st.markdown(message["content"])

    if st.session_state.get("pending_confirmation"):
        st.info("Confirmation required before logging this consequential request.")
        confirm_col, cancel_col = st.columns(2)
        confirm_col.button(
            "Confirm Request",
            type="primary",
            width="stretch",
            on_click=_handle_confirm_request,
            args=(client, customer_id),
        )
        cancel_col.button(
            "Cancel Request",
            width="stretch",
            on_click=_handle_cancel_request,
        )


def render_admin_tab(
    client: SupportQIApiClient,
    *,
    customer_id: str,
) -> None:
    """Render the Admin Dashboard for ticket monitoring and direct lookups."""
    header_col, refresh_col = st.columns([4, 1])
    header_col.subheader("Support Tickets & Operations Dashboard")
    refresh_col.button("Refresh", width="stretch")

    try:
        all_tickets = client.fetch_tickets()
    except SupportQIApiError as exc:
        st.error(f"Could not load tickets: {exc}")
        all_tickets = []

    open_count = sum(1 for t in all_tickets if str(t.get("status", "")).lower() == "open")
    escalated_count = sum(
        1 for t in all_tickets if t.get("category") == "human_escalation"
    )
    resolved_count = sum(
        1 for t in all_tickets if str(t.get("status", "")).lower() == "resolved"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Tickets", len(all_tickets))
    m2.metric("Open Tickets", open_count)
    m3.metric("Human Escalations", escalated_count)
    m4.metric("Resolved Tickets", resolved_count)

    st.divider()
    f1, f2, f3 = st.columns(3)
    status_filter = f1.selectbox("Status", ["All", "Open", "Resolved"])
    category_filter = f2.selectbox(
        "Category", ["All", "complaint", "human_escalation"]
    )
    scope_filter = f3.selectbox(
        "Customer Scope",
        ["All Customers (Admin)", f"Only {customer_id}"],
    )

    try:
        filtered_tickets = client.fetch_tickets(
            customer_id=customer_id if scope_filter != "All Customers (Admin)" else None,
            status=None if status_filter == "All" else status_filter,
            category=None if category_filter == "All" else category_filter,
        )
    except SupportQIApiError as exc:
        st.error(f"Could not filter tickets: {exc}")
        filtered_tickets = []

    if filtered_tickets:
        st.dataframe(filtered_tickets, width="stretch", hide_index=True)
    else:
        st.info("No support tickets match the selected filters.")

    st.divider()
    order_col, ticket_col = st.columns(2)

    with order_col:
        st.subheader("Direct Order Lookup")
        st.caption(f"Enforces strict ownership for active customer `{customer_id}`.")
        order_lookup_id = st.text_input(
            "Order ID",
            placeholder="ORD1024",
            key="admin_order_id",
        )
        if st.button("Check Order", width="stretch"):
            if not order_lookup_id.strip():
                st.warning("Enter an order ID such as ORD1024.")
            else:
                try:
                    order = client.fetch_order(
                        order_lookup_id,
                        customer_id=customer_id,
                    )
                    st.success(
                        f"Order **{order['order_id']}** ({order['product']}): **{order['status']}**"
                    )
                except (SupportQIApiError, ValueError) as exc:
                    st.error(str(exc))

    with ticket_col:
        st.subheader("Ticket Lookup & Creation")
        ticket_lookup_id = st.text_input(
            "Ticket ID",
            placeholder="TKT001",
            key="admin_ticket_id",
        )
        if st.button("Lookup Ticket", width="stretch"):
            if not ticket_lookup_id.strip():
                st.warning("Enter a ticket ID such as TKT001.")
            else:
                try:
                    ticket = client.fetch_ticket(ticket_lookup_id)
                    st.success(
                        f"**{ticket['ticket_id']}** | Status: **{ticket['status']}** | "
                        f"Issue: {ticket['customer_issue']}"
                    )
                except (SupportQIApiError, ValueError) as exc:
                    st.error(str(exc))

        with st.form("admin_create_ticket_form"):
            issue_text = st.text_input(
                "Customer Issue",
                placeholder="Delayed delivery on laptop",
            )
            ticket_category = st.selectbox(
                "Ticket Category",
                ["complaint", "human_escalation"],
            )
            linked_order = st.text_input(
                "Related Order ID (optional)",
                placeholder="ORD1024",
            )
            submitted = st.form_submit_button(
                "Create Support Ticket",
                width="stretch",
            )
            if submitted:
                if not issue_text.strip():
                    st.warning("Describe the customer issue before submitting.")
                else:
                    try:
                        created = client.create_ticket(
                            issue_text,
                            category=ticket_category,
                            order_id=linked_order or None,
                            customer_id=customer_id,
                        )
                        st.success(
                            f"Created ticket **{created['ticket_id']}** (Status: {created['status']})."
                        )
                    except SupportQIApiError as exc:
                        st.error(str(exc))


def main() -> None:
    """Run the SupportQI Streamlit portal."""
    st.set_page_config(
        page_title="SupportQI Customer Support",
        page_icon="💬",
        layout="wide",
    )
    _init_session_state()

    client = build_api_client(st.session_state.backend_url)
    quick_prompt = _render_sidebar(client)

    st.title("SupportQI — AI Customer Support Portal")
    st.caption(
        "Ask product/policy questions, track your orders, or create and escalate support tickets."
    )

    active_view = st.radio(
        "Portal View",
        options=["Customer Support Chat", "Admin Dashboard"],
        horizontal=True,
        label_visibility="collapsed",
        key="portal_view",
    )

    if active_view == "Customer Support Chat":
        render_chat_tab(
            client,
            customer_id=st.session_state.customer_id,
            quick_prompt=quick_prompt,
        )
    else:
        render_admin_tab(
            client,
            customer_id=st.session_state.customer_id,
        )


if __name__ == "__main__":
    main()
