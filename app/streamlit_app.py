"""Streamlit customer-support portal for SupportQI powered by the FastAPI backend."""

import os
from pathlib import Path
import re
import sys
from typing import Any

import httpx
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api_client import DEFAULT_BACKEND_URL, SupportQIApiClient, SupportQIApiError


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


def _sync_streamlit_secrets() -> None:
    """Bridge Streamlit Cloud secrets into os.environ for RAG/LangGraph helpers."""
    try:
        secrets = st.secrets
    except Exception:
        return

    for key in ("GOOGLE_API_KEY", "SUPPORTQI_API_URL"):
        if key not in os.environ:
            try:
                value = secrets.get(key)
            except Exception:
                value = None
            if value:
                os.environ[key] = str(value)


@st.cache_resource(show_spinner=False)
def _get_inprocess_client(base_url: str) -> SupportQIApiClient:
    """Create a cached in-process FastAPI client when no external server is running."""
    from fastapi.testclient import TestClient

    from backend.main import create_app

    application = create_app()
    test_client = TestClient(application)
    test_client.__enter__()

    def _inprocess_bridge(request: httpx.Request) -> httpx.Response:
        target = request.url.raw_path.decode("ascii")
        resp = test_client.request(
            request.method,
            target,
            headers=dict(request.headers),
            content=request.content,
        )
        return httpx.Response(
            resp.status_code,
            headers=resp.headers,
            content=resp.content,
        )

    return SupportQIApiClient(
        base_url,
        transport=httpx.MockTransport(_inprocess_bridge),
    )


@st.cache_resource(show_spinner="Indexing knowledge-base PDFs...")
def ensure_knowledge_base_indexed() -> int:
    """Auto-index data/knowledge_base PDFs if ChromaDB is empty (e.g. fresh cloud deploy)."""
    if not os.getenv("GOOGLE_API_KEY"):
        return 0
    if not any(PDF_DIRECTORY.glob("*.pdf")):
        return 0

    from rag.ingestion import ingest_pdfs
    from rag.vector_store import get_vector_store

    vector_store = get_vector_store()
    if vector_store._collection.count() > 0:
        return 0
    return ingest_pdfs()


def build_api_client(base_url: str) -> tuple[SupportQIApiClient, bool]:
    """Return (api_client, is_inprocess), falling back to in-process FastAPI if needed."""
    injected = st.session_state.get("_test_api_client")
    if isinstance(injected, SupportQIApiClient):
        return injected, False

    if os.getenv("SUPPORTQI_INPROCESS_API", "").lower() in {"1", "true", "yes"}:
        return _get_inprocess_client(base_url), True

    probe_client = SupportQIApiClient(base_url=base_url, timeout=1.5)
    try:
        probe_client.check_health()
        return SupportQIApiClient(base_url=base_url), False
    except SupportQIApiError:
        return _get_inprocess_client(base_url), True


def _init_session_state() -> None:
    st.session_state.setdefault("backend_url", DEFAULT_BACKEND_URL)
    st.session_state.setdefault("customer_id", "CUST100")
    st.session_state.setdefault("portal_view", "Customer Support Chat")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_confirmation", None)
    st.session_state.setdefault("pending_complaint_query", None)
    st.session_state.setdefault("admin_order_result", None)
    st.session_state.setdefault("admin_ticket_result", None)
    st.session_state.setdefault("admin_create_ticket_result", None)


def _inject_custom_css() -> None:
    """Pin the top header bar cleanly using live CSS light-dark theme matching."""
    st.markdown(
        """
        <style>
        [data-testid="stHeader"] {
            height: 2.75rem !important;
            min-height: 2.75rem !important;
        }
        [data-testid="stSidebarContent"] {
            padding-top: 0.75rem;
        }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.45rem;
        }
        [data-testid="stMainBlockContainer"] {
            padding-top: 2.9rem !important;
            padding-bottom: 1.5rem;
            overflow: visible !important;
        }
        [data-testid="stMainBlockContainer"] > .stVerticalBlock {
            overflow: visible !important;
        }
        [data-testid="stMainBlockContainer"] > .stVerticalBlock > div:has(.st-key-sticky_header) {
            position: sticky !important;
            top: 2.75rem !important;
            z-index: 999 !important;
            isolation: isolate;
            background-color: Canvas !important;
            background-color: light-dark(#ffffff, #171614) !important;
            padding-top: 0.45rem !important;
            padding-bottom: 0.65rem !important;
            border-bottom: 1px solid rgba(128, 128, 128, 0.28) !important;
        }
        .st-key-sticky_header {
            background-color: transparent !important;
        }
        .st-key-sticky_header h2 {
            margin: 0;
            padding: 0;
            font-size: 1.55rem;
            line-height: 1.25;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _set_portal_view(view_name: str) -> None:
    st.session_state.portal_view = view_name


def _render_status_banner(result: tuple[str, str] | None) -> None:
    if not result:
        return
    level, message = result
    if level == "success":
        st.success(message)
    elif level == "warning":
        st.warning(message)
    else:
        st.error(message)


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


def _render_sidebar(
    client: SupportQIApiClient,
    *,
    is_inprocess: bool = False,
) -> str | None:
    """Render compact sidebar controls and return any clicked quick prompt."""
    clicked_prompt: str | None = None

    with st.sidebar:
        st.markdown("### SupportQI")
        try:
            health = client.check_health()
            mode_label = "In-Process" if is_inprocess else "External API"
            st.success(
                f"Backend: {health.get('status', 'ok').upper()} "
                f"({mode_label} • DB: {health.get('database', 'connected')})"
            )
        except SupportQIApiError:
            st.error("Backend Offline")
            st.caption(
                "`.venv\\Scripts\\python.exe -m uvicorn backend.main:app --reload`"
            )

        customer_id = st.selectbox(
            "Active Customer",
            options=list(DEMO_CUSTOMERS.keys()),
            key="customer_id",
        )
        st.caption(DEMO_CUSTOMERS[customer_id])

        st.markdown("**Quick Prompts**")
        for index in range(0, len(QUICK_PROMPTS), 2):
            col_a, col_b = st.columns(2)
            label_a, prompt_a = QUICK_PROMPTS[index]
            if col_a.button(label_a, width="stretch", key=f"quick_{index}"):
                clicked_prompt = prompt_a
            if index + 1 < len(QUICK_PROMPTS):
                label_b, prompt_b = QUICK_PROMPTS[index + 1]
                if col_b.button(label_b, width="stretch", key=f"quick_{index + 1}"):
                    clicked_prompt = prompt_b

        if st.button("Clear Conversation", width="stretch"):
            st.session_state.messages = []
            st.session_state.pending_confirmation = None
            st.session_state.pending_complaint_query = None

        with st.expander("Knowledge Base & Settings", expanded=False):
            st.text_input("FastAPI URL", key="backend_url")
            existing_pdfs = sorted(PDF_DIRECTORY.glob("*.pdf"))
            if existing_pdfs:
                st.caption(
                    "PDFs: " + ", ".join(pdf_path.name for pdf_path in existing_pdfs)
                )
            else:
                st.info("No PDFs found in data/knowledge_base.")

            if st.button("Index existing PDFs", width="stretch"):
                try:
                    with st.spinner("Indexing PDFs..."):
                        count = index_existing_pdfs()
                    st.success(f"Indexed {count} chunks.")
                except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                    st.error(str(error))

            uploaded_files = st.file_uploader(
                "Upload PDFs",
                type=["pdf"],
                accept_multiple_files=True,
            )
            if st.button("Save & Index PDFs", width="stretch"):
                if not uploaded_files:
                    st.warning("Select at least one PDF.")
                else:
                    try:
                        with st.spinner("Saving & indexing PDFs..."):
                            count = index_uploaded_pdfs(uploaded_files)
                        st.success(f"Indexed {count} chunks.")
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
    chat_prompt: str | None = None,
) -> None:
    """Render the interactive customer-support chat interface."""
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


def _clear_admin_lookups() -> None:
    """Clear cached admin lookup results and search inputs on Refresh."""
    st.session_state.admin_order_result = None
    st.session_state.admin_ticket_result = None
    st.session_state.admin_create_ticket_result = None
    st.session_state.admin_order_id = ""
    st.session_state.admin_ticket_id = ""


def _on_admin_order_change(client: SupportQIApiClient) -> None:
    """Look up any customer's order when Enter is pressed in Order ID."""
    order_lookup_id = str(st.session_state.get("admin_order_id", "")).strip()
    if not order_lookup_id:
        st.session_state.admin_order_result = None
        return
    try:
        order = client.fetch_admin_order(order_lookup_id)
        st.session_state.admin_order_result = (
            "success",
            f"Order **{order['order_id']}** (Customer: `{order['customer_id']}`) — "
            f"**{order['product']}**: **{order['status']}**",
        )
    except (SupportQIApiError, ValueError) as exc:
        st.session_state.admin_order_result = ("error", str(exc))


def _on_admin_ticket_change(client: SupportQIApiClient) -> None:
    """Look up a ticket when Enter is pressed in Ticket ID."""
    ticket_lookup_id = str(st.session_state.get("admin_ticket_id", "")).strip()
    if not ticket_lookup_id:
        st.session_state.admin_ticket_result = None
        return
    try:
        ticket = client.fetch_ticket(ticket_lookup_id)
        st.session_state.admin_ticket_result = (
            "success",
            f"**{ticket['ticket_id']}** | Status: **{ticket['status']}** | "
            f"Issue: {ticket['customer_issue']}",
        )
    except (SupportQIApiError, ValueError) as exc:
        st.session_state.admin_ticket_result = ("error", str(exc))


def render_admin_tab(
    client: SupportQIApiClient,
    *,
    customer_id: str,
) -> None:
    """Render the Admin Dashboard for ticket monitoring and direct lookups."""
    header_col, refresh_col = st.columns([4, 1])
    header_col.subheader("Support Tickets & Operations Dashboard")
    refresh_col.button(
        "Refresh",
        width="stretch",
        on_click=_clear_admin_lookups,
    )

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
        st.caption(
            "Type an Order ID and press Enter (searches orders across all customers)."
        )
        st.text_input(
            "Order ID",
            placeholder="ORD1024",
            key="admin_order_id",
            on_change=_on_admin_order_change,
            args=(client,),
        )
        _render_status_banner(st.session_state.get("admin_order_result"))

        with st.expander("All Customer Orders", expanded=False):
            try:
                all_orders = client.fetch_admin_orders()
                if all_orders:
                    st.dataframe(all_orders, width="stretch", hide_index=True)
                else:
                    st.info("No orders found.")
            except SupportQIApiError as exc:
                st.error(f"Could not load orders: {exc}")

    with ticket_col:
        st.subheader("Ticket Lookup & Creation")
        st.caption("Type a Ticket ID and press Enter.")
        st.text_input(
            "Ticket ID",
            placeholder="TKT001",
            key="admin_ticket_id",
            on_change=_on_admin_ticket_change,
            args=(client,),
        )
        _render_status_banner(st.session_state.get("admin_ticket_result"))

        with st.form("admin_create_ticket_form", enter_to_submit=True):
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
                    st.session_state.admin_create_ticket_result = (
                        "warning",
                        "Describe the customer issue before submitting.",
                    )
                else:
                    try:
                        created = client.create_ticket(
                            issue_text,
                            category=ticket_category,
                            order_id=linked_order or None,
                            customer_id=customer_id,
                        )
                        st.session_state.admin_create_ticket_result = (
                            "success",
                            f"Created ticket **{created['ticket_id']}** (Status: {created['status']}).",
                        )
                    except SupportQIApiError as exc:
                        st.session_state.admin_create_ticket_result = ("error", str(exc))
        _render_status_banner(st.session_state.get("admin_create_ticket_result"))


def _render_top_header() -> str:
    """Render pinned project heading and view-switch buttons."""
    active_view = st.session_state.portal_view
    with st.container(key="sticky_header"):
        title_col, chat_btn_col, admin_btn_col = st.columns(
            [3.4, 1.3, 1.15],
            vertical_alignment="center",
        )
        with title_col:
            st.markdown("## SupportQI — Customer Support")
            st.caption(
                "Ask policy questions, track orders, or create and escalate tickets."
            )
        chat_btn_col.button(
            "Customer Support Chat",
            key="nav_chat_btn",
            type="primary" if active_view == "Customer Support Chat" else "secondary",
            width="stretch",
            on_click=_set_portal_view,
            args=("Customer Support Chat",),
        )
        admin_btn_col.button(
            "Admin Dashboard",
            key="nav_admin_btn",
            type="primary" if active_view == "Admin Dashboard" else "secondary",
            width="stretch",
            on_click=_set_portal_view,
            args=("Admin Dashboard",),
        )
    return active_view


def main() -> None:
    """Run the SupportQI Streamlit portal."""
    st.set_page_config(
        page_title="SupportQI Customer Support",
        page_icon="💬",
        layout="wide",
    )
    _sync_streamlit_secrets()
    _init_session_state()
    _inject_custom_css()

    if not isinstance(st.session_state.get("_test_api_client"), SupportQIApiClient):
        try:
            ensure_knowledge_base_indexed()
        except Exception as exc:
            st.sidebar.warning(f"Auto-indexing skipped: {exc}")

    client, is_inprocess = build_api_client(st.session_state.backend_url)
    quick_prompt = _render_sidebar(client, is_inprocess=is_inprocess)
    active_view = _render_top_header()

    if quick_prompt and active_view != "Customer Support Chat":
        st.session_state.portal_view = "Customer Support Chat"
        active_view = "Customer Support Chat"

    if active_view == "Customer Support Chat":
        chat_prompt = st.chat_input(
            "Ask a policy question, track an order (e.g., ORD1024), or raise a complaint..."
        )
        render_chat_tab(
            client,
            customer_id=st.session_state.customer_id,
            quick_prompt=quick_prompt,
            chat_prompt=chat_prompt,
        )
    else:
        render_admin_tab(
            client,
            customer_id=st.session_state.customer_id,
        )


if __name__ == "__main__":
    main()
