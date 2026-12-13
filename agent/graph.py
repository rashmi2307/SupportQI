"""LangGraph StateGraph construction, compilation, and execution entry points."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.nodes import (
    make_classify_query_node,
    make_complaint_node,
    make_human_escalation_node,
    make_order_lookup_node,
    make_rag_node,
)
from agent.routing import (
    CLASSIFY_QUERY_NODE,
    COMPLAINT_NODE,
    HUMAN_ESCALATION_NODE,
    ORDER_LOOKUP_NODE,
    RAG_NODE,
    route_query,
)
from agent.state import AgentState
from rag.retriever import DEFAULT_MAX_DISTANCE
from rag.vector_store import DEFAULT_PERSIST_DIRECTORY


TERMINAL_NODES = (
    RAG_NODE,
    ORDER_LOOKUP_NODE,
    COMPLAINT_NODE,
    HUMAN_ESCALATION_NODE,
)


def build_agent_graph(
    *,
    chat_model: Any = None,
    classifier_model: Any = None,
    rag_chat_model: Runnable | None = None,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    embeddings: Embeddings | None = None,
    k: int = 4,
    max_distance: float = DEFAULT_MAX_DISTANCE,
    db_path: str | Path | None = None,
    orders_store: Mapping[str, Mapping[str, Any]] | None = None,
    ticket_store: list[dict[str, Any]] | None = None,
) -> StateGraph:
    """Build the uncompiled SupportQI customer-support StateGraph."""
    effective_classifier = (
        classifier_model if classifier_model is not None else chat_model
    )
    effective_rag_model = (
        rag_chat_model if rag_chat_model is not None else chat_model
    )

    graph = StateGraph(AgentState)
    graph.add_node(
        CLASSIFY_QUERY_NODE,
        make_classify_query_node(chat_model=effective_classifier),
    )
    graph.add_node(
        RAG_NODE,
        make_rag_node(
            persist_directory=persist_directory,
            embeddings=embeddings,
            chat_model=effective_rag_model,
            k=k,
            max_distance=max_distance,
        ),
    )
    graph.add_node(
        ORDER_LOOKUP_NODE,
        make_order_lookup_node(
            db_path=db_path,
            orders_store=orders_store,
        ),
    )
    graph.add_node(
        COMPLAINT_NODE,
        make_complaint_node(
            db_path=db_path,
            ticket_store=ticket_store,
        ),
    )
    graph.add_node(
        HUMAN_ESCALATION_NODE,
        make_human_escalation_node(
            db_path=db_path,
            ticket_store=ticket_store,
        ),
    )

    graph.add_edge(START, CLASSIFY_QUERY_NODE)
    graph.add_conditional_edges(
        CLASSIFY_QUERY_NODE,
        route_query,
        {node_name: node_name for node_name in TERMINAL_NODES},
    )
    for node_name in TERMINAL_NODES:
        graph.add_edge(node_name, END)

    return graph


def compile_agent_graph(**graph_kwargs: Any) -> CompiledStateGraph:
    """Build and compile the SupportQI LangGraph agent."""
    return build_agent_graph(**graph_kwargs).compile()


def run_agent(
    query: str,
    *,
    customer_id: str | None = None,
    order_id: str | None = None,
    confirmed: bool = False,
    compiled_graph: CompiledStateGraph | None = None,
    **graph_kwargs: Any,
) -> AgentState:
    """Execute the compiled LangGraph agent for a single customer query."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must contain text")

    graph = (
        compiled_graph
        if compiled_graph is not None
        else compile_agent_graph(**graph_kwargs)
    )
    initial_state: AgentState = {
        "query": query.strip(),
        "confirmed": confirmed,
    }
    if isinstance(customer_id, str) and customer_id.strip():
        initial_state["customer_id"] = customer_id.strip()
    if isinstance(order_id, str) and order_id.strip():
        initial_state["order_id"] = order_id.strip()

    return graph.invoke(initial_state)
