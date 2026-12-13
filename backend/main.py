"""FastAPI application factory and health-check endpoint for SupportQI."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from langgraph.graph.state import CompiledStateGraph

from agent.graph import compile_agent_graph
from backend.routes.chat import router as chat_router
from backend.routes.orders import router as orders_router
from backend.routes.tickets import router as tickets_router
from backend.schemas import HealthResponse
from database.connection import db_session, resolve_db_path
from database.models import initialize_database


def create_app(
    *,
    db_path: str | Path | None = None,
    compiled_graph: CompiledStateGraph | None = None,
    **graph_kwargs: Any,
) -> FastAPI:
    """Create and configure the SupportQI FastAPI application."""
    resolved_db = resolve_db_path(db_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        initialize_database(resolved_db, seed=True)
        application.state.db_path = resolved_db
        application.state.agent_graph = (
            compiled_graph
            if compiled_graph is not None
            else compile_agent_graph(db_path=resolved_db, **graph_kwargs)
        )
        yield

    application = FastAPI(
        title="SupportQI API",
        version="0.1.0",
        description="Customer-support API powered by LangGraph, RAG, and SQLite.",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health_check(request: Request) -> HealthResponse:
        try:
            with db_session(request.app.state.db_path) as connection:
                connection.execute("SELECT 1").fetchone()
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            raise HTTPException(
                status_code=503,
                detail="Database connection unavailable",
            ) from exc
        return HealthResponse(status="ok", database="connected")

    application.include_router(chat_router)
    application.include_router(orders_router)
    application.include_router(tickets_router)
    return application


app = create_app()
