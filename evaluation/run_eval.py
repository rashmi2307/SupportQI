"""Evaluation runner for SupportQI measuring accuracy, relevance, tool success, and latency."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
import time
from typing import Any

from fastapi.testclient import TestClient

from backend.main import create_app
from rag.retriever import NO_RELEVANT_ANSWER


DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "eval_dataset.json"


@dataclass(frozen=True)
class EvalCaseResult:
    """Measured outcome for a single evaluation query."""

    case_id: str
    description: str
    query: str
    expected_intent: str
    actual_intent: str | None
    intent_correct: bool
    retrieval_relevant: bool | None
    tool_success: bool | None
    answer_correct: bool
    latency_ms: float
    answer: str
    sources: list[dict[str, Any]]


def load_eval_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    """Load the evaluation dataset JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _evaluate_retrieval(case: dict[str, Any], response: dict[str, Any]) -> bool | None:
    tool_type = case.get("expect_tool")
    if tool_type not in ("rag", "rag_fallback"):
        return None

    sources = response.get("sources") or []
    source_names = {s.get("source") for s in sources}
    if case.get("expect_no_answer_fallback"):
        return len(sources) == 0

    expected_source = case.get("expected_source")
    if expected_source:
        return expected_source in source_names
    return len(sources) > 0


def _evaluate_tool(case: dict[str, Any], response: dict[str, Any]) -> bool | None:
    tool_type = case.get("expect_tool")
    if tool_type in ("rag", "rag_fallback"):
        return None

    if tool_type == "order_found":
        details = response.get("order_details")
        return isinstance(details, dict) and details.get("order_id") == case.get(
            "expected_order_id"
        )
    if tool_type == "order_not_found":
        return response.get("order_details") is None and "could not find" in (
            response.get("answer", "").lower()
        )
    if tool_type == "ticket_created":
        ticket = response.get("ticket")
        return (
            isinstance(ticket, dict)
            and str(ticket.get("ticket_id", "")).startswith("TKT")
            and not response.get("escalated", False)
        )
    if tool_type == "clarification_requested":
        return (
            response.get("ticket") is None
            and len(response.get("missing_info") or []) > 0
        )
    if tool_type == "escalated":
        ticket = response.get("ticket")
        return (
            bool(response.get("escalated"))
            and isinstance(ticket, dict)
            and str(ticket.get("ticket_id", "")).startswith("TKT")
        )
    return False


def _evaluate_answer(case: dict[str, Any], response: dict[str, Any]) -> bool:
    answer = response.get("answer", "")
    if not answer.strip():
        return False

    if case.get("expect_no_answer_fallback"):
        return answer.strip() == NO_RELEVANT_ANSWER

    if answer.strip() == NO_RELEVANT_ANSWER:
        return False

    lowered = answer.lower()
    keywords = case.get("expected_keywords") or []
    return all(kw.lower() in lowered for kw in keywords)


def run_evaluation(
    dataset: list[dict[str, Any]] | None = None,
    **app_kwargs: Any,
) -> dict[str, Any]:
    """Execute all evaluation cases through FastAPI POST /chat and compute metrics."""
    cases = dataset if dataset is not None else load_eval_dataset()
    results: list[EvalCaseResult] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "eval_supportqi.db"
        application = create_app(db_path=db_path, **app_kwargs)

        with TestClient(application) as client:
            for case in cases:
                started = time.perf_counter()
                http_response = client.post(
                    "/chat",
                    json={
                        "query": case["query"],
                        "customer_id": case.get("customer_id"),
                    },
                )
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

                if http_response.status_code != 200:
                    results.append(
                        EvalCaseResult(
                            case_id=case["id"],
                            description=case["description"],
                            query=case["query"],
                            expected_intent=case["expected_intent"],
                            actual_intent=None,
                            intent_correct=False,
                            retrieval_relevant=False
                            if case.get("expect_tool") in ("rag", "rag_fallback")
                            else None,
                            tool_success=False
                            if case.get("expect_tool") not in ("rag", "rag_fallback")
                            else None,
                            answer_correct=False,
                            latency_ms=latency_ms,
                            answer=f"HTTP {http_response.status_code}: {http_response.text}",
                            sources=[],
                        )
                    )
                    continue

                payload = http_response.json()
                actual_intent = payload.get("intent")
                results.append(
                    EvalCaseResult(
                        case_id=case["id"],
                        description=case["description"],
                        query=case["query"],
                        expected_intent=case["expected_intent"],
                        actual_intent=actual_intent,
                        intent_correct=actual_intent == case["expected_intent"],
                        retrieval_relevant=_evaluate_retrieval(case, payload),
                        tool_success=_evaluate_tool(case, payload),
                        answer_correct=_evaluate_answer(case, payload),
                        latency_ms=latency_ms,
                        answer=payload.get("answer", ""),
                        sources=payload.get("sources") or [],
                    )
                )

    rag_checks = [r.retrieval_relevant for r in results if r.retrieval_relevant is not None]
    tool_checks = [r.tool_success for r in results if r.tool_success is not None]
    latencies = [r.latency_ms for r in results]

    summary = {
        "total_cases": len(results),
        "intent_classification_accuracy": (
            round(sum(1 for r in results if r.intent_correct) / len(results), 4)
            if results
            else 0.0
        ),
        "retrieval_relevance_rate": (
            round(sum(1 for ok in rag_checks if ok) / len(rag_checks), 4)
            if rag_checks
            else 0.0
        ),
        "tool_execution_success_rate": (
            round(sum(1 for ok in tool_checks if ok) / len(tool_checks), 4)
            if tool_checks
            else 0.0
        ),
        "answer_correctness_rate": (
            round(sum(1 for r in results if r.answer_correct) / len(results), 4)
            if results
            else 0.0
        ),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "max_latency_ms": max(latencies) if latencies else 0.0,
    }
    return {
        "summary": summary,
        "results": [asdict(r) for r in results],
    }


if __name__ == "__main__":
    report = run_evaluation()
    print(json.dumps(report, indent=2))
