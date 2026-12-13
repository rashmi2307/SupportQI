"""Tests for the Phase 7 evaluation dataset and metrics runner."""

import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agent.state import QueryClassification
from evaluation.run_eval import load_eval_dataset, run_evaluation
from tests.test_api import FakeStructuredClassifier


class TestEvaluationSuite(unittest.TestCase):
    """Offline verification of the 8-case Phase 7 evaluation suite."""

    def test_evaluation_dataset_covers_all_eight_scenarios(self) -> None:
        dataset = load_eval_dataset()
        self.assertEqual(len(dataset), 8)
        self.assertEqual(
            [item["id"] for item in dataset],
            [
                "ask_return_policy",
                "ask_shipping_duration",
                "track_ord1024",
                "track_invalid_order",
                "raise_complaint",
                "ask_unrelated_question",
                "ask_unclear_question",
                "ask_complex_complaint",
            ],
        )

    def test_run_evaluation_computes_all_metrics_end_to_end(self) -> None:
        def _eval_classifier(prompt: str) -> QueryClassification:
            customer_query = prompt.split("Customer query:\n", maxsplit=1)[-1].lower()
            if "ord9999" in customer_query:
                return QueryClassification(intent="order_tracking", order_id="ORD9999")
            return FakeStructuredClassifier().with_structured_output(
                QueryClassification
            ).invoke(prompt)

        class _ClassifierWrapper:
            def with_structured_output(self, _schema):
                return RunnableLambda(_eval_classifier)

        def _fake_retrieve(query: str, *_args, **_kwargs) -> list[Document]:
            lower = query.lower()
            if "return" in lower:
                return [
                    Document(
                        page_content="Items can be returned within 30 days.",
                        metadata={"source": "return_policy.pdf", "page": 0},
                    )
                ]
            if "shipping" in lower:
                return [
                    Document(
                        page_content="Standard shipping takes 3-5 business days.",
                        metadata={"source": "shipping_policy.pdf", "page": 0},
                    )
                ]
            return []

        def _fake_rag_answer(prompt: str) -> AIMessage:
            if "30 days" in prompt:
                return AIMessage(content="Items can be returned within 30 days.")
            return AIMessage(content="Standard shipping takes 3 to 5 business days.")

        with patch("agent.nodes.retrieve_relevant_chunks", side_effect=_fake_retrieve):
            report = run_evaluation(
                classifier_model=_ClassifierWrapper(),
                rag_chat_model=RunnableLambda(_fake_rag_answer),
            )

        summary = report["summary"]
        self.assertEqual(summary["total_cases"], 8)
        self.assertEqual(summary["intent_classification_accuracy"], 1.0)
        self.assertEqual(summary["retrieval_relevance_rate"], 1.0)
        self.assertEqual(summary["tool_execution_success_rate"], 1.0)
        self.assertEqual(summary["answer_correctness_rate"], 1.0)
        self.assertGreaterEqual(summary["avg_latency_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
