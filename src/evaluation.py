"""
RAG Evaluation: Faithfulness, Answer Relevance, Context Recall
Uses RAGAS framework for quantitative scoring.
"""

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from src.rag_pipeline import load_vectorstore, build_rag_chain, query


# ─── Sample Eval Set ───────────────────────────────────────────────────────────
EVAL_QUESTIONS = [
    "What are the main findings of the document?",
    "What methodology was used?",
    "What are the key conclusions?",
]

# Ground truths — fill these in for your actual docs
GROUND_TRUTHS = [
    ["The document presents findings on..."],
    ["The methodology involves..."],
    ["Key conclusions include..."],
]


def run_evaluation():
    vs    = load_vectorstore()
    chain = build_rag_chain(vs)

    results = {"question": [], "answer": [], "contexts": [], "ground_truth": []}

    for q, gt in zip(EVAL_QUESTIONS, GROUND_TRUTHS):
        out = query(chain, q)
        results["question"].append(q)
        results["answer"].append(out["answer"])
        results["contexts"].append([out["answer"]])  # simplified; use actual retrieved chunks
        results["ground_truth"].append(gt)

    dataset = Dataset.from_dict(results)
    scores  = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])

    print("\n── RAGAS Evaluation Scores ──")
    print(f"  Faithfulness      : {scores['faithfulness']:.3f}")
    print(f"  Answer Relevancy  : {scores['answer_relevancy']:.3f}")
    print(f"  Context Precision : {scores['context_precision']:.3f}")
    print(f"  Context Recall    : {scores['context_recall']:.3f}")
    return scores


if __name__ == "__main__":
    run_evaluation()
