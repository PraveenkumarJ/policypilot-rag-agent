"""`python -m policypilot.eval.run`: score the agent on eval/dataset.jsonl.

Writes eval/results/<timestamp>.json (per-question scores) and eval/results/summary.md.
When LangSmith tracing is enabled, every run carries the tag and metadata
`eval_run=<timestamp>`, so the 30 traces can be grouped.
"""

import argparse
import json
import statistics
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from deepeval.test_case import LLMTestCase

from policypilot.agent.graph import AgentRun
from policypilot.config import Settings, get_settings
from policypilot.eval.metrics import CitationAccuracy

AskFn = Callable[[str, dict], AgentRun]
FaithfulnessFn = Callable[[str, str, list[str]], float]

TARGETS = {
    "mean_faithfulness": (">=", 0.85),
    "mean_citation_accuracy": (">=", 0.75),
    "refusal_rate": ("==", 1.0),
    "false_refusal_rate": ("<=", 0.10),
}


def load_dataset(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def deepeval_faithfulness(settings: Settings) -> FaithfulnessFn:
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.models import GPTModel

    judge = GPTModel(
        model=settings.eval_judge_model, api_key=settings.openai_api_key, temperature=0
    )

    def score(question: str, answer: str, retrieval_context: list[str]) -> float:
        metric = FaithfulnessMetric(model=judge, async_mode=False, include_reason=False)
        case = LLMTestCase(
            input=question, actual_output=answer, retrieval_context=retrieval_context
        )
        return float(metric.measure(case))

    return score


def evaluate(dataset: list[dict], ask: AskFn, faithfulness: FaithfulnessFn, run_id: str) -> dict:
    rows = []
    for entry in dataset:
        config = {
            "run_name": f"eval-{entry['id']}",
            "tags": [f"eval_run={run_id}"],
            "metadata": {
                "eval_run": run_id,
                "question_id": entry["id"],
                "category": entry["category"],
            },
        }
        run = ask(entry["question"], config)
        r = run.result
        cited = [c.chunk_id for c in r.citations]
        row = {
            "id": entry["id"],
            "category": entry["category"],
            "question": entry["question"],
            "answer": r.answer,
            "refused": r.refused,
            "refusal_reason": r.refusal_reason,
            "cited_ids": cited,
            "retrieved_ids": [c.chunk_id for c in run.retrieved],
        }
        if entry["category"] == "answerable":
            gold = entry["gold_chunk_ids"]
            metric = CitationAccuracy()
            metric.measure(
                LLMTestCase(
                    input=entry["question"],
                    actual_output=r.answer,
                    metadata={"cited_ids": cited, "gold_ids": gold, "refused": r.refused},
                )
            )
            context = [c.index_text for c in run.retrieved]
            row |= {
                "gold_ids": gold,
                "citation_precision": metric.precision,
                "citation_recall": metric.recall,
                "citation_accuracy": metric.score,
                "faithfulness": 0.0
                if r.refused
                else faithfulness(entry["question"], r.answer, context),
            }
        else:
            row["refusal_correct"] = r.refused
        rows.append(row)
        print(f"{entry['id']}: refused={r.refused} cited={cited}", flush=True)
    return {"run_id": run_id, "summary": summarize(rows), "results": rows}


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["category"] == "answerable"]
    oos = [r for r in rows if r["category"] == "out_of_scope"]

    def mean(values):
        return round(statistics.fmean(values), 4) if values else None

    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "out_of_scope": len(oos),
        "mean_faithfulness": mean([r["faithfulness"] for r in answerable]),
        "mean_citation_accuracy": mean([r["citation_accuracy"] for r in answerable]),
        "refusal_rate": mean([1.0 if r["refused"] else 0.0 for r in oos]),
        "false_refusal_rate": mean([1.0 if r["refused"] else 0.0 for r in answerable]),
    }


def meets(value: float | None, op: str, target: float) -> bool:
    if value is None:
        return False
    return {">=": value >= target, "<=": value <= target, "==": value == target}[op]


def render_summary(report: dict, settings: Settings) -> str:
    s = report["summary"]
    lines = [
        "# PolicyPilot evaluation summary",
        "",
        f"- Run: `{report['run_id']}`",
        f"- Questions: {s['questions']} ({s['answerable']} answerable, "
        f"{s['out_of_scope']} out of scope)",
        f"- Chat model: `{settings.chat_model}`; "
        f"judge: `{settings.eval_judge_model}` (temperature 0)",
        f"- Relevance threshold: {settings.relevance_threshold}",
        "",
        "| Metric | Value | Target | Met |",
        "| --- | --- | --- | --- |",
    ]
    labels = {
        "mean_faithfulness": "Mean faithfulness",
        "mean_citation_accuracy": "Mean citation accuracy (F1)",
        "refusal_rate": "Out-of-scope refusal rate",
        "false_refusal_rate": "False-refusal rate",
    }
    for key, (op, target) in TARGETS.items():
        value = s[key]
        shown = "n/a" if value is None else f"{value:.3f}"
        met = "yes" if meets(value, op, target) else "no"
        lines.append(f"| {labels[key]} | {shown} | {op} {target} | {met} |")
    failures = [
        r
        for r in report["results"]
        if (r["category"] == "answerable" and (r["refused"] or r["citation_accuracy"] < 1.0))
        or (r["category"] == "out_of_scope" and not r["refused"])
    ]
    if failures:
        lines += [
            "",
            "## Questions below full marks",
            "",
            "| ID | Category | Refused | Cited | Gold |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in failures:
            cited = ", ".join(r["cited_ids"]) or "-"
            gold = ", ".join(r.get("gold_ids", [])) or "-"
            lines.append(f"| {r['id']} | {r['category']} | {r['refused']} | {cited} | {gold} |")
    return "\n".join(lines) + "\n"


def write_report(report: dict, settings: Settings, results_dir: Path) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{report['run_id']}.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    summary_path = results_dir / "summary.md"
    summary_path.write_text(render_summary(report, settings))
    return json_path, summary_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="only run the first N questions")
    args = parser.parse_args(argv)

    from langchain_core.tracers.langchain import wait_for_all_tracers

    from policypilot.agent.factory import build_policy_agent
    from policypilot.agent.graph import run_graph

    settings = get_settings()
    graph = build_policy_agent(settings)
    dataset = load_dataset(settings.eval_dataset_path)[: args.limit]
    run_id = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    report = evaluate(
        dataset, lambda q, cfg: run_graph(graph, q, cfg), deepeval_faithfulness(settings), run_id
    )
    json_path, summary_path = write_report(report, settings, settings.eval_results_dir)
    wait_for_all_tracers()
    print(f"\nWrote {json_path} and {summary_path}\n")
    print(summary_path.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
