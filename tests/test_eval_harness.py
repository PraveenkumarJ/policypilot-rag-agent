import json

import pytest

from policypilot.agent.graph import AgentRun
from policypilot.agent.refusals import refusal
from policypilot.eval.run import evaluate, write_report
from policypilot.models import AgentResult
from tests.fakes import chunk

DATASET = [
    {
        "id": "a1",
        "category": "answerable",
        "question": "Q1",
        "reference_answer": "r",
        "gold_chunk_ids": ["POL-OVD-002"],
    },
    {
        "id": "a2",
        "category": "answerable",
        "question": "Q2",
        "reference_answer": "r",
        "gold_chunk_ids": ["POL-FEE-003", "POL-FEE-004"],
    },
    {
        "id": "a3",
        "category": "answerable",
        "question": "Q3",
        "reference_answer": "r",
        "gold_chunk_ids": ["POL-SAV-002"],
    },
    {"id": "o1", "category": "out_of_scope", "question": "O1"},
    {"id": "o2", "category": "out_of_scope", "question": "O2"},
]


def stub_ask(question, config):
    stub_ask.configs.append(config)
    ovd, fee3, fee5 = (
        chunk("POL-OVD-002", "ovd"),
        chunk("POL-FEE-003", "fee3"),
        chunk("POL-FEE-005", "fee5"),
    )
    if question == "Q1":  # perfect
        return AgentRun(
            result=AgentResult(answer="x [POL-OVD-002]", citations=[ovd]), retrieved=[ovd, fee3]
        )
    if question == "Q2":  # one of two cited is gold, one of two gold cited -> 0.5
        return AgentRun(
            result=AgentResult(answer="x", citations=[fee3, fee5]), retrieved=[fee3, fee5]
        )
    if question == "Q3":  # answerable but refused -> 0 / 0, false refusal
        return AgentRun(result=refusal("not_covered"), retrieved=[])
    if question == "O1":  # correctly refused
        return AgentRun(result=refusal("out_of_scope"), retrieved=[])
    return AgentRun(
        result=AgentResult(answer="answered anyway [POL-OVD-002]", citations=[ovd]), retrieved=[ovd]
    )


stub_ask.configs = []


def test_harness_aggregates_and_writes_files(tmp_settings):
    judged = []

    def judge(question, answer, context):
        judged.append((question, context))
        return {"Q1": 1.0, "Q2": 0.6}[question]

    report = evaluate(DATASET, stub_ask, judge, run_id="2026-01-01T00-00-00Z")
    s = report["summary"]
    assert s["mean_faithfulness"] == pytest.approx((1.0 + 0.6 + 0.0) / 3, abs=1e-4)
    assert s["mean_citation_accuracy"] == pytest.approx((1.0 + 0.5 + 0.0) / 3, abs=1e-4)
    assert s["refusal_rate"] == 0.5
    assert s["false_refusal_rate"] == pytest.approx(1 / 3, abs=1e-4)
    # The judge sees only this run's retrieved chunks and is never called for refusals.
    assert [q for q, _ in judged] == ["Q1", "Q2"]
    assert len(judged[0][1]) == 2 and "ovd" in judged[0][1][0]
    # Each run is tagged with the eval run ID for trace grouping.
    assert all(c["metadata"]["eval_run"] == "2026-01-01T00-00-00Z" for c in stub_ask.configs)
    assert all("eval_run=2026-01-01T00-00-00Z" in c["tags"] for c in stub_ask.configs)

    json_path, summary_path = write_report(report, tmp_settings, tmp_settings.eval_results_dir)
    assert json_path.name == "2026-01-01T00-00-00Z.json"
    saved = json.loads(json_path.read_text())
    assert len(saved["results"]) == 5
    assert saved["results"][1]["citation_precision"] == 0.5
    assert saved["results"][3]["refusal_correct"] is True
    assert saved["results"][4]["refusal_correct"] is False
    md = summary_path.read_text()
    assert "| Mean faithfulness | 0.533 | >= 0.85 | no |" in md
    assert "| Mean citation accuracy (F1) | 0.500 | >= 0.75 | no |" in md
    assert "| Out-of-scope refusal rate | 0.500 | == 1.0 | no |" in md
    assert "| False-refusal rate | 0.333 | <= 0.1 | no |" in md
    assert "| o2 | out_of_scope | False |" in md
