"""ASFI 2.0 autonomous investigator: pure-Python tests (no PyTorch needed)."""
import pytest

import investigator as inv
from nlp_utils import KB


def make(lines):
    """lines: [(timestamp or None, label or None, text)] -> items shaped like /api/analyze-log output."""
    out = []
    for n, (ts, label, text) in enumerate(lines, start=1):
        key = label or "unknown"
        out.append({"line_no": n, "text": text, "label": key, "title": KB[key]["title"], "severity": KB[key]["severity"],
                    "confidence": 0.95 if label else 0.2, "unknown": label is None, "ts": ts})


    return out


def t(minute):
    return f"2026-11-01T09:{minute:02d}:00"


CASCADE = make([
    (t(0), None, "INFO [chat-api] request completed in 220 ms"),
    (t(4), "resource_exhaustion", "CRITICAL [worker] CUDA out of memory: tried to allocate 3.2 GiB"),
    (t(5), "resource_exhaustion", "CRITICAL [worker] CUDA out of memory: tried to allocate 4.2 GiB"),
    (t(8), "timeout_latency", "ERROR [chat-api] request timed out after 30 s"),
    (t(10), "timeout_latency", "ERROR [chat-api] request timed out after 31 s"),
    (t(17), "tool_call_error", "ERROR [agent-core] invalid arguments for tool sql_query"),
    (t(24), "rag_retrieval_failure", "ERROR [rag] vector search returned 0 results"),
    (t(26), "hallucination", "ERROR [summarizer] answer cites a source that does not exist"),
])


def test_signature_ignores_numbers_ids_and_timestamps():
    a = inv.signature("2026-11-01 09:04:00 ERROR [x] req-123 timed out after 30 s")
    b = inv.signature("2026-11-02 11:00:09 ERROR [x] req-9 timed out after 45 s")
    assert a == b


def test_root_cause_outranks_its_downstream_symptoms():
    r = inv.investigate(CASCADE, "t")
    top = r["hypotheses"][0]
    assert top["label"] == "resource_exhaustion" and top["role"] == "probable root cause"
    roles = {h["label"]: h["role"] for h in r["hypotheses"]}
    assert roles["timeout_latency"] == "downstream symptom"
    assert roles["hallucination"] == "downstream symptom"
    assert "Resource exhaustion" in r["headline"]


def test_cascade_chain_runs_cause_to_effect_in_order():
    r = inv.investigate(CASCADE)
    chains = r["cascade"]["chains"]
    assert ["resource_exhaustion", "timeout_latency", "tool_call_error"] in chains
    edge = next(e for e in r["cascade"]["edges"] if e["cause"] == "resource_exhaustion" and e["effect"] == "timeout_latency")
    assert edge["lag_seconds"] == 4 * 60


def test_effect_before_cause_is_not_linked():
    reversed_order = make([
        (t(1), "timeout_latency", "ERROR timed out"), (t(2), "timeout_latency", "ERROR timed out"),
        (t(5), "resource_exhaustion", "CRITICAL out of memory"),
    ])
    r = inv.investigate(reversed_order)
    assert r["cascade"]["edges"] == []


def test_patient_zero_is_earliest_failure_not_earliest_line():
    shuffled = make([
        (t(9), "timeout_latency", "ERROR timed out later"),
        (t(2), "resource_exhaustion", "CRITICAL out of memory earlier"),
        (t(5), "timeout_latency", "ERROR timed out"),
    ])
    r = inv.investigate(shuffled)
    assert r["patient_zero"]["label"] == "resource_exhaustion"
    assert r["summary"]["ordering"] == "timestamps"


def test_routine_info_lines_are_not_failures_even_if_the_classifier_labelled_them():
    items = make([
        (t(0), "config_auth_error", "INFO [chat-api] request completed in 220 ms"),   # misclassified benign line
        (t(1), "timeout_latency", "ERROR [chat-api] request timed out after 30 s"),
    ])
    r = inv.investigate(items)
    assert r["summary"]["benign"] == 1 and r["summary"]["failures"] == 1
    assert r["patient_zero"]["label"] == "timeout_latency"
    assert inv.is_benign("INFO health check ok")
    assert not inv.is_benign("INFO retrying after timeout")
    assert not inv.is_benign("ERROR something broke")


def test_without_timestamps_it_falls_back_to_line_order_and_flags_it():
    items = make([(None, "resource_exhaustion", "out of memory")] * 2 + [(None, "timeout_latency", "timed out")] * 2)
    r = inv.investigate(items)
    assert r["summary"]["ordering"] == "line order"
    check = next(c for c in r["verification"]["checks"] if c["name"] == "Reliable ordering")
    assert check["passed"] is False
    assert r["cascade"]["edges"][0]["lag_seconds"] is None


def test_no_failures_stops_early_and_asks_for_more_data():
    r = inv.investigate(make([(None, None, "Something went wrong")] * 4))
    assert r["hypotheses"] == [] and r["verification"]["certainty"] == "low" and r["verification"]["needs_human"]
    assert r["plan"][0]["kind"] == "read-only"


def test_low_certainty_when_evidence_is_thin():
    r = inv.investigate(make([(None, "timeout_latency", "timed out"), (None, None, "???"), (None, None, "???"), (None, None, "???")]))
    assert r["verification"]["certainty"] == "low" and r["verification"]["needs_human"]


def test_plan_steps_all_start_pending_and_read_only_comes_first():
    r = inv.investigate(CASCADE)
    plan = r["plan"]
    assert plan and all(p["status"] == "pending" and p["dry_run"] is None for p in plan)
    kinds = [p["kind"] for p in plan]
    assert kinds == sorted(kinds, key=lambda k: k != "read-only")
    assert [p["id"] for p in plan] == list(range(len(plan)))
    assert r["mode"] == "simulation"


@pytest.mark.parametrize("text,kind,risk", [
    ("Check queue depth and p95 latency", "read-only", "low"),
    ("Check queue depth and autoscale or shed load", "change", "high"),
    ("Collect more log lines around the time of the problem (read-only).", "read-only", "low"),
    ("Verify environment variables and config files at startup", "read-only", "low"),
    ("Reduce batch size or use a smaller / quantized model", "change", "medium"),
    ("Set container limits and restart policy; profile for leaks", "change", "high"),
    ("Rotate and re-check the API key / token", "change", "high"),
])
def test_action_risk_classification(text, kind, risk):
    assert inv.action_risk(text) == (kind, risk)


def test_every_hypothesis_has_evidence_and_scores_are_bounded():
    r = inv.investigate(CASCADE)
    for h in r["hypotheses"]:
        assert h["evidence"] and 0 <= h["score"] <= 1
    assert [h["rank"] for h in r["hypotheses"]] == list(range(1, len(r["hypotheses"]) + 1))


def test_trace_has_the_seven_steps_in_order():
    r = inv.investigate(CASCADE)
    assert [s["key"] for s in r["trace"]] == ["triage", "cluster", "patient_zero", "correlate", "hypothesize", "verify", "plan"]


def test_unclear_line_right_after_a_failure_is_attached_as_context():
    items = make([
        (t(1), "tool_call_error", "ERROR [agent-core] tool call failed"),
        (t(1), None, "[agent-core]   at json.loads line 4"),
        (t(2), "tool_call_error", "ERROR [agent-core] tool call failed again"),
        (t(3), "tool_call_error", "ERROR [agent-core] tool call failed once more"),
    ])
    r = inv.investigate(items)
    assert r["hypotheses"][0]["context"][0]["line_no"] == 2
