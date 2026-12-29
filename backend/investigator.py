"""ASFI 2.0 autonomous investigator (pure Python, no PyTorch needed).

Give it the per-line diagnoses of a log (the same `items` that /api/analyze-log builds) and it runs a
small, transparent investigation loop on its own:

    1. triage        split the log into classified failures and unclear lines
    2. cluster       group near-identical lines (numbers and IDs removed) to find recurring patterns
    3. patient zero  find the earliest failure
    4. correlate     link failure types that plausibly caused each other (cause -> effect cascade)
    5. hypothesize   rank root-cause candidates; upstream causes outrank their downstream symptoms
    6. verify        self-check the evidence and say how certain the conclusion is
    7. plan          draft a remediation plan in which every step needs a human decision

SAFETY: the agent only reads the log it was given. It never touches a real system. Plan steps start as
"pending", and "approving" one only records a DRY RUN in the audit log.
"""
import re
from collections import Counter, defaultdict
from datetime import datetime

from nlp_utils import KB

VERSION = "2.0"
MODE = "simulation"
NOTE = ("Simulation only: the investigator reads the log you gave it and never changes any system. "
        "Approving a step records a dry run in the audit log.")

SEVERITY_WEIGHT = {"critical": 1.0, "high": 0.75, "medium": 0.5, "low": 0.25}
SERVICE_RE = re.compile(r"\[([A-Za-z0-9_\-]+)\]")
TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")
REQ_RE = re.compile(r"\breq-\d+\b", re.I)
NUM_RE = re.compile(r"\d+(?:\.\d+)?")

# (cause, effect, why it is plausible). Only used when BOTH failure types appear and the cause shows up first.
CAUSAL_RULES = [
    ("resource_exhaustion", "timeout_latency", "Memory/GPU pressure slows or stalls inference, so requests time out"),
    ("resource_exhaustion", "tool_call_error", "Workers starved of memory fail or drop tool calls"),
    ("rate_limit_quota", "timeout_latency", "Retries and backoff after throttling add latency"),
    ("rate_limit_quota", "tool_call_error", "The provider rejects calls once the quota is hit, so tools fail"),
    ("config_auth_error", "tool_call_error", "Bad credentials or config make every tool or API call fail"),
    ("config_auth_error", "rag_retrieval_failure", "A wrong endpoint or key stops the retriever reaching the index"),
    ("config_auth_error", "rate_limit_quota", "A misconfigured client can retry in a loop and burn the quota"),
    ("rag_retrieval_failure", "hallucination", "Empty or irrelevant context makes the model guess"),
    ("data_drift", "hallucination", "Inputs far from the training distribution give unreliable answers"),
    ("data_drift", "rag_retrieval_failure", "Shifted inputs no longer match what the index was built for"),
    ("timeout_latency", "tool_call_error", "Slow dependencies exceed the agent's tool deadlines"),
    ("prompt_injection", "tool_call_error", "Injected instructions can trigger malformed or unexpected tool calls"),
]

# INFO/DEBUG lines without any failure wording are routine events. The classifier was only trained on
# failures, so it would otherwise force them into some failure category.
LEVEL_RE = re.compile(r"\b(INFO|DEBUG|TRACE|NOTICE)\b")
FAILURE_WORDS_RE = re.compile(
    r"error|fail|exception|timeout|timed out|denied|refused|exceeded|out of memory|oom|drift|invalid|"
    r"unauthori[sz]ed|forbidden|\b(?:4[0-9]{2}|5[0-9]{2})\b|too many|quota|rate limit|hallucinat|injection", re.I)

READ_ONLY_WORDS = ("check", "verify", "compare", "review", "monitor", "validate", "inspect", "track", "read ", "collect", "gather")


# ---------------------------------------------------------------- small helpers
def signature(text: str) -> str:
    """A line with timestamps, request IDs and numbers removed, so repeats of one event look identical."""
    t = TS_RE.sub("", text).lower()
    t = REQ_RE.sub("req-<id>", t)
    t = NUM_RE.sub("<n>", t)
    return re.sub(r"\s+", " ", t).strip(" -:")


def is_benign(text: str) -> bool:
    """True for routine INFO/DEBUG lines that contain no failure wording."""
    return bool(LEVEL_RE.search(text)) and not FAILURE_WORDS_RE.search(text)


def services_in(text: str) -> list[str]:
    return SERVICE_RE.findall(text)


def action_risk(text: str) -> tuple[str, str]:
    """(kind, risk). Read-only steps inspect; everything else would change something if it were real."""
    low = text.lower()
    if low.startswith(READ_ONLY_WORDS) and not any(w in low for w in ("restart", "rotate", "re-index", "retrain", "clean up", "scale")):
        return "read-only", "low"
    if any(w in low for w in ("restart", "rotate", "clean up", "delete", "shed load", "quarantine", "re-index", "retrain")):
        return "change", "high"
    return "change", "medium"


def _ts(item):
    return datetime.fromisoformat(item["ts"]) if item.get("ts") else None


def _tidy(item: dict, **extra) -> dict:
    return {"line_no": item["line_no"], "text": item["text"][:300], **extra}


# ---------------------------------------------------------------- the loop
def investigate(items: list[dict], name: str | None = None) -> dict:
    """items: [{line_no, text, label, title, severity, confidence, unknown, ts}] in file order."""
    trace: list[dict] = []

    def step(key, title, status, summary):
        trace.append({"step": len(trace) + 1, "key": key, "title": title, "status": status, "summary": summary})

    # 1. triage ------------------------------------------------------------
    benign = [i for i in items if is_benign(i["text"])]
    benign_ids = {i["line_no"] for i in benign}
    failures = [i for i in items if not i["unknown"] and i["line_no"] not in benign_ids]
    unknown = [i for i in items if i["unknown"] and i["line_no"] not in benign_ids]
    label_titles = {i["label"]: i["title"] for i in failures}
    step("triage", "Triage", "done",
         f"Read {len(items)} lines: {len(failures)} classified failures across {len(label_titles)} categories, "
         f"{len(unknown)} unclear lines, {len(benign)} routine INFO/DEBUG lines set aside.")

    stamped = bool(failures) and all(i.get("ts") for i in failures)
    order = (lambda i: (i["ts"], i["line_no"])) if stamped else (lambda i: (i["line_no"],))
    failures.sort(key=order)

    base = {
        "name": name or "pasted log", "version": VERSION, "mode": MODE, "note": NOTE,
        "summary": {
            "total": len(items), "failures": len(failures), "unknown": len(unknown), "benign": len(benign),
            "categories": len(label_titles),
            "services": sorted({s for i in items for s in services_in(i["text"])}),
            "ordering": "timestamps" if stamped else "line order",
            "window": {"start": failures[0]["ts"], "end": failures[-1]["ts"]} if stamped else None,
        },
    }

    if not failures:
        step("stop", "Stop", "warning", "Nothing could be classified, so there is nothing to investigate yet.")
        verification = {
            "checks": [{"name": "Enough classified failures", "passed": False, "detail": "0 classified failures"}],
            "certainty": "low", "score": 0.0, "needs_human": True,
            "gaps": ["Provide more log lines, or add labelled examples of this wording to datasets/custom_logs.csv and retrain."],
        }
        return {**base, "headline": "No classifiable failures found in this log.", "patient_zero": None,
                "signatures": [], "cascade": {"edges": [], "chains": []}, "hypotheses": [],
                "verification": verification,
                "plan": [_plan_item(0, None, "Collect more log lines around the time of the problem (read-only).")],
                "trace": trace}

    # 2. cluster ------------------------------------------------------------
    sigs: dict[str, dict] = {}
    for i in failures:
        s = sigs.setdefault(signature(i["text"]), {"count": 0, "label": i["label"], "example": i})
        s["count"] += 1
    signatures = sorted(
        ({"signature": k[:140], "count": v["count"], "label": v["label"], "title": label_titles[v["label"]],
          "example_line": v["example"]["line_no"]} for k, v in sigs.items()),
        key=lambda x: (-x["count"], x["example_line"]))[:8]
    repeats = sum(1 for s in signatures if s["count"] > 1)
    step("cluster", "Cluster repeated events", "done",
         f"{len(sigs)} distinct patterns; {repeats} of the top ones repeat. Most common: "
         f"\"{signatures[0]['signature'][:70]}\" x{signatures[0]['count']}.")

    # 3. patient zero -------------------------------------------------------
    pz = failures[0]
    patient_zero = _tidy(pz, label=pz["label"], title=pz["title"], ts=pz.get("ts"), severity=pz["severity"])
    step("patient_zero", "Find the first failure", "done",
         f"Earliest failure is line {pz['line_no']} ({pz['title']}), by {'timestamp' if stamped else 'line order'}.")

    # per-category facts
    stats: dict[str, dict] = {}
    for i in failures:
        s = stats.setdefault(i["label"], {
            "label": i["label"], "title": i["title"], "severity": i["severity"], "items": [], "first": i})
        s["items"].append(i)
    labels = list(stats)  # already in order of first appearance

    # 4. correlate ----------------------------------------------------------
    edges = []
    for cause, effect, why in CAUSAL_RULES:
        if cause in stats and effect in stats:
            c1, e1 = stats[cause]["first"], stats[effect]["first"]
            if order(c1) < order(e1):  # the cause must appear first
                lag = None
                if stamped:
                    lag = int((_ts(e1) - _ts(c1)).total_seconds())
                after = sum(1 for i in stats[effect]["items"] if order(i) > order(c1))
                shared = sorted(set(services_in(c1["text"])) & {s for i in stats[effect]["items"] for s in services_in(i["text"])})
                edges.append({
                    "cause": cause, "effect": effect, "cause_title": stats[cause]["title"],
                    "effect_title": stats[effect]["title"], "reason": why, "lag_seconds": lag,
                    "support": after, "shared_services": shared,
                })
    parents: dict[str, list[str]] = defaultdict(list)
    children: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        parents[e["effect"]].append(e["cause"])
        children[e["cause"]].append(e["effect"])

    def descendants(label, seen=None):
        seen = seen if seen is not None else set()
        for c in children.get(label, []):
            if c not in seen:
                seen.add(c)
                descendants(c, seen)
        return seen

    chains = []
    for root in [l for l in labels if l not in parents and children.get(l)]:
        def walk(path):
            nxt = [c for c in children.get(path[-1], []) if c not in path]
            if not nxt:
                chains.append(path)
            for c in nxt:
                walk(path + [c])
        walk([root])
    chains.sort(key=lambda c: -len(c))
    chains = chains[:4]
    step("correlate", "Correlate failure types", "done" if edges else "skipped",
         f"Found {len(edges)} plausible cause-and-effect link(s)." if edges
         else "No known cause-and-effect pattern links these categories; treating them as independent.")

    # 5. hypotheses ---------------------------------------------------------
    n_labels = len(labels)
    total_f = len(failures)
    # earliness uses the order in which each category first appears
    hyps = [(l, stats[l], len(stats[l]["items"]), sum(i["confidence"] for i in stats[l]["items"]) / len(stats[l]["items"]), descendants(l)) for l in labels]
    first_rank = {l: r for r, l in enumerate(sorted(labels, key=lambda l: order(stats[l]["first"])))}
    scored = []
    for l, s, n, conf, explains in hyps:
        earliness = 1.0 if n_labels == 1 else 1 - first_rank[l] / (n_labels - 1)
        explain_share = len(explains) / max(1, n_labels - 1)
        sev = SEVERITY_WEIGHT.get(s["severity"], 0.4)
        score = 0.30 * explain_share + 0.20 * earliness + 0.20 * sev + 0.15 * (n / total_f) + 0.15 * conf
        if parents.get(l):
            score *= 0.6  # a symptom of something upstream is a worse root-cause candidate
        scored.append((score, l, s, n, conf, explains))
    scored.sort(key=lambda x: (-x[0], first_rank[x[1]]))

    top_label = next((l for _, l, *_ in scored if not parents.get(l)), scored[0][1])
    hypotheses = []
    for rank, (score, l, s, n, conf, explains) in enumerate(scored, start=1):
        if parents.get(l):
            role = "downstream symptom"
        elif l == top_label:
            role = "probable root cause"
        else:
            role = "independent issue"
        first = s["first"]
        evidence = [_tidy(first, ts=first.get("ts"))]
        best = max(s["items"], key=lambda i: i["confidence"])
        if best["line_no"] != first["line_no"]:
            evidence.append(_tidy(best, ts=best.get("ts")))
        # unclear lines right after a failure of this type in the same service are probably its continuation
        context = []
        fl_services = set(services_in(first["text"]))
        for u in unknown:
            if 0 < u["line_no"] - first["line_no"] <= 2 and (not services_in(u["text"]) or set(services_in(u["text"])) & fl_services):
                context.append(_tidy(u))
        why = [f"First seen at line {first['line_no']}, number {first_rank[l] + 1} of {n_labels} categories to appear.",
               f"Occurs {n} time{'s' if n != 1 else ''} ({n / total_f * 100:.0f}% of classified failures).",
               f"Severity: {s['severity']}. Mean classifier confidence {conf * 100:.0f}%."]
        if explains:
            why.append("Can explain later failures: " + ", ".join(stats[x]["title"] for x in sorted(explains, key=lambda x: first_rank[x])) + ".")
        if parents.get(l):
            why.append("Probably caused by: " + ", ".join(stats[p]["title"] for p in parents[l]) + ".")
        hypotheses.append({
            "rank": rank, "label": l, "title": s["title"], "severity": s["severity"], "role": role,
            "score": round(score, 3), "confidence": round(conf, 3), "count": n, "first_line": first["line_no"],
            "explains": sorted(explains, key=lambda x: first_rank[x]), "evidence": evidence[:3], "context": context[:3],
            "why": why,
        })
    top = next(h for h in hypotheses if h["label"] == top_label)
    effects = [stats[x]["title"] for x in top["explains"]]
    headline = f"Probable root cause: {top['title']}"
    headline += f", which likely cascaded into {', '.join(effects)}." if effects else "."
    step("hypothesize", "Rank root-cause hypotheses", "done",
         f"{len(hypotheses)} hypothes{'is' if len(hypotheses) == 1 else 'es'} scored. Leading: {top['title']} (score {top['score']:.2f}).")

    # 6. verify -------------------------------------------------------------
    others = sorted((h["score"] for h in hypotheses if h["label"] != top_label), reverse=True)
    margin = top["score"] - others[0] if others else top["score"]
    mean_conf = sum(i["confidence"] for i in failures) / len(failures)
    unk_ratio = len(unknown) / max(1, len(items) - len(benign))
    checks = [
        {"name": "Enough classified failures", "passed": len(failures) >= 3, "detail": f"{len(failures)} classified (need at least 3)"},
        {"name": "Few unclear lines", "passed": unk_ratio <= 0.4, "detail": f"{unk_ratio * 100:.0f}% unclear (limit 40%)"},
        {"name": "Reliable ordering", "passed": stamped, "detail": "all failures have timestamps" if stamped else "no full timestamps, so line order was used"},
        {"name": "Classifier confident", "passed": mean_conf >= 0.7, "detail": f"mean confidence {mean_conf * 100:.0f}% (need 70%)"},
        {"name": "Clear leading hypothesis", "passed": margin >= 0.08, "detail": f"leads the next candidate by {margin:.2f} (need 0.08)"},
    ]
    passed = sum(c["passed"] for c in checks)
    vscore = passed / len(checks)
    certainty = "high" if vscore >= 0.8 else "medium" if vscore >= 0.6 else "low"
    gaps = []
    if not checks[0]["passed"]:
        gaps.append("Too few classified failures: collect a longer slice of the log around the incident.")
    if not checks[1]["passed"]:
        gaps.append("Many lines were not recognised: add labelled examples of your wording to datasets/custom_logs.csv and retrain.")
    if not checks[2]["passed"]:
        gaps.append("Add timestamps to the log lines so the order of events can be trusted.")
    if not checks[3]["passed"]:
        gaps.append("The classifier is unsure about many lines: read the evidence lines yourself before acting.")
    if not checks[4]["passed"]:
        gaps.append("Two explanations are nearly tied: look at metrics (CPU, memory, queue depth) to break the tie.")
    verification = {"checks": checks, "certainty": certainty, "score": round(vscore, 2),
                    "needs_human": certainty == "low", "gaps": gaps}
    step("verify", "Self-check the conclusion", "done" if certainty != "low" else "warning",
         f"{passed} of {len(checks)} checks passed, so certainty is {certainty}."
         + (" A human should review before acting." if certainty == "low" else ""))

    # 7. plan ---------------------------------------------------------------
    plan: list[dict] = []
    plan.append(_plan_item(len(plan), top_label, f"Review the first failure at line {pz['line_no']} and the evidence lines for {top['title']} (read-only)."))
    seen = set()
    for h in [top] + [h for h in hypotheses if h["role"] != "downstream symptom" and h["label"] != top_label][:1]:
        for text in KB[h["label"]]["actions"]:
            if text not in seen:
                seen.add(text)
                plan.append(_plan_item(len(plan), h["label"], text))
    plan.sort(key=lambda p: (p["kind"] != "read-only", p["id"]))
    for n, p in enumerate(plan):
        p["id"] = n
    step("plan", "Draft remediation plan", "done",
         f"{len(plan)} steps ({sum(p['kind'] == 'read-only' for p in plan)} read-only, "
         f"{sum(p['kind'] == 'change' for p in plan)} would change something). Every step waits for a human decision.")

    return {**base, "headline": headline, "patient_zero": patient_zero, "signatures": signatures,
            "cascade": {"edges": edges, "chains": chains}, "hypotheses": hypotheses,
            "verification": verification, "plan": plan, "trace": trace}


def _plan_item(idx: int, label: str | None, text: str) -> dict:
    kind, risk = action_risk(text)
    return {"id": idx, "label": label, "text": text, "kind": kind, "risk": risk,
            "status": "pending", "decided_at": None, "dry_run": None}


def dry_run_message(action: dict) -> str:
    return (f"DRY RUN: would perform \"{action['text']}\" ({action['risk']} risk). "
            "No system was contacted or changed.")
