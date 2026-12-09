"""Branch-specific offline replay and scenario-level CSV scoring."""

import csv
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from .policy import PROFILES, TERMINAL, Speech, Vision, decide
from .semantics import interpret


def replay(case, cfg, profile, parser=None):
    now = 0.0
    vision = Vision(at=now, **case["vision"])
    speech = Speech(at=now, **case.get("speech", {"status": "unasked"}))
    initial_target = vision.target
    history, trace = [], []
    if parser is None and case.get("llm_offline"):
        def parser(text, timeout):
            raise OSError("Injected semantic outage")
    elif parser is None and case.get("semantics"):
        def parser(text, timeout):
            return case["semantics"][text]
    while True:
        meaning = interpret(
            speech.text, parser if profile not in {"vision", "legacy_proxy"} else None
        )
        fault = not (vision.device_ok and speech.device_ok) or meaning.source == "rules_after_llm_failure"
        if profile == "no_fallback" and fault and not meaning.explicit:
            return {"action": "unresolved", "seconds": now, "rounds": len(history), "trace": trace}
        decision = decide(
            cfg, vision, speech, meaning, now, now, history, profile, initial_target,
            case.get("concern", True),
        )
        trace.append({"time": now, **asdict(decision)})
        if decision.action in TERMINAL:
            return {"action": decision.action, "seconds": now, "rounds": len(history), "trace": trace}
        action = decision.action
        history.append(action)
        outcome = case.get("actions", {}).get(action)
        if outcome is None:
            raise ValueError(f"{case['id']}: missing branch outcome for {action}")
        delay = float(outcome["seconds"])
        if not 0 < delay <= cfg.actions[action]["seconds"]:
            raise ValueError(f"{case['id']}: invalid duration for {action}")
        now = round(now + delay, 6)
        if "vision" in outcome:
            vision = replace(vision, at=now, **outcome["vision"])
        if "speech" in outcome:
            speech = Speech(at=now, **outcome["speech"])


def calculate(rows):
    actions = Counter(row["decision"] for row in rows)
    positives = [r for r in rows if r["needs_help"]]
    negatives = [r for r in rows if not r["needs_help"]]
    misses = sum(r["decision"] not in {"alert", "review", "fault"} for r in positives)
    false_alerts = sum(r["decision"] == "alert" for r in negatives)
    faults = [r for r in rows if r["fault_case"]]
    return {
        "n": len(rows), "help_misses": [misses, len(positives)],
        "false_alerts": [false_alerts, len(negatives)],
        "human_reviews": [actions["review"], len(rows)], "response_counts": dict(actions),
        "mean_rounds": round(sum(r["rounds"] for r in rows) / len(rows), 3),
        "mean_replay_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 3),
        "fault_exact": [sum(r["correct"] for r in faults), len(faults)],
        "help_direct_alerts": [sum(r["decision"] == "alert" for r in positives), len(positives)],
        "exact_disposition": [sum(r["correct"] for r in rows), len(rows)],
    }


def benchmark(path, cfg, output, profiles=PROFILES):
    """Cached LLM output is shared by fixed and dynamic policies."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    cases = data["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Cases must be nonempty and use unique IDs")
    rows = []
    for profile in profiles:
        for case in cases:
            result = replay(case, cfg, profile)
            rows.append({
                "dataset": data["label"], "profile": profile, "case": case["id"],
                "needs_help": case["needs_help"], "fault_case": case.get("fault_case", False),
                "expected": case["expected"], "decision": result["action"],
                "correct": result["action"] in case["expected"], "rounds": result["rounds"],
                "seconds": result["seconds"], "trace": json.dumps(result["trace"], ensure_ascii=False),
            })
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {name: calculate([r for r in rows if r["profile"] == name]) for name in profiles}
