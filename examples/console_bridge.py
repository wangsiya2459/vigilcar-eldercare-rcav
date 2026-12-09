"""Exercise the exact integration API with a simulated R1 adapter."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rcav.incident import JsonlLog, run_incident
from rcav.policy import Config, Speech, Vision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("conflict", "occluded", "fault"), default="conflict")
    args = parser.parse_args()
    now = time.monotonic

    def visual(posture, quality, visible=True, device_ok=True):
        return Vision(now(), posture, quality, 2.0, device_ok, visible, "demo-resident")

    initial = visual("lying", 0.88)
    speech = Speech(now(), "我没事，但是我自己起不来", 0.90, status="heard")
    follow_up = "我需要帮助"
    if args.case == "occluded":
        initial = visual("unknown", 0.14, visible=False)
        speech = Speech(now(), "我没事", 0.90, status="heard")
    elif args.case == "fault":
        initial = visual("unknown", 0, visible=False, device_ok=False)
        speech = Speech(now(), device_ok=False, status="fault")

    def observe(timeout):
        print(f"[SIM] acquiring a new frame within {timeout:.2f}s")
        return visual("upright", 0.87) if args.case == "occluded" else initial

    def listen(prompt, timeout):
        print(f"[SIM] R1: {prompt} ({timeout:.1f}s)")
        return Speech(now(), follow_up, 0.92, status="heard")

    log = JsonlLog("runs/simulated_incident.jsonl")

    def trace(entry):
        log(entry)
        print(json.dumps({key: entry[key] for key in ("action", "reason", "gaps", "scores")}, ensure_ascii=False))

    run_incident(
        Config.load(), initial=initial, initial_speech=speech, observe=observe,
        listen=listen, log=trace,
        respond=lambda action, event_id, reason: print(f"[SIM] {event_id} {action}: {reason}"),
    )


if __name__ == "__main__":
    main()
