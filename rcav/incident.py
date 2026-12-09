"""Bridge a bounded RCAV incident to an existing vision, voice and alert stack."""

import json
import queue
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .policy import PROMPTS, TERMINAL, Decision, Speech, Vision, decide
from .semantics import interpret


def bounded(callback, timeout, *args):
    """Bound a single adapter invocation even when its device call stalls."""
    if timeout <= 0:
        raise TimeoutError("No time remaining")
    result = queue.Queue(maxsize=1)

    def invoke():
        try:
            result.put((True, callback(*args, timeout)))
        except Exception as error:
            result.put((False, error))

    threading.Thread(target=invoke, daemon=True).start()
    try:
        ok, value = result.get(timeout=timeout)
    except queue.Empty as error:
        raise TimeoutError("Adapter exceeded its time allowance") from error
    if not ok:
        raise value
    return value


class JsonlLog:
    def __init__(self, path, include_transcript=False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.include_transcript = include_transcript
        self.lock = threading.Lock()

    def __call__(self, entry):
        entry = dict(entry)
        if not self.include_transcript:
            entry.pop("transcript", None)
        line = json.dumps(entry, ensure_ascii=False, allow_nan=False)
        with self.lock, self.path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")


def run_incident(cfg, *, initial, observe, listen, log, respond, initial_speech=None,
                 parser=None, now=time.monotonic, speech_available=True, profile="rcav"):
    """Return the terminal Decision. Hardware effects are owned by the caller.

    observe(seconds) -> Vision, listen(prompt, seconds) -> Speech.
    Both must use the same monotonic clock and return before their allowance.
    respond(action, incident_id, reason) handles local annunciation/terminal UI.
    """
    if profile == "no_fallback":
        raise ValueError("No-fallback ablation is restricted to replay")
    started, event_id = now(), uuid.uuid4().hex[:12]
    vision = initial
    speech = initial_speech or Speech(started, device_ok=speech_available, status="unasked")
    history = []
    known_meaning = None
    while True:
        if known_meaning is None:
            parsing_time = min(1.0, cfg.deadline - (now() - started))
            safe_parser = None
            if parser and parsing_time > 0 and profile not in {"vision", "legacy_proxy"}:
                def safe_parser(text, timeout):
                    return bounded(parser, timeout, text)
            known_meaning = interpret(
                speech.text if speech.status == "heard" and speech.quality >= cfg.speech_min else "",
                safe_parser, parsing_time,
            )
        timestamp = now()
        elapsed = timestamp - started
        decision = decide(
            cfg, vision, speech, known_meaning, timestamp, elapsed, history, profile, initial.target
        )
        entry = {
            "event_id": event_id, "elapsed_s": round(elapsed, 3), "profile": profile,
            "step": len(history), "vision": asdict(vision),
            "speech": {"status": speech.status, "device_ok": speech.device_ok, "quality": speech.quality},
            "transcript": speech.text, "meaning": asdict(known_meaning), **asdict(decision),
        }
        # The terminal alert is attempted even if logging storage has failed.
        if decision.action in TERMINAL:
            try:
                respond(decision.action, event_id, decision.reason)
            finally:
                log(entry)
            return decision
        try:
            log(entry)
        except OSError:
            respond("review", event_id, "decision_log_unavailable")
            return Decision("review", "decision_log_unavailable", decision.gaps, decision.scores)
        history.append(decision.action)
        allowance = min(cfg.actions[decision.action]["seconds"], cfg.deadline - (now() - started))
        if decision.action == "reobserve":
            try:
                vision = bounded(observe, allowance)
                if not isinstance(vision, Vision):
                    raise TypeError("Expected Vision")
            except Exception:
                vision = Vision(now(), device_ok=False)
            continue
        try:
            # Refresh visual evidence separately on the next decision. Passing an
            # older sample preserves its original timestamp and makes staleness visible.
            speech = bounded(listen, allowance, PROMPTS[decision.action])
            if not isinstance(speech, Speech):
                raise TypeError("Expected Speech")
        except Exception:
            speech = Speech(now(), device_ok=False, status="fault")
        known_meaning = None
        if vision.device_ok and not (speech.status == "heard" and speech.quality >= cfg.speech_min
                                     and interpret(speech.text).intent == "help"):
            refresh_time = min(0.25, cfg.deadline - (now() - started))
            if refresh_time > 0:
                try:
                    latest = bounded(observe, refresh_time)
                    if isinstance(latest, Vision):
                        vision = latest
                except Exception:
                    pass
