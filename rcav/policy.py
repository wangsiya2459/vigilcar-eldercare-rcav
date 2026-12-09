"""Evidence, auditable action ranking, and safety rules independent of any LLM."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

PROMPTS = {
    "ask_help": "您需要我通知工作人员吗？",
    "clarify": "您现在需要人工帮助吗？需要的话，请说‘我需要帮助’。",
    "repeat_audio": "我没有听清。请再说一次，您需要我通知工作人员吗？",
}
TERMINAL = {"continue", "alert", "review", "fault"}
PROFILES = ("vision", "legacy_proxy", "fixed_llm", "rcav", "no_quality", "no_cost", "no_fallback")


@dataclass(frozen=True)
class Vision:
    at: float
    posture: str = "unknown"
    quality: float = 0.0
    abnormal_s: float = 0.0
    device_ok: bool = True
    visible: bool = False
    target: str = ""


@dataclass(frozen=True)
class Speech:
    at: float
    text: str = ""
    quality: float = 0.0
    device_ok: bool = True
    status: str = "silent"


@dataclass(frozen=True)
class Meaning:
    intent: str = "unknown"
    difficulty: bool = False
    conflict: bool = False
    explicit: bool = False
    source: str = "rules"


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    gaps: dict
    scores: dict


def vision_from_keypoints(at, keypoints, posture, abnormal_s, target, min_conf=0.45):
    """COCO-17 rows in (pixel x, pixel y, confidence) order."""
    if len(keypoints) != 17:
        raise ValueError("Expected 17 COCO keypoints")
    relevant = [keypoints[index] for index in (5, 6, 11, 12, 13, 14, 15, 16)]
    valid = [
        point[2] for point in relevant
        if all(math.isfinite(value) for value in point) and min_conf <= point[2] <= 1
    ]
    quality = sum(valid) / len(relevant)
    return Vision(at, posture, quality, abnormal_s, True, True, str(target))


def fraction(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Quality must be finite")
    return min(1.0, max(0.0, value))


@dataclass(frozen=True)
class Config:
    deadline: float
    max_actions: int
    freshness: float
    vision_min: float
    speech_min: float
    abnormal_seconds: float
    cost_penalty: float
    weights: dict
    actions: dict

    @classmethod
    def load(cls, path=None):
        path = Path(path) if path else Path(__file__).with_name("config.json")
        cfg = cls(**json.loads(path.read_text(encoding="utf-8")))
        if any(not math.isfinite(value) or value <= 0 for value in
               (cfg.deadline, cfg.freshness, cfg.abnormal_seconds)):
            raise ValueError("Invalid time setting")
        if type(cfg.max_actions) is not int or not 1 <= cfg.max_actions <= 8:
            raise ValueError("Invalid action limit")
        if not all(0 < val <= 1 for val in (cfg.vision_min, cfg.speech_min)):
            raise ValueError("Invalid minimum quality")
        if not math.isfinite(cfg.cost_penalty) or cfg.cost_penalty < 0:
            raise ValueError("Invalid cost penalty")
        if set(cfg.weights) != {"vision", "audio", "intent"} or any(
            not math.isfinite(weight) or weight <= 0 for weight in cfg.weights.values()
        ):
            raise ValueError("Invalid gap weights")
        if set(cfg.actions) != {*PROMPTS, "reobserve"}:
            raise ValueError("Invalid action set")
        for item in cfg.actions.values():
            if not math.isfinite(item["seconds"]) or item["seconds"] <= 0 or not (
                len(item["resolves"]) == 3 and all(0 <= x <= 1 for x in item["resolves"])
            ):
                raise ValueError("Invalid action effectiveness or cost")
        return cfg


def decide(cfg, vision, speech, meaning, now, elapsed, history, profile="rcav",
           initial_target="", concern=True):
    """Choose one action using current evidence and a bounded incident budget."""
    if profile not in PROFILES:
        raise ValueError("Unknown profile")
    same_target = not initial_target or vision.target == initial_target
    fresh_v = 0 <= now - vision.at <= cfg.freshness
    fresh_s = 0 <= now - speech.at <= cfg.freshness
    vq = fraction(vision.quality) if vision.device_ok and vision.visible and fresh_v and same_target else 0
    aq = fraction(speech.quality) if speech.device_ok and fresh_s and speech.status == "heard" else 0
    quality_ablation = profile == "no_quality"
    visual_known = vq >= cfg.vision_min and vision.posture in {"upright", "lying"}
    audio_known = aq >= cfg.speech_min
    if quality_ablation:
        visual_known = bool(vq) and vision.posture in {"upright", "lying"}
        audio_known = bool(aq)
    if not audio_known:
        meaning = Meaning()
    abnormal = visual_known and vision.posture == "lying" and vision.abnormal_s >= cfg.abnormal_seconds
    recovered = visual_known and vision.posture == "upright"
    # Reliable, explicit refusals while evidence is still concerning remain open.
    mismatch = meaning.conflict or (meaning.intent == "decline" and not recovered)
    gaps = {
        "vision": 1 - (float(visual_known) if quality_ablation else vq) if visual_known else 1.0,
        "audio": 1 - (float(audio_known) if quality_ablation else aq) if audio_known else 1.0,
        "intent": float(meaning.intent == "unknown" or mismatch or meaning.difficulty),
    }
    def result(action, reason, scores=None):
        return Decision(action, reason, gaps, scores or {})

    if profile == "vision":
        return result("alert" if abnormal else "continue", "visual_only")
    if meaning.explicit and meaning.intent == "help":
        return result("alert", "explicit_help")
    if not vision.device_ok and not speech.device_ok:
        return result("fault", "both_sensors_unavailable")
    if history and history[-1] == "clarify" and meaning.difficulty:
        return result("review", "difficulty_persists")
    if recovered and meaning.intent == "decline" and meaning.explicit and not (
        meaning.difficulty or meaning.conflict
    ):
        return result("continue", "clear_refusal_and_recovery")
    if not concern and recovered and not (meaning.difficulty or meaning.conflict or meaning.intent == "help"):
        return result("continue", "no_open_incident")

    remaining = cfg.deadline - elapsed
    if remaining <= 0 or len(history) >= cfg.max_actions:
        return result("review", "verification_budget_exhausted")
    allowed = {}
    for action, params in cfg.actions.items():
        if params["seconds"] > remaining or action in history:
            continue
        if action == "reobserve" and not vision.device_ok:
            continue
        if action in PROMPTS and not speech.device_ok:
            continue
        if action == "clarify" and not (
            meaning.conflict or meaning.difficulty or meaning.source == "llm" or
            (abnormal and meaning.intent == "decline")
        ):
            continue
        if action == "repeat_audio" and (speech.status == "unasked" or audio_known):
            continue
        if action == "ask_help" and speech.status != "unasked" and (
            not audio_known or meaning.intent != "unknown"
        ):
            continue
        allowed[action] = params
    if not allowed:
        return result("review", "no_feasible_verification")
    if profile in {"fixed_llm", "legacy_proxy"}:
        order = ("ask_help", "repeat_audio", "clarify", "reobserve")
        return result(next(action for action in order if action in allowed), "fixed_sequence")
    scores = {}
    for action, params in allowed.items():
        value = sum(
            cfg.weights[gap] * gaps[gap] * resolution
            for gap, resolution in zip(("vision", "audio", "intent"), params["resolves"])
        )
        penalty = 0 if profile == "no_cost" else cfg.cost_penalty * params["seconds"]
        scores[action] = round(value - penalty, 6)
    best = max(scores, key=scores.get)
    if scores[best] <= 0:
        return result("review", "low_value_of_remaining_actions", scores)
    return result(best, "highest_information_value", scores)
