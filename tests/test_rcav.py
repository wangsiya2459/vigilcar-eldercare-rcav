import json
import tempfile
import time
import unittest
from pathlib import Path

from rcav.__main__ import SAMPLES
from rcav.incident import JsonlLog, bounded, run_incident
from rcav.policy import Config, Speech, Vision, decide, vision_from_keypoints
from rcav.replay import benchmark, replay
from rcav.semantics import interpret, local_meaning


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.cfg = Config.load()
        self.lying = Vision(4, "lying", 0.84, 2, True, True, "same")

    def test_confidence_uses_fixed_denominator(self):
        points = [(3, 3, 0.9)] * 17
        points[5] = (0, 0, 0.2)
        quality = vision_from_keypoints(0, points, "upright", 0, "ID").quality
        self.assertAlmostEqual(quality, 6.3 / 8)

    def test_negated_help_is_refusal(self):
        meaning = local_meaning("我不需要帮助")
        self.assertEqual(meaning.intent, "decline")
        self.assertTrue(meaning.explicit)

    def test_difficulty_cancels_clear_refusal(self):
        meaning = local_meaning("我没事，但是我起不来。")
        self.assertEqual(meaning.intent, "unknown")
        self.assertTrue(meaning.difficulty and meaning.conflict)

    def test_direct_help_overrides_expired_budget(self):
        voice = Speech(4, "救命", 0.9, status="heard")
        result = decide(self.cfg, self.lying, voice, local_meaning(voice.text), 4, 30, ())
        self.assertEqual((result.action, result.reason), ("alert", "explicit_help"))

    def test_low_quality_help_is_unknown(self):
        voice = Speech(4, "救命", 0.1, status="heard")
        result = decide(self.cfg, self.lying, voice, local_meaning(voice.text), 4, 0, ())
        self.assertEqual(result.action, "repeat_audio")

    def test_stale_and_wrong_target_do_not_close(self):
        voice = Speech(4, "我没事", 0.9, status="heard")
        for vision, owner in [
            (Vision(0, "upright", 0.9, visible=True, target="same"), "same"),
            (Vision(4, "upright", 0.9, visible=True, target="other"), "same"),
            (Vision(4, "upright", 0.3, visible=True, target="same"), "same"),
        ]:
            with self.subTest(vision=vision):
                result = decide(self.cfg, vision, voice, local_meaning(voice.text), 4, 0, (), initial_target=owner)
                self.assertNotEqual(result.action, "continue")

    def test_llm_cannot_cancel_event(self):
        result = interpret("先这样吧", lambda *_: {"intent": "decline", "difficulty": False, "conflict": False})
        self.assertEqual(result.intent, "unknown")
        self.assertFalse(result.explicit)

    def test_invalid_llm_schema_preserves_local_difficulty(self):
        result = interpret("我起不来", lambda *_: {"intent": "help", "difficulty": "true", "conflict": False})
        self.assertEqual(result.source, "rules_after_llm_failure")
        self.assertTrue(result.difficulty)

    def test_replay_all_twelve_fixture_dispositions(self):
        cases = json.loads(SAMPLES.read_text(encoding="utf-8"))["cases"]
        for case in cases:
            with self.subTest(case=case["id"]):
                result = replay(case, self.cfg, "rcav")
                self.assertIn(result["action"], case["expected"])
                self.assertLessEqual(result["rounds"], self.cfg.max_actions)

    def test_benchmark_csv_uses_all_profiles(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "evaluation.csv"
            rows = benchmark(SAMPLES, self.cfg, path)
            self.assertEqual(len(rows), 7)
            self.assertEqual(len(path.read_text(encoding="utf-8-sig").splitlines()), 85)

    def test_live_bridge_alerts_and_keeps_transcript_out_of_log(self):
        now = time.monotonic
        calls = []
        vision = Vision(now(), "lying", 0.85, 2, True, True, "T")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "log.jsonl"
            result = run_incident(
                self.cfg, initial=vision, observe=lambda _: vision,
                listen=lambda *_: Speech(now(), "我需要帮助", 0.95, status="heard"),
                log=JsonlLog(path), respond=lambda *args: calls.append(args),
            )
            log = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["action"] for r in log], ["ask_help", "alert"])
            self.assertTrue(all("transcript" not in row for row in log))
            self.assertEqual(result.action, "alert")
            self.assertEqual(len(calls), 1)

    def test_adapter_has_wall_clock_timeout(self):
        with self.assertRaises(TimeoutError):
            bounded(lambda _: time.sleep(0.2), 0.01)

    def test_eof_or_audio_error_routes_to_human(self):
        def failing(*_):
            raise OSError("Injected input device fault")
        calls = []
        now = time.monotonic
        result = run_incident(
            self.cfg, initial=Vision(now(), "lying", 0.88, 2, True, True, "a"),
            observe=lambda _: Vision(now(), device_ok=False), listen=failing,
            log=lambda _: None, respond=lambda a, *_: calls.append(a),
        )
        self.assertIn(result.action, {"review", "fault"})
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
