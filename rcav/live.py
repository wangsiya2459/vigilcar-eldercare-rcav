"""Stationary laptop demonstration and replaceable camera/audio adapters."""

import base64
import json
import math
import os
import platform
import subprocess
import threading
import time

from .incident import JsonlLog, run_incident
from .policy import Speech, Vision, vision_from_keypoints
from .semantics import ChatParser


def classify_pose(points, width, height):
    """A simple stationary demo trigger. Original project posture logic can replace it."""
    def center(indices):
        values = [points[i] for i in indices if points[i][2] >= 0.45]
        if not values:
            return None
        return tuple(sum(p[i] for p in values) / len(values) for i in (0, 1))

    shoulders, hips = center((5, 6)), center((11, 12))
    if shoulders is None or hips is None or height <= 0:
        return "unknown"
    dx, dy = abs(shoulders[0] - hips[0]), abs(shoulders[1] - hips[1])
    if dx + dy < 5:
        return "unknown"
    angle = math.degrees(math.atan2(dx, dy))
    if angle >= 57 and width / height >= 1.12:
        return "lying"
    if angle <= 30 and height > 1.25 * width and shoulders[1] < hips[1]:
        return "upright"
    return "unknown"


class Camera:
    def __init__(self, source, weights, device, confidence):
        import cv2
        from ultralytics import YOLO

        self.cv2, self.model = cv2, YOLO(weights)
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(f"Cannot open camera/video stream: {source}")
        self.device, self.confidence = device, confidence
        self.quit = threading.Event()
        self.changed = threading.Condition()
        self.latest = Vision(time.monotonic(), device_ok=False)
        self.frame = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            since, tracked = None, ""
            while not self.quit.is_set():
                ok, image = self.capture.read()
                at = time.monotonic()
                if not ok:
                    self._publish(Vision(at, device_ok=False), None)
                    tracked, since = "", None
                    self.quit.wait(0.12)
                    continue
                result = self.model.track(
                    image, persist=True, tracker="bytetrack.yaml", verbose=False,
                    conf=self.confidence, device=self.device, imgsz=640,
                )[0]
                vision = Vision(at)
                if (result.boxes is not None and len(result.boxes) == 1 and
                        result.boxes.id is not None and result.keypoints is not None):
                    target = str(int(result.boxes.id[0].item()))
                    points = result.keypoints.data[0].cpu().tolist()
                    x1, y1, x2, y2 = result.boxes.xyxy[0].cpu().tolist()
                    posture = classify_pose(points, x2 - x1, y2 - y1)
                    if posture == "lying":
                        since = at if target != tracked or since is None else since
                    else:
                        since = None
                    tracked = target
                    vision = vision_from_keypoints(at, points, posture, at - since if since is not None else 0, target)
                else:
                    since = None
                self._publish(vision, result.plot())
        except Exception as exc:
            print(f"[VISION FAULT] {type(exc).__name__}: {exc}", flush=True)
            self._publish(Vision(time.monotonic(), device_ok=False), None)
        finally:
            self.capture.release()

    def _publish(self, vision, frame):
        with self.changed:
            self.latest, self.frame = vision, frame
            self.changed.notify_all()

    def next_view(self, timeout):
        with self.changed:
            previous = self.latest.at
            self.changed.wait_for(
                lambda: self.latest.at != previous or not self.thread.is_alive(), timeout
            )
            if time.monotonic() - self.latest.at > 2.5:
                return Vision(self.latest.at, device_ok=False)
            return self.latest

    def snapshot(self):
        with self.changed:
            return self.latest, self.frame

    def close(self):
        self.quit.set()
        self.thread.join(timeout=1.0)


def speak_windows(text, timeout):
    escaped = text.replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Speech;"
        "$s=[System.Speech.Synthesis.SpeechSynthesizer]::new();"
        "try {$s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::NotSet,"
        "[System.Speech.Synthesis.VoiceAge]::NotSet,0,"
        "[System.Globalization.CultureInfo]'zh-CN')}catch{};"
        f"$s.Speak('{escaped}');$s.Dispose()"
    )
    cmd = base64.b64encode(script.encode("utf-16-le")).decode()
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-EncodedCommand", cmd], check=True,
        timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


class WhisperInput:
    def __init__(self, model, language, input_device, tts):
        import sounddevice as sd
        from faster_whisper import WhisperModel

        self.sd, self.language, self.input_device = sd, language, input_device
        self.model = WhisperModel(model, device="cpu", compute_type="int8")
        self.tts = tts
        sd.check_input_settings(device=input_device, samplerate=16000, channels=1, dtype="float32")

    def __call__(self, prompt, timeout):
        deadline = time.monotonic() + timeout
        print(f"[PROMPT] {prompt}", flush=True)
        if self.tts:
            try:
                speak_windows(prompt, min(timeout * 0.60, 4))
            except (OSError, subprocess.SubprocessError):
                print("[TTS] playback unavailable; use the visible prompt", flush=True)
        seconds = min(3.2, deadline - time.monotonic() - 0.6)
        if seconds < 0.7:
            return Speech(time.monotonic(), status="silent")
        print("[MIC] recording", flush=True)
        samples = self.sd.rec(
            int(16000 * seconds), samplerate=16000, channels=1, dtype="float32",
            device=self.input_device, blocking=True,
        ).reshape(-1)
        segments, _ = self.model.transcribe(
            samples, language=self.language, beam_size=1, vad_filter=True,
            condition_on_previous_text=False,
        )
        speech = [segment for segment in segments if segment.text.strip()]
        if not speech:
            return Speech(time.monotonic())
        text = " ".join(segment.text.strip() for segment in speech)
        quality = sum(
            math.exp(min(seg.avg_logprob, 0)) * (1 - seg.no_speech_prob) for seg in speech
        ) / len(speech)
        return Speech(time.monotonic(), text, quality, status="heard")


def terminal_output(action, event_id, reason):
    labels = {
        "continue": "继续监测 / MONITOR", "alert": "现场求助 / HELP",
        "review": "请人工核查 / REVIEW", "fault": "设备故障，请人工接管 / FAULT",
    }
    print(f"\n{labels[action]}  {event_id}  {reason}", flush=True)
    if action != "continue":
        if platform.system() == "Windows":
            import winsound
            try:
                winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            except RuntimeError:
                print("\a", flush=True)
        else:
            print("\a", flush=True)


def run_live(args, cfg):
    source = int(args.camera) if args.camera.isdecimal() else args.camera
    tts = platform.system() == "Windows" and not args.no_tts
    voice = None
    if args.whisper:
        try:
            voice = WhisperInput(args.whisper, args.language, args.mic, tts)
        except Exception as exc:
            print(f"[AUDIO FAULT] {type(exc).__name__}: {exc}", flush=True)
    parser = None
    if args.llm_url:
        if not args.llm_model:
            raise ValueError("--llm-url requires --llm-model")
        parser = ChatParser(args.llm_url, args.llm_model, os.getenv("RCAV_LLM_KEY"))
    log = JsonlLog(args.log, args.log_transcript)
    camera = Camera(source, args.weights, args.device, args.confidence)
    cv2 = camera.cv2
    print("Space: manual concern | H: manual help | Q: quit", flush=True)
    latched, camera_fault, ready = False, False, time.monotonic() + 8
    try:
        while True:
            vision, frame = camera.snapshot()
            now = time.monotonic()
            usable = vision.device_ok and now - vision.at <= cfg.freshness
            if now >= ready and not usable and not camera_fault:
                terminal_output("fault", "camera", "camera_offline_or_stale")
                log({"event_id": "camera", "action": "fault", "reason": "camera_offline_or_stale"})
                camera_fault = True
            if usable:
                camera_fault = False
            if frame is None:
                import numpy as np
                frame = np.full((420, 680, 3), 240, dtype=np.uint8)
            display = frame.copy()
            label = f"{vision.posture}   Qv={vision.quality:.2f}   t={vision.abnormal_s:.1f}s"
            cv2.rectangle(display, (0, 0), (display.shape[1], 36), (25, 25, 25), -1)
            cv2.putText(display, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
            cv2.imshow("VigilCar RCAV | Space: test | H: help | Q: quit", display)
            key = cv2.waitKey(33) & 0xFF
            if key == ord("q"):
                return
            if usable and vision.posture == "upright" and vision.quality >= cfg.vision_min:
                latched = False
            automatic = (
                usable and vision.quality >= cfg.vision_min and vision.abnormal_s >= cfg.abnormal_seconds
                and not latched and not args.manual_only
            )
            if not (automatic or key in (32, ord("h"))):
                continue
            latched = True
            initial_speech = Speech(now, "我需要帮助", 1.0, status="heard") if key == ord("h") else None

            def write_trace(entry):
                log(entry)
                print(json.dumps({k: entry[k] for k in ("step", "action", "reason", "gaps", "scores")
                                  if k in entry}, ensure_ascii=False), flush=True)

            run_incident(
                cfg, initial=vision, observe=camera.next_view, listen=voice, log=write_trace,
                respond=terminal_output, initial_speech=initial_speech, parser=parser,
                speech_available=voice is not None,
            )
    finally:
        camera.close()
        cv2.destroyAllWindows()
