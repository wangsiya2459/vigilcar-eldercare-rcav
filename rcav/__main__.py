import argparse
import json
from pathlib import Path

from .policy import Config, PROFILES
from .replay import benchmark

SAMPLES = Path(__file__).resolve().parent.parent / "scenarios" / "smoke.json"


def main():
    parser = argparse.ArgumentParser(description="VigilCar RCAV")
    parser.add_argument("--config")
    commands = parser.add_subparsers(dest="mode", required=True)
    replay = commands.add_parser("replay")
    replay.add_argument("--scenarios", default=SAMPLES)
    replay.add_argument("--output", default="runs/replay.csv")
    replay.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    live = commands.add_parser("live")
    live.add_argument("--camera", default="0", help="USB index or an existing OpenCV-compatible camera stream")
    live.add_argument("--weights", default="yolo11n-pose.pt")
    live.add_argument("--device", default="cpu")
    live.add_argument("--confidence", type=float, default=0.35)
    live.add_argument("--whisper", help="Faster-Whisper model name or local model path")
    live.add_argument("--language", default="zh")
    live.add_argument("--mic", type=int)
    live.add_argument("--no-tts", action="store_true")
    live.add_argument("--manual-only", action="store_true")
    live.add_argument("--llm-url", help="Full optional Chat Completions URL")
    live.add_argument("--llm-model")
    live.add_argument("--log", default="runs/incidents.jsonl")
    live.add_argument("--log-transcript", action="store_true")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    if args.mode == "replay":
        print(json.dumps(benchmark(args.scenarios, cfg, args.output, args.profiles), indent=2))
    else:
        from .live import run_live
        try:
            run_live(args, cfg)
        except KeyboardInterrupt:
            return
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            parser.exit(1, f"Live startup/runtime error: {error}\n")


if __name__ == "__main__":
    main()
