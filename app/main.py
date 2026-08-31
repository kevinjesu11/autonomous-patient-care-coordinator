"""CLI entry point.

    python -m app.main                          # runs the built-in sample case
    python -m app.main --case stroke
    python -m app.main --input "chest pain for two days" --patient-id P042
    python -m app.main --json                   # machine-readable output
"""

import argparse
import json
import sys

from app.config import CHAT_MODEL, EVALUATION_PASS_SCORE, MAX_ITERATIONS
from app.orchestrator.patient_care_orchestrator import PatientCareOrchestrator

SAMPLE_CASES = {
    "cardiac": (
        "I've had a heavy pressure in the centre of my chest for about two "
        "days. It gets worse when I walk up stairs and eases when I sit down. "
        "Yesterday it spread into my left arm and jaw and I broke out in a "
        "cold sweat. I'm 58, I smoke, and my father had a heart attack at 60."
    ),
    "stroke": (
        "About forty minutes ago the right side of my face suddenly drooped "
        "and my right arm went weak. My wife says my speech is slurred. It "
        "came on all at once while I was watching television."
    ),
    "respiratory": (
        "I've had a cough with green phlegm for five days, a fever, and I get "
        "breathless walking to the kitchen. My chest hurts on the right when "
        "I breathe in deeply."
    ),
    "routine": (
        "I've been feeling a bit more tired than usual for the last month or "
        "so. No pain, no fever, no weight loss. I sleep about six hours a "
        "night. I'd like to get it checked at some point."
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="patient-care-coordinator",
        description="Autonomous Patient Care Coordinator — multi-agent triage pipeline.",
    )

    parser.add_argument(
        "--case",
        choices=sorted(SAMPLE_CASES),
        default="cardiac",
        help="Run one of the built-in sample presentations.",
    )

    parser.add_argument(
        "--input",
        help="Free-text patient description. Overrides --case.",
    )

    parser.add_argument("--patient-id", default="P001")

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_ITERATIONS,
        help=f"Care plan refinement budget (default {MAX_ITERATIONS}).",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the final state as JSON instead of a report.",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the per-agent progress trace.",
    )

    return parser


def main(argv=None) -> int:
    # The model emits em-dashes; the default Windows console codepage mangles
    # them. Reconfigure rather than stripping the characters from the output.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = build_parser().parse_args(argv)

    raw_input_text = args.input or SAMPLE_CASES[args.case]

    if not args.quiet and not args.as_json:
        print(
            f"\nAutonomous Patient Care Coordinator\n"
            f"model={CHAT_MODEL}  pass_score={EVALUATION_PASS_SCORE}  "
            f"max_iterations={args.max_iterations}\n"
        )
        print(f"Patient {args.patient_id}: {raw_input_text.strip()[:100]}...\n")

    orchestrator = PatientCareOrchestrator(
        max_iterations=args.max_iterations,
        verbose=not args.quiet and not args.as_json,
    )

    try:
        state = orchestrator.run(
            patient_id=args.patient_id,
            raw_input=raw_input_text,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(state.model_dump(), indent=2))
    else:
        print()
        print(state.as_report())

    # Non-zero exit if the plan never cleared the quality bar — useful in CI.
    passed = bool(state.evaluation_result and state.evaluation_result.passed)

    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
