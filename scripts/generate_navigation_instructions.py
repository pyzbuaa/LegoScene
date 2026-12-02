"""Generate VLNTube-style route and enhanced goal instructions with KIMI."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from legoscene.llm import OpenAIWrapper
from legoscene.navigation.instructions import generate_instructions, load_instruction_inputs
from legoscene.navigation.goal_instructions import generate_goal_instructions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output", required=True, help="New directory or matching run to resume")
    parser.add_argument("--llm-config", default="config/llm.json")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--feedback", help="Optional JSON mapping episode IDs to externally reviewed factual corrections")
    parser.add_argument("--episode-id", action="append", help="Generate only this episode; existing results are retained")
    args = parser.parse_args()
    if not 2 <= args.max_frames <= 30:
        parser.error("max-frames must be between 2 and 30")
    llm = OpenAIWrapper(args.llm_config)
    if not llm.model_name.lower().startswith("kimi"):
        parser.error("This stage requires the configured KIMI model")
    inputs = load_instruction_inputs(args.observations, args.tasks, args.max_frames, args.feedback)
    report = generate_instructions(inputs, llm, args.output, language=args.language,
                                   max_frames=args.max_frames, episode_ids=args.episode_id)
    print(f"[Instructions] {report['status']}: {report['counts']}", flush=True)
    goals = generate_goal_instructions(inputs, llm, args.output, language=args.language, episode_ids=args.episode_id)
    print(f"[Goal instructions] {goals['status']}: {goals['counts']}", flush=True)
    if report["counts"]["failed"] or goals["counts"]["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
