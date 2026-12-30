"""Summarize Offline move-conclusion stability evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path

from src.chess_camera.move_conclusion_evidence import (
    analyze_move_conclusion_record,
    move_conclusion_evidence_path,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare per-observation shadow conclusions with accepted "
            "Offline moves."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=move_conclusion_evidence_path(),
        help="Evidence directory (defaults to the application data path).",
    )
    arguments = parser.parse_args()

    records = sorted(
        path
        for path in arguments.root.iterdir()
        if path.is_dir() and (path / "manifest.json").is_file()
    ) if arguments.root.exists() else []
    agreement: Counter[int] = Counter()
    available: Counter[int] = Counter()
    stable_from: Counter[int | None] = Counter()
    outcomes: Counter[str] = Counter()
    unresolved_candidate_changes = 0
    reports: list[dict[str, object]] = []
    for record in records:
        report = analyze_move_conclusion_record(record)
        outcomes[report.outcome] += 1
        if report.outcome == "accepted":
            stable_from[report.stable_from_observation] += 1
        if (
            report.outcome == "unresolved"
            and len(set(report.live_uci_history)) > 1
        ):
            unresolved_candidate_changes += 1
        conclusions: list[dict[str, object]] = []
        for conclusion in report.conclusions:
            if report.outcome == "accepted":
                available[conclusion.observation] += 1
                if conclusion.agrees_with_accepted:
                    agreement[conclusion.observation] += 1
            conclusions.append(
                {
                    "observation": conclusion.observation,
                    "state": conclusion.state,
                    "uci": conclusion.uci,
                    "agrees_with_accepted": conclusion.agrees_with_accepted,
                }
            )
        reports.append(
            {
                "record": record.name,
                "outcome": report.outcome,
                "reason": report.reason,
                "accepted_uci": report.accepted_uci,
                "live_uci_history": list(report.live_uci_history),
                "stable_from_observation": report.stable_from_observation,
                "conclusions": conclusions,
            }
        )
    summary = {
        "records": len(records),
        "outcomes": dict(sorted(outcomes.items())),
        "unresolved_candidate_changes": unresolved_candidate_changes,
        "agreement_by_observation": {
            str(index): {
                "agreed": agreement[index],
                "available": available[index],
                "ratio": (
                    None
                    if available[index] == 0
                    else agreement[index] / available[index]
                ),
            }
            for index in sorted(available)
        },
        "stable_from_observation": {
            "none" if index is None else str(index): count
            for index, count in sorted(
                stable_from.items(),
                key=lambda item: (
                    item[0] is None,
                    0 if item[0] is None else item[0],
                ),
            )
        },
        "reports": reports,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
