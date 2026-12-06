"""Save the before/after format × numeric-correctness table and transitions."""

import argparse
import json
from pathlib import Path

from evaluation.answer_audit import paired_audit
from evaluation.artifacts import file_hash, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    report = paired_audit(read_jsonl(args.before), read_jsonl(args.after))
    report["source_sha256"] = {
        p: file_hash(p) for p in (args.before, args.after, "evaluation/answer_audit.py")
    }
    (output / "audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    keys = list(report["before"]["counts"])
    table = ["| Category | Before | After |", "|---|---:|---:|"]
    table.append(
        f"| Format compliant (total) | {report['before']['format_compliant']} | {report['after']['format_compliant']} |"
    )
    for key in keys:
        table.append(
            f"| {key} | {report['before']['counts'][key]} | {report['after']['counts'][key]} |"
        )
    table.append(
        f"| Numeric correct (resolved) | {report['before']['numeric_correct']} | {report['after']['numeric_correct']} |"
    )
    (output / "table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))


if __name__ == "__main__":
    main()
