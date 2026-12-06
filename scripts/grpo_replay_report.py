"""Summarize controlled replay gates without turning functional bounds into parity."""

import argparse
import json
from pathlib import Path

from evaluation.artifacts import file_hash


def read_case(path):
    result = json.loads((path / "result.json").read_text())
    criteria = json.loads((path / "criteria.json").read_text())
    steps = [json.loads(p.read_text()) for p in sorted(path.glob("step-*.json"))]
    if len(steps) != criteria["steps"] or [r["step"] for r in steps] != list(
        range(1, len(steps) + 1)
    ):
        raise ValueError("Incomplete controlled replay")
    if not result["source_unchanged"]:
        raise ValueError("Replay source changed during execution")
    return result, criteria, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", required=True)
    parser.add_argument("--constant", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    paths = {"Warmup25": Path(args.warmup), "Constant LR": Path(args.constant)}
    cases = {name: read_case(path) for name, path in paths.items()}
    a, b = [value[1] for value in cases.values()]
    for key in (
        "initial_adapter_sha256",
        "rollouts_sha256",
        "strict_tolerances",
        "functional_limits",
        "lr",
        "steps",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Replay cases differ beyond schedule: {key}")
    tables, summary = [], {}
    for name, (result, _criteria, steps) in cases.items():
        table = [
            f"### {name}",
            "",
            "| Step | LR | Loss abs error | Probe logp max error | Raw gradient relative L2 | Parameter max error | Parameter RMS | Failed parameter coordinates | Update relative L2 | Strict / functional |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for row in steps:
            c = row["comparisons"]
            table.append(
                f"| {row['step']} | {row['lr']:.2g} | {c['loss']['max_abs_error']:.3g} | {c['probe']['max_abs_error']:.3g} | {c['raw']['relative_l2']:.3g} | {c['parameter']['max_abs_error']:.3g} | {c['parameter']['rms_error']:.3g} | {c['parameter']['failed_elements']} | {c['update']['relative_l2']:.3g} | {row['strict_passed']} / {row['functional_passed']} |"
            )
        tables.extend(table + [""])
        maxima = {
            kind: {
                metric: max(r["comparisons"][kind][metric] for r in steps)
                for metric in (
                    "max_abs_error",
                    "rms_error",
                    "relative_l2",
                    "failed_elements",
                )
            }
            for kind in steps[0]["comparisons"]
        }
        first_nonzero = next(
            r for r in steps if r["comparisons"]["parameter"]["max_abs_error"] > 0
        )
        summary[name] = {
            "completed_steps": len(steps),
            "strict_passed": result["strict_passed"],
            "functional_passed": result["functional_passed"],
            "strict_failed_steps": result["strict_failed_steps"],
            "functional_failed_steps": result["functional_failed_steps"],
            "maxima": maxima,
            "final_comparisons": steps[-1]["comparisons"],
            "parameter_max_error_first_nonzero_step": first_nonzero["step"],
            "parameter_max_error_final_over_first_nonzero": steps[-1]["comparisons"][
                "parameter"
            ]["max_abs_error"]
            / first_nonzero["comparisons"]["parameter"]["max_abs_error"],
            "failed_check_kinds": sorted(
                {
                    kind
                    for r in steps
                    for kind, stat in r["comparisons"].items()
                    if kind != "update" and not stat["strict_passed"]
                }
            ),
            "criteria_sha256": file_hash(paths[name] / "criteria.json"),
            "result_sha256": file_hash(paths[name] / "result.json"),
        }
    (output / "step-table.md").write_text("\n".join(tables), encoding="utf-8")
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("parameter", "max_abs_error", "Parameter max absolute error"),
        ("parameter", "rms_error", "Parameter RMS error"),
        ("update", "relative_l2", "Learned adapter update relative L2"),
        ("raw", "relative_l2", "Raw gradient relative L2"),
        ("probe", "max_abs_error", "Fixed-probe logprob max absolute error"),
        ("parameter", "failed_elements", "Parameter coordinates failing original gate"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for axis, (kind, metric, title) in zip(axes.flat, panels):
        for name, (_, _, steps) in cases.items():
            values = [r["comparisons"][kind][metric] for r in steps]
            axis.plot(range(1, len(steps) + 1), values, marker=".", label=name)
        axis.set(title=title, xlabel="Optimizer update")
        if metric != "failed_elements":
            axis.set_yscale("symlog", linthresh=1e-12)
        axis.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.suptitle(
        "Same initial weights and archived rollouts; independent old/ref caches; FP32"
    )
    fig.savefig(output / "replay-errors.png", dpi=180)
    plt.close(fig)
    # Zero-at-initialization steps make naive final/initial ratios undefined.
    print(
        json.dumps(
            {
                name: {
                    k: v
                    for k, v in value.items()
                    if k not in ("maxima", "final_comparisons")
                }
                for name, value in summary.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
