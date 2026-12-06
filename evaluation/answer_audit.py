"""Report strict format and numeric correctness separately, with abstention.

This bounded parser reads only the final asserted answer. It never searches the
reasoning for the gold number or fixes arithmetic. Unrecoverable answers remain
unresolved and require an explicit, separately recorded adjudication.
"""

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from evaluation.gsm8k_protocol import NUMBER, parse_answer


def recover_numeric(text):
    strict = parse_answer(text)
    if strict is not None:
        return strict, "strict"
    lines = text.strip().splitlines()
    if not lines or "####" not in lines[-1]:
        return None, "unresolved-no-final-marker"
    claim = lines[-1].rsplit("####", 1)[1].strip()
    # Read the explicitly stated RHS, never compute an unevaluated expression.
    claim = claim.rsplit("=", 1)[-1].strip().strip("$ ")
    fraction = re.fullmatch(r"\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", claim)
    if fraction:
        numerator, denominator = map(Decimal, fraction.groups())
        if denominator:
            return numerator / denominator, "final-latex-fraction"
        return None, "unresolved-zero-denominator"
    # Units cannot contain digits/operators; this prevents extracting an
    # incidental leading number from an expression such as '3 + 1.5'.
    unit = re.fullmatch(r"([+-]?[\d,]+(?:\.\d+)?)\s+([A-Za-z][A-Za-z ]*)\.?", claim)
    if unit:
        claim = unit.group(1)
    if NUMBER.fullmatch(claim):
        try:
            return Decimal(claim.replace(",", "")), "final-explicit-number"
        except InvalidOperation:
            pass
    return None, "unresolved-final-claim"


def audit_rows(rows, adjudications=None):
    adjudications = adjudications or {}
    used, no_final_answers = set(), 0
    counts = {
        k: 0
        for k in (
            "compliant_correct",
            "compliant_incorrect",
            "noncompliant_correct",
            "noncompliant_incorrect",
            "unresolved",
        )
    }
    annotations, categories = [], {}
    for row in rows:
        if row["id"] in categories:
            raise ValueError("Duplicate evaluation ID")
        strict = parse_answer(row["completion"])
        numeric, method = recover_numeric(row["completion"])
        gold = Decimal(row["gold"])
        valid = strict is not None
        no_answer = False
        if row["id"] in adjudications:
            decision = adjudications[row["id"]]
            if valid or numeric is not None or not decision.get("reason"):
                raise ValueError(
                    "Adjudication may only resolve an unresolved answer, with a reason"
                )
            used.add(row["id"])
            if decision["kind"] == "numeric":
                numeric = Fraction(decision["numeric"])
                method = "adjudicated-final-number"
            elif decision["kind"] == "no_final_answer":
                no_answer = True
                no_final_answers += 1
                method = "adjudicated-no-final-answer"
            else:
                raise ValueError("Unknown adjudication kind")
        if no_answer:
            category = "noncompliant_incorrect"
        elif numeric is None:
            category = "unresolved"
        else:
            category = ("compliant_" if valid else "noncompliant_") + (
                "correct" if numeric == gold else "incorrect"
            )
        if bool(row["valid"]) != valid or bool(row["correct"]) != (
            valid and strict == gold
        ):
            raise ValueError(f"Persisted strict score disagrees for ID {row['id']}")
        counts[category] += 1
        categories[row["id"]] = category
        if not valid:
            annotations.append(
                {
                    "id": row["id"],
                    "final_line": row["completion"].strip().splitlines()[-1]
                    if row["completion"].strip()
                    else "",
                    "numeric": None if numeric is None else str(numeric),
                    "gold": str(gold),
                    "method": method,
                    "category": category,
                    **(
                        {"adjudication": adjudications[row["id"]]}
                        if row["id"] in used
                        else {}
                    ),
                }
            )
    if used != set(adjudications):
        raise ValueError("Adjudication contains IDs outside the evaluation")
    return {
        "n": len(rows),
        "counts": counts,
        "format_compliant": counts["compliant_correct"] + counts["compliant_incorrect"],
        "numeric_correct": counts["compliant_correct"] + counts["noncompliant_correct"],
        "numeric_accuracy_is_complete": counts["unresolved"] == 0,
        "no_final_answer": no_final_answers,
        "annotations": annotations,
        "categories": categories,
    }


def paired_audit(before, after, adjudications=None):
    if not before or [(r["id"], r["gold"]) for r in before] != [
        (r["id"], r["gold"]) for r in after
    ]:
        raise ValueError("Expected nonempty paired IDs and gold answers")
    adjudications = adjudications or {}
    a = audit_rows(before, adjudications.get("before"))
    b = audit_rows(after, adjudications.get("after"))
    keys = list(a["counts"])
    transitions = {x: {y: 0 for y in keys} for x in keys}
    for row in before:
        transitions[a["categories"][row["id"]]][b["categories"][row["id"]]] += 1
    return {
        "method": "bounded-final-assertion-v1; diagnostic only, training reward unchanged",
        "before": a,
        "after": b,
        "transitions": transitions,
    }
