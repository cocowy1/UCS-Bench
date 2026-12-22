#!/usr/bin/env python3
"""Zero-cost estimate of what a counting-question retrieval bypass would do.

    python tools/estimate_count_bypass.py \\
        --base 'ucsbench_output/full2026/final_debias_s*.json' \\
        --fair 'ucsbench_output/full2026/aliasfix_potpan_debias_s*.json'

A bypass serves every counting question the way ``zero_retrieval`` counting
questions are already served (recent anchors + temporal backbone + CLIP fill,
no graph keyframes, no appearance windows). The report has

1. how many dataset COUNT questions the parser's ``wants_count`` gate catches,
2. COUNT accuracy in ``--base`` split by what retrieval gave the VLM, before
   and after the letter debias. Zero-retrieval questions are the ones whose
   object class the graph does not hold, so that split is selection-biased;
3. the same rows paired against ``--uniform``, a run of the same questions with
   uniform frames and no retrieval, which shows how much of split 2 is the
   questions being harder rather than the retrieval helping;
4. ``--fair`` against ``--base`` paired on qid, overall and by qtype.

Split 2 did not predict what the bypass does. Run on all 2245 counting
questions (countbypass_count, 2026-12-17), the matched questions did not move
up to the zero-retrieval level: before any debias 36.26% -> 35.68%, and split 3
only shows the two populations to be equally hard *before* the debias. The gap
in split 2 comes from how differently they take the letter debias, not from the
retrieval they were given. Read this report as a description of a finished run,
not as a gain estimate.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLS))
sys.path.insert(0, str(_TOOLS.parent))

from compare_qa_results import load_details, mcnemar_p, table  # noqa: E402

UNIFORM_GLOBS = [
    "ucsbench_output/geomfix2026/uniform128_[0-3].json",
    "ucsbench_output/uniform_full/uniform128_rest_*.json",
]


def wants_count(row: dict) -> bool:
    from directme.retrieval.query_parser import parse_query

    return bool(parse_query(str(row.get("question") or "")).wants_count)


def five_numbers(row: dict) -> bool:
    from directme.eval.count_debias import five_number_options

    return five_number_options(row.get("options")) is not None


def after_debias(row: dict) -> bool:
    return bool(row.get("is_correct"))


def before_debias(row: dict) -> bool:
    return bool(row.get("is_correct_nodebias", row.get("is_correct")))


def truthy(x) -> bool:
    return str(x).lower() == "true"


def cell(rows: list[dict], key) -> tuple[int, int, float]:
    n = len(rows)
    k = sum(1 for r in rows if key(r))
    return n, k, (100.0 * k / n if n else float("nan"))


def graph_kf_bucket(row: dict) -> str:
    g = int(row.get("num_graph_keyframes") or 0)
    return "0" if g == 0 else "1-10" if g <= 10 else "11-30" if g <= 30 else ">30"


KF_ORDER = ["0", "1-10", "11-30", ">30"]
ZERO = {"zero retrieval (what a bypass serves)": lambda r: bool(r.get("zero_retrieval")),
        "positive retrieval": lambda r: not r.get("zero_retrieval")}


def split_table(title: str, rows: list[dict], key_of, order: list[str] | None = None) -> list[str]:
    groups = defaultdict(list)
    for r in rows:
        groups[key_of(r)].append(r)
    lines = [f"### {title}", "", "| slice | n | before debias | after debias |", "|---|---:|---:|---:|"]
    for k in order or sorted(groups):
        n, k0, a0 = cell(groups[k], before_debias)
        _, k1, a1 = cell(groups[k], after_debias)
        lines.append(f"| {k} | {n} | {k0}/{n} = {a0:.2f}% | {k1}/{n} = {a1:.2f}% |")
    n, k0, a0 = cell(rows, before_debias)
    _, k1, a1 = cell(rows, after_debias)
    lines.append(f"| **all** | {n} | **{k0}/{n} = {a0:.2f}%** | **{k1}/{n} = {a1:.2f}%** |")
    return lines + [""]


def uniform_table(title: str, rows: list[dict], uniform: dict[str, bool], slices: dict[str, list[str]]) -> list[str]:
    """DirectMe before the debias against the no-retrieval run, paired on qid."""
    lines = [f"### {title}", "",
             "| slice | n | no-retrieval run | DirectMe before debias | DirectMe after debias | DM only / no-retr. only | McNemar p |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, sel in slices.items():
        rs = [r for r in rows if sel(r) and str(r["qid"]) in uniform]
        if not rs:
            continue
        n = len(rs)
        u = sum(uniform[str(r["qid"])] for r in rs)
        pre = [r for r in rs if before_debias(r)]
        post = sum(1 for r in rs if after_debias(r))
        a = sum(1 for r in pre if not uniform[str(r["qid"])])
        b = sum(1 for r in rs if uniform[str(r["qid"])] and not before_debias(r))
        lines.append(f"| {name} | {n} | {u}/{n} = {100 * u / n:.2f}% | {len(pre)}/{n} = {100 * len(pre) / n:.2f}% | "
                     f"{100 * post / n:.2f}% | {a} / {b} | {mcnemar_p(a, b):.3g} |")
    return lines + [""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="ucsbench_output/full2026/final_debias_s*.json",
                   help="reported-configuration run with the letter debias applied (glob allowed)")
    p.add_argument("--fair", default="ucsbench_output/full2026/aliasfix_potpan_debias_s*.json",
                   help="run to pair against --base; omit with --no_fair")
    p.add_argument("--no_fair", action="store_true", help="skip the paired comparison")
    p.add_argument("--uniform", nargs="+", default=UNIFORM_GLOBS,
                   help="globs of a no-retrieval run of the same questions (its rows need qid and is_correct)")
    args = p.parse_args()

    base = load_details(args.base)
    fair = {} if args.no_fair else load_details(args.fair)

    for name, run in (("base", base), ("fair", fair)):
        if not run:
            continue
        nb, kb, _ = cell(list(run.values()), after_debias)
        nc, kc, _ = cell([r for r in run.values() if r.get("qtype") == "COUNT"], after_debias)
        print(f"{name}: {len(run)} rows in {len(set(r['video_uid'] for r in run.values()))} videos; "
              f"overall {kb}/{nb} = {100 * kb / nb:.2f}%; COUNT {kc}/{nc} = {100 * kc / nc:.2f}%")
    print()

    # 1. gate coverage
    c = Counter()
    for r in base.values():
        wc, five, is_count = wants_count(r), five_numbers(r), r.get("qtype") == "COUNT"
        c["COUNT rows"] += is_count
        c["COUNT rows the wants_count gate catches"] += is_count and wc
        c["  ... with five number options (debias-eligible)"] += is_count and wc and five
        c["  ... gate misses"] += is_count and not wc
        c["non-COUNT rows"] += not is_count
        c["non-COUNT rows the wants_count gate also catches"] += not is_count and wc
    print("## 1. Bypass gate (parse_query().wants_count) against the dataset qtype\n")
    for k, v in c.items():
        print(f"- {k}: {v}")
    print()

    # 2. COUNT accuracy by what retrieval gave the VLM
    rows = [r for r in base.values() if wants_count(r)]
    xtab = Counter((bool(r.get("zero_retrieval")), graph_kf_bucket(r) == "0") for r in rows)
    print(f"## 2. The {len(rows)} rows the gate catches, by what retrieval gave the VLM\n")
    print("zero_retrieval x (no graph keyframes): "
          + ", ".join(f"{z}/{g}={n}" for (z, g), n in sorted(xtab.items(), reverse=True)) + "\n")
    print("\n".join(split_table("By zero_retrieval", rows, lambda r: next(k for k, f in ZERO.items() if f(r)),
                                list(ZERO))))
    print("\n".join(split_table("By graph keyframes shown", rows, graph_kf_bucket, KF_ORDER)))
    print("\n".join(split_table("By subcategory", rows, lambda r: r.get("subcategory") or "?")))

    # 3. paired against the no-retrieval run
    uniform: dict[str, bool] = {}
    for pattern in args.uniform:
        for f in sorted(glob.glob(pattern)):
            for r in json.loads(Path(f).read_text(encoding="utf-8")).get("details", []):
                uniform[str(r["qid"])] = truthy(r.get("is_correct"))
    if uniform:
        slices = {"all gate-caught rows": lambda r: True, **ZERO,
                  **{f"graph keyframes {k}": (lambda k: (lambda r: graph_kf_bucket(r) == k))(k) for k in KF_ORDER}}
        print(f"## 3. Paired against a no-retrieval run ({len(uniform)} rows)\n")
        print("\n".join(uniform_table("Same questions, before the debias", rows, uniform, slices)))
    else:
        print("## 3. Skipped: no no-retrieval run found for --uniform\n")

    zn, zk, z = cell([r for r in rows if ZERO["zero retrieval (what a bypass serves)"](r)], after_debias)
    pn, pk, pos = cell([r for r in rows if ZERO["positive retrieval"](r)], after_debias)
    _, _, z0 = cell([r for r in rows if ZERO["zero retrieval (what a bypass serves)"](r)], before_debias)
    _, _, p0 = cell([r for r in rows if ZERO["positive retrieval"](r)], before_debias)
    nb = len(base)
    print(f"Bypass estimate: after debias Z (zero-retrieval rows) = {zk}/{zn} = {z:.2f}%, P (positive rows) = {pk}/{pn} = {pos:.2f}%, "
          f"Z - P = {z - pos:+.2f}pp; before debias {z0:.2f}% vs {p0:.2f}% ({z0 - p0:+.2f}pp).")
    print(f"  The bypass changes the {pn} positive rows ({100 * pn / nb:.1f}% of the benchmark). "
          f"If they end up at Z: {100 * pn / nb * (z - pos) / 100:+.2f}pp overall (selection-biased upper bound); "
          f"at the before-debias gap only: {100 * pn / nb * (z0 - p0) / 100:+.2f}pp.")
    print(f"  Gate: go ahead unless Z is more than 1pp below P (Z - P = {z - pos:+.2f}pp).\n")

    # 4. paired fair vs base
    if fair:
        shared = sorted(set(base) & set(fair))
        paired = [{"a": after_debias(base[q]), "b": after_debias(fair[q]), "qtype": base[q].get("qtype")} for q in shared]
        by = defaultdict(list)
        for r in paired:
            by[r["qtype"]].append(r)
        print(f"## 4. Paired on {len(paired)} shared questions\n")
        print("\n".join(table("Overall", {"all": paired}, "base", "fair")))
        print("\n".join(table("By qtype", by, "base", "fair")))


if __name__ == "__main__":
    main()
