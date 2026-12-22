#!/usr/bin/env python3
"""Compare an alias-fix full rerun against the final_debias baseline.

Per-question paired comparison over the 32 shards, with per-category deltas
and the flip lists:

    python tools/compare_aliasfix_full.py                     # potpan rerun
    python tools/compare_aliasfix_full.py aliasfix_enh_s*.json  # any rerun
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path("ucsbench_output/full2026")
BASELINE_GLOB = "final_debias_s*.json"
RERUN_GLOB = "aliasfix_potpan_s*.json"


def load_shards(pattern: str) -> dict[str, dict]:
    out = {}
    for path in sorted(BASE_DIR.glob(pattern)):
        data = json.loads(path.read_text(encoding="utf-8"))
        for detail in data.get("details", []):
            out[str(detail["qid"])] = detail
    return out


def mcnemar(b: int, c: int) -> float:
    """Two-sided exact binomial p-value for the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n * 2
    return min(1.0, p)


def main() -> int:
    rerun_glob = sys.argv[1] if len(sys.argv) > 1 else RERUN_GLOB
    base = load_shards(BASELINE_GLOB)
    rerun = load_shards(rerun_glob)
    if not rerun:
        print("no rerun shards found yet")
        return 1
    common = set(base) & set(rerun)
    print(f"baseline {len(base)} questions · rerun {len(rerun)} · paired {len(common)}")

    both_right = regressed = fixed = both_wrong = 0
    cat = defaultdict(Counter)
    fixed_list, regressed_list = [], []
    for qid in common:
        b, r = base[qid], rerun[qid]
        bc, rc = bool(b["is_correct"]), bool(r["is_correct"])
        key = b.get("category", "?")
        cat[key]["total"] += 1
        if bc and rc:
            both_right += 1
        elif bc and not rc:
            regressed += 1
            cat[key]["regressed"] += 1
            regressed_list.append(qid)
        elif not bc and rc:
            fixed += 1
            cat[key]["fixed"] += 1
            fixed_list.append(qid)
        else:
            both_wrong += 1

    n = len(common)
    print(f"\nbaseline acc {both_right + regressed}/{n} = {(both_right + regressed) / n:.4f}")
    print(f"rerun     acc {both_right + fixed}/{n} = {(both_right + fixed) / n:.4f}")
    b, c = regressed, fixed
    print(f"fixed {fixed} · regressed {regressed} · both-right {both_right} · both-wrong {both_wrong}")
    print(f"McNemar exact p = {mcnemar(b, c):.4g} (discordant {b}+{c})")

    print("\nper category (fixed / regressed / total):")
    for name, counter in sorted(cat.items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {counter['fixed']:+3d}/{counter['regressed']:-3d}  {counter['total']:4d}  {name}")

    Path(BASE_DIR / "rerun_flips.json").write_text(json.dumps({
        "fixed": fixed_list, "regressed": regressed_list,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nflip lists -> {BASE_DIR / 'rerun_flips.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
