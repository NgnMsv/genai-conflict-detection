"""Compare model outputs with the gold labels and build the results table.

- conflict_type is checked automatically (exact match).
- conflicting_claim (yes/partly/no) and explanation score (1-5) are judged by YOU:
  fill them in results/manual_scores.csv, then run this script again.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def load_gold():
    gold = {}
    for f in (ROOT / "gold_labels").glob("*.json"):
        g = json.loads(f.read_text(encoding="utf-8"))
        gold[f.stem] = g
    return gold


def main():
    RES.mkdir(exist_ok=True)
    gold = load_gold()
    manual_path = RES / "manual_scores.csv"
    manual = {}
    if manual_path.exists():
        with manual_path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                manual[(row["pair_id"], row["strategy"])] = row

    rows = []
    for f in sorted((ROOT / "outputs").glob("*.json")):
        out = json.loads(f.read_text(encoding="utf-8"))
        g = gold[out["pair_id"]]
        m = manual.get((out["pair_id"], out["strategy"]), {})
        rows.append({
            "pair_id": out["pair_id"],
            "strategy": out["strategy"],
            "gold_type": g["conflict_type"],
            "model_type": out.get("conflict_type", "ERROR"),
            "type_correct": "yes" if out.get("conflict_type") == g["conflict_type"] else "no",
            "claim_correct": m.get("claim_correct", ""),
            "explanation_score": m.get("explanation_score", ""),
            "model_claim": out.get("conflicting_claim", ""),
            "gold_claim": g["conflicting_claim"],
        })

    if not manual_path.exists():  # create a template for manual judgement
        with manual_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, ["pair_id", "strategy", "claim_correct", "explanation_score", "note"])
            w.writeheader()
            for r in rows:
                w.writerow({"pair_id": r["pair_id"], "strategy": r["strategy"]})
        print(f"Created {manual_path} - fill in claim_correct (yes/partly/no) and explanation_score (1-5).")

    with (RES / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = ["| Pair | Strategy | Gold type | Model type | Type correct | Claim correct | Explanation (1-5) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['pair_id']} | {r['strategy']} | {r['gold_type']} | {r['model_type']} | "
                     f"{r['type_correct']} | {r['claim_correct']} | {r['explanation_score']} |")
    for s in sorted({r["strategy"] for r in rows}):
        n = [r for r in rows if r["strategy"] == s]
        acc = sum(r["type_correct"] == "yes" for r in n)
        lines.append(f"\n{s}: conflict type correct {acc}/{len(n)}")
    table = "\n".join(lines)
    (RES / "results_table.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
