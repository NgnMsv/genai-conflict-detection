"""Run every prompting strategy on every paper pair and save the JSON outputs.

Usage:  python src/run.py                # all strategies, all pairs
        python src/run.py --strategy zero_shot
"""
import argparse
import json
from pathlib import Path

from llm import MODEL, PROVIDER, call_llm, parse_json

ROOT = Path(__file__).resolve().parent.parent
CONFLICT_TYPES = ["contradictory_results", "methodological_disagreement", "replication_failure",
                  "definition_scope_mismatch", "effect_size_disagreement", "outdated_information"]
STRATEGIES = ["zero_shot", "few_shot"]


def load_pairs() -> list:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted((ROOT / "data").glob("*.json"))]


def format_example(pair: dict) -> str:
    """One solved example = the pair's abstracts + its gold-label answer."""
    gold = json.loads((ROOT / "gold_labels" / f"{pair['pair_id']}.json").read_text(encoding="utf-8"))
    answer = {k: gold[k] for k in ("conflicting_claim", "conflict_type", "explanation")}
    a, b = pair["paper_a"], pair["paper_b"]
    return (f"<example>\n<paper_a>\nTitle: {a['title']} ({a['year']})\n{a['text']}\n</paper_a>\n"
            f"<paper_b>\nTitle: {b['title']} ({b['year']})\n{b['text']}\n</paper_b>\n"
            f"<answer>\n{json.dumps(answer, ensure_ascii=False)}\n</answer>\n</example>")


def build_prompt(strategy: str, pair: dict, all_pairs: list) -> str:
    template = (ROOT / "prompts" / f"{strategy}.txt").read_text(encoding="utf-8")
    a, b = pair["paper_a"], pair["paper_b"]
    # Leave-one-out: the examples are the OTHER two pairs, never the pair being tested,
    # so the model cannot simply copy the answer.
    examples = "\n\n".join(format_example(p) for p in all_pairs if p["pair_id"] != pair["pair_id"])
    return template.format(
        a_title=a["title"], a_year=a["year"], a_text=a["text"],
        b_title=b["title"], b_year=b["year"], b_text=b["text"],
        conflict_types=", ".join(CONFLICT_TYPES), examples=examples,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=STRATEGIES, nargs="*", default=STRATEGIES)
    ap.add_argument("--overwrite", action="store_true", help="re-run pairs that already have an output")
    args = ap.parse_args()

    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    pairs = load_pairs()
    for pair in pairs:
        for strategy in args.strategy:
            out_file = out_dir / f"{pair['pair_id']}__{strategy}.json"
            if out_file.exists() and not args.overwrite:
                print(f"[{strategy}] {pair['pair_id']}: already done, skipped")
                continue
            prompt = build_prompt(strategy, pair, pairs)
            (out_dir / "prompts_used").mkdir(exist_ok=True)
            (out_dir / "prompts_used" / f"{pair['pair_id']}__{strategy}.txt").write_text(prompt, encoding="utf-8")
            raw = call_llm(prompt)
            try:
                result = parse_json(raw)
            except Exception as e:  # keep the raw text so failures can be documented
                result = {"error": f"could not parse JSON: {e}", "raw_output": raw}
            record = {"pair_id": pair["pair_id"], "strategy": strategy,
                      "provider": PROVIDER, "model": MODEL, **result}
            out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[{strategy}] {pair['pair_id']}: {result.get('conflict_type', 'ERROR')}")


if __name__ == "__main__":
    main()
