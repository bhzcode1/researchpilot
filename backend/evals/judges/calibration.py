"""Judge calibration: compare LLM-judge scores with human labels (Cohen's kappa).

python -m evals.judges.calibration export   # past answers -> human_labels.csv + label_sheet.md
python -m evals.judges.calibration score             # judge every row (cached), kappa vs labels
python -m evals.judges.calibration score --judge <provider:model> --split test

Rows are answers the RAG chain already produced in LangSmith experiments, so labelling costs
no generation tokens. Judge scores are cached per (run, judge, prompt, key) in judge_scores.jsonl.
"""

import argparse
import csv
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from langchain.chat_models import init_chat_model
from langsmith import Client
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT, RAG_GROUNDEDNESS_PROMPT

from app.core.config import get_settings
from evals.evaluators.generation import answer_text

HERE = Path(__file__).parent
LABELS = HERE / "human_labels.csv"
SHEET = HERE / "label_sheet.md"
CACHE = HERE / "judge_scores.jsonl"
KEYS = ("correctness", "groundedness")
# answered runs from week 1-2 experiments (week 1 already has base-judge feedback)
EXPERIMENTS = [
    "golden-v1-dev-vector-k5-e1b0efb8",
    "golden-v2-dev-hybrid-k5-1000-150-nograde-84eb21d3",
    "golden-v2-dev-hybrid-k5-1000-150-grade-896f8d8a",
]
PROMPTS = {"base": {"correctness": CORRECTNESS_PROMPT, "groundedness": RAG_GROUNDEDNESS_PROMPT}}
COLUMNS = [
    "row_id", "split", "golden_id", "question", "reference_answer", "answer",
    "human_correctness", "human_groundedness", "notes", "run_id", "experiment", "context",
]  # fmt: skip


def assign_splits(rows: list[dict]) -> None:
    """Whole questions go to dev (tune judge prompts) or test (measure them), balanced by rows."""
    counts = Counter(r["golden_id"] for r in rows)
    size, split_of = {"dev": 0, "test": 0}, {}
    for gid, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        split_of[gid] = min(size, key=lambda s: (size[s], s))
        size[split_of[gid]] += n
    for r in rows:
        r["split"] = split_of[r["golden_id"]]


def export(client: Client, experiments: list[str]) -> None:
    if LABELS.exists():  # holds hand labels: never overwrite
        raise SystemExit(f"{LABELS} exists; delete it first to re-export")
    rows, seen, cached = [], set(), []
    for exp in experiments:
        judge = client.read_project(project_name=exp).metadata.get("judge")
        runs = [r for r in client.list_runs(project_name=exp, is_root=True) if not r.error]
        runs = [r for r in runs if (r.outputs or {}).get("report", {}).get("answerable")]
        examples = {
            e.id: e
            for e in client.list_examples(example_ids=[r.reference_example_id for r in runs])
        }
        for r in runs:
            ex = examples[r.reference_example_id]
            answer = answer_text(r.outputs["report"])
            gid = ex.metadata["golden_id"]
            if (gid, answer) in seen:  # identical reps add no information
                continue
            seen.add((gid, answer))
            rows.append({
                "row_id": f"r{len(rows) + 1:03d}", "split": "", "golden_id": gid,
                "question": ex.inputs["question"],
                "reference_answer": ex.outputs["reference_answer"],
                "answer": answer, "human_correctness": "", "human_groundedness": "", "notes": "",
                "run_id": str(r.id), "experiment": exp, "context": r.outputs["context"],
            })  # fmt: skip
            if judge:
                cached += [
                    {"run_id": str(r.id), "judge": judge, "prompt": "base", "key": f.key,
                     "score": float(f.score)}
                    for f in client.list_feedback(run_ids=[r.id], feedback_key=list(KEYS))
                    if f.score is not None
                ]  # fmt: skip
    assign_splits(rows)
    with LABELS.open("w", newline="", encoding="utf-8-sig") as fh:  # BOM so Excel reads UTF-8
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    SHEET.write_text(
        "# Judge calibration label sheet\n\nRead here, label in human_labels.csv "
        "(1 = yes, 0 = no). correctness: same facts as the reference, no contradiction. "
        "groundedness: every claim is supported by the context.\n\n"
        + "\n".join(
            f"## {r['row_id']} ({r['golden_id']}, {r['split']})\n\n**Q:** {r['question']}\n\n"
            f"**Reference:** {r['reference_answer']}\n\n**Answer:**\n\n{r['answer']}\n\n"
            f"<details><summary>context</summary>\n\n```\n{r['context']}\n```\n</details>\n"
            for r in rows
        ),
        encoding="utf-8",
    )
    with CACHE.open("a", encoding="utf-8") as fh:
        fh.writelines(json.dumps(c) + "\n" for c in cached)
    print(f"{len(rows)} rows -> {LABELS.name}, {SHEET.name}; {len(cached)} judge scores reused")


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    """Binary Cohen's kappa; None when chance agreement is 1 (both raters constant)."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def agreement(human: list[int], judge: list[int], lengths: list[int], seed: int = 0) -> dict:
    """Kappa with a 95% bootstrap CI over rows, agreement, disagreement direction, length bias."""
    rng, idx, ks = random.Random(seed), range(len(human)), []
    for _ in range(2000):
        s = rng.choices(idx, k=len(human))
        k = cohen_kappa([human[i] for i in s], [judge[i] for i in s])
        if k is not None:
            ks.append(k)
    ks.sort()

    def corr(xs: list[int]) -> float | None:  # point-biserial: score vs answer length
        return statistics.correlation(lengths, xs) if len(set(xs)) > 1 else None

    return {
        "n": len(human),
        "kappa": cohen_kappa(human, judge),
        "kappa_ci95": [ks[int(0.025 * len(ks))], ks[int(0.975 * len(ks)) - 1]] if ks else None,
        "agreement": sum(h == j for h, j in zip(human, judge, strict=True)) / len(human),
        "judge_lenient": sum(j > h for h, j in zip(human, judge, strict=True)),  # judge 1, human 0
        "judge_strict": sum(j < h for h, j in zip(human, judge, strict=True)),
        "judge_pass_rate": statistics.fmean(judge),
        "human_pass_rate": statistics.fmean(human),
        "length_corr_judge": corr(judge),
        "length_corr_human": corr(human),
    }


def score(judge_model: str, prompt: str, split: str) -> None:
    rows = list(csv.DictReader(LABELS.open(encoding="utf-8-sig")))
    rows = [r for r in rows if split == "all" or r["split"] == split]
    cache = {}
    if CACHE.exists():
        for line in CACHE.read_text("utf-8").splitlines():
            c = json.loads(line)
            cache[c["run_id"], c["judge"], c["prompt"], c["key"]] = c["score"]
    llm = init_chat_model(judge_model, max_retries=8)  # SDK backoff honours 429 retry-after
    judges = {k: create_llm_as_judge(prompt=PROMPTS[prompt][k], judge=llm) for k in KEYS}
    for r in rows:
        for key in KEYS:
            ck = (r["run_id"], judge_model, prompt, key)
            if ck in cache:
                continue
            args = {"outputs": r["answer"]}
            if key == "correctness":
                args |= {"inputs": r["question"], "reference_outputs": r["reference_answer"]}
            else:
                args["context"] = r["context"]
            cache[ck] = float(judges[key](**args)["score"])
            with CACHE.open(
                "a", encoding="utf-8"
            ) as fh:  # append per call: survives rate-limit deaths
                fh.write(
                    json.dumps(
                        dict(zip(("run_id", "judge", "prompt", "key"), ck, strict=True))
                        | {"score": cache[ck]}
                    )
                    + "\n"
                )

    report = {"judge": judge_model, "prompt": prompt, "split": split, "metrics": {}}
    for key in KEYS:
        labelled = [r for r in rows if r[f"human_{key}"].strip() in ("0", "1")]
        if not labelled:
            print(f"{key}: no human labels yet")
            continue
        m = agreement(
            [int(r[f"human_{key}"]) for r in labelled],
            [int(cache[r["run_id"], judge_model, prompt, key]) for r in labelled],
            [len(r["answer"]) for r in labelled],
        )
        report["metrics"][key] = m
        ci = m["kappa_ci95"] and f"[{m['kappa_ci95'][0]:.2f}, {m['kappa_ci95'][1]:.2f}]"
        kappa = "n/a" if m["kappa"] is None else f"{m['kappa']:.2f}"
        print(
            f"{key}: kappa {kappa} {ci}  agreement {m['agreement']:.2f}  n={m['n']}  "
            f"lenient {m['judge_lenient']} strict {m['judge_strict']}  "
            f"pass judge {m['judge_pass_rate']:.2f} human {m['human_pass_rate']:.2f}"
        )
    out = (
        HERE
        / "reports"
        / f"{judge_model.replace(':', '_').replace('/', '_')}-{prompt}-{split}.json"
    )
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--experiments", nargs="+", default=EXPERIMENTS)
    sc = sub.add_parser("score")
    sc.add_argument("--judge", default=None, help="judge model; defaults to JUDGE_MODEL")
    sc.add_argument("--prompt", default="base", choices=sorted(PROMPTS))
    sc.add_argument("--split", default="all", help="dev | test | all")
    args = ap.parse_args()
    if args.cmd == "export":
        export(Client(), args.experiments)
    else:
        score(args.judge or get_settings().judge_model, args.prompt, args.split)


if __name__ == "__main__":
    main()
