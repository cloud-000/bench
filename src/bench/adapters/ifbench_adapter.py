"""IFBench adapter for bench.

Executes within IFBench's environment while orchestrating:
- Loading test data from <target_dir>/data/IFBench_test.jsonl
- OpenAI-compatible API generation
- Evaluating constraint verification rules via IFBench's evaluation_lib
- Writing results.jsonl incrementally and writing summary.json
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

# Ensure bench/src is on sys.path to import bench.adapters.common
bench_src = Path(__file__).resolve().parent.parent.parent
if str(bench_src) not in sys.path:
    sys.path.insert(0, str(bench_src))

from bench.adapters.common import (
    build_adapter_argparser,
    generate_chat_completion,
    load_completed_keys,
    write_summary,
)


def main() -> None:
    parser = build_adapter_argparser("IFBench adapter for bench")
    parser.add_argument(
        "--input-data",
        default=None,
        help="Relative or absolute path to IFBench_test.jsonl",
    )
    args, unknown = parser.parse_known_args()

    target_dir = Path(args.target_dir).resolve()
    target_dir_str = str(target_dir)
    if target_dir_str in sys.path:
        sys.path.remove(target_dir_str)
    sys.path.insert(0, target_dir_str)

    # Dynamically import evaluation_lib from target repo
    import evaluation_lib

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "results.jsonl"
    summary_file = out_dir / "summary.json"

    # Resolve dataset path
    if args.input_data:
        data_path = Path(args.input_data)
        if not data_path.is_absolute():
            data_path = (target_dir / data_path).resolve()
    else:
        data_path = (target_dir / "data" / "IFBench_test.jsonl").resolve()

    if not data_path.is_file():
        raise FileNotFoundError(f"IFBench test data not found at {data_path}")

    problems = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                problems.append(json.loads(line))

    if args.limit is not None and args.limit > 0:
        problems = problems[: args.limit]

    done_keys, existing_records = load_completed_keys(results_file)
    if done_keys:
        print(
            f"[ifbench] Resuming: found {len(done_keys)} completed samples in {results_file}",
            flush=True,
        )

    work_items: list[tuple[int, dict[str, Any], int]] = []
    for p_idx, prob in enumerate(problems):
        prob_id = str(prob.get("key", str(p_idx)))
        for s_idx in range(args.n_samples):
            if (prob_id, s_idx) not in done_keys:
                work_items.append((p_idx, prob, s_idx))

    print(
        f"[ifbench] Running {len(work_items)} remaining evaluations across {len(problems)} problems...",
        flush=True,
    )

    new_records: list[dict[str, Any]] = []

    def evaluate_item(
        item: tuple[int, dict[str, Any], int], client: httpx.Client
    ) -> dict[str, Any]:
        p_idx, prob, s_idx = item
        prob_id = str(prob.get("key", str(p_idx)))
        prompt = prob["prompt"]
        sample_seed = (
            None if args.seed is None else args.seed + p_idx * args.n_samples + s_idx
        )

        response = generate_chat_completion(
            client=client,
            base_url=args.base_url,
            model=args.model,
            prompt=prompt,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            seed=sample_seed,
            api_key=args.api_key,
        )

        filtered_kwargs = [
            {k: v for k, v in kw.items() if v is not None}
            for kw in prob.get("kwargs", [])
        ]
        inp = evaluation_lib.InputExample(
            key=prob.get("key", p_idx),
            instruction_id_list=prob["instruction_id_list"],
            prompt=prompt,
            kwargs=filtered_kwargs,
        )
        prompt_dict = {prompt: response}
        eval_result = evaluation_lib.test_instruction_following_loose(inp, prompt_dict)

        record = {
            "bench": "ifbench",
            "problem_id": prob_id,
            "sample_idx": s_idx,
            "prompt": prompt,
            "response": response,
            "correct": bool(eval_result.follow_all_instructions),
            "follow_instruction_list": eval_result.follow_instruction_list,
            "instruction_id_list": eval_result.instruction_id_list,
        }
        return record

    if work_items:
        with httpx.Client() as client:
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
                futures = {
                    executor.submit(evaluate_item, item, client): item
                    for item in work_items
                }
                with open(results_file, "a", encoding="utf-8") as rf:
                    for future in as_completed(futures):
                        record = future.result()
                        new_records.append(record)
                        rf.write(json.dumps(record) + chr(10))
                        rf.flush()

    all_records = existing_records + new_records
    total_samples = len(all_records)
    correct_samples = sum(1 for r in all_records if r.get("correct", False))

    summary = write_summary(
        summary_file,
        bench_name="ifbench",
        total_samples=total_samples,
        correct_samples=correct_samples,
        model=args.model,
    )
    print(
        f"[ifbench] Completed: {correct_samples}/{total_samples} correct ({summary['accuracy']:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
