# bench

Quality evals against an OpenAI-compatible `/v1/chat/completions` endpoint.
Independent of any one runtime: point `--base-url` at maple-run, vLLM, or
another compatible server.

Protocol matches DeepGrove Maple-Preview's published table:

- Sampling defaults: T=1.0, top_p=0.95, top_k=20
- `n=4` completions per problem, mean accuracy
- `max_tokens=64000` (MathArena cap)
- AIME 2026 / HMMT Feb 2026: MathArena prompts and last-`\boxed` grading
- GPQA-Diamond: OpenAI simple-evals shuffle + `Answer: LETTER`
- LiveCodeBench v6: official 175-problem `code_generation_lite` split

```bash
uv sync --extra dev

# Serve a model somewhere, then:
uv run bench eval \
  --base-url http://127.0.0.1:8000/v1 \
  --model maple-2bit \
  --output runs/maple-2bit

uv run bench eval --base-url http://127.0.0.1:8000/v1 --model maple-2bit \
  --bench aime2026 --limit 1 --n-samples 1
```

Results resume from `--output` (`<output>/<bench>/results.jsonl` plus summaries).
`--model` is the OpenAI model id the server advertises, not a checkpoint path.
`--api-key` defaults to `$OPENAI_API_KEY` (or `none` for local servers).
`--top-k` is sent as a body field many local servers accept; official OpenAI
ignores unknown fields.

`--concurrency` is a sliding in-flight window of HTTP requests. Match it to
the server's `--max-batch`. Do not wait for a problem's four samples as a
group: when one completion returns, the next pending sample is sent so decode
slots stay full (short traces refill immediately; long ones keep their slot).

Concurrency itself does **not** change sampling seeds or grading. If AIME
accuracy collapses when you raise concurrency (e.g. ~80% at 1 → ~36% at 32),
check the server context budget first: many runtimes share one KV pool across
the batch, so `--max-batch 32 --max-len 8192` can cut each trace far below the
MathArena `max_tokens=64000` cap. Truncated CoT never reaches `\boxed{}` and
falls back to a last-integer guess. Each `summary.json` now reports
`integrity` (truncation rate, boxed vs last-int extraction, token length
percentiles) and warns when that happens.

Against maple-run on this host:

```bash
# Quality protocol: keep per-sequence length large enough for long CoT.
# Prefer lower --max-batch over starving max_len.
uv run maple-run serve --model checkpoints/maple-2bit --host 127.0.0.1 --port 8000 \
  --max-batch 4 --max-len 65536

uv run bench eval --base-url http://127.0.0.1:8000/v1 --model maple-2bit \
  --output runs/maple-2bit --concurrency 4 --bench aime2026

# Throughput smoke only (NOT comparable to MathArena / DeepGrove numbers):
# uv run maple-run serve ... --max-batch 32 --max-len 8192
# uv run bench eval ... --concurrency 32 --max-tokens 1024
```

Compare concurrency settings only when `integrity.max_n_new` / truncation
rates match. Use a fresh `--output` directory per config so resume does not
mix protocols (mixed runs are flagged in `integrity.warnings`).

## Sources

- MathArena AIME 2026: https://huggingface.co/datasets/MathArena/aime_2026
- MathArena HMMT Feb 2026: https://huggingface.co/datasets/MathArena/hmmt_feb_2026
- GPQA Diamond CSV: https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv
- LiveCodeBench v6: https://huggingface.co/datasets/livecodebench/code_generation_lite
