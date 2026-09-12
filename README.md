# bench

Quality evals against an OpenAI-compatible `/v1/chat/completions` endpoint.
Independent of any one runtime: point `--base-url` at maple-run, vLLM, or
another compatible server.

Standard evaluation protocol:

- Sampling defaults: T=1.0, top_p=0.95, top_k=20
- `n=4` completions per problem, mean accuracy
- `max_tokens=64000` (MathArena cap)
- AIME 2026 / HMMT Feb 2026: MathArena prompts and last-`\boxed` grading
- GPQA-Diamond: OpenAI simple-evals shuffle + `Answer: LETTER`
- LiveCodeBench v6: official 175-problem `code_generation_lite` split
- MBPP: 427-problem sanitized split (or `mbpp-full` for all 974 problems) from Muennighoff/mbpp
- DoomBench: LiquidAI AntiDOOM prompts and the reference repetition detector;
  reports loop-free rate and doom-loop rate (the source is intentionally
  prompt-only, so it has no answer-accuracy score)

```bash
uv sync --extra dev

# Serve a model somewhere, then:
uv run bench eval \
  --base-url http://127.0.0.1:8000/v1 \
  --model maple-2bit \
  --output runs/maple-2bit

uv run bench eval --base-url http://127.0.0.1:8000/v1 --model maple-2bit \
  --bench aime2026 --limit 1 --n-samples 1

uv run bench eval --base-url http://127.0.0.1:8000/v1 --model maple-2bit \
  --bench doom --limit 100 --n-samples 1 --temperature 0.01

# Compare against a baseline preset (e.g. deepgrove) or prior run's summary.json:
uv run bench eval --base-url http://127.0.0.1:8000/v1 --model maple-2bit \
  --baseline deepgrove

# Generate an interactive HTML visualization report:
uv run bench report runs/maple-2bit --baseline deepgrove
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

Against maple-run on this host:

```bash
# in maple-run (B=32; keep max_len in a KV budget you can afford)
uv run maple-run serve --model checkpoints/maple-2bit --host 127.0.0.1 --port 8000 \
  --max-batch 32 --max-len 8192

# in bench
uv run bench eval --base-url http://127.0.0.1:8000/v1 --model maple-2bit \
  --output runs/maple-2bit --concurrency 32
```

## Benchmark extensions

Each benchmark is a class implementing `bench.benches.Bench`. The runner owns
only request scheduling, persistence, and common statistics; plugins own loading,
prompt preparation, scoring, aliases, and optional summary fields. Built-ins
live in `src/bench/benches/`.

Third-party packages can publish a `Bench` instance or subclass through the
`bench.benches` entry-point group:

```toml
[project.entry-points."bench.benches"]
mybench = "my_package.benchmarks:MyBench"
```

```python
from bench.benches import Bench, Problem, Score

class MyBench(Bench):
    name = "mybench"
    aliases = ("mine",)

    def load(self, limit=None):
        yield Problem(self.name, "problem-1", "Question", "Answer")

    def score(self, problem, response, extra):
        prediction = response.strip()
        return Score(prediction == problem.gold, prediction)
```

Installed entry points are discovered at startup and automatically appear in
`--bench` help and `--bench all`.


## Sources

- MathArena AIME 2026: https://huggingface.co/datasets/MathArena/aime_2026
- MathArena HMMT Feb 2026: https://huggingface.co/datasets/MathArena/hmmt_feb_2026
- GPQA Diamond CSV: https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv
- LiveCodeBench v6: https://huggingface.co/datasets/livecodebench/code_generation_lite
- MBPP: https://huggingface.co/datasets/Muennighoff/mbpp
- AntiDOOM mix v1.0: https://huggingface.co/datasets/LiquidAI/antidoom-mix-v1.0
- AntiDOOM detector: https://github.com/Liquid4All/antidoom

