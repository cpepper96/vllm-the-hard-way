# Lab 03: Speculative decoding

| Time | Instance | Cost | Serves |
|---|---|---|---|
| About 40 minutes | `gpu_1x_a100_sxm4` | About $1.50 | The baseline, then n-gram speculation, then a trained draft model |

In this lab, you turn on speculative decoding in two ways: with n-gram
lookup, which needs no extra model, and with DSpark, a small draft model that
NVIDIA trained for this one. You measure the draft acceptance rate and the
speed on two workloads, at low and at high concurrency.

## Why this matters

At low concurrency, decode leaves most of the GPU's compute unused. Each step
reads the weights that it needs to make one token for each sequence, as Lab 02
showed. Speculative decoding uses the spare compute to guess several tokens
ahead. Then it checks all the guesses in one forward pass. When the guesses
are right, one step makes several tokens. When they are wrong, the compute
for the guesses is lost. The workload and the load decide whether it helps.

## Concepts

**Draft, then verify.** At each step, a cheap proposer drafts k tokens. The
target model runs one forward pass over all k positions. It keeps the
longest run of drafts that it agrees with, and adds one token of its own.
Rejection sampling makes the method lossless. The output distribution is the
target model's own. At temperature 0, the tokens are the same, apart from
numerical noise.

**Proposers.** vLLM supports these proposers. The table starts with the cheapest.

| Method | Drafts from | Needs |
|---|---|---|
| `ngram`, also called prompt lookup | The tokens that followed the same short sequence earlier in the prompt or answer | No extra model |
| `suffix` | The same, plus the answers of earlier requests | No extra model |
| `draft_model` | A small model of the same family | A compatible small model |
| `eagle3`, `mtp`, `dspark` | A small network trained on the target model's hidden states | A trained drafter for that exact model |

This lab compares `ngram`, which needs no extra model, with `dspark`, which needs a
second download of 1.3 GB and some GPU memory.

Two numbers decide whether speculation helps:

- The acceptance rate is accepted tokens divided by drafted tokens. `bench`
  prints how much the engine's counters for both grew during the run:
  `vllm:spec_decode_num_accepted_tokens_total` and
  `vllm:spec_decode_num_draft_tokens_total`.
- The spare compute. At high concurrency the GPU is already busy, so the
  checks of the drafts compete with real work.

The lab uses two workloads:

- `random` sends random tokens. Nothing in the output repeats the prompt.
  This workload is your control.
- `copy-edit` asks the model to add type hints to some code and change
  nothing else. `datasets/make-copy-edit.py` generated the file, and
  `host:bootstrap` copied it to `~/lab/data/copy-edit.jsonl`. Most of the
  code in each answer repeats the prompt, which is the best case for prompt
  lookup. Real examples are code edits, rewrite tools, and extraction of fields
  from a document.

## Predict

1. For `ngram`, what acceptance rate do you expect on `random`? On
   `copy-edit`? For DSpark, is each one higher or lower?
2. At concurrency 1 on `copy-edit`, is TPOT better or worse than the baseline? On `random`?
3. Answer question 2 again for concurrency 32.
4. Lightning is a reasoning model. By default, it writes `<think>` text before
   it answers. The runs turn that off, except for one in step 3.
   How does the reasoning text change the n-gram acceptance rate? DSpark's?

## Run

Work in a shell on the host, with `source ~/lab/tools.sh` done. The baseline
is running after Lab 02. Use the same shell for the whole lab, because later steps
use the variables from step 1.

1. Measure the baseline, which doesn't speculate. The copy-edit runs read a
   dataset file, and `vllm bench serve` needs `pandas` for that. The vLLM image
   doesn't include it, so build a second image that does. `IMAGE` tells `bench`
   to use it. The engine keeps the original image. The file is at `/lab/data`,
   which is `~/lab/data` inside the `bench` container.

   ```sh
   docker build -t vllm-bench - <<'EOF'
   FROM vllm/vllm-openai:v0.35.0
   RUN uv pip install --system pandas
   EOF
   IMAGE=vllm-bench
   ```

   ```sh
   THINK="--dataset-name custom --dataset-path /lab/data/copy-edit.jsonl --custom-output-len 1500"
   COPY="$THINK --chat-template-kwargs {\"enable_thinking\":false}"
   RAND="--dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos"
   bench 03-base-copy-c1  $COPY --max-concurrency 1  --num-prompts 8
   bench 03-base-copy-c32 $COPY --max-concurrency 32 --num-prompts 64
   bench 03-base-rand-c1  $RAND --max-concurrency 1  --num-prompts 8
   bench 03-base-rand-c32 $RAND --max-concurrency 32 --num-prompts 64
   ```

2. Start the engine with n-gram speculation. Each draft has 4 tokens,
   looked up from 2- to 4-token matches in the prompt.

   ```sh
   ~/lab/serve.sh --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 2, "prompt_lookup_max": 4}'
   ready
   docker logs vllm 2>&1 | grep 'non-default args'
   ```

3. Measure it. The last run leaves reasoning on:

   ```sh
   bench 03-ngram-copy-c1  $COPY --max-concurrency 1  --num-prompts 8
   bench 03-ngram-copy-c32 $COPY --max-concurrency 32 --num-prompts 64
   bench 03-ngram-rand-c1  $RAND --max-concurrency 1  --num-prompts 8
   bench 03-ngram-rand-c32 $RAND --max-concurrency 32 --num-prompts 64
   bench 03-ngram-think-c1 $THINK --max-concurrency 1 --num-prompts 8
   ```

4. Download the draft model, and start the engine with it. vLLM reads the
   method from the draft model's own configuration. The main model asks for an
   FP8 KV cache, and a draft model inherits that setting. On an A100, the kernel
   that runs DSpark's attention can't use FP8, so `kv_cache_dtype` sets the
   draft model back to its own format.

   ```sh
   DRAFT=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark
   docker run --rm -v ~/cache/hf:/root/.cache/huggingface \
     --entrypoint hf vllm/vllm-openai:v0.35.0 download $DRAFT
   ~/lab/serve.sh --speculative-config '{"model": "'$DRAFT'", "num_speculative_tokens": 3, "kv_cache_dtype": "auto"}'
   ready
   docker logs vllm 2>&1 | grep -E 'non-default args|KV cache size'
   ```

5. Measure it:

   ```sh
   bench 03-dspark-copy-c1  $COPY --max-concurrency 1  --num-prompts 8
   bench 03-dspark-copy-c32 $COPY --max-concurrency 32 --num-prompts 64
   bench 03-dspark-rand-c1  $RAND --max-concurrency 1  --num-prompts 8
   bench 03-dspark-rand-c32 $RAND --max-concurrency 32 --num-prompts 64
   ```

6. Print the results. Lab 04 starts the engine its own way, so stop this one:

   ```sh
   report ~/lab/results/03-*.json
   docker rm -f vllm
   ```

The `copy-edit` workload uses real text, so the model stops when the answer
is complete, and output lengths differ. Compare TPOT and E2E for each request,
not the total number of tokens.

## Debrief

<details>
<summary>Open after you compare your predictions</summary>

**N-gram on random.** Expect a low acceptance rate. Random prompts give the
proposer nothing to match, so it drafts rarely, or it drafts wrong tokens.
Expect a clearly worse TPOT than the baseline. The engine does the extra work of
speculation at every step and gets almost nothing for it. If your rate is high, the
model is probably repeating itself, because `--ignore-eos` makes it continue
after it has nothing to say.

**N-gram on copy-edit at concurrency 1.** The acceptance rate is much higher,
because whole lines of the answer are lines of the prompt. TPOT falls. When
drafts are accepted, one step makes several tokens.

**At concurrency 32, the gain gets smaller or becomes a loss.** The GPU no
longer waits between weight reads. The check of the extra positions for each
sequence makes every step larger, and the compute for rejected drafts is
lost. Speculative decoding helps most on servers with a light load. Whether it
helps at high load depends on the acceptance rate, so measure it at the load
that you expect.

**Reasoning lowers the n-gram acceptance rate.** Compare `03-ngram-think-c1`
with `03-ngram-copy-c1`. While the model writes its `<think>` section, it writes
new text and doesn't copy, so the checks reject more drafts. With a limit of
1,500 tokens, the reasoning can use most of the answer before any code starts.
The same model and the same prompts give a different result, because one
setting changed the shape of the output.

**DSpark predicts new text too.** It learned to imitate this model, so its
drafts are also accepted in the reasoning text, where n-gram fails. For that
reason, a trained drafter is the usual production choice when one exists for
your model. It costs GPU memory, a second model to version and deploy, and a
retrained drafter each time that the main model changes. On `random`, expect
less gain, because the prompts are noise. The trade between acceptance rate and
load is the same.

</details>

## Go further

- Compare DSpark with `num_speculative_tokens` 1 and 7, in the JSON of step 4.
  A larger k gains only while the acceptance rate stays high. Find the point
  where the larger k stops gaining.
