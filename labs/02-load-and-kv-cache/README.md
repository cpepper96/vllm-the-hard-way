# Lab 02: Load and the KV cache

| Time | Instance | Cost | Serves |
|---|---|---|---|
| About 45 minutes | `gpu_1x_a100_sxm4` | About $1.50 | The baseline, then three variants with one flag each |

In this lab, you put load on the server and watch how it behaves. Then you
change the memory settings that operators touch most, and you see what
happens when they are too small.

## Why this matters

Most problems with an inference server in production look like one of three
things: requests wait in a queue, the engine runs out of KV cache and
pauses requests, or the engine doesn't start. This lab makes each one
happen on purpose, so that you know what it looks like in the logs and the
metrics.

## Concepts

**The load generator.** `vllm bench serve` ships in the vLLM image. It sends
requests to the server and reports how fast the answers came back. You run
it through `bench`, a shell function in `~/lab/tools.sh` on the host. Read the
file before you use it. `bench` does these things:

- It runs `vllm bench serve` in its own container, not in the engine's
  container. The load generator sends requests to `127.0.0.1:8000` like any
  other client.
- It adds the flags that every run needs, saves the result in
  `~/lab/results`, and prints the full command before it runs it.
- It prints how much the engine's counters grew during the run.

`report`, in the same file, prints one row for each result file.

**What the benchmark reports.**

- **Concurrency** is the number of requests in flight at the same time. When
  one finishes, the load generator sends the next.
- **Output tokens each second** is the throughput of the whole server.
- **TTFT**, time to first token, is how long a user waits before the answer
  starts. It includes the time a request waits in the queue.
- **TPOT**, time per output token, is how fast the answer streams after it
  starts. Divide 1,000 by it to get the tokens each second that one user sees.

**The KV cache.** For each request, the engine keeps the attention keys and
values of every token so far: the KV cache. At startup, vLLM takes a fixed
share of the GPU memory, loads the weights, and turns the rest into a pool of
KV cache blocks. Each running request holds blocks, and returns them when it
finishes. When the pool is full and a running request needs another block,
vLLM preempts a request: it pauses the request, frees its blocks, and
computes them again later. The counter `vllm:num_preemptions_total` counts
these events.

**This model is a hybrid.** Only 6 of its 52 layers use attention, so its KV
cache grows slowly as a request gets longer. Its 23 Mamba layers keep a
fixed-size state for each request instead. The state is the same size for a
short request and a long one. vLLM stores both kinds in the same pool. So on
this model, the number of requests fills the pool more than their length does.
On a model with attention in every layer, length matters much more.

**The settings.** Three flags decide most of the behavior:

| Flag | What it limits | Default on an A100 in vLLM v0.35 |
|---|---|---|
| `--gpu-memory-utilization` | The share of GPU memory that vLLM takes. The KV cache gets what the weights and the runtime don't use. | 0.9 |
| `--max-num-seqs` | The number of requests that run at once. The rest wait in a queue. | 256 |
| `--max-model-len` | The length of the longest request, prompt and answer together | The model's maximum. `serve.sh` sets 32768. |

vLLM picks some defaults for each GPU at startup. On an H100, for example,
the default for `--max-num-seqs` is 1024.

## Predict

1. As concurrency goes from 1 to 128, what happens to the output tokens each
   second of the whole server? What happens to the speed that one user sees?
2. With `--max-num-seqs 16` at concurrency 64, where do the other 48
   requests wait? Which number in the report shows the wait?
3. With `--gpu-memory-utilization 0.70`, the KV cache pool is smaller. With
   long answers at high concurrency, what does the engine do when the pool
   fills?
4. What happens if `--gpu-memory-utilization` is too small for the weights?

## Run

Work in a shell on the host. Use `task ssh` from your laptop to open one.

1. Load the helpers into your shell, and read them:

   ```sh
   source ~/lab/tools.sh
   cat ~/lab/tools.sh
   ```

2. Open a second shell on the host with `task ssh` in another laptop
   terminal. Watch the engine's gauges there during every run.

   ```sh
   watch -n 2 "curl -s localhost:8000/metrics | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)'"
   ```

3. In the first shell, run a short sweep against the baseline from Lab 01.
   `R1K` holds the dataset flags: random prompts of 1,024 tokens, and answers
   of exactly 256 tokens. The sweep takes about 10 minutes.

   ```sh
   R1K="--dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos"
   for c in 1 8 32 64 128; do
     bench 02-sweep-c$c $R1K --max-concurrency $c --num-prompts $(( c < 8 ? 32 : 4 * c ))
   done
   report ~/lab/results/02-sweep-*.json
   ```

   Compare two speeds in each row: `out tok/s` for the whole server, and
   1,000 divided by `TPOT p50` for one user. Decide the slowest speed that you
   would accept as a user. Then find the highest concurrency in the table that
   still meets it.

4. **Cap the batch.** Restart the engine with `--max-num-seqs 16`, and run
   concurrency 64 again. `ready` waits until the restarted engine answers.

   ```sh
   ~/lab/serve.sh --max-num-seqs 16; ready
   bench 02-seqs16-c64 $R1K --max-concurrency 64 --num-prompts 256
   report ~/lab/results/02-*-c64.json
   ```

5. **Shrink the KV cache.** Run long answers, 2,048 tokens each, at
   concurrency 128, first on the baseline and then with a smaller memory
   share. Note the `KV cache size` line from each start, and the growth of
   `vllm:num_preemptions_total` that `bench` prints after each run.

   ```sh
   LONG="--dataset-name random --random-input-len 1024 --random-output-len 2048 --ignore-eos --max-concurrency 128 --num-prompts 128"
   ~/lab/serve.sh; ready
   docker logs vllm 2>&1 | grep 'KV cache size'
   bench 02-base-long $LONG
   ~/lab/serve.sh --gpu-memory-utilization 0.70; ready
   docker logs vllm 2>&1 | grep 'KV cache size'
   bench 02-mem70-long $LONG
   ```

6. **Break it, twice.** First, give vLLM less memory than the weights need.
   Then give it enough for the weights, but ask for a context that the rest
   can't hold. `ready` prints the errors in the log when the engine exits. Read
   each error. If both say `No available memory`, use 0.65 in the second one.

   ```sh
   ~/lab/serve.sh --gpu-memory-utilization 0.45; ready
   ~/lab/serve.sh --gpu-memory-utilization 0.60 --max-model-len 1048576; ready
   ```

7. Print all the results, and start the baseline again for Lab 03:

   ```sh
   report ~/lab/results/02-*.json
   ~/lab/serve.sh; ready
   ```

## Debrief

<details>
<summary>Open after you compare your predictions</summary>

1. **The server gets faster, and each user gets slower.** To make one token
   for every running request, the GPU reads the weights that it needs once. So
   at low concurrency, an extra request costs little, and throughput rises
   fast. As the batch grows, the GPU has more to compute in each step. Each
   extra request then adds less throughput and slows down everyone else.

   So don't choose the concurrency with the highest throughput. Choose the
   slowest speed that you accept for one user, then find the highest
   concurrency that still meets it. That number is the capacity of this GPU for
   your use. If you need more users than that, add a GPU.

   The right speed depends on the job:

   - In plain chat, the answer only has to stream faster than people read.
   - A reasoning model writes its thinking first, so a slow stream is a long
     wait before the answer starts. Coding agents make many such calls in a
     row, so they need even more speed.
   - In a batch job, nobody watches the tokens arrive, so total throughput is
     the goal.

   `--max-num-seqs` enforces your choice, as step 4 shows.
2. **They wait in the engine's queue.** `num_requests_waiting` shows the
   queue, and TTFT shows the wait, because TTFT includes queue time. TPOT can
   get better, because the batch is smaller. A batch cap protects the speed
   of the requests that run, and moves the wait to the start of the others.
3. **It queues new requests, then preempts running ones.** The pool fills, so vLLM pauses some requests
   and computes their KV cache again later. That costs throughput and adds
   latency spikes. The fixes are more memory for the engine, or fewer requests
   at once with `--max-num-seqs`. On this hybrid model, fewer requests at once
   helps most, because each one holds a full Mamba state. Another common fix is
   an FP8 KV cache, with `--kv-cache-dtype fp8`. This model already uses one,
   because its own configuration asks for it. If
   neither run preempted, raise the concurrency until one does.
4. **The engine refuses to start.** The first error says that no memory is
   left for the cache blocks. The second says that one request of
   `--max-model-len` tokens doesn't fit. Each error names the flags to change. In production, a server
   that fails at startup almost always has a configuration problem, not a
   bug: a memory share, a context length, or a GPU that another process holds.

</details>

## Go further

- Run an open loop. Replace `--max-concurrency` with `--request-rate`, and
  find the rate where TTFT rises fast.

  ```sh
  bench 02-open-r4 $R1K --num-prompts 300 --request-rate 4
  ```

- Run the sweep with long prompts and short answers, which is the shape of
  retrieval traffic. Which number gets worse first?

  ```sh
  for c in 1 8 32; do
    bench 02-rag-c$c --dataset-name random --random-input-len 8000 --random-output-len 128 \
      --ignore-eos --max-concurrency $c --num-prompts $(( c < 8 ? 32 : 4 * c ))
  done
  report ~/lab/results/02-rag-*.json
  ```

- `--max-num-batched-tokens` limits the tokens in one engine step. On the
  A100 the default is 2,048, and on the H100 it is 8,192. Try 8,192 with the
  long prompts above. TTFT falls, and the pauses between tokens of other
  requests get longer.
