# Lab 01: Your first vLLM server

| Time | Instance | Cost | Serves |
|---|---|---|---|
| About 35 minutes | `gpu_1x_a100_sxm4` | About $1.25 | `~/lab/serve.sh`, the baseline for labs 01 to 03 |

In this lab, you start vLLM by typing one `docker run` command. Then you read
its command line, its startup log, and its
metrics, and you send it requests from your laptop.

## Why this matters

When an inference service fails or runs slowly, the cause is usually in
three places: the engine's exact command line, about a dozen startup log
lines, and the Prometheus metrics. This lab teaches you to read all three.

## Concepts

**The processes in the container.** `vllm serve` starts three kinds of process:

1. An API server. It serves the OpenAI-compatible HTTP endpoints, such as
   `/v1/completions`, `/v1/chat/completions`, and `/metrics`. It tokenizes the
   input, applies the chat template, and streams tokens back. With
   `--reasoning-parser`, it also moves a reasoning model's `<think>` text into a
   separate field of the response.
2. An engine core, which holds the scheduler and the KV cache manager. At each
   step, the engine core decides which requests run. It also decides how many
   prompt tokens to prefill and which sequences get one more output token.
3. Workers. Each GPU has one worker, which runs the model's forward pass.

**Startup phases.** The phases run in this order:

1. Download the weights, if they aren't in the cache. Step 1 of this lab
   downloads them first, in a separate container, so the download time
   doesn't change the startup timings.
2. Load the weights to the GPU.
3. Compile the model with `torch.compile`.
4. Measure memory use with a test batch.
5. Divide the remaining memory into KV cache blocks.
6. Capture CUDA graphs for common batch sizes.

vLLM saves the compiled code in `~/.cache/vllm` in the container. That
directory is `~/cache/vllm` on the host. A second start with the same flags
reads the saved code and starts faster. CUDA graphs hold GPU memory addresses,
so vLLM captures them again at every start.

**PagedAttention.** The KV cache holds the attention keys and values of each
token, which every later token needs. vLLM stores the KV cache in
fixed-size blocks from one pool, similar to pages in virtual memory. vLLM
allocates the pool at startup. A sequence gets blocks as it grows and returns
them when it finishes. vLLM doesn't reserve the worst-case size for each
request, so little memory is wasted, and many more sequences fit in a batch.
The startup log reports the pool size as `KV cache size`.

**The `docker run` command.** One command starts the engine. Besides the image
and the `vllm serve` flags, it has these parts:

- `--gpus all`, which makes the toolkit add the GPU, as in Lab 00.
- `--ipc=host`, which gives workers on several GPUs enough shared memory.
- `--network host`, which puts the container on the host's network.
- The two cache directories, mounted into the container.
- `VLLM_HUMMING_MOE_GEMM_TYPE`, which goes with the kernel flags below.

Four of the `vllm serve` flags choose GPU kernels: `--moe-backend`,
`--linear-backend`, `--mamba-backend`, and `--mamba-ssu-algorithm`. They come
from NVIDIA's A100 recipe for this model. The two parser flags also depend on
the model. When you change the model, read its model card for these flags first.

**`~/lab/serve.sh`.** You type the command once, in step 2. From then on, this
script runs the same command for you. It passes its own arguments to `vllm serve` after the baseline's
flags. When a flag appears twice, vLLM uses the last one. So
`~/lab/serve.sh --max-num-seqs 16` is the baseline with one setting changed.
The later labs make their variants this way.

**`--host 127.0.0.1`.** The server listens on the host's loopback address
only. Nothing on the instance's public IP address reaches it. Your laptop
connects through `task tunnel`, which forwards `localhost:8000` over SSH.
The tunnel also forwards ports 3000 and 9090, for Grafana and Prometheus in
Lab 04.

## Predict

1. With the weights already on disk, which startup phase takes the longest?
   Which phases are faster at the second start?
2. After the server is ready and idle, how much memory does `nvidia-smi`
   report as used? Is it about 22 GB, the size of the weights, or another number?
3. The startup log says `Maximum concurrency for 32,768 tokens per request: N×`.
   Is N larger or smaller than 10? What does N limit?

## Run

Do steps 1 to 9 in a shell on the host. Open one with `task ssh`.

1. Download the weights, about 22 GB, into the host's cache. The download runs in a throwaway container from the same image.

   ```sh
   docker run --rm -v ~/cache/hf:/root/.cache/huggingface -e HF_XET_HIGH_PERFORMANCE=1 \
     --entrypoint hf vllm/vllm-openai:v0.35.0 download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4
   ```

2. Start the engine, and follow its log. The server is ready when the log
   says `Application startup complete`. Then stop following with Ctrl-C. The
   engine keeps running.

   ```sh
   docker run -d --name vllm \
     --gpus all --ipc=host --network host \
     -v ~/cache/hf:/root/.cache/huggingface \
     -v ~/cache/vllm:/root/.cache/vllm \
     -e VLLM_HUMMING_MOE_GEMM_TYPE=indexed \
     vllm/vllm-openai:v0.35.0 \
     nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
     --host 127.0.0.1 --port 8000 \
     --max-model-len 32768 --gpu-memory-utilization 0.90 \
     --enable-prefix-caching \
     --moe-backend humming --linear-backend humming \
     --mamba-backend flashinfer --mamba-ssu-algorithm simple \
     --reasoning-parser nemotron_v3 \
     --enable-auto-tool-choice --tool-call-parser qwen3_coder
   docker logs -f vllm
   ```

3. Check the health endpoint, then ask Docker for the command that is running.
   Compare it with what you typed.

   ```sh
   curl -s -o /dev/null -w '%{http_code}\n' localhost:8000/health
   docker inspect vllm --format '{{json .Config.Cmd}}' | jq
   ```

4. Read the startup lines that matter. The first line is vLLM's own list of
   the settings that differ from its defaults. In the others, find how long the
   weights took to load, how much memory is left for the KV cache, and how
   many tokens fit in it.

   ```sh
   docker logs vllm 2>&1 | grep -E 'non-default args|Model loading took|Available KV cache memory|KV cache size|Maximum concurrency|Graph capturing finished|init engine'
   ```

5. Read the GPU memory, and the process that holds it:

   ```sh
   nvidia-smi
   ```

6. Send one chat request. Look at every field of the message.

   ```sh
   curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4", "messages": [{"role": "user", "content": "Explain tensor parallelism in two sentences."}]}' \
     | jq '.choices[0].message, .usage'
   ```

7. Read the metrics that the later labs use: requests running and waiting,
   how full the KV cache is, and tokens in and out.

   ```sh
   curl -s localhost:8000/metrics | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|prompt_tokens_total|generation_tokens_total)'
   ```

8. Look at what a model is on disk. The Hugging Face cache keeps each file
   once in `blobs/`, and `snapshots/` links to them by revision. The weights
   are the `.safetensors` files. `config.json` describes the architecture, and
   `hf_quant_config.json` says what the 4-bit build quantized.

   ```sh
   cd ~/cache/hf/hub/models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4
   ls -l snapshots/*/
   du -sh blobs
   jq 'del(.quantization_config)' snapshots/*/config.json
   jq . snapshots/*/hf_quant_config.json | head -40
   cd
   ```

   In `config.json`, find `layers_block_type`. It lists 23 Mamba layers, 23
   mixture-of-experts layers, and only 6 attention layers. Lab 02 shows why
   that matters.

9. Save the startup lines of the first start. Then read the script, and use it
   to start the engine again in a new container. Compare the two starts.

   ```sh
   docker logs vllm 2>&1 | grep -E 'Model loading took|torch.compile|Graph capturing finished|init engine'
   cat ~/lab/serve.sh
   ~/lab/serve.sh
   docker logs -f vllm
   docker logs vllm 2>&1 | grep -E 'Model loading took|torch.compile|Graph capturing finished|init engine'
   ```

10. Send requests from your laptop. In a terminal on your laptop, in this
    repo, start the tunnel and leave it open:

    ```sh
    task tunnel
    ```

    If the tunnel fails because a port is in use on your laptop, forward the
    API only: `TUNNEL_PORTS=8000 task tunnel`.

11. In another terminal on your laptop, list the models and send a chat request:

    ```sh
    curl -s localhost:8000/v1/models | jq
    curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4", "messages": [{"role": "user", "content": "Hi"}]}' | jq
    ```

Any OpenAI SDK or chat UI works the same way. Use the base URL
`http://localhost:8000/v1` and any API key.

## Debrief

<details>
<summary>Open after you compare your predictions</summary>

1. **The longest phase.** Your log has the answer for your machine. It is
   usually weight loading or compilation. At the second start, both are faster:
   the weights come from the page cache, and the compiled code comes from
   `~/cache/vllm`. Graph capture takes about the same time, because it runs
   again at every start. A new machine has neither cache, and it also has to
   download the image and the weights. That is a cold start. An autoscaler pays
   that cost each time it adds a replica, so autoscaling LLM servers is hard.
2. **`nvidia-smi` shows about 90% used**, not 22 GB. At startup, vLLM takes
   its whole `--gpu-memory-utilization` budget. It fills the memory that the
   weights, activations, and graphs don't use with KV cache blocks. A nearly
   full GPU is normal for vLLM and doesn't measure load. To see how much of
   the KV cache is in use, read `vllm:kv_cache_usage_perc` in the metrics.
3. **N is much larger than 10**, probably a few dozen. It is the number of requests that could all use the
   full 32,768-token context at the same time. Real requests use much less
   context, so many more than N requests run at once. The scheduler's real
   limits are the blocks in use and `--max-num-seqs`. A lower
   `--max-model-len` changes N. It doesn't change the size of the pool.
   The first item in Go further shows this.

**Trust the command line, not the configuration.** In this lab, what you
typed and what runs match, because no tool builds the command between them. When a systemd unit, a Helm chart, or an operator builds the command,
the two can differ. For example, vLLM's production-stack Helm chart adds
`--no-enable-prefix-caching` unless you turn prefix caching on, but vLLM
turns it on by default. `docker inspect` and the `non-default args` line show
that kind of difference.

</details>

## Go further

- Make a variant. Run `~/lab/serve.sh --max-model-len 8192`, and confirm
  that `Available KV cache memory` stays the same and that `Maximum concurrency` changes.
  Then run `~/lab/serve.sh` to go back to the baseline.
- Connect a chat UI. With `task tunnel` running, run this command on your
  laptop, then open `localhost:3001`:

  ```sh
  docker run -p 3001:8080 -e OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 \
    -e OPENAI_API_KEY=none ghcr.io/open-webui/open-webui:main
  ```
