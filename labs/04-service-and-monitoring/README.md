# Lab 04: Run it as a service, and watch it

| Time | Instance | Cost | Serves |
|---|---|---|---|
| About 45 minutes | `gpu_1x_a100_sxm4` | About $1.50 | The baseline, as a systemd service, with Prometheus and Grafana beside it |

In this lab, you turn the hand-started engine into a service that restarts
itself and starts at boot. Then you collect its metrics and the GPU's metrics
in Prometheus, and you build a Grafana dashboard that shows a load test live.

## Why this matters

`~/lab/serve.sh` is fine for experiments. A server that other people depend
on needs three more things: something that restarts it when it crashes,
logs that you can search after the fact, and metrics with history. This lab
builds all three from parts that you can read.

## Concepts

**Two ways to keep a container running.** Docker can restart a container
itself, with `--restart unless-stopped`. systemd can run `docker run` as a
service. This lab uses both:

- The engine runs as a systemd unit. The unit removes a leftover container
  before each start, waits for Docker at boot, sends the engine's output to
  the journal, and limits how fast it restarts.
- The monitoring containers use Docker's restart policy. They have no
  startup order or cleanup to manage.

systemd watches the `docker run` process, not the container. If that
process dies while the container keeps running, the two disagree. For that
reason, the unit stops the container by name and removes it before each
start. Podman's Quadlet files avoid this, because systemd then runs the
container itself.

**The metrics pipeline.**

```
  vLLM          /metrics on 127.0.0.1:8000  ─┐
  dcgm-exporter /metrics on 127.0.0.1:9400  ─┼─▶  Prometheus, 127.0.0.1:9090  ─▶  Grafana, 127.0.0.1:3000
                                             │    scrapes every 5 s, stores           queries Prometheus
                                             │    the history
```

- vLLM serves its own metrics: the queue, KV cache usage, token counts, and
  latency histograms.
- vLLM can't see the GPU's utilization, power, or temperature. NVIDIA's
  `dcgm-exporter` reads them from the driver and serves them in the same format.
- Prometheus pulls both endpoints on a fixed interval, called a scrape. It
  keeps the history. Each target also gets an `up` metric, which is 0 when a
  scrape fails.
- Grafana stores no data. It sends PromQL queries to Prometheus and draws
  the answers.

Every service listens on `127.0.0.1` only. `task tunnel` forwards ports 8000,
3000, and 9090 to your laptop over SSH.

## Predict

1. You run `docker kill vllm`. What does systemd do? About how long until
   the API answers again?
2. During that restart, what does Prometheus record for the `vllm` target?
3. During a load test, which GPU metric do you expect near its maximum:
   utilization, memory used, or power? Which one is high even with no load?

## Run

Work in a shell on the host. Lab 03 stopped the hand-started engine. If it
still runs, stop it with `docker rm -f vllm`.

### The engine as a service

1. Write the unit file. It is the same `docker run` as `~/lab/serve.sh`, in
   the foreground and with `--rm`, so systemd sees the engine's exit and its
   output. A backslash at the end of a line continues it, as in a shell.

   ```sh
   sudo tee /etc/systemd/system/vllm.service >/dev/null <<'EOF'
   [Unit]
   Description=vLLM engine: Nemotron 3.5 Lightning, 4-bit
   After=docker.service
   Requires=docker.service

   [Service]
   ExecStartPre=-/usr/bin/docker rm -f vllm
   ExecStart=/usr/bin/docker run --rm --name vllm \
     --gpus all --ipc=host --network host \
     -v /home/ubuntu/cache/hf:/root/.cache/huggingface \
     -v /home/ubuntu/cache/vllm:/root/.cache/vllm \
     -e VLLM_HUMMING_MOE_GEMM_TYPE=indexed \
     vllm/vllm-openai:v0.35.0 nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
     --host 127.0.0.1 --port 8000 \
     --max-model-len 32768 --gpu-memory-utilization 0.90 \
     --enable-prefix-caching \
     --moe-backend humming --linear-backend humming \
     --mamba-backend flashinfer --mamba-ssu-algorithm simple \
     --reasoning-parser nemotron_v3 \
     --enable-auto-tool-choice --tool-call-parser qwen3_coder
   ExecStop=/usr/bin/docker stop -t 30 vllm
   Restart=on-failure
   RestartSec=10

   [Install]
   WantedBy=multi-user.target
   EOF
   ```

2. Load the unit, start it now and at every boot, and follow its log in the
   journal until `Application startup complete`. Then press Ctrl-C.

   ```sh
   sudo systemctl daemon-reload
   sudo systemctl enable --now vllm
   sudo journalctl -u vllm -f
   ```

3. Check the service, and wait for the API:

   ```sh
   systemctl status vllm --no-pager
   source ~/lab/tools.sh
   ready
   ```

4. Crash the engine, and watch systemd bring it back. For the first 10
   seconds, there is no container at all, so wait before you run `ready`. Then
   find the restart in the journal.

   ```sh
   docker kill vllm
   sleep 2; systemctl status vllm --no-pager
   sleep 15; ready
   sudo journalctl -u vllm --since '-5 min' --no-pager | grep -E 'Main process exited|Scheduled restart|Started'
   ```

### Metrics

5. Start the GPU exporter, and read three of its metrics:

   ```sh
   docker run -d --name dcgm-exporter --restart unless-stopped \
     --gpus all --cap-add SYS_ADMIN --network host \
     nvcr.io/nvidia/k8s/dcgm-exporter:4.6.1-4.8.4-distroless -a 127.0.0.1:9400
   sleep 10
   curl -s localhost:9400/metrics | grep -E '^DCGM_FI_DEV_(GPU_UTIL|FB_USED|POWER_USAGE)'
   ```

6. Write the Prometheus configuration, start Prometheus, and check that both
   targets are up:

   ```sh
   mkdir -p ~/monitoring
   cat > ~/monitoring/prometheus.yml <<'EOF'
   global:
     scrape_interval: 5s
   scrape_configs:
     - job_name: vllm
       static_configs:
         - targets: ['127.0.0.1:8000']
     - job_name: gpu
       static_configs:
         - targets: ['127.0.0.1:9400']
   EOF
   docker run -d --name prometheus --restart unless-stopped --network host \
     -v ~/monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro \
     prom/prometheus:v3.13.7 \
     --config.file=/etc/prometheus/prometheus.yml --storage.tsdb.path=/prometheus \
     --web.listen-address=127.0.0.1:9090
   sleep 10
   curl -s localhost:9090/api/v1/targets | jq '.data.activeTargets[] | {job: .labels.job, health}'
   ```

7. Write a Grafana data source that points at Prometheus, and start Grafana.
   Grafana reads every file in its provisioning directory at startup.

   ```sh
   cat > ~/monitoring/datasource.yaml <<'EOF'
   apiVersion: 1
   datasources:
     - name: Prometheus
       type: prometheus
       access: proxy
       url: http://127.0.0.1:9090
       isDefault: true
   EOF
   docker run -d --name grafana --restart unless-stopped --network host \
     -e GF_SERVER_HTTP_ADDR=127.0.0.1 \
     -v ~/monitoring/datasource.yaml:/etc/grafana/provisioning/datasources/prometheus.yaml:ro \
     grafana/grafana:13.3.2
   ```

8. On your laptop, in this repo, start the tunnel and leave it open:

   ```sh
   task tunnel
   ```

9. Open `http://localhost:3000`, and sign in as `admin` with the password
   `admin`. Grafana asks for a new password. Create a dashboard, and add one panel for each query:

   | Panel | PromQL |
   |---|---|
   | Requests running and waiting | `vllm:num_requests_running` and `vllm:num_requests_waiting` |
   | KV cache usage, 0 to 1 | `vllm:kv_cache_usage_perc` |
   | Output tokens each second | `rate(vllm:generation_tokens_total[1m])` |
   | Time to first token, 95th percentile | `histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[1m])))` |
   | Time between tokens, 95th percentile | `histogram_quantile(0.95, sum by (le) (rate(vllm:inter_token_latency_seconds_bucket[1m])))` |
   | Preemptions each second | `rate(vllm:num_preemptions_total[1m])` |
   | Engine up | `up{job="vllm"}` |
   | GPU utilization, % | `DCGM_FI_DEV_GPU_UTIL` |
   | GPU memory used, MiB | `DCGM_FI_DEV_FB_USED` |
   | GPU power, W | `DCGM_FI_DEV_POWER_USAGE` |

   Set the dashboard to refresh every 5 seconds and to show the last 15 minutes.

10. On the host, run load while you watch the dashboard:

    ```sh
    R1K="--dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos"
    for c in 1 8 32 64; do
      bench 04-c$c $R1K --max-concurrency $c --num-prompts $(( c < 8 ? 32 : 4 * c ))
    done
    ```

11. Start one more run, and kill the engine in the middle of it from a second
    host shell. Watch the dashboard while systemd restarts the engine.

    ```sh
    bench 04-crash $R1K --max-concurrency 32 --num-prompts 512
    ```

    In the second shell:

    ```sh
    docker kill vllm
    ```

    The bench run reports failed requests. It can also print negative growth,
    because the new engine's counters start again from zero.

## Debrief

<details>
<summary>Open after you compare your predictions</summary>

1. **systemd restarts it after 10 seconds.** The `docker run` process exits
   with an error, so `Restart=on-failure` applies, and `RestartSec=10` sets
   the delay. The unit removes any leftover container, then runs the engine
   again. The weights are in the host's cache and the compiled code is in
   `~/cache/vllm`, so the API answers again in about a minute or two. That
   time is the real cost of a crash, and the reason that production servers
   run more than one replica behind a load balancer.
2. **`up` is 0 for those scrapes.** Prometheus records the failed scrapes and
   no samples from vLLM, so the engine's panels show a gap. When vLLM starts
   again, its counters start again from zero. `rate()` treats a counter that
   falls as a restart, so the rate panels stay correct. The `up{job="vllm"} == 0`
   condition is a good first alert.
3. **Utilization and power follow the load. Memory used doesn't.** GPU
   utilization and power rise and fall with the requests in flight. Memory
   used stays near 90% from the moment the engine starts, because vLLM takes
   its whole `--gpu-memory-utilization` share at startup, as Lab 01 showed.
   To see how full the KV cache is, read `vllm:kv_cache_usage_perc`, not the
   GPU's memory. GPU utilization only means that a kernel was running, not
   how hard the GPU worked, so read it next to the token rate.

</details>

## Go further

- Add an alert rule. Put this in `~/monitoring/rules.yml`, add
  `rule_files: [/etc/prometheus/rules.yml]` to `prometheus.yml`, mount the
  file, and start Prometheus again. Find the alert on the Alerts page of
  Prometheus after a `docker kill vllm`.

  ```yaml
  groups:
    - name: vllm
      rules:
        - alert: VLLMDown
          expr: up{job="vllm"} == 0
          for: 30s
  ```

- Require an API key. Put `VLLM_API_KEY=<a long random string>` in
  `/etc/vllm/vllm.env` with mode 0600, add `EnvironmentFile=/etc/vllm/vllm.env`
  to the unit, and pass `-e VLLM_API_KEY` to `docker run`. Clients then send
  `Authorization: Bearer <key>`. `/metrics` stays open. `ready` and `bench`
  don't send a key, so they stop working until you add one to `tools.sh`.
- Break the unit on purpose. Misspell a flag, restart the service, and run
  `sudo journalctl -u vllm -f`. `Restart=on-failure` tries again every 10 seconds,
  forever. A restart policy repairs a crash. It doesn't repair a mistake.
- Change a flag the way an operator does. Use `sudo systemctl edit --full vllm`
  to add `--max-num-seqs 64`, then `sudo systemctl restart vllm`. Find the
  change in the `non-default args` line with `sudo journalctl -u vllm | grep 'non-default args'`.
- Export your dashboard as JSON from Grafana, and commit it to your copy of
  this repo. Grafana can provision dashboards from files, as it did the data source.

## Clean up

The instance bills until you terminate it. On your laptop, in this repo,
copy the results, then terminate the instance:

```sh
scp -r -F .lab/ssh_config gpu:lab/results ./results
task tf:destroy
```
