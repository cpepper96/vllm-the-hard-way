# vLLM the hard way

This workshop sets up LLM inference on one GPU machine by hand, one piece
at a time. You start with a bare cloud GPU and end with a vLLM server that
runs as a service, restarts itself, and has a Grafana dashboard. You type the
first `docker run` yourself, read the log lines that matter, and write each
config file by hand. After that, two short scripts save you the retyping. You
read both before you use them.

It's modeled on Kelsey Hightower's
[Kubernetes The Hard Way](https://github.com/kelseyhightower/kubernetes-the-hard-way).
It's for engineers who know Linux, containers, and Terraform, and want to
know what an inference deployment is made of.

You rent one GPU virtual machine (VM) on [Lambda](https://lambda.ai), a
40 GB A100. The engine is [vLLM](https://docs.vllm.ai). The model is
NVIDIA's Nemotron 3.5 Lightning, an open-weight mixture-of-experts model
with 30B parameters, in NVIDIA's 4-bit build.

## The labs

| # | Lab | You learn | Time | Cost |
|---|---|---|---|---|
| 00 | [The GPU host](labs/00-gpu-host/) | the driver, the container toolkit, how a container gets a GPU, CUDA forward compatibility | 40 min | ~$1.50 |
| 01 | [Your first vLLM server](labs/01-first-server/) | the `docker run`, the startup log, the API, the metrics, a model on disk | 35 min | ~$1.25 |
| 02 | [Load and the KV cache](labs/02-load-and-kv-cache/) | load testing, the KV cache, queueing, preemption, startup failures | 45 min | ~$1.50 |
| 03 | [Speculative decoding](labs/03-speculative-decoding/) | n-gram drafts, a trained draft model, and when each helps | 40 min | ~$1.50 |
| 04 | [Run it as a service, and watch it](labs/04-service-and-monitoring/) | systemd, journald, Prometheus, `dcgm-exporter`, Grafana | 45 min | ~$1.50 |

All five take about 3.5 hours and cost about $7. To fit in 3 hours, skip the
draft-model half of Lab 03. The costs use Lambda's on-demand price of about $1.99 an hour for a `gpu_1x_a100_sxm4` in December
2026. `task capacity` shows the current prices.

## How each lab works

Each lab has these sections:

1. Concepts gives the minimum that you need to know.
2. Predict asks a few questions. Write down your answers before you run anything.
3. Run gives the commands. Except for creating and reaching the instance,
   you type them in a shell on the GPU host.
4. Debrief is collapsed until you open it. Compare it with your predictions.

## Before you start

You need these things:

- A [Lambda](https://lambda.ai) account. Export its API key as
  `LAMBDA_API_KEY`. Keep the key in your environment and never in a tfvars file.
- Your SSH public key, added on the SSH keys page of the Lambda console.
- On your laptop: `terraform` 1.6 or later, [`task`](https://taskfile.dev),
  `ssh`, `jq`, `curl`, and `bash`.

## Control the cost

- Lambda bills an instance from launch until you terminate it. An instance
  can't be stopped. `task tf:destroy` is the only way to end the bill.
- `docker rm -f vllm` on the host stops the engine. In Lab 04, systemd starts it
  again, so use `sudo systemctl stop vllm` there. The instance continues to
  bill either way.
- Your results are in `~/lab/results` on the host, and they go away with the
  instance. Before `task tf:destroy`, copy them to your laptop:
  `scp -r -F .lab/ssh_config gpu:lab/results ./results`.

## Start here

Open [Lab 00](labs/00-gpu-host/). It creates the instance, and each lab
continues from the one before it.

Run every `task` command on your laptop, in this repo. The tasks create the
instance, connect to it, and copy two scripts and a dataset to it. Everything
else you type in a `task ssh` shell on the host.

## Commands

On your laptop, in this repo:

| Command | What it does |
|---|---|
| `task capacity` | Lists Lambda's instance types, each GPU's memory, and the regions that can launch them now. |
| `task tf:init tf:plan tf:apply` | Creates the instance. |
| `task host:connect` | Writes `.lab/ssh_config` and waits for SSH. |
| `task host:bootstrap` | Adds `ubuntu` to the `docker` group, pulls the vLLM image, and copies `host/` and `datasets/` to `~/lab`. |
| `task ssh` | Opens a shell on the host. |
| `task tunnel` | Forwards the host's ports 8000 (vLLM), 3000 (Grafana), and 9090 (Prometheus) to your laptop. |
| `task tf:destroy` | Terminates the instance. |

On the host, from Lab 02 on, after `source ~/lab/tools.sh`:

| Command | What it does |
|---|---|
| `~/lab/serve.sh [vLLM flags]` | Replaces the engine with the baseline plus your flags. |
| `ready` | Waits until the engine answers, or prints the errors in its log if it exited. |
| `bench NAME [bench flags]` | Runs `vllm bench serve` in a second container, saves `~/lab/results/NAME.json`, and prints the engine counters that changed. |
| `report FILES` | Prints one row for each result file. |
| `metrics` | Prints the queue, KV cache usage, prefix cache, preemption, and draft counters. |

Each one is a few lines in `host/serve.sh` or `host/tools.sh`. Read them.

## Repository layout

```
labs/NN-*/     one guide for each lab
host/          serve.sh and tools.sh, copied to ~/lab on the GPU host
datasets/      the copy-edit prompts for Lab 03, and the script that makes them
terraform/     one Lambda GPU instance
scripts/       the scripts that the tasks run: tf.sh and host.sh
results/       benchmark output that you copy from the host (not committed)
.lab/          SSH config and known_hosts for the current instance (not committed)
```

## Versions

| Component | Version |
|---|---|
| vLLM image | `vllm/vllm-openai:v0.35.0` (CUDA 13.2.1) |
| Model | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` |
| Draft model, Lab 03 | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark` |
| Lambda Terraform provider | `squat/lambda` `= 0.1.3`, a community provider |
| Prometheus | `prom/prometheus:v3.13.7` |
| Grafana | `grafana/grafana:13.3.2` |
| DCGM exporter | `nvcr.io/nvidia/k8s/dcgm-exporter:4.6.1-4.8.4-distroless` |

## Known problems

- Lambda's A100 and H100 instances sometimes sell out. Run `task capacity`
  before `task tf:apply`. Lab 00 lists the GPUs that work instead.
- Lambda's image had driver 570 in December 2026, and the vLLM image uses
  CUDA 13.2. It works through CUDA forward compatibility. Lab 00 shows how.
- NVIDIA's A100 recipe for this model is for the 80 GB card. It also runs on
  the 40 GB card that these labs use.
- NVIDIA's recipe also passes `--mamba-cache-mode align`. vLLM v0.35.0 has no
  such flag, so `host/serve.sh` leaves it out.
- NVIDIA lists Hopper and Blackwell GPUs for the DSpark draft model, not the
  A100. It runs on the A100 with the `kv_cache_dtype` setting that Lab 03 uses.
