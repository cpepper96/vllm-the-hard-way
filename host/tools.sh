# Lab helpers for the GPU host, from Lab 02 on. Load them in your shell:
#   source ~/lab/tools.sh
# Each one is a few lines. Read them, copy them, change them.

IMAGE=vllm/vllm-openai:v0.35.0
URL=http://127.0.0.1:8000

# The model the engine serves. Fails if no engine answers.
model() { curl -fsS "$URL/v1/models" | jq -r '.data[0].id' | grep .; }

# Wait until the engine answers, after ~/lab/serve.sh: ~/lab/serve.sh --max-num-seqs 16; ready
# If the engine exits, print the errors in its log instead. The last lines are
# only the API server giving up. The cause is earlier, from EngineCore. It expects the container
# to exist, so after a crash in Lab 04, wait for systemd to start a new one.
ready() {
  until curl -fsS -o /dev/null "$URL/health" 2>/dev/null; do
    if [ "$(docker inspect -f '{{.State.Running}}' vllm 2>/dev/null)" != true ]; then
      echo "the engine exited. Errors in its log (all of it: docker logs vllm):"
      docker logs vllm 2>&1 | grep -E '[A-Za-z]*(Error|Exception):' | sort -u | tail -n 15
      return 1
    fi
    sleep 5
  done
  echo "ready: $(model)"
}

# The engine's counters and gauges that the labs read, one "name value" per
# line, with the labels dropped. METRICS_URL overrides where they come from.
metrics() {
  curl -fsS "${METRICS_URL:-$URL/metrics}" \
    | grep -E '^vllm:(num_requests_(running|waiting)|kv_cache_usage_perc|num_preemptions|prompt_tokens|generation_tokens|prefix_cache_(queries|hits)|spec_decode_num_(drafts|draft_tokens|accepted_tokens))(_total)?[{ ]' \
    | sed 's/{[^}]*}//'
}

# How much each counter grew between two metrics snapshots.
delta() { awk 'NR == FNR { b[$1] = $2; next } $1 ~ /_total$/ { printf "%-48s %14.0f\n", $1, $2 - b[$1] }' "$1" "$2"; }

# vllm bench serve, in a second container next to the engine. NAME names the
# result, ~/lab/results/NAME.json. The other arguments are bench flags:
#   bench 02-c16 --dataset-name random --random-input-len 1024 \
#     --random-output-len 256 --ignore-eos --num-prompts 200 --max-concurrency 16
# Prints the command it runs, then the engine counters that changed during the run.
bench() (
  name="${1:?usage: bench NAME [vllm bench serve flags]}"
  shift
  mkdir -p ~/lab/results
  m="$(model)" || { echo "no engine at $URL. Run: ready"; return 1; }
  metrics > ~/lab/results/"$name".before
  set -x
  docker run --rm --network host \
    -v ~/cache/hf:/root/.cache/huggingface -v ~/lab:/lab \
    --entrypoint vllm "$IMAGE" bench serve \
    --base-url "$URL" --model "$m" --seed 0 --num-warmups 4 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --result-dir /lab/results --result-filename "$name.json" \
    "$@"
  { set +x; } 2>/dev/null
  metrics > ~/lab/results/"$name".after
  echo "engine counters during $name (warmups included):"
  delta ~/lab/results/"$name".before ~/lab/results/"$name".after
)

# One row per bench result: report ~/lab/results/02-*.json
report() {
  {
    printf 'run\tconc\tok\treq/s\tout tok/s\tTTFT p50\tTTFT p99\tTPOT p50\tITL p99\tE2E p50\n'
    jq -r '[(input_filename | sub(".*/"; "") | sub("[.]json$"; "")),
            .max_concurrency, .completed,
            (.request_throughput * 10 | round / 10), (.output_throughput | round),
            (.median_ttft_ms | round), (.p99_ttft_ms | round),
            (.median_tpot_ms * 10 | round / 10), (.p99_itl_ms * 10 | round / 10),
            (.median_e2el_ms | round)] | @tsv' "$@" | sort -t "$(printf '\t')" -k2,2n
  } | column -t -s "$(printf '\t')"
}
