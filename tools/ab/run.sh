#!/usr/bin/env bash
# Env-only A/B of engine flags (tools/ab/arms.txt, or ARMS_FILE) on the image start.sh already runs, at TP=2. Run on
# spark1 from the recipe root with the server idle (every arm restarts both ranks, so nothing else should be using it):
#
#   mkdir -p work/ab/out && setsid nohup bash tools/ab/run.sh decode > work/ab/out/run-decode.log 2>&1 < /dev/null &
#
# SKIP_MULTI=1 skips the x2/x4 cells (decode groups). PROMPTS="code count" adds x1 cells on those bench.py
# --decode-prompt texts (decode-<p>.json, m0-<p>/m1-<p>.txt). XREPS sets the x1 reps (default 5). GROUP: a group named
# in the arms file (decode, prefill, confirm, ...) or all; every group but prefill runs the decode cells.
# ARMS="ctl1 l2stage ctl2" runs just those arms (in that order). OUT (default work/ab/out) is where results go.
# Every arm restarts both ranks (~5 min boot) with PREPARE=0 (never builds or rebuilds an image) and its flags plus
# TF_INKLING2_ROUND_PROFILE=1 (patch 0101's /metrics counters), then: one warmup request, the group's bench cells with
# /metrics snapshots around each, exact.py (informational). The .env config with no extra flags ("production") is
# restarted at the end, also on failure or interrupt. Score with: python3 -I tools/ab/score.py work/ab/out
#
# Idle gate: waits until tensorfold:requests_running has read 0 for 60 s (IDLE_WAIT, default 1800 s, then aborts;
# FORCE=1 skips the gate). Durations: a 7-arm decode group ~70 min; a 5-arm prefill group ~50 min.
set -uo pipefail
cd "$(dirname "$0")/../.."
D=tools/ab
ARMS_FILE=${ARMS_FILE:-$D/arms.txt}
OUT=${OUT:-work/ab/out}
GROUP=${1:-decode}
mkdir -p "$OUT"

# Nothing inherited may override the .env or leak into an arm.
for v in $(compgen -e | grep -E '^TF_INKLING2_' || true); do unset "$v"; done
envval() { sed -n "s/^$1=//p" .env | tail -1; }
PORT=${PORT:-$(envval PORT)}; PORT=${PORT:-8888}
C=${CONTAINER_NAME:-$(envval CONTAINER_NAME)}; C=${C:-inkling2-small-tf}
export API_URL="http://127.0.0.1:$PORT"
export API_KEY="${API_KEY:-$(envval TENSORFOLD_API_KEY)}"
AUTH=(); [[ -z "$API_KEY" ]] || AUTH=(-H "Authorization: Bearer $API_KEY")
SALT=${SALT:-ab1}

log() { echo "$(date -u +%FT%TZ) $*"; }
metrics() { curl -s -m 15 "${AUTH[@]}" "$API_URL/metrics" > "$1" || echo "# scrape failed" > "$1"; }
running() { curl -s -m 10 "${AUTH[@]}" "$API_URL/metrics" | awk '/^tensorfold:requests_running[ {]/ {s += $NF} END {print s + 0}'; }
healthy() { curl -sf -m 5 "$API_URL/health" > /dev/null; }
model() { curl -s -m 10 "${AUTH[@]}" "$API_URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])'; }

idle_gate() {
  [[ "${FORCE:-0}" == 1 ]] && { log "FORCE=1: idle gate skipped"; return 0; }
  local quiet=0 waited=0
  while (( quiet < 60 )); do
    if healthy && [[ "$(running)" == 0 ]]; then quiet=$((quiet + 5)); else quiet=0; fi
    (( waited >= ${IDLE_WAIT:-1800} )) && { log "production never idle for 60 s in ${IDLE_WAIT:-1800} s: not starting"; exit 3; }
    sleep 5; waited=$((waited + 5))
  done
  log "production idle (requests_running 0 for 60 s)"
}

restart() {   # restart [VAR=value ...]: both ranks, the .env plus these, PREPARE=0
  local logf=$1; shift
  env "$@" PREPARE=0 ./start.sh restart > "$logf" 2>&1
  local rc=$?
  # start.sh restart returns once the ranks are ready or have failed: after a failure only allow a short grace.
  local tries=120; (( rc == 0 )) || tries=12
  for _ in $(seq "$tries"); do healthy && break; sleep 5; done
  healthy || { log "health never came back (start.sh rc=$rc; see $logf)"; return 1; }
  (( rc == 0 )) || log "start.sh rc=$rc but /health is up (see $logf)"
  return 0
}

restored=0
restore() {
  (( restored )) && return; restored=1
  log "restoring production (.env only)"
  if restart "$OUT/restore.log"; then
    log "restored: $(docker inspect -f '{{.Config.Image}}' "$C") health ok"
  else
    log "RESTORE FAILED: run ./start.sh restart by hand"
  fi
}
grep -qE "^[a-z0-9]+ +$GROUP( |\$)" "$ARMS_FILE" || [[ "$GROUP" == all ]] || { echo "no arms in group $GROUP" >&2; exit 2; }
if [[ -n "${ARMS:-}" ]]; then sel=$ARMS
else sel=$(awk -v g="$GROUP" '!/^#/ && NF >= 2 && (g == "all" || $2 == g) {print $1}' "$ARMS_FILE" | tr '\n' ' ')
fi
log "group $GROUP, arms: $sel"
log "production image $(docker inspect -f '{{.Config.Image}}' "$C") patches $(docker inspect -f '{{index .Config.Labels "tf.patches"}}' "$(docker inspect -f '{{.Config.Image}}' "$C")")"
idle_gate
MODEL=${MODEL:-$(model)}; export MODEL
log "model $MODEL at $API_URL"
# From the first restart on, any exit (failure, interrupt) puts production back.
trap restore EXIT
trap 'exit 130' INT TERM HUP

for arm in $sel; do
  line=$(awk -v a="$arm" '!/^#/ && $1 == a' "$ARMS_FILE")
  [[ -n "$line" ]] || { log "no arm $arm in $ARMS_FILE: skipped"; continue; }
  grp=$(awk '{print $2}' <<<"$line")
  flags=($(awk '{for (i = 3; i <= NF; i++) print $i}' <<<"$line"))
  A=$OUT/$arm; mkdir -p "$A"
  # An arm may name its own image (IMAGE=...): start.sh ships images only through prepare.sh, which PREPARE=0 skips,
  # so make sure the worker has the same image Id first.
  for fl in "${flags[@]}"; do
    [[ "$fl" == IMAGE=* ]] || continue
    img=${fl#IMAGE=}
    here=$(docker image inspect -f '{{.Id}}' "$img" 2>/dev/null) || { log "$arm: image $img is not on spark1: skipped"; continue 2; }
    w=${WORKER1:-$(envval WORKER1)}; w=${w:-spark2}   # config.sh's default
    if [[ "$(ssh -n -o BatchMode=yes "$w" "docker image inspect -f '{{.Id}}' $img 2>/dev/null")" != "$here" ]]; then
      log "$arm: shipping $img to $w"
      docker save "$img" | ssh -o BatchMode=yes -o Compression=no "$w" docker load > /dev/null || { log "$arm: ship failed: skipped"; continue 2; }
    fi
  done
  log "== $arm ($grp) ${flags[*]:-(no flags)}: restarting"
  if ! restart "$A/restart.log" TF_INKLING2_ROUND_PROFILE=1 "${flags[@]}"; then log "$arm: skipped"; continue; fi
  docker exec "$C" printenv | grep -E '^TF_INKLING2_' | sort > "$A/env.txt"
  docker logs "$C" 2>&1 | grep -E 'inkling2: TF_INKLING2_|ROUND_PROFILE' > "$A/banners.txt" || true
  docker inspect -f '{{.Config.Image}}' "$C" > "$A/image.txt"
  docker inspect -f '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}' "$C" > "$A/mounts.txt"
  printf '%s\n' "${flags[@]}" "TF_INKLING2_ROUND_PROFILE=1" | while IFS= read -r f; do
    if [[ "$f" == IMAGE=* ]]; then grep -qxF "${f#IMAGE=}" "$A/image.txt" || log "$arm: WARNING running $(cat "$A/image.txt"), not ${f#IMAGE=}"
    elif [[ "$f" == TF_* ]]; then grep -qxF "$f" "$A/env.txt" || log "$arm: WARNING $f is not in the container's environment"; fi
  done
  MODEL=$(model) || MODEL=${MODEL:?}; echo "$MODEL" > "$A/model.txt"   # an arm may serve another checkpoint (name)
  python3 -I tools/bench.py --model "$MODEL" --suite decode --reps 1 --decode-tokens 64 --salt warm-$arm > "$A/warmup.txt" 2>&1
  if [[ "$grp" != prefill ]]; then   # decode cells for every group but prefill
    metrics "$A/m0.txt"
    python3 -I tools/bench.py --model "$MODEL" --suite decode --reps "${XREPS:-5}" --decode-tokens 512 --salt "$SALT" \
      --label "$arm" --out "$A/decode.json" > "$A/decode.txt" 2>&1
    metrics "$A/m1.txt"
    for p in ${PROMPTS:-}; do   # extra x1 cells on other prompts (bench.py --decode-prompt): decode-<p>.json
      [[ "$p" == prose ]] && continue
      metrics "$A/m0-$p.txt"
      python3 -I tools/bench.py --model "$MODEL" --suite decode --reps "${XREPS:-5}" --decode-tokens 512 --salt "$SALT" \
        --decode-prompt "$p" --label "$arm" --out "$A/decode-$p.json" > "$A/decode-$p.txt" 2>&1
      metrics "$A/m1-$p.txt"
    done
    [[ "${SKIP_MULTI:-0}" == 1 ]] || python3 -I tools/bench.py --model "$MODEL" --suite multi --streams 2,4 --reps 3 --decode-tokens 512 --salt "$SALT" \
      --label "$arm" --out "$A/multi.json" > "$A/multi.txt" 2>&1
    metrics "$A/m2.txt"
  else
    metrics "$A/m0.txt"
    python3 -I tools/bench.py --model "$MODEL" --suite prefill --prefill-sizes 8192,32768 --reps 3 --salt "$SALT" \
      --label "$arm" --out "$A/prefill.json" > "$A/prefill.txt" 2>&1
    metrics "$A/m1.txt"
  fi
  python3 tools/exact.py > "$A/exact.txt" 2>&1; echo "rc=$?" >> "$A/exact.txt"   # not -I: it imports tools/client.py
  log "$arm done: $(grep -h -E 'decode|aggregate|prefill' "$A"/*.txt 2>/dev/null | grep -i 'tok/s' | tail -3 | tr -s ' ' | tr '\n' ';')"
done
restore
log "finished; score: ARMS_FILE=$ARMS_FILE python3 -I $D/score.py $OUT"
