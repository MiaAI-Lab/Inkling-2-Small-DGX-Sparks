#!/usr/bin/env bash
# A per-kernel GPU profile of the served config at TP=2: the running image and .env wrapped in `nsys launch`, on both
# ranks, three capture windows (x1: one greedy 512-token decode; x4: four at once; p32k: one cold 32K prefill), then
# the .env config ("production") restored. Run on spark1 from the recipe root with the server idle:
#
#   mkdir -p work/ab/profile && setsid nohup bash tools/ab/profile/capture.sh \
#     > work/ab/profile/run.log 2>&1 < /dev/null &
#
# Costs: one image build (one layer over the running image, seconds), one ship of that image to the worker
# (docker save | ssh docker load, as prepare.sh does: the full ~37 GB, a few minutes, once), two restarts (~5 min each).
# About 25 min. The image is tagged tensorfold-inkling2-small:nsys-<patches hash>, never the served tag; PREPARE=0
# throughout. Output (OUT, default work/ab/profile): {x1,x4,p32k}-r{0,1}.nsys-rep and .sqlite, <case>.m{0,1}.txt
# (/metrics around each window, for the round counts) and REPORT.md (tools/nsys_kernels.py on every capture).
# Tracing slows kernels and node-level graph tracing adds per-launch cost: read shares and launch counts, not
# absolute ms, and compare ms a round only to the untraced figure the same window's /metrics gives.
set -uo pipefail
cd "$(dirname "$0")/../../.."
P=tools/ab/profile
OUT=${OUT:-work/ab/profile}
mkdir -p "$OUT"
for v in $(compgen -e | grep -E '^TF_INKLING2_' || true); do unset "$v"; done
envval() { sed -n "s/^$1=//p" .env | tail -1; }
PORT=${PORT:-$(envval PORT)}; PORT=${PORT:-8888}
C=${CONTAINER_NAME:-$(envval CONTAINER_NAME)}; C=${C:-inkling2-small-tf}
W=${WORKER:-${WORKER1:-$(envval WORKER1)}}; W=${W:-spark2}   # config.sh's default
export API_URL="http://127.0.0.1:$PORT"
export API_KEY="${API_KEY:-$(envval TENSORFOLD_API_KEY)}"
AUTH=(); [[ -z "$API_KEY" ]] || AUTH=(-H "Authorization: Bearer $API_KEY")
log() { echo "$(date -u +%FT%TZ) $*"; }
healthy() { curl -sf -m 5 "$API_URL/health" > /dev/null; }
running() { curl -s -m 10 "${AUTH[@]}" "$API_URL/metrics" | awk '/^tensorfold:requests_running[ {]/ {s += $NF} END {print s + 0}'; }
metrics() { curl -s -m 15 "${AUTH[@]}" "$API_URL/metrics" > "$1" || echo "# scrape failed" > "$1"; }
on() { if [[ $1 == 0 ]]; then bash -c "$2" < /dev/null; else ssh -n -o BatchMode=yes "$W" "$2"; fi; }

PROD_IMAGE=$(docker inspect -f '{{.Config.Image}}' "$C") || { log "container $C is not running"; exit 2; }
HASH=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$PROD_IMAGE")
NSYS_IMAGE=tensorfold-inkling2-small:nsys-$HASH
log "production $PROD_IMAGE (patches $HASH); profile image $NSYS_IMAGE; worker $W"

idle_gate() {
  [[ "${FORCE:-0}" == 1 ]] && return 0
  local quiet=0 waited=0
  while (( quiet < 60 )); do
    if healthy && [[ "$(running)" == 0 ]]; then quiet=$((quiet + 5)); else quiet=0; fi
    (( waited >= ${IDLE_WAIT:-1800} )) && { log "production never idle for 60 s: not starting"; exit 3; }
    sleep 5; waited=$((waited + 5))
  done
  log "production idle"
}
MODEL=${MODEL:-$(curl -s -m 10 "${AUTH[@]}" "$API_URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')}
export MODEL

docker build -q -t "$NSYS_IMAGE" --build-arg BASE="$PROD_IMAGE" "$P" > /dev/null || { log "image build failed"; exit 1; }
# start.sh ships images only through prepare.sh (tp4_ship_image), which PREPARE=0 skips: ship here, while production
# still serves. tp4.sh's own check wants the same image Id on both ranks, so the worker gets this build, not its own.
here=$(docker image inspect -f '{{.Id}}' "$NSYS_IMAGE")
there=$(on 1 "docker image inspect -f '{{.Id}}' $NSYS_IMAGE 2>/dev/null" || true)
if [[ "$here" != "$there" ]]; then
  log "shipping $NSYS_IMAGE to $W (docker save | ssh docker load)"
  docker save "$NSYS_IMAGE" | ssh -o BatchMode=yes -o Compression=no "$W" docker load > /dev/null || { log "ship failed"; exit 1; }
  [[ "$(on 1 "docker image inspect -f '{{.Id}}' $NSYS_IMAGE")" == "$here" ]] || { log "worker image Id differs after ship"; exit 1; }
fi

restart() {
  local logf=$1; shift
  env "$@" PREPARE=0 ./start.sh restart > "$logf" 2>&1; local rc=$?
  for _ in $(seq 120); do healthy && break; sleep 5; done
  healthy || { log "health never came back (rc=$rc, $logf)"; return 1; }
}
restored=0
restore() {
  (( restored )) && return; restored=1
  for r in 0 1; do on $r "docker exec $C nsys stop --session=tf" > /dev/null 2>&1 || true; done
  log "restoring production ($PROD_IMAGE, .env only)"
  restart "$OUT/restore.log" IMAGE="$PROD_IMAGE" && log "restored: $(docker inspect -f '{{.Config.Image}}' "$C")" \
    || log "RESTORE FAILED: run ./start.sh restart by hand"
}
idle_gate
trap restore EXIT
trap 'exit 130' INT TERM HUP

# PROFILE_FLAGS: extra engine flags for the traced run. This recipe's earlier traces (patches 0020, 0033, 0040) were
# taken with TF_INKLING2_PDL=0; if the first window has no kernel rows, retry with PROFILE_FLAGS=TF_INKLING2_PDL=0.
read -r -a PFLAGS <<< "${PROFILE_FLAGS:-}"
log "restarting under nsys${PFLAGS[*]:+ with ${PFLAGS[*]}}"
# PROFILE_CAPS=1: CAP_SYS_ADMIN on both ranks (start.sh). The driver keeps GPU profiling admin-only
# (RmProfilingAdminOnly=1): without the capability CUPTI returns INSUFFICIENT_PRIVILEGES and the capture has no kernel
# rows. The restore below does not set it.
restart "$OUT/restart.log" IMAGE="$NSYS_IMAGE" PROFILE_CAPS=1 TF_INKLING2_ROUND_PROFILE=1 ${PFLAGS[@]+"${PFLAGS[@]}"} || exit 1
for r in 0 1; do log "rank$r: $(on $r "docker inspect -f '{{.Config.Image}}' $C") sessions: $(on $r "docker exec $C nsys sessions list 2>&1 | tail -n +2 | tr '\n' ' '")"; done

# Export with the image's nsys: a host nsys older than the image's cannot read the reports.
nsys_export() {   # nsys_export <report.nsys-rep>: writes <report>.sqlite beside it
  local dir base
  dir=$(cd "$(dirname "$1")" && pwd); base=$(basename "$1" .nsys-rep)
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$dir:/w" --entrypoint /usr/local/cuda/bin/nsys \
    "$PROD_IMAGE" export --type sqlite --force-overwrite true -o "/w/$base.sqlite" "/w/$base.nsys-rep" > /dev/null 2>&1
}
bench() { python3 -I tools/bench.py --model "$MODEL" --salt "prof-$1" "${@:2}"; }
log "warmup"
bench warm1 --suite decode --reps 3 --decode-tokens 256 > "$OUT/warmup.txt" 2>&1
bench warm2 --suite multi --streams 4 --reps 1 --decode-tokens 256 >> "$OUT/warmup.txt" 2>&1
bench warm3 --suite prefill --prefill-sizes 8192 --reps 1 >> "$OUT/warmup.txt" 2>&1

for case in x1 x4 p32k; do
  metrics "$OUT/$case.m0.txt"
  for r in 0 1; do on $r "docker exec $C nsys start --session=tf --sample=none --cpuctxsw=none --output=/tmp/$case-r$r --force-overwrite=true" 2>&1 | tail -1; done
  t0=$(date +%s.%N)
  case $case in
    x1) bench "$case" --suite decode --reps 1 --decode-tokens 512 --out "$OUT/$case.json" > "$OUT/$case.txt" 2>&1 ;;
    x4) bench "$case" --suite multi --streams 4 --reps 1 --decode-tokens 512 --out "$OUT/$case.json" > "$OUT/$case.txt" 2>&1 ;;
    p32k) bench "$case" --suite prefill --prefill-sizes 32768 --reps 1 --out "$OUT/$case.json" > "$OUT/$case.txt" 2>&1 ;;
  esac
  t1=$(date +%s.%N)
  for r in 0 1; do on $r "docker exec $C nsys stop --session=tf" 2>&1 | tail -1; done
  metrics "$OUT/$case.m1.txt"
  log "$case captured ($(python3 -c "print(round($t1 - $t0, 1))") s)"
  if [[ $case == x1 ]]; then
    # A capture without the capability (or with PDL in the way) records only OS-runtime calls: check before going on.
    sleep 15
    docker cp "$C:/tmp/x1-r0.nsys-rep" "$OUT/" > /dev/null 2>&1
    nsys_export "$OUT/x1-r0.nsys-rep"
    k=$(python3 -c 'import sqlite3,sys
try: print(sqlite3.connect(sys.argv[1]).execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0])
except Exception: print(0)' "$OUT/x1-r0.sqlite")
    log "x1 rank 0: $k kernel rows, report $(du -h "$OUT/x1-r0.nsys-rep" 2>/dev/null | cut -f1)"
    if [[ ! -s "$OUT/x1-r0.nsys-rep" || ! -s "$OUT/x1-r0.sqlite" ]]; then
      log "no x1 report or its export failed: stopping here (production is restored); see $OUT"
      exit 4
    elif (( k == 0 )); then
      log "nsys recorded no CUDA kernels: stopping here (production is restored). Read DIAGNOSTIC_EVENT in $OUT/x1-r0.sqlite"
      exit 4
    fi
  fi
done
sleep 20
for case in x1 x4 p32k; do
  docker cp "$C:/tmp/$case-r0.nsys-rep" "$OUT/" > /dev/null || log "no $case-r0 report"
  on 1 "docker cp $C:/tmp/$case-r1.nsys-rep /tmp/" > /dev/null && scp -q "$W:/tmp/$case-r1.nsys-rep" "$OUT/" || log "no $case-r1 report"
done
restore

rounds() { python3 - "$1" "$2" <<'PY'
import re, sys
def get(p):
    d = {}
    for line in open(p):
        m = re.match(r"^tensorfold:(engine_rounds_total|decode_rounds_total)\s+([0-9.eE+-]+)$", line.strip())
        if m: d[m.group(1)] = float(m.group(2))
    return d
a, b = get(sys.argv[1]), get(sys.argv[2])
for k in ("engine_rounds_total", "decode_rounds_total"):
    if k in a and k in b:
        print(int(b[k] - a[k])); break
else:
    print(0)
PY
}
{
  echo "# nsys profile, $(date -u +%F), production patches $HASH"
  echo
  for case in x1 x4 p32k; do
    n=$(rounds "$OUT/$case.m0.txt" "$OUT/$case.m1.txt")
    echo "## $case ($n engine rounds in the window, from /metrics)"
    echo
    for r in 0 1; do
      rep="$OUT/$case-r$r.nsys-rep"; [[ -f "$rep" ]] || { echo "(no rank $r report)"; continue; }
      nsys_export "$rep"
      echo "### rank $r"
      echo
      if (( n > 0 )) && [[ $case != p32k ]]; then
        python3 -I tools/nsys_kernels.py "${rep%.nsys-rep}.sqlite" --rounds "$n" --top 25
      else
        python3 -I tools/nsys_kernels.py "${rep%.nsys-rep}.sqlite" --top 25
      fi
    done
  done
} > "$OUT/REPORT.md" 2>&1
log "finished: $OUT/REPORT.md"
