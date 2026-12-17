#!/usr/bin/env bash
# P11 learned-correction fixes (Plan B, balanced, listing option A), one click on the server.
# Plan and rules: results_p10_planB/PREREGISTRATION.md, Addenda 4 and 5 (selection rule fixed
# before any pilot result existed).
#
#   Stage 1 pilot    four versions, seed 0, validation only (fields 201-210 + 10 local metro scenarios):
#                    V0_current (kappa 0), V1_wait (kappa 4), V2_metro (kappa 0 + local metro training
#                    scenarios), V3_both (kappa 4 + local metro scenarios)
#   Stage 2 select   scripts/p11_summary.py --select -> SELECTION.json (mechanical rule of Addendum 5),
#                    committed before stage 3 starts
#   Stage 3 formal   selected version, seeds 0-4: test fields 1-10, main field and the observed metro
#                    field (listing draws 7, 0-4), plus the 10 local metro scenarios for the gate
#   Stage 4 summary  scripts/p11_summary.py --final -> SUMMARY.md (C3 and the metro gate)
#
# Every job commits + pushes its own results ("[p11] ..."); git is serialised with flock; a push
# counts as landed only when the remote SHA equals HEAD; rejected pushes rebase and retry.
#
# Usage:   git pull && bash 启动实验_P11服务器.sh
# Options (environment variables)
#   PY=python      interpreter (numpy pandas scipy scikit-learn joblib)
#   NPROC=<n>      parallel jobs (default: min(cores-1, free GB / 4, 5)); each job about 2-3 GB
#                  (the log of every job ends with its peak memory)
#   STAGE=all      all | pilot | formal (formal = stages 3-4, needs SELECTION.json)
#   FORCE=1        rerun jobs whose log already says "done in"
#   AUTO_PUSH=0    leave git untouched
#   SMOKE=1        tiny settings to test the pipeline (minutes, results meaningless), no push
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
STAGE=${STAGE:-all}
FORCE=${FORCE:-0}
AUTO_PUSH=${AUTO_PUSH:-1}
OUT=${OUT:-results_p11_learnfix}
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH} TPMORL_NJOBS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

SEEDS="0 1 2 3 4"; ARGS=""
if [ "${SMOKE:-0}" = 1 ]; then
  SEEDS="0 1"; OUT=${OUT}_smoke; AUTO_PUSH=0
  ARGS="--n-train 2 --n-metro 2 --val-fields 201 202 --n-val-metro 2 --test-fields 1 2 --listings 7"
fi
if [ -z "${NPROC:-}" ]; then
  cores=$( (nproc || getconf _NPROCESSORS_ONLN) 2>/dev/null || echo 2)
  memgb=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo 2>/dev/null || echo 8)
  NPROC=$(( cores - 1 )); m=$(( memgb / 4 )); [ $m -lt $NPROC ] && NPROC=$m
  [ $NPROC -gt 5 ] && NPROC=5; [ $NPROC -lt 1 ] && NPROC=1
fi
mkdir -p "$OUT"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
CODE_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo none)
STAMP=$(date +%Y%m%d_%H%M%S)
GIT_LOCK="$(git rev-parse --git-dir)/p11_publish.lock"     # inside .git: never committed
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$OUT/STATUS.txt"; }

# ---------------------------------------------------------------- git publishing (as in the P7 launcher)
push_branch(){
  set +e
  local try L R before
  for try in 1 2 3 4 5; do
    git push -q origin "HEAD:$BRANCH" >/dev/null 2>&1
    L=$(git rev-parse HEAD); R=$(git ls-remote origin "refs/heads/$BRANCH" 2>/dev/null | cut -f1)
    [ -n "$R" ] && [ "$L" = "$R" ] && return 0
    before=$L
    git pull -q --rebase --autostash origin "$BRANCH" >/dev/null 2>&1 || git rebase --abort >/dev/null 2>&1
    git diff --quiet "$before" HEAD -- src scripts 2>/dev/null \
      || echo "[$(date '+%F %T')] WARN: src/ or scripts/ changed on origin/$BRANCH during the run" >> "$OUT/STATUS.txt"
    sleep $(( try * 5 ))
  done
  return 1
}
commit_push(){   # commit_push <message> <files...>
  [ "$AUTO_PUSH" = 1 ] || return 0
  local msg=$1; shift
  (
    set +e
    flock -w 1800 9 || { echo "[git] lock timeout, not committed: ${msg%%$'\n'*}"; exit 0; }
    local f; for f in "$@"; do [ -e "$f" ] && git add -- "$f" >/dev/null 2>&1; done
    git diff --cached --quiet && exit 0
    git commit -q -m "$msg" || exit 0
    if push_branch; then echo "[git] pushed $(git rev-parse --short HEAD): ${msg%%$'\n'*}"
    else echo "[git] WARN push not landed after 5 tries (committed locally): ${msg%%$'\n'*}"; fi
  ) 9>"$GIT_LOCK"
}
NOTE_PY='
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
print(d.groupby(["kind", "rule"])["ratio"].agg(["mean", "min", "max", "count"]).round(4).to_string())
'
note(){ "$PY" -c "$NOTE_PY" "$1" 2>/dev/null; return 0; }

run_job(){  # run_job <mode> <version> <kappa> <metro_mix> <seed>
  local mode=$1 v=$2 k=$3 m=$4 s=$5 lg="$OUT/log_$1_$2_s$5.txt" st t0 mins
  if [ "$FORCE" != 1 ] && [ -f "$lg" ] && grep -q "done in" "$lg"; then echo "skip $mode $v s$s (done)"; return 0; fi
  t0=$(date +%s)
  if "$PY" scripts/p11_learnfix.py --mode "$mode" --version "$v" --kappa "$k" --metro-mix "$m" --seed "$s" $ARGS --out "$OUT" > "$lg" 2>&1
  then st=OK; else st=FAIL; fi
  mins=$(( ($(date +%s) - t0) / 60 ))
  echo "[$(date '+%F %T')] $st $mode $v seed $s (${mins} min)" | tee -a "$OUT/STATUS.txt"
  commit_push "[p11] ${mode} ${v} seed ${s}: ${st} (${mins} min)

$(note "$OUT/${mode}_${v}_s${s}.csv")

run ${STAMP}, code ${CODE_SHA}, branch ${BRANCH}; plan in results_p10_planB/PREREGISTRATION.md (Addenda 4-5)" \
    "$OUT/${mode}_${v}_s${s}.csv" "$lg" "$OUT/STATUS.txt"
  [ "$st" = OK ]
}
export -f push_branch commit_push note run_job
export PY OUT BRANCH CODE_SHA STAMP GIT_LOCK AUTO_PUSH FORCE ARGS NOTE_PY

log "start: STAGE=$STAGE NPROC=$NPROC seeds=[$SEEDS] code=$CODE_SHA branch=$BRANCH"
if [ "$AUTO_PUSH" = 1 ] && ! command -v flock >/dev/null 2>&1; then
  log "ERROR: flock not found; per-job pushes would all be skipped. Install util-linux or use AUTO_PUSH=0"; exit 1
fi
"$PY" -c "import sklearn, numpy, pandas, scipy; print('  sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__)" \
  | tee -a "$OUT/STATUS.txt"
# torch is imported at load time by scripts/exp_temporal_gate.py but never called on this path; without
# torch, use the same import-only stub as the local runs (any real call raises, so nothing is silent)
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
  mkdir -p .cache/torch_stub/torch
  printf '%s\n' 'from . import nn' 'def _no(*a, **k): raise RuntimeError("torch stub: real torch is not installed")' \
    'def __getattr__(name): return _no' > .cache/torch_stub/torch/__init__.py
  printf '%s\n' 'class Module:' '    def __init__(self, *a, **k): raise RuntimeError("torch stub")' \
    'def __getattr__(name):' '    def _no(*a, **k): raise RuntimeError("torch stub")' '    return _no' > .cache/torch_stub/torch/nn.py
  export PYTHONPATH=$PYTHONPATH:$(pwd)/.cache/torch_stub
  log "torch not installed: import-only stub used (as in the local runs)"
fi
# scenario files are written once, before the parallel jobs start
"$PY" -c "import sys; sys.path.insert(0, 'scripts'); import p11_learnfix as L; [L.metro_scenario(s) for s, f in L.TRAIN_METRO + L.VALID_METRO]"

if [ "$STAGE" = all ] || [ "$STAGE" = pilot ]; then
  log "stage 1: pilot, four versions, seed 0, validation only"
  printf '%s\n' "V0_current 0 0" "V1_wait 4 0" "V2_metro 0 1" "V3_both 4 1" \
    | xargs -P "$NPROC" -L 1 bash -c 'run_job pilot "$1" "$2" "$3" 0' _
  log "stage 2: selection by the rule of Addendum 5"
  "$PY" scripts/p11_summary.py --select "$OUT" > "$OUT/selection_stdout.txt" 2>&1
  cat "$OUT/selection_stdout.txt" | tail -n 3 | tee -a "$OUT/STATUS.txt"
  commit_push "[p11] pilot complete; selection by the registered rule

$(tail -n 1 "$OUT/selection_stdout.txt")

run ${STAMP}, code ${CODE_SHA}, branch ${BRANCH}" \
    "$OUT/SELECTION.json" "$OUT/pilot_summary.csv" "$OUT/selection_stdout.txt" "$OUT/STATUS.txt"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = formal ]; then
  [ -f "$OUT/SELECTION.json" ] || { log "ERROR: $OUT/SELECTION.json missing (run STAGE=pilot first)"; exit 1; }
  read -r V K M < <("$PY" -c "import json; s = json.load(open('$OUT/SELECTION.json')); print(s['version'], s['kappa'], s['metro_mix'])")
  log "stage 3: formal test, $V (kappa $K, metro scenarios $M), seeds [$SEEDS]"
  printf '%s\n' $SEEDS | xargs -P "$NPROC" -I{} bash -c 'run_job formal "$1" "$2" "$3" "$4"' _ "$V" "$K" "$M" {}
  log "stage 4: summary"
  "$PY" scripts/p11_summary.py --final "$OUT" > "$OUT/summary_stdout.txt" 2>&1 || true
  if [ "$AUTO_PUSH" = 1 ]; then
    BEFORE=$(git rev-parse HEAD)
    commit_push "[p11] registered test complete

$(grep -E '^(\| (test|main|metro)|C3|Local)' "$OUT/SUMMARY.md" 2>/dev/null | cut -c1-200)

run ${STAMP}, code ${CODE_SHA}, branch ${BRANCH}" "$OUT" || true
    if [ "$(git rev-parse HEAD)" != "$BEFORE" ] && \
       [ "$(git rev-parse HEAD)" = "$(git ls-remote origin "refs/heads/$BRANCH" 2>/dev/null | cut -f1)" ]; then
      git tag -f "p11-complete-${STAMP}" -m "P11 learned-correction fixes" >/dev/null 2>&1 || true
      git push -q -f origin "p11-complete-${STAMP}" >/dev/null 2>&1 \
        && echo "[$(date '+%F %T')] tagged p11-complete-${STAMP}" || echo "[$(date '+%F %T')] WARN: tag push failed"
    else
      echo "[$(date '+%F %T')] WARN: final commit not made or not landed; no tag. Check: git status; git push origin HEAD:$BRANCH"
    fi
  fi
  echo "[$(date '+%F %T')] done; summary in $OUT/SUMMARY.md"
fi
