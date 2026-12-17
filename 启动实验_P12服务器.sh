#!/usr/bin/env bash
# P12: the manuscript under Plan B, one click on the server.
# Plan and rules: results_p10_planB/PREREGISTRATION.md, Addendum 6 (written before any P12 run).
#
#   learn  25 jobs, each commits and pushes its own results to results_p12_paper/:
#          - learn/       the registered P11 correction V3_both (kappa 4, local metro scenarios),
#                         seeds 0-4, rerun with its schedules saved (must reproduce results_p11_learnfix)
#          - learn/       ablation V0_current, V1_wait, V2_metro, seeds 0-4 (descriptive only)
#          - spatial_holdout/  cross-fitted V3_both by former subdistrict, seeds 0-4
#   rules  rule-based results under Plan B (TPMORL_PLAN_B=balanced), run with the existing scripts in a
#          scratch copy made by `git archive HEAD`, so that no published result folder is touched;
#          every file they write is copied to results_p12_paper/rules/ and committed once at the end.
#   The two stages run side by side (learn in the background).
#
# Usage:   git pull && nohup bash 启动实验_P12服务器.sh > ~/p12.log 2>&1 &
#          tail -f ~/p12.log        # progress;  cat results_p12_paper/STATUS.txt
# Options (environment variables)
#   PY=python      interpreter (numpy pandas scipy scikit-learn joblib), e.g. the conda env pso-env
#   NPROC=<n>      learn jobs in parallel (default min(cores-8, free GB / 8, 25)); each about 6-8 GB
#   RPROC=<n>      rule jobs in parallel (default 12); each 1-3 GB
#   STAGE=all      all | learn | rules
#   FORCE=1        rerun learn jobs whose log already says "done"
#   AUTO_PUSH=0    leave git untouched
#   KEEP_SCRATCH=1 keep the scratch copy (default: removed after the copy-back)
#   SMOKE=1        tiny settings to test the pipeline (results meaningless, not committed)
set -euo pipefail
cd "$(dirname "$0")"
REPO=$(pwd)
PY=${PY:-python}
STAGE=${STAGE:-all}
FORCE=${FORCE:-0}
AUTO_PUSH=${AUTO_PUSH:-1}
SMOKE=${SMOKE:-0}
OUT=${OUT:-results_p12_paper}
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH} TPMORL_NJOBS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

SEEDS="0 1 2 3 4"; LARGS=""; HARGS=""
if [ "$SMOKE" = 1 ]; then
  SEEDS="0"; OUT=${OUT}_smoke; AUTO_PUSH=0
  LARGS="--n-train 2 --n-metro 2 --n-val-metro 2 --test-fields 1 2 --listings 7"
  HARGS="--n-train 2 --n-metro 2 --test-fields 1 2 --listings 7"
fi
# core count: getconf, not nproc (GNU nproc honours OMP_NUM_THREADS=1 and would report 1)
cores=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)
memgb=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo 2>/dev/null || echo 8)
if [ -z "${NPROC:-}" ]; then
  NPROC=$(( cores - 8 )); m=$(( memgb / 8 )); [ "$m" -lt "$NPROC" ] && NPROC=$m
  [ "$NPROC" -gt 25 ] && NPROC=25; [ "$NPROC" -lt 1 ] && NPROC=1
fi
RPROC=${RPROC:-12}
mkdir -p "$OUT/learn" "$OUT/spatial_holdout" "$OUT/rules"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
CODE_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo none)
STAMP=$(date +%Y%m%d_%H%M%S)
GIT_LOCK="$(git rev-parse --git-dir)/p12_publish.lock"     # inside .git: never committed
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$OUT/STATUS.txt"; }

# ---------------------------------------------------------------- git publishing (as in the P7/P11 launchers)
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
if "rule" in d:
    print(d.groupby(["kind", "rule"])["ratio"].mean().unstack().round(4).to_string())
else:
    d["grp"] = d["eval"].str.replace(r"\d+$", "", regex=True)
    print(d.groupby("grp")[["crossfit", "rank_announced"]].mean().round(4).to_string())
'
note(){ "$PY" -c "$NOTE_PY" "$1" 2>/dev/null; return 0; }

run_learn(){  # run_learn <version> <kappa> <metro_mix> <seed>
  local v=$1 k=$2 m=$3 s=$4 lg="$OUT/learn/log_formal_$1_s$4.txt" st t0 mins
  if [ "$FORCE" != 1 ] && [ -f "$lg" ] && grep -q "done in" "$lg"; then echo "skip learn $v s$s (done)"; return 0; fi
  t0=$(date +%s)
  if "$PY" scripts/p11_learnfix.py --mode formal --version "$v" --kappa "$k" --metro-mix "$m" --seed "$s" \
       $LARGS --out "$OUT/learn" --save-sched > "$lg" 2>&1
  then st=OK; else st=FAIL; fi
  mins=$(( ($(date +%s) - t0) / 60 ))
  echo "[$(date '+%F %T')] $st learn $v seed $s (${mins} min)" | tee -a "$OUT/STATUS.txt"
  commit_push "[p12] learn ${v} seed ${s}: ${st} (${mins} min)

$(note "$OUT/learn/formal_${v}_s${s}.csv")

run ${STAMP}, code ${CODE_SHA}, branch ${BRANCH}; plan in results_p10_planB/PREREGISTRATION.md (Addendum 6)" \
    "$OUT/learn/formal_${v}_s${s}.csv" "$OUT/learn/formal_${v}_s${s}_schedules.json" "$lg" "$OUT/STATUS.txt"
  [ "$st" = OK ]
}
run_holdout(){  # run_holdout <seed>
  local s=$1 lg="$OUT/spatial_holdout/log_s$1.txt" st t0 mins
  if [ "$FORCE" != 1 ] && [ -f "$lg" ] && grep -q "done" "$lg"; then echo "skip holdout s$s (done)"; return 0; fi
  t0=$(date +%s)
  if "$PY" scripts/p12_spatial_holdout.py --seed "$s" $HARGS --out "$OUT/spatial_holdout" > "$lg" 2>&1
  then st=OK; else st=FAIL; fi
  mins=$(( ($(date +%s) - t0) / 60 ))
  echo "[$(date '+%F %T')] $st holdout seed $s (${mins} min)" | tee -a "$OUT/STATUS.txt"
  commit_push "[p12] spatial hold-out seed ${s}: ${st} (${mins} min)

$(note "$OUT/spatial_holdout/rows_s${s}.csv")
$(grep -m1 sanity "$lg" 2>/dev/null)

run ${STAMP}, code ${CODE_SHA}, branch ${BRANCH}; plan in results_p10_planB/PREREGISTRATION.md (Addendum 6)" \
    "$OUT/spatial_holdout/rows_s${s}.csv" "$lg" "$OUT/STATUS.txt"
  [ "$st" = OK ]
}
job(){ case "$1" in learn) run_learn "$2" "$3" "$4" "$5" ;; holdout) run_holdout "$2" ;; esac; }
export -f push_branch commit_push note run_learn run_holdout job
export PY OUT BRANCH CODE_SHA STAMP GIT_LOCK AUTO_PUSH FORCE LARGS HARGS NOTE_PY

log "start: STAGE=$STAGE NPROC=$NPROC RPROC=$RPROC seeds=[$SEEDS] cores=$cores freeGB=$memgb code=$CODE_SHA branch=$BRANCH"
if [ "$AUTO_PUSH" = 1 ] && ! command -v flock >/dev/null 2>&1; then
  log "ERROR: flock not found; per-job pushes would all be skipped. Install util-linux or use AUTO_PUSH=0"; exit 1
fi
"$PY" -c "import sklearn, numpy, pandas, scipy; print('  sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__)" \
  | tee -a "$OUT/STATUS.txt"
[ -f data/raw/subdistrict/unit_subdistrict.csv ] || { log "ERROR: data/raw/subdistrict/unit_subdistrict.csv missing (git pull?)"; exit 1; }
# torch is imported at load time by scripts/exp_temporal_gate.py but never called on these paths; without
# torch, use the same import-only stub as the local runs (any real call raises, so nothing is silent)
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
  mkdir -p .cache/torch_stub/torch
  printf '%s\n' 'from . import nn' 'def _no(*a, **k): raise RuntimeError("torch stub: real torch is not installed")' \
    'def __getattr__(name): return _no' > .cache/torch_stub/torch/__init__.py
  printf '%s\n' 'class Module:' '    def __init__(self, *a, **k): raise RuntimeError("torch stub")' \
    'def __getattr__(name):' '    def _no(*a, **k): raise RuntimeError("torch stub")' '    return _no' > .cache/torch_stub/torch/nn.py
  export PYTHONPATH=$PYTHONPATH:$REPO/.cache/torch_stub
  log "torch not installed: import-only stub used (as in the local runs)"
fi

# ---------------------------------------------------------------- learn (background)
LPID=""
if [ "$STAGE" = all ] || [ "$STAGE" = learn ]; then
  "$PY" -c "import sys; sys.path.insert(0, 'scripts'); import p11_learnfix as L; [L.metro_scenario(s) for s, f in L.TRAIN_METRO + L.VALID_METRO]"
  {
    for s in $SEEDS; do echo "learn V3_both 4 1 $s"; done
    for s in $SEEDS; do echo "holdout $s"; done
    if [ "$SMOKE" != 1 ]; then
      for s in $SEEDS; do echo "learn V1_wait 4 0 $s"; echo "learn V2_metro 0 1 $s"; echo "learn V0_current 0 0 $s"; done
    fi
  } > "$OUT/learn/jobs.txt"
  log "learn: $(wc -l < "$OUT/learn/jobs.txt") jobs, $NPROC in parallel"
  ( xargs -P "$NPROC" -L 1 bash -c 'job "$@"' _ < "$OUT/learn/jobs.txt" ) &
  LPID=$!
fi

# ---------------------------------------------------------------- rules (foreground, scratch copy)
if [ "$STAGE" = all ] || [ "$STAGE" = rules ]; then
  SCR=${SCRATCH:-$HOME/p12_scratch_$STAMP}
  mkdir -p "$SCR"
  git archive HEAD | tar -x -C "$SCR"
  mkdir -p "$SCR/p12_logs"; touch "$SCR/.p12_start"; sleep 1
  log "rules: scratch copy $SCR (git archive $CODE_SHA), TPMORL_PLAN_B=balanced, $RPROC in parallel"
  rjob(){  # rjob <name> <command...>, run in the scratch copy under Plan B
    local name=$1; shift; local t0=$(date +%s) st
    if ( cd "$SCR" && TPMORL_PLAN_B=balanced "$@" ) > "$SCR/p12_logs/$name.txt" 2>&1; then st=OK; else st=FAIL; fi
    echo "[$(date '+%F %T')] $st rules $name ($(( ($(date +%s) - t0) / 60 )) min)" | tee -a "$REPO/$OUT/STATUS.txt"
  }
  export -f rjob; export SCR REPO
  runlist(){ xargs -P "$RPROC" -L 1 bash -c 'rjob "$@"' _ ; }
  if [ "$SMOKE" = 1 ]; then
    printf '%s\n' "p1_cluster $PY scripts/p1_rolling_horizon.py --job cluster" "p5_build_years $PY scripts/p5_build_years.py" \
      "p5_no_p5 $PY scripts/p5_no_p5.py" | runlist
    rjob p1_merge "$PY" scripts/p1_rolling_horizon.py --merge
  else
    JOBS=$(cd "$SCR" && "$PY" -c "import sys; sys.path.insert(0, 'scripts'); import p1_rolling_horizon as R; print(' '.join(R.JOBS))")
    {   # round 1: independent of each other
      for j in $JOBS; do echo "p1_$j $PY scripts/p1_rolling_horizon.py --job $j"; done
      echo "p2_timing_space $PY scripts/p2_timing_space.py"
      echo "p3_timing_space_metro $PY scripts/p3_timing_space_metro.py"
      echo "p5_spatial_ext $PY scripts/p5_spatial_ext.py"
      for f in main metro test; do echo "p5_fields_$f $PY scripts/p5_spatial_fields.py --field $f"; done
      echo "p5_build_years $PY scripts/p5_build_years.py"
      echo "p5_unit_delineation $PY scripts/p5_unit_delineation.py"
      echo "p5_external_check $PY scripts/p5_external_check.py"
      echo "p5_no_p5 $PY scripts/p5_no_p5.py"
      for f in main 1 2 3 4 5 6 7 8 9 10; do echo "p8_annerr_$f $PY scripts/p8_announce_error.py --field $f"; done
      for p in growth people_env; do echo "p10_rules_$p $PY scripts/p10_plan_b.py --rules --profile $p"; done
    } | runlist
    rjob p1_merge "$PY" scripts/p1_rolling_horizon.py --merge
    {   # round 2: needs the merged rolling results or the rebuilt inventories
      echo "p2_announced_equiv bash -c '$PY scripts/p2_announced_greedy.py && $PY scripts/p2_equivalence_check.py'"
      for p in quota gamma metro spatial; do echo "p4_$p $PY scripts/p4_robustness.py --part $p"; done
      for t in 8 12 18; do echo "p8_delin_t$t $PY scripts/p8_delineation_fields.py --target $t"; done
      for t in 8 12 18; do for md in rep mean; do echo "p8_cell_${md}_t$t $PY scripts/p8_cellfield_delineation.py --target $t --mode $md"; done; done
    } | runlist
    {   # round 3: summaries
      echo "p8_annerr_summary $PY scripts/p8_announce_error_summary.py"
      echo "p8_delin_summary $PY scripts/p8_delineation_summary.py"
      echo "p8_cell_summary $PY scripts/p8_cellfield_summary.py"
    } | runlist
  fi
  # copy back every result file written in the scratch copy, and the logs
  ( cd "$SCR" && find results_* -type f -newer .p12_start -print0 | tar --null -cf - -T - ) | ( cd "$REPO/$OUT/rules" && tar -xf - )
  mkdir -p "$REPO/$OUT/rules/logs"; cp "$SCR"/p12_logs/*.txt "$REPO/$OUT/rules/logs/"
  NF=$(find "$REPO/$OUT/rules" -type f | wc -l); NFAIL=$(grep -c " FAIL rules " "$OUT/STATUS.txt" || true)
  log "rules: $NF files copied to $OUT/rules ($NFAIL failed jobs; logs in $OUT/rules/logs)"
  commit_push "[p12] rule-based results under Plan B ($NFAIL failed jobs)

$(grep ' rules ' "$OUT/STATUS.txt" | tail -n 40 | cut -c1-120)

run ${STAMP}, code ${CODE_SHA}, branch ${BRANCH}; plan in results_p10_planB/PREREGISTRATION.md (Addendum 6)" \
    "$OUT/rules" "$OUT/STATUS.txt"
  [ "${KEEP_SCRATCH:-0}" = 1 ] || rm -rf "$SCR"
fi

# ---------------------------------------------------------------- wait for learn, check, tag
if [ -n "$LPID" ]; then
  wait "$LPID" || log "learn: some jobs failed (see $OUT/STATUS.txt and the logs)"
  CHECK_PY='
import glob, os, sys, pandas as pd
out = sys.argv[1]; d = 0.0; n = 0
for f in sorted(glob.glob(os.path.join(out, "learn", "formal_V3_both_s*.csv"))):
    ref = os.path.join("results_p11_learnfix", os.path.basename(f))
    if not os.path.exists(ref): continue
    a = pd.read_csv(f); b = pd.read_csv(ref); k = ["kind", "scen", "listing", "rule"]
    a["scen"] = a.scen.astype(str); b["scen"] = b.scen.astype(str)
    m = a.merge(b, on=k, suffixes=("", "_reg")); n += len(m); d = max(d, (m.ratio - m.ratio_reg).abs().max())
print(f"V3_both rerun vs registered P11: {n} ratios compared, max abs diff {d:.3e}")
'
  "$PY" -c "$CHECK_PY" "$OUT" 2>&1 | tee -a "$OUT/STATUS.txt" || true
fi
if [ "$AUTO_PUSH" = 1 ]; then
  BEFORE=$(git rev-parse HEAD)
  commit_push "[p12] complete

$(grep -E 'V3_both rerun|FAIL' "$OUT/STATUS.txt" | tail -n 20 | cut -c1-120)

run ${STAMP}, code ${CODE_SHA}, branch ${BRANCH}" "$OUT/STATUS.txt" || true
  if [ "$(git rev-parse HEAD)" = "$(git ls-remote origin "refs/heads/$BRANCH" 2>/dev/null | cut -f1)" ]; then
    git tag -f "p12-complete-${STAMP}" -m "P12 manuscript runs under Plan B" >/dev/null 2>&1 || true
    git push -q -f origin "p12-complete-${STAMP}" >/dev/null 2>&1 \
      && echo "[$(date '+%F %T')] tagged p12-complete-${STAMP}" || echo "[$(date '+%F %T')] WARN: tag push failed"
  else
    echo "[$(date '+%F %T')] WARN: final state not on origin; check: git status; git push origin HEAD:$BRANCH"
  fi
fi
log "done"
