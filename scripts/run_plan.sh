#!/usr/bin/env bash
# The jobs context.md §8 opens with, as stages that record themselves: §8.6, which is the
# job to run next, and before it §8.5's fourth step (2026-12-14 to 16), and §8.5's third
# step with the reported results trained and measured again at seeds 42–46 (2026-12-04 to
# 08).
#
#   bash scripts/run_plan.sh                    the next job: check, limit, then compress
#   bash scripts/run_plan.sh check              only make sure the machine is ready
#   bash scripts/run_plan.sh --debug            a trial of the next job, in minutes
#   bash scripts/run_plan.sh --debug direction  a trial of the stages named
#
#   check      the package, the dataset, the disk and the remote are where the job needs them
#   limit      the importance of every attention head and MLP neuron; the baseline at seed 42
#              on the whole model and on 75, 50, 25 and 12.5% of them (5 runs); how far the
#              model can be pruned
#   compress   at that share, the three arms, beside the whole model's baseline and
#              proposal, at seeds 42–44 (13 runs: two of the fifteen are `limit`'s); the row
#              of §8.6's table
#   track      the baseline measuring J(U_32) every 500 steps, and the proposal and the
#              ablation aligned inside the J(U_32) they measure every 500 steps, at seeds
#              42–46 (15 runs); the rows of §8.5's fourth step, read beside the third step's
#              fixed proposals, which are not trained again
#   direction  the baseline and the proposal, then the proposal and the ablation aligned inside
#              the baseline's J(U_32), at seeds 42–46 (20 runs); the row of §8.5's table
#   retake     the ablation at the same seeds (5 runs); §4.4, §5, §A.1–§A.4 and §A.6 measured
#              again from the three arms' fifteen runs, into analyses/retake/
#
# `track`, `direction` and `retake` stay so that their results can be measured again from the
# same code; run bare, the script starts none of them. The stages of the job before them —
# the map, the strengths, and the second step's positions — are gone from here. The first two
# finished (2026-11-25 and 26), and the third is to be trained again after §8.6, with a
# baseline of its own (context.md §8), so starting it here would compare it with the old one.
#
# `limit` stops the job where the shares tried do not bracket the limit (choose_pruning.py
# says which way to look), after recording what it trained. Add shares to `KEPT_SHARES`,
# and start again from the new commit's worktree: the finished runs are not trained again.
#
# It runs from a git worktree checked out at the commit it starts from, and records into
# the main working tree: a job of days must not take up code pushed while it runs, and
# one report must not hold numbers from two versions of the code (CLAUDE.md). So the
# code is the worktree's ($PYTHONPATH), and what the code reads and writes of the
# checkout — snapshots/ and analyses/ — is the main tree's ($TASKALIGN_CHECKOUT). Start
# the worktree's copy from the main tree's directory, detached, inside a systemd scope of
# its own (README, "次の一手を走らせる"): the Remote Control service's unit has
# KillMode=process, so the job outlives a stop anyway; the scope guards against a unit
# swapped for one with KillMode=control-group, which would stop every process in its cgroup.
#
# Each stage ends by committing the snapshots and analyses it produced to the main tree,
# pulling the other machine's commits under them and pushing — so a stage that finished
# stays finished whatever happens to the next, and pulling on the other machine brings
# the results. Nothing rebuilds a deck: the slides are made after the results are read
# (2026-12-04). On an RTX 5090 `track`'s runs took about 3 hours and 14 minutes each, and at
# that `limit` and `compress` take about 16 and 42 hours of training.
#
# It is safe to start again from the same worktree. A run that finished is not trained
# again; the measurements run again from the weights and write what they wrote before, but
# for the importance `limit` starts from, which is measured once; and a stage whose results
# come out unchanged records nothing.
#
# `--debug` trains `*_debug` runs at two seeds (`limit` at its one) on splits cut to a
# smoke test, with $TASKALIGN_DEBUG set so that every analysis reads those and writes under
# analyses/debug/ — except the third step's fixed proposals, which `track` reads as they
# are, since it does not train them (probe_tracking.py says why). It records nothing and
# pushes nothing, and may run from a worktree whose code is not yet committed. Send what
# it leaves to the trash afterwards.

set -euo pipefail

CODE=$(cd "$(dirname "$0")/.." && pwd)
MAIN=$(dirname "$(git -C "$CODE" rev-parse --path-format=absolute --git-common-dir)")
# Python puts the working directory first on its path when it reads a program from
# stdin, ahead of $PYTHONPATH, so the job works from the code it runs.
cd "$CODE"

DEBUG=0
if [[ ${1:-} == --debug ]]; then
    DEBUG=1
    shift
fi
STAGES=(${@:-check limit compress})
for name in "${STAGES[@]}"; do
    case $name in
        check|limit|compress|track|direction|retake) ;;
        *) echo "unknown stage: $name (check, limit, compress, track, direction, retake)"; exit 2 ;;
    esac
done

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1  # so the log reads in the order things happened
export PYTHONPATH=$CODE
export TASKALIGN_CHECKOUT=$MAIN
if (( DEBUG )); then
    export TASKALIGN_DEBUG=1
fi
PY=${PYTHON:-python}

say() { printf '\n━━ %s  %s\n' "$(date '+%m-%d %H:%M:%S')" "$*"; }
run() { "$PY" "$CODE/scripts/$1" "${@:2}"; }

# Commit the paths given to the main tree, take the other machine's commits, and push.
# A trial records nothing.
record() {
    local message=$1; shift
    if (( DEBUG )); then
        say "trial: nothing recorded"
        return
    fi
    git -C "$MAIN" add -- "$@"
    if git -C "$MAIN" diff --cached --quiet; then
        say "nothing new to record"
        return
    fi
    git -C "$MAIN" commit -m "$message" -m "Code: $(git -C "$CODE" rev-parse HEAD)"
    # The other machine shares this branch: take its commits first, keeping whatever
    # this job has not staged out of the way.
    git -C "$MAIN" pull --rebase --autostash
    git -C "$MAIN" push
    say "recorded and pushed: ${message%%$'\n'*}"
}

# The finished snapshots of one variant, as paths relative to the main tree.
snapshots() {
    local dir
    # The variant may be a pattern, so it is left to expand.
    # shellcheck disable=SC2231
    for dir in "$MAIN"/snapshots/*_$1_*_seed*; do
        [[ -f $dir/metrics/eval.json && $dir != *_debug ]] && echo "snapshots/${dir##*/}"
    done
    return 0
}

stage_check() {
    say "check"
    "$PY" - <<'EOF'
import os
import shutil
from pathlib import Path

import taskalign
from taskalign.config import cfg

code = Path(os.environ["PYTHONPATH"])
if Path(taskalign.__file__).resolve().parent != code / "taskalign":
    raise SystemExit(f"taskalign is imported from {taskalign.__file__}, not from {code}")
for path in (cfg.gqa.train_questions, cfg.gqa.val_questions, cfg.gqa.testdev_questions,
             cfg.gqa.images, cfg.snapshots_root, cfg.analyses_root):
    if not path.exists():
        raise SystemExit(f"not found: {path}")
cfg.runs_root.mkdir(parents=True, exist_ok=True)
free = shutil.disk_usage(cfg.runs_root).free / 2**30
# 18 runs, each keeping two checkpoints (the best and the latest) of about 6GB apiece. This
# asks for all of them, so a job started again names its stages (`limit compress`) to skip it.
if free < 240:
    raise SystemExit(f"{free:.0f}GB free under {cfg.runs_root}; the job keeps about 216GB")
print(f"code {code} · checkout {cfg.snapshots_root.parent}")
print(f"device {cfg.device} · dataset {cfg.gqa.root} · runs {cfg.runs_root} ({free:.0f}GB free)")
EOF
    git -C "$MAIN" fetch --quiet
    echo "the remote is reachable"
}

stage_limit() {
    # Measured once: a job started again, from this worktree or another, has to drop the
    # components its finished runs dropped, and a second measurement need not match the
    # first to the last bit. A trial trains its runs afresh, so it measures afresh too.
    if (( DEBUG )) || [[ ! -f $MAIN/analyses/rank-components.pt ]]; then
        say "limit: the importance of the components"
        run rank_components.py
    fi
    say "limit: training"
    run sweep.py limit
    say "limit: how far the model can be pruned"
    # Status 3 says that no share was chosen: record the runs all the same, then stop.
    local status=0
    run choose_pruning.py || status=$?
    (( status == 0 || status == 3 )) || exit "$status"
    # shellcheck disable=SC2046
    record "chore: add the runs that find how far to prune

context.md §8.6: the importance of every attention head and MLP neuron
of the language model, over 1,024 training questions; the baseline at
seed 42 on the whole model and at each share kept; and the share the
rule chose." \
        analyses/rank-components.pt analyses/rank-components.json \
        analyses/choose-pruning.json $(snapshots 'kept[0-9.]*')
    if (( status == 3 )); then
        say "no share was chosen; see analyses/choose-pruning.json"
        exit 3
    fi
}

stage_compress() {
    say "compress: training"
    run sweep.py compress
    say "compress: dependence, and the row of the table"
    run probe_pruning.py
    run summarize_pruning.py
    # shellcheck disable=SC2046
    record "chore: add the runs aligned on the pruned model

context.md §8.6: the three arms on the model pruned to its limit, and
the whole model's baseline and proposal, at seeds 42-44; how hard each
run's answer leans on layer 16; and the row of the section's table." \
        analyses/probe-pruning.json analyses/summarize-pruning.json \
        $(snapshots 'kept[0-9.]*')
}

stage_track() {
    # The step reads the third step's fixed proposals and does not train them, so make sure
    # all five are there before the days of training rather than after.
    say "track: the third step's fixed proposals"
    "$PY" - <<'PY'
from taskalign.analysis import (
    DIRECTION, RETAKE_SEEDS, align_subspace, outside_trial, require_checkpoints,
)

with outside_trial():
    require_checkpoints(RETAKE_SEEDS, DIRECTION, arms=("proposal",))
    for seed in RETAKE_SEEDS:
        align_subspace("proposal", seed, DIRECTION)
print(f"the weights and the subspace of each are there, at seeds {list(RETAKE_SEEDS)}")
PY
    say "track: training"
    run sweep.py track
    say "track: dependence, and the rows of the step"
    run probe_tracking.py
    run summarize_tracking.py
    # shellcheck disable=SC2046
    record "chore: add the runs that track the answer directions

context.md §8.5's fourth step: the baseline, the proposal and the
ablation measuring J(U_32) every 500 steps while they train, the two
aligned arms aligning inside the latest, at seeds 42-46; how hard each
run's answer leans on layer 16, with the third step's fixed proposals
measured beside them; how far the subspaces moved; and the rows of the
step's readings." \
        analyses/probe-tracking.json analyses/summarize-tracking.json \
        $(snapshots tracked)
}

stage_direction() {
    say "direction: training"
    run sweep.py direction
    say "direction: dependence, and the row of the table"
    run probe_direction.py
    run summarize_direction.py
    # shellcheck disable=SC2046
    record "chore: add the runs aligned inside the answer directions

context.md §8.5's third step: the baseline and the proposal, and the
proposal and the ablation aligned inside the subspace J(U_32) pulled
back from their seed's baseline, at seeds 42-46; how hard each run's
answer leans on layer 16, and the row of the step's table." \
        analyses/probe-direction.json analyses/summarize-direction.json \
        $(snapshots retake) $(snapshots direction)
}

stage_retake() {
    say "retake: training"
    run sweep.py retake
    # In the order the analyses read one another: the pull-back checks the signature
    # probe's full-space gain, and the drift's rereading reads the drift's samples.
    for script in summarize_runs probe_signature probe_operators stratify_by_frequency \
                  probe_bypass probe_bypass_pullback probe_dependence probe_drift \
                  normalize_drift; do
        say "retake: $script"
        run "$script.py" retake
    done
    # shellcheck disable=SC2046
    record "chore: add the reported results retaken at five seeds

context.md §8: the three arms at seeds 42-46 from one job, and §4.4,
§5, §A.1-§A.4 and §A.6 measured again from them." \
        analyses/retake $(snapshots retake)
}

if [[ $CODE == "$MAIN" && " ${STAGES[*]} " != " check " ]]; then
    echo "run this from a worktree of the commit to run, not from the main tree (README, 次の一手を走らせる)"
    exit 1
fi
# Only the job's own code has to be clean: the main tree, where `check` may run, holds
# files kept out of git on purpose.
if (( ! DEBUG )) && [[ $CODE != "$MAIN" && -n $(git -C "$CODE" status --porcelain) ]]; then
    echo "the worktree has changes that are not committed; the job runs a commit as it is"
    exit 1
fi
# A pull that stopped on a conflict leaves the branch mid-rebase, and a commit made on
# top of that would be made in the wrong place. Someone has to finish or abort it first.
if [[ -d $MAIN/.git/rebase-merge || -d $MAIN/.git/rebase-apply ]]; then
    echo "a rebase is in progress in $MAIN; finish it (or \`git rebase --abort\`) and start again"
    exit 1
fi

say "code $(git -C "$CODE" rev-parse --short HEAD) from $CODE · records into $MAIN$( (( DEBUG )) && echo ' · trial')"
for name in "${STAGES[@]}"; do
    "stage_$name"
done
say "done"
