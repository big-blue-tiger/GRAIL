#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
action=${1:?Use train, watch or pull}
run_id=${2:?Use a date and run identifier}
task=${3:-}
[[ $run_id =~ ^[0-9]{8}_[a-zA-Z0-9_-]+$ ]]
day="${run_id:0:4}-${run_id:4:2}-${run_id:6:2}"
data="$root/data/laptop_easy_data"
remote_repo=/workspace/GRAIL
host=ygc@202.120.37.249
transport='ssh -p 9991 -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=60 -o ServerAliveCountMax=10'
isaac=/workspace/isaaclab/isaaclab.sh
usd="$data/close_only/calibrated_assets/usd"

configure() {
    case $1 in
        close_only)
            gpu=0
            rounds=3000
            milestones=(3000)
            environments=(2048)
            reference="$data/close_only/20261204_5ac8d2c_easy_v3/00015_000000"
            reference_file="$reference/reference.npz"
            reference_hash=b8e0e92d6e73a5a1057084890d76aecbe582974ec46959765c6307943a845c73
            evaluate_seed=418207
            action_options=(--sample-actions)
            ;;
        walk_close)
            gpu=2
            rounds=5000
            milestones=(1000 2000 3000)
            environments=(2048 1536 1024)
            reference="$data/walk_close/20261205_72511cf_v6_balanced"
            reference_file="$reference/selected.json"
            reference_hash=8500ba323a55261795e2fd3e8acf8c7694a0b6c47477efc21679cc7550f98c51
            evaluate_seed=721034
            action_options=()
            ;;
        *) echo "Unknown task: $1" >&2; return 2 ;;
    esac
    model_root="$root/outputs/laptop_easy_Emodel/$1/$run_id"
    evaluation_root="$data/$1/${run_id}_native_eval"
}

train() {
    mkdir -p "$model_root"
    exec 9>"$model_root/train.lock"
    flock -n 9
    test ! -e "$model_root/train.exit"
    printf '%s\n' "$$" > "$model_root/train.pid"
    trap 'status=$?; printf "%d\n" "$status" > "$model_root/.train.exit"; mv "$model_root/.train.exit" "$model_root/train.exit"' EXIT
    printf '%s  %s\n' "$reference_hash" "$reference_file" | sha256sum --check
    export LAPTOP_REFERENCE_DIR="$reference" LAPTOP_CODE_SHA="${LAPTOP_CODE_SHA:?Supply the synced commit SHA}"
    export CUDA_VISIBLE_DEVICES
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    local free parallel folder status parent= options=()
    for parallel in "${environments[@]}"; do
        folder="$model_root/n$parallel"
        mkdir "$folder"
        # Previously queued Isaac jobs can briefly occupy the same card during startup.
        until free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) \
                && [[ $free =~ ^[0-9]+$ ]] && (( free >= 12500 )); do
            sleep 20
        done
        options=(resume=false fork_resume=false checkpoint=null)
        if [[ -n $parent ]]; then
            options=(resume=true fork_resume=true "checkpoint=$parent")
        fi
        if [[ $task == walk_close ]]; then
            cp "$reference/holdout_design_audit.json" "$folder/"
        fi
        printf '%s\n' "$folder" > "$model_root/.active_run"
        mv "$model_root/.active_run" "$model_root/active_run"
        printf '%s GPU %s, %s environments, %s\n' "$(date -Is)" "$gpu" "$parallel" "$folder"
        if "$isaac" -p -m gear_sonic.train_agent_trl \
                "+exp=manager/universal_token/distill/laptop_$task" "experiment_dir=$folder" \
                "num_envs=$parallel" seed=11824 multi_gpu=false "${options[@]}" \
                "algo.config.num_learning_iterations=$rounds" callbacks.model_save.save_frequency=1000 \
                algo.config.ppo_bc_loss_schedule.end_iteration=2000 \
                algo.config.ppo_bc_loss_schedule.bc_min_coef=0.05 > "$folder/launch.log" 2>&1; then
            printf -v checkpoint_name 'model_step_%06d.pt' "$rounds"
            test -s "$folder/$checkpoint_name"
            return
        else
            status=$?
        fi
        if [[ $task != walk_close || $parallel == 1024 ]] \
                || ! grep -Eiq 'CUDA out of memory|CUDA error: out of memory|CUDA_ERROR_OUT_OF_MEMORY|failed to allocate device memory|cudaErrorMemoryAllocation' "$folder/launch.log"; then
            return "$status"
        fi
        if [[ -s $folder/last.pt ]]; then
            parent="$folder/last.pt"
        fi
        printf '%s CUDA allocation failed at %s environments; retrying with fewer\n' "$(date -Is)" "$parallel"
    done
}

evaluation_gpu() {
    local index fields uuid free best= most=0
    while [[ -z $best ]]; do
        for index in 1 0 2; do
            if fields=$(nvidia-smi -i "$index" --query-gpu=uuid,memory.free --format=csv,noheader,nounits 2>/dev/null); then
                IFS=', ' read -r uuid free <<< "$fields"
                if [[ $uuid == GPU-* && $free =~ ^[0-9]+$ ]] && (( free >= 9000 && free > most )); then
                    best=$uuid
                    most=$free
                fi
            fi
        done
        [[ -n $best ]] || sleep 30
    done
    printf '%s\n' "$best"
}

evaluate() {
    local iteration=$1 checkpoint=$2 directory=$3 attempt device partial="$3.partial" render_options=()
    if [[ ! -s $directory/evaluation.json ]]; then
        for attempt in 1 2 3; do
            device=$(evaluation_gpu)
            mkdir -p "$partial"
            if CUDA_VISIBLE_DEVICES="$device" timeout 30m "$isaac" -p -m gear_sonic.laptop_eval \
                    --checkpoint "$checkpoint" --usd-dir "$usd" --out "$partial" --device cuda:0 \
                    --seed "$evaluate_seed" --cases-per-asset 100 "${action_options[@]}" \
                    > "$directory.evaluate.$attempt.log" 2>&1 && [[ -s $partial/evaluation.json ]]; then
                mv -T "$partial" "$directory"
                break
            fi
            sleep 45
        done
        test -s "$directory/evaluation.json" || return 1
    fi
    if [[ -n ${LAPTOP_RENDER_GPU:-} ]]; then
        render_options=(--render-gpu "$LAPTOP_RENDER_GPU")
    fi
    for attempt in 1 2 3; do
        if "$isaac" -p -m grail.laptop_data.milestone_export "$directory" \
                --checkpoint "$checkpoint" --task "$task" --iteration "$iteration" --date "$day" \
                --usd-dir "$usd" "${render_options[@]}" >> "$directory.render.$attempt.log" 2>&1; then
            test -s "$directory/export/SHA256SUMS"
            return
        fi
        sleep 45
    done
    return 1
}

watch() {
    mkdir -p "$evaluation_root"
    exec 9>"$evaluation_root/watch.lock"
    flock -n 9
    printf '%s\n' "$$" > "$evaluation_root/watch.pid"
    trap 'status=$?; printf "%d\n" "$status" > "$evaluation_root/watch.exit"' EXIT
    local iteration directory name checkpoint folder
    for iteration in "${milestones[@]}"; do
        printf -v name 'iter_%06d' "$iteration"
        directory="$evaluation_root/$name"
        if [[ -s $directory/export/SHA256SUMS ]] \
                && [[ $task != close_only || -s $directory/native/render_complete.json ]]; then
            continue
        fi
        printf '%s waiting for %s %s\n' "$(date -Is)" "$task" "$iteration"
        printf -v name 'model_step_%06d.pt' "$iteration"
        checkpoint=''
        while [[ ! -s $checkpoint ]]; do
            for folder in "${environments[@]}"; do
                if [[ -s $model_root/n$folder/$name ]]; then
                    checkpoint="$model_root/n$folder/$name"
                    break
                fi
            done
            if [[ -z $checkpoint ]]; then
                if [[ -f $model_root/train.exit ]] || { [[ -f $model_root/train.pid ]] \
                        && ! kill -0 "$(cat "$model_root/train.pid")" 2>/dev/null; }; then
                    echo "Training ended before writing $name" >&2
                    return 1
                fi
                sleep 30
            fi
        done
        exec 8>/tmp/grail-laptop-milestone-eval.lock
        flock 8
        printf '%s evaluating %s\n' "$(date -Is)" "$checkpoint"
        evaluate "$iteration" "$checkpoint" "$directory"
        exec 8>&-
        printf '%s ready %s/export\n' "$(date -Is)" "$directory"
    done
}

publish_local_videos() {
    local directory=$1 file archive="$data/walk_close/video"
    mkdir -p "$archive"
    for file in "$directory"/*.mp4; do
        if [[ -e $archive/${file##*/} ]]; then
            cmp -s "$file" "$archive/${file##*/}"
        else
            ln "$file" "$archive/${file##*/}"
        fi
    done
}

pull() {
    local name remote stage receiver task_name iteration pending lock="$data/.${run_id}_pull"
    mkdir -p "$data"
    exec 9>"$lock.lock"
    flock -n 9
    printf '%s\n' "$$" > "$lock.pid"
    receiver=${LAPTOP_RSYNC_RECEIVER:-docker exec -i yuguanchao_kimodo /tmp/grail-rsync-092635f/lib64/ld-linux-x86-64.so.2 --library-path /tmp/grail-rsync-092635f/lib/x86_64-linux-gnu /tmp/grail-rsync-092635f/usr/bin/rsync}
    pending=1
    while (( pending )); do
        pending=0
        for task_name in close_only walk_close; do
            configure "$task_name"
            mkdir -p "$evaluation_root"
            for iteration in "${milestones[@]}"; do
                printf -v name 'iter_%06d' "$iteration"
                if [[ -s $evaluation_root/$name/SHA256SUMS ]]; then
                    publish_local_videos "$evaluation_root/$name"
                    continue
                fi
                remote="$remote_repo/data/laptop_easy_data/$task_name/${run_id}_native_eval/$name/export/"
                stage="$evaluation_root/.$name.partial"
                mkdir -p "$stage"
                if timeout 8m rsync -a --partial --no-owner --no-group -e "$transport" \
                        --rsync-path="$receiver" "$host:$remote" "$stage/" \
                        && (cd "$stage" && sha256sum --check --quiet SHA256SUMS); then
                    mv -T "$stage" "$evaluation_root/$name"
                    publish_local_videos "$evaluation_root/$name"
                    printf '%s downloaded and verified %s/%s\n' "$(date -Is)" "$evaluation_root" "$name"
                else
                    pending=1
                fi
            done
        done
        (( pending == 0 )) || sleep 120
    done
}

case $action in
    train|watch)
        configure "$task"
        export PYTHONPATH="$root:$root/imports/SONIC${PYTHONPATH:+:$PYTHONPATH}"
        export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
        cd "$root/imports/SONIC"
        "$action"
        ;;
    pull) pull ;;
    *) exit 2 ;;
esac
