#!/usr/bin/env bash

#SBATCH --job-name=sdpo-svc-cl
#SBATCH --nodes=1
#SBATCH --partition=gpu_chen
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --mem=460000
#SBATCH --cpus-per-task=24
#SBATCH --output=logs/sdpo-svc-cl-%j.out
#SBATCH --error=logs/sdpo-svc-cl-%j.err

# Shared sequential GRPO or SDPO + task-boundary Singular Value Calibration
# (SVC) engine. Prefer the profile entry points in this directory.
#
# Run this script directly on an allocated compute node.  It executes all task
# boundaries sequentially in the current GPU allocation:
#   bash experiments/continual/run_sdpo_svc_cl.sh
#
# Useful overrides:
#   BASE_MODEL=../model/Qwen3-4B-Instruct TOTAL_EPOCHS=1 \
#   SVC_DEVICE=cuda:0 sbatch experiments/continual/run_sdpo_svc_cl.sh
#
# Use --dry-run to print commands without touching data. Use --preflight to
# resolve and concatenate every stage's datasets without loading a model/GPU.

set -euo pipefail

# sbatch executes a copied script from /var/spool/slurmd/job*/slurm_script, so
# BASH_SOURCE does not point into the repository inside a batch job.  Slurm's
# submission directory is the project root for the documented launch command.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}}"
    SCRIPT_DIR="$PROJECT_ROOT/experiments/continual"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi
if [[ ! -f "$SCRIPT_DIR/dataset_manifest.sh" ]]; then
    echo "Cannot find dataset manifest: $SCRIPT_DIR/dataset_manifest.sh" >&2
    echo "Submit this script from the repository root, or export PROJECT_ROOT explicitly." >&2
    exit 2
fi
source "$SCRIPT_DIR/dataset_manifest.sh"
cd "$PROJECT_ROOT"

SDPO_CONDA_ROOT="${SDPO_CONDA_ROOT:-$HOME/miniconda3}"
if [[ ! -f "$SDPO_CONDA_ROOT/etc/profile.d/conda.sh" ]]; then
    echo "Cannot find Conda initialization below $SDPO_CONDA_ROOT" >&2
    exit 2
fi
source "$SDPO_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate sdpo

# Triton and Torch Inductor require a newer compiler than the cluster's system
# GCC. Export the selected toolchain so Ray workers and their subprocesses use
# the same GCC 9.1 installation.
if command -v module >/dev/null 2>&1; then
    module load gcc/9.1.0
elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "The environment-modules 'module' command is required inside the Slurm job." >&2
    exit 2
fi
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"

# This experiment runs on NVIDIA CUDA GPUs. Some cluster environments export
# ROCm selectors as well, but verl rejects ROCR/HIP and CUDA visibility
# variables when they are present at the same time.
unset ROCR_VISIBLE_DEVICES
unset HIP_VISIBLE_DEVICES

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONBUFFERED=1
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export USER="${USER:-$(whoami)}"
export WANDB_API_KEY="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"
export WANDB_ENTITY="20040817dkn-facebook"
export WANDB_PROJECT="SDPO"
export WANDB_MODE="${WANDB_MODE:-online}"
ulimit -c 0

DRY_RUN=false
PREFLIGHT_ONLY=false
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
elif [[ "${1:-}" == "--preflight" ]]; then
    PREFLIGHT_ONLY=true
elif [[ $# -gt 0 ]]; then
    echo "Usage: $0 [--dry-run|--preflight]" >&2
    exit 2
fi

# Training configuration.  BASE_MODEL remains the common SVC anchor throughout
# the curriculum; CURRENT_MODEL advances after every calibrated task boundary.
# Profile entry points select data scale. Keep ``production`` as a backwards-
# compatible alias for callers that predate full.sh.
CONTINUAL_METHOD="${CONTINUAL_METHOD:-sdpo_svc}"
case "$CONTINUAL_METHOD" in
    grpo|sdpo|sdpo_svc|rlcsd|negative_hint_sdpo) ;;
    *) echo "Unknown CONTINUAL_METHOD=$CONTINUAL_METHOD (expected grpo, sdpo, sdpo_svc, rlcsd or negative_hint_sdpo)" >&2; exit 2 ;;
esac
if [[ "$CONTINUAL_METHOD" == rlcsd ]]; then
    CONFIG_NAME="${CONFIG_NAME:-rlcsd}"
    OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/rlcsd_cl_lr1e6/${SLURM_JOB_ID:-preflight}}"
    LEARNING_RATE="${LEARNING_RATE:-1e-6}"
    LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-0}"
elif [[ "$CONTINUAL_METHOD" == negative_hint_sdpo ]]; then
    CONFIG_NAME="${CONFIG_NAME:-negative_hint_sdpo}"
    OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/negative_hint_sdpo/${SLURM_JOB_ID:-preflight}}"
    LEARNING_RATE="${LEARNING_RATE:-1e-6}"
    LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-0}"
fi

RUN_PROFILE="${RUN_PROFILE:-full}"
case "$RUN_PROFILE" in
    full|production)
        PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
        ;;
    try)
        if [[ "$CONTINUAL_METHOD" == grpo ]]; then
            CONFIG_NAME="${CONFIG_NAME:-baseline_grpo}"
            OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/grpo_cl_try/${SLURM_JOB_ID:-manual}}"
        else
            CONFIG_NAME="${CONFIG_NAME:-sdpo}"
            if [[ "$CONTINUAL_METHOD" == sdpo ]]; then
                OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/sdpo_cl_try/${SLURM_JOB_ID:-manual}}"
            else
                OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/sdpo_svc_cl_try/${SLURM_JOB_ID:-manual}}"
            fi
        fi
        TRAIN_SAMPLE_LIMIT="${TRAIN_SAMPLE_LIMIT:-3000}"
        PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
        ;;
    smoke)
        CONFIG_NAME="${CONFIG_NAME:-sdpo_smoke}"
        OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/sdpo_svc_cl_smoke/${SLURM_JOB_ID:-manual}}"
        TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-2}"
        TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
        PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
        PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
        TRAIN_SAMPLE_LIMIT="${TRAIN_SAMPLE_LIMIT:-128}"
        VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-4}"
        VAL_ROLLOUT_BATCH_SIZE="${VAL_ROLLOUT_BATCH_SIZE:-1}"
        LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-0}"
        TEST_FREQ="${TEST_FREQ:-1000000000}"
        ;;
    *) echo "Unknown RUN_PROFILE=$RUN_PROFILE (expected smoke, try, or full)" >&2; exit 2 ;;
esac
BASE_MODEL="${BASE_MODEL:-../model/Qwen3-4B-Instruct-2507}"
CURRENT_MODEL="${INITIAL_CONTINUAL_MODEL:-$BASE_MODEL}"
CONFIG_NAME="${CONFIG_NAME:-sdpo}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/sdpo_svc_cl}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$OUTPUT_ROOT/checkpoints}"
HF_ROOT="${HF_ROOT:-$OUTPUT_ROOT/hf_models}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$OUTPUT_ROOT/hf_cache}"
EVAL_RESULT_ROOT="${EVAL_RESULT_ROOT:-$OUTPUT_ROOT/evaluation}"
export WANDB_DIR="${WANDB_DIR:-$OUTPUT_ROOT/wandb}"

START_TASK="${START_TASK:-0}"
END_TASK="${END_TASK:-$((${#CL_TRAIN_DATASETS[@]} - 1))}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
# Set to 1 for an end-to-end smoke job. ``null`` keeps the epoch-derived
# production schedule.
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-null}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-4}"
ROLLOUT_TENSOR_PARALLEL_SIZE="${ROLLOUT_TENSOR_PARALLEL_SIZE:-2}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-32}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-8}"
VAL_ROLLOUT_BATCH_SIZE="${VAL_ROLLOUT_BATCH_SIZE:-8}"
# Reward-manager response dumps are extremely verbose because this limit is
# applied independently to every validation batch. Keep them disabled; use
# W&B generation logging or validation_data_dir for intentional sample dumps.
VAL_REWARD_NUM_EXAMINE="${VAL_REWARD_NUM_EXAMINE:-0}"
FILTER_OVERLONG_PROMPTS_WORKERS="${FILTER_OVERLONG_PROMPTS_WORKERS:-4}"
AGENT_LOOP_WORKERS="${AGENT_LOOP_WORKERS:-4}"
# Limit native thread pools only while training. CPU SVC runs outside the
# training subshell and retains its normal parallelism.
TRAIN_NATIVE_THREADS="${TRAIN_NATIVE_THREADS:-2}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-10}"
# Applied on top of manifest limits, never enlarging the deduplicated math pool.
TRAIN_SAMPLE_LIMIT="${TRAIN_SAMPLE_LIMIT:--1}"
TRAIN_SHUFFLE_OVERRIDE="${TRAIN_SHUFFLE_OVERRIDE:-}"
if [[ ! "$TRAIN_SAMPLE_LIMIT" =~ ^[1-9][0-9]*$ && "$TRAIN_SAMPLE_LIMIT" != -1 ]]; then
    echo "TRAIN_SAMPLE_LIMIT must be -1 or a positive integer" >&2
    exit 2
fi
if [[ -n "$TRAIN_SHUFFLE_OVERRIDE" && ! "$TRAIN_SHUFFLE_OVERRIDE" =~ ^(true|false)$ ]]; then
    echo "TRAIN_SHUFFLE_OVERRIDE must be empty, true, or false" >&2
    exit 2
fi
if [[ ! "$TRAIN_NATIVE_THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "TRAIN_NATIVE_THREADS must be a positive integer" >&2
    exit 2
fi
# Match the trainer to the allocation, including two-GPU trial runs.
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-4}}"
if [[ ! "$N_GPUS_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo "N_GPUS_PER_NODE must be a positive integer" >&2
    exit 2
fi
# Each GPU placement bundle reserves three CPUs and the TaskRunner actor
# reserves one more. Advertising fewer CPUs leaves the STRICT_PACK placement
# group permanently infeasible even when every GPU is idle.
MIN_RAY_NUM_CPUS=$((3 * N_GPUS_PER_NODE + 1))
# The batch-script allocation is 24 CPUs when no Slurm environment is present.
# GPU placement reservations do not cover standalone asynchronous reward tasks.
ALLOCATED_CPUS="${SLURM_CPUS_PER_TASK:-24}"
ASYNC_REWARD="${ASYNC_REWARD:-true}"
ASYNC_REWARD_WORKERS="${ASYNC_REWARD_WORKERS:-2}"
if [[ ! "$ALLOCATED_CPUS" =~ ^[1-9][0-9]*$ || ! "$ASYNC_REWARD_WORKERS" =~ ^[1-9][0-9]*$ ]]; then
    echo "SLURM_CPUS_PER_TASK and ASYNC_REWARD_WORKERS must be positive integers" >&2
    exit 2
fi
if [[ "$ASYNC_REWARD" != true && "$ASYNC_REWARD" != false ]]; then
    echo "ASYNC_REWARD must be true or false" >&2
    exit 2
fi
REQUIRED_RAY_CPUS=$MIN_RAY_NUM_CPUS
if [[ "$ASYNC_REWARD" == true ]]; then
    REQUIRED_RAY_CPUS=$((MIN_RAY_NUM_CPUS + ASYNC_REWARD_WORKERS))
fi
RAY_NUM_CPUS="${RAY_NUM_CPUS:-$ALLOCATED_CPUS}"
if [[ ! "$RAY_NUM_CPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "RAY_NUM_CPUS must be a positive integer" >&2
    exit 2
fi
if (( RAY_NUM_CPUS < REQUIRED_RAY_CPUS )); then
    echo "RAY_NUM_CPUS=$RAY_NUM_CPUS is insufficient; need at least $REQUIRED_RAY_CPUS ($MIN_RAY_NUM_CPUS for training plus asynchronous reward controllers)" >&2
    exit 2
fi
if (( RAY_NUM_CPUS > ALLOCATED_CPUS )); then
    echo "RAY_NUM_CPUS=$RAY_NUM_CPUS exceeds the $ALLOCATED_CPUS allocated CPUs" >&2
    exit 2
fi
# Keep CPU test children plus GPU native threads within the actual allocation.
# Leave two CPUs for Ray, tokenization and controller overhead. A controller's
# Ray reservation does not limit subprocesses, so this is a separate budget.
# Asynchronous scorers limit native thread pools to one thread per child.
reward_workers=1
if [[ "$ASYNC_REWARD" == true ]]; then
    reward_workers=$ASYNC_REWARD_WORKERS
fi
reward_cpu_budget=$ALLOCATED_CPUS
if [[ "$ASYNC_REWARD" == true ]]; then
    reward_cpu_budget=$((ALLOCATED_CPUS - N_GPUS_PER_NODE * TRAIN_NATIVE_THREADS - 2))
fi
default_test_concurrency=$((reward_cpu_budget / reward_workers))
if (( default_test_concurrency > 6 )); then
    default_test_concurrency=6
fi
CODE_REWARD_MAX_CONCURRENCY="${CODE_REWARD_MAX_CONCURRENCY:-$default_test_concurrency}"
if [[ ! "$CODE_REWARD_MAX_CONCURRENCY" =~ ^[1-9][0-9]*$ ]]; then
    echo "CODE_REWARD_MAX_CONCURRENCY must be positive; increase allocated CPUs or reduce reward workers/native threads" >&2
    exit 2
fi
if (( reward_workers * CODE_REWARD_MAX_CONCURRENCY > reward_cpu_budget )); then
    echo "Code reward subprocess budget exceeds available CPUs: $reward_workers workers x $CODE_REWARD_MAX_CONCURRENCY tests, budget=$reward_cpu_budget" >&2
    exit 2
fi
NNODES=1
TEST_FREQ="${TEST_FREQ:-23}"

DISTILLATION_TOPK="${DISTILLATION_TOPK:-100}"
DISTILLATION_ALPHA="${DISTILLATION_ALPHA:-0.5}"
TEACHER_UPDATE_RATE="${TEACHER_UPDATE_RATE:-0.05}"
AUTO_PREPROCESS="${AUTO_PREPROCESS:-1}"

# SVC defaults are conservative: top-64 directions, suppression only, and a
# half-strength interpolation between the raw and fully calibrated spectra.
SVC_RANK="${SVC_RANK:-64}"
SVC_OVERSAMPLE="${SVC_OVERSAMPLE:-8}"
SVC_NITER="${SVC_NITER:-2}"
SVC_ALPHA="${SVC_ALPHA:-1.0}"
SVC_STRENGTH="${SVC_STRENGTH:-0.5}"
SVC_DEVICE="${SVC_DEVICE:-cpu}"
# Optional comma-separated GPU list; takes precedence over SVC_DEVICE.
SVC_DEVICES="${SVC_DEVICES:-}"
svc_device_args=(--device "$SVC_DEVICE")
if [[ -n "$SVC_DEVICES" ]]; then
    svc_device_args=(--devices "$SVC_DEVICES")
fi
SVC_SEED="${SVC_SEED:-0}"

if (( START_TASK < 0 || END_TASK >= ${#CL_TRAIN_DATASETS[@]} || START_TASK > END_TASK )); then
    echo "Invalid task range START_TASK=$START_TASK END_TASK=$END_TASK" >&2
    exit 2
fi
if [[ ! "$ROLLOUT_TENSOR_PARALLEL_SIZE" =~ ^[1-9][0-9]*$ ]] \
   || (( N_GPUS_PER_NODE % ROLLOUT_TENSOR_PARALLEL_SIZE != 0 )); then
    echo "ROLLOUT_TENSOR_PARALLEL_SIZE must be a positive divisor of $N_GPUS_PER_NODE" >&2
    exit 2
fi
for ((policy_index = 0; policy_index < ${#CL_TASK_NAMES[@]}; policy_index++)); do
    if [[ ! "${CL_TRAIN_MAX_SAMPLES[$policy_index]}" =~ ^-?[0-9]+$ \
          || ! "${CL_TRAIN_SHUFFLE[$policy_index]}" =~ ^(true|false)$ ]]; then
        echo "Invalid loader policy for task ${CL_TASK_NAMES[$policy_index]}" >&2
        exit 2
    fi
done
if (( START_TASK > 0 )) && [[ -z "${INITIAL_CONTINUAL_MODEL:-}" ]]; then
    echo "START_TASK > 0 requires INITIAL_CONTINUAL_MODEL=<previous calibrated HF checkpoint>." >&2
    exit 2
fi
if [[ "$DRY_RUN" != true && "$PREFLIGHT_ONLY" != true && -z "${SLURM_JOB_ID:-}" ]]; then
    echo "This script must be submitted through Slurm." >&2
    echo "Run one of: sbatch experiments/continual/{smoke,try,full}.sh" >&2
    exit 2
fi
if [[ "$DRY_RUN" != true && -n "${SLURM_GPUS_ON_NODE:-}" \
      && "${SLURM_GPUS_ON_NODE}" =~ ([0-9]+)$ \
      && "${BASH_REMATCH[1]}" -ne "$N_GPUS_PER_NODE" ]]; then
    echo "This experiment requires exactly $N_GPUS_PER_NODE GPUs, but Slurm reports SLURM_GPUS_ON_NODE=$SLURM_GPUS_ON_NODE." >&2
    exit 2
fi
if [[ "$DRY_RUN" != true && "$WANDB_MODE" == "disabled" ]]; then
    echo "WANDB_MODE=disabled is not allowed for this experiment." >&2
    exit 2
fi

mkdir -p "$CHECKPOINT_ROOT" "$HF_ROOT" "$HF_CACHE_DIR" "$WANDB_DIR"

run_command() {
    if [[ "$DRY_RUN" == true ]]; then
        printf 'DRY-RUN:'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

# Append an evaluation file, normalizing raw math benchmarks to the common verl
# schema first.  The generated cache is refreshed when either its source file
# or the preprocessor changes.
append_external_eval_file() {
    local eval_file="$1"
    local benchmark data_source normalized_file preprocessor
    if [[ "$eval_file" == */LiveCodeBench-v6/* ]]; then
        normalized_file="$OUTPUT_ROOT/eval_data/livecodebench-v6.parquet"
        preprocessor="$PROJECT_ROOT/data/preprocess_cl_code.py"
        if [[ "$DRY_RUN" == true || ! -f "$normalized_file" \
              || "$eval_file" -nt "$normalized_file" || "$preprocessor" -nt "$normalized_file" ]]; then
            run_command python3 "$preprocessor" --kind lcb \
                --input-files "$eval_file" --output-file "$normalized_file"
        fi
        EXTERNAL_EVAL_FILES+=("$(realpath -m "$normalized_file")")
        return
    fi
    preprocessor="$PROJECT_ROOT/data/preprocess_math_eval.py"

    case "$eval_file" in
        */aime24/*)
            benchmark="aime24"
            data_source="math"
            ;;
        */aime25/*)
            benchmark="aime25"
            data_source="math"
            ;;
        */math500/*)
            benchmark="math500"
            data_source="math500"
            ;;
        *)
            EXTERNAL_EVAL_FILES+=("$(realpath -m "$eval_file")")
            return
            ;;
    esac

    normalized_file="$OUTPUT_ROOT/eval_data/$benchmark.parquet"
    if [[ "$DRY_RUN" == true || ! -f "$normalized_file" \
          || "$eval_file" -nt "$normalized_file" || "$preprocessor" -nt "$normalized_file" ]]; then
        echo "Preprocessing $benchmark evaluation set: $eval_file"
        run_command python3 "$preprocessor" \
            --input-file "$eval_file" \
            --output-file "$normalized_file" \
            --data-source "$data_source"
    fi
    EXTERNAL_EVAL_FILES+=("$(realpath -m "$normalized_file")")
}

# Appends evaluation files to EXTERNAL_EVAL_FILES. External benchmarks are
# never used as train files. Raw AIME and MATH-500 files are normalized before
# RLHFDataset attempts to concatenate them.
resolve_external_eval_files() {
    local eval_path="$1"
    local eval_file candidate diamond_parquet initial_count
    initial_count="${#EXTERNAL_EVAL_FILES[@]}"

    if [[ -f "$eval_path" ]]; then
        case "$eval_path" in
            *.parquet|*.json|*.jsonl)
                append_external_eval_file "$(realpath "$eval_path")"
                return
                ;;
            */gpqa_diamond.csv)
                diamond_parquet="${eval_path%.csv}.parquet"
                if [[ ! -f "$diamond_parquet" || "$eval_path" -nt "$diamond_parquet" \
                      || "$PROJECT_ROOT/data/preprocess_gpqa.py" -nt "$diamond_parquet" ]]; then
                    echo "Preprocessing GPQA Diamond evaluation set: $eval_path"
                    run_command python3 "$PROJECT_ROOT/data/preprocess_gpqa.py" \
                        --csv-file "$eval_path" \
                        --output-file "$diamond_parquet"
                fi
                if [[ "$DRY_RUN" == true || -f "$diamond_parquet" ]]; then
                    EXTERNAL_EVAL_FILES+=("$(realpath -m "$diamond_parquet")")
                    return
                fi
                ;;
        esac
    fi

    if [[ "$DRY_RUN" == true && ! -e "$eval_path" ]]; then
        if [[ "$eval_path" == */gpqa_diamond.csv ]]; then
            EXTERNAL_EVAL_FILES+=("$(realpath -m "${eval_path%.csv}.parquet")")
        elif [[ "$eval_path" == *.parquet || "$eval_path" == *.json || "$eval_path" == *.jsonl ]]; then
            append_external_eval_file "$(realpath -m "$eval_path")"
        else
            append_external_eval_file "$(realpath -m "$eval_path/test.parquet")"
        fi
        return
    fi
    if [[ ! -d "$eval_path" ]]; then
        echo "External evaluation path does not exist: $eval_path" >&2
        exit 1
    fi

    # Prefer explicit eval/validation/test files and deliberately ignore train
    # splits even if a benchmark directory happens to contain one.
    for candidate in \
        "$eval_path/eval.parquet" \
        "$eval_path/validation.parquet" \
        "$eval_path/test.parquet" \
        "$eval_path/eval.jsonl" \
        "$eval_path/validation.jsonl" \
        "$eval_path/test.jsonl"; do
        if [[ -f "$candidate" ]]; then
            append_external_eval_file "$(realpath "$candidate")"
            return
        fi
    done
    while IFS= read -r -d '' eval_file; do
        append_external_eval_file "$(realpath "$eval_file")"
    done < <(find "$eval_path" -maxdepth 2 -type f \
        \( -iname '*eval*.parquet' -o -iname '*validation*.parquet' -o -iname '*test*.parquet' \
        -o -iname '*eval*.jsonl' -o -iname '*validation*.jsonl' -o -iname '*test*.jsonl' \) \
        -print0 | sort -z)

    if (( ${#EXTERNAL_EVAL_FILES[@]} == initial_count )); then
        echo "No eval/validation/test Parquet or JSONL file found under $eval_path" >&2
        exit 1
    fi
}

# Populates the global TRAIN_FILES and VAL_FILES arrays.  A dataset may be a
# normal train/test directory or an aggregate directory such as sciknoweval,
# whose immediate children each contain a split.
resolve_dataset_files() {
    local dataset_dir="$1"
    local train_file_hint="${2:-}"
    local prepartitioned=false prepartitioned_root hinted_train_file hinted_pattern
    local hint_found=false hint_count=0
    TRAIN_FILES=()
    VAL_FILES=()
    MISSING_SPLITS=()

    if [[ -n "$train_file_hint" ]]; then
        hinted_pattern="$dataset_dir/$train_file_hint"
        while IFS= read -r hinted_train_file; do
            [[ -z "$hinted_train_file" ]] && continue
            TRAIN_FILES+=("$(realpath "$hinted_train_file")")
            hint_found=true
            hint_count=$((hint_count + 1))
        done < <(compgen -G "$hinted_pattern" | sort)

        if [[ "$hint_found" == true ]]; then
            if [[ "$train_file_hint" == "data/train-*.parquet" && "$hint_count" -ne 9 ]]; then
                echo "Expected 9 Dolci training shards, found $hint_count matching $hinted_pattern" >&2
                exit 1
            fi
        elif [[ "$DRY_RUN" == true ]]; then
            TRAIN_FILES=("$(realpath -m "$hinted_pattern")")
        else
            echo "Configured training parquet pattern has no matches: $hinted_pattern" >&2
            exit 1
        fi
        if [[ "$dataset_dir" == "datasets/cl/code/Dolci-Think-RL-7B" ]]; then
            local normalized_code="$OUTPUT_ROOT/train_data/dolci-code.parquet"
            local code_preprocessor="$PROJECT_ROOT/data/preprocess_cl_code.py"
            local refresh_code=false source_file
            if [[ "$DRY_RUN" == true || ! -f "$normalized_code" || "$code_preprocessor" -nt "$normalized_code" ]]; then
                refresh_code=true
            fi
            for source_file in "${TRAIN_FILES[@]}"; do
                [[ "$source_file" -nt "$normalized_code" ]] && refresh_code=true
            done
            if [[ "$refresh_code" == true ]]; then
                run_command python3 "$code_preprocessor" --kind dolci \
                    --input-files "${TRAIN_FILES[@]}" --output-file "$normalized_code"
            fi
            TRAIN_FILES=("$normalized_code")
        fi
        # Train-only datasets obtain validation from CL_EXTERNAL_EVAL_GROUPS.
        return
    fi

    for prepartitioned_root in "${CL_PREPARTITIONED_DATASETS[@]}"; do
        if [[ "$dataset_dir" == "$prepartitioned_root" ]]; then
            prepartitioned=true
            break
        fi
    done

    if [[ "$DRY_RUN" == true && ! -d "$dataset_dir" ]]; then
        TRAIN_FILES=("$PROJECT_ROOT/$dataset_dir/train.parquet")
        VAL_FILES=("$PROJECT_ROOT/$dataset_dir/test.parquet")
        return
    fi
    if [[ ! -d "$dataset_dir" ]]; then
        echo "Dataset directory does not exist: $dataset_dir" >&2
        exit 1
    fi

    local candidates=("$dataset_dir")
    local child
    while IFS= read -r -d '' child; do
        if [[ -f "$child/train.parquet" || -f "$child/train.json" ]]; then
            candidates+=("$child")
        fi
    done < <(find "$dataset_dir" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)

    local candidate train_file val_file
    for candidate in "${candidates[@]}"; do
        train_file="$candidate/train.parquet"
        val_file="$candidate/test.parquet"

        # Aggregate roots such as datasets/sciknoweval contain domain
        # subdirectories rather than their own train/test pair.
        if [[ ! -f "$train_file" && ! -f "$val_file" \
              && ! -f "$candidate/train.json" && ! -f "$candidate/test.json" ]]; then
            continue
        fi

        if [[ "$prepartitioned" == true && (! -f "$train_file" || ! -f "$val_file") ]]; then
            if [[ "$DRY_RUN" == true ]]; then
                TRAIN_FILES+=("$(realpath -m "$train_file")")
                VAL_FILES+=("$(realpath -m "$val_file")")
            else
                MISSING_SPLITS+=("$train_file or $val_file")
            fi
            continue
        fi

        if [[ (! -f "$train_file" || ! -f "$val_file") \
              && "$prepartitioned" != true \
              && "$AUTO_PREPROCESS" == "1" \
              && -f "$candidate/train.json" \
              && -f "$candidate/test.json" ]]; then
            echo "Preprocessing JSON dataset: $candidate"
            run_command python3 "$PROJECT_ROOT/data/preprocess.py" --data_source "$candidate"
            if [[ "$DRY_RUN" == true ]]; then
                TRAIN_FILES+=("$(realpath -m "$train_file")")
                VAL_FILES+=("$(realpath -m "$val_file")")
                continue
            fi
        fi

        if [[ -f "$train_file" && -f "$val_file" ]]; then
            TRAIN_FILES+=("$(realpath "$train_file")")
            VAL_FILES+=("$(realpath "$val_file")")
        fi
    done

    if (( ${#MISSING_SPLITS[@]} > 0 )); then
        echo "Pre-partitioned dataset is missing existing parquet splits:" >&2
        printf '  %s\n' "${MISSING_SPLITS[@]}" >&2
        echo "Automatic JSON preprocessing is disabled for $dataset_dir." >&2
        exit 1
    fi

    # Some prepared datasets use descriptive parquet filenames instead of
    # train.parquet/test.parquet.  Accept those as a fallback.
    if (( ${#TRAIN_FILES[@]} == 0 )); then
        while IFS= read -r -d '' train_file; do TRAIN_FILES+=("$(realpath "$train_file")"); done \
            < <(find "$dataset_dir" -maxdepth 2 -type f -iname '*train*.parquet' -print0 | sort -z)
        while IFS= read -r -d '' val_file; do VAL_FILES+=("$(realpath "$val_file")"); done \
            < <(find "$dataset_dir" -maxdepth 2 -type f \
                \( -iname '*test*.parquet' -o -iname '*val*.parquet' \) -print0 | sort -z)
    fi

    if (( ${#TRAIN_FILES[@]} == 0 || ${#VAL_FILES[@]} == 0 )); then
        echo "Could not find train/test parquet files under $dataset_dir." >&2
        echo "Expected train.parquet and test.parquet, or train.json/test.json with AUTO_PREPROCESS=1." >&2
        exit 1
    fi
}

hydra_list() {
    local result="["
    local item separator=""
    for item in "$@"; do
        result+="${separator}'${item}'"
        separator=","
    done
    result+="]"
    printf '%s' "$result"
}

find_latest_actor_checkpoint() {
    local checkpoint_dir="$1"
    find "$checkpoint_dir" -mindepth 2 -maxdepth 2 -type d -name actor -print \
        | sort -V | tail -n 1
}

echo "============================================================"
echo "Sequential continual learning"
echo "Method:            $CONTINUAL_METHOD"
echo "Base anchor:       $BASE_MODEL"
echo "Starting model:    $CURRENT_MODEL"
echo "Profile:           $RUN_PROFILE"
echo "Task range:        $START_TASK..$END_TASK"
echo "Output root:       $OUTPUT_ROOT"
echo "Actor batch:       global=$TRAIN_BATCH_SIZE mini=$PPO_MINI_BATCH_SIZE micro-per-gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU"
echo "Rollout:           n=$ROLLOUT_BATCH_SIZE tp=$ROLLOUT_TENSOR_PARALLEL_SIZE"
echo "Ray CPU/threading:  cpus=$RAY_NUM_CPUS native-threads=$TRAIN_NATIVE_THREADS"
echo "CPU reward:         async=$ASYNC_REWARD workers=$reward_workers tests-per-worker=$CODE_REWARD_MAX_CONCURRENCY allocated-cpus=$ALLOCATED_CPUS"
if [[ "$CONTINUAL_METHOD" == sdpo_svc ]]; then
    echo "SVC:               rank=$SVC_RANK alpha=$SVC_ALPHA strength=$SVC_STRENGTH devices=${SVC_DEVICES:-$SVC_DEVICE}"
fi
echo "============================================================"

for ((task_index = START_TASK; task_index <= END_TASK; task_index++)); do
    dataset_path="${CL_TRAIN_DATASETS[$task_index]}"
    dataset_name="${CL_TASK_NAMES[$task_index]}"
    train_max_samples="${CL_TRAIN_MAX_SAMPLES[$task_index]}"
    if (( TRAIN_SAMPLE_LIMIT > 0 && (train_max_samples < 0 || TRAIN_SAMPLE_LIMIT < train_max_samples) )); then
        train_max_samples="$TRAIN_SAMPLE_LIMIT"
    fi
    train_shuffle="${CL_TRAIN_SHUFFLE[$task_index]}"
    if [[ -n "$TRAIN_SHUFFLE_OVERRIDE" ]]; then
        train_shuffle="$TRAIN_SHUFFLE_OVERRIDE"
    fi
    task_number="$(printf '%02d' "$((task_index + 1))")"
    task_steps="$TOTAL_TRAINING_STEPS"
    if [[ "$task_steps" == null && ( "$CONTINUAL_METHOD" == rlcsd || "$CONTINUAL_METHOD" == negative_hint_sdpo ) ]]; then
        stage_steps=(50 50 50 20)
        task_steps="${stage_steps[$task_index]}"
    fi
    if [[ "$CONTINUAL_METHOD" == grpo ]]; then
        experiment_name="GRPO-CL-${task_number}-${dataset_name}"
    elif [[ "$CONTINUAL_METHOD" == sdpo ]]; then
        experiment_name="SDPO-CL-${task_number}-${dataset_name}"
    elif [[ "$CONTINUAL_METHOD" == rlcsd ]]; then
        experiment_name="RLCSD-CL-${task_number}-${dataset_name}"
    elif [[ "$CONTINUAL_METHOD" == negative_hint_sdpo ]]; then
        experiment_name="Negative-Hint-SDPO-CL-${task_number}-${dataset_name}"
    else
        experiment_name="SDPO-SVC-CL-${task_number}-${dataset_name}"
    fi
    task_checkpoint_dir="$CHECKPOINT_ROOT/$experiment_name"
    task_eval_dir="$EVAL_RESULT_ROOT/valid/$experiment_name"
    # Keep aggregate validation metrics without writing full sample dumps.
    validation_dump_generations=False
    raw_hf_dir="$HF_ROOT/${task_number}-${dataset_name}-raw"
    calibrated_hf_dir="$HF_ROOT/${task_number}-${dataset_name}-svc"

    # Same-distribution held-out tests and external benchmarks are cumulative,
    # providing a task-by-task forgetting matrix in W&B.
    current_train_files=()
    cumulative_val_files=()
    for ((eval_task = 0; eval_task <= task_index; eval_task++)); do
        resolve_dataset_files \
            "${CL_TRAIN_DATASETS[$eval_task]}" \
            "${CL_TRAIN_FILE_HINTS[$eval_task]}"
        # A non-empty train-file hint denotes a train-only dataset (DAPO), so
        # there is deliberately no VAL_FILES array to expand.  This explicit
        # guard is required for older Bash versions when `set -u` is active.
        if [[ -z "${CL_TRAIN_FILE_HINTS[$eval_task]}" ]]; then
            cumulative_val_files+=("${VAL_FILES[@]}")
        fi
        if (( eval_task == task_index )); then
            current_train_files=("${TRAIN_FILES[@]}")
        fi
    done
    EXTERNAL_EVAL_FILES=()
    for ((eval_task = 0; eval_task <= task_index; eval_task++)); do
        eval_group_spec="${CL_EXTERNAL_EVAL_GROUPS[$eval_task]}"
        # ToolUse has no additional OOD benchmark in this setup.  Skip its
        # empty group before creating/expanding an array, which is required for
        # older Bash versions under `set -u`.
        [[ -z "$eval_group_spec" ]] && continue
        IFS='|' read -r -a eval_group <<< "$eval_group_spec"
        for eval_path in "${eval_group[@]}"; do
            resolve_external_eval_files "$eval_path"
        done
    done
    cumulative_val_files+=("${EXTERNAL_EVAL_FILES[@]}")
    TRAIN_FILES=("${current_train_files[@]}")
    VAL_FILES=("${cumulative_val_files[@]}")

    train_files_override="$(hydra_list "${TRAIN_FILES[@]}")"
    val_files_override="$(hydra_list "${VAL_FILES[@]}")"

    if [[ "$DRY_RUN" != true && "$PREFLIGHT_ONLY" != true \
          && ( -e "$raw_hf_dir" || ( "$CONTINUAL_METHOD" == sdpo_svc && -e "$calibrated_hf_dir" ) ) ]]; then
        echo "Refusing to overwrite an existing HF output for task $task_number:" >&2
        echo "  $raw_hf_dir" >&2
        echo "  $calibrated_hf_dir" >&2
        exit 1
    fi

    export EXPERIMENT="$experiment_name"
    export TASK="$dataset_path"

    echo
    echo "[$task_number/${#CL_TRAIN_DATASETS[@]}] Training $dataset_path"
    echo "  input model: $CURRENT_MODEL"
    echo "  train files: ${TRAIN_FILES[*]}"
    echo "  loader:      max_samples=$train_max_samples shuffle=$train_shuffle"
    echo "  schedule:    steps=$task_steps epochs=$TOTAL_EPOCHS lr=$LEARNING_RATE warmup=$LR_WARMUP_STEPS"
    echo "  val files:   ${VAL_FILES[*]}"

    if [[ "$DRY_RUN" != true ]]; then
        python3 "$PROJECT_ROOT/data/preflight_rl_dataset.py" \
            --name "$experiment_name train" "${TRAIN_FILES[@]}"
        python3 "$PROJECT_ROOT/data/preflight_rl_dataset.py" \
            --name "$experiment_name validation" "${VAL_FILES[@]}"
    fi
    if [[ "$PREFLIGHT_ONLY" == true && "$CONTINUAL_METHOD" != rlcsd && "$CONTINUAL_METHOD" != negative_hint_sdpo ]]; then
        continue
    fi

    train_cmd=(
        python3 -m verl.trainer.main_ppo
        --config-name "$CONFIG_NAME"
        "ray_kwargs.ray_init.num_cpus=$RAY_NUM_CPUS"
        "reward_model.launch_reward_fn_async=$ASYNC_REWARD"
        "reward_model.async_reward_num_workers=$ASYNC_REWARD_WORKERS"
        "data.train_files=$train_files_override"
        "data.val_files=$val_files_override"
        "data.training_val_fraction=0.1"
        "data.training_val_seed=42"
        "data.val_max_samples=-1"
        "data.train_batch_size=$TRAIN_BATCH_SIZE"
        "data.train_max_samples=$train_max_samples"
        "data.shuffle=$train_shuffle"
        "data.val_batch_size=$VAL_BATCH_SIZE"
        "data.filter_overlong_prompts_workers=$FILTER_OVERLONG_PROMPTS_WORKERS"
        "actor_rollout_ref.model.path=$CURRENT_MODEL"
        "actor_rollout_ref.actor.optim.lr=$LEARNING_RATE"
        "actor_rollout_ref.actor.optim.lr_warmup_steps=$LR_WARMUP_STEPS"
        "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU"
        "actor_rollout_ref.rollout.n=$ROLLOUT_BATCH_SIZE"
        "actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TENSOR_PARALLEL_SIZE"
        "actor_rollout_ref.rollout.val_kwargs.n=$VAL_ROLLOUT_BATCH_SIZE"
        "actor_rollout_ref.rollout.agent.num_workers=$AGENT_LOOP_WORKERS"
        "trainer.project_name=$WANDB_PROJECT"
        "trainer.group_name=${experiment_name%-${task_number}-${dataset_name}}"
        "trainer.experiment_name=$experiment_name"
        "trainer.logger=['console','wandb']"
        "trainer.default_local_dir=$task_checkpoint_dir"
        "trainer.resume_mode=disable"
        "trainer.total_epochs=$TOTAL_EPOCHS"
        "trainer.total_training_steps=$task_steps"
        "trainer.val_before_train=False"
        "trainer.val_reward_num_examine=$VAL_REWARD_NUM_EXAMINE"
        "trainer.validation_data_dir=$task_eval_dir"
        "trainer.validation_dump_generations=$validation_dump_generations"
        "trainer.save_freq=-1"
        "+trainer.final_hf_model_dir=$raw_hf_dir"
        "trainer.max_actor_ckpt_to_keep=1"
        "trainer.test_freq=$TEST_FREQ"
        "trainer.n_gpus_per_node=$N_GPUS_PER_NODE"
        "trainer.nnodes=$NNODES"
        "actor_rollout_ref.actor.checkpoint.save_contents=['hf_model']"
        "actor_rollout_ref.actor.checkpoint.async_save=False"
        "actor_rollout_ref.actor.checkpoint.load_contents=['model','extra']"
        "custom_reward_function.path=$PROJECT_ROOT/verl/utils/reward_score/feedback/__init__.py"
    )
    if [[ "$CONTINUAL_METHOD" != rlcsd ]]; then
        train_cmd+=("algorithm.rollout_correction.rollout_is=token")
    fi
    if [[ "$dataset_name" == science && ( "$CONTINUAL_METHOD" == rlcsd || "$CONTINUAL_METHOD" == negative_hint_sdpo ) ]] &&
        (( task_steps >= 10 )); then
        train_cmd+=("+trainer.hf_checkpoint_steps=[10]")
    fi
    if [[ "$CONTINUAL_METHOD" == sdpo_svc || "$CONTINUAL_METHOD" == sdpo || "$CONTINUAL_METHOD" == negative_hint_sdpo ]]; then
        train_cmd+=(
            "actor_rollout_ref.actor.self_distillation.teacher_path=$CURRENT_MODEL"
            "actor_rollout_ref.actor.self_distillation.teacher_init_alpha=1.0"
            "actor_rollout_ref.actor.self_distillation.teacher_update_rate=$TEACHER_UPDATE_RATE"
            "actor_rollout_ref.actor.self_distillation.distillation_topk=$DISTILLATION_TOPK"
            "actor_rollout_ref.actor.self_distillation.alpha=$DISTILLATION_ALPHA"
            "actor_rollout_ref.actor.self_distillation.dont_reprompt_on_self_success=True"
        )
    fi
    if [[ ( "$CONTINUAL_METHOD" == rlcsd || "$CONTINUAL_METHOD" == negative_hint_sdpo ) && "$DRY_RUN" != true ]]; then
        audit_dir="$OUTPUT_ROOT/audit/$experiment_name"
        mkdir -p "$audit_dir"
        printf '%q ' "${train_cmd[@]}" > "$audit_dir/train_command.sh"
        printf '\n' >> "$audit_dir/train_command.sh"
        "${train_cmd[@]}" --cfg job --resolve > "$audit_dir/config.yaml"
    fi
    if [[ "$PREFLIGHT_ONLY" == true ]]; then
        CURRENT_MODEL="$raw_hf_dir"
        continue
    fi
    # Scope native-library limits to Ray training workers. In particular, do
    # not pass them to the CPU SVC step below.
    (
        export OMP_NUM_THREADS="$TRAIN_NATIVE_THREADS"
        export MKL_NUM_THREADS="$TRAIN_NATIVE_THREADS"
        export OPENBLAS_NUM_THREADS="$TRAIN_NATIVE_THREADS"
        export NUMEXPR_NUM_THREADS="$TRAIN_NATIVE_THREADS"
        export CODE_REWARD_MAX_CONCURRENCY
        run_command "${train_cmd[@]}"
    )

    echo "[$task_number/${#CL_TRAIN_DATASETS[@]}] Final Hugging Face model exported to $raw_hf_dir"

    if [[ "$CONTINUAL_METHOD" == sdpo_svc ]]; then
        echo "[$task_number/${#CL_TRAIN_DATASETS[@]}] Applying task-boundary SVC"
        run_command python3 -m verl.model_merger.svc \
            --base-model "$BASE_MODEL" \
            --previous-model "$CURRENT_MODEL" \
            --raw-model "$raw_hf_dir" \
            --output-dir "$calibrated_hf_dir" \
            --rank "$SVC_RANK" \
            --oversample "$SVC_OVERSAMPLE" \
            --niter "$SVC_NITER" \
            --alpha "$SVC_ALPHA" \
            --strength "$SVC_STRENGTH" \
            "${svc_device_args[@]}" \
            --seed "$SVC_SEED" \
            --cache-dir "$HF_CACHE_DIR"
        CURRENT_MODEL="$calibrated_hf_dir"
    else
        CURRENT_MODEL="$raw_hf_dir"
    fi
    eval_args=()
    if [[ "$CONTINUAL_METHOD" == rlcsd || "$CONTINUAL_METHOD" == negative_hint_sdpo ]]; then
        eval_args+=(--response-length 8192)
        if [[ "$dataset_name" == code ]]; then
            eval_args+=(--validation-reward-workers 8)
        fi
    fi
    run_command python3 "$PROJECT_ROOT/experiments/continual/evaluate_stage.py" \
        --model "$CURRENT_MODEL" --name "$experiment_name" \
        --output-root "$EVAL_RESULT_ROOT/test" --val-files "${VAL_FILES[@]}" "${eval_args[@]}"
    echo "[$task_number/${#CL_TRAIN_DATASETS[@]}] Boundary complete: $CURRENT_MODEL"
done

if [[ "$PREFLIGHT_ONLY" == true ]]; then
    echo
    echo "Preflight complete. Every task's train and cumulative validation files can be concatenated."
    exit 0
fi

echo
echo "Continual-learning curriculum complete."
echo "Final model: $CURRENT_MODEL"
