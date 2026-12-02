#!/bin/bash
set -euo pipefail

action=${1:?Use train, val or test}
model=${2:?Provide A or D}
dataset=${3:?Provide feta or bobs}
target=${4:?Provide a target case count}
seed=${5:-0}
[[ $# -le 5 && "$seed" =~ ^[0-9]+$ ]] || exit 2
case "$target" in 5|10|15|20|30) ;; *) echo "Invalid target: $target" >&2; exit 2 ;; esac
case "$dataset" in feta) patch=128 ;; bobs) patch=160 ;; *) exit 2 ;; esac
case "$model" in
    A) trainer=train_unet; evaluator=evaluate_unet; init=() ;;
    D) trainer=train_finetune; evaluator=evaluate_finetune
       init=(--checkpoint /opt/nnunet_resources/models/BaseMAETrainerExtendedHealth__nnsslPlans__onemmiso/fold_all/checkpoint_best.pth) ;;
    *) exit 2 ;;
esac

container=${CONTAINER:-$HOME/containers/ssl3d_nnunet.sif}
data_root=${PREPROCESSED_ROOT:-$HOME/brain-mri-foundation-models-git/data/nnUNet_preprocessed}
output_root=${LABEL_OUTPUT_ROOT:-$PWD/outputs/label_efficiency}
name="${model}_${target}_seed${seed}"
run="$output_root/$dataset/$name"
python_in_container=(apptainer exec --nv --bind "$HOME:$HOME" "$container" python)

case "$action" in
    train)
        manifest="$output_root/manifests/${dataset}_${target}_seed${seed}.json"
        export APPTAINERENV_LABEL_TRAIN_COMMIT="$(git rev-parse HEAD)"
        "${python_in_container[@]}" -m "scripts.training.$trainer" \
            --preprocessed-root "$data_root" --dataset "$dataset" --patch-size "$patch" \
            --subset-manifest "$manifest" --seed "$seed" --num-workers "${SLURM_CPUS_PER_TASK:-8}" \
            --run-name "$name" --output-dir "$output_root/$dataset" "${init[@]}"
        action=val
        ;;
    val|test) ;;
    *) echo "Invalid action: $action" >&2; exit 2 ;;
esac

[[ -f "$run/best.pt" ]] || { echo "Missing $run/best.pt" >&2; exit 1; }
if [[ "$action" == test && ! -s "$run/eval_val_summary.json" ]]; then
    echo "Verify best.pt on validation before evaluating the test split." >&2
    exit 1
fi
lock="$run/.eval_$action.lock"
mkdir "$lock"
trap 'rmdir "$lock"' EXIT
if [[ -e "$run/eval_${action}_cases.csv" || -e "$run/eval_${action}_summary.json" ]]; then
    echo "Evaluation outputs already exist in $run" >&2
    exit 1
fi
"${python_in_container[@]}" -m "scripts.training.$evaluator" --run-dir "$run" --split "$action"
