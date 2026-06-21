#!/bin/bash
set -x
ENGINE=vllm
export VLLM_USE_V1=1
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export HYDRA_FULL_ERROR=1
export SWANLAB_MODE=local
export RAY_USAGE_STATS_ENABLED=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
if [ -f .local_proxy.sh ]; then
    source .local_proxy.sh
fi
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export SWANLAB_PROJECT_NAME=webshop_gigpo
TIMESTAMP=$(date +%m%d_%H%M)


TOTAL_EPOCHS=150
ppo_micro_batch_size_per_gpu=32

if [ -n "$1" ]; then
    model_path="$1"
else
    model_path="${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
fi
if [[ "$model_path" == *"checkpoints"* ]]; then
    CHECKPOINT_NAME=$(echo "$model_path" | sed 's|.*checkpoints/||' | tr '/' '_')
else
    CHECKPOINT_NAME=$(echo "$model_path" | sed 's|.*models/||' | tr '/' '_')
fi

sp_coef="${SP_COEF:-0.2}"
id_coef="${ID_COEF:-0.2}"
sp_coef_min="${SP_COEF_MIN:-0.0}"
id_coef_min="${ID_COEF_MIN:-0.0}"
coef_decay="${COEF_DECAY:-cos}"
aux_data_ratio="${AUX_DATA_RATIO:-1.0}"
aux_micro_batch_size="${AUX_MICRO_BATCH_SIZE:-2}"

if [ "$coef_decay" = "none" ]; then
    decay_name="nodecay"
else
    decay_name="${coef_decay}decay"
fi

export SWANLAB_EXP_NAME=${decay_name}_webshop_gigpo_${CHECKPOINT_NAME}_sp_${sp_coef}_id_${id_coef}_aux_${aux_data_ratio}_$TIMESTAMP

# NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | awk -F',' '{print NF}')
NUM_GPUS="${NUM_GPUS:-8}"
VLLM_BLOCK_SIZE="${VLLM_BLOCK_SIZE:-256}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.6}"
env_seed=$RANDOM  # Random seed for environment
ppo_mini_batch_size=$((NUM_GPUS * ppo_micro_batch_size_per_gpu))

output_dir=checkpoints/${SWANLAB_EXP_NAME}
mkdir -p $output_dir

num_cpus_per_env_worker=0.1
train_data_size=16
val_data_size=128
group_size=8
data_path=data/webshop
max_prompt_length=4096
max_response_length=512

if [ -f .venv-web/bin/activate ]; then
    source .venv-web/bin/activate
elif [ -f .venv-alf-gpu/bin/activate ]; then
    source .venv-alf-gpu/bin/activate
fi
ray stop --force || true
ray start --head --include-dashboard=false

# Data preparation
python -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size \
    --local_dir $data_path

# 使用自定义的 main
python -m exp.main \
    algorithm.adv_estimator=gigpo \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode=mean_norm \
    algorithm.gamma=0.95 \
    data.train_files=${data_path}/text/train.parquet \
    data.val_files=${data_path}/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=$VLLM_GPU_MEMORY_UTILIZATION \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=$VLLM_BLOCK_SIZE \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=webshop/WebAgentTextEnv \
    env.seed=$env_seed \
    env.max_steps=15 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    env.history_length=2 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','swanlab'] \
    trainer.project_name=$SWANLAB_PROJECT_NAME \
    trainer.experiment_name=$SWANLAB_EXP_NAME \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=30 \
    trainer.test_freq=10 \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.validation_data_dir=$output_dir \
    trainer.default_local_dir=$output_dir \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.max_critic_ckpt_to_keep=1 \
    trainer.val_before_train=False \
    +trainer.num_val_iterations=3 \
    +actor_rollout_ref.actor.sp_coef=$sp_coef \
    +actor_rollout_ref.actor.id_coef=$id_coef \
    +actor_rollout_ref.actor.sp_coef_min=$sp_coef_min \
    +actor_rollout_ref.actor.id_coef_min=$id_coef_min \
    +actor_rollout_ref.actor.coef_decay=$coef_decay \
    +actor_rollout_ref.actor.aux_data_ratio=$aux_data_ratio \
    +actor_rollout_ref.actor.debug_dir=$output_dir \
    +actor_rollout_ref.actor.aux_max_length=$((max_prompt_length + max_response_length)) \
    +actor_rollout_ref.actor.aux_history_length=2 \
    +actor_rollout_ref.actor.aux_micro_batch_size=$aux_micro_batch_size \
    2>&1 | tee $output_dir/train.log

# actor_path=$output_dir/global_step_${TOTAL_EPOCHS}/actor
# sh exp/merge_model.sh ${actor_path}
# NUM_GPUS=${NUM_GPUS} bash exp/webshop/test_repeat.sh ${actor_path}/huggingface
