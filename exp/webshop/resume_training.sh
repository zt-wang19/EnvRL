#!/bin/bash
# WebShop GRPO训练恢复脚本
set -x
ENGINE=vllm
export VLLM_ATTENTION_BACKEND=XFORMERS
export HYDRA_FULL_ERROR=1
export SWANLAB_MODE=local
export RAY_USAGE_STATS_ENABLED=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
if [ -f .local_proxy.sh ]; then
    source .local_proxy.sh
fi
export SWANLAB_PROJECT_NAME=webshop_grpo

# 恢复训练的配置
RESUME_CHECKPOINT="checkpoints/webshop_grpo_qwen2.5-1.5b-instruct_sp_0.2_id_0.2_20260111_153340/global_step_120"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)_resume

TOTAL_EPOCHS=150
ppo_micro_batch_size_per_gpu=32
NUM_GPUS="${NUM_GPUS:-8}"

# 使用原来的模型路径
model_path="${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
CHECKPOINT_NAME="qwen2.5-1.5b-instruct"

sp_coef="${SP_COEF:-0.2}"
id_coef="${ID_COEF:-0.2}"
sp_coef_min="${SP_COEF_MIN:-0.05}"
id_coef_min="${ID_COEF_MIN:-0.0}"

export SWANLAB_EXP_NAME=webshop_grpo_${CHECKPOINT_NAME}_resume_from_120_$TIMESTAMP

ppo_mini_batch_size=$((NUM_GPUS * ppo_micro_batch_size_per_gpu))

# 使用原来的输出目录（会继续在原目录保存）
output_dir=checkpoints/webshop_grpo_qwen2.5-1.5b-instruct_sp_0.2_id_0.2_20260111_153340
mkdir -p $output_dir

num_cpus_per_env_worker=0.1
train_data_size=16
val_data_size=128
group_size=8
data_path=data/webshop
max_prompt_length=4096
max_response_length=512

ray stop; ray start --head --include-dashboard=false
if [ -f .venv-web/bin/activate ]; then
    source .venv-web/bin/activate
fi

# Data preparation (如果数据已存在可跳过)
python -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size \
    --local_dir $data_path

# 恢复训练：关键是添加 trainer.resume_mode 和 trainer.resume_from_path
python -m exp.main \
    algorithm.adv_estimator=grpo \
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
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=webshop/WebAgentTextEnv \
    env.seed=0 \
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
    +trainer.num_val_iterations=2 \
    trainer.resume_mode=resume_path \
    trainer.resume_from_path=$RESUME_CHECKPOINT \
    +actor_rollout_ref.actor.sp_coef=$sp_coef \
    +actor_rollout_ref.actor.id_coef=$id_coef \
    +actor_rollout_ref.actor.sp_coef_min=$sp_coef_min \
    +actor_rollout_ref.actor.id_coef_min=$id_coef_min \
    +actor_rollout_ref.actor.debug_dir=$output_dir \
    +actor_rollout_ref.actor.aux_max_length=$((max_prompt_length + max_response_length)) \
    +actor_rollout_ref.actor.aux_history_length=2 \
    +actor_rollout_ref.actor.aux_micro_batch_size=8 \
    2>&1 | tee $output_dir/train_resume_from_120.log

echo "Resume training completed!"
echo "Checkpoints saved in: $output_dir"
