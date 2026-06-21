from codetiming import Timer
import torch
import numpy as np
import itertools
import os
import json
import math
from verl import DataProto
from verl.workers.fsdp_workers import ActorRolloutRefWorker
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.single_controller.base.decorator import register, Dispatch
from verl.utils.debug import GPUMemoryLogger, log_gpu_memory_usage
from verl.utils.py_functional import append_to_dict
from verl.utils import hf_tokenizer, hf_processor
from verl.utils.fs import copy_to_local
from verl.utils.torch_functional import logprobs_from_logits
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, compute_policy_loss_gspo, kl_penalty
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.device import get_torch_device

from exp.aux_loss_utils import create_state_prediction_messages, create_inverse_dynamics_messages, create_search_inverse_dynamics_messages

import logging
logger = logging.getLogger(__file__)

class SpidPPOActor(DataParallelPPOActor):
    def __init__(self, config, actor_module, actor_optimizer=None):
        super().__init__(config, actor_module, actor_optimizer)
        # 初始系数值
        self.sp_coef_initial = config.get("sp_coef", 0.0) 
        self.id_coef_initial = config.get("id_coef", 0.0)
        # 最小系数值（衰减目标）
        self.sp_coef_min = config.get("sp_coef_min", 0.05)
        self.id_coef_min = config.get("id_coef_min", 0.0)
        self.coef_decay = config.get("coef_decay", "cos")
        # 当前系数值（会动态更新）
        self.sp_coef = self.sp_coef_initial
        self.id_coef = self.id_coef_initial
        # 总训练步数
        self.total_training_steps = config.get("optim", {}).get("total_training_steps", 0)
        # print(f"Total training steps: {self.total_training_steps}")
        # assert self.total_training_steps == 150, "training steps error"

        self.aux_history_length = config.get("aux_history_length", None)
        self.aux_max_length = config.get("aux_max_length", None)
        self.aux_data_ratio = config.get("aux_data_ratio", 1.0)
        self.env_name = config.get("env_name", "")
        self.tokenizer = None
        self.debug_dir = None # Set by worker or config if needed
        # Global step counter (will be synced from trainer's global_steps during update_policy)
        self.global_step = 0
        # Records of the actual auxiliary samples used in the latest actor update.
        self.last_aux_records = []

    def set_tokenizer(self, tokenizer):
        self.tokenizer = tokenizer

    def set_debug_dir(self, debug_dir):
        self.debug_dir = debug_dir
        if self.debug_dir and not os.path.exists(self.debug_dir):
            try:
                os.makedirs(self.debug_dir, exist_ok=True)
            except Exception:
                pass
    
    def _compute_decayed_coef(self, initial_value, min_value, current_step, total_steps):
        """
        计算衰减后的系数值。

        Args:
            initial_value: 初始系数值（最大值）
            min_value: 最小系数值（衰减目标）
            current_step: 当前训练步数
            total_steps: 总训练步数

        Returns:
            衰减后的系数值

        规则：
            - 如果 initial_value < min_value，返回 initial_value（相当于禁用衰减）
            - 支持余弦衰减、线性衰减或不衰减
            - progress = current_step / total_steps

        特点：
            - 平滑连续的衰减曲线（无突变点）
            - 前期衰减较快，后期衰减变缓，实现平滑着陆
            - 余弦函数在起点导数为0，自然提供"预热"效应
        """
        # no decay: always keep the initial coefficient
        if self.coef_decay == "none":
            return initial_value

        # 如果初始值小于最小值，相当于禁用对应aux部分，直接返回初始值
        if initial_value < min_value:
            return initial_value

        # 如果总步数 <= 0，返回初始值
        if total_steps <= 0:
            return initial_value

        # 计算训练进度 [0, 1]
        progress = current_step / total_steps
        progress = min(1.0, max(0.0, progress))  # 确保在 [0, 1] 范围内

        if self.coef_decay == "cos":
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            decayed_value = min_value + (initial_value - min_value) * cosine_decay
        elif self.coef_decay == "linear":
            decayed_value = min_value + (initial_value - min_value) * (1 - progress)
        else:
            raise ValueError(
                f"Unsupported coef_decay '{self.coef_decay}'. Expected one of: cos, linear, none."
            )

        return decayed_value
    
    def update_coefs(self):
        """根据当前步数更新 sp_coef 和 id_coef"""
        self.sp_coef = self._compute_decayed_coef(
            self.sp_coef_initial, 
            self.sp_coef_min, 
            self.global_step, 
            self.total_training_steps
        )
        self.id_coef = self._compute_decayed_coef(
            self.id_coef_initial, 
            self.id_coef_min, 
            self.global_step, 
            self.total_training_steps
        )

    def _build_auxiliary_records(self, data: dict):
        stats = {
            "actor/aux_candidate_steps": 0,
            "actor/aux_built_sp_records": 0,
            "actor/aux_built_id_records": 0,
            "actor/aux_skipped_tokenizer_missing": 0,
            "actor/aux_skipped_history_missing": 0,
            "actor/aux_skipped_next_obs_empty": 0,
            "actor/aux_skipped_search_tag_missing": 0,
        }

        if self.tokenizer is None:
            stats["actor/aux_skipped_tokenizer_missing"] = 1
            return [], [], stats

        # If both coefficients are 0 and no debug is needed, skip everything
        if self.sp_coef <= 0 and self.id_coef <= 0 and not self.debug_dir:
            return [], [], stats

        history_batch = data.get("history")
        if history_batch is None:
            stats["actor/aux_skipped_history_missing"] = 1
            return [], [], stats
        
        anchor_obs_batch = data.get("anchor_obs")
        next_obs_batch = data.get("next_obs")
        admissibles_batch = data.get("admissibles")
        traj_uid_batch = data.get("traj_uid")
        data_source_batch = data.get("data_source")
        is_valid_batch = data.get("is_action_valid")
        
        responses = data.get("responses")
        action_texts = self.tokenizer.batch_decode(responses, skip_special_tokens=True)

        sp_records = []
        id_records = []
        
        # Debug data collection
        debug_data = []

        batch_size = len(history_batch)
        stats["actor/aux_candidate_steps"] = batch_size
        
        is_search_env = (self.env_name == "search")

        for i in range(batch_size):
            history_list = history_batch[i]
            current_obs = str(anchor_obs_batch[i]) if anchor_obs_batch[i] is not None else ""
            action_text = action_texts[i].strip()
            next_obs = str(next_obs_batch[i]) if next_obs_batch[i] is not None else ""
            admissibles = admissibles_batch[i] if admissibles_batch is not None else []

            if is_search_env:
                # Search 环境：从 response 里提取第一个 <search> query 作为 action
                # (s_t, first_search_query, s_{t+1}) 才是有效的单步转移
                import re as _re
                m = _re.search(r'<search>(.*?)</search>', action_text, _re.DOTALL | _re.IGNORECASE)
                if m is None:
                    stats["actor/aux_skipped_search_tag_missing"] += 1
                    continue
                if not next_obs:
                    stats["actor/aux_skipped_next_obs_empty"] += 1
                    # 没有 search action（如 <answer> 步）或无 next_obs，跳过
                    continue
                action = m.group(1).strip()
            else:
                # 非 search 环境：原有逻辑，从 <action>...</action> 提取
                action_text_lower = action_text.lower()
                start_tag = "<action>"
                end_tag = "</action>"
                start_idx = action_text_lower.find(start_tag)
                end_idx = action_text_lower.find(end_tag)
                if start_idx == -1 or end_idx == -1:
                    action = action_text
                else:
                    action = action_text_lower[start_idx + len(start_tag):end_idx].strip()

                if not next_obs:
                    stats["actor/aux_skipped_next_obs_empty"] += 1
                    continue

            if is_search_env:
                history_pairs = [
                    (
                        str(h.get("information", "")),
                        str(h.get("search", "")),
                    )
                    for h in history_list
                ]
            else:
                history_pairs = [
                    (
                        str(h.get("text_obs", "")),
                        str(h.get("action", "")),
                    )
                    for h in history_list
                ]
            total_history_steps = len(history_pairs)
            step_number = total_history_steps + 1

            # Truncate history if needed
            if self.aux_history_length is not None and len(history_pairs) > self.aux_history_length:
                history_pairs = history_pairs[-self.aux_history_length:]

            history_start_step = total_history_steps - len(history_pairs) + 1

            # --- State Prediction ---
            sp_text = ""
            if self.sp_coef > 0 or self.debug_dir:
                sp_msgs = create_state_prediction_messages(
                    history_pairs=history_pairs,
                    current_obs=current_obs,
                    action=action,
                    next_obs=next_obs,
                    step_number=step_number,
                    history_start_step=history_start_step,
                    task=None
                )
                sp_text = self.tokenizer.apply_chat_template(sp_msgs, tokenize=False, add_generation_prompt=False)
                if self.sp_coef > 0:
                    sp_records.append({
                        "task_type": "sp",
                        "global_step": self.global_step,
                        "env_name": self.env_name,
                        "sample_idx": i,
                        "traj_uid": str(traj_uid_batch[i]) if traj_uid_batch is not None and traj_uid_batch[i] is not None else None,
                        "data_source": str(data_source_batch[i]) if data_source_batch is not None and data_source_batch[i] is not None else "unknown",
                        "is_action_valid": bool(is_valid_batch[i]) if is_valid_batch is not None and is_valid_batch[i] is not None else None,
                        "history": list(history_list),
                        "history_len": len(history_pairs),
                        "step_number": step_number,
                        "history_start_step": history_start_step,
                        "anchor_obs": current_obs,
                        "action": action,
                        "next_obs": next_obs,
                        "admissibles": list(admissibles),
                        "response_text": action_text,
                        "prompt_text": sp_msgs[0]["content"],
                        "target_text": sp_msgs[1]["content"],
                        "formatted_text": sp_text,
                    })
                    stats["actor/aux_built_sp_records"] += 1

            # --- Inverse Dynamics ---
            id_text = ""
            if self.id_coef > 0 or self.debug_dir:
                if is_search_env:
                    # Search 环境：直接预测 search query，不提供候选动作列表
                    id_msgs = create_search_inverse_dynamics_messages(
                        history_pairs=history_pairs,
                        current_obs=current_obs,
                        next_obs=next_obs,
                        action=action,
                        step_number=step_number,
                        history_start_step=history_start_step,
                        task=None
                    )
                else:
                    id_msgs = create_inverse_dynamics_messages(
                        history_pairs=history_pairs,
                        current_obs=current_obs,
                        next_obs=next_obs,
                        action=action,
                        admissible_actions=admissibles,
                        step_number=step_number,
                        history_start_step=history_start_step,
                        task=None
                    )
                id_text = self.tokenizer.apply_chat_template(id_msgs, tokenize=False, add_generation_prompt=False)
                if self.id_coef > 0:
                    id_records.append({
                        "task_type": "id",
                        "global_step": self.global_step,
                        "env_name": self.env_name,
                        "sample_idx": i,
                        "traj_uid": str(traj_uid_batch[i]) if traj_uid_batch is not None and traj_uid_batch[i] is not None else None,
                        "data_source": str(data_source_batch[i]) if data_source_batch is not None and data_source_batch[i] is not None else "unknown",
                        "is_action_valid": bool(is_valid_batch[i]) if is_valid_batch is not None and is_valid_batch[i] is not None else None,
                        "history": list(history_list),
                        "history_len": len(history_pairs),
                        "step_number": step_number,
                        "history_start_step": history_start_step,
                        "anchor_obs": current_obs,
                        "action": action,
                        "next_obs": next_obs,
                        "admissibles": list(admissibles),
                        "response_text": action_text,
                        "prompt_text": id_msgs[0]["content"],
                        "target_text": id_msgs[1]["content"],
                        "formatted_text": id_text,
                    })
                    stats["actor/aux_built_id_records"] += 1
            
            # if self.debug_dir:
            #     raw_data_i = {}
            #     for k, v in data.items():
            #         try:
            #             # Attempt to extract the i-th element if it looks like a batch
            #             if (isinstance(v, (list, tuple, np.ndarray)) or isinstance(v, torch.Tensor)) and len(v) == batch_size:
            #                 val = v[i]
            #             else:
            #                 val = v
                        
            #             # Convert to serializable format
            #             if isinstance(val, torch.Tensor):
            #                 val = val.detach().cpu().tolist()
            #             elif isinstance(val, np.ndarray):
            #                 val = val.tolist()
                        
            #             # Handle list containing tensors (e.g. history might not have tensors but just in case)
            #             # We assume history is json-serializable (list of dicts of strings)
                        
            #             raw_data_i[k] = val
            #         except Exception as e:
            #             raw_data_i[k] = f"<Error extracting {k}: {e}>"

            #     debug_data.append({
            #         "step_number": step_number,
            #         "history_len": len(history_pairs),
            #         "current_obs": current_obs,
            #         "action": action,
            #         "next_obs": next_obs,
            #         "admissibles_count": len(admissibles),
            #         "sp_input": sp_text,
            #         "id_input": id_text,
            #         "raw_data": raw_data_i
            #     })

        # Save debug data if enabled and available
        # if self.debug_dir and debug_data:
        #     rank = int(os.environ.get("RANK", 0))
        #     debug_file = os.path.join(self.debug_dir, f"aux_debug_rank{rank}.jsonl")
        #     try:
        #         with open(debug_file, "a", encoding="utf-8") as f:
        #             for item in debug_data:
        #                 item["global_step"] = self.global_step
        #                 f.write(json.dumps(item, ensure_ascii=False) + "\n")
        #     except Exception as e:
        #         logger.warning(f"Failed to write debug data: {e}")

        return sp_records, id_records, stats

    def compute_auxiliary_loss(self, data: dict, temperature=1.0, aux_context=None):
        sp_records, id_records, aux_stats = self._build_auxiliary_records(data)

        metrics = dict(aux_stats)

        if not sp_records and not id_records:
            return 0.0, metrics, []

        sp_inputs = [record["formatted_text"] for record in sp_records]
        id_inputs = [record["formatted_text"] for record in id_records]

        # Sample auxiliary task inputs if aux_data_ratio < 1.0
        if self.aux_data_ratio < 1.0:
            import numpy as np

            # Sample SP inputs
            if sp_inputs:
                original_sp_count = len(sp_inputs)
                num_sp_samples = max(1, int(original_sp_count * self.aux_data_ratio))
                sampled_sp_indices = np.random.choice(
                    original_sp_count,
                    num_sp_samples,
                    replace=False
                )
                sp_inputs = [sp_inputs[i] for i in sampled_sp_indices]
                sp_records = [sp_records[i] for i in sampled_sp_indices]
                metrics['actor/sp_samples_used'] = num_sp_samples
                metrics['actor/sp_samples_total'] = original_sp_count

            # Sample ID inputs
            if id_inputs:
                original_id_count = len(id_inputs)
                num_id_samples = max(1, int(original_id_count * self.aux_data_ratio))
                sampled_id_indices = np.random.choice(
                    original_id_count,
                    num_id_samples,
                    replace=False
                )
                id_inputs = [id_inputs[i] for i in sampled_id_indices]
                id_records = [id_records[i] for i in sampled_id_indices]
                metrics['actor/id_samples_used'] = num_id_samples
                metrics['actor/id_samples_total'] = original_id_count

        def compute_lm_loss(texts):
            max_len = self.aux_max_length if self.aux_max_length is not None else 2560
            device = get_torch_device().current_device()

            # Chunking to avoid OOM
            aux_mb = self.config.get("aux_micro_batch_size", 8)
            total_loss = 0.0
            total_samples = 0
            
            for i in range(0, len(texts), aux_mb):
                chunk = texts[i : i + aux_mb]
                if not chunk: continue
                
                encodings = self.tokenizer(chunk, return_tensors='pt', padding=True, truncation=True, max_length=max_len)
                input_ids = encodings['input_ids'].to(device)
                
                if input_ids.size(1) == 0:
                    continue

                attention_mask = encodings['attention_mask'].to(device)
                labels = input_ids.clone()
                
                outputs = self.actor_module(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                
                # Accumulate loss weighted by batch size
                total_loss += outputs.loss * len(chunk)
                total_samples += len(chunk)

            if total_samples == 0:
                return torch.tensor(0.0, device=device, requires_grad=True)
            
            return total_loss / total_samples

        total_aux_loss = 0.0

        if self.sp_coef > 0 and sp_inputs:
            sp_loss = compute_lm_loss(sp_inputs)
            total_aux_loss += self.sp_coef * sp_loss
            metrics['actor/sp_loss'] = sp_loss.detach().item()

        if self.id_coef > 0 and id_inputs:
            id_loss = compute_lm_loss(id_inputs)
            total_aux_loss += self.id_coef * id_loss
            metrics['actor/id_loss'] = id_loss.detach().item()

        used_aux_records = []
        for record in itertools.chain(sp_records, id_records):
            record_with_context = dict(record)
            if aux_context:
                record_with_context.update(aux_context)
            used_aux_records.append(record_with_context)

        return total_aux_loss, metrics, used_aux_records

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        self.actor_module.train()
        self.last_aux_records = []

        # Get global_step from data.meta_info (passed from trainer)
        # This ensures correct coefficient decay during resume training
        if "global_step" in data.meta_info:
            self.global_step = data.meta_info["global_step"]
        else:
            # Fallback to incrementing local counter if not provided
            self.global_step += 1

        # 更新系数（基于当前步数进行衰减）
        self.update_coefs()

        temperature = data.meta_info["temperature"]
        multi_turn = data.meta_info.get("multi_turn", False)

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        non_tensor_select_keys = [
            "history",
            "anchor_obs",
            "next_obs",
            "admissibles",
            "raw_prompt",
            "traj_uid",
            "data_source",
            "is_action_valid",
        ]

        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
            
        data_selected = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys.append("multi_modal_inputs")
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            num_mini_batches = max(1, data_selected.batch.batch_size[0] // self.config.ppo_mini_batch_size)
            dataloader = data_selected.chunk(num_mini_batches)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data_chunk in enumerate(dataloader):
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = data_chunk.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data_chunk.chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                     max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                     micro_batches, _ = rearrange_micro_batches(batch=data_chunk.batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = max(1, data_chunk.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu)
                    micro_batches = data_chunk.chunk(num_micro_batches)

                self.actor_optimizer.zero_grad()

                for micro_batch_idx, data_mb in enumerate(micro_batches):
                    if isinstance(data_mb, DataProto):
                        data_dict = {**data_mb.batch.to(get_torch_device().current_device()), **data_mb.non_tensor_batch}
                    else:
                        data_dict = data_mb.to(get_torch_device().current_device())

                    responses = data_dict["responses"]
                    response_length = responses.size(1)
                    attention_mask = data_dict["attention_mask"]
                    if multi_turn:
                        response_mask = data_dict["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    old_log_prob = data_dict["old_log_probs"]
                    advantages = data_dict["advantages"]

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True
                    entropy, log_prob = self._forward_micro_batch(micro_batch=data_dict, temperature=temperature, calculate_entropy=calculate_entropy)
                    
                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    if loss_mode == "vanilla":
                        policy_loss_fn = compute_policy_loss
                    elif loss_mode == "gspo":
                        policy_loss_fn = compute_policy_loss_gspo
                    else:
                        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low,
                        cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c,
                        loss_agg_mode=loss_agg_mode,
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = data_dict["ref_log_prob"]
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()

                    aux_context = {
                        "ppo_epoch": epoch,
                        "mini_batch_idx": batch_idx,
                        "micro_batch_idx": micro_batch_idx,
                    }

                    # print('\n computing aulixliary loss...', flush=True)
                    aux_loss, aux_metrics, used_aux_records = self.compute_auxiliary_loss(
                        data_dict,
                        temperature,
                        aux_context=aux_context,
                    )
                    # print('\n computing aulixliary loss ok!', flush=True)
                    if aux_loss != 0:
                        policy_loss = policy_loss + aux_loss
                        metrics.update(aux_metrics)
                    if used_aux_records:
                        self.last_aux_records.extend(used_aux_records)

                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * (len(data_dict) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    data_metric = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                    }
                    append_to_dict(metrics, data_metric)

                grad_norm = self._optimizer_step()
                data_metric = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, data_metric)
        
        # 记录当前的系数值（用于监控衰减过程）
        metrics["actor/sp_coef"] = self.sp_coef
        metrics["actor/id_coef"] = self.id_coef
        # skip coef_decay: string breaks np.mean in reduce_metrics
        
        self.actor_optimizer.zero_grad()
        return metrics

class SpidActorRolloutRefWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        from verl.utils.import_utils import import_external_libs
        from omegaconf import OmegaConf, open_dict
        from verl.workers.actor import DataParallelPPOActor
        from verl.utils.fs import copy_to_local
        from verl.utils.fsdp_utils import offload_fsdp_model_to_cpu, offload_fsdp_optimizer, fsdp_version
        
        import_external_libs(self.config.model.get("external_lib", None))

        override_model_config = OmegaConf.to_container(self.config.model.get("override_config", OmegaConf.create()))

        use_remove_padding = self.config.model.get("use_remove_padding", False)
        use_shm = self.config.model.get('use_shm', False)
        use_fused_kernels = self.config.model.get("use_fused_kernels", False)

        if self._is_actor or self._is_rollout:
            if self._is_actor:
                optim_config = self.config.actor.optim
                fsdp_config = self.config.actor.fsdp_config
            else:
                optim_config = None
                fsdp_config = OmegaConf.create()

            local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
            (
                self.actor_module_fsdp,
                self.actor_optimizer,
                self.actor_lr_scheduler,
                self.actor_model_config,
            ) = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=fsdp_config,
                optim_config=optim_config,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                enable_gradient_checkpointing=self.config.model.get("enable_gradient_checkpointing", False),
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="actor",
                enable_activation_offload=self.config.model.get("enable_activation_offload", False),
            )

            if fsdp_version(self.actor_module_fsdp) == 1:
                self.actor_module = self.actor_module_fsdp._fsdp_wrapped_module

            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.actor_module_fsdp)
                log_gpu_memory_usage("After offload actor model during init", logger=logger)

            if self._is_offload_optimizer:
                offload_fsdp_optimizer(optimizer=self.actor_optimizer)
                log_gpu_memory_usage("After offload actor optimizer during init", logger=logger)
        
        if self._is_actor:
            OmegaConf.set_struct(self.config.actor, True)
            with open_dict(self.config.actor):
                self.config.actor.use_remove_padding = use_remove_padding
                self.config.actor.use_fused_kernels = use_fused_kernels
            
            self.actor = SpidPPOActor(config=self.config.actor, actor_module=self.actor_module_fsdp, actor_optimizer=self.actor_optimizer)
            
            if hasattr(self, 'tokenizer'):
                self.actor.set_tokenizer(self.tokenizer)
            
            # Use debug_dir if configured in actor config or use a default relative to working dir
            # Note: config.actor is DictConfig.
            debug_dir = self.config.actor.get("debug_dir", None)
            self.actor.set_debug_dir(debug_dir)

        if self._is_rollout:
            self.rollout, self.rollout_sharding_manager = self._build_rollout(trust_remote_code=self.config.model.get("trust_remote_code", False))

        if self._is_ref:
            local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
            self.ref_module_fsdp = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=self.config.ref.fsdp_config,
                optim_config=None,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="ref",
            )[0]
            OmegaConf.set_struct(self.config.ref, True)
            with open_dict(self.config.ref):
                self.config.ref.use_remove_padding = use_remove_padding
                self.config.ref.use_fused_kernels = use_fused_kernels
            self.ref_policy = DataParallelPPOActor(config=self.config.ref, actor_module=self.ref_module_fsdp)

        if self._is_actor:
            from verl.utils.flops_counter import FlopsCounter
            from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
            
            self.flops_counter = FlopsCounter(self.actor_model_config)
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module_fsdp,
                optimizer=self.actor.actor_optimizer,
                lr_scheduler=self.actor_lr_scheduler,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                checkpoint_contents=self.config.actor.checkpoint.contents,
            )

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data: DataProto):
        import psutil

        from verl.utils.fsdp_utils import (
            load_fsdp_model_to_gpu,
            load_fsdp_optimizer,
            offload_fsdp_model_to_cpu,
            offload_fsdp_optimizer,
        )
        data = data.to(get_torch_device().current_device())

        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(
                optimizer=self.actor_optimizer,
                device_id=get_torch_device().current_device(),
            )

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            with Timer(name="update_policy", logger=None) as timer:
                metrics = self.actor.update_policy(data=data)
            delta_time = timer.last
            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(
                global_num_tokens,
                delta_time,
            )
            metrics["perf/mfu/actor"] = (
                estimated_flops
                * self.config.actor.ppo_epochs
                / promised_flops
                / self.world_size
            )
            metrics["perf/max_memory_allocated_gb"] = (
                get_torch_device().max_memory_allocated() / (1024**3)
            )
            metrics["perf/max_memory_reserved_gb"] = (
                get_torch_device().max_memory_reserved() / (1024**3)
            )
            metrics["perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (
                1024**3
            )

            lr = self.actor_lr_scheduler.get_last_lr()[0]
            metrics["actor/lr"] = lr
            self.actor_lr_scheduler.step()

            output = DataProto(
                non_tensor_batch={
                    "used_aux_records": np.array(
                        list(self.actor.last_aux_records),
                        dtype=object,
                    )
                },
                meta_info={
                    "metrics": metrics,
                }
            )

            output = self.ulysses_sharding_manager.postprocess_data(data=output)
            output = output.to("cpu")

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage(
                "After offload actor model during update_actor",
                logger=logger,
            )
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.actor_optimizer)
            log_gpu_memory_usage(
                "After offload actor optimizer during update_actor",
                logger=logger,
            )

        return output
