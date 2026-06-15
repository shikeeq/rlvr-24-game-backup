#!/usr/bin/env python3

"""
Ascend-optimized training script for 24 game
Full upgrade: PPO Clip + sliding reward baseline + eval generate + full exact reward
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import torch

from .data import read_jsonl
from .prompts import render_prompt
from .rewards import score_output

# ===================== 全局变量：滑动奖励基线（稳定优势值） =====================
running_reward = 0.0
reward_momentum = 0.9


def get_device():
    """获取设备"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {device}")
        return device
    else:
        print("Warning: CUDA not available, falling back to CPU")
        return torch.device("cpu")


def load_tokenizer_ascend(model_name: str):
    """加载tokenizer（昇腾优化）"""
    from transformers import AutoTokenizer

    cache_dir = os.getenv("HF_HOME", "/home/work/.cache/huggingface")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        cache_dir=cache_dir
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model_ascend(args, device, resume_from=None):
    """加载模型（昇腾优化）—— 支持续训"""
    from peft import LoraConfig, get_peft_model, PeftModel
    from transformers import AutoModelForCausalLM
    print(f"Loading base model on {device}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map=None,
    )
    if resume_from:
        print(f"Loading LoRA from {resume_from}...")
        model = PeftModel.from_pretrained(base_model, resume_from)
        # 强制启用 LoRA 训练
        for name, param in model.named_parameters():
            if 'lora' in name:
                param.requires_grad_(True)
    else:
        lora_config = LoraConfig(
            task_type="CAUSAL_LM", r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[m.strip() for m in args.lora_target_modules.split(",") if m.strip()],
            bias="none",
        )
        model = get_peft_model(base_model, lora_config)
    model = model.to(device)
    model.train()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    return model


def load_reference_model(args, device):
    """加载reference模型（用于KL散度）"""
    from transformers import AutoModelForCausalLM

    print(f"Loading reference model on {device}...")

    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    ref_model = ref_model.to(device)
    ref_model.config.use_cache = False
    ref_model.eval()

    for param in ref_model.parameters():
        param.requires_grad_(False)

    return ref_model


def generate_group_ascend(model, tokenizer, device, numbers: list[int], target: int, args):
    """生成候选（昇腾优化 + eval模式隔离训练/推理）"""
    prompt = render_prompt(tokenizer, numbers, target)
    encoded = tokenizer(prompt, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}

    # 生成使用eval，固定权重，避免分布漂移
    model.eval()
    with torch.no_grad():
        generated = model.generate(
            **encoded,
            max_new_tokens=args.max_completion_length,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            num_return_sequences=args.num_generations,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=False,
        )
    model.train()  # 切回训练模式

    prompt_len = encoded["input_ids"].shape[1]
    return [
        tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
        for seq in generated
    ]


def compute_logprob(model, tokenizer, device, prompt: str, completion: str):
    """计算log概率"""
    encoded_prompt = tokenizer(prompt, return_tensors="pt")
    prompt_len = encoded_prompt["input_ids"].shape[1]
    encoded = tokenizer(prompt + completion, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:]
    mask = shifted_labels.ne(-100)
    safe_labels = shifted_labels.masked_fill(~mask, 0)

    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    denom = mask.sum().clamp_min(1)

    return (token_log_probs * mask).sum() / denom


def compute_per_token_logprob(model, tokenizer, device, prompt: str, completion: str):
    """计算每个token的log概率 —— 用于KL计算"""
    encoded_prompt = tokenizer(prompt, return_tensors="pt")
    prompt_len = encoded_prompt["input_ids"].shape[1]
    encoded = tokenizer(prompt + completion, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:]
    mask = shifted_labels.ne(-100)
    safe_labels = shifted_labels.masked_fill(~mask, 0)

    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)

    return token_log_probs * mask, mask


def compute_kl_penalty(policy_model, ref_model, tokenizer, device, prompt: str, completion: str):
    """计算KL散度惩罚 — 修复变量未定义BUG"""
    with torch.no_grad():
        ref_log_probs, mask = compute_per_token_logprob(ref_model, tokenizer, device, prompt, completion)

    policy_log_probs, _ = compute_per_token_logprob(policy_model, tokenizer, device, prompt, completion)

    if mask.sum() == 0:
        return torch.tensor(0.0, device=device)

    diff = ref_log_probs - policy_log_probs
    kl = torch.exp(diff) - diff - 1.0
    return (kl * mask).sum() / mask.sum()


def get_stage_weights(epoch, total_epochs):
    """全程猛堆 exact，优先正确率，仅保留基础格式/合法兜底"""
    return {
        "exact": 4.0,
        "format": 0.4,
        "legal": 0.4,
        "closeness": 0.0,
        "refusal": 0.3,
        "penalty": -0.3
    }


def train_step(model, ref_model, tokenizer, optimizer, batch, device, args):
    """单步训练 - PPO Clip 完整版，解决梯度震荡、好样本不学问题"""
    global running_reward, reward_momentum
    model.train()

    numbers = batch["numbers"]
    target = batch["target"]
    prompt = batch["prompt"]

    # 1. 在线采样生成
    completions = generate_group_ascend(model, tokenizer, device, numbers, target, args)

    # 2. 打分 & 计算奖励
    stage_weights = get_stage_weights(batch["epoch"], args.num_train_epochs)
    scored = [score_output(numbers, comp, target, weights=stage_weights) for comp in completions]
    rewards = torch.tensor([s["reward"] for s in scored], dtype=torch.float32, device=device)

    # 3. 滑动奖励基线 + 优势计算
    batch_mean_reward = rewards.mean().item()
    running_reward = reward_momentum * running_reward + (1 - reward_momentum) * batch_mean_reward
    advantages = rewards - running_reward

    # 4. 优势标准化
    std = rewards.std(unbiased=False)
    if float(std.detach().cpu()) > 1e-6:
        advantages = advantages / (std + 1e-6)

    # 5. 缓存旧策略 logprob (PPO 核心)
    old_logprobs = []
    for comp in completions:
        olp = compute_logprob(model, tokenizer, device, prompt, comp)
        old_logprobs.append(olp.detach())
    old_logprobs = torch.stack(old_logprobs)

    # PPO 超参数
    clip_eps = 0.2
    ppo_loss_list = []
    kl_loss_list = []

    # 6. 逐样本计算 PPO Clip Loss
    for comp, adv, old_lp in zip(completions, advantages, old_logprobs):
        curr_lp = compute_logprob(model, tokenizer, device, prompt, comp)
        ratio = torch.exp(curr_lp - old_lp)

        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        ppo_loss = -torch.min(surr1, surr2)
        ppo_loss_list.append(ppo_loss)

        # KL 约束项
        if args.kl_coef > 0.0 and ref_model is not None:
            kl = compute_kl_penalty(model, ref_model, tokenizer, device, prompt, comp)
            kl_loss_list.append(kl)

    # 聚合损失
    policy_loss = torch.stack(ppo_loss_list).mean()
    if kl_loss_list:
        kl_loss = torch.stack(kl_loss_list).mean()
        total_loss = policy_loss + args.kl_coef * kl_loss
    else:
        kl_loss = torch.tensor(0.0, device=device)
        total_loss = policy_loss

    assert total_loss.requires_grad, "total_loss has no grad_fn!"

    # 梯度累积
    loss = total_loss / args.gradient_accumulation_steps
    loss.backward()

    # 梯度裁剪 & 参数更新
    if (batch["step"] + 1) % args.gradient_accumulation_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return True, {
            "loss": total_loss.item(),
            "policy_loss": policy_loss.item(),
            "kl_loss": kl_loss.item(),
            "scored": scored,
            "rewards": rewards.detach().cpu().tolist(),
        }

    return False, {"loss": total_loss.item()}


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    """追加JSONL行"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def evaluate_dev(model, tokenizer, device, rows, args, step):
    """评估dev集"""
    model.eval()
    exact = legal = fmt = refusal = invalid = total_reward = 0.0

    sample_rows = rows[:args.dev_eval_samples]
    for row in sample_rows:
        numbers = [int(n) for n in row["numbers"]]
        target = int(row.get("target", 24))

        completions = generate_group_ascend(model, tokenizer, device, numbers, target, args)
        for completion in completions:
            scored = score_output(numbers, completion, target)
            exact += scored["exact"]
            legal += scored["legal"]
            fmt += scored["format"]
            refusal += 1.0 if scored.get("is_refusal", False) else 0.0
            invalid += 0.0 if scored["is_valid"] else 1.0
            total_reward += scored["reward"]

    denom = max(len(sample_rows), 1)
    model.train()

    return {
        "step": step,
        "dev_exact_rate": exact / denom,
        "dev_legal_rate": legal / denom,
        "dev_format_rate": fmt / denom,
        "dev_refusal_rate": refusal / denom,
        "dev_invalid_rate": invalid / denom,
        "dev_reward": total_reward / denom
    }


def main():
    parser = argparse.ArgumentParser(description="Ascend-optimized training for 24 game (PPO + full exact reward)")

    # 基础参数
    parser.add_argument("--model-name-or-path", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-file", default="data/processed/train.jsonl")
    parser.add_argument("--dev-file", default="data/processed/dev.jsonl")
    parser.add_argument("--output-dir", default="outputs/ascend-training-ppo-full-exact")

    # 训练参数
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="-1=不限制")
    parser.add_argument("--learning-rate", type=float, default=8e-7)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.55)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--kl-coef", type=float, default=0.04)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    # LoRA参数
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules",
                       default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    # 其他参数
    parser.add_argument("--resume-from", type=str, default=None, help="从checkpoint续训")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--dev-eval-samples", type=int, default=64)

    args = parser.parse_args()

    # 设置随机种子
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存配置
    with open(output_dir / "train_config.json", "w") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    # 获取设备
    device = get_device()

    # 加载数据
    print("Loading data...")
    train_rows = read_jsonl(args.train_file)
    dev_rows = read_jsonl(args.dev_file) if args.dev_file else []
    print(f"Train: {len(train_rows)}, Dev: {len(dev_rows)}")

    # 加载模型和tokenizer
    print("Loading model...")
    model = load_model_ascend(args, device, resume_from=args.resume_from)
    tokenizer = load_tokenizer_ascend(args.model_name_or_path)

    # 加载 reference model
    ref_model = None
    if args.kl_coef > 0.0:
        ref_model = load_reference_model(args, device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # 训练循环
    print("Starting training...")
    metrics_path = output_dir / "train_metrics.jsonl"
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(int(args.num_train_epochs)):
        print(f"\nEpoch {epoch + 1}/{int(args.num_train_epochs)}")
        random.shuffle(train_rows)

        for step_idx, row in enumerate(train_rows):
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

            batch = {
                "numbers": [int(n) for n in row["numbers"]],
                "target": int(row.get("target", 24)),
                "prompt": row["prompt"],
                "epoch": epoch,
                "step": step_idx
            }

            should_optimize, step_info = train_step(
                model, ref_model, tokenizer, optimizer, batch, device, args
            )

            if should_optimize:
                global_step += 1

                # 训练指标统计
                scored = step_info.get("scored", [])
                if scored:
                    exact_rate = sum(s["exact"] for s in scored) / len(scored)
                    legal_rate = sum(s["legal"] for s in scored) / len(scored)
                    format_rate = sum(s["format"] for s in scored) / len(scored)
                    refusal_rate = sum(1 for s in scored if s.get("is_refusal")) / len(scored)
                else:
                    exact_rate = legal_rate = format_rate = refusal_rate = 0.0

                metrics = {
                    "step": global_step,
                    "epoch": epoch,
                    "train_loss": step_info["loss"],
                    "train_policy_loss": step_info.get("policy_loss", 0),
                    "train_kl_loss": step_info.get("kl_loss", 0),
                    "train_exact": exact_rate,
                    "train_legal": legal_rate,
                    "train_format": format_rate,
                    "train_refusal": refusal_rate,
                    "learning_rate": args.learning_rate,
                }

                if global_step % args.logging_steps == 0:
                    append_jsonl(metrics_path, metrics)
                    print(f"Step {global_step}: loss={step_info['loss']:.4f} "
                          f"exact={exact_rate:.3f} legal={legal_rate:.3f} fmt={format_rate:.3f}")

                if global_step % args.eval_steps == 0 and dev_rows:
                    eval_metrics = evaluate_dev(
                        model, tokenizer, device, dev_rows, args, global_step
                    )
                    metrics.update(eval_metrics)
                    append_jsonl(metrics_path, metrics)
                    print(f"  Eval: exact={eval_metrics['dev_exact_rate']:.3f} "
                          f"legal={eval_metrics['dev_legal_rate']:.3f} "
                          f"fmt={eval_metrics['dev_format_rate']:.3f}")

                if global_step % args.save_steps == 0:
                    ckpt_dir = output_dir / f"checkpoint-{global_step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(ckpt_dir)
                    tokenizer.save_pretrained(ckpt_dir)
                    print(f"  Checkpoint saved: {ckpt_dir}")

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    # 保存最终模型
    final_dir = output_dir / "final_model"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\nTraining completed. Total steps: {global_step}")
    print(f"Model saved to {final_dir}")


if __name__ == "__main__":
    main()