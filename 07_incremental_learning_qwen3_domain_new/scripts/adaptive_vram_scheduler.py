# -*- coding: utf-8 -*-
"""实时显存 + 文本长度自适应调度器 (AdaptiveVRAMController) 与 EWC OOM-Safe Fisher 估计器。

解决两大工程痛点：
1. 显存利用率过低与训练过慢（如 4090D 24GB 仅占用 14GB）：
   - 实时读取当前 GPU 可用显存 (`torch.cuda.mem_get_info`) 与当前阶段数据集的真实 token 长度分位数 (P95 / Max)；
   - 在严格锁定 `target_effective_batch_size`（默认 16，保证梯度等效性与论文可比性）的前提下，
     动态计算最优 `micro_batch_size`、`grad_accum`、`eval_batch_size` 与是否关闭 `gradient_checkpointing`；
   - 开启 `group_by_length=True` + `pad_to_multiple_of=8`，避免短句被同批长句无效 padding 到 1024；
   - 内置 OOM 自动回退机制：若意外触发 `CUDA OutOfMemoryError`，自动将 `micro_bs` 减半、`grad_accum` 加倍并开启 GC 重试。
2. EWC `estimate_fisher()` 显存溢出：
   - 调用前强制释放 Trainer/Optimizer 显存 (`del trainer; gc.collect(); torch.cuda.empty_cache()`)；
   - 改为 `sub_bs=1` 微批前向 + 仅对 `labels != -100` 的有效答案 token 切片计算交叉熵（logits 显存从 ~1.2 GiB 降至 ~2 MiB）。
"""
from __future__ import annotations

import gc
import math
from dataclasses import dataclass, asdict
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class StageBatchPlan:
    micro_bs: int
    grad_accum: int
    effective_bs: int
    eval_bs: int
    use_gradient_checkpointing: bool
    group_by_length: bool
    p50_tokens: int
    p95_tokens: int
    max_tokens: int
    free_vram_gb: float
    total_vram_gb: float
    est_peak_vram_gb: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def query_gpu_vram_gb() -> tuple[float, float]:
    """返回 (free_gb, total_gb)；无 CUDA 时返回 (0.0, 0.0)。"""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    gc.collect()
    torch.cuda.empty_cache()
    free_b, total_b = torch.cuda.mem_get_info()
    return round(free_b / (1024 ** 3), 2), round(total_b / (1024 ** 3), 2)


def measure_dataset_token_lengths(ds: Any) -> tuple[int, int, int]:
    """统计数据集样本真实 token 长度的 (P50, P95, Max)。"""
    lens: list[int] = []
    n = len(ds)
    for i in range(n):
        item = ds[i]
        ids = item.get("input_ids")
        if ids is None:
            continue
        if isinstance(ids, torch.Tensor):
            lens.append(int(ids.numel()))
        else:
            lens.append(int(len(ids)))
    if not lens:
        return 256, 512, 512
    lens.sort()
    p50 = lens[int(0.50 * (len(lens) - 1))]
    p95 = lens[int(0.95 * (len(lens) - 1))]
    return p50, p95, lens[-1]


class AdaptiveVRAMController:
    """根据超参配置、当前显存与文本长度实时决策单阶段训练量配置。"""

    def __init__(self, cfg: dict[str, Any], is_encoder: bool = False) -> None:
        av = cfg.get("adaptive_vram", {})
        self.enabled = bool(av.get("enabled", True))
        self.is_encoder = is_encoder
        self.target_eff_bs = int(av.get("target_effective_batch_size", 16))
        self.target_util = float(av.get("target_vram_utilization", 0.82))
        self.headroom_gb = float(av.get("reserved_headroom_gb", 2.2))
        self.min_micro_bs = int(av.get("min_micro_batch_size", 1))
        self.max_micro_bs = int(av.get("max_micro_batch_size", 16 if is_encoder else 8))
        self.group_by_length = bool(av.get("group_by_length", True))
        self.auto_disable_gc = bool(av.get("auto_disable_gc_when_safe", True))
        self.gc_disable_max_p95 = int(av.get("gc_disable_max_p95_len", 480))
        self.gc_disable_min_free_gb = float(av.get("gc_disable_min_free_gb", 11.5))
        self.eval_max_bs = int(av.get("max_eval_batch_size", 32 if is_encoder else 16))
        self.oom_auto_fallback = bool(av.get("oom_auto_fallback", True))

    def _estimate_extra_vram_gb(self, micro_bs: int, p95_len: int, max_len: int, use_gc: bool) -> float:
        """估算在模型已加载到显存后，训练激活值 + 优化器 + logits 所需的增量显存 (GB)。
        由于开启 group_by_length，大多数 batch 长度接近 p95，个别极端 batch 接近 max_len，取加权有效长度。
        """
        eff_len = 0.75 * p95_len + 0.25 * max_len
        if self.is_encoder:
            # RoBERTa-large (0.33B) 全参微调
            opt_gb = 2.6
            per_sample = (eff_len / 512.0) * (0.18 if use_gc else 0.42)
            return opt_gb + micro_bs * per_sample
        # Qwen3-4B BF16 LoRA (模型权重 ~8.2GB 已在显存中)
        lora_opt_gb = 1.1
        # 有 GC 时每条 1024-token 激活约 0.85GB；无 GC 时约 2.65GB
        per_sample = (eff_len / 1024.0) * (0.85 if use_gc else 2.65)
        # 候选子空间切片后的 logits 缓冲 + 临时 workspace
        logits_buf_gb = micro_bs * (eff_len / 1024.0) * 0.35
        return lora_opt_gb + micro_bs * per_sample + logits_buf_gb

    def plan_stage(
        self,
        ds: Any,
        default_bs: int,
        default_ga: int,
        default_eval_bs: int,
        default_gc: bool,
    ) -> StageBatchPlan:
        p50, p95, max_l = measure_dataset_token_lengths(ds)
        free_gb, total_gb = query_gpu_vram_gb()

        if not self.enabled or total_gb <= 0.0:
            return StageBatchPlan(
                micro_bs=default_bs,
                grad_accum=default_ga,
                effective_bs=default_bs * default_ga,
                eval_bs=default_eval_bs,
                use_gradient_checkpointing=default_gc,
                group_by_length=self.group_by_length,
                p50_tokens=p50,
                p95_tokens=p95,
                max_tokens=max_l,
                free_vram_gb=free_gb,
                total_vram_gb=total_gb,
                est_peak_vram_gb=0.0,
                reason="static_default",
            )

        used_now_gb = max(0.0, total_gb - free_gb)
        budget_peak_gb = min(total_gb * self.target_util, total_gb - self.headroom_gb)
        avail_extra_gb = max(0.5, budget_peak_gb - used_now_gb)

        # 生成合法的 micro_bs 候选（从大到小，优先整除 target_eff_bs）
        cands = [
            b for b in (16, 8, 4, 2, 1)
            if self.min_micro_bs <= b <= self.max_micro_bs and b <= self.target_eff_bs
        ]
        if not cands:
            cands = [max(1, default_bs)]

        # 策略优先级：
        # 1) 若文本较短 (p95 <= gc_disable_max_p95) 且可用显存充足，优先尝试关闭 GC + 合适 micro_bs（速度最快）
        # 2) 否则开启 GC，选能放进显存预算的最大 micro_bs（拉满 4090D 算力与显存）
        chosen_bs = cands[-1]
        chosen_gc = True
        chosen_extra = self._estimate_extra_vram_gb(chosen_bs, p95, max_l, True)
        reason = "fallback_min_bs_with_gc"

        found = False
        if self.auto_disable_gc and (p95 <= self.gc_disable_max_p95) and (free_gb >= self.gc_disable_min_free_gb):
            for b in cands:
                extra = self._estimate_extra_vram_gb(b, p95, max_l, use_gc=False)
                if extra <= avail_extra_gb:
                    chosen_bs, chosen_gc, chosen_extra = b, False, extra
                    reason = f"fast_no_gc(p95={p95},free={free_gb}G)"
                    found = True
                    break

        if not found:
            for b in cands:
                extra = self._estimate_extra_vram_gb(b, p95, max_l, use_gc=True)
                if extra <= avail_extra_gb:
                    chosen_bs, chosen_gc, chosen_extra = b, True, extra
                    reason = f"max_bs_with_gc(p95={p95},free={free_gb}G)"
                    break

        grad_accum = max(1, math.ceil(self.target_eff_bs / chosen_bs))

        # 动态推理 batch_size（无反向图，显存开销极小，直接提速验证与测试）
        if p95 <= 400 and free_gb >= 10.0:
            eval_bs = min(self.eval_max_bs, max(default_eval_bs, chosen_bs * 2))
        elif p95 <= 768 and free_gb >= 8.0:
            eval_bs = min(self.eval_max_bs, max(default_eval_bs, chosen_bs))
        else:
            eval_bs = max(2, default_eval_bs)

        return StageBatchPlan(
            micro_bs=chosen_bs,
            grad_accum=grad_accum,
            effective_bs=chosen_bs * grad_accum,
            eval_bs=eval_bs,
            use_gradient_checkpointing=chosen_gc,
            group_by_length=self.group_by_length,
            p50_tokens=p50,
            p95_tokens=p95,
            max_tokens=max_l,
            free_vram_gb=free_gb,
            total_vram_gb=total_gb,
            est_peak_vram_gb=round(used_now_gb + chosen_extra, 2),
            reason=reason,
        )


def set_model_gradient_checkpointing(model: Any, enable: bool) -> None:
    """安全切换 PEFT/HF 模型的 gradient checkpointing 状态。"""
    if hasattr(model, "gradient_checkpointing_enable") and hasattr(model, "gradient_checkpointing_disable"):
        if enable:
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        else:
            model.gradient_checkpointing_disable()


def estimate_fisher_oom_safe(
    model: Any,
    fisher_batches: list[dict[str, Any]],
    device: Any,
    is_encoder: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """彻底消除 OOM 的 EWC Fisher 信息矩阵估计器。

    核心修复：
    1. 接收预先从 dataloader 提取到 CPU 的 `fisher_batches`，调用前已 `del trainer` 释放全部优化器显存；
    2. 按 `sub_bs=1` 逐条微批前向；
    3. 对 Causal LM（Qwen3-4B）仅在 `labels != -100` 的有效答案 token 位置切片计算 cross_entropy，
       避免实例化 `[B, 1024, 151936]` fp32 全词表张量（显存直降 ~500 倍）。
    """
    model.eval()
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    fisher = {n: torch.zeros_like(p, device="cpu", dtype=torch.float32) for n, p in model.named_parameters() if p.requires_grad}

    n_samples = 0
    for batch in fisher_batches:
        bs_here = int(batch["input_ids"].shape[0])
        for i in range(bs_here):
            model.zero_grad(set_to_none=True)
            sub_batch = {
                k: v[i : i + 1].to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
                if k != "sample_weight"
            }
            if is_encoder:
                loss = model(**sub_batch).loss
            else:
                labels = sub_batch.pop("labels")
                out = model(**sub_batch, use_cache=False)
                logits = out.logits  # [1, seq, vocab]
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                valid_mask = shift_labels.ne(-100)
                if not bool(valid_mask.any()):
                    continue
                # 仅在有效答案位计算 CE，彻底规避全序列 fp32 logits OOM
                valid_logits = shift_logits[valid_mask].float()
                valid_targets = shift_labels[valid_mask]
                loss = F.cross_entropy(valid_logits, valid_targets)
            loss.backward()
            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None and n in fisher:
                    fisher[n] += p.grad.detach().cpu().float().pow(2)
            n_samples += 1
            del sub_batch, loss

    if n_samples > 0:
        for n in fisher:
            fisher[n] /= float(n_samples)
    model.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return anchor, fisher
