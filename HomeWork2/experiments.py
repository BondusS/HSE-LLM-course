"""Named single-GPU training configurations.

The assignment asks for the baseline, at least three optimisation mechanisms,
and at least two combinations. Short runs (60-90 s) are for screening. The
baseline and the best configuration are re-run for 300 s on the same A100.

Fixed by the assignment and therefore absent from the overrides: model shape,
tokenizer, data split, max_length=512, bf16, AdamW fused, learning rate 3e-4,
constant-with-warmup, warmup 200, weight decay 0.01, seed 42, metric code.
"""

from __future__ import annotations


# Mechanisms under test:
#   1. micro-batch / gradient accumulation (same tokens per optimiser step)
#   2. activation checkpointing
#   3. sequence packing (BFD; TRL 0.23 also turns padding-free on)
#   4. padding-free flattening, with and without FlashAttention-2
#   5. SDPA math kernel vs FlashAttention-2
#   6. torch.compile
#   7. Liger kernels
#   8. activation offloading
#
# A100 40 GB is the memory budget. Baseline is batch 32 x accumulation 2,
# which is the configuration shipped in the template. Larger micro-batches
# are screening runs: if one OOMs, run_experiments.py records the failure
# and continues.

EXPERIMENTS: list[dict] = [
    {
        "name": "baseline",
        "phase": "final",
        "seconds": 300,
        "mechanism": "none",
        "attention": "sdpa",
        "overrides": {},
        "notes": "Template defaults. SDPA, micro-batch 32, accumulation 2, no packing.",
    },
    {
        "name": "baseline_16x4",
        "phase": "final",
        "seconds": 300,
        "mechanism": "batch",
        "attention": "sdpa",
        "overrides": {
            "per_device_train_batch_size": 16,
            "gradient_accumulation_steps": 4,
        },
        "notes": (
            "Runnable stand-in for the template. Batch 32x2 OOMs on A100 40 GB "
            "when cross-entropy materialises fp32 logits. 16x4 keeps the same "
            "64 sequences per optimiser step, SDPA, and no other optimisation."
        ),
    },
    {
        "name": "flash_attn2_16x4",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "flash_attention_2",
        "attention": "flash_attention_2",
        "overrides": {
            "per_device_train_batch_size": 16,
            "gradient_accumulation_steps": 4,
        },
        "notes": "FlashAttention-2 at the batch that fits. The template batch 32 OOMs in cross-entropy, same as SDPA.",
    },
    {
        "name": "torch_compile_16x4",
        "phase": "screen",
        "seconds": 120,
        "mechanism": "torch_compile",
        "attention": "sdpa",
        "overrides": {
            "per_device_train_batch_size": 16,
            "gradient_accumulation_steps": 4,
            "torch_compile": True,
        },
        "notes": "Inductor at the fitting batch. The template-batch compile failed on a Triton mismatch, not on the model.",
    },
    {
        "name": "offload_fa2_16x4",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "activation_offloading",
        "attention": "flash_attention_2",
        "overrides": {
            "per_device_train_batch_size": 16,
            "gradient_accumulation_steps": 4,
            "activation_offloading": True,
        },
        "notes": "Offload with FlashAttention-2. SDPA offload crashed on an unaligned attn_bias.",
    },
    {
        "name": "batch_8x8",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "batch",
        "attention": "sdpa",
        "overrides": {
            "per_device_train_batch_size": 8,
            "gradient_accumulation_steps": 8,
        },
        "notes": "Same 64 sequences per optimiser step, smaller micro-batch.",
    },
    {
        "name": "batch_64x1",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "batch",
        "attention": "sdpa",
        "overrides": {
            "per_device_train_batch_size": 64,
            "gradient_accumulation_steps": 1,
        },
        "notes": "Same 64 sequences per optimiser step, one large micro-batch.",
    },
    {
        "name": "grad_ckpt",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "activation_checkpointing",
        "attention": "sdpa",
        "overrides": {
            "gradient_checkpointing": True,
        },
        "notes": "Recompute activations in backward. Expect lower memory and lower tok/s.",
    },
    {
        "name": "packing",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "packing",
        "attention": "flash_attention_2",
        "overrides": {
            "packing": True,
            "per_device_train_batch_size": 16,
            "gradient_accumulation_steps": 2,
        },
        "notes": (
            "BFD packing. TRL 0.23 forces padding-free for strategy=bfd, "
            "so this run uses FlashAttention-2. Micro-batch is halved because "
            "packed rows are dense 512-token sequences."
        ),
    },
    {
        "name": "padding_free_sdpa",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "padding_free",
        "attention": "sdpa",
        "overrides": {
            "padding_free": True,
            "per_device_train_batch_size": 32,
            "gradient_accumulation_steps": 2,
        },
        "notes": "Flattened batch without FlashAttention. SDPA does not isolate documents.",
        "eligible": False,
    },
    {
        "name": "padding_free_fa2",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "padding_free",
        "attention": "flash_attention_2",
        "overrides": {
            "padding_free": True,
            "per_device_train_batch_size": 32,
            "gradient_accumulation_steps": 2,
        },
        "notes": "Same flattening with FlashAttention-2, which honours position_ids.",
    },
    {
        "name": "flash_attn2",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "flash_attention_2",
        "attention": "flash_attention_2",
        "overrides": {},
        "notes": "Drop-in attention swap. Batch and everything else match the baseline.",
    },
    {
        "name": "torch_compile",
        "phase": "screen",
        "seconds": 120,
        "mechanism": "torch_compile",
        "attention": "sdpa",
        "overrides": {
            "torch_compile": True,
        },
        "notes": "Inductor on the SDPA baseline. Warmup steps absorb the compile.",
    },
    {
        "name": "liger",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "liger",
        "attention": "sdpa",
        "overrides": {
            "use_liger_kernel": True,
        },
        "notes": "Liger fused norms, SwiGLU and linear-cross-entropy on Qwen3.",
    },
    {
        "name": "activation_offload",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "activation_offloading",
        "attention": "sdpa",
        "overrides": {
            "activation_offloading": True,
        },
        "notes": "Offload saved activations to CPU. Expect lower memory and lower tok/s.",
    },
    {
        "name": "fa2_liger",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "flash_attention_2+liger",
        "attention": "flash_attention_2",
        "overrides": {
            "use_liger_kernel": True,
        },
        "notes": "Combination: FlashAttention-2 plus Liger, baseline batch.",
    },
    {
        "name": "fa2_compile",
        "phase": "screen",
        "seconds": 120,
        "mechanism": "flash_attention_2+torch_compile",
        "attention": "flash_attention_2",
        "overrides": {
            "torch_compile": True,
        },
        "notes": "Combination: FlashAttention-2 plus torch.compile.",
    },
    {
        "name": "pack_fa2_liger",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "packing+flash_attention_2+liger",
        "attention": "flash_attention_2",
        "overrides": {
            "packing": True,
            "use_liger_kernel": True,
            "per_device_train_batch_size": 16,
            "gradient_accumulation_steps": 2,
        },
        "notes": "Combination: packed dense sequences, FlashAttention-2, Liger.",
    },
    {
        "name": "ckpt_offload",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "activation_checkpointing+offloading",
        "attention": "sdpa",
        "overrides": {
            "gradient_checkpointing": True,
            "activation_offloading": True,
        },
        "notes": "Combination aimed at memory, not speed. Both recompute or move activations.",
    },
    {
        "name": "pack_fa2_liger_bs32",
        "phase": "screen",
        "seconds": 90,
        "mechanism": "packing+flash_attention_2+liger+batch",
        "attention": "flash_attention_2",
        "overrides": {
            "packing": True,
            "use_liger_kernel": True,
            "per_device_train_batch_size": 32,
            "gradient_accumulation_steps": 1,
        },
        "notes": "Same kernels as pack_fa2_liger, larger packed micro-batch if memory allows.",
    },
]


def by_name(name: str) -> dict:
    for experiment in EXPERIMENTS:
        if experiment["name"] == name:
            return experiment
    known = ", ".join(item["name"] for item in EXPERIMENTS)
    raise KeyError(f"unknown experiment {name!r}; known: {known}")
