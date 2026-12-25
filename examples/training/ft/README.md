# llama-ft finetuning framework

`llama-ft` builds on `llama_opt` / `ggml_opt` (the same engine as
`llama-finetune`) and adds mode, placement and export handling.

## Placement: CUDA, CPU and RPC

Placement is done by ggml's backend scheduler, not by this tool, so use the
standard llama.cpp flags — they are what actually shard tensors, KV and
optimizer-adjacent buffers across devices:

```sh
# multi-GPU
llama-ft --model base.gguf --file train.txt -ngl 999 --dev CUDA0,CUDA1 --split-mode layer ...

# CPU + RPC server (ggml-rpc-server -d CUDA0 -p 50052, etc.)
llama-ft --model base.gguf --file train.txt -ngl 999 --dev CPU --rpc 127.0.0.1:50052 ...

# CPU only: build without CUDA/RPC backends, or --dev CPU --ngl 0
```

`--ft-device-plan CUDA0:8GiB,CUDA1:8GiB,CPU:16GiB,RPC:host:50052:8GiB` is
parsed and reported (and `--ft-dry-run` validates it) as an explicit record
of intended budgets. It deliberately does not override `--dev/--rpc`:
silently disagreeing with the scheduler would produce worse placement than
letting ggml decide.

Optimizer state (AdamW moments) is F32 and lives in `ggml_opt`'s static
context; it is not sharded in this version. That is the main reason very
large full-parameter runs still want most weights on GPU.

## Modes

### `sft` (default)
Full-parameter training on a BF16 master by default (`--ft-master bf16`; use `--ft-master f32` for an FP32 master). The loaded model is converted in place to the master dtype; optimizer state (AdamW grads/m/v) stays F32, so BF16 halves weight memory but not optimizer memory. BF16 weights require the BF16-capable `OPT_STEP_ADAMW`/`OPT_STEP_SGD` and `OUT_PROD` kernels added in `ggml/src/ggml-cpu/ops.cpp` and `ggml/src/ggml-cuda/opt-step-*.cu` -- stock `llama-finetune` aborts on BF16 weights. Output is saved with
`llama_model_save_to_file`; use `llama-quantize` afterwards if you want a
quantized copy.

### `qad-nvfp4`
True QAD with a straight-through estimator: before every training eval,
2D float params are replaced in place by `dequant(quant(w))` in
`GGML_TYPE_NVFP4`, and after the eval the optimizer delta is folded back
into the saved master (`master += updated - dequantized`). The forward
pass therefore always sees NVFP4 weights, gradients flow to the master
unchanged (STE), and the master keeps its sub-grid residual instead of
being snapped to the grid. Works on BF16 (default) and F32 masters.
Do not load an already-NVFP4 model, as quantized tensors are skipped.

### `dflash2`
Trains a `general.architecture = dflash` draft model on the same corpus
(CE via `llama_opt`). `--ft-target <teacher.gguf>` is accepted and
validated, but teacher hidden-state / KV distillation is not yet wired:
the draft graph's context injection comes from the target at inference
time, and `llama_opt` trains a single model. `--ft-allow-draft-only`
permits draft-only CE training. Do not expect acceptance-rate gains from
draft-only training on its own; it is a bootstrap for the distillation
step, not a substitute.

### `qlora`
Frozen base (typically quantized, e.g. NVFP4) + trainable LoRA
`lora_a`/`lora_b` adapters only. `llama_opt` marks adapter tensors as
params when `train_lora` is set (base weights are never flagged), so the
optimizer updates only the adapters. With no `--lora` given, a fresh
adapter is generated from the base GGUF (`--ft-lora-rank`,
`--ft-lora-alpha`): F32 `a` (random normal) and zero `b` for the attn
q/k/v/output and ffn gate/up/down targets. The trained adapter is saved
to `--output` as a LoRA GGUF (load it with `--lora`). Adapter tensors are
F32, so they train on CPU and CUDA regardless of the base dtype.

BF16 full-parameter training works: `ggml_build_backward_expand` accepts
BF16 sources, the CPU/CUDA `OPT_STEP_*` kernels handle BF16 weights with
F32 or BF16 grads, and the CPU `OUT_PROD` kernel handles BF16 inputs
(the CPU opt-step kernels compute per-tensor strides correctly for
mixed-dtype weight/momenta). Verified on CPU and CUDA: BF16 full FT
learns (loss 5.8 -> 1.48 on a tiny model) about as well as F32.

## Examples

```sh
# NVFP4 QAD on two GPUs, then quantize the master for deployment
llama-ft --ft-mode qad-nvfp4 --model base.gguf --file train.txt \
  -c 512 -b 512 -ub 512 -ngl 999 --dev CUDA0,CUDA1 --epochs 2 \
  -o master-bf16.gguf
llama-quantize master-bf16.gguf master-nvfp4.gguf NVFP4

# QAD with an RPC server holding part of the model
ggml-rpc-server -d CUDA1 -p 50052 &
llama-ft --ft-mode qad-nvfp4 --model base.gguf --file train.txt \
  -c 512 -b 512 -ub 512 -ngl 999 --dev CUDA0 --rpc 127.0.0.1:50052 \
  --ft-device-plan CUDA0:8GiB,RPC:127.0.0.1:50052:8GiB -o master-bf16.gguf

# Validate config/placement without training
llama-ft --ft-mode qad-nvfp4 --model base.gguf --ft-dry-run
```

## JSONL Q/A datasets

`--ft-jsonl FILE` is an alternative to `--file` for plain text. Each line
is a JSON object; the first matching shape wins:

- `{"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]}` — rendered with the model's chat template
- `{"prompt": ..., "completion": ...}`
- `{"question": ..., "answer": ...}`
- `{"instruction": ..., "output": ...}` / `{"input": ..., "output": ...}`
- `{"text": ...}` — unmasked, like `--file`

Each record becomes one datapoint (padded to `-c`); only the
completion/answer tokens carry labels — prompt tokens are masked
(`labels_sparse = -1`). Records longer than `-c` are skipped. `--file`
text training is unchanged.

## Checkpoints and resume

`--ft-checkpoint DIR` saves after each completed epoch: the weights
(`adapter.gguf` for qlora, `model.gguf` otherwise), the optimizer state
(`opt.bin`: AdamW momenta and step counter), and a `meta` file written
last, which marks the checkpoint complete.

`--ft-resume DIR` restores the weights and optimizer state, skips the
completed epochs, and continues with the same total `--epochs`. For
full-parameter training `--model` is optional on resume (the checkpoint
model is used); for qlora the checkpoint adapter is loaded instead of
generating a fresh one. Future checkpoints are written back to the
resume dir unless `--ft-checkpoint` is given separately. Checkpoints
are taken at epoch boundaries only; the per-epoch dataset permutation
is not restored, so a resumed run is not bit-identical to an
uninterrupted one.
