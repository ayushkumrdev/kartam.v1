# Kartam.v1 — Engineering Plan

Derived from *KARTAM Technical Design & Execution Plan v1.0* (11 Dec 2026), which remains the controlling specification.
This document turns it into an executable task breakdown and records what has already been verified.

Status: **WP0/WP1 started** — checkpoint metadata audited; no GPU work yet.

---

## 0. What has been verified so far (11 Dec 2026)

### 0.1 Base checkpoint

| Item | Value |
|---|---|
| Repo | `bharatgenai/Param2-17B-A2.4B-Thinking` |
| Pinned revision | `a49618234cc317129db8c77778973d3b2bb0d6d1` (last modified 2026-11-26) |
| Access | Public but **gated (auto-approve)** — HF token required for config/weights |
| License | Apache 2.0; `NOTICE` present (Copyright 2026 BharatGen Technology Foundation; trademark + naming notice) |
| Weights | 4 safetensors shards, **34.30 GB** BF16 total |
| Architecture | 21 layers (layer 0 dense MLP, layers 1–20 MoE), hidden 2048, 32 Q heads / 8 KV heads, head_dim 64, QK-norm, 64 routed experts (top-6, sigmoid router with expert bias, fp32 router) + 2 shared experts, vocab 128k, tied embeddings, 32k context, RoPE θ=500k |

### 0.2 Library support (checked against PyPI wheels)

| Library | Latest | Param2 support |
|---|---|---|
| transformers | 5.27.0 | **Native** `models/param2moe` (config subclasses GLM-4-MoE; checkpoint weight names converted on load). Present since 5.25. |
| vllm | 0.35.0 | **Native** `model_executor/models/param2moe.py`, declares `SupportsLoRA` |
| peft | 0.22.0 | — |
| trl | 1.20.0 | — |
| torch | 2.15.0 | — |

The model card README still says "Transformers 4.52.3, `trust_remote_code=True`, v5 coming soon"; `config.json` says 5.3.0.
→ Three code paths exist. **Decision: use native Transformers ≥5.25 (`trust_remote_code=False`)** per design doc §2.3; the
repo's `modeling_param2moe.py` is the reference/fallback only.

### 0.3 Module-name mismatch — the #1 Stage-0 risk

The same weights have **different module names** depending on the loader:

| | Checkpoint / remote code | Native Transformers v5 | vLLM 0.35 |
|---|---|---|---|
| QKV | `attention.query_key_value` (fused) | `self_attn.q_proj`, `k_proj`, `v_proj` (split) | `self_attn.qkv_proj` (fused; LoRA packed from `query_key_value`) |
| Out proj | `attention.dense` | `self_attn.o_proj` | `self_attn.o_proj` |
| Routed experts | per-expert `experts.N.{gate,up,down}_proj` | fused 3D `experts.gate_up_proj` / `experts.down_proj` | fused |

Consequence: a PEFT adapter trained on native `q_proj/k_proj/v_proj/o_proj` **may not load directly into vLLM** for rollout/eval
serving. Stage 0 must test: train tiny adapter (native) → load in vLLM → compare token log-probs vs. HF. Fallbacks, in order:
(a) adapter-name conversion script (stack q/k/v LoRA-A, block-diag LoRA-B into `qkv_proj`), (b) merge adapter into base and serve merged weights.

LoRA r=16 on attention only (native names) ≈ **4.5M trainable params** (0.026% of 17B). Fine for K-SFT-001, but small — see ablation A3.

### 0.4 Chat / tool format (from `chat_template.jinja`)

- Qwen/Hermes-style tools: tool schemas in system prompt inside `<tools></tools>`; calls emitted as
  `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`; multiple calls per turn allowed.
- Tool results are rendered **inside a `user` turn** as `<tool_response>…</tool_response>` (consecutive tool messages merged).
- Turns delimited `<|im_start|>{role}\n … <<|EOS|>>\n`.
- **Every assistant turn always renders a `<think>…</think>` block** (empty if no reasoning) — including past turns; reasoning is *not* stripped from history.
- Assistant output is wrapped in `{% generation %}` → assistant-only loss masks via `return_assistant_tokens_mask` / TRL `assistant_only_loss=True` should work natively. Must be unit-tested.
- When tools are present the template auto-injects an identity line: *"You are developed by BharatGen, and your architecture is Param-2…"*.
- Recommended decoding: greedy (`do_sample=False`) for eval; README sample uses T=0.7, top-p 0.9, top-k 50. README example sets `use_cache=False` (suspicious for remote code; check KV-cache correctness in native path).

Implications for KTD:
1. Each assistant step needs a **short** `reasoning_content` (plan/rationale), not empty and not long. Empty think blocks everywhere would teach the model to stop thinking in agent turns; long ones blow up context because history keeps them. Target ≤150 tokens/step; measure.
2. Trajectories must be stored in the native message schema (`role`, `content`, `reasoning_content`, `tool_calls`) and rendered only via the pinned template.
3. Release-time decision: keep or override the identity line for Kartam (naming rules, design doc §2.4). Do not change it for training.

### 0.5 Baseline published scores (zero-shot, thinking=false, from model card)
IFEval 34.1, HumanEval 36.6, MBPP 47.0, GSM8K 57.3, MMLU 57.8; strong Indic (MMLU-Hi 64.1, Indic BoolQ 87.7).
→ Expect a **weak agentic baseline**; good room for +5pp, but also high risk that self-generated positive trajectories are scarce on harder tasks (see §3 data strategy).

### 0.6 Access status

| Resource | Status | Needed for |
|---|---|---|
| Hugging Face | Network allowed in `kartam.v1` env; token works for gated files | Stage 0 |
| AWS | Read-only inventory done 11 Dec (see §0.7). **All GPU vCPU quotas in ap-south-1 = 0** → no GPU launch possible until a quota increase is approved | Storage, tracking, fallback GPUs |
| Cluster A | **Unknown** | All GPU work |
| This dev container | 4 CPU / 15 GB RAM / no GPU | Code, CPU tests, tiny-model tests, data pipeline |

### 0.7 AWS inventory (ap-south-1, read-only, 11 Dec 2026)

| Check | Result |
|---|---|
| GPU types offered in region | p5.4xlarge (1a/1b/1c), p5.48xlarge (1a/1b/1c), p5e.48xlarge, p5en.48xlarge (1a/1b), p4d.24xlarge, p6-b200.48xlarge (1a/1c), g6e.*, g5.48xlarge, g6.48xlarge |
| vCPU quota — On-Demand P | **0** |
| vCPU quota — On-Demand G/VT | **0** |
| vCPU quota — Spot P / Spot G/VT | **0 / 0** |
| Capacity reservations | none |
| Existing instances | Several non-GPU instances; shared account with other teams' workloads |
| Project user permissions | EC2 describe allowed; **denied**: Service Quotas list, S3 list buckets, Budgets, SSM |

Implications:
- AWS GPU fallback requires a **Service Quotas increase request** (On-Demand P: 8 vCPU for 1× p5.4xlarge — verify vCPU count at request time; 192 for p5.48xlarge) submitted by an account admin, plus cost approval.
- S3 project bucket and budget alarms must be created by an admin (user lacks permissions).
- Until then, **Cluster A is the only GPU path**.

---

## 1. Key engineering decisions (in addition to design doc §13)

| # | Decision | Rationale |
|---|---|---|
| D1 | Native Transformers ≥5.25, pinned exactly; no `trust_remote_code` | Doc §2.3; native code is reviewed upstream |
| D2 | vLLM for all generation (baseline eval, trajectory sampling, DPO candidates, GRPO rollouts); HF only for training | HF MoE generate is slow; GPU budget is dominated by generation, not SFT |
| D3 | Stage-0 tests run first on a **tiny random-init `Param2MoeConfig` model on CPU** (module names, PEFT targeting, masking, save/reload), then on real weights on GPU | Lets most of WP1 proceed before Cluster A is available |
| D4 | Positive SFT data = **rejection-sampled** trajectories: Param 2 itself (best-of-N with validators) + an open-weight teacher whose license permits training derivatives | Self-generated data stays in-distribution (format, thinking style) and helps retention. Any commercial API teacher only after checking its terms of use permit training other models |
| D5 | Rendered-and-masked training samples produced by one function shared by SFT, DPO, eval | Single source of truth for the chat format |
| D6 | Experiment tracking: MLflow (self-hosted, S3 artifact store) unless Cluster A already has W&B/MLflow | Keeps data inside approved boundary |
| D7 | Sandbox: rootless Docker/Podman (gVisor if available) per episode, no network by default, CPU/mem/time/output caps | Doc §3.3, §4.4 |

---

## 2. Repository layout

```
kartam/
  common/        # schema (trajectory, task, tool), chat rendering + masking, config, artifact/checksum utils
  kenv/          # agent runtime: episode loop, tool registry, sandbox driver, budgets, audit log
    tools/       # read_file, list_dir, write_file, edit_file, run_python, run_shell, run_tests, calc, http_get(allowlist)
    validators/  # task-specific independent checkers
  ktd/           # task generators per family, trajectory capture, sanitizer, dedup, split builder, dataset cards
  train/         # sft.py, dpo.py, grpo/ (rollout svc, reward fns), configs/*.yaml
  eval/          # KAEB harness, metrics, retention suite (lm-eval-harness wrapper), reports
  infra/         # inventory scripts, scheduler adapters (slurm/, k8s/, local/), container defs, lockfiles
experiments/     # one record per run: config, git sha, model rev, dataset version, seed, metrics, artifact URIs
benchmarks/kaeb/ # task specs only; hidden variants live in a locked S3 prefix, never in git
tests/
docs/
```

---

## 3. Work packages — concrete task breakdown

Legend: 🟢 can start now (CPU) · 🟡 needs GPU · 🔴 needs approval (paid AWS / long job)

### WP0 — Infrastructure inventory & security (3–5 days)
- [ ] 🟢 `infra/inventory/cluster.sh`: nvidia-smi topology, driver/CUDA, node count, scheduler (sinfo/kubectl), shared FS, egress, container runtime. *User runs on Cluster A and shares output.*
- [ ] 🟢 `infra/inventory/aws.py` (read-only): identity, P/G vCPU quotas (on-demand + spot), instance offerings per AZ in ap-south-1, S3 buckets, budgets. *Needs valid, narrowly-scoped keys.*
- [ ] 🔴 Create S3 bucket `kartam-<acct>-ap-south-1` (SSE-KMS, block public, versioning) with prefixes `models/ datasets/ runs/ eval/ kaeb-hidden/`.
- [ ] 🔴 IAM roles: `kartam-train`, `kartam-storage-ro/rw`, `kartam-sandbox` (no AWS access at all). Budget alarm + GPU-instance auto-stop.
- [ ] Deliverable: `docs/compute_decision.md` (doc milestone 1).

### WP1 — Model compatibility & baseline (4–6 days)
- [ ] 🟢 Pin env: Python 3.12, torch, transformers, peft, trl, vllm, accelerate, flash-attn — resolve a mutually compatible set; `uv.lock` + container image.
- [ ] 🟢 Tests (tiny random model + real tokenizer, CPU):
  - template renders system/tools/user/assistant(+reasoning, +tool_calls)/tool; byte-exact golden files
  - assistant-mask covers exactly assistant spans incl. `<think>`, `<tool_call>`, trailing `<<|EOS|>>`; tool responses and user turns masked
  - tool-call parser round-trip (render → parse → equal), malformed-JSON handling
  - module inventory; LoRA on `q_proj,k_proj,v_proj,o_proj` → trainable param report; no grads on experts/router
  - forward/backward/optimizer step; adapter save → reload → identical logits
- [ ] 🟡 Same tests on real weights (1×H100/A100-80GB): load, peak memory at 2k/4k/8k seq with grad-ckpt, tokens/s.
- [ ] 🟡 **vLLM ↔ PEFT adapter compatibility test** (§0.3) + HF-vs-vLLM logprob parity on 50 prompts.
- [ ] 🟡 Check native vs remote-code logits parity on 20 prompts (catches conversion bugs).
- [ ] Gate: doc §6.1 Stage-0 acceptance. Deliverable: `docs/compat_report.md` (milestone 2).

### WP2 — K-Env and KTD pilot (1–2 weeks; mostly 🟢)
- [ ] Trajectory/task/tool JSON schemas (doc §5.2 fields) + validation.
- [ ] Runtime loop: objective → model → parse → policy check → sandbox exec → observation → … → stop; budgets (max steps 20, wall-clock, tokens); full trace capture.
- [ ] Sandbox driver + isolation tests (no egress, no host FS, resource caps, kill on timeout).
- [ ] Tool implementations with typed schemas, structured errors, output truncation.
- [ ] Task generators per family (doc §5.5 mix) with deterministic validators; error-injection for recovery tasks; difficulty tiers.
  Sources: programmatic (bugs in small repos, CSV/JSON transforms, mock REST APIs served locally, multi-file workflows), human-authored seed tasks.
- [ ] Lineage-aware splits; KAEB 500 tasks authored **first** and locked to S3 before any training data generation; near-dup filter (MinHash) between KTD and KAEB.
- [ ] 🟡 Generate: smoke set 50–100 → pilot 2,000 verified (sample N=8/task from Param 2 + teacher via vLLM; keep only validator-passed; cap per-template).
- [ ] Deliverables: `docs/kenv_spec.md`, `docs/ktd_datacard.md` (milestones 4, 5).

### WP1b — Baseline evaluation (in parallel with WP2 end)
- [ ] 🟡 Param 2 on 300–500 dev tasks + retention suite (MMLU, GSM8K, HumanEval/MBPP, IFEval, MMLU-Hi, Indic BoolQ, Marathi/Hindi samples). Greedy, identical budgets. Deliverable: `docs/baseline_report.md` (milestone 3).

### WP3 — K-SFT-001 (4–7 days)
- [ ] Config exactly per doc §6.3 (r16/α32/do0.05, attention-only, LR 2e-5, 1 epoch, seq 4096, mb1, eff. batch 16, AdamW, cosine, grad-ckpt, BF16).
- [ ] 🟡 Smoke run on smoke set (seq 2048) → full pilot run. Budget estimate: ~8M tokens × 2.4B active ⇒ compute is small; expect **hours, not days**, on 1×H100 (HF MoE kernels are the bottleneck — measure).
- [ ] Eval: val loss, action-format validity, KAEB-dev success, retention suite. Go/No-go per doc §6.3.
- [ ] Deliverable: adapter + `experiments/K-SFT-001/` record (milestone 6).

### WP4 — SFT ablations (4–7 days)
- A1 LoRA rank 8/16/32 · A2 LR 2e-5 vs 5e-5 · **A3 targets: attention vs attention + shared experts + layer-0 dense MLP** (standard Linears, always active, no router effect — cheaper middle step before routed-expert LoRA) · A4 seq 4k vs 8k · A5 with/without 10–20% general-replay data (retention). One variable per run.

### WP5 — DPO (1 week)
- [ ] Pairs from same prompts: validator-passed vs failed (or more efficient passed) trajectories from SFT model; 2k–5k pairs; reference = adapter-disabled base (TRL `ref_model=None` with PEFT) or precomputed logps.
- [ ] Gate per doc §6.4.

### WP6 — GRPO pilot (1–2 weeks)
- [ ] Rollout service (vLLM + K-Env, multi-turn) → reward service (doc §6.5 weights, safety veto) → trainer (TRL GRPO with custom multi-turn rollout fn, or verl/OpenRLHF if TRL multi-turn is insufficient — decide after a 1-day spike).
- [ ] Reward audit: known-good/known-bad trajectories, adversarial "claims done" tests. G=4 samples/task initially.
- [ ] Needs ≥2 GPUs realistically (1 vLLM rollout, 1 trainer); 🔴 if AWS.

### WP7 — Final KAEB evaluation (4–6 days) · WP8 — Model card & report (3–5 days)
- Base vs SFT vs DPO vs RL, identical conditions, repeated runs + bootstrap CIs; hidden set unlocked once.
- Model card: "Kartam", "Fine-tuned from BharatGen Param 2 17B Thinking", Apache-2.0 LICENSE + NOTICE + change statement, no endorsement implication, limitations, no AGI claims.

---

## 4. Compute plan

| Phase | Minimum | Comfortable |
|---|---|---|
| WP1 real-weight tests, baseline eval, SFT, DPO | 1× 80GB GPU (H100/A100) | 2× H100 (one serving vLLM, one training) |
| WP2 data generation (sampling 2k tasks × N=8) | 1× 80GB GPU running vLLM | 2–4× H100 |
| WP6 GRPO | 2× H100 | 8× H100 (p5.48xlarge) |

48 GB cards (L40S/g6e) are **not** sufficient for BF16 LoRA training of this model (34.3 GB weights + activations + optimizer); usable only for vLLM inference.
AWS fallback in ap-south-1: p5.4xlarge (1×H100) for WP1/3/5, p5.48xlarge only for WP6 — subject to quota/AZ capacity check and explicit approval.

---

## 5. Immediate next steps

| # | Owner | Action |
|---|---|---|
| 1 | You | Revoke the HF token pasted in chat; create a new **read** token and save it as an environment Network secret for `huggingface.co` |
| 2 | You | Share Cluster A inventory (run `infra/inventory/cluster.sh` once written, or `nvidia-smi`, `sinfo`/`kubectl get nodes`, `df -h`, egress test) |
| 3 | You | Provide AWS access: dedicated IAM user, read-only EC2/ServiceQuotas/Budgets + one project S3 bucket; set as env vars in the `kartam.v1` environment |
| 4 | Claude | Scaffold repo, pinned env, Stage-0 CPU test suite on tiny model + real tokenizer/template (🟢) |
| 5 | Claude | Trajectory schema, K-Env runtime + sandbox + tools, first task generators (🟢) |
| 6 | Both | Author/lock KAEB task specs before any trajectory generation |

## 6. Open questions for the project owner
1. Cluster A: GPU type/count, scheduler, data egress rules — can model weights and datasets be copied to/from S3?
2. Teacher model(s) allowed for trajectory generation (license/ToS-cleared list)?
3. Who authors human seed tasks and KAEB items, and who reviews them?
4. Target languages for the retention suite beyond Hindi/Marathi?
5. How will the Kartam application consume the model — merged weights via vLLM, or base + adapter? (affects §0.3 choice)
