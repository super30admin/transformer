# Week 10 — Day 1: Transformer Architecture

## Goal
Build a working mental model of the **Transformer block** by implementing the forward pass in NumPy:
- token embeddings
- positional encodings
- multi-head self-attention
- feed-forward network (FFN)
- residual connections + layer norm

This lab is about *architecture comprehension and shape discipline*, not training a large model.

## Outcome
By the end you will be able to:
- Describe the Transformer block data flow (what calls what)
- Implement a minimal encoder-style block forward pass
- Explain why residuals + layer norm stabilize optimization
- Explain the role of positional encoding
- Track shapes cleanly: (B, T, Dmodel) ↔ (B, heads, T, Dhead)

## How to Start
Open:
- `transformer_student_lab.ipynb`

Run cells top-to-bottom.

## Lab Rules
- Offline-only.
- No hardcoded outputs.
- Deterministic RNG.
- Forward-pass only (no full training today).

## Out of Scope
- Full training loop / backprop for the full Transformer
- FlashAttention / kernel optimizations
- Multi-layer stacks / decoder-only generation (later)

## Dataset + Why
We use tiny integer token sequences so you can inspect attention weights and verify masking.

---

## Sections / Tasks

### 0 — Building blocks
- stable softmax
- layer norm
- GELU (optional) / ReLU

### 1 — Embeddings + positional encoding
- token embedding lookup
- sinusoidal positional encoding

### 2 — Multi-head self-attention
- Q/K/V projections
- scaled dot-product attention
- causal/padding masks
- output projection

### 3 — FFN
- linear → activation → linear

### 4 — Transformer block
- Pre-LN: `LN(x) -> attn -> residual -> LN -> ffn -> residual`
- sanity checks: shapes, weight sums, masking behavior

---

## Checkpoint Questions
1. Why do Transformers need positional information?
2. What is the difference between Pre-LN and Post-LN Transformers?
3. Why does the FFN exist if attention already mixes tokens?
4. Where does the O(T^2) memory/time come from?

## Interview Angles / Gotchas
- Masking must happen before softmax.
- LayerNorm operates over feature dimension, not batch.
- Head splitting/merging is a common source of bugs.

## Submission Expectations
- Completed notebook
- All `check()` invariants pass

## Stretch Problems
- Implement cross-attention (encoder-decoder).
- Add dropout (deterministic stub).
- Add a tiny KV-cache for autoregressive decoding.
