# Prompt Templates

All frozen prompt templates live in [`geb/prompts.py`](../geb/prompts.py) and are hashed via `get_prompt_hashes()` for six-key content-addressed caching.

| Function / Constant | Module / Role | Input Visibility |
|---|---|---|
| `BLIND_VISUAL_PROMPT` | Module I — Blind visual extraction `V[K]` | Image `I` only (blind to `T`, `E`) |
| `build_claim_parsing_prompt` | Module I — Atomic claim decomposition `C[M]` | Caption `T` only (blind to `I`, `E`) |
| `build_evidence_parsing_prompt` | Module I — Verbatim evidence parsing `F[J]` | Snippets `E[1:N]` in batches of up to 6 (blind to `I`, `T`) |
| `build_direct_visual_relation_prompt` | Module II — Direct visual relations `Rv[M]` | Image `I`, `V[K]`, `C[M]`, `T` (blind to `E`) |
| `build_evidence_binding_prompt` | Module III — Tri-axis fact binding | `T`, `V[K]`, `C[M]`, `Rv*[M]`, `F[J]` |
| `build_evidence_override_role_prompt` | Module III — Four-role epistemic audit | `T`, `V[K]`, `C[M]`, structurally bound `B` (260-char cap) |
| `build_relation_aware_final_prompt` | Module II/III — Visual-only `y_vis` & unbound final reasoning | `T`, `Rv*[M]`, bound facts `B` (or empty) |
| `build_role_constrained_final_prompt` | Module III — Role-constrained joint reasoning | `T`, `Rv*[M]`, override-eligible `B*`, non-overriding `B_aux` |
| `build_no_context_prompt` | Baseline — No-Context | Image `I`, Caption `T` |
| `build_direct_prompt` | Baseline — Direct / CLIP Rerank | Image `I`, Caption `T`, snippets |
| `build_cot_baseline_prompt` | Baseline — Structured CoT | Image `I`, Caption `T`, snippets |
| `build_ep_defense_prompt` | Baseline — Adapted cross-modal defense | Image `I`, Caption `T`, CLIP top-3 snippets |
| `build_unbounded_decomposed_prompt` | Baseline — Unbounded dual-channel (`unbounded_g1`) | `T`, `V[K]`, `C[M]`, `Rv[M]`, raw snippets |
| `build_cove_context_prompt` | Reference — Precomputed COVE context (5Pils-OOC) | Image `I`, Caption `T`, COVE 7-slot context |
