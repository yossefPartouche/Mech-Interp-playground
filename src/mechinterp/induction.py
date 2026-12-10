"""
This file will contain tools for identifying and verifying induction heads
"""
from transformer_lens import HookedTransformer
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.hook_points import HookPoint
import torch as t
from torch import Tensor
from jaxtyping import Int, Float
from transformer_lens import utils
import einops

# ── 1. Inputs ──────────────────────────────────────────────────────────────
def generate_repeated_tokens(model: HookedTransformer | TransformerBridge, seq_len: int, batch_size: int=1, seed: int=0) -> Int[Tensor, "batch_size full_seq_len"]: 
    """[BOS, r_1..r_N, r_1..r_N] on model's device. Shape (batch, 1 + 2N)."""
    gen = t.Generator().manual_seed(seed)
    prefix = t.full((batch_size, 1), model.tokenizer.bos_token_id, dtype=t.int64)
    rep_tokens_half = t.randint(0, model.cfg.d_vocab, (batch_size, seq_len), dtype=t.int64, generator=gen)
    rep_tokens = t.cat([prefix, rep_tokens_half, rep_tokens_half], dim=-1).to(device=model.cfg.device)
    return rep_tokens

# ── 2. Behaviour (activations) ─────────────────────────────────────────────
def correct_log_probs(logits: Float[Tensor, "batch posn d_vocab"], tokens: Int[Tensor, "batch posn"]) -> Float[Tensor, "batch posn-1"]:
    """Computes how much probability did the model give to the right answer; Shape (batch, seq-1)."""
    # Computes the log-softmax of the vocab for each position 
    log_probs = logits.log_softmax(dim=-1)
    # created a shifted version to the right
    next_tokens = tokens[:, 1:].to(log_probs.device)
    # Collect the probs of the actual (shifted) tokens
    # `gather()` require same dimensions and after the operation 
    # we can remove that added dimension for clarity
    correct_log_probs = log_probs[:, :-1].gather(-1, next_tokens.unsqueeze(-1)).squeeze(-1)
    return correct_log_probs

def stripe_score(pattern: Float[Tensor, "batch head_index query key"], offset: int) -> Float[Tensor, "head_index"]:
    """Mean attention on the diagonal at `offset` → one score per head."""
    stripe = pattern.diagonal(offset=offset, dim1=-2, dim2=-1)
    score = stripe.mean(dim=(0, -1))
    return score
    
    
@t.no_grad()
def head_scores(
    model: HookedTransformer | TransformerBridge,
    tokens: Int[Tensor, "batch positions"],
    offset: int,
    ablate: tuple[int, int] | None = None,
) -> Float[Tensor, "n_layers n_heads"]:
    
    """Run the model, return an (n_layers, n_heads) grid of stripe scores.
       offset=-1 → previous-token score; offset=-2 is last 2 scores ...
       induction score is the last occurence of the same token
       ablate=(layer, head) zeroes that head first (optional)."""
    
    scores = t.zeros((model.cfg.n_layers, model.cfg.n_heads), device=model.cfg.device)

    def score_hook(pattern, hook: HookPoint):
        scores[hook.layer()] = stripe_score(pattern, offset)

    # 1. build the hook list
    fwd_hooks = [(lambda name: name.endswith("pattern"), score_hook)]
    if ablate is not None:
        layer, head = ablate
        fwd_hooks.append((utils.get_act_name("z", layer), zero_ablation_hook(head)))

    # 2. run once, with all hooks
    model.run_with_hooks(tokens, return_type=None, fwd_hooks=fwd_hooks)

    # 3. return the filled grid
    return scores

# ── 3. Causal (activations) ────────────────────────────────────────────────
def zero_ablation_hook(head: int):
    """Return a hook function that zeroes one head's z (its output before W_O)."""
    def hook_fn(z: Float[Tensor, "batch pos head_index d_head"], hook) -> Float[Tensor, "batch pos head_index d_head"]:
        z[:, :, head, :] = 0
        return z
    return hook_fn

@t.no_grad()
def loss_with_ablation(model, tokens, seq_len, ablate=None):
    """Mean loss on the repeated half (positions where induction can help),
       optionally with one head zero-ablated."""
    fwd_hooks = []
    if ablate is not None:
        layer, head = ablate
        fwd_hooks.append((utils.get_act_name("z", layer), zero_ablation_hook(head)))

    logits = model.run_with_hooks(tokens, return_type="logits", fwd_hooks=fwd_hooks)
    lp = correct_log_probs(logits, tokens)        # (batch, seq-1)
    return -lp[:, seq_len:].mean().item()

@t.no_grad()
def direct_logit_attribution(
        model: HookedTransformer | TransformerBridge,
        tokens: Int[Tensor, "batch position"],
        centered: bool=True
        ) -> tuple[Float[Tensor, "batch pos"], Float[Tensor, "batch pos"], Float[Tensor, "batch pos n_layers n_heads"]]:
    """Each component's direct push on the correct next token.
       Returns embed (b, p), pos (b, p), heads (b, p, n_layers, n_heads)."""
    _, cache = model.run_with_cache(tokens)
    next_tokens = tokens[:, 1:].to(model.W.device)

    W_U = model.W_U
    if centered:
        W_U = model.W_U - model.W_U.mean(dim=1, keepdim=True)
    u = W_U.T[next_tokens]

    def get_dla(activation):
        return einops.einsum(activation, u, "batch pos ... d_model, batch pos d_model -> batch pos ...")

    embed_contrib = get_dla(cache["embed"][:, :-1])
    pos_contrib = get_dla(cache["pos_embed"][:, :-1])

    head_contrb = []
    for layer in range(model.cfg.n_layers):
        z = cache["z", layer][:, :-1]
        head_out = einops.einsum(z, model.W_O[layer], "b p h dh, h dh d -> b p h d")
        head_contrb.append(get_dla(head_out))

    return embed_contrib, pos_contrib, t.stack(head_contrb, dim=-2)
        

# –– 4. Mechanism (weights only) ––––––––––––––––––––––––––––––––––––––––––
@t.no_grad()
def positional_qk_pattern(
        model: HookedTransformer | TransformerBridge,
        layer: int, 
        head: int, 
        n_pos: int = 50,
) -> Float[Tensor, "n_pos n_pos"]:
        """Softmaxed, causally masked W_pos · W_Q · W_Kᵀ · W_posᵀ for one head.
       Shape (n_pos, n_pos): row = query position, column = key position."""
        W_pos = model.W_pos[:n_pos]
        W_Q = model.W_Q[layer, head]
        W_K = model.W_K[layer, head]
        scores = einops.einsum(W_pos, W_Q, W_K, W_pos, "q_pos, m1, m1 h, m2 h, k_pos m2 -> q_pos k_pos")
        scores = scores / model.cfg.d_head**0.5
        mask = t.triu(t.ones_like(scores, dtype=t.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        pattern = scores.softmax(dim=-1)
        return pattern

@t.no_grad()
def ov_copying_topk(
    model: HookedTransformer | TransformerBridge,
    layer: int, 
    head: int, 
    ks: tuple[int, ...] = (1, 5, 10),
    n_samples: int = 1000,
    seed: int = 0,
) -> dict[int, float]:
        """Fraction of sampled tokens whose own token is in the top-k of the head's full OV circuit.
       Returns {k: fraction}, e.g. {1: 0.78, 5: 0.87, 10: 0.89}."""
        gen = t.Generator().manual_seed(seed)
        idx = t.randint(0, model.cfg.d_vocab, (n_samples,), dtype=t.int64, generator=gen)
        idx = idx.to(model.cfg.device)
        we_sample = model.W_E[idx]
        M_sample = einops.einsum(we_sample, model.W_V[layer,head], model.W_O[layer,head], model.W_U, "vocab_in model_in, model_in d_head, d_head model_out, model_out vocab_out -> vocab_in vocab_out")
        scores = {}
        for k in ks:
             in_topk = (M_sample.topk(k, dim=-1).indices == idx.unsqueeze(-1).any(dim=-1))
             scores[k] = in_topk.float().mean().item()
        return scores
