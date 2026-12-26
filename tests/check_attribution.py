"""Numerical self-checks for attribution.py.

    .venv/Scripts/python.exe tests/check_attribution.py

1. The hand-written forward pass gives the same logits as Hugging Face's GPT-2.
2. The frozen model (attention patterns and layer-norm scales fixed, MLP
   outputs treated as inputs) reproduces the real activations.
3. The backward sweep equals autograd on that independently written frozen model.
4. Every target's value is exactly the sum of its incoming edges plus constants.
5. The graph has the structure it should (nothing flows backwards in layer or
   position), and tracing a capped number of features agrees with the full graph.
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import attribution  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MODEL = "openai-community/gpt2"
PROMPTS = [
    "Michael Jordan plays the sport of",
    "The Eiffel Tower is located in the city of",
    "When Mary and John went to the store, John gave a drink to",
]

print("Running on", attribution.DEVICE)
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True).to(attribution.DEVICE).eval()
torch.set_default_device(attribution.DEVICE)     # only now: transformers will not load a model with this set
tracer = attribution.Tracer(model)
tracer.load()
failures = []


def check(name, value, limit):
    ok = value <= limit
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {value:.3g} (limit {limit:g})")
    if not ok:
        failures.append(name)


def frozen(run, E, M):
    """The local replacement model: linear in the token embeddings E and the MLP outputs M."""
    T, d, H = E.shape[0], tracer.d, tracer.heads
    x = E + tracer.wpe[:T]
    tins = []
    for l, b in enumerate(tracer.blocks):
        a = (x - x.mean(-1, keepdim=True)) / run.s1[l] * b.ln1_w + b.ln1_b
        v = (a @ b.W_qkv + b.b_qkv)[:, 2 * d:].view(T, H, d // H).transpose(0, 1)
        mid = x + (run.pattern[l] @ v).transpose(0, 1).reshape(T, d) @ b.W_o + b.b_o
        tins.append((mid - mid.mean(-1, keepdim=True)) / run.s2[l])
        x = mid + M[l]
    final = (x - x.mean(-1, keepdim=True)) / run.sf * tracer.lnf_w + tracer.lnf_b
    return tins, final


for prompt in PROMPTS:
    print(f"\n{prompt!r}")
    ids = torch.tensor([tok.bos_token_id] + tok(prompt)["input_ids"])
    T, L = len(ids), tracer.n_layers
    run = tracer.forward(ids)

    with torch.no_grad():
        ref = model(ids[None]).logits[0, -1]
    check("1. forward pass vs Hugging Face, max logit difference", float((run.logits - ref).abs().max()), 2e-3)

    with torch.no_grad():
        tins, final = frozen(run, tracer.wte[ids], run.mlp_out)
    check("2. frozen model vs real MLP inputs", max(float((a - b).abs().max()) for a, b in zip(tins, run.tin)), 1e-3)
    check("2. frozen model vs real logits", float((final[-1] @ tracer.wte.T - ref).abs().max()), 2e-3)

    src = tracer.sources(run, ids)
    n = len(src.idx)
    gen = torch.Generator("cpu").manual_seed(0)      # the same features on every device
    pick = torch.randperm(n, generator=gen, device="cpu")[:48].sort().values
    layers, positions = src.layer[pick], src.pos[pick]
    enc = torch.stack([tracer.transcoders[l].W_enc[:, f] for l, f in zip(layers.tolist(), src.idx[pick].tolist())])
    logit_ids = run.logits.topk(3).indices
    logit_vecs = tracer.wte[logit_ids] - tracer.wte.mean(0)
    layers = torch.cat([layers, torch.full((3,), L)])
    positions = torch.cat([positions, torch.full((3,), T - 1)])
    vectors = torch.cat([enc, logit_vecs])
    with torch.no_grad():
        rows = tracer._rows(src, run, layers, positions, vectors)

    E = tracer.wte[ids].clone().requires_grad_()
    M = [m.clone().requires_grad_() for m in run.mlp_out]
    tins, final = frozen(run, E, M)
    with torch.no_grad():
        tins0, final0 = frozen(run, torch.zeros_like(E), [torch.zeros_like(m) for m in M])
    worst_row = worst_lin = worst_sum = 0.0
    for i, (l, p, vec) in enumerate(zip(layers.tolist(), positions.tolist(), vectors)):
        value = (final[p] if l == L else tins[l][p]) @ vec
        constant = (final0[p] if l == L else tins0[l][p]) @ vec
        gE, *gM = torch.autograd.grad(value, [E] + M, retain_graph=True, allow_unused=True)
        gM = [torch.zeros_like(E) if g is None else g for g in gM]
        expected = torch.cat([
            (torch.stack(gM)[src.layer, src.pos] * src.dec).sum(-1),
            torch.cat([(gM[k] * src.err[k]).sum(-1) for k in range(L)]),
            (gE * src.tok).sum(-1),
        ])
        scale = max(float(expected.abs().max()), 1e-6)
        worst_row = max(worst_row, float((rows[i] - expected).abs().max()) / scale)
        # Linearity: the value is the constant part plus each input times its gradient.
        linear = float((gE * E.detach()).sum() + sum((g * m.detach()).sum() for g, m in zip(gM, M)))
        worst_lin = max(worst_lin, abs(float((value - constant).detach()) - linear) / max(abs(float(value.detach())), 1.0))
        # Features + error rebuild each MLP output, apart from the decoder bias and position 0.
        hidden = sum(float((gM[k][1:] @ tracer.transcoders[k].b_dec).sum() + gM[k][0] @ run.mlp_out[k][0]) for k in range(L))
        worst_sum = max(worst_sum, abs(float(rows[i].sum()) + hidden - linear) / max(abs(linear), 1.0))
    check(f"3. backward sweep vs autograd on {len(layers)} targets, relative", worst_row, 2e-3)
    check("4. value = constant + sum of (gradient x input), relative", worst_lin, 2e-3)
    check("4. edges + decoder bias + start-token terms = that sum, relative", worst_sum, 2e-3)

    t0 = time.time()
    full = tracer.trace(ids)
    seconds = time.time() - t0
    N, nf, K = full.adjacency.shape[0], full.n_features, full.n_logits
    replacement, completeness = attribution.graph_scores(full)
    print(f"  {T} tokens, {n} active features, {nf} traced, {K} logits, {seconds:.1f} s; "
          f"replacement {replacement:.3f}, completeness {completeness:.3f}")
    A = full.adjacency
    check("5. error and token nodes have no inputs", float(A[nf:N - K].abs().max()), 0)
    later_layer = full.feat_layer[:, None] <= full.feat_layer[None, :]         # [target, source]
    check("5. no feature feeds a feature in the same or an earlier layer", float(A[:nf, :nf][later_layer].abs().max()), 0)
    later_pos = full.feat_pos[:, None] < full.feat_pos[None, :]
    check("5. no feature feeds a feature at an earlier position", float(A[:nf, :nf][later_pos].abs().max()), 0)
    check("5. scores are fractions", max(abs(replacement - 0.5), abs(completeness - 0.5)), 0.5)

    index, edge_mask, influence = attribution.prune(full)
    kinds = (index < nf).sum(), ((index >= nf) & (index < N - K - T)).sum(), int(edge_mask.sum())
    print(f"  pruned at the defaults: {int(kinds[0])} features, {int(kinds[1])} error nodes, {kinds[2]} edges")
    check("5. pruning keeps every token and logit", float(T + K - (index >= N - K - T).sum()), 0)

    cap = 1500
    t0 = time.time()
    small = tracer.trace(ids, max_features=cap)
    key = {(int(a), int(b), int(c)): i for i, (a, b, c) in enumerate(zip(full.feat_layer, full.feat_pos, full.feat_idx))}
    where = torch.tensor([key[(int(a), int(b), int(c))] for a, b, c in zip(small.feat_layer, small.feat_pos, small.feat_idx)])
    cols = torch.cat([where, torch.arange(nf, N)])
    same = (A[cols][:, cols] - small.adjacency).abs().max() / A.abs().max()
    check(f"5. tracing only {cap} features gives the same edges, relative", float(same), 1e-4)
    top = influence[:nf].topk(cap).indices
    overlap = len(set(top.tolist()) & set(where.tolist())) / cap
    print(f"  capped trace: {time.time() - t0:.1f} s; {overlap:.0%} of its features are in the full graph's top {cap} by influence")
    check("5. the capped trace picks influential features (1 - overlap)", 1 - overlap, 0.25)

print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED: {failures}"))
sys.exit(1 if failures else 0)
