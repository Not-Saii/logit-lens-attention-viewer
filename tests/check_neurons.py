"""Checks neurons.py. The first part needs no download and takes seconds.

    .venv/Scripts/python.exe tests/check_neurons.py          tiny random model, against autograd
    .venv/Scripts/python.exe tests/check_neurons.py real     also Qwen3-4B, including removing neurons

The autograd side runs Hugging Face's own Qwen3 code with the frozen parts
detached, so it shares no arithmetic with neurons.py.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3 as hf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")
import neurons  # noqa: E402

failures = []


def check(name, value, limit):
    ok = value <= limit
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {value:.3g} (limit {limit:g})")
    if not ok:
        failures.append(name)


def tiny():
    print("Tiny random Qwen3 in float64")
    neurons.CHUNK = 2 * 9 * 48      # two targets at a time, so that splitting them is checked too
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=4,
                                         num_key_value_heads=2, head_dim=8, attn_implementation="eager")).double().eval()
    tracer, ids = neurons.Tracer(model, torch.float64), torch.randint(0, 50, (9,))
    run = tracer.forward(ids)
    check("forward pass vs Hugging Face", float((run.logits - model(ids[None]).logits[0, -1].detach()).abs().max()), 1e-5)

    acts = []

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon).detach() * self.weight

    def mlp(self, x):                   # cut here, so that later layers see each neuron as a source of its own
        acts.append(F.silu(self.gate_proj(x)) * self.up_proj(x))
        self.leaf = acts[-1].detach().requires_grad_()
        return self.down_proj(self.leaf)

    real_attention = hf.eager_attention_forward

    def attention(module, q, k, v, mask, **kw):
        weights = real_attention(module, q, k, v, mask, **kw)[1].detach()
        return (weights @ hf.repeat_kv(v, module.num_key_value_groups)).transpose(1, 2).contiguous(), weights

    originals = hf.Qwen3RMSNorm.forward, hf.Qwen3MLP.forward
    hf.Qwen3RMSNorm.forward, hf.Qwen3MLP.forward, hf.eager_attention_forward = norm, mlp, attention
    try:
        targets = [(4, 8, 7), (3, 8, 5), (3, 2, 40), (1, 6, 11), (0, 4, 3)]
        mine = torch.zeros(len(targets), 4, 9, 48, dtype=torch.float64)
        by_token = tracer.sweep(run, targets, lambda k, lo, e: mine[lo:lo + len(e), k].copy_(e))
        worst = 0.0
        for i, (l, p, n) in enumerate(targets):
            acts.clear()
            emb = model.model.embed_tokens(ids)[None].detach().requires_grad_()
            logits = model(inputs_embeds=emb).logits[0, -1]
            value = logits[n] - logits.mean() if l == 4 else acts[l][0, p, n]
            leaves = [b.mlp.leaf for b in model.model.layers]
            gE, *gA = torch.autograd.grad(value, [emb, *leaves], allow_unused=True)
            want = torch.stack([torch.zeros(9, 48).double() if g is None else (g * a)[0] for g, a in zip(gA, leaves)])
            worst = max(worst, float((mine[i] - want).detach().abs().max()), float((by_token[i] - (gE * emb)[0].sum(-1)).detach().abs().max()))
        check(f"direct effects vs autograd on {len(targets)} targets", worst, 1e-6)
    finally:
        hf.Qwen3RMSNorm.forward, hf.Qwen3MLP.forward = originals
        hf.eager_attention_forward = real_attention
    t = tracer.trace(ids, 7, max_nodes=30)
    check("trace: the parts add up to the score", abs(t["sum"] - t["score"]), 1e-6)
    check("trace: links only point to later layers", float(any(
        t["neurons"][s - 1]["layer"] >= (4 if d == 0 else t["neurons"][d - 1]["layer"]) for s, d, _ in t["edges"] if s <= 30)), 0)


def ranks(x):
    return x.argsort().argsort().float()


def agree(name, guess, truth, limit):
    rho = torch.corrcoef(torch.stack([ranks(guess.abs()), ranks(truth.abs())]))[0, 1]
    print(f"  {name}: rank correlation with the real change {rho:.2f}")
    check(f"{name}: share with the wrong direction", float(((guess > 0) != (truth > 0)).float().mean()), limit)


@torch.no_grad()
def real(name="Qwen/Qwen3-4B"):
    """Remove neurons from the real model, nothing held fixed, and compare with the trace.

    Traces run in bfloat16 as in the viewer. Removals run in float32, because a
    logit near 40 only has steps of 0.25 in bfloat16. That needs about 18 GB.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    tracer = neurons.Tracer(model)
    chat = tok.apply_chat_template([{"role": "user", "content": "What is 17 + 25? Just the number."}],
                                   add_generation_prompt=True, enable_thinking=False, tokenize=False)
    jobs = []
    for prompt in ("The capital of France is", "Michael Jordan plays the sport of", chat):
        ids = tok(prompt, return_tensors="pt")["input_ids"][0].to(device)
        token = int(model(ids[None]).logits[0, -1].argmax())
        jobs.append((prompt, ids, token, tracer.trace(ids, token)))
    model.float()

    def without(ids, token, remove, nodes):
        """One removed neuron per row: (the token's score, the activations of `nodes`)."""
        hooks, seen = [], {}
        for k, block in enumerate(model.model.layers):
            def hook(_module, args, k=k):
                a = args[0].clone()
                for row, r in enumerate(remove):
                    if r and r[0] == k:
                        a[row, r[1], r[2]] = 0
                for i, (l, p, n) in enumerate(nodes):
                    if l == k:
                        seen[i] = a[:, p, n]
                return (a,)
            hooks.append(block.mlp.down_proj.register_forward_pre_hook(hook))
        logits = model(ids.expand(len(remove), -1), logits_to_keep=1).logits[:, -1]
        for h in hooks:
            h.remove()
        return logits[:, token] - logits.mean(-1), torch.stack([seen[i] for i in range(len(nodes))], 1)

    for prompt, ids, token, t in jobs:
        print(f"\n{prompt[-60:]!r} -> {tok.decode([token])!r}")
        print(f"  the drawn neurons hold {t['drawn_total']:.1%} of the estimated effect of all neurons")
        check("the direct effects add up to the score, relative", abs(t["sum"] - t["score"]) / abs(t["score"]), 1e-2)
        nodes = [(n["layer"], n["pos"], n["neuron"]) for n in t["neurons"]]
        gen = torch.Generator().manual_seed(0)
        other = [tuple(int(torch.randint(lo, hi, (1,), generator=gen)) for lo, hi in ((0, 36), (1, len(ids)), (0, 9728))) for _ in range(60)]
        remove, scores, acts = [None, *nodes, *other], [], []
        for i in range(0, len(remove), 30):
            s, a = without(ids, token, remove[i:i + 30], nodes)
            scores.append(s)
            acts.append(a)
        scores, acts = torch.cat(scores).cpu(), torch.cat(acts).cpu()
        drop = scores[0] - scores[1:]
        n = len(nodes)
        print(f"  removing one neuron moves the score by {drop[:n].abs().mean():.3f} on average for the drawn ones, {drop[n:].abs().mean():.4f} for random ones")
        agree("neurons", torch.tensor([x["total"] for x in t["neurons"]]), drop[:n], 0.15)
        links = [(s, d, w) for s, d, w in t["edges"] if s <= n and d > 0][:150]
        change = torch.stack([(acts[0, d - 1] - acts[s, d - 1]) / acts[0, d - 1].abs() for s, d, _ in links])
        agree("links", torch.tensor([w for _, _, w in links]), change, 0.25)


tiny()
if "real" in sys.argv[1:]:
    real()
print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED: {failures}"))
sys.exit(1 if failures else 0)
