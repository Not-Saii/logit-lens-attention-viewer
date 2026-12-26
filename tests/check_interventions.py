"""How far can the graph be trusted about the real GPT-2? Remove features and see.

Run:  .venv/Scripts/python.exe tests/check_interventions.py     (about a minute)

The graph describes a stand-in model with attention and layer norms held fixed.
Here single features are taken out of the real model, with everything free to
react, and the change in the answer's logit (minus the average logit) is compared
with the graph. This reports measurements; it has no pass or fail.
"""

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")
import attribution  # noqa: E402

NAME = "openai-community/gpt2"
TOP, RANDOM = 40, 120       # features removed per prompt: the most influential, and others at random
PROMPTS = [
    "Michael Jordan plays the sport of",
    "The Eiffel Tower is located in the city of",
    "When Mary and John went to the store, John gave a drink to",
    "The capital of France is",
    "She opened the door and saw that the room was",
    "The opposite of hot is",
    "In 1969, Neil Armstrong became the first man to walk on the",
    "def add(a, b):\n    return a",
]


def rank_corr(a, b):
    ranks = [x.argsort().argsort().float() for x in (a, b)]
    return float(torch.corrcoef(torch.stack(ranks))[0, 1])


@torch.no_grad()
def without(model, ids, layers, positions, vectors, together=False):
    """Next-token logits with vectors taken out of MLP outputs: one per row, or all at once."""
    rows = torch.zeros(len(layers), dtype=torch.long) if together else torch.arange(len(layers))
    hooks = []
    for l in layers.unique().tolist():
        m = layers == l

        def hook(_module, _args, out, m=m):
            return out.index_put((rows[m], positions[m]), -vectors[m], accumulate=True)
        hooks.append(model.transformer.h[l].mlp.register_forward_hook(hook))
    try:
        return model(input_ids=ids.expand(1 if together else len(layers), -1)).logits[:, -1]
    finally:
        for h in hooks:
            h.remove()


def main():
    tok = AutoTokenizer.from_pretrained(NAME, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(NAME, local_files_only=True).to(attribution.DEVICE).eval()
    torch.set_default_device(attribution.DEVICE)     # only now: transformers will not load a model with this set
    tracer = attribution.Tracer(model)
    generator = torch.Generator("cpu").manual_seed(0)
    rows = []
    for prompt in PROMPTS:
        ids = torch.tensor([tok.bos_token_id] + tok(prompt)["input_ids"])
        trace = tracer.trace(ids)
        n, answer = trace.n_features, int(trace.logit_ids[0])
        influence = attribution.prune(trace, focus=0)[2][:n]
        direct = trace.adjacency[len(trace.adjacency) - trace.n_logits, :n]
        order = influence.argsort(descending=True)
        others = order[TOP:][torch.randperm(n - TOP, generator=generator, device="cpu")[:RANDOM]]
        pick = torch.cat([order[:TOP], others])
        layers, positions, act = trace.feat_layer[pick], trace.feat_pos[pick], trace.feat_act[pick]
        vectors = torch.stack([tracer.transcoders[l].W_dec[f] * a for l, f, a in
                               zip(layers.tolist(), trace.feat_idx[pick].tolist(), act)])
        with torch.no_grad():
            base = model(input_ids=ids[None]).logits[0, -1]
        logits = without(model, ids, layers, positions, vectors)
        effect = (base[answer] - base.mean()) - (logits[:, answer] - logits.mean(-1))
        rows.append((influence[pick], direct[pick], act, layers, effect))

        p = [float(x.softmax(-1)[answer]) for x in (
            base, without(model, ids, layers[:10], positions[:10], vectors[:10], True)[0],
            without(model, ids, layers[TOP:TOP + 10], positions[TOP:TOP + 10], vectors[TOP:TOP + 10], True)[0])]
        print(f"{prompt[:44]!r:47} {tok.decode([answer])!r:14} {p[0]:6.1%}   without its top 10 features {p[1]:6.1%}   without 10 random ones {p[2]:6.1%}")

    top = torch.arange(TOP + RANDOM) < TOP
    mean = lambda f: sum(f(*r) for r in rows) / len(rows)  # noqa: E731
    print("\nRank correlation with the size of the real effect, average over prompts:")
    print(f"  influence:                          {mean(lambda i, d, a, l, e: rank_corr(i, e.abs())):.2f}")
    print(f"  influence, top {TOP} only:             {mean(lambda i, d, a, l, e: rank_corr(i[top], e[top].abs())):.2f}")
    print(f"  activation (baseline):              {mean(lambda i, d, a, l, e: rank_corr(a, e.abs())):.2f}")
    print(f"  activation, top {TOP} only (baseline): {mean(lambda i, d, a, l, e: rank_corr(a[top], e[top].abs())):.2f}")
    print(f"\nHow often the direct effect on the answer has the sign of the real effect (top {TOP}; a coin gives 50%):")
    for name, lo, hi in (("layers 0-3", 0, 3), ("layers 4-7", 4, 7), ("layers 8-11", 8, 11)):
        hits = torch.cat([((d > 0) == (e > 0))[top & (l >= lo) & (l <= hi)] for _, d, _, l, e in rows])
        print(f"  {name:12} {float(hits.float().mean()):4.0%} of {len(hits)}")


if __name__ == "__main__":
    main()
