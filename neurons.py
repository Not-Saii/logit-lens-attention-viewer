"""Which neurons made Qwen3 pick a token, and how they feed each other.

No transcoders here: the units are the model's own MLP neurons. A Qwen3 neuron's
activation is silu(W_gate x) * (W_up x). Two different questions are answered:

Which neurons mattered?  Activation times gradient, through the whole real model
    with nothing held fixed. It estimates how much the token's score would drop
    without the neuron. tests/check_neurons.py removes neurons to see how well.
How are they linked?     Direct effects: what one neuron writes, carried to the
    next one by the residual stream and attention without passing through others
    in between. Attention patterns and norm scales are held at the values they
    had, and each neuron is replaced by its slope, so links are approximate.

For the token's own score the direct effects are complete: Qwen3 has no bias
terms, so those of all neurons and input tokens add up to it exactly.

The first position is left out of the picture. Qwen3 parks huge, nearly constant
activations there whatever the text says.

A score is the token's logit minus the average logit.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

MAX_NODES = 120     # neurons kept per trace
MAX_TOKENS = 24     # input tokens kept per trace
MAX_EDGES = 700
CHUNK = 2 ** 28     # effects worked out at a time, [targets, positions, neurons]: half a GB


@dataclass
class Run:
    """The frozen parts of one forward pass over T tokens."""
    emb: torch.Tensor       # [T, d]
    att_in: list            # per layer [T, d]: the normalised attention input, from which its pattern is recomputed
    s1: list                # per layer [T, d]: what the norm before attention multiplies by
    s2: list                # per layer [T, d]: the same before the MLP
    mlp_in: list            # per layer [T, d]: the normalised MLP input
    sf: torch.Tensor        # [d]: the final norm at the last position
    logits: torch.Tensor    # [vocab] at the last position


class Tracer:
    def __init__(self, model, dtype=torch.float32):
        if model.config.model_type != "qwen3":
            raise ValueError("Neuron tracing is written for Qwen3 models.")
        self.model, self.dtype = model, dtype
        self.layers = model.model.layers
        self.heads, self.hd = model.config.num_attention_heads, self.layers[0].self_attn.head_dim
        self.rep = self.heads // model.config.num_key_value_heads
        self.eps = model.config.rms_norm_eps
        self.unembed = model.lm_head.weight.detach()            # [vocab, d]
        self.unembed_mean = self.unembed.to(dtype).mean(0)

    def _w(self, module):
        """A weight in the tracing precision. Converted when needed: the whole model would not fit twice."""
        return module.weight.detach().to(self.dtype)

    def _scale(self, x, norm):
        return torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self._w(norm)

    @torch.no_grad()
    def forward(self, ids):
        """Qwen3's forward pass, written out so that everything frozen can be kept."""
        T, H, hd = len(ids), self.heads, self.hd
        x = self.model.model.embed_tokens.weight.detach()[ids].to(self.dtype)
        run = Run(x, [], [], [], [], None, None)
        for block in self.layers:
            att = block.self_attn
            s1 = self._scale(x, block.input_layernorm)
            h = x * s1
            v = F.linear(h, self._w(att.v_proj)).view(T, -1, hd).transpose(0, 1).repeat_interleave(self.rep, 0)
            x = x + F.linear((self._pattern(att, h) @ v).transpose(0, 1).reshape(T, H * hd), self._w(att.o_proj))
            s2 = self._scale(x, block.post_attention_layernorm)
            m = x * s2
            x = x + F.linear(self._mlp(block, m), self._w(block.mlp.down_proj))
            run.att_in.append(h)
            run.s1.append(s1)
            run.s2.append(s2)
            run.mlp_in.append(m)
        run.sf = self._scale(x[-1:], self.model.model.norm)[0]
        run.logits = self.unembed.to(self.dtype) @ (x[-1] * run.sf)
        return run

    def _pattern(self, att, h):
        """An attention layer's pattern, [heads, T, T]. Keeping all layers' would take 19 GB at 2,048 tokens."""
        T = len(h)
        cos, sin = self.model.model.rotary_emb(h[None], torch.arange(T, device=h.device)[None])

        def rotated(proj, norm):
            t = F.linear(h, self._w(proj)).view(T, -1, self.hd).transpose(0, 1)
            t = t * self._scale(t, norm)
            a, b = t.chunk(2, -1)
            return t * cos + torch.cat([-b, a], -1) * sin
        q, k = rotated(att.q_proj, att.q_norm), rotated(att.k_proj, att.k_norm).repeat_interleave(self.rep, 0)
        scores = q @ k.transpose(-1, -2) * self.hd ** -0.5
        return scores.masked_fill_(torch.ones(T, T, dtype=torch.bool, device=h.device).triu(1), -torch.inf).softmax(-1)

    def _mlp(self, block, m):
        """The neurons' activations, [T, neurons]."""
        return F.silu(F.linear(m, self._w(block.mlp.gate_proj))) * F.linear(m, self._w(block.mlp.up_proj))

    def _slope(self, mlp, n, m):
        """How neuron n's activation changes with its input, at input m."""
        w_gate, w_up = (p.weight[n].detach().to(self.dtype) for p in (mlp.gate_proj, mlp.up_proj))
        gate = w_gate @ m
        s = gate.sigmoid()
        return F.silu(gate) * w_up + (s + gate * s * (1 - s)) * (w_up @ m) * w_gate

    @torch.no_grad()
    def sweep(self, run, targets, visit):
        """Direct effect of every neuron and input token on each target.

        A target is (layer, position, neuron), or (n_layers, last position, token
        id) for a token's score. They must be sorted, highest layer first. All go
        down through the layers together, so that each layer's pattern and
        activations are worked out once. Calls visit(layer, first, effects) from
        the top layer down, with effects [targets, positions, neurons] for a few
        targets at a time, the first being number `first`. Returns the input
        tokens' effects [targets, positions].

        The large products run in the model's own precision, the sums in this one's.
        """
        L, layers = len(self.layers), [layer for layer, _, _ in targets]
        T = max(p for _, p, _ in targets) + 1           # nothing later can matter
        few = max(1, CHUNK // (T * self.model.config.intermediate_size))
        g = torch.zeros(len(targets), T, run.emb.shape[1], dtype=self.dtype, device=run.emb.device)
        for b, (layer, pos, token) in enumerate(targets):
            if layer == L:
                g[b, pos] = (self.unembed[token].to(self.dtype) - self.unembed_mean) * run.sf
        for k in range(L - 1, -1, -1):
            block, m = self.layers[k], run.mlp_in[k][:T]
            down = block.mlp.down_proj.weight.detach()
            above = sum(layer > k for layer in layers)
            if above:
                acts = self._mlp(block, m).to(down.dtype)
                for lo in range(0, above, few):
                    visit(k, lo, (g[lo:min(lo + few, above)].to(down.dtype) @ down).mul_(acts))
            reached = sum(layer >= k for layer in layers)
            for b in range(above, reached):
                _, p, n = targets[b]
                g[b, p] += self._slope(block.mlp, n, m[p]) * run.s2[k][p]
            if reached:
                self._through_attention(g[:reached], k, run, few)
        return torch.stack([(x * run.emb[:T]).sum(-1) for x in g])

    def _through_attention(self, g, k, run, few):
        """Add to g, in place, what reaches it through layer k's attention."""
        T, att, kv = g.shape[1], self.layers[k].self_attn, self.heads // self.rep
        out, value = att.o_proj.weight.detach(), att.v_proj.weight.detach()
        back = self._pattern(att, run.att_in[k][:T]).transpose(-1, -2).to(out.dtype).view(kv, self.rep, T, T)
        for x in g.split(few):
            z = (x.to(out.dtype) @ out).view(len(x), T, kv, self.rep, self.hd).permute(0, 2, 3, 1, 4)
            z = (back @ z).sum(2, dtype=self.dtype).transpose(1, 2).reshape(len(x), T, -1)
            x += (z.to(out.dtype) @ value) * run.s1[k][:T]

    def totals(self, ids, token):
        """Activation times gradient in the real model: (neurons and their activations,
        both per layer [T, neurons], input tokens [T], probability)."""
        acts = []

        def keep(_module, args):
            args[0].retain_grad()
            acts.append(args[0])
        hooks = [b.mlp.down_proj.register_forward_pre_hook(keep) for b in self.layers]
        try:
            with torch.enable_grad():
                emb = self.model.model.embed_tokens.weight[ids][None].detach().requires_grad_()
                logits = self.model(inputs_embeds=emb, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                grads = torch.autograd.grad(logits[token] - logits.mean(), [emb, *acts])
        finally:
            for h in hooks:
                h.remove()
        with torch.no_grad():
            return [(a.detach() * g)[0] for a, g in zip(acts, grads[1:])], [a.detach()[0] for a in acts], (emb * grads[0])[0].float().sum(-1), float(logits.softmax(-1)[token])

    @torch.no_grad()
    def trace(self, ids, token, max_nodes=MAX_NODES, progress=None):
        """The neurons with the largest estimated effect on `token` following `ids`, and their links.

        Links are shares: a direct effect divided by the summed size of all
        direct effects on the target. Returns plain values, ready for JSON.
        """
        progress = progress or (lambda done, total: None)
        progress(0, 0)
        effects, acts, by_input, p = self.totals(ids, token)
        run = self.forward(ids)
        L, last, N = len(self.layers), len(ids) - 1, self.model.config.intermediate_size
        answer = (L, last, token)

        # 1. Rank every neuron at every position but the first.
        by_input[0], size, found = 0, 0.0, []
        for k, e in enumerate(effects):
            e[0] = 0
            size += float(e.abs().sum(dtype=torch.float32))
            top = e.flatten().abs().topk(min(max_nodes, e[1:].numel())).indices
            found.append((e.flatten()[top].float(), torch.full_like(top, k), top // N, top % N))
        total, layer, pos, neuron = (torch.cat(x) for x in zip(*found))
        keep = total.abs().topk(min(max_nodes, len(total))).indices.sort(descending=True).values    # high layers first, as sweep() needs
        total, layer, pos, neuron = (x[keep] for x in (total, layer, pos, neuron))
        acts = torch.stack([acts[k][q, i] for k, q, i in zip(layer.tolist(), pos.tolist(), neuron.tolist())]).to(self.dtype)
        del effects, found
        tokens = by_input.abs().topk(min(MAX_TOKENS, len(ids) - 1)).indices.sort().values

        # 2. Direct effects on the answer and on each kept neuron.
        targets = [answer, *zip(layer.tolist(), pos.tolist(), neuron.tolist())]
        n = len(targets)
        effect = torch.zeros(n, n - 1 + len(tokens), dtype=self.dtype, device=ids.device)
        everything = torch.zeros(n, dtype=self.dtype, device=ids.device)
        value = torch.zeros_like(everything)

        def collect(k, lo, effects):
            progress(L - 1 - k, L)
            hi, here = lo + len(effects), (layer == k).nonzero()[:, 0]
            everything[lo:hi] += torch.linalg.vector_norm(effects, 1, (1, 2), dtype=self.dtype)
            value[lo:hi] += effects.sum((1, 2), dtype=self.dtype)
            effect[lo:hi, here] = effects[:, pos[here], neuron[here]].to(self.dtype)
        by_token = self.sweep(run, targets, collect)
        everything += by_token.abs().sum(1)
        value += by_token.sum(1)
        effect[:, n - 1:] = by_token[:, tokens]
        share = effect / everything.clamp(min=1e-10)[:, None]

        # 3. Node 0 is the answer, then the neurons, then the input tokens.
        weight = torch.cat([total.abs().max()[None], total.abs()])
        strength = share.abs() * weight[:, None]
        best = strength.flatten().topk(min(MAX_EDGES, int((share != 0).sum()))).indices
        target, source = best // share.shape[1], best % share.shape[1]
        up, down = self.leanings(layer, neuron, acts)
        score = float(run.logits[token] - run.logits.mean())
        return {
            "score": score,
            "sum": float(value[0]),                     # equals the score, up to rounding
            "drawn": float(share[0].abs().sum()),       # share of the direct effects that the drawn nodes hold
            "drawn_total": float(total.abs().sum()) / size,
            "p": p,
            "neurons": [dict(layer=a, pos=b, neuron=c, act=d, total=e, direct=f, promotes=g, demotes=h) for a, b, c, d, e, f, g, h in zip(
                layer.tolist(), pos.tolist(), neuron.tolist(), acts.tolist(), total.tolist(), share[0, :n - 1].tolist(), up, down)],
            "tokens": [dict(pos=a, total=b) for a, b in zip(tokens.tolist(), by_input[tokens].tolist())],
            "edges": [[s + 1, t, w] for s, t, w in zip(source.tolist(), target.tolist(), share[target, source].tolist())],
        }

    def leanings(self, layer, neuron, act, k=10):
        """Per neuron, the ids of the tokens its output pushes up and down most, given its sign here."""
        out = torch.stack([self.layers[l].mlp.down_proj.weight[:, n] for l, n in zip(layer.tolist(), neuron.tolist())])
        out = out.detach().to(self.dtype) * act.sign()[:, None] * self._w(self.model.model.norm)
        push = out @ self.unembed.to(self.dtype).T
        return push.topk(k).indices.tolist(), push.topk(k, largest=False).indices.tolist()
