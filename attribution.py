"""Attribution graphs for GPT-2 small, computed locally on the GPU or CPU.

An attribution graph explains a single forward pass. Each MLP layer is swapped
for a *transcoder*: a wide, sparse layer trained to imitate that MLP, whose
units ("features") are much easier to read than neurons. With this prompt's
attention patterns and layer-norm scales held fixed, everything that is left is
linear, so the direct effect of one node on another is an exact number: the
source's output vector, carried along the residual stream and through the frozen
attention heads, dotted with the target's input vector.

Nodes    prompt tokens; every transcoder feature that is active; one "error"
         node per (layer, position) holding whatever the transcoder failed to
         reconstruct; the most likely next tokens.
Edges    direct effects, from one backward sweep per batch of targets.
Pruning  keep the nodes and edges that carry most of the influence on the output.

Method: Ameisen et al., "Circuit Tracing: Revealing Computational Graphs in
Language Models" (2025). Transcoders: Dunefsky, Chlenski & Nanda, "Transcoders
Find Interpretable LLM Feature Circuits" (2024). The arithmetic follows the
reference implementation (the `circuit-tracer` package) and is checked against
it by tests/compare_circuit_tracer.py.
"""

import gzip
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

REPO = "jacobdunefsky/gpt2small-transcoders"
REVISION = "8f254a3a8cda641cb078137415b6b9503e10fc6b"
LAYER_FILE = "gpt2-small-dun-chl-mlp-tc{layer}/sae.safetensors"
LABELS = Path(__file__).parent / "data" / "labels.json.gz"
FIRES_ON = Path(__file__).parent / "data" / "fires_on.safetensors"
# Weights are loaded here. New tensors follow PyTorch's default device, which callers
# must set to the same one; it is per thread, so the server does so for every request.
DEVICE = os.environ.get("LENS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
N_LAYERS = 12
N_FEATURES = 24576

MAX_FEATURES = 8000     # feature nodes traced per prompt; the most influential ones win
MAX_LOGITS = 10         # output tokens explained ...
LOGIT_PROB = 0.95       # ... or fewer, once they cover this much probability
NODE_THRESHOLD = 0.8    # default pruning, as in the paper: share of influence kept, for nodes
EDGE_THRESHOLD = 0.98   # and for edges


def unsupported_reason(model):
    """Why this model cannot be traced, or None if it can."""
    # By name, not by shape: a fine-tuned GPT-2 has the same shape, but the
    # transcoders and descriptions were not made for it.
    if getattr(model.config, "_name_or_path", "") not in ("openai-community/gpt2", "gpt2"):
        return "Attribution graphs need transcoders trained for the model, and this viewer only has them for GPT-2 small."
    return None


@dataclass
class Transcoder:
    W_enc: torch.Tensor     # [d_model, n_features]
    b_enc: torch.Tensor     # [n_features]
    W_dec: torch.Tensor     # [n_features, d_model]
    b_dec: torch.Tensor     # [d_model]


def transcoder_files():
    """Paths of the 12 transcoder files in the Hugging Face cache, or None if any is missing."""
    from huggingface_hub import try_to_load_from_cache

    paths = [try_to_load_from_cache(REPO, LAYER_FILE.format(layer=layer), revision=REVISION) for layer in range(N_LAYERS)]
    return paths if all(isinstance(p, str) for p in paths) else None


def load_transcoders():
    from safetensors.torch import load_file

    paths = transcoder_files()
    if paths is None:
        raise FileNotFoundError("The transcoders have not been downloaded. Run prepare.py first.")
    out = []
    for path in paths:
        t = load_file(path, device=DEVICE)
        tc = Transcoder(t["W_enc"].float(), t["b_enc"].float(), t["W_dec"].float(), t["b_dec"].float())
        if tc.W_enc.shape != (768, N_FEATURES) or tc.W_dec.shape != (N_FEATURES, 768):
            raise ValueError(f"Unexpected transcoder shapes in {path}")
        out.append(tc)
    return out


def load_labels():
    """[layer][feature] -> description or None; an empty list if prepare.py has not fetched them."""
    if not LABELS.exists():
        return []
    with gzip.open(LABELS, "rt", encoding="utf-8") as f:
        return json.load(f)


def load_fires_on():
    """(tokens, activations), both [layer, feature, rank]: the single tokens that fire
    each feature most. None if prepare.py has not worked them out."""
    from safetensors.torch import load_file

    if not FIRES_ON.exists():
        return None
    t = load_file(FIRES_ON)
    return t["tokens"], t["acts"]


class _Block:
    """The weights of one GPT-2 block, in the form the trace needs."""

    def __init__(self, blk, d):
        self.ln1_w, self.ln1_b, self.eps1 = blk.ln_1.weight.detach(), blk.ln_1.bias.detach(), blk.ln_1.eps
        self.ln2_w, self.ln2_b, self.eps2 = blk.ln_2.weight.detach(), blk.ln_2.bias.detach(), blk.ln_2.eps
        # Hugging Face's Conv1D computes x @ weight + bias, with weight of shape [in, out].
        self.W_qkv, self.b_qkv = blk.attn.c_attn.weight.detach(), blk.attn.c_attn.bias.detach()
        self.W_o, self.b_o = blk.attn.c_proj.weight.detach(), blk.attn.c_proj.bias.detach()
        self.W_v_T = self.W_qkv[:, 2 * d:].T.contiguous()
        self.W_o_T = self.W_o.T.contiguous()
        self.mlp = blk.mlp


@dataclass
class _Run:
    """What one forward pass leaves behind: the frozen parts of the model on this prompt."""
    pattern: list           # per layer [heads, T, T] attention patterns
    s1: list                # per layer [T, 1] scale of the layer norm before attention
    s2: list                # per layer [T, 1] scale of the layer norm before the MLP
    sf: torch.Tensor        # [T, 1] scale of the final layer norm
    tin: list               # per layer [T, d] what the MLP (and so the transcoder) reads, before gain and bias
    mlp_out: list           # per layer [T, d] what the real MLP wrote
    logits: torch.Tensor    # [vocab] next-token logits at the last position


@dataclass
class Trace:
    """The full (unpruned) attribution graph of one prompt.

    Node order, as in circuit-tracer: traced features (sorted by layer, position,
    index), error nodes (layer * n_pos + position), tokens, logits.
    adjacency[target, source] is the direct effect of source on target.
    """
    ids: torch.Tensor
    n_pos: int
    n_layers: int
    feat_layer: torch.Tensor
    feat_pos: torch.Tensor
    feat_idx: torch.Tensor
    feat_act: torch.Tensor
    active: tuple           # (layer, pos, idx, act) of every active feature, traced or not
    logit_ids: torch.Tensor
    logit_probs: torch.Tensor
    adjacency: torch.Tensor
    total_input: torch.Tensor   # per target, the sum of |direct effect| over every source, traced or not
    seconds: float

    @property
    def n_features(self):
        return len(self.feat_idx)

    @property
    def n_logits(self):
        return len(self.logit_ids)


class Tracer:
    def __init__(self, model):
        reason = unsupported_reason(model)
        if reason:
            raise ValueError(reason)
        tr = model.transformer
        self.d = model.config.n_embd
        self.heads = model.config.n_head
        self.n_layers = model.config.n_layer
        self.wte = tr.wte.weight.detach()       # [vocab, d]; also the unembedding (tied)
        self.wpe = tr.wpe.weight.detach()
        self.blocks = [_Block(b, self.d) for b in tr.h]
        self.lnf_w, self.lnf_b, self.epsf = tr.ln_f.weight.detach(), tr.ln_f.bias.detach(), tr.ln_f.eps
        self.transcoders = None
        self._top_cache = {}

    def load(self):
        if self.transcoders is None:
            self.transcoders = load_transcoders()

    # ---- forward pass ---------------------------------------------------------------------

    @torch.no_grad()
    def forward(self, ids):
        """GPT-2's forward pass, written out so every frozen quantity can be kept."""
        T, d, H = len(ids), self.d, self.heads
        dh = d // H
        future = torch.ones(T, T, dtype=torch.bool).triu(1)
        run = _Run([], [], [], None, [], [], None)
        x = self.wte[ids] + self.wpe[:T]
        for b in self.blocks:
            xc = x - x.mean(-1, keepdim=True)
            s1 = (xc.pow(2).mean(-1, keepdim=True) + b.eps1).sqrt()
            q, k, v = ((xc / s1 * b.ln1_w + b.ln1_b) @ b.W_qkv + b.b_qkv).split(d, dim=-1)
            q, k, v = (t.view(T, H, dh).transpose(0, 1) for t in (q, k, v))        # [H, T, dh]
            pattern = (q @ k.transpose(-1, -2) / math.sqrt(dh)).masked_fill(future, -torch.inf).softmax(-1)
            mid = x + (pattern @ v).transpose(0, 1).reshape(T, d) @ b.W_o + b.b_o
            xc = mid - mid.mean(-1, keepdim=True)
            s2 = (xc.pow(2).mean(-1, keepdim=True) + b.eps2).sqrt()
            tin = xc / s2
            out = b.mlp(tin * b.ln2_w + b.ln2_b)
            x = mid + out
            run.pattern.append(pattern)
            run.s1.append(s1)
            run.s2.append(s2)
            run.tin.append(tin)
            run.mlp_out.append(out)
        xc = x - x.mean(-1, keepdim=True)
        run.sf = (xc.pow(2).mean(-1, keepdim=True) + self.epsf).sqrt()
        run.logits = (xc[-1] / run.sf[-1] * self.lnf_w + self.lnf_b) @ self.wte.T
        return run

    # ---- backward sweep -------------------------------------------------------------------

    def _through_attention(self, g, layer, run):
        """Carry a gradient on the residual stream back through one frozen attention layer."""
        b = self.blocks[layer]
        B, T, d = g.shape
        H = self.heads
        gz = (g @ b.W_o_T).view(B, T, H, d // H).transpose(1, 2)                   # [B, H, T, dh]
        gv = run.pattern[layer][:, :T, :T].transpose(-1, -2) @ gz                  # to the positions attended to
        ga = (gv.transpose(1, 2).reshape(B, T, d) @ b.W_v_T) * b.ln1_w
        return (ga - ga.mean(-1, keepdim=True)) / run.s1[layer][:T]

    def _rows(self, src, run, layers, positions, vectors):
        """Direct effect of every source node on a batch of targets: [batch, n_sources].

        A target is (layer, position, input vector). Features read the MLP input
        of their layer; logits are given layer == n_layers and read the output of
        the final layer norm. `g` is the gradient of the targets with respect to
        the residual stream, walked from the top layer down to the embeddings.
        """
        L = self.n_layers
        B = len(layers)
        T = int(positions.max()) + 1        # causal attention: nothing after the last target matters
        rows = torch.zeros(B, src.n)
        g = torch.zeros(B, T, self.d)
        batch = torch.arange(B)
        top = int(layers.max())
        if top == L:
            m = layers == L
            v = vectors[m] * self.lnf_w
            g[batch[m], positions[m]] = (v - v.mean(-1, keepdim=True)) / run.sf[positions[m]]
        for k in range(min(top, L - 1), -1, -1):
            if k < top:
                # Layer k's features and error wrote to the stream that g now describes.
                for q, lo, hi in src.groups[k]:
                    if q < T:
                        rows[:, lo:hi] = g[:, q] @ src.dec[lo:hi].T
                e0 = src.err_start + k * src.n_pos
                rows[:, e0:e0 + T] = (g * src.err[k][:T]).sum(-1)
            m = layers == k
            if m.any():
                v = vectors[m]
                g[batch[m], positions[m]] += (v - v.mean(-1, keepdim=True)) / run.s2[k][positions[m]]
            g = g + self._through_attention(g, k, run)
        rows[:, src.tok_start:src.tok_start + T] = (g * src.tok[:T]).sum(-1)
        return rows

    # ---- the trace ------------------------------------------------------------------------

    @torch.no_grad()
    def sources(self, run, ids):
        """The nodes that write to the residual stream: active features, errors and tokens.

        Position 0 holds the start-of-text token. Its features and error are left
        out, as in the reference: the model's state there is the same for every
        prompt and would only add clutter.
        """
        L, T = self.n_layers, len(ids)
        src = _Sources()
        layer_ix, pos_ix, feat_ix, act, dec, lo = [], [], [], [], [], 0
        for l, tc in enumerate(self.transcoders):
            a = torch.relu(run.tin[l] @ tc.W_enc + tc.b_enc)
            a[0] = 0
            e = run.mlp_out[l] - (a @ tc.W_dec + tc.b_dec)
            e[0] = 0
            src.err.append(e)
            p, f = a.nonzero(as_tuple=True)         # sorted by position, then feature index
            v = a[p, f]
            layer_ix.append(torch.full_like(p, l))
            pos_ix.append(p)
            feat_ix.append(f)
            act.append(v)
            dec.append(tc.W_dec[f] * v[:, None])
            qs, counts = torch.unique_consecutive(p, return_counts=True)
            slices = []
            for q, c in zip(qs.tolist(), counts.tolist()):
                slices.append((q, lo, lo + c))
                lo += c
            src.groups.append(slices)
        src.layer, src.pos, src.idx, src.act = (torch.cat(x) for x in (layer_ix, pos_ix, feat_ix, act))
        n_active = len(src.idx)
        src.dec = torch.cat(dec)
        src.n_pos = T
        src.err_start, src.tok_start = n_active, n_active + L * T
        src.n = src.tok_start + T
        src.tok = self.wte[ids]
        return src

    @torch.no_grad()
    def trace(self, ids, max_features=MAX_FEATURES, max_logits=MAX_LOGITS, logit_prob=LOGIT_PROB,
              batch_size=None, progress=None):
        """Build the full attribution graph for a 1-D tensor of token ids (start token first).

        `progress(done, total)` is called after every batch; an exception raised
        in it stops the trace.
        """
        started = time.time()
        self.load()
        L, T = self.n_layers, len(ids)
        run = self.forward(ids)
        src = self.sources(run, ids)
        layer_ix, pos_ix, feat_ix, act = src.layer, src.pos, src.idx, src.act
        n_active = len(feat_ix)

        # Targets: the most likely next tokens, each read as "this logit minus the average logit".
        probs = run.logits.softmax(-1)
        top_p, top_i = probs.topk(max_logits)
        keep = int(torch.searchsorted(top_p.cumsum(0), logit_prob)) + 1
        logit_p, logit_i = top_p[:keep], top_i[:keep]
        K = len(logit_i)
        logit_vecs = self.wte[logit_i] - self.wte.mean(0)

        n_traced = min(max_features, n_active)
        B = batch_size or max(32, min(512, 16384 // T))

        def step(done):
            if progress:
                progress(done, n_traced + K)

        # Rows are filled in the order targets are visited: logits first, then features.
        edges = torch.zeros(n_traced + K, src.n + K)
        row_node = torch.zeros(n_traced + K, dtype=torch.long)
        step(0)
        edges[:K, :src.n] = self._rows(src, run, torch.full((K,), L), torch.full((K,), T - 1), logit_vecs)
        row_node[:K] = src.n + torch.arange(K)
        filled = K
        visited = torch.zeros(n_active, dtype=torch.bool)

        def visit(indices):
            nonlocal filled
            for i in range(0, len(indices), B):
                ix = indices[i:i + B]
                layers, enc = layer_ix[ix], torch.empty(len(ix), self.d)
                for l in layers.unique().tolist():
                    enc[layers == l] = self.transcoders[l].W_enc[:, feat_ix[ix][layers == l]].T
                edges[filled:filled + len(ix), :src.n] = self._rows(src, run, layers, pos_ix[ix], enc)
                row_node[filled:filled + len(ix)] = ix
                visited[ix] = True
                filled += len(ix)
                step(filled)

        if n_traced == n_active:
            visit(torch.arange(n_active))
        else:
            # Too many features to trace them all: repeatedly take the ones that look most
            # influential given the rows computed so far.
            while filled - K < n_traced:
                influence = _partial_influence(edges[:filled], logit_p, row_node[:filled])
                rank = influence[:n_active].argsort(descending=True)
                todo = rank[~visited[rank]][:min(4 * B, n_traced - (filled - K))]
                visit(todo.sort().values)

        # Reorder into [traced features | errors | tokens | logits] on both axes.
        sel = visited.nonzero().squeeze(1)
        cols = torch.cat([sel, torch.arange(n_active, src.n + K)])
        order = row_node.argsort()
        row_input = edges.abs().sum(1)[order]       # before the untraced features are dropped
        edges = edges[:, cols][order]
        N = len(cols)
        adjacency = torch.zeros(N, N)
        adjacency[:n_traced] = edges[:n_traced]
        adjacency[N - K:] = edges[n_traced:]
        total_input = torch.zeros(N)
        total_input[:n_traced] = row_input[:n_traced]
        total_input[N - K:] = row_input[n_traced:]
        del edges

        return Trace(
            ids=ids, n_pos=T, n_layers=L,
            feat_layer=layer_ix[sel], feat_pos=pos_ix[sel], feat_idx=feat_ix[sel], feat_act=act[sel],
            active=(layer_ix, pos_ix, feat_ix, act),
            logit_ids=logit_i, logit_probs=logit_p,
            adjacency=adjacency, total_input=total_input, seconds=time.time() - started,
        )

    # ---- labels ---------------------------------------------------------------------------

    @torch.no_grad()
    def top_tokens(self, layer, features, k=5):
        """For each feature, the token ids its output vector pushes the prediction toward most."""
        missing = [f for f in features if (layer, f) not in self._top_cache]
        if missing:
            d = self.transcoders[layer].W_dec[missing]
            d = (d - d.mean(-1, keepdim=True)) * self.lnf_w
            top = (d @ self.wte.T).topk(k).indices
            for f, row in zip(missing, top.tolist()):
                self._top_cache[(layer, f)] = row
        return [self._top_cache[(layer, f)] for f in features]


class _Sources:
    """Everything a row needs to know about the nodes that write to the residual stream."""

    def __init__(self):
        self.layer = self.pos = self.idx = self.act = None     # [n_active] each, sorted by layer, position, index
        self.dec = None         # [n_active, d] decoder vectors times activations
        self.groups = []        # per layer: (position, start, end) slices of the arrays above
        self.err = []           # per layer [T, d]
        self.tok = None         # [T, d] token embeddings
        self.n_pos = 0
        self.err_start = self.tok_start = self.n = 0            # column layout: features, errors, tokens


# ---- influence, pruning and scores (same definitions as circuit-tracer's graph.py) --------------

def _normalize(matrix):
    m = matrix.abs()
    return m / m.sum(1, keepdim=True).clamp(min=1e-10)


def _influence(A, weights, max_iter=1000):
    """weights @ (A + A^2 + ...): how much of the output's weight flows through each node."""
    current = weights @ A
    total = current.clone()
    for _ in range(max_iter):
        if not current.any():
            return total
        current = current @ A
        total += current
    raise RuntimeError("Influence did not converge")


def _partial_influence(edges, logit_p, row_node, max_iter=128):
    """Influence estimate while only some rows of the graph have been computed."""
    norm = edges.abs()
    norm /= norm.sum(1, keepdim=True).clamp(min=1e-8)
    total = torch.zeros(edges.shape[1])
    prod = torch.zeros(edges.shape[1])
    prod[-len(logit_p):] = logit_p
    for _ in range(max_iter):
        prod = prod[row_node] @ norm
        if not prod.any():
            return total
        total += prod
    raise RuntimeError("Influence did not converge")


def _threshold(scores, fraction):
    """The score above which nodes (or edges) together hold `fraction` of the total."""
    s = scores.sort(descending=True).values
    if not s.numel() or s[0] <= 0:
        return torch.tensor(float("inf"))       # nothing has any influence: keep nothing
    index = int(torch.searchsorted(s.cumsum(0) / s.sum(), fraction))
    return s[min(index, max(int((s > 0).sum()) - 1, 0))]


def _logit_weights(trace, focus=None):
    """Which outputs to explain: all of them, weighted by probability, or just one."""
    w = torch.zeros(trace.adjacency.shape[0])
    K = trace.n_logits
    if focus is None:
        w[-K:] = trace.logit_probs / trace.logit_probs.sum()
    elif 0 <= focus < K:
        w[len(w) - K + focus] = 1.0
    else:
        raise ValueError("There is no such output token in this graph.")
    return w


def graph_scores(trace, focus=None):
    """(replacement, completeness): how much of the computation the features account for.

    Replacement: of the influence that reaches the output from tokens and error
    nodes, the share that starts at tokens. Completeness: across all nodes,
    weighted by their influence, the share of each node's input that does not
    come from error nodes.
    """
    n, T, K = trace.n_features, trace.n_pos, trace.n_logits
    err_end = n + trace.n_layers * T
    w = _logit_weights(trace, focus)
    norm = _normalize(trace.adjacency)
    influence = _influence(norm, w)
    token = influence[err_end:err_end + T].sum()
    error = influence[n:err_end].sum()
    replacement = token / (token + error)
    non_error = 1 - norm[:, n:err_end].sum(-1)
    out = influence + w
    completeness = (non_error * out).sum() / out.sum()
    return float(replacement), float(completeness)


def prune(trace, node_threshold=NODE_THRESHOLD, edge_threshold=EDGE_THRESHOLD, focus=None):
    """Keep the most influential nodes and edges.

    Returns (node_index, edge_mask, influence): the kept nodes as indices into
    the trace's node order, a [kept, kept] boolean matrix of kept edges
    (target, source) among them, and every node's influence: the share of all
    influence on the output that passes through it. `focus` explains a single
    logit node instead of all of them.
    """
    if not 0 <= node_threshold <= 1 or not 0 <= edge_threshold <= 1:
        raise ValueError("Thresholds must be between 0 and 1.")
    adj = trace.adjacency
    N, n, T, K = adj.shape[0], trace.n_features, trace.n_pos, trace.n_logits
    w = _logit_weights(trace, focus)

    influence = _influence(_normalize(adj), w)
    keep = influence >= _threshold(influence, node_threshold)
    keep[N - K - T:] = True                     # tokens and logits always stay

    # From here on only the kept nodes matter, so work on the small matrix.
    index = keep.nonzero().squeeze(1)
    sub = adj[index][:, index]
    sub_w = w[index]
    norm = _normalize(sub)
    scores = norm * (_influence(norm, sub_w) + sub_w)[:, None]
    edge_mask = scores >= _threshold(scores.flatten(), edge_threshold)

    # Drop feature and error nodes left without an outgoing edge, and features
    # left without an incoming one, until nothing changes.
    inner = index < N - K - T                   # features and errors
    feature = index < n
    alive = torch.ones(len(index), dtype=torch.bool)
    while True:
        before = alive.clone()
        alive &= ~inner | edge_mask.any(0)
        alive &= ~feature | edge_mask.any(1)
        edge_mask[~alive] = False
        edge_mask[:, ~alive] = False
        if torch.equal(alive, before):
            break
    return index[alive], edge_mask[alive][:, alive], influence
