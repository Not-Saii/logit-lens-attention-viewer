"""Logit lens, attention and attribution graphs: a local server around a causal LM.

Run:   .venv/Scripts/python.exe server.py
Open:  http://127.0.0.1:8765

Environment variables:
  LENS_MODEL  Hugging Face model id (default: openai-community/gpt2)
  LENS_PORT   port to listen on (default: 8765)
  LENS_DEVICE cuda or cpu (default: cuda if PyTorch can use it)
"""

import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import attribution

MODEL_ID = os.environ.get("LENS_MODEL", "openai-community/gpt2")
PORT = int(os.environ.get("LENS_PORT", "8765"))
MAX_TOKENS = 64  # attention is T x T per head, so keep prompts short
KEEP_TRACES = 2  # full attribution graphs kept in memory (up to 0.3 GB each)
ROOT = Path(__file__).parent
PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/graph.js": ("graph.js", "text/javascript; charset=utf-8"),
}


def load(cls, **kwargs):
    """Load from the local Hugging Face cache; go online only if it is missing."""
    try:
        return cls.from_pretrained(MODEL_ID, local_files_only=True, **kwargs)
    except OSError:
        print(f"{MODEL_ID} is not in the local cache, downloading ...", flush=True)
        return cls.from_pretrained(MODEL_ID, **kwargs)


print(f"Loading {MODEL_ID} ...", flush=True)
tok = load(AutoTokenizer)
try:
    # "eager" attention is the implementation that can return attention weights
    model = load(AutoModelForCausalLM, attn_implementation="eager")
except (TypeError, ValueError):
    model = load(AutoModelForCausalLM)
model.to(attribution.DEVICE).eval()


def find_final_norm(m):
    """The normalisation layer applied just before the unembedding."""
    for name in ("ln_f", "norm", "final_layer_norm", "final_norm"):
        mod = getattr(m.base_model, name, None)
        if isinstance(mod, torch.nn.Module):
            return mod
    return torch.nn.Identity()


final_norm = find_final_norm(model)
unembed = model.get_output_embeddings()
lock = threading.Lock()
_piece_cache = {}


def piece(token_id):
    """Text of a single token, as the model sees it."""
    if token_id not in _piece_cache:
        _piece_cache[token_id] = tok.decode([token_id])
    return _piece_cache[token_id]


def encode(prompt):
    """Turn a prompt into token ids, with the model's start-of-text token in front.

    GPT-2 saw <|endoftext|> between documents in training, and the transcoders
    behind the attribution graphs rely on it being there, so every view in the
    page runs on the same sequence. Returns (1-D tensor of ids, whether it begins
    with a start token, whether the prompt was cut to MAX_TOKENS).
    """
    ids = tok(prompt)["input_ids"]
    start = [] if tok.bos_token_id is None else [tok.bos_token_id]
    if start and ids[:1] == start:  # some tokenizers add it themselves
        ids = ids[1:]
    if not ids:
        raise ValueError("The prompt has no tokens.")
    return torch.tensor(start + ids[:MAX_TOKENS]), bool(start), len(ids) > MAX_TOKENS


@torch.no_grad()
def analyze(prompt, top_k=5):
    ids, start, truncated = encode(prompt)
    n_tokens = len(ids)

    out = model(input_ids=ids[None], output_hidden_states=True, output_attentions=True)
    if not out.attentions or any(a is None for a in out.attentions):
        raise ValueError("This model did not return attention weights.")

    # hidden_states: the residual stream after the embeddings, then after each
    # layer. The last entry already has the final norm applied, so its
    # decoding is simply the model's real output.
    final_probs = out.logits[0].float().softmax(-1)
    final_choice = final_probs.argmax(-1)

    lens = []
    last = len(out.hidden_states) - 1
    for i, hidden in enumerate(out.hidden_states):
        if i == last:
            probs = final_probs
        else:
            probs = unembed(final_norm(hidden[0])).float().softmax(-1)
        top_p, top_i = (x.cpu() for x in probs.topk(top_k, dim=-1))  # read one by one below, slow on a GPU
        p_final = probs.gather(-1, final_choice[:, None])[:, 0].cpu()
        row = []
        for t in range(n_tokens):
            row.append({
                "top": [[piece(int(i_)), round(float(p_), 4)]
                        for i_, p_ in zip(top_i[t], top_p[t])],
                "pf": round(float(p_final[t]), 4),
            })
        lens.append(row)

    # attentions: one [1, heads, T, T] tensor per layer -> [layers, heads, T, T]
    attn = torch.stack([a[0] for a in out.attentions]).float()
    attn_bytes = (attn * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy().tobytes()

    next_p, next_i = final_probs[-1].topk(10)
    return {
        "model": MODEL_ID,
        "tokens": [piece(i_) for i_ in ids.tolist()],
        "start": start,
        "truncated": truncated,
        "full": n_tokens - start >= MAX_TOKENS,  # anything added to the prompt would be cut
        "layers": int(attn.shape[0]),
        "heads": int(attn.shape[1]),
        "lens": lens,
        "attn": base64.b64encode(attn_bytes).decode("ascii"),
        "next": [[piece(int(i_)), round(float(p_), 4)] for i_, p_ in zip(next_i, next_p)],
    }


# ---- Attribution graphs ----------------------------------------------------------------

graph_lock = threading.Lock()  # one trace at a time: each one uses every core, or the whole GPU
_tracer = _labels = _fires_on = None
_traces = {}  # token ids -> attribution.Trace, least recently used first


def graph_problem():
    """Why attribution graphs are unavailable, or None if they are ready."""
    reason = attribution.unsupported_reason(model)
    if reason:
        return {"text": reason}
    if attribution.transcoder_files() is None:
        return {
            "text": "Attribution graphs need a one-time setup: a download of about 2 GB, then a few minutes of computing. Run this in the project folder, then restart the viewer:",
            "command": r".venv\Scripts\python.exe prepare.py",
        }
    return None


def graph(prompt, detail, focus, progress):
    """The attribution graph of a prompt, pruned to `detail` and described for the page.

    `focus` is the rank of the output token to explain. `progress(done, total)`
    is called while tracing, first with a total of 0 while things are loading.
    """
    global _tracer, _labels, _fires_on
    problem = graph_problem()
    if problem:
        raise ValueError(problem["text"])
    ids, start, _ = encode(prompt)
    key = tuple(ids.tolist())
    progress(0, 0)
    with graph_lock:
        if _tracer is None:
            tracer = attribution.Tracer(model)
            tracer.load()
            _labels, _fires_on = attribution.load_labels(), attribution.load_fires_on()
            _tracer = tracer
        trace = _traces.pop(key, None) or _tracer.trace(ids, progress=progress)
        _traces[key] = trace
        while len(_traces) > KEEP_TRACES:
            del _traces[next(iter(_traces))]

    index, edge_mask, influence = attribution.prune(trace, detail, focus=focus)
    n, T = trace.n_features, trace.n_pos
    first_token = n + trace.n_layers * T
    first_logit = first_token + T

    promotes, fires = {}, {}
    kept = index[index < n]
    for layer in trace.feat_layer[kept].unique().tolist():
        features = trace.feat_idx[kept][trace.feat_layer[kept] == layer].unique().tolist()
        for f, top in zip(features, _tracer.top_tokens(layer, features)):
            promotes[layer, f] = [piece(i) for i in top]
            if _fires_on:
                # The tokens that, standing alone, fire it at least half as strongly as the best one does.
                tokens, acts = (t[layer, f].tolist() for t in _fires_on)
                fires[layer, f] = acts[0], [piece(i) for i, a in zip(tokens, acts) if a > 0 and a >= acts[0] / 2]

    nodes = []
    for i in index.tolist():
        node = {"influence": round(float(influence[i]), 5)}
        if i < n:
            layer, f = int(trace.feat_layer[i]), int(trace.feat_idx[i])
            # If no token alone comes close to its activation here, it depends on
            # context and a list of single tokens would mislead.
            alone, tokens = fires.get((layer, f), (0, []))
            if alone < float(trace.feat_act[i]) / 3:
                tokens = []
            node.update(kind="feature", layer=layer, pos=int(trace.feat_pos[i]), feature=f,
                        act=round(float(trace.feat_act[i]), 2),
                        label=_labels[layer][f] if _labels else None,
                        fires=tokens, promotes=promotes[layer, f])
        elif i < first_token:
            layer, pos = divmod(i - n, T)
            node.update(kind="error", layer=layer, pos=pos)
        elif i < first_logit:
            node.update(kind="token", pos=i - first_token)
        else:
            rank = i - first_logit
            node.update(kind="logit", rank=rank, token=piece(int(trace.logit_ids[rank])),
                        p=round(float(trace.logit_probs[rank]), 4))
        nodes.append(node)

    # An edge's strength is its share of everything that feeds the target.
    share = trace.adjacency[index][:, index] / trace.total_input[index][:, None].clamp(min=1e-10)
    target, source = edge_mask.nonzero(as_tuple=True)
    replacement, completeness = attribution.graph_scores(trace, focus)
    return {
        "tokens": [piece(i) for i in key],
        "start": start,
        "layers": trace.n_layers,
        "focus": focus,
        "detail": detail,
        "nodes": nodes,
        "edges": [[s, t, round(w, 5)] for s, t, w in zip(source.tolist(), target.tolist(), share[target, source].tolist())],
        "replacement": round(replacement, 4),
        "completeness": round(completeness, 4),
        "active": len(trace.active[0]),
        "traced": n,
        "seconds": round(trace.seconds, 1),
    }


# ---- HTTP ------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

    def do_GET(self):
        if self.path in PAGES:
            name, content_type = PAGES[self.path]
            self._send(200, (ROOT / name).read_bytes(), content_type)
        elif self.path == "/api/info":
            self._json(200, {"model": MODEL_ID, "max_tokens": MAX_TOKENS, "graph_problem": graph_problem()})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        # Other websites open in the same browser can send requests here; refuse them.
        host = self.headers.get("Host", "")
        if host.partition(":")[0] not in ("127.0.0.1", "localhost") or self.headers.get("Origin") not in (None, f"http://{host}"):
            self._json(403, {"error": "Requests are only accepted from the viewer's own page."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(req, dict):
                raise ValueError("Expected a JSON object.")
            if self.path == "/api/run":
                with lock, torch.device(attribution.DEVICE):
                    result = analyze(str(req.get("prompt", "")))
                self._json(200, result)
            elif self.path == "/api/graph":
                self._stream_graph(req)
            else:
                self._json(404, {"error": "not found"})
        except ValueError as exc:  # a problem with the request itself
            self._json(400, {"error": str(exc)})
        except ConnectionError:  # the page went away
            pass
        except Exception as exc:  # report anything else to the page too
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def _stream_graph(self, req):
        """Answer with one JSON object per line: progress reports, then the graph or an error.

        When the page moves on to another prompt it drops the connection. The next
        progress report then fails to send, and that stops the trace.
        """
        prompt, detail, focus = str(req.get("prompt", "")), float(req.get("detail", 0.6)), int(req.get("focus", 0))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def send(event):
            self.wfile.write(json.dumps(event).encode("utf-8") + b"\n")

        try:
            with torch.device(attribution.DEVICE):
                send({"graph": graph(prompt, detail, focus, lambda done, total: send({"progress": [done, total]}))})
        except ConnectionError:
            raise
        except ValueError as exc:
            send({"error": str(exc)})
        except Exception as exc:
            send({"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Ready: http://127.0.0.1:{PORT}  (model: {MODEL_ID}, on {attribution.DEVICE})", flush=True)
    server.serve_forever()
