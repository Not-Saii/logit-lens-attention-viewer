"""Logit lens + attention viewer: a local server around a Hugging Face causal LM.

Run:   .venv/Scripts/python.exe server.py
Open:  http://127.0.0.1:8765

Environment variables:
  LENS_MODEL  Hugging Face model id (default: openai-community/gpt2)
  LENS_PORT   port to listen on (default: 8765)
"""

import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("LENS_MODEL", "openai-community/gpt2")
PORT = int(os.environ.get("LENS_PORT", "8765"))
MAX_TOKENS = 64  # attention is T x T per head, so keep prompts short
ROOT = Path(__file__).parent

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
model.eval()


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


@torch.no_grad()
def analyze(prompt, top_k=5):
    ids = tok(prompt, return_tensors="pt")["input_ids"]
    truncated = ids.shape[1] > MAX_TOKENS
    ids = ids[:, :MAX_TOKENS]
    n_tokens = ids.shape[1]
    if n_tokens == 0:
        raise ValueError("The prompt has no tokens.")

    out = model(input_ids=ids, output_hidden_states=True, output_attentions=True)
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
        top_p, top_i = probs.topk(top_k, dim=-1)
        p_final = probs.gather(-1, final_choice[:, None])[:, 0]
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
    attn_bytes = (attn * 255).round().clamp(0, 255).to(torch.uint8).numpy().tobytes()

    next_p, next_i = final_probs[-1].topk(10)
    return {
        "model": MODEL_ID,
        "tokens": [piece(int(i_)) for i_ in ids[0]],
        "truncated": truncated,
        "layers": int(attn.shape[0]),
        "heads": int(attn.shape[1]),
        "lens": lens,
        "attn": base64.b64encode(attn_bytes).decode("ascii"),
        "next": [[piece(int(i_)), round(float(p_), 4)] for i_, p_ in zip(next_i, next_p)],
    }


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
        if self.path in ("/", "/index.html"):
            self._send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/info":
            self._json(200, {"model": MODEL_ID, "max_tokens": MAX_TOKENS})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/run":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length) or b"{}")
            prompt = str(req.get("prompt", ""))
            with lock:
                result = analyze(prompt)
            self._json(200, result)
        except ValueError as exc:  # a problem with the request itself
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # report anything else to the page too
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Ready: http://127.0.0.1:{PORT}  (model: {MODEL_ID})", flush=True)
    server.serve_forever()
