"""Chat with Qwen3 and see how it picks each token: a local server of its own.

Run:   .venv/Scripts/python.exe chat.py
Open:  http://127.0.0.1:8766

Environment variables:
  LENS_CHAT_MODEL  a Qwen3 model id (default: Qwen/Qwen3-4B)
  LENS_CHAT_PORT   port to listen on (default: 8766)
  LENS_DEVICE      cuda or cpu (default: cuda if PyTorch can use it)
"""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import neurons

MODEL_ID = os.environ.get("LENS_CHAT_MODEL", "Qwen/Qwen3-4B")
PORT = int(os.environ.get("LENS_CHAT_PORT", "8766"))
DEVICE = os.environ.get("LENS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
MAX_PROMPT = 8192       # tokens of conversation the model gets to see
MAX_NEW = 2048          # tokens per reply, thinking included
MAX_TRACE = 2048        # tokens before the traced one: this many need 19 GB and about 20 s on an RTX 4090
KEEP_REPLIES = 8        # replies whose tokens can still be traced
TEMPERATURE, TOP_K, TOP_P = 0.6, 20, 0.95   # what Qwen recommends for thinking
ROOT = Path(__file__).parent
DICTIONARY = ROOT / "data" / f"neurons_{MODEL_ID.replace('/', '_')}.safetensors"     # made by prepare_chat.py
PAGES = {
    "/": ("chat.html", "text/html; charset=utf-8"),
    "/chat.js": ("chat.js", "text/javascript; charset=utf-8"),
    "/markdown.js": ("markdown.js", "text/javascript; charset=utf-8"),
}


def load(cls, **kwargs):
    """Load from the local Hugging Face cache; go online only if it is missing."""
    try:
        return cls.from_pretrained(MODEL_ID, local_files_only=True, **kwargs)
    except OSError:
        print(f"{MODEL_ID} is not in the local cache, downloading ...", flush=True)
        return cls.from_pretrained(MODEL_ID, **kwargs)


tok = model = tracer = dictionary = None
lock = threading.Lock()     # one reply or trace at a time
replies = {}                # reply id -> (token ids so far, length of the prompt), oldest first


def start():
    global tok, model, tracer, dictionary
    print(f"Loading {MODEL_ID} ...", flush=True)
    if DEVICE == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.88)    # past this Windows swaps to system memory and all but freezes
    tok = load(AutoTokenizer)
    model = load(AutoModelForCausalLM, dtype=torch.bfloat16).to(DEVICE).eval()
    model.requires_grad_(False)
    tracer = neurons.Tracer(model)
    if DICTIONARY.exists():
        from safetensors.torch import load_file
        dictionary = load_file(DICTIONARY)


def piece(token_id):
    return tok.decode([int(token_id)])


def examples(layer, neuron, act):
    """Where a neuron was strongest in the dictionary's text, in the direction it has here: [activation, before, token, after]."""
    if dictionary is None:
        return []
    side, text = int(act < 0), dictionary["text"]
    out = []
    for at, strength in zip(dictionary["where"][layer, neuron, side].tolist(), dictionary["acts"][layer, neuron, side].tolist()):
        if strength:        # 0: it never went that way
            row, i = divmod(at, text.shape[1])
            ids = text[row].tolist()
            out.append([strength, tok.decode(ids[max(0, i - 11):i]), piece(ids[i]), tok.decode(ids[i + 1:i + 5])])
    return out


def encode(messages, thinking):
    if not isinstance(messages, list) or not messages or not all(
            isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) for m in messages):
        raise ValueError("Expected a list of messages.")
    ids = tok.apply_chat_template([{"role": m["role"], "content": m["content"]} for m in messages],
                                  add_generation_prompt=True, enable_thinking=thinking, return_dict=True)["input_ids"]
    if len(ids) > MAX_PROMPT:
        raise ValueError(f"This conversation is longer than {MAX_PROMPT:,} tokens. Start a new chat.")
    return ids


def pick(logits, sample):
    """(token, the chance it had of being picked)."""
    if not sample:
        return int(logits.argmax()), 1.0
    top, ids = (logits / TEMPERATURE).topk(TOP_K)
    p = top.softmax(-1)
    p = torch.where(p.cumsum(-1) - p < TOP_P, p, 0)     # the smallest set that reaches TOP_P
    p = p / p.sum()
    i = int(torch.multinomial(p, 1))
    return int(ids[i]), float(p[i])


@torch.no_grad()
def reply(messages, thinking, sample, send, max_new=MAX_NEW):
    """Write a reply, sending one event per token with how it was picked."""
    ids = encode(messages, thinking)
    prompt = len(ids)
    key = str(time.time_ns())
    replies[key] = ids, prompt
    while len(replies) > KEEP_REPLIES:
        del replies[next(iter(replies))]
    send({"reply": key, "prompt": prompt})
    ends = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    open_think, close_think = (tok.convert_tokens_to_ids(t) for t in ("<think>", "</think>"))

    started, in_thought, waiting, cache = time.time(), False, [], None
    step = torch.tensor([ids], device=DEVICE)
    for n in range(max_new):
        out = model(step, cache=cache, use_cache=True, output_hidden_states=True, logits_to_keep=1)
        cache = out.cache
        logits = out.logits[0, -1].float()
        token, chance = pick(logits, sample)
        probs = logits.softmax(-1)
        top_p, top_i = (x.tolist() for x in probs.topk(6))

        # The logit lens at this position: what each layer would have said.
        states = torch.stack([h[0, -1] for h in out.hidden_states[1:-1]])       # after each layer but the last
        lens = model.lm_head(model.model.norm(states)).float().softmax(-1)
        guess, given = [*lens.argmax(-1).tolist(), top_i[0]], [*lens[:, token].tolist(), float(probs[token])]
        settled = len(guess)
        while settled and guess[settled - 1] == token:
            settled -= 1

        ids.append(token)
        special = token in ends or token in (open_think, close_think)
        in_thought = in_thought or token == open_think
        # A character can be spread over several tokens: hold the text back until it is whole.
        text = ""
        if not special:
            waiting.append(token)
            text = tok.decode(waiting)
            if text.endswith("\ufffd") and len(waiting) < 8:
                text = ""
            else:
                waiting = []
        send({
            "token": piece(token), "text": text, "think": in_thought, "special": special,
            "p": round(given[-1], 5), "chance": round(chance, 4), "rank": int((probs > probs[token]).sum()),
            "top": [[piece(i), round(p, 5), i == token] for i, p in zip(top_i, top_p)],
            "lens": [[piece(i), round(p, 4)] for i, p in zip(guess, given)],
            "settled": settled if settled < len(guess) else None,
        })
        if token == close_think:
            in_thought = False
        if token in ends:
            break
        step = torch.tensor([[token]], device=DEVICE)
    send({"done": "end" if token in ends else "limit", "tokens": n + 1, "seconds": round(time.time() - started, 1)})


def trace(key, index, progress):
    """The neurons behind token `index` of a reply."""
    if key not in replies:
        raise ValueError("This reply is no longer in memory. Send the message again to look inside it.")
    ids, prompt = replies[key]
    end = prompt + index
    if not 0 <= index < len(ids) - prompt:
        raise ValueError("There is no such token in this reply.")
    if end > MAX_TRACE:
        raise ValueError(f"There are {end:,} tokens before this one. Neurons can be traced up to {MAX_TRACE:,}.")
    started = time.time()
    result = tracer.trace(torch.tensor(ids[:end], device=DEVICE), ids[end], progress=progress)
    for n in result["neurons"]:
        for side in ("promotes", "demotes"):
            n[side] = [piece(i) for i in n[side]]
        n["examples"] = examples(n["layer"], n["neuron"], n["act"])
    result["words"] = {p: piece(ids[p]) for p in {n["pos"] for n in result["neurons"] + result["tokens"]} | {end - 1}}
    result.update(prompt=prompt, last=end - 1, token=piece(ids[end]), layers=len(model.model.layers), seconds=round(time.time() - started, 1))
    return result


# ---- Collecting data without the page ---------------------------------------------------

def collect_options(req):
    """Check a /api/collect request before any work starts. The fields are described in README.md."""
    known = {"prompts", "thinking", "sample", "seed", "max_tokens", "trace"}
    if set(req) - known:
        raise ValueError(f"Unknown fields: {', '.join(sorted(set(req) - known))}. Known: {', '.join(sorted(known))}.")

    def whole(x):
        return isinstance(x, int) and not isinstance(x, bool)
    prompts, seed, limit, which = req.get("prompts"), req.get("seed"), req.get("max_tokens", MAX_NEW), req.get("trace", "none")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("prompts must be a list of texts or of conversations.")
    if seed is not None and not (whole(seed) and seed >= 0):
        raise ValueError("seed must be a whole number, 0 or higher.")
    if not whole(limit) or not 1 <= limit <= MAX_NEW:
        raise ValueError(f"max_tokens must be between 1 and {MAX_NEW}.")
    if which not in ("none", "answer", "all") and not (isinstance(which, list) and all(whole(i) for i in which)):
        raise ValueError('trace must be "none", "answer", "all" or a list of token numbers.')
    for name in ("thinking", "sample"):
        if not isinstance(req.get(name, True), bool):
            raise ValueError(f"{name} must be true or false.")
    conversations = [[{"role": "user", "content": p}] if isinstance(p, str) else p for p in prompts]
    for n, messages in enumerate(conversations):
        try:
            encode(messages, req.get("thinking", True))
        except ValueError as exc:
            raise ValueError(f"Prompt {n}: {exc}") from None
    return conversations, req.get("thinking", True), req.get("sample", True), seed, limit, which


def collect(options, send):
    """Answer each prompt and trace the chosen tokens, one JSON line for each.

    The lock is taken for one reply or trace at a time, so the page stays usable.
    """
    conversations, thinking, sample, seed, limit, which = options
    for n, messages in enumerate(conversations):
        events = []
        with lock:
            if seed is not None:
                torch.manual_seed(seed + n)     # so a prompt's reply does not depend on what ran before it
            reply(messages, thinking, sample, events.append, limit)
        head, *tokens, end = events
        send({
            "prompt": n, "messages": messages,
            "thinking": "".join(t["text"] for t in tokens if t["think"]).strip(),
            "answer": "".join(t["text"] for t in tokens if not t["think"]).strip(),
            "ended": end["done"], "seconds": end["seconds"], "tokens": tokens,
        })
        chosen = which if isinstance(which, list) else [
            i for i, t in enumerate(tokens) if which == "all" or which == "answer" and not t["think"] and not t["special"]]
        for i in chosen:
            try:
                with lock:
                    line = {"trace": trace(head["reply"], i, None)}
            except (ValueError, torch.OutOfMemoryError) as exc:     # this token cannot be traced; the others may
                line = {"error": str(exc)}
            send({"prompt": n, "token": i, **line})
    send({"finished": len(conversations)})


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
            self._json(200, {"model": MODEL_ID, "device": DEVICE, "layers": len(model.model.layers), "neurons": model.config.intermediate_size})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        # Other websites open in the same browser can send requests here; refuse them.
        host = self.headers.get("Host", "")
        if host.partition(":")[0] not in ("127.0.0.1", "localhost") or self.headers.get("Origin") not in (None, f"http://{host}"):
            self._json(403, {"error": "Requests are only accepted from the page itself."})
            return
        if self.path not in ("/api/chat", "/api/trace", "/api/collect"):
            self._json(404, {"error": "not found"})
            return
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            if not isinstance(req, dict):
                raise ValueError("Expected a JSON object.")
            index = int(req.get("index", 0))
            options = collect_options(req) if self.path == "/api/collect" else None
        except (ValueError, TypeError) as exc:
            self._json(400, {"error": str(exc)})
            return

        # One JSON object per line. If the page drops the connection, the next line fails to send and the work stops.
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def send(event):
            self.wfile.write(json.dumps(event).encode("utf-8") + b"\n")

        try:
            if options:
                collect(options, send)
            elif self.path == "/api/chat":
                with lock:
                    reply(req.get("messages"), bool(req.get("thinking", True)), bool(req.get("sample", True)), send)
            else:
                with lock:
                    send({"trace": trace(str(req.get("reply")), index, lambda done, total: send({"progress": [done, total]}))})
        except ConnectionError:
            pass
        except Exception as exc:
            text = str(exc) if type(exc) is ValueError else f"{type(exc).__name__}: {exc}"
            if isinstance(exc, torch.OutOfMemoryError):
                text = "The GPU ran out of memory. Try an earlier token, or close other programs that use the GPU."
            try:
                send({"error": text})
            except ConnectionError:
                pass
        finally:
            if DEVICE == "cuda" and self.path != "/api/chat":
                torch.cuda.empty_cache()

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Ready: http://127.0.0.1:{PORT}  (model: {MODEL_ID}, on {DEVICE})", flush=True)
    server.serve_forever()
