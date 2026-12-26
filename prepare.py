"""Get everything the attribution graphs need. Run it once:

    .venv/Scripts/python.exe prepare.py

1. The transcoders for GPT-2 small: 1.8 GB from Hugging Face, kept in the
   Hugging Face cache.
2. A short description of each transcoder feature: about 230 MB from
   Neuronpedia's public exports, of which only the text is kept
   (data/labels.json.gz, a few MB). A language model wrote them from examples.
   Features that fire on fewer than 1 in 10,000 tokens have none.
3. The single tokens that fire each feature most, found by running GPT-2 on
   every token in its vocabulary (data/fires_on.safetensors, a few minutes of
   computing, no download). This is what describes the rare-word features that
   step 2 leaves out.

Anything already present is skipped, so the script can be run again if it is
interrupted.
"""

import collections
import gzip
import http.client
import json
import os
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import torch

import attribution

BUCKET = "https://neuronpedia-datasets.s3.us-east-1.amazonaws.com"
PREFIX = "v1/gpt2-small/{layer}-tres-dc/explanations/"


def fetch(url, tries=4):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except (OSError, http.client.HTTPException):  # the second: a download cut short
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def transcoders():
    from huggingface_hub import hf_hub_download

    for layer in range(attribution.N_LAYERS):
        name = attribution.LAYER_FILE.format(layer=layer)
        print(f"  layer {layer + 1} of {attribution.N_LAYERS}: {name}", flush=True)
        hf_hub_download(attribution.REPO, name, revision=attribution.REVISION)


def layer_labels(layer, pool):
    """The descriptions of one layer's features, by feature index."""
    listing = fetch(f"{BUCKET}/?list-type=2&prefix={PREFIX.format(layer=layer)}").decode()
    if "<IsTruncated>true" in listing:
        raise RuntimeError(f"Unexpectedly many files for layer {layer}")
    keys = re.findall(r"<Key>([^<]+\.jsonl\.gz)</Key>", listing)
    labels, models = [None] * attribution.N_FEATURES, collections.Counter()
    for blob in pool.map(lambda key: fetch(f"{BUCKET}/{urllib.parse.quote(key)}"), keys):
        for line in gzip.decompress(blob).splitlines():
            row = json.loads(line)
            index, text = int(row["index"]), " ".join((row.get("description") or "").split())
            if row["layer"] != f"{layer}-tres-dc" or not 0 <= index < attribution.N_FEATURES or not text:
                continue
            models[row.get("explanationModelName")] += 1
            # A few features have a second description, added by hand with a stronger model.
            if labels[index] is None or row.get("explanationModelName") != "gpt-4o-mini":
                labels[index] = text[:300]
    return labels, models


def labels():
    layers, models = [], collections.Counter()
    with ThreadPoolExecutor(8) as pool:
        for layer in range(attribution.N_LAYERS):
            found, by = layer_labels(layer, pool)
            layers.append(found)
            models += by
            print(f"  layer {layer + 1} of {attribution.N_LAYERS}: {sum(x is not None for x in found):,} descriptions", flush=True)
    attribution.LABELS.parent.mkdir(exist_ok=True)
    partial = attribution.LABELS.with_suffix(".partial")
    with gzip.open(partial, "wt", encoding="utf-8") as f:
        json.dump(layers, f, ensure_ascii=False)
    os.replace(partial, attribution.LABELS)
    print("  written by:", ", ".join(f"{name} ({n:,})" for name, n in models.most_common()))


@torch.no_grad()
def fires_on(k=5, batch=512):
    """For every feature, the k tokens that activate it most when they stand alone."""
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").to(attribution.DEVICE)
    torch.set_default_device(attribution.DEVICE)     # only now: transformers will not load a model with this set
    reason = attribution.unsupported_reason(model)
    if reason:
        raise ValueError(reason)
    blocks, start = model.transformer.h, model.config.bos_token_id
    transcoders = attribution.load_transcoders()
    best = [(torch.zeros(k, attribution.N_FEATURES), torch.zeros(k, attribution.N_FEATURES, dtype=torch.int32)) for _ in blocks]
    before_mlp = []     # per layer, the residual stream each token has when it reaches the MLP
    for block in blocks:
        block.ln_2.register_forward_hook(lambda module, args, out: before_mlp.append(args[0][:, 1]))

    n = start           # every token except the start token itself, which has the last id
    for lo in range(0, n, batch):
        ids = torch.arange(lo, min(lo + batch, n))
        before_mlp.clear()
        model.transformer(torch.stack([torch.full_like(ids, start), ids], 1))
        for layer, x in enumerate(before_mlp):
            tc = transcoders[layer]
            acts = torch.relu(torch.nn.functional.layer_norm(x, x.shape[-1:], eps=blocks[layer].ln_2.eps) @ tc.W_enc + tc.b_enc)
            vals, tokens = best[layer]
            vals, pick = torch.cat([vals, acts]).topk(k, dim=0)
            best[layer] = vals, torch.cat([tokens, ids.int()[:, None].expand(-1, attribution.N_FEATURES)]).gather(0, pick)
        if lo // batch % 10 == 0:
            print(f"  {lo:,} of {n:,} tokens", flush=True)
    attribution.FIRES_ON.parent.mkdir(exist_ok=True)
    partial = attribution.FIRES_ON.with_suffix(".partial")
    save_file({
        "tokens": torch.stack([t.T for _, t in best]).contiguous(),         # [layer, feature, rank]
        "acts": torch.stack([v.T for v, _ in best]).half().contiguous(),    # 0 where fewer than k tokens fire it
    }, partial)
    os.replace(partial, attribution.FIRES_ON)


if __name__ == "__main__":
    if attribution.transcoder_files() is None:
        print("1. Transcoders (1.8 GB, Hugging Face)")
        transcoders()
    if not attribution.LABELS.exists():
        print("2. Feature descriptions (about 230 MB, Neuronpedia)")
        labels()
    if not attribution.FIRES_ON.exists():
        print("3. Which tokens fire each feature (computed here, a few minutes)")
        fires_on()
    print("Everything the attribution graphs need is here.")
