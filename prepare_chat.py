"""Find out what triggers each of Qwen3's neurons. Run it once, on a GPU:

    uv pip install pyarrow
    .venv/Scripts/python.exe prepare_chat.py

Downloads 268 MB of text (web pages, code and papers; conversations; reasoning),
runs 3 million tokens of it through the model and keeps, for every neuron, the
places where it was most positive and most negative. The viewer shows them next
to the neuron. They are examples to judge by, not a description.

Result: data/neurons_<model>.safetensors. The text is stored once, and each
example is a position in it. chat.py works without the file.
"""

import os
import random
import time

import torch

import chat

LENGTH = 256        # tokens per passage
PASSAGES = 4000     # per source, each from a different document
KEEP = 5            # examples per neuron and direction, each from a different passage
BATCH = 32
SOURCES = [
    ("NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa", "data/train-00000-of-00001-4746b8785c874cc7.parquet"),
    ("HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a", "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"),
    ("open-thoughts/OpenThoughts-114k", "bd093c3994fd54d2390985b66988ddf282a55eb6", "data/train-00004-of-00006.parquet"),
]


def as_text(row):
    """A document the way Qwen3 would see it: conversations get its chat markers, reasoning its think tags."""
    if "text" in row:
        return row["text"]
    turns = [(m["role"], m["content"]) for m in row["messages"]] if "messages" in row else [(m["from"], m["value"]) for m in row["conversations"]]
    out = ""
    for role, content in turns:
        for old, new in (("<|begin_of_thought|>", "<think>"), ("<|end_of_thought|>", "</think>"),
                         ("<|begin_of_solution|>", ""), ("<|end_of_solution|>", "")):
            content = content.replace(old, new)
        out += f"<|im_start|>{role}\n{content.strip()}<|im_end|>\n"
    return out


def passages(tok):
    """[PASSAGES * sources, LENGTH] token ids: one random passage from each document long enough."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rng, out = random.Random(0), []
    for repo, revision, name in SOURCES:
        print(f"  {repo}", flush=True)
        rows = pq.read_table(hf_hub_download(repo, name, repo_type="dataset", revision=revision)).to_pylist()
        rng.shuffle(rows)
        found = 0
        for lo in range(0, len(rows), 500):
            for ids in tok([as_text(r) for r in rows[lo:lo + 500]])["input_ids"]:
                if len(ids) >= LENGTH and found < PASSAGES:
                    at = rng.randint(0, len(ids) - LENGTH)
                    out.append(ids[at:at + LENGTH])
                    found += 1
            if found == PASSAGES:
                break
        else:
            raise RuntimeError(f"Only {found} long enough documents in {repo}")
    return torch.tensor(out, dtype=torch.int32)


@torch.no_grad()
def strongest(model, text):
    """(where, how strong), both [layer, neuron, direction, rank]; direction 0 is positive, 1 negative."""
    layers, n = len(model.model.layers), model.config.intermediate_size
    best = torch.zeros(layers, n, 2, KEEP, device=chat.DEVICE)
    where = torch.zeros(layers, n, 2, KEEP, dtype=torch.int32, device=chat.DEVICE)
    first = 0

    def look(k):
        def hook(_module, args):
            acts = args[0].float()[:, 1:]           # not the first position: its activations are huge whatever the text
            for d, sign in enumerate((1, -1)):
                peak, at = (acts * sign).max(1)     # [passages, neurons]: one example per passage
                place = (torch.arange(first, first + len(at), device=at.device)[:, None] * LENGTH + at + 1).int()
                best[k, :, d], pick = torch.cat([best[k, :, d], peak.T], 1).topk(KEEP)
                where[k, :, d] = torch.cat([where[k, :, d], place.T], 1).gather(1, pick)
        return hook
    hooks = [b.mlp.down_proj.register_forward_pre_hook(look(k)) for k, b in enumerate(model.model.layers)]
    started = time.time()
    for first in range(0, len(text), BATCH):
        model.model(text[first:first + BATCH].long().to(chat.DEVICE), use_cache=False)
        if first // BATCH % 25 == 0:
            print(f"  {first * LENGTH:,} of {text.numel():,} tokens, {time.time() - started:.0f} s", flush=True)
    for h in hooks:
        h.remove()
    return where.cpu(), (best * torch.tensor([1, -1], device=best.device)[:, None]).half().cpu()


if __name__ == "__main__":
    from safetensors.torch import save_file

    if chat.DICTIONARY.exists():
        raise SystemExit(f"{chat.DICTIONARY} is already there. Delete it to build it again.")
    print("1. Text")
    text = passages(chat.load(chat.AutoTokenizer))
    print("2. Running it through the model")
    chat.start()
    where, acts = strongest(chat.model, text)
    chat.DICTIONARY.parent.mkdir(exist_ok=True)
    partial = chat.DICTIONARY.with_suffix(".partial")
    save_file({"text": text, "where": where.contiguous(), "acts": acts.contiguous()}, partial)
    os.replace(partial, chat.DICTIONARY)
    print(f"Saved {chat.DICTIONARY} ({chat.DICTIONARY.stat().st_size / 1e6:.0f} MB). Restart chat.py to use it.")
