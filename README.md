# Logit lens, attention and attribution graphs

A small local web app for looking inside a language model. Type a prompt and it shows:

- **Next token**: the ten most likely continuations. Selecting one adds it to the prompt, so you can step through generation a token at a time.
- **Logit lens**: every layer's best guess for the next token at every position, shaded by probability.
- **Attention**: a thumbnail of every attention head's pattern, and a full heatmap for the head you pick.
- **Attribution graph**: which parts of the prompt, and which internal features, led to the answer, and how they feed each other. Select any node to follow its inputs and outputs.

It runs GPT-2 small (`openai-community/gpt2`) on an NVIDIA GPU or the CPU through Hugging Face `transformers`. Your prompts never leave your machine. The page only links out to Neuronpedia, and only if you click.

## Setup

Tested with Python 3.13 on Windows. Needs [uv](https://docs.astral.sh/uv/), or use `pip` in a virtual environment instead.

```
uv venv
uv pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

To use an NVIDIA GPU, replace `cpu` with `cu132` in the PyTorch address. The viewer then picks the GPU by itself. Already installed the CPU build? Add `--reinstall-package torch` to that command.

The attribution graphs need a one-time setup, about 2 GB of downloads and a few minutes of computing. Without it the rest still works.

```
.venv\Scripts\python.exe prepare.py
```

## Run

```
.venv\Scripts\python.exe server.py
```

On macOS or Linux the interpreter is `.venv/bin/python`. Then open <http://127.0.0.1:8765>.

The first start downloads GPT-2 small (about 550 MB) into the Hugging Face cache. Later starts load it from the cache without going online.

## Options

| Environment variable | Default | Meaning |
|---|---|---|
| `LENS_MODEL` | `openai-community/gpt2` | Hugging Face model id. Only GPT-2 small has been tested. |
| `LENS_PORT` | `8765` | Port the server listens on. |
| `LENS_DEVICE` | `cuda` if available, else `cpu` | Where the model runs. Set it to `cpu` if the GPU runs out of memory. |

Prompts are cut to the first 64 tokens so the attention grids stay readable. Every view runs with GPT-2's start-of-text token in front of the prompt, shown as *start*, because the transcoders were trained that way.

## About the attribution graphs

The method is the one from [Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) (Ameisen et al., 2025), with the [transcoders](https://huggingface.co/jacobdunefsky/gpt2small-transcoders) from Dunefsky, Chlenski and Nanda (2024). Each MLP layer is swapped for a sparse stand-in whose features are easier to read than neurons, attention patterns and layer norms are held fixed, and the direct effects of the nodes on each other are computed.

- **Time and memory**: on an Intel Core Ultra 7 258V, 2 to 3 seconds for a 7-token prompt and about 40 for 64 tokens. The longest prompts use up to 6 GB of memory while tracing. On an RTX 4090, 0.2 and about 2 seconds, with about 10 GB of GPU memory in use after a 64-token prompt.
- **Descriptions** come from Neuronpedia's public exports and nearly all were written by gpt-4o-mini. Features too rare to have one are named after the tokens that fire them, or the ones they promote.
- **Unexplained parts** are what the features fail to reproduce. They usually hold around a third of the influence.
- **Limit**: only the 8,000 features that look most influential are traced. Prompts longer than roughly 12 to 15 tokens have more than that.
- **Not in the graph**: position embeddings, bias terms, and anything at the start token except the token itself.

How far to trust it, measured by removing single features from the real GPT-2 on eight prompts (`tests/check_interventions.py`):

- Influence is a good guide to which features matter: its rank correlation with the size of the real effect is 0.92, against 0.70 for a feature's activation alone. Among the top 40 features the order is only rough (0.47).
- Removing the ten most influential features together changed the answer's probability a lot on six prompts and little on two. Removing ten random ones did almost nothing.
- "Pushes up" and "pushes down" are direct effects. The real effect had the same sign for 86% of the top features in layers 8 to 11, but 53%, no better than a coin, in layers 0 to 3, because later layers react.

## Tests

```
.venv\Scripts\python.exe tests\check_attribution.py
.venv\Scripts\python.exe tests\check_interventions.py
```

The first checks the arithmetic against PyTorch's autograd, the second makes the measurements above. `tests/compare_circuit_tracer.py` compares whole graphs with the [circuit-tracer](https://github.com/decoderesearch/circuit-tracer) package and needs its own environment, described at the top of the file.

## Files

- `server.py`: loads the model and serves the page and a small JSON API.
- `attribution.py`: computes and prunes the attribution graphs.
- `prepare.py`: the one-time setup for them.
- `index.html`, `graph.js`: the front end, with no build step and no external scripts.
- `tests/`: the checks described above.
