# Logit lens, attention and attribution graphs

> **Created with AI.** The code, tests and documentation were written by Claude, directed by the repository owner. [More below](#ai-disclosure).

A small local web app for looking inside a language model. Type a prompt and it shows:

- **Next token**: the ten most likely continuations. Selecting one adds it to the prompt, so you can step through generation a token at a time.
- **Logit lens**: every layer's best guess for the next token at every position, shaded by probability.
- **Attention**: a thumbnail of every attention head's pattern, and a full heatmap for the head you pick.
- **Attribution graph**: which parts of the prompt, and which internal features, led to the answer, and how they feed each other. Select any node to follow its inputs and outputs.

It runs GPT-2 small (`openai-community/gpt2`) on an NVIDIA GPU or the CPU through Hugging Face `transformers`. Your prompts never leave your machine. The page only links out to Neuronpedia, and only if you click.

![The prompt "Michael Jordan plays the sport of" with GPT-2's ten most likely next tokens, "basketball" first at 50%, and below it the logit lens: every layer's best guess at every position, where "basketball" appears from layer 8 on.](docs/gpt2-lens.png)

*The next token and the logit lens. "basketball" takes over in the last column at layer 8.*

![The attribution graph for the same prompt: features by token and layer, with lines leading down to the answer "basketball", and a list of what feeds it, "Jordan" and "sport" first.](docs/gpt2-graph.png)

*The attribution graph for the same answer.*

A [second page](#chat-with-qwen3) does something similar for the replies of Qwen3-4B, a newer chat model.

## Setup

Tested with Python 3.13 on Windows. macOS and Linux have not been tried. Needs [uv](https://docs.astral.sh/uv/), or use `pip` in a virtual environment instead.

```
git clone https://github.com/Not-Saii/logit-lens-attention-viewer
cd logit-lens-attention-viewer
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

## Chat with Qwen3

A second page, with a server of its own, for watching a newer model that reasons before it answers:

```
.venv\Scripts\python.exe chat.py
```

Then open <http://127.0.0.1:8766>. The first start downloads [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) (about 8 GB). It is meant for an NVIDIA GPU, with the GPU build of PyTorch (see [Setup](#setup)). It has only been run on an RTX 4090 with 24 GB: the model alone takes about 8 GB, and tracing the longest replies takes about 19 GB. Cards with less memory are untested. If memory runs short, close the other viewer.

- **Chat**: Markdown and LaTeX in replies are drawn. HTML stays text and images become links, so a reply cannot run or load anything. A formula with a command `markdown.js` does not know stays as source.
- **Timeline**: every token of the reply, thinking included, with what else the model could have said and the layer where the choice formed. Play it back, or step through it. The selected token is marked in the chat; inside a formula, the whole formula is.
- **Neurons**: the 120 neurons with the most influence on the selected token, by token and layer, and how they feed each other. No transcoders are needed. Play beside this view waits for the neurons of each token, then rests on them for 2 seconds.

![A chat where Qwen3 solves a quadratic equation, with the formulas drawn. Beside it, the timeline shows one bar per token, the other tokens it could have picked for "frac", and that the choice formed from layer 25 on.](docs/chat-timeline.png)

*The selected token, `frac`, is part of the marked formula.*

Selecting a neuron shows the words it pushes up and down, which follow from the model's weights. To also see what triggers it, build a dictionary once. This downloads 268 MB of text and takes about 5 minutes on an RTX 4090:

```
uv pip install pyarrow
.venv\Scripts\python.exe prepare_chat.py
```

It keeps the five places in 3 million tokens where each neuron was most positive, and the five where it was most negative. The text is a third each of [web pages, code and papers](https://huggingface.co/datasets/NeelNanda/pile-10k), [conversations](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) and [step-by-step reasoning](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k), nearly all in English. The strongest examples show a neuron at its extreme, so what it does at ordinary strength can differ.

![The neurons behind "Paris" in "The capital of France is Paris", by token and layer. The selected neuron pushes up city names such as Manila, Chicago and London, pushes down words for town and village, and is triggered by text about cities.](docs/chat-neurons.png)

*One of the neurons behind "Paris": it pushes city names up and words for towns and villages down.*

### Collecting data without the page

`POST /api/collect` answers a list of prompts and streams the results as JSON lines, ready to save to a file:

```
curl.exe -N http://127.0.0.1:8766/api/collect -d "@prompts.json" -o results.jsonl
```

where `prompts.json` is, for example:

```json
{"prompts": ["What is 17 + 25?", "Is 91 prime?"], "thinking": false, "seed": 1, "trace": "answer"}
```

| Field | Default | Meaning |
|---|---|---|
| `prompts` | required | Texts, or conversations as lists of `{"role": "user" or "assistant", "content": "..."}` |
| `thinking` | `true` | Let the model reason first |
| `sample` | `true` | `false` always takes the most likely token |
| `seed` | none | Makes the sampled replies repeatable on the same computer |
| `max_tokens` | `2048` | Longest reply, thinking included |
| `trace` | `"none"` | Tokens to find the neurons of: `"answer"`, `"all"`, or a list of token numbers starting at 0 |

Each prompt gives one line with the reply and, per token, what the timeline shows (`p`, `chance`, `rank`, `top`, `lens`, `settled`). Every traced token follows on a line of its own, with its neurons, links and trigger examples. A token that cannot be traced gives a line with `error`. The last line is `{"finished": 2}`; without it the run was cut short. Expect about 1 second and 125 kB per trace after a short prompt, and up to 20 seconds after a long one. The page stays usable meanwhile.

How far to trust the neurons, measured by removing them one at a time from the real model on three prompts (`tests/check_neurons.py real`):

- Removing a drawn neuron moved the answer's score by 0.7 to 0.9 on average, removing a random one by less than 0.01. The direction was as predicted for 92 to 99% of them, and the rank correlation with the real effect was 0.61 to 0.75.
- For the 150 strongest links the direction was right for 81 to 91%. Links are approximate: attention is held fixed and each neuron is replaced by its slope.
- The drawn neurons hold only 1 to 2% of the estimated influence of all neurons. Qwen3 spreads its work over hundreds of thousands of them, and a single one often does unrelated jobs, so this is less readable than the attribution graphs above.

Tracing takes about 1 second for a short chat and 20 for 2,048 tokens, the most it accepts.

## Options

| Environment variable | Default | Meaning |
|---|---|---|
| `LENS_MODEL` | `openai-community/gpt2` | Hugging Face model id. Only GPT-2 small has been tested. |
| `LENS_PORT` | `8765` | Port the server listens on. |
| `LENS_CHAT_MODEL` | `Qwen/Qwen3-4B` | Model for `chat.py`. Only Qwen3 works, and only 4B has been tested. |
| `LENS_CHAT_PORT` | `8766` | Port `chat.py` listens on. |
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
.venv\Scripts\python.exe tests\check_neurons.py real
node tests\check_markdown.js
```

The first checks the arithmetic against PyTorch's autograd, the second makes the measurements above. The third does both for the Qwen3 page; without `real` it only checks the arithmetic, in seconds and without a download. The last one checks how replies are drawn and needs Node.js. `tests/compare_circuit_tracer.py` compares whole graphs with the [circuit-tracer](https://github.com/decoderesearch/circuit-tracer) package and needs its own environment, described at the top of the file. It has not been run on the current version.

## Files

- `server.py`: loads the model and serves the page and a small JSON API.
- `attribution.py`: computes and prunes the attribution graphs.
- `prepare.py`: the one-time setup for them.
- `index.html`, `graph.js`: the front end, with no build step and no external scripts.
- `chat.py`, `neurons.py`, `chat.html`, `chat.js`, `markdown.js`: the Qwen3 page, its neuron tracing and its front end.
- `prepare_chat.py`: finds what triggers each Qwen3 neuron.
- `docs/`: the screenshots in this file.
- `tests/`: the checks described above.

## AI disclosure

This project was built with [Claude Code](https://claude.com/claude-code), using Anthropic's Claude models. Claude wrote the code, the tests and this README, and ran the measurements quoted here. The repository owner decided what to build and gave feedback along the way.

The measurements can be repeated with the scripts in `tests/`. Even so, treat this as an experimental tool, not as reviewed research software, and check anything you want to rely on.

## License

[MIT](LICENSE). It covers the code in this repository. The models, transcoders, feature descriptions and texts are downloaded from their own sources and keep their own licenses.
