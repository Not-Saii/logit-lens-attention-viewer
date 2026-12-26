# Logit lens and attention viewer

A small local web app for looking inside a language model. Type a prompt and it shows:

- **Next token**: the ten most likely continuations. Selecting one adds it to the prompt, so you can step through generation a token at a time.
- **Logit lens**: every layer's best guess for the next token at every position, shaded by probability.
- **Attention**: a thumbnail of every attention head's pattern, and a full heatmap for the head you pick.

It runs GPT-2 small (`openai-community/gpt2`) on the CPU through Hugging Face `transformers`. Nothing leaves your machine once the model is cached.

## Setup

Tested with Python 3.13 on Windows. Needs [uv](https://docs.astral.sh/uv/), or use `pip` in a virtual environment instead.

```
uv venv
uv pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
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

Prompts are cut to the first 64 tokens so the attention grids stay readable.

## Files

- `server.py`: loads the model and serves the page and a small JSON API.
- `index.html`: the whole front end, with no build step and no external scripts.
