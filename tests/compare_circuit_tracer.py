"""Compare attribution.py with the reference implementation, circuit-tracer.

The viewer does not depend on circuit-tracer (it pulls in TransformerLens and
about 70 other packages), so this check runs in an environment of its own:

    uv venv ct-env --python 3.13
    uv pip install -p ct-env torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install -p ct-env circuit-tracer
    ct-env/Scripts/python.exe tests/compare_circuit_tracer.py

Both implementations get the same GPT-2 weights, the same transcoders and the
same token ids. The script compares the active features, the output tokens,
every edge of the unpruned graph, the two graph scores and the pruned graph.
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import attribution  # noqa: E402
from circuit_tracer import ReplacementModel, attribute  # noqa: E402
from circuit_tracer.graph import compute_graph_scores, prune_graph  # noqa: E402
from circuit_tracer.transcoder.single_layer_transcoder import SingleLayerTranscoder, TranscoderSet  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

attribution.DEVICE = "cpu"     # both implementations run on the CPU here
MODEL = "openai-community/gpt2"
PROMPTS = [
    "Michael Jordan plays the sport of",
    "The Eiffel Tower is located in the city of",
    "When Mary and John went to the store, John gave a drink to",
    "The capital of the country where the Colosseum stands is",
]

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
hf = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True).eval()
tracer = attribution.Tracer(hf)
tracer.load()

# The same transcoder weights, in circuit-tracer's layout (its encoder is [features, d_model]).
cpu = torch.device("cpu")
transcoders = {}
for layer, tc in enumerate(tracer.transcoders):
    t = SingleLayerTranscoder(768, attribution.N_FEATURES, F.relu, layer, device=cpu, dtype=torch.float32)
    with torch.no_grad():
        t.W_enc.copy_(tc.W_enc.T)
        t.W_dec.copy_(tc.W_dec)
        t.b_enc.copy_(tc.b_enc)
        t.b_dec.copy_(tc.b_dec)
    transcoders[layer] = t
tset = TranscoderSet(transcoders, feature_input_hook="ln2.hook_normalized", feature_output_hook="hook_mlp_out",
                     scan_name="gpt2-small-dunefsky-chlenski")
reference = ReplacementModel.from_pretrained_and_transcoders(
    "gpt2", tset, backend="transformerlens", device=cpu, dtype=torch.float32, hf_model=hf, tokenizer=tok)

failures = []


def check(name, value, limit):
    ok = value <= limit
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {value:.3g} (limit {limit:g})")
    if not ok:
        failures.append(name)


def compare(prompt, cap=None, batch=512):
    ids = torch.tensor([tok.bos_token_id] + tok(prompt)["input_ids"])
    t0 = time.time()
    mine = tracer.trace(ids, max_features=cap or 10 ** 9, batch_size=batch)
    t1 = time.time()
    graph = attribute(ids, reference, max_n_logits=10, desired_logit_prob=0.95, batch_size=batch, max_feature_nodes=cap)
    t2 = time.time()
    print(f"\n{prompt!r}{f' (at most {cap} features)' if cap else ''}: {len(ids)} tokens; "
          f"this viewer {t1 - t0:.1f} s, circuit-tracer {t2 - t1:.1f} s")

    theirs = graph.active_features[graph.selected_features]
    ours = torch.stack([mine.feat_layer, mine.feat_pos, mine.feat_idx], 1)
    all_ours = torch.stack(mine.active[:3], 1)
    check("active features differ", float(all_ours.shape != graph.active_features.shape or (all_ours != graph.active_features).any()), 0)
    check("activations, max difference (they range up to %.0f)" % float(graph.activation_values.max()),
          float((mine.active[3] - graph.activation_values).abs().max()), 1e-4)
    check("output tokens differ", float([int(t[1]) for t in graph.logit_targets] != mine.logit_ids.tolist()), 0)
    check("output probabilities, max difference", float((graph.logit_probabilities - mine.logit_probs).abs().max()), 1e-5)

    A, R = mine.adjacency, graph.adjacency_matrix
    if cap:
        a = {tuple(r) for r in ours.tolist()}
        b = {tuple(r) for r in theirs.tolist()}
        print(f"  traced features: {len(a)} here, {len(b)} there, {len(a & b)} in common")
        check("traced feature sets differ (share not in common)", 1 - len(a & b) / max(len(a | b), 1), 0.02)
        # Compare the edges among the features both traced (plus errors, tokens, logits).
        common = sorted(a & b)
        pa = {k: i for i, k in enumerate(map(tuple, ours.tolist()))}
        pb = {k: i for i, k in enumerate(map(tuple, theirs.tolist()))}
        rest_a = torch.arange(len(ours), A.shape[0])
        rest_b = torch.arange(len(theirs), R.shape[0])
        ia = torch.cat([torch.tensor([pa[k] for k in common], dtype=torch.long), rest_a])
        ib = torch.cat([torch.tensor([pb[k] for k in common], dtype=torch.long), rest_b])
        A, R = A[ia][:, ia], R[ib][:, ib]
    else:
        check("traced features differ", float(ours.shape != theirs.shape or (ours != theirs).any()), 0)
    check("graph size differs", float(A.shape != R.shape), 0)
    scale = float(R.abs().max())
    diff = (A - R).abs()
    check("edges, max difference relative to the largest edge", float(diff.max()) / scale, 1e-4)
    big = R.abs() > 1e-3 * scale
    check("edges above 0.1% of the largest, max relative difference", float((diff[big] / R[big].abs()).max()), 1e-2)
    print(f"  {A.shape[0]} nodes, {int((R != 0).sum())} non-zero edges, largest {scale:.3f}, "
          f"mean |edge| difference {float(diff.mean()):.2e}")
    if cap:
        return

    ref_scores, my_scores = compute_graph_scores(graph), attribution.graph_scores(mine)
    check("replacement score difference", abs(ref_scores[0] - my_scores[0]), 1e-4)
    check("completeness score difference", abs(ref_scores[1] - my_scores[1]), 1e-4)
    print("  replacement and completeness: %.4f, %.4f here; %.4f, %.4f there" % (*my_scores, *ref_scores))

    for node_t, edge_t in ((0.8, 0.98), (0.6, 0.9), (0.95, 0.99)):
        ref = prune_graph(graph, node_t, edge_t)
        index, edge_mask, influence = attribution.prune(mine, node_t, edge_t)
        # circuit-tracer keeps a node in its mask only if it survives; its edge mask is zero elsewhere.
        ref_nodes = set(ref.node_mask.nonzero().squeeze(1).tolist())
        my_nodes = set(index.tolist())
        ref_edges = {(int(a), int(b)) for a, b in ref.edge_mask.nonzero().tolist()}
        tgt, srcs = edge_mask.nonzero(as_tuple=True)
        my_edges = set(zip(index[tgt].tolist(), index[srcs].tolist()))
        print(f"  pruned at {node_t}/{edge_t}: {len(my_nodes)} nodes and {len(my_edges)} edges here, "
              f"{len(ref_nodes)} and {len(ref_edges)} there")
        check(f"pruned nodes at {node_t}/{edge_t}, share that differ", len(my_nodes ^ ref_nodes) / max(len(ref_nodes), 1), 0.005)
        check(f"pruned edges at {node_t}/{edge_t}, share that differ", len(my_edges ^ ref_edges) / max(len(ref_edges), 1), 0.005)


for p in PROMPTS:
    compare(p)
compare(PROMPTS[1], cap=1500)
compare(PROMPTS[2], cap=3000, batch=256)

print("\n" + ("ALL COMPARISONS PASSED" if not failures else f"{len(failures)} COMPARISON(S) FAILED: {failures}"))
sys.exit(1 if failures else 0)
