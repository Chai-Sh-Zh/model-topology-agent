"""Cross-check a ViT audit against a random CPU forward, offline.

Run from the repository root with torch 2.8.0+cpu and transformers 4.57.3
    python tests/vit_runtime.py out/vit-base-patch16-224.audit.json -o out/vit-runtime.json

No project modules, model repository code, or pretrained weights are loaded.
"""
import argparse
from collections import deque
from hashlib import sha256
from itertools import pairwise
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from torch.overrides import TorchFunctionMode
import transformers
from transformers import ViTConfig, ViTForImageClassification


COMMIT = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"
SEED = 224


class ForwardTrace(TorchFunctionMode):
    """Keep tensor objects alive so connections can be checked by identity."""
    def __init__(self, model, graphs):
        self.calls = deque()
        params = dict(model.named_parameters())
        self.owners = {
            (g["id"], n["id"]): {id(params[name]) for name in n["parameters"]}
            for g in graphs.values() for n in g["nodes"] if n["parameters"]
        }

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        output = func(*args, **kwargs)
        if isinstance(output, torch.Tensor):
            self.calls.append((func.__name__, args, kwargs, output))
        return output

    def take(self, op, *inputs, owner=None):
        actual, args, kwargs, result = self.calls.popleft()
        assert actual == op, f"Expected {op}, observed {actual}"
        operands = args[0] if op == "cat" else args
        for i, value in enumerate(inputs):
            assert operands[i] is value, f"{op} received an unexpected tensor at input {i}"
        # Match real parameter identities, including LayerNorm keyword arguments.
        observed = {id(t) for t in (*args, *kwargs.values()) if isinstance(t, torch.nn.Parameter)}
        if observed or owner:
            assert owner and self.owners.pop(owner) == observed, (op, owner)
        if op == "mul":
            assert args[1] == 0.125
        elif op == "softmax":
            assert kwargs["dim"] == -1
        elif op == "dropout":
            assert not kwargs["training"] and kwargs["p"] == 0
        elif op == "layer_norm":
            assert kwargs["eps"] == 1e-12
        return result


def check_parameters(model, header, graphs):
    params = dict(model.named_parameters())
    assert params.keys() == header["tensors"].keys()
    assert len(params) == header["tensor_count"] == 200
    assert sum(p.numel() for p in params.values()) == header["total_parameters"] == 86_567_656
    for name, p in params.items():
        stored = header["tensors"][name]
        assert list(p.shape) == stored["shape"], name
        assert p.dtype == torch.float32 and stored["dtype"] == "F32", name
    owners = [p for g in graphs.values() for n in g["nodes"] for p in n["parameters"]]
    assert sorted(owners) == sorted(params)


def check_edges(graph, expected):
    actual = {(e["source"], e["target"], e["kind"]) for e in graph["edges"]}
    assert len(actual) == len(graph["edges"]), graph["id"]
    assert actual == expected, (graph["id"], actual.symmetric_difference(expected))


def chain(*paths):
    return {(a, b, "activation") for path in paths for a, b in pairwise(path.split())}


def check_shapes(graph, values):
    declared = {n["id"]: n["shape"] for n in graph["nodes"]}
    assert declared.keys() == values.keys(), graph["id"]
    for key, value in values.items():
        shape = declared[key].replace("B", "1").replace(" ", "")
        assert json.loads(shape) == list(value.shape), (graph["id"], key, shape, value.shape)


def check_attention(trace, graph, x):
    take = trace.take
    values = {"input": x}
    # The eager implementation computes K, V and Q independently, in this order.
    for name in ("key", "value", "query"):
        prefix = name[0]
        projected = take("linear", x, owner=(graph["id"], prefix + "_proj"))
        split = take("view", projected)
        values[prefix + "_proj"] = projected
        values[prefix + "_reshape"] = split
        values[prefix + "_transpose"] = take("transpose", split)
    values["k_t"] = take("transpose", values["k_transpose"])
    values["score"] = take("matmul", values["q_transpose"], values["k_t"])
    values["scale"] = take("mul", values["score"])
    values["softmax"] = take("softmax", values["scale"])
    probs = take("to", values["softmax"])
    values["attn_dropout"] = take("dropout", probs)
    values["context"] = take("matmul", values["attn_dropout"], values["v_transpose"])
    values["transpose"] = take("transpose", values["context"])
    values["merge"] = take("reshape", take("contiguous", values["transpose"]))
    values["dense"] = take("linear", values["merge"], owner=(graph["id"], "dense"))
    values["output"] = values["dropout"] = take("dropout", values["dense"])
    check_edges(graph, chain("input q_proj q_reshape q_transpose",
                             "input k_proj k_reshape k_transpose k_t",
                             "input v_proj v_reshape v_transpose context",
                             "q_transpose score", "k_t score",
                             "score scale softmax attn_dropout context transpose merge dense dropout output"))
    check_shapes(graph, values)
    return values["output"]


def check_layer(trace, graphs, i, x):
    take = trace.take
    block = graphs[f"block_{i}"]
    ln1 = take("layer_norm", x, owner=(block["id"], "ln1"))
    attention = check_attention(trace, graphs[f"attention_{i}"], ln1)
    u = take("add", attention, x)
    ln2 = take("layer_norm", u, owner=(block["id"], "ln2"))
    fc1 = take("linear", ln2, owner=(f"mlp_{i}", "fc1"))
    gelu = take("gelu", fc1)
    fc2 = take("linear", gelu, owner=(f"mlp_{i}", "fc2"))
    mlp = take("dropout", fc2)
    y = take("add", mlp, u)
    check_edges(block, chain("input ln1 attention residual_1 ln2 mlp residual_2 output") | {
        ("input", "residual_1", "residual"), ("residual_1", "residual_2", "residual"),
    })
    check_edges(graphs[f"mlp_{i}"], chain("input fc1 gelu fc2 dropout output"))
    check_shapes(graphs[f"mlp_{i}"], dict(input=ln2, fc1=fc1, gelu=gelu, fc2=fc2, dropout=mlp, output=mlp))
    check_shapes(block, dict(input=x, ln1=ln1, attention=attention, residual_1=u,
                             ln2=ln2, mlp=mlp, residual_2=y, output=y))
    errors = [(u - (x + attention)).abs().max().item(), (y - (u + mlp)).abs().max().item()]
    assert errors == [0.0, 0.0], (i, errors)
    return y, errors


@torch.inference_mode()
def check_forward(model, graphs):
    pixels = torch.randn(1, 3, 224, 224)
    trace = ForwardTrace(model, graphs)
    with trace:
        result = model(pixel_values=pixels)
    count = len(trace.calls)
    take = trace.take
    embed = model.vit.embeddings
    projection = embed.patch_embeddings.projection
    assert projection.kernel_size == projection.stride == (16, 16)
    conv = take("conv2d", pixels, owner=("embeddings", "conv"))
    flat = take("flatten", conv)
    patches = take("transpose", flat)
    cls_token = take("expand", embed.cls_token, owner=("embeddings", "cls_token"))
    concat = take("cat", cls_token, patches)
    pos = take("add", concat, embed.position_embeddings, owner=("embeddings", "position_embedding"))
    tokens = take("dropout", pos)
    check_shapes(graphs["embeddings"], dict(input=pixels, conv=conv, flatten=flat, transpose=patches,
                 cls_token=cls_token, concat=concat, position_embedding=embed.position_embeddings,
                 position_add=pos, dropout=tokens, output=tokens))
    check_edges(graphs["embeddings"], chain("input conv flatten transpose concat position_add dropout output",
                                            "cls_token concat", "position_embedding position_add"))
    x = tokens
    errors = []
    for i in range(len(model.vit.encoder.layer)):
        x, residual_errors = check_layer(trace, graphs, i, x)
        errors.append(residual_errors)
    norm = take("layer_norm", x, owner=("root", "norm"))
    cls = take("__getitem__", norm)
    assert torch.equal(cls, norm[:, 0, :])
    logits = take("linear", cls, owner=("root", "classifier"))
    assert not trace.calls and not trace.owners
    assert logits is result.logits and torch.isfinite(logits).all()
    check_shapes(graphs["root"], dict(pixels=pixels, embeddings=tokens, encoder=x, norm=norm, cls=cls,
                                      classifier=logits, logits=result.logits))
    check_edges(graphs["root"], chain("pixels embeddings encoder norm cls classifier logits"))
    return {"observed_tensor_operations": count, "input_shape": list(pixels.shape),
            "token_shape": list(tokens.shape), "logits_shape": list(result.logits.shape),
            "layers": len(errors), "residual_max_abs_error_per_layer": errors}


def verify(audit):
    assert audit["validation_errors"] == []
    topology = audit["topology"]
    source = topology["model"]
    header = source["weight_index"]
    assert source["repo_id"] == "google/vit-base-patch16-224"
    assert source["commit"] == header["commit"] == COMMIT
    graphs = {g["id"]: g for g in topology["graphs"]}
    assert len(graphs) == len(topology["graphs"]) == 38
    cfg = source["config"]
    # Only use the target architecture's data fields with the local ViT class.
    fields = ("image_size", "patch_size", "num_channels", "num_hidden_layers", "hidden_size",
              "num_attention_heads", "intermediate_size", "hidden_act", "qkv_bias", "layer_norm_eps",
              "hidden_dropout_prob", "attention_probs_dropout_prob", "id2label")
    config = ViTConfig(**{k: cfg[k] for k in fields}, attn_implementation="eager")
    assert (config.num_hidden_layers, config.num_attention_heads, config.hidden_size,
            config.intermediate_size, config.num_labels) == (12, 12, 768, 3072, 1000)
    assert (config.image_size, config.patch_size, config.num_channels) == (224, 16, 3)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    model = ViTForImageClassification(config).eval()
    assert model.vit.pooler is None
    check_parameters(model, header, graphs)
    observations = check_forward(model, graphs)
    return {"status": "passed", "repo_id": source["repo_id"], "commit": COMMIT,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "mode": "offline CPU eval, eager attention, random weights and input",
            "seed": SEED, "pretrained_weights_loaded": False,
            "tensors_checked": header["tensor_count"], "parameters_checked": header["total_parameters"],
            "graphs_checked": len(graphs), "node_shapes_checked": sum(len(g["nodes"]) for g in graphs.values()),
            "edges_checked": sum(len(g["edges"]) for g in graphs.values()),
            **observations}


def main():
    if not __debug__:
        raise RuntimeError("This verifier requires Python assertions. Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", nargs="?", type=Path, default=Path("out/vit-base-patch16-224.audit.json"))
    parser.add_argument("-o", "--output", type=Path, default=Path("out/vit-runtime.json"))
    args = parser.parse_args()
    data = args.audit.read_bytes()
    report = verify(json.loads(data))
    report["audit_sha256"] = sha256(data).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Passed CPU verification for {report['layers']} ViT layers. Report saved to {args.output}")


if __name__ == "__main__":
    main()
