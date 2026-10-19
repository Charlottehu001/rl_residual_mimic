"""Run official SAM 3D Objects inference on a 16 GB GPU by stage-wise offload.

Only *where* weights live changes: every network is loaded on CPU and moved to
the GPU just for the pipeline stage that uses it, then moved back. No network
math, weights, sampler steps, or seeds are changed. Official code is imported
unmodified from tools/sam-3d-objects (commit recorded in run reports).

Usage (from tools/sam-3d-objects, with tools/sam3d_env python):
    from sam3d_lowvram import load_lowvram_inference
    inf = load_lowvram_inference("checkpoints/hf/pipeline.yaml")
    out = inf(image_rgb, mask, seed=42)
"""
import functools
import sys

import torch

sys.path.append("notebook")
from inference import Inference  # noqa: E402  (official notebook API)
from sam3d_objects.pipeline import inference_pipeline as _ip  # noqa: E402

_orig_load = _ip.InferencePipeline.instantiate_and_load_from_pretrained


def _load_on_cpu(self, config, ckpt_path, state_dict_fn=None, state_dict_key="state_dict", device="cuda"):
    model = _orig_load(self, config, ckpt_path, state_dict_fn=state_dict_fn,
                       state_dict_key=state_dict_key, device="cpu")
    return model


def _modules(pipe, names):
    mods = []
    for n in names:
        if n in pipe.models:
            mods.append(pipe.models[n])
        elif n in pipe.condition_embedders:
            m = pipe.condition_embedders[n]
            if isinstance(m, torch.nn.Module):
                mods.append(m)
        elif n == "depth_model":
            m = pipe.depth_model
            mods.append(m.model if hasattr(m, "model") else m)
    return [m for m in mods if isinstance(m, torch.nn.Module)]


def _on_gpu(pipe, method_name, names):
    orig = getattr(pipe, method_name)

    @functools.wraps(orig)
    def wrapped(*args, **kwargs):
        mods = _modules(pipe, names)
        for m in mods:
            m.to("cuda")
        try:
            return orig(*args, **kwargs)
        finally:
            for m in mods:
                m.to("cpu")
            torch.cuda.empty_cache()

    setattr(pipe, method_name, wrapped)


STAGES = {
    "compute_pointmap": ["depth_model"],
    "sample_sparse_structure": ["ss_generator", "ss_decoder", "ss_condition_embedder"],
    "sample_slat": ["slat_generator", "slat_condition_embedder"],
    "decode_slat": ["slat_decoder_mesh", "slat_decoder_gs", "slat_decoder_gs_4"],
}


def load_lowvram_inference(config_path):
    _ip.InferencePipeline.instantiate_and_load_from_pretrained = _load_on_cpu
    try:
        inf = Inference(config_path, compile=False)
    finally:
        _ip.InferencePipeline.instantiate_and_load_from_pretrained = _orig_load
    pipe = inf._pipeline
    # Depth model and condition embedders are built outside the patched loader.
    for m in _modules(pipe, ["depth_model", "ss_condition_embedder", "slat_condition_embedder"]):
        m.to("cpu")
    torch.cuda.empty_cache()
    for method, names in STAGES.items():
        _on_gpu(pipe, method, names)
    return inf
