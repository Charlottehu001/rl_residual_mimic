"""Stage-wise GPU offload for ForeHOI on a shared 16 GB card (same idea as perception/sam3d_lowvram.py).

Only where weights live changes: networks are built on the CPU and each pipeline stage moves just the networks it
uses to the GPU and back. No network math, weights, sampler steps or seeds change.

    import perception.forehoi_lowvram as LV
    LV.patch_loader()                       # before build_full_pipeline
    pipeline, _ = build_full_pipeline(ckpt, 'cpu')
    LV.all_to_cpu(pipeline)
    with LV.on_gpu(pipeline, LV.STAGE['cond']): ...
"""
import contextlib

import torch

# networks per stage (names in pipeline.models / condition_embedders; 'depth_model' = MoGe)
SMALL = ['multiview_cond', 'ref_src_emb', 'mask_branch', 'raw_gate', 'pointmap_gate']
STAGE = dict(
    cond=['ss_condition_embedder', 'depth_model'] + SMALL,
    sample=['ss_generator'] + SMALL,
    decode=['ss_decoder'],
    slat=['slat_generator', 'slat_condition_embedder'],
    decode_slat=['slat_decoder_mesh', 'slat_decoder_gs', 'slat_decoder_gs_4'],
)


def patch_loader():
    from sam3d_objects.pipeline import inference_pipeline as ip
    orig = ip.InferencePipeline.instantiate_and_load_from_pretrained

    def load_cpu(self, config, ckpt_path, state_dict_fn=None, state_dict_key='state_dict', device='cuda'):
        m = orig(self, config, ckpt_path, state_dict_fn=state_dict_fn, state_dict_key=state_dict_key, device='cpu')
        torch.cuda.empty_cache()
        return m
    ip.InferencePipeline.instantiate_and_load_from_pretrained = load_cpu


def _mods(pipe, names):
    out = []
    for n in names:
        if n == 'depth_model':
            m = getattr(pipe, 'depth_model', None)
            m = getattr(m, 'model', m)
        else:
            m = pipe.models[n] if n in pipe.models else (pipe.condition_embedders[n] if n in pipe.condition_embedders else None)
        if isinstance(m, torch.nn.Module):
            out.append(m)
    return out


def all_to_cpu(pipe):
    for m in list(pipe.models.values()) + list(pipe.condition_embedders.values()) + _mods(pipe, ['depth_model']):
        if isinstance(m, torch.nn.Module):
            m.to('cpu')
    torch.cuda.empty_cache()
    print(f'[lowvram] after all_to_cpu: {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated', flush=True)


@contextlib.contextmanager
def on_gpu(pipe, names):
    mods = _mods(pipe, names)
    for m in mods:
        m.to('cuda')
    print(f'[lowvram] {names[0]}..: {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated after moving in', flush=True)
    try:
        yield
    finally:
        for m in mods:
            m.to('cpu')
        torch.cuda.empty_cache()


def per_view_moge(C):
    """MoGe on one view at a time (a ViT: every view is independent, so outputs are the same as the batched call)."""
    orig = C.moge_pointmap

    def chunked(depth_model, rgb):
        return torch.cat([orig(depth_model, rgb[i:i + 1]) for i in range(rgb.shape[0])], 0)
    C.moge_pointmap = chunked


def per_view_embedders(pipe):
    """Run the per-image condition embedders (DINO image / mask, pointmap) one view at a time.
    Each view is encoded independently (no cross-view ops inside these encoders), so the outputs are unchanged."""
    emb = pipe.models['ss_condition_embedder'] if 'ss_condition_embedder' in pipe.models else pipe.condition_embedders['ss_condition_embedder']
    for m in emb.module_list:
        orig = m.forward

        def chunked(x, *a, _orig=orig, **k):
            if not torch.is_tensor(x) or x.shape[0] <= 1:
                return _orig(x, *a, **k)
            outs = [_orig(x[i:i + 1], *a, **k) for i in range(x.shape[0])]
            return torch.cat(outs, 0) if torch.is_tensor(outs[0]) else outs
        m.forward = chunked
