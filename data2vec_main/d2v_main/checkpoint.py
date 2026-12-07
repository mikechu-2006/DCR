"""Checkpoint helpers for expanding the conv1 input channels (8 -> C).

The only tensor shape that changes when the front-end gains attribute channels
is conv.conv1.weight: [hidden, in_channels, k].  The projection is
function-preserving if the new input-column weights are zero, so a continued
pretraining run from an 8-channel checkpoint starts bit-identical to the old
model (data2vec_main/README.md, route-B notes; ControlNet zero-conv style).

EMA needs no special handling: EMAState holds a master copy of the
TransformerStack only, and the conv is a single module shared by the student
and the EMA teacher (model.py::_features).

Also provides infer_in_channels(), which lets extract / E1 / score-only paths
recover the channel count from a checkpoint instead of guessing from a YAML.
"""
from __future__ import annotations

import copy

import torch


def infer_in_channels(ckpt_or_state: dict) -> int:
    """Return the conv1 input-channel count recorded by a checkpoint or state dict."""
    sd = ckpt_or_state.get("model", ckpt_or_state) if isinstance(ckpt_or_state, dict) else ckpt_or_state
    key = "conv.conv1.weight"
    if key in sd:
        return int(sd[key].shape[1])
    cfg = ckpt_or_state.get("cfg") if isinstance(ckpt_or_state, dict) else None
    if cfg:
        return int(cfg["model"]["in_channels"])
    raise KeyError("cannot infer in_channels: no conv.conv1.weight and no ckpt cfg")


def expand_model_state(sd: dict, new_in: int) -> dict:
    """Zero-init new input columns of conv1 (function-preserving at step 0)."""
    sd = dict(sd)
    key = "conv.conv1.weight"
    if key not in sd:
        raise KeyError(key)
    w = sd[key]
    old_in = int(w.shape[1])
    if new_in == old_in:
        return sd
    if new_in < old_in:
        raise ValueError("cannot shrink conv1: %d -> %d" % (old_in, new_in))
    nw = torch.zeros((w.shape[0], int(new_in), w.shape[2]), dtype=w.dtype, device=w.device)
    nw[:, :old_in] = w
    sd[key] = nw
    return sd


def expand_train_ckpt(ckpt: dict, new_in: int) -> dict:
    """Expand model state and AdamW moments of conv1.weight; keep step/other state."""
    ckpt = copy.copy(ckpt)
    sd = ckpt["model"]
    key = "conv.conv1.weight"
    if key not in sd:
        raise KeyError(key)
    old_shape = tuple(sd[key].shape)
    old_in = int(old_shape[1])
    if new_in == old_in:
        return ckpt
    if new_in < old_in:
        raise ValueError("cannot shrink conv1: %d -> %d" % (old_in, new_in))
    ckpt["model"] = expand_model_state(sd, new_in)
    new_shape = (old_shape[0], int(new_in), old_shape[2])
    opt = ckpt.get("optimizer")
    if isinstance(opt, dict) and "state" in opt:
        for pid, st in list(opt["state"].items()):
            if not isinstance(st, dict):
                continue
            for k in ("exp_avg", "exp_avg_sq"):
                v = st.get(k)
                if isinstance(v, torch.Tensor) and tuple(v.shape) == old_shape:
                    nz = torch.zeros(new_shape, dtype=v.dtype, device=v.device)
                    nz[:, :old_in] = v
                    st[k] = nz
    cfg = ckpt.get("cfg")
    if isinstance(cfg, dict):
        cfg.setdefault("model", {})["in_channels"] = int(new_in)
    return ckpt


def _stem_in_channels(model) -> int:
    """Input channels of the stem, for both the conv and the patch front-end."""
    conv = model.conv
    if hasattr(conv, "in_channels"):
        return int(conv.in_channels)
    return int(conv.conv1.in_channels)


def load_module_state(module, state: dict | None, name: str = "module") -> None:
    """Strict load of an auxiliary module (level-2 cross-window / ext skip).

    A plain load_state_dict failure on a 6 M-parameter module is unreadable, so
    report the shapes that differ.  This is what the hierarchical checkpoints
    need: level 1 keeps using load_model_state_expanded, while the level-2 and
    ext tensors are separate keys in the same checkpoint.
    """
    if state is None:
        raise KeyError("%s: missing state in checkpoint" % name)
    own = module.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    bad = [k for k in own if k in state and tuple(state[k].shape) != tuple(own[k].shape)]
    if missing or unexpected or bad:
        raise RuntimeError(
            "%s state mismatch: missing=%s unexpected=%s shape=%s"
            % (name, missing[:6], unexpected[:6],
               [(k, tuple(state[k].shape), tuple(own[k].shape)) for k in bad[:6]]))
    module.load_state_dict(state, strict=True)


def load_model_state_expanded(model, ckpt: dict, expand: bool = True) -> dict:
    """Load ckpt['model'] into model, optionally expanding conv1 channels.

    Returns a small info dict: old_in, new_in, expanded.
    """
    sd = ckpt.get("model", ckpt)
    new_in = _stem_in_channels(model)
    if "conv.conv1.weight" not in sd:
        # Patch/linear stem: there is no conv1 to expand; keys must match.
        model.load_state_dict(sd, strict=True)
        return {"old_in": new_in, "new_in": new_in, "expanded": False}
    old_in = int(sd["conv.conv1.weight"].shape[1])
    if old_in != new_in:
        if not expand:
            raise RuntimeError(
                "checkpoint in_channels=%d but model expects %d; pass --expand-channels"
                % (old_in, new_in))
        sd = expand_model_state(sd, new_in)
    model.load_state_dict(sd, strict=True)
    return {"old_in": old_in, "new_in": new_in, "expanded": old_in != new_in}

# ---------------------------------------------------------------------------
# Backbone-only transport for the pretraining-objective ablation.
#
# RECON and D2V must start from one shared random conv+student (+mask_emb); the
# teacher, student_head and (for RECON) the recon head are objective-specific
# and are never transferred.  The loader is strict: a key mismatch is an error,
# not a silent partial load.
# ---------------------------------------------------------------------------

def backbone_state_dict(sd: dict, with_mask_emb: bool = True) -> dict:
    keep = {k: v for k, v in sd.items() if k.startswith(("conv.", "student."))}
    if with_mask_emb and "mask_emb" in sd:
        keep["mask_emb"] = sd["mask_emb"]
    return keep


def _model_backbone_keys(model, with_mask_emb: bool) -> dict:
    sd = model.state_dict()
    keep = {k: v for k, v in sd.items() if k.startswith(("conv.", "student."))}
    if with_mask_emb and "mask_emb" in sd:
        keep["mask_emb"] = sd["mask_emb"]
    return keep


def load_backbone_strict(model, ckpt_or_state: dict, with_mask_emb: bool = True) -> dict:
    """Strictly load conv.*/student.*(+mask_emb) into model; reset the teacher."""
    sd = ckpt_or_state.get("model", ckpt_or_state)
    if not isinstance(sd, dict):
        raise TypeError("load_backbone_strict expects a state dict or {'model': sd}")
    own = _model_backbone_keys(model, with_mask_emb)
    keep = backbone_state_dict(sd, with_mask_emb)
    missing = sorted(k for k in own if k not in keep)
    # Anything beyond conv./student./mask_emb means the caller handed us a
    # full training checkpoint (teacher, student_head, recon_head) instead of
    # the shared backbone init; refuse instead of silently dropping it.
    unexpected = sorted(k for k in sd
                        if not (k.startswith(("conv.", "student.")) or k == "mask_emb"))
    bad = sorted((k, tuple(keep[k].shape), tuple(own[k].shape))
                 for k in own if k in keep and tuple(keep[k].shape) != tuple(own[k].shape))
    if missing or unexpected or bad:
        raise RuntimeError(
            "backbone state mismatch: missing=%s unexpected=%s shape=%s"
            % (missing[:8], unexpected[:8], bad[:4]))
    model.load_state_dict({k: v for k, v in keep.items()}, strict=False)
    if getattr(model, "teacher", None) is not None:
        model.reset_teacher()
    return {"n_keys": len(keep), "with_mask_emb": bool(with_mask_emb and "mask_emb" in keep)}


def save_backbone(model, path, extra: dict | None = None) -> dict:
    """Save only conv.*/student.* so downstream arms cannot pick up the objective."""
    payload = {"model": {k: v.detach().cpu()
                         for k, v in model.state_dict().items()
                         if k.startswith(("conv.", "student."))}}
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return {"keys": len(payload["model"]), "path": str(path)}
