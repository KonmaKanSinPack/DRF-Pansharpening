"""LRMS-anchored residual diffusion and the WV3/GF2/QB network configuration."""
import math
from pathlib import Path

import torch
from torch.nn import functional as F


def build_model(bands):
    try:
        from _upstream.sr3_dwt import UNetSR3, ResnetBlocWithAttn
    except ModuleNotFoundError as error:
        if error.name in {"_upstream", "_upstream.sr3_dwt"}:
            raise RuntimeError("Run python prepare_backbone.py first.") from error
        raise
    width = 64
    model = UNetSR3(in_channel=bands, out_channel=bands, lms_channel=bands,
                    pan_channel=1, inner_channel=width, norm_groups=1,
                    channel_mults=(1, 2, 2, 4), attn_res=(8,), dropout=0.2,
                    image_size=64, self_condition=True)
    # The first encoder block receives [self-condition, noisy LMS] and [LMS, PAN].
    model.downs[0] = ResnetBlocWithAttn(2 * bands, width, cond_dim=bands + 1,
        noise_level_emb_dim=width, norm_groups=1, dropout=0.2, with_attn=False, encoder=True)
    return model


def load_model(sensor, weights: Path, device):
    from data import SENSORS
    model = build_model(SENSORS[sensor][0]).to(device)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def cosine_eta(steps, device):
    if steps < 1:
        raise ValueError("steps must be positive")
    grid = torch.arange(steps + 1, dtype=torch.float64) / steps
    power = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
    beta = (1 - power[1:] / power[:-1]).clamp(max=0.999)
    return (1 - (1 - beta).cumprod(0)).to(device=device, dtype=torch.float32)


def conditioning(lms, pan, wave):
    details = F.interpolate(wave, lms.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat((lms, pan, details), dim=1)


@torch.no_grad()
def one_step(model, lms, cond, noise=None):
    """One network call at local label 0, one residual addition and clipping."""
    if noise is None:
        noise = torch.randn_like(lms)
    labels = torch.zeros(len(lms), dtype=torch.long, device=lms.device)
    residual = model(lms + math.sqrt(0.999) * noise, labels, cond, self_cond=lms)
    return (lms + residual).clamp(0, 1)


@torch.no_grad()
def mean_trajectory(model, lms, cond, steps, noise=None):
    """Yield image-space states, starting from the noisy anchor."""
    eta = cosine_eta(steps, lms.device)
    noise = torch.randn_like(lms) if noise is None else noise
    residual = eta[-1].sqrt() * noise
    self_cond = lms
    yield lms + residual
    for index in reversed(range(steps)):
        labels = torch.full((len(lms),), index, dtype=torch.long, device=lms.device)
        estimate = model(lms + residual, labels, cond, self_cond=self_cond)
        clean = (lms + estimate).clamp(0, 1) - lms
        previous = eta[index - 1] if index else 0.0
        residual = previous / eta[index] * residual + (1 - previous / eta[index]) * clean
        self_cond = residual
        yield lms + residual
