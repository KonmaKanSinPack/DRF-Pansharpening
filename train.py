"""Train a sensor-specific DRF network and save EMA weights for inference."""
import argparse
import random
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data import Scenes, SENSORS
from drf import build_model, conditioning, cosine_eta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", choices=SENSORS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New checkpoint directory")
    parser.add_argument("--updates", type=int, default=70000)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261024)
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.microbatch, args.save_every) < 1:
        parser.error("updates, batch-size, microbatch and save-every must be positive")
    scenes = Scenes(args.data, args.sensor, require_gt=True)
    args.out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_model(scenes.bands).to(args.device).train()
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    eta = cosine_eta(500, args.device)
    loader = DataLoader(scenes, batch_size=args.batch_size, shuffle=True)
    stream = iter(loader)
    for step in range(1, args.updates + 1):
        try:
            batch = next(stream)
        except StopIteration:
            stream = iter(loader)
            batch = next(stream)
        lms, pan, wave, gt = (batch[k].to(args.device) for k in ("lms", "pan", "wave", "gt"))
        cond = conditioning(lms, pan, wave)
        target = gt - lms
        lower, upper = target.amin(), target.amax()
        t = torch.randint(500, (len(lms),), device=lms.device)
        level = eta[t, None, None, None]
        noisy = lms + (1 - level) * target + level.sqrt() * torch.randn_like(target)
        self_condition = random.random() < 0.5
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.
        for start in range(0, len(lms), args.microbatch):
            sl = slice(start, start + args.microbatch)
            args_net = noisy[sl], t[sl], cond[sl]
            hint = None
            if self_condition:
                with torch.no_grad():
                    hint = model(*args_net)
            pred = model(*args_net, self_cond=hint)
            penalty = ((pred - upper).relu() + (lower - pred).relu()).mean()
            loss = (F.mse_loss(pred, target[sl]) + 10000 * penalty) * len(pred) / len(lms)
            loss.backward()
            loss_sum += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.003, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for avg, param in zip(ema.parameters(), model.parameters()):
                if step <= 20001:
                    avg.copy_(param)
                else:
                    avg.lerp_(param, 0.005)
        if step == 1 or step % 100 == 0:
            print(f"update {step}: loss={loss_sum:.6f}", flush=True)
        if step % args.save_every == 0 or step == args.updates:
            target_path = args.out / f"ema_{step}.pt"
            tmp = target_path.with_suffix(".tmp")
            torch.save(ema.state_dict(), tmp)
            tmp.replace(target_path)


if __name__ == "__main__":
    main()
