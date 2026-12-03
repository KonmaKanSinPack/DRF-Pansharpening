"""Fuse multispectral and PAN images using one network evaluation per image."""
import argparse
from pathlib import Path

import h5py
import torch
from torch.utils.data import DataLoader

from data import Scenes, SENSORS
from drf import conditioning, load_model, one_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", choices=SENSORS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261024)
    args = parser.parse_args()
    scenes = Scenes(args.data, args.sensor)
    model = load_model(args.sensor, args.weights, args.device)
    torch.manual_seed(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.out, "x") as output:
        output.attrs.update(sensor=args.sensor, scale=scenes.scale, nfe=1, seed=args.seed)
        for i, batch in enumerate(DataLoader(scenes, batch_size=1)):
            lms, pan, wave = (batch[k].to(args.device) for k in ("lms", "pan", "wave"))
            fused = one_step(model, lms, conditioning(lms, pan, wave))
            if i == 0:
                result = output.create_dataset("sr", (len(scenes), *fused.shape[1:]), dtype="f4")
            result[i] = fused[0].cpu().numpy() * scenes.scale


if __name__ == "__main__":
    main()
