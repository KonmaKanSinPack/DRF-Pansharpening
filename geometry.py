"""Measure path length/chord and turning angles for posterior-mean trajectories."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import Scenes, SENSORS
from drf import conditioning, load_model, mean_trajectory


def measure(states):
    first = next(states).double()
    previous = first
    previous_delta = None
    angles = []
    length = 0.
    for state in states:
        current = state.double()
        delta = (current - previous).flatten()
        distance = delta.norm().item()
        length += distance
        if previous_delta is not None:
            denom = previous_delta.norm().item() * distance
            if denom > 0:
                cos = (previous_delta @ delta / denom).clamp(-1., 1.)
                angles.append(torch.rad2deg(cos.acos()).item())
        previous, previous_delta = current, delta
    chord = (previous - first).norm().item()
    if not angles or chord == 0:
        raise ValueError("Geometry is undefined for this degenerate trajectory.")
    return {"path_to_chord": length / chord, "mean_turn_deg": sum(angles) / len(angles),
            "max_turn_deg": max(angles)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", choices=SENSORS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261025)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("turning angles require at least two steps")
    model = load_model(args.sensor, args.weights, args.device)
    torch.manual_seed(args.seed)
    rows = []
    for batch in DataLoader(Scenes(args.data, args.sensor), batch_size=1):
        lms, pan, wave = (batch[k].to(args.device) for k in ("lms", "pan", "wave"))
        rows.append(measure(mean_trajectory(model, lms, conditioning(lms, pan, wave), args.steps)))
    means = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump({"sensor": args.sensor, "steps": args.steps, "seed": args.seed,
                   "mean_over_scenes": means, "per_scene": rows}, handle, indent=2)
    print(means)


if __name__ == "__main__":
    main()
