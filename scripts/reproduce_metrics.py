"""Recompute paper statistics and plot inputs from the private row-level archive."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manuscript", action="store_true", help="also reconstruct all eight figures' input data")
    parser.add_argument("--critic-diagnostics", action="store_true", help="also score the frozen critic cohorts on CUDA")
    args = parser.parse_args()
    from folding_mechanism.evaluation.paper import recompute

    report = recompute(args.output)
    print(f"Main benchmark: {len(report['main_table']['w1'])} methods")
    for group, pair in report["pooled_blind_pairs"].items():
        print(group, pair["n"], pair["difference"], pair["sign_flip_p"])
    if args.manuscript:
        from folding_mechanism.evaluation.manuscript import manuscript_data
        from folding_mechanism.reachability.helpers import write_json

        write_json(args.output/"manuscript_data.json", manuscript_data())
    if args.critic_diagnostics:
        import torch
        from folding_mechanism.generative.critic_models import reproduce_diagnostics
        from folding_mechanism.reachability.helpers import write_json

        torch.set_num_threads(1)
        write_json(args.output/"critic_diagnostics.json", reproduce_diagnostics())


if __name__ == "__main__":
    main()
