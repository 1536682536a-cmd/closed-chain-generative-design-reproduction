"""Standalone checkpoint loaders and path-agnostic JSON helpers for generative & reachability inference."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from folding_mechanism.generative.critic_models import FeatureCritic
from folding_mechanism.generative.generators import ConditionalGuide
from folding_mechanism.generative.guide_flow import GuidedFlow
from folding_mechanism.paths import CHECKPOINTS_DIR, DATA_DIR


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def load_manifest():
    return read_json(DATA_DIR / "frozen_partition_manifest.json")


def default_policy():
    return dict(read_json(CHECKPOINTS_DIR / "online_config.json")["policy"])


def decode_cvae(seed: int = 42, device=None):
    return load_generator("cvae", "full", seed, device)


def load_generator(family, variant, seed, device=None):
    dev = device or torch.device("cpu")
    ckpt = CHECKPOINTS_DIR / f"seed{seed}" / f"{family}_{variant}.pt"
    payload = torch.load(ckpt, weights_only=True, map_location=dev)
    guide = (GuidedFlow(variant == "full") if family == "cfm" else
             ConditionalGuide(family, variant=variant, **payload["config"]))
    guide = guide.to(dev).eval()
    guide.load_state_dict(payload["model"])
    return guide, payload["scales"].to(dev)


def load_critic(variant: str = "full", seed: int = 42, device=None):
    dev = device or torch.device("cpu")
    ckpt = CHECKPOINTS_DIR / f"seed{seed}" / f"critic_{variant}.pt"
    payload = torch.load(ckpt, weights_only=True, map_location=dev)
    critic = FeatureCritic(variant).to(dev).eval()
    critic.load_state_dict(payload["model"])
    return critic
