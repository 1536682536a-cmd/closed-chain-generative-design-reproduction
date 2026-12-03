# Intelligent decision-making through prediction of local optimization outcomes for generative design of high-order closed-chain mechanisms

This repository provides the software and reproducibility materials for our study of planar closed-chain mechanism design. A graph-conditioned generator proposes mechanisms, which undergo closed-chain projection and kinematic screening. A calibrated outcome predictor allocates local optimization effort after the coarse screen. Dense verification and structural reduction checks determine whether a design qualifies.

## Install

Use Python 3.11 or later. Install the package with the testing and plotting dependencies.

```sh
python -m pip install -e ".[dev,figures]"
```

## Reproduction assets

Download `closed-chain-generative-design-assets.zip` from the **Assets** section of the release and save it under `release_assets/` in your checkout. Verify the archive against `ASSETS.sha256` from the repository root, then extract it to restore checkpoints under `checkpoints/` and evidence under `data/evidence/`. [Reproduction Data and Code for Generative Design of High-Order Closed-Chain Mechanisms](https://github.com/1536682536a-cmd/closed-chain-generative-design-reproduction/releases/tag/v1.0.0)

```sh
sha256sum -c ASSETS.sha256
python -m zipfile -e release_assets/closed-chain-generative-design-assets.zip .
```

In PowerShell, use `Get-FileHash release_assets/closed-chain-generative-design-assets.zip -Algorithm SHA256` and compare the hash with the value in `ASSETS.sha256`.

## Reproduce

Run the archived qualified mechanism on CPU from its stored proposal vector.

```sh
python -B -m folding_mechanism.reachability.example --recorded-vector
```

Recompute statistics and generate figures from the archived experiments.

```sh
python -B scripts/reproduce_metrics.py --output outputs/metrics --manuscript
python -B scripts/generate_figures.py --data outputs/metrics/manuscript_data.json --output outputs/figures
```

Run the tests with `python -B -m pytest -q`. The suite uses the installed reproduction assets. The [reproduction guide](REPRODUCTION.md) describes the benchmark protocols, predictor inputs, and source of each analysis output.

## Benchmark results

Each method below was evaluated on 12 matched runs over four tasks. Coverage is the union of the unseen topologies that yielded a qualified design within 300 seconds of active search.

| Method | Qualified designs at 300 s | Topology coverage at 300 s | Qualified designs within 500 coarse evaluations |
| --- | ---: | ---: | ---: |
| Physics-Only | 7 | 4/17 | 7 |
| Neural-Init + Physics | 35 | 11/17 | 50 |
| Always-Flow | 31 | 12/17 | 42 |
| Reachability-Local | 39 | 10/17 | 54 |
| Reachability-Flow | 45 | 12/17 | 53 |

The full benchmark includes 13 methods and reports per-run coverage, success rates, and time to first qualified design. [Benchmark metrics](results/recomputed/main_table.csv)

## Citation

Use this BibTeX template with the final author list and year.

```bibtex
@unpublished{closedChainGenerativeDesign,
  author = {AUTHOR_LIST},
  title  = {Intelligent decision-making through prediction of local optimization outcomes
            for generative design of high-order closed-chain mechanisms},
  year   = {YEAR},
  note   = {Manuscript}
}
```

## License

The MIT notice applies to the project-authored software and its documentation. Research data and model weights have separate terms. [LICENSE](LICENSE)
