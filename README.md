# Gen-CIM: Score-Guided Generative Optimization for Multi-Community Influence Maximization

Reference implementation of **Gen-CIM**, a four-phase generative framework for the
**Community Influence Maximization (CIM)** problem. Given a graph, a community
partition, and a budget `k`, Gen-CIM selects a seed set that maximizes the
community-based threshold coverage function `F(S)`, promoting a balanced spread of
influence across communities rather than concentrating it in a few large ones.

Because `F(S)` is **non-submodular**, greedy methods lose their approximation
guarantees. Gen-CIM instead performs a principled search in a learned latent space,
supported by a proof that the latent surrogate objective `F̂(z)` is
Lipschitz-continuous.

## Pipeline overview

| Phase | Module | Role |
|-------|--------|------|
| **1. Representation** | `models/gatv2.py`, `phases/phase1_representation.py` | GATv2 node/graph embeddings |
| **2. Candidate construction** | `phases/phase2_trajectory.py`, `phases/dataset_builder.py` | Directed-improvement dataset `D_cand` via B⁺ augmentation + three-tier evaluation |
| **3a. Distribution learning** | `models/cvae.py` | CVAE over high-quality seed sets |
| **3b. Score field** | `models/score_net.py` | ScoreNet via denoising score matching |
| **4. Latent optimization** | `scripts/train_gim.py` (CEM) | Langevin warm-start + Cross-Entropy Method + CEM-Refine loop |

## Repository structure

```
.
├── models/          # GATv2, CVAE, ScoreNet, value/policy nets
├── phases/          # Phase 1–2 pipeline (representation, trajectories, dataset builder)
├── diffusion/       # IC / LT diffusion models
├── baselines/       # IMC (MAF/UBG/KS/HBC), IMM, Greedy, DeepIM, GCOMB, PIANO, ...
├── core/            # shared types
├── utils/           # evaluation utilities (F(S), spread)
├── scripts/         # entry points (download data, train, run baselines, evaluate)
├── tests/           # unit tests
├── community.py     # community detection (Louvain)
├── graph_utils.py   # graph loading / statistics
├── mc_cache.py      # Monte-Carlo spread cache
└── requirements.txt
```

## Installation

Requires **Python ≥ 3.10** and (optionally) a CUDA-capable GPU.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> `torch` and `torch_geometric` may require a build matching your CUDA version.
> See the official PyTorch / PyG installation guides if the default wheels fail.

## Data

Datasets are **not** committed. Download them via:

```bash
python scripts/download_data.py                       # all datasets
python scripts/download_data.py --datasets ca-grqc ca-hepth email-eu-core
```

| Dataset | Source |
|---------|--------|
| email-eu-core | SNAP `email-Eu-core` |
| p2p-gnutella08 | SNAP `p2p-Gnutella08` |
| ca-grqc / ca-hepth / ca-hepph | SNAP collaboration networks |
| nethept | Cornell NetHEPT |
| pokec (large, ~400 MB) | SNAP `soc-Pokec` |

`cora`, `facebook`, `wiki-vote`, and `epinions` are loaded through the standard
graph loaders in `graph_utils.py`.

## Reproducing the experiments

All entry points share `--dataset` and `--k`, and set a fixed global seed
(default `42`) across `random`, `numpy`, and `torch` for reproducibility.

**1. Train Gen-CIM (full four-phase pipeline):**
```bash
python scripts/train_gim.py --dataset cora --k 10
python scripts/train_gim.py --dataset facebook --k 20 --device cuda
```

**2. Run baseline methods:**
```bash
python scripts/run_baselines.py --dataset cora --k 10
python scripts/run_baselines.py --dataset cora --k 10 --fast
python scripts/run_baselines.py --dataset facebook --k 20 --device cuda
# select a subset:
python scripts/run_baselines.py --dataset cora --k 10 --baselines imc imm greedy
```

**3. Evaluate / compare methods under the community objective `F(S)`:**
```bash
python scripts/evaluate.py --dataset cora --k 10 --methods gim degree random \
    --eval_sims 10000 --alpha 0.5
```

Results are written to `experiments/results/` as JSON; checkpoints to
`experiments/checkpoints/`.

### Key hyperparameters

Configuration is defined in the `GIMConfig` dataclass at the top of
`scripts/train_gim.py` (community threshold `alpha`, budget `k`, CEM population /
iterations, Langevin steps, evaluation Monte-Carlo counts, `global_seed`, etc.).
Baseline evaluation uses `--mc_runs_eval` (default 10,000) MC simulations.

## Notes on reproducibility

- A single **global seed** is set in every entry point; pass a different value to
  reproduce variance estimates.
- Monte-Carlo estimation is stochastic; the reported `F(S)` values are averaged
  over the evaluation simulation count (`--eval_sims` / `--mc_runs_eval`).
- Experiment tracking via `wandb` is optional and can be disabled with
  `WANDB_MODE=disabled`.

## Citation

```bibtex
@article{gencim,
  title   = {Gen-CIM: Score-Guided Generative Optimization for
             Multi-Community Influence Maximization},
  author  = {Bui, Danh C. and Ton, Long-Phuoc and Pham, Canh V.},
  journal = {IEEE Transactions on Network Science and Engineering},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
