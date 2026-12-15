# Gen-CIM: Score-Guided Generative Optimization for Multi-Community Influence Maximization

Gen-CIM is a generative framework for the **Community Influence Maximization (CIM)** problem in online social networks.

Given a graph, a community partition, and a seed budget \(k\), the goal is to select a seed set \(S\) that maximizes the number of communities reaching a specified activation threshold.

The objective is defined as

\[
F(S)=\sum_{i=1}^{r}
\Pr\left(\sigma_i(S)\geq \alpha_i|C_i|\right),
\]

where \(C_i\) is the \(i\)-th community, \(\sigma_i(S)\) is the number of activated nodes in that community, and \(\alpha_i\) is its activation threshold.

Unlike conventional influence maximization with a submodular objective, the community-based threshold objective is non-submodular. Gen-CIM addresses this problem through a generative optimization framework that learns from high-quality candidate seed sets and performs optimization in a continuous latent space.

## Method Overview

Gen-CIM consists of four main phases.

| Phase | Component | Description |
|---|---|---|
| **Phase 1: Representation Learning** | GATv2 | Learns node and graph representations from the network structure. |
| **Phase 2: Candidate Construction** | Expert-guided trajectories | Constructs a candidate dataset of seed sets and improvement trajectories. |
| **Phase 3: Generative Learning** | CVAE and ScoreNet | Learns a latent representation of high-quality candidates and estimates their latent score field using denoising score matching. |
| **Phase 4: Latent Optimization** | Langevin dynamics and CEM | Uses score-guided Langevin dynamics to initialize the CEM search, followed by latent-space optimization and refinement. |

### Training and Inference

Gen-CIM separates offline training from subsequent inference.

**Training** consists of the four phases, including candidate construction, generative learning, latent optimization, and optional refinement.

**Inference** uses the stored seed set and candidate pool produced during training. It does not rerun the neural models or latent-space optimization for each query. Instead, it selects a feasible seed set using the stored candidates and the evaluation procedure.

## Theoretical Analysis

The theoretical analysis addresses the relationship between the continuous latent-space formulation and the discrete seed-set objective.

In particular, it establishes:

- **Lipschitz continuity:** The stochastic decoder-induced surrogate objective is Lipschitz-continuous with respect to the latent representation.
- **Surrogate-to-top-k gap:** A bound relates the stochastic surrogate objective to the objective of the deterministic top-\(k\) decoded seed set.
- **Piecewise continuity:** The hard-decoded top-\(k\) objective is locally constant wherever the top-\(k\) membership ranking has a strict margin, under the stated conditions.

These results characterize the surrogate and its relationship to hard decoding. They do not establish a convergence guarantee for the practical CEM procedure.

## Experimental Evaluation

Gen-CIM is evaluated on real-world and synthetic social networks under the community-based influence maximization objective.

The experimental evaluation covers:

- Comparisons with optimization-based and learning-based baseline methods.
- Ablation studies of the main pipeline stages and selected component combinations.
- Sensitivity analysis with respect to seed budget \(k\), refinement-loop count \(L\), and activation threshold \(\alpha\).
- Evaluation on synthetic networks generated using the Lancichinetti–Fortunato–Radicchi (LFR) benchmark, with controlled variations in network density, community count, community-size imbalance, and inter-community mixing.
- Runtime comparisons between training, inference, and baseline methods.

For the reported experiments, Gen-CIM results are averaged over three independent random seeds (42, 43, and 44), whereas each baseline is evaluated once using random seed 42. Monte Carlo evaluation uses 10,000 simulations unless otherwise specified.

## Data

The experiments use the real-world benchmark graphs and the synthetic LFR configurations described in the paper, under the same preprocessing and community-partition settings reported there.

Datasets are not included in this repository. They are available from the authors upon request.

## Implementation Notes

The released implementation should be interpreted according to its actual training behavior.

In particular, the value-guidance coefficient \(\lambda\) and trajectory-smoothness coefficient \(\gamma\) are retained in the specified CVAE objective, but neither contributes to parameter updates in the released implementation. The effective CVAE training objective uses quality-weighted reconstruction and KL divergence.

Accordingly, no independent empirical contribution is claimed for either coefficient.

The theoretical results concern the trained decoder and do not depend on these two auxiliary terms contributing to its training gradients.

## Reproducibility

The experimental configurations, baseline settings, ablation configurations, and additional implementation details are documented in the accompanying manuscript and its appendices.

The reported experimental results should be interpreted using the corresponding evaluation settings and random-seed protocol.

## Citation

If you use Gen-CIM in your research, please cite the corresponding paper once its publication details are finalized.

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
