# A functional iterated-logarithm law for unequal anisotropic diffusivities

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

We determine the exact almost-sure uniform cluster set of the Strassen-rescaled planar anisotropic random walk $Z_n(t) = C(nt) / \sqrt{2 n \log\log n}$ under the unequal one-sided reciprocal-average assumptions of Question 13 in Csáki and Földes (2024), including the degenerate case $\min(\gamma_+, \gamma_-) = 1$. The cluster set is the unit ball of a relaxed quadratic energy functional whose horizontal diffusivity along the axis $\{y = 0\}$ relaxes to $a(\max(\gamma_+, \gamma_-))$, and we derive the exact closed-form endpoint cluster set with flat tangent boundary segments extending beyond the naive half-ellipses.

## Contents

- `main.tex` / `main.pdf`: Full paper in `amsart` format.
- `figures/`: Vector PDF figures (`fig1_endpoint_cluster_set_and_ellipses.pdf`, `fig2_optimal_axis_travel_trajectories.pdf`, `fig3_energy_density_and_clock_relaxation.pdf`).
- `explore.py` and `audit.py`: Independent exact-rational energy/clock checks, zero-set recovery tests, endpoint optimization checks, and 289-vertex Dijkstra shortest-path audits.

## Reproducing checks

```bash
python explore.py
python audit.py
pdflatex main.tex && pdflatex main.tex
```
