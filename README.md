# Scattering state theory for one-dimensional open Floquet lattices

This package reproduces the nine figures in `v6_main3_app2_cite2`, including the five extended phase averages in Fig. 3(b). Run the commands below from this directory. The paper data are included and no additional data download is needed.

## Redraw the paper

Use Python 3.11 and install the plotting dependencies in a virtual environment.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python reproduce.py plot all
```

The nine PDFs appear in `runs/plots/` under the filenames used in the LaTeX source. `python reproduce.py plot 3` renders the final Fig. 3 directly from the updated arrays. No preliminary run or additional overlay is needed. Use `python reproduce.py plot 5` for one figure. The renderer never starts a scattering calculation. Figures 1 and 7 are vector schematics. The upper panels of Fig. 6 use the corrected device drawing. All other panels are rendered from numerical arrays, analytic curves or geometric constructions.

| Paper | Calculation | Output |
|---|---|---|
| [1](figures/fig01/) | Scattering geometry | Figure1.pdf |
| [2](figures/fig02/) | Driven static lattice, channel probabilities and adiabatic paths | Figure2.pdf |
| [3](figures/fig03/) | Periodic, semi-infinite and finite open systems | Figure3.pdf |
| [4](figures/fig04/) | Traveling potential, spectral branches and directional scattering | TravelingWaveIntro.pdf |
| [5](figures/fig05/) | Injection weights, integrated transmission asymmetry and reflection | Figure4.pdf |
| [6](figures/fig06/) | Gaussian lattice and surface acoustic wave current | Figure5.pdf |
| [7](figures/fig07/) | Composition of two scatterers | app_smerge.pdf |
| [8](figures/fig08/) | Convergence of modal weights, Appendix G | app_converge.pdf |
| [9](figures/fig09/) | Standing-wave resonance and independent band edges, Appendix H | app_reducibility.pdf |

## Recompute from physical inputs

For a complete numerical run, select `--paper`. The full study is computationally expensive, particularly Fig. 8. For immediate reproduction of the manuscript figures, use the redraw command above.

Install solver dependencies with `python -m pip install -e '.[compute]'`. For the package versions used in validation, install [requirements-tested.txt](requirements-tested.txt) with `python -m pip install -r requirements-tested.txt` in a fresh Python 3.11 environment. The scripts run directly in the checkout.

```sh
python reproduce.py compute 3 --paper --run paper3 --workers 8
python reproduce.py check 3 --run paper3
python reproduce.py plot 3 --run paper3
```

This recomputes Fig. 3 from physical inputs. The calculation uses the same [five extended sample counts](figures/fig03/parameters.json) as the paper. To continue an interrupted run, repeat the compute command with `--resume`. Each extended point has a batch checkpoint. The check compares mode coordinates, signs, weights, sample counts and the two convergence diagnostics. For a shorter independent check of these five points use `python -m unittest tests.test_fig03_paper`.

For all numerical figures, including the full Fig. 8 histories, run the following sequence.

```sh
python reproduce.py compute all --paper --run paper --workers 8
python reproduce.py check all --run paper
python reproduce.py plot all --run paper
```

The default `compute` settings without `--paper` are faster controls for Figs. 3, 5 and 8. Figs. 3 and 5 use 100,000 samples per estimate. Fig. 8 uses ten batches per offset. [Numerical protocols](docs/protocols.md) lists production counts and seeds. [Validation](docs/validation.md) records the numerical coverage, the small local Fig. 4 discrepancy and rendering checks.

| Arguments after `python reproduce.py` | Effect |
|---|---|
| `compute all --run demo --workers 4` | Run every numerical figure at the default settings. Allow substantial CPU time. |
| `compute 3 --run fine --refine --workers 4` | Run the lower-budget sensitivity study for Fig. 3(b). |
| `compute 5 --run fine --refine --workers 4` | Use 200,000 samples per estimate and 500,000 at two selected points. |
| `compute 5 --run trial --samples 250000` | Choose any positive fixed count for Fig. 3 or 5. |
| `compute 3 --run original --paper` | Use the final sample counts, including the five extended points. |
| `compute 8 --run mc --batches 4` | Compute four batches at each offset. |
| `compute 8 --run mc --batches 10 --resume` | Extend those histories to ten total batches each. |

The `--paper` option on Fig. 5 uses 10 million samples per estimate. On Fig. 8 it requests the full 9,192-batch archive across three offsets. Reserve these jobs for long runs. A prefix of a convergence curve checks the implementation. Its right endpoint depends on the requested batch count.

## Inspect and maintain a run

- Run data stay in `runs/<name>/figNN/`. Effective parameters, versions, completion status and timing are in `run.json`. Adaptive and refined blocks each store their own actual count. A check writes `check.json`. The PDFs go to `runs/<name>/plots/`.
- To resume, repeat the compute command with the same parameters and add `--resume`. You can change worker count. Reusable units are quasienergy blocks for Figs. 3 and 5, panels for Figs. 2 and 6, and complete batches for Fig. 8. Figs. 4 and 9 restart their short computations. Use a new run name after changing solver logic or inputs.
- A named plot requires complete numerical outputs for that figure. Missing results are never filled from paper data. `plot all` without a run name always uses the paper inputs.
- [floquet_scattering](floquet_scattering/) contains shared solvers. [figures](figures/) holds the physical cases, observables and drawing code. [index.json](figures/index.json) maps figure numbers to the historical PDF names.
- [inputs.json](docs/inputs.json) lists the distributed inputs and hashes. [Fig. 3 convergence](fig3_convergence/README.md) describes the archived results and the independent phase-integration check. See [data provenance](docs/provenance.md), [validation](docs/validation.md) and the [numerical results](docs/results.json).

## Tests

```sh
python -m unittest discover -v
python -m tests.regression
python -m tests.paper_points --workers 4
python -m tests.lb2_split --workers 4
```

The first command runs short physics, integrity and restart tests. The second checks five fixed-seed blocks against legacy solvers. The last two are expensive. They test selected production points and both the original and final length-2 result at index 16. Differences between sampling budgets are reported separately from deterministic regression checks.
