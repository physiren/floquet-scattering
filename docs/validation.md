# Reproduction checks

The comparison target is `v6_main3_app2_cite2`. This report separates rendering, implementation parity and agreement at the original sample counts. Absolute differences below refer to the largest observed difference unless specified. A fixed seed alone does not guarantee bitwise agreement across BLAS, LAPACK and compiler versions.

## Rendering

All nine figures redrawn with `python reproduce.py plot all` matched the paper's RGB pixels at 216 dpi with the same Poppler renderer. The test environment was macOS arm64 with Python 3.11.5 and [these package versions](../requirements-tested.txt). The original typography uses Times New Roman and STIX fonts. Substituting a font can change text positions, axes and the tightly cropped page size. Equal pixels at one resolution do not imply identical PDF byte streams.

The two standalone schematics are the original vector files. Fig. 6(a,b) was extracted as a vector device drawing from the corrected version with “InSb nanowire”. Its numerical lower panels are independently drawn. Fig. 9 is generated on one new canvas. There is no dependency on a PDF of a previous manuscript revision.

## Same seeds, same sample counts

The original programs and the new modules were run separately with 100,000 samples per estimate across **all 192 open-boundary blocks of Fig. 3(b) and 64 blocks of Fig. 5**. For Fig. 3 the four injection arrays, two propagation sectors and hard/ramp transmission block agreed exactly. For Fig. 5 the stored mode cloud, total and diagonal transmissions, reflection matrices, diagonals and totals agreed exactly. The 128 reflection matrices also matched the production archive. The compact arrays in `validation/` let `check` repeat these comparisons without fetching external code. The comparison tolerance on another machine is $10^{-9}$.

Two expensive spot checks used the original 200 chunks of 50,000 samples, in chunk order.

| Point, zero-based | Maximum difference from paper data |
|---|---|
| Fig. 3(b), length 4, midpoint 17 | $5.55\times10^{-17}$ in visible weights, $4.44\times10^{-16}$ in energy, identical wave numbers and direction signs |
| Fig. 5, hard, midpoint 4 | Zero in both transmission directions, both displayed injection weights and their coordinates |

These checks do not cover every ten-million-sample point. The final phase counts are available through `--paper`. The complete Fig. 8 history was redrawn from the distributed CSVs. A numerical prefix was recalculated.

## Recalculation from physical inputs

| Figure | Coverage and result |
|---|---|
| 2 | All 1,280 hard and 320 ramp settings. Maximum transmission differences $1.79\times10^{-13}$ and $3.67\times10^{-13}$. The reflection path and turning energy 0.6533473269463 matched. Omitting channels outside the five displayed orders would miss up to 0.234 in total transmission. |
| 3(a), periodic reference in 3(b) | All 5,877 and 2,892 periodic points. Both semi-infinite windows, 4,631 and 9,241 points. Maximum weight difference $1.41\times10^{-13}$. |
| 4 | All 498 sweep energies, four histograms and the spectrum. Transmission and histogram maxima $3.14\times10^{-6}$ and $4.19\times10^{-7}$. Flux residual below $3.36\times10^{-13}$. All dominant orders agree. The recomputed PDF differs at eight pixels at 216 dpi. |
| 5(c) | 128 semi-infinite matrices, masks, total and diagonal reflected weights agreed exactly. |
| 6 | Three Gaussian widths × 1,312 open energies and 12,740 current-map values. Maximum transmission and current differences $2.45\times10^{-12}$ and $1.26\times10^{-11}$. At $V=\mu=1$ meV the ratios are 0.40094893, 0.81402919, 0.95378946 and 0.98864326. |
| 8 | First ten batches at each offset. All 60 extrema agreed within $6.16\times10^{-11}$. Offsets −1 and −3 were exact. Four batches followed by a restart to ten reproduced all mode labels, sums and histories exactly, with changed worker count. |
| 9 | All 551 sweep rows, 18 spectral edge rows and nine midpoint rows agreed at saved CSV precision. The two edges at sideband cutoff 8 and spatial cutoff 10 are 0.63376848163052 and 0.63377754213029. |

The Fig. 4 raw spectrum had 71,583 points here and 73,169 in the paper data. Both have 59,651 points above the diagnostic weight threshold. Eleven endpoint coordinates differ by one reciprocal lattice vector. The energies and weights of that set agree within $8.39\times10^{-14}$. The discrepancy in transmission is also present in the original solver under this environment. Its exact cause is unresolved.

## Final Fig. 3(b)

The reference array and the `--paper` solver both use the following five extensions. Indices start at zero. The other 187 finite-system blocks, periodic and semi-infinite results, and all guide annotations are unchanged.

| Ramp length | Midpoint | Samples per estimate | Maximum sum residual | Maximum visible half difference |
|---:|---:|---:|---:|---:|
| 2 | 16 | 8,000,000 | 0.00750 | 0.00653 |
| 2 | 26 | 8,000,000 | 0.00094 | 0.00420 |
| 4 | 16 | 160,000,000 | 0.00453 | 0.01183 |
| 4 | 19 | 20,000,000 | 0.00444 | 0.00951 |
| 4 | 26 | 20,000,000 | 0.00568 | 0.00496 |

All five meet the empirical thresholds 0.03 and 0.015. The most sensitive point at length 4 required substantially more samples than the original budget. At length 2, index 26 also received extra samples after an independent phase integral identified a weight difference of 0.0161. See the [192-point comparison](../fig3_convergence/diagnostics.csv) and [sample history](../fig3_convergence/checkpoints.csv).

During integration, both length-2 points were recomputed from scratch. For each length-4 point, we reloaded the direct Monte Carlo batches and recalculated the first, middle and final groups of five chunks. Recombination with the paper solver gave a maximum displayed weight difference below $6.7\times10^{-16}$ from the accepted arrays. Only the figure data and the sampling schedule changed. The paper's annotated intersection at $E/E_R=1.09765625$ uses midpoint 44.

## Lower-budget sensitivity studies

The refined computations are separate numerical experiments. They do not replace the paper data. The comparisons match wave number, energy and, in Fig. 3, propagation direction. A point crossing the storage threshold is counted separately. The difference checks do not silently zero-fill missing weights.

| Fig. 3(b) interface | Maximum matched weight difference at 100,000 | After refinement | Maximum refined modal residual |
|---|---:|---:|---:|
| Hard | 0.00847 | 0.00847 | 0.00866 |
| Length 2 | 0.03053 | 0.01570 | 0.02295 |
| Length 4 | 0.20326 | 0.02791 | 0.03904 |

The marked intersections and rank order did not change. For length 4, six points crossed the storage threshold in the refined run. Their maximum weight was $1.28\times10^{-6}$. Eleven midpoints reached 3.2 million samples. The largest modal residual still exceeded 0.03. For the final results use `plot 3` or `compute 3 --paper --run paper3`.

Length 2, index 16 reached the archived stopping cap. A separate extension in `python -m tests.lb2_split` gave the following diagnostic.

| Samples | Maximum modal residual | Maximum visible half-sample difference |
|---:|---:|---:|
| 2,000,000 | 0.02519 | 0.02034 |
| 4,000,000 | 0.01192 | 0.01591 |
| 8,000,000 | 0.00750 | 0.00653 |

The two-million-sample result agreed with the original, pre-extension visible weights within $4.42\times10^{-12}$. Across the other 63 length-2 midpoints, the adaptive runs reproduced the archived four-component arrays within $8.24\times10^{-10}$. The four-million result is used in the sensitivity study. The eight-million result is used in the final paper.

In Fig. 5 the refined transmission differed by at most 0.00192 over both interfaces. Both cases retained 192 lowest-band modes, and every midpoint had a signed crossing imbalance of +1. The two integrals below use $E_0=1.2 E_R$ and are normalized by $\hbar\omega$.

| Interface | Paper trapezoids | Refined trapezoids | Refined full midpoint cells |
|---|---:|---:|---:|
| Hard | 0.998827 | 0.998736 | 0.999606 |
| Length 4 | 0.999994 | 1.000034 | 1.000047 |
