# Where the inputs came from

The package uses the final figure numbering of `v6_main3_app2_cite2`. The filenames below refer to the author's archives. None is an external runtime path. All distributed inputs have byte counts and SHA-256 identifiers in [inputs.json](inputs.json).

| Figure | Source and treatment |
|---|---|
| 1, 7 | Original vector schematics `Figure1.pdf` and `app_smerge.pdf`. |
| 2 | `fig2_multimode/hard.npz`, `ramp.npz` and `reflection_data.npz`. The new `branches.npz` holds the solved folded bands and annotations. Recomputed branch coordinates were checked by a comparison of the rendered panel. |
| 3 | `figure3_plot_data.npz` and `intersections.json`. The periodic and semi-infinite calculation follows the archived `recompute_a.py`. The finite solver follows `static_time_open_band_main.npz` and the length-2 adaptive and pilot runs. The original archived panel numbers are retained in the seed calculation. The paper cloud includes the [five higher-sample blocks](../fig3_convergence/data/). The earlier cloud is retained as `validation/before_extensions.npz` for historical comparisons. |
| 4 | `complete_spectrum.npz` and `three_seg_data.npz`. The spectral renderer and independent three-segment calculation were split into data production and plotting. |
| 5 | `figure4_plot_arrays.npz` was renamed `responses.npz`. The configuration and unabridged semi-infinite reflection arrays come from `topological_response_result3.npz`, restricted to the hard and ramp panels. The saved production configuration takes precedence over older defaults. |
| 6 | `Figure5_gaussian_sigma2_5_8.npz` and `Figure5_saw_heatmaps_l1_4.npz` were renamed `gaussian.npz` and `saw.npz`. The SAW solver derives from `transport_heatmap_hardcontact_v3.py`. The top drawing is the first form XObject from the corrected paper figure. |
| 8 | Three `V0_minus*.csv` histories checked against `scan_main.bands_checkpoint.npz`. The numerical procedure follows `robust_orbit_MC.py` and `online_orbit_runner.py` at local history revision `491296018e1e29c73e9890d2cf0829a2d259cadd`. Actual completed batch counts determine the paper targets. |
| 9 | `fig9c.csv`, `spectral_edges.csv` and `midpoint_edges.csv` from the corrected spectral calculation. The old coarse-midpoint velocity curve is excluded. |

The `legacy_100k.npz` controls were generated independently by the archived programs. The Fig. 3 control stores directional injection arrays, modal exponents and transmission blocks, indexed by the original panel and midpoint IDs. The Fig. 5 control stores modal coordinates, weights, imbalance and transmission observables. Reflection has a separate full-grid reference. The new solvers do not read these files. They are used only for checking.

These sources belong to the manuscript project. The default command renders from the final reference arrays. Historical inputs in validation directories are used only for regression tests and convergence studies.
