# Numerical protocols

The figure numbers follow the formal manuscript `v6_main3_app2_cite2`. Model inputs and mesh sizes are in each numerical figure's `parameters.json`. The scripts target the published cases. Changing the physical model can require changing observation windows, tracked resonances, labels and tests.

## Conventions

The propagation code uses period $d=1$, $\hbar=1$, mass $m=1/2$ and recoil energy $E_R=\pi^2$. Quantities with an `_over_ER` suffix are divided by the recoil energy. The Fig. 4 three-segment solver, the static band calculations and Fig. 9 use recoil units directly. The Fig. 8 inputs $8,1,-1,-2,-3$ are in solver units.

A free channel has energy $\epsilon+n\hbar\omega$. Midpoints avoid thresholds. Folding selects $(-\hbar\omega/2,\hbar\omega/2]$. Scattering matrices have outgoing channels in rows and incoming channels in columns. The suffix on `TL, TR, RL, RR` specifies the incident side. A reflection of order $\Delta n$ uses row $\alpha+\Delta n$ for incident column $\alpha$. Totals cover all propagating outputs before display filtering.

The parameter `V0` in the static-time solver denotes the uniform modulation amplitude. For a traveling lattice it is a static offset. The static-time bulk solver uses eigenvalues of the unit-cell transfer matrix. The traveling lattice uses generator eigenvalues. Flux determines propagation direction. Evanescent modes come first. Time-reversed modes have equal forward and reverse propagation phases across the sample.

## Phase sampling

Indices start at zero except for the explicitly numbered adaptive batches. Counts apply to one phase average at one energy. The two incident directions and propagation sectors can use distinct streams. Scheduling never supplies a seed. The compiled kernels retain the original xorshift64* sequence, order of matrix products and fast-math settings. Fig. 4 uses NumPy's seeded generator separately.

| Calculation | Paper protocol | Control without `--paper` |
|---|---|---|
| Fig. 2(a) | 4 amplitudes × 320 energies, 100,000 samples per energy | Same |
| Fig. 2(d) | 4 lengths × 80 energies, 5,000 samples per energy | Same |
| Fig. 3(b), hard | 64 midpoints, 200 chunks × 50,000 | Two chunks × 50,000 |
| Fig. 3(b), length 2 | 62 adaptive midpoints, 8 million each at 16 and 26 | First 100,000-sample regular batch |
| Fig. 3(b), length 4 | 61 midpoints at 10 million, 160 million at 16 and 20 million each at 19 and 26 | Two chunks × 50,000 |
| Fig. 4(c) | 498 energies × 6,000, sideband cutoff 8 | Same |
| Fig. 4(d–g) | 4 energies × 60,000, cutoff 12 | Same |
| Fig. 5(a,b) | 32 midpoints per interface, 200 chunks × 50,000 | Two chunks × 50,000 |
| Fig. 8 | 20,000 samples per batch, 2,141 / 2,000 / 5,051 batches | Ten batches at each offset |

### Figures 2 and 3

Fig. 2 uses `13579 + 100000*i + j` and `97531 + 100000*i + j` for the hard and ramp cases. Here $i$ is the parameter group and $j$ the incident energy index. Panel (c) uses the lowest eigenvalue of the tridiagonal matrix with diagonal $4(q+n)^2$ and coupling $\xi/2$. The renderer receives folded branches, zone cuts and turning points.

Fig. 3(a) uses Bessel replicas at 1,201 wave numbers and a semi-infinite calculation at 240 quasienergies. Fig. 3(b) uses a time-domain FFT with 1,024 time steps and 301 wave numbers, plus separate open-system calculations at 64 midpoints. The guide energies 0.09765625 and 1.09765625 come from midpoint 44 of the latter grid. The first panel uses a logarithmic scale down to $10^{-6}$.

For hard and length-4 boundaries the base seed is `137 + 100000*i + j` with historical panel indices 1 and 3. Each chunk advances by 1,000,003. The component offsets 0, 20,011, 40,009 and 60,013 follow left-plus, right-plus, left-minus and right-minus.

For length 2, regular batch $b=1,2,\ldots$ starts with `931137 + 10007*j + 1000003*b`. At indices 16, 18 and 22 an independent pilot uses `7137 + 10007*j + 1000003*h` for halves $h=0,1$, each with 500,000 samples. A successful pilot is reused directly. A failed pilot is averaged with ten regular batches. Other points are checked after 2, 4, 8, 10 or 20 regular batches. The maximum modal-sum residual must be at most 0.03 and the maximum half-sample difference at most 0.015 over visible weights of at least 0.001. Reaching the cap also stops the run. The archived counts were 53 × 200,000, 3 × 400,000, 5 × 800,000, 2 × 1,000,000 and 1 × 2,000,000.

For the paper, [paper_extensions](../figures/fig03/parameters.json) supersedes those stopping rules at five midpoints. At length 2, index 16 retains two 500,000-sample pilots and uses 70 regular batches. Index 26 uses 80 regular batches. At length 4, index 16 uses 3,200 chunks of 50,000. Indices 19 and 26 use 400 chunks each. A checkpoint contains five consecutive chunks for length 4 or one pilot or regular batch for length 2. The first and second halves have equal sample counts. Both are averaged with the original sample weights. No values are renormalized. The full paper calculation reads no previous plotted weights.

The `--refine` option reproduces the earlier sampling experiment. With `--refine`, length 2 follows the historical adaptive protocol and adds two million independent samples at index 16. For length 4 the sensitive window $j=16,\ldots,27$ is checked after 4, 8, 16, 32 and 64 chunks using the same two diagnostics. Other points retain the 100,000-sample control. The cap is a work budget. The split diagnostic is an empirical check without a confidence guarantee.

### Figures 4 and 5

Fig. 4 uses `1000 + j` for the sweep. Histograms use 202601 to 202604 in increasing incident energy. The plot uses the original spectral window and both limits of branch endpoints. Tiny weights can underflow differently across numerical libraries. Regression checks compare components above $10^{-30}$ and match equivalent endpoints modulo a reciprocal vector. The solver retains every positive weight.

Fig. 5 uses `137 + 100000*i + j` with hard and ramp indices 0 and 1. Transmission advances by 1,000,003 per chunk, with a further 50,021 for right incidence. Injection uses a separate stream shifted by 900,001 and advances by 700,001 per chunk. The offsets 0, 20,011, 40,009 and 60,013 follow left-plus, left-minus, right-plus and right-minus. The two propagation directions have independent phases. A custom count is divided as evenly as possible among the required chunks.

Panel (c) uses the two semi-infinite reflection matrices before phase averaging. The figure shows orders −3 to 3. The cumulative integral in (b) starts at the first positive midpoint and uses trapezoids. The check at $E_0=1.2 E_R$ also sums complete midpoint cells from zero. The Eq. (35) check uses unfiltered mode weights and groups the lowest band by its comoving energy modulo $\hbar\omega$. The `--refine` run doubles the baseline and uses 500,000 samples at hard index 4 and ramp index 19, selected for their large modal residuals in the control.

### Figures 6, 8 and 9

Fig. 6(c) gives the traveling amplitude and the static shift the same Gaussian envelope. The static shift models partial compensation of the mean light shift. All three widths use $[-32,32]$ with 20 cells per period. Panel (d) keeps evanescent propagation at finite length and integrates the Fermi occupation for 0.3 K. The spin-degenerate current scale is $2ef$.

Fig. 8 uses the historical generator tolerance $10^{-8}$. Other traveling calculations use $10^{-9}$ in the common generator classifier. For batch $b$, midpoint $j$ and sector $s=0,1$, the seed is `137 + 1000003*b + 10007*j + 500000*s`. The other lead adds 10,000,019. A checkpoint holds mode labels, both incident sums, the independently accumulated total and the history of its extrema. Repeated Fourier copies do not change extrema. The package stores one row per mode. It checks mode identity and ordering before an extension. The dotted line has fixed slope −1/2.

Fig. 9(c) tracks the incident mode at $E=2E_R$ with $\epsilon=-0.4E_R$. Its sideband index 2 couples to the fourth-order partner 6. The spatial harmonic solver determines the plotted edges. A separate midpoint propagator checks the crossing through the multiplier-pair discriminant and Richardson extrapolation.
