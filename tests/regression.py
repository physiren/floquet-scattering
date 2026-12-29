"""Compare selected solver blocks against independent fixed-seed baselines."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from reproduce import ROOT, single_thread


def main():
    single_thread()
    import numpy as np

    from figures.check import compare
    from figures.fig03.finite import block as band_block
    from figures.fig05.compute import block as response_block
    from floquet_scattering.channels import E_R, centered_quasienergy_midpoint_mesh
    from floquet_scattering.storage import load

    for figure, j in ((3, 44), (5, 22)):
        src = ROOT / f"figures/fig{figure:02}"
        cfg = json.loads((src / "parameters.json").read_text())
        grid = centered_quasienergy_midpoint_mesh(cfg["omega_over_ER"] * E_R, cfg["eps_mesh"])
        with np.load(src / "validation/legacy_100k.npz") as golden, TemporaryDirectory() as tmp:
            for i, panel in enumerate(cfg["panels"]):
                if figure == 3:
                    path = band_block((Path(tmp), cfg, panel, j))
                else:
                    path = response_block((Path(tmp), cfg, i, j, float(grid[j])))
                data = load(path)
                keys = [k for k in golden.files if k.startswith(path.stem + "_")]
                if not keys:
                    raise ValueError("Missing baseline for " + path.stem)
                error = max(
                    compare(data[k[len(path.stem) + 1 :]], golden[k], 1e-9, k) for k in keys
                )
                print(
                    f"Fig. {figure}, {path.stem}, maximum absolute difference {error:.5g}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
