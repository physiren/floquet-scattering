"""Reproduce Floquet scattering figures from a checkout."""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import time
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
RUNS = ROOT / "runs"


def single_thread():
    for name in ("OMP", "NUMBA", "MKL", "VECLIB_MAXIMUM", "OPENBLAS", "NUMEXPR"):
        os.environ[name + "_THREADS" if name == "VECLIB_MAXIMUM" else name + "_NUM_THREADS"] = "1"
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")


def compute(n, folder, args):
    single_thread()
    from floquet_scattering.storage import record

    cfg = json.loads((folder / "parameters.json").read_text())
    if n == 8 and args.batches:
        cfg["batches"] = args.batches
    if args.refine:
        cfg["refine"] = True
    if args.paper:
        if n == 3:
            cfg["paper_protocol"] = True
        if n in (3, 5):
            cfg["samples"] = cfg["paper_samples"]
        if n == 8:
            cfg["batches"] = 0
    if args.samples:
        cfg["samples"] = args.samples
    out = RUNS / args.run / folder.name
    path = out / "run.json"
    identity = dict(
        figure=n,
        algorithm=1,
        parameters=cfg,
        python=platform.python_version(),
        machine=platform.machine(),
        versions={p: version(p) for p in ("numpy", "scipy", "numba")},
    )
    elapsed = 0
    if args.resume and (out.exists() or args.figure != "all"):
        if not path.is_file():
            raise SystemExit(f"Missing checkpoint metadata at {path}")
        old = json.loads(path.read_text())
        if n == 8:
            previous = old["parameters"].get("batches", 0)
            if previous and (
                cfg["batches"] >= previous
                or (
                    cfg["batches"] == 0
                    and previous <= min(x["paper_batches"] for x in cfg["panels"])
                )
            ):
                old["parameters"]["batches"] = cfg["batches"]
        if any(old[k] != v for k, v in identity.items()):
            raise SystemExit("Incompatible checkpoint settings. Select a fresh --run.")
        elapsed = old["seconds"]
    elif out.exists():
        raise SystemExit(f"{out} exists. Use --resume or a different --run.")
    out.mkdir(parents=True, exist_ok=args.resume)
    # The solver only receives physical inputs and its own output directory.
    config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    started = time.monotonic()

    def log(complete):
        record(
            path,
            dict(
                **identity,
                parameters_sha256=config_hash,
                workers=args.workers,
                complete=complete,
                seconds=elapsed + time.monotonic() - started,
            ),
        )

    log(False)
    try:
        import_module(f"figures.{folder.name}.compute").compute(out, cfg, args.workers)
    except BaseException:
        log(False)
        raise
    log(True)
    print(f"Fig. {n} computed in {time.monotonic()-started:.2f} s. {out}")


def render_or_check(n, folder, args):
    entry = json.loads((FIG / "index.json").read_text())[str(n)]
    ref = folder / "reference"
    src = RUNS / args.run / folder.name if args.run else ref
    schematic = entry["kind"] == "schematic"
    if args.run and not schematic:
        if (
            not (src / "run.json").exists()
            or not json.loads((src / "run.json").read_text())["complete"]
        ):
            raise SystemExit(f"Missing or incomplete run for Fig. {n} at {src}")
    if args.action == "check":
        if not schematic:
            from figures.check import report

            report(n, src, ref)
        return
    target = RUNS / args.run / "plots" if args.run else RUNS / "plots"
    target.mkdir(parents=True, exist_ok=True)
    out = target / entry["pdf"]
    if schematic:
        shutil.copyfile(folder / "assets" / entry["pdf"], out)
    else:
        import matplotlib as mpl

        mpl.use("Agg")
        from floquet_scattering.storage import atomic

        with mpl.rc_context(), atomic(out) as tmp:
            mpl.rcdefaults()
            import_module(f"figures.{folder.name}.plot").plot(src, tmp)
    print(f"Fig. {n} saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["compute", "plot", "check"])
    parser.add_argument("figure", choices=["all", *map(str, range(1, 10))])
    parser.add_argument("--run", help="Run name under runs/. Omit on plot for paper data.")
    parser.add_argument(
        "--workers", type=int, default=1, help="Number of independent solver processes."
    )
    parser.add_argument(
        "--samples", type=int, help="Fixed samples per phase average in Fig. 3 or 5."
    )
    parser.add_argument(
        "--batches", type=int, help="Cumulative Fig. 8 target for each offset (default 10)."
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Run a sensitivity study for Fig. 3 or 5. Use --paper for manuscript counts.",
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Use the manuscript sample counts, including five extended Fig. 3 blocks (long run).",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue a compatible run, reusing complete blocks."
    )
    args = parser.parse_args()
    if args.action != "compute" and (
        args.refine
        or args.resume
        or args.samples
        or args.batches
        or args.paper
        or args.workers != 1
    ):
        parser.error("Sampling options apply only to compute.")
    if args.refine and (args.figure not in ("3", "5") or args.samples or args.paper):
        parser.error("Use --refine for Fig. 3 or 5 without a sample override.")
    if args.paper and (args.samples or args.batches):
        parser.error("Choose the paper protocol or a sample count.")
    if args.run is not None and (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run) or args.run == "plots"
    ):
        parser.error("Choose a simple run name other than 'plots'.")
    if args.paper and args.figure not in ("all", "3", "5", "8"):
        parser.error("This figure already uses the full grid by default.")
    if args.action == "compute" and args.figure in ("all", "3", "5", "8") and not args.paper:
        print(
            "Running a numerical control. Use --paper for the full manuscript sample counts.",
            flush=True,
        )
    if args.action != "plot" and not args.run:
        parser.error("--run is required")
    if (
        args.workers < 1
        or (args.samples is not None and args.samples < 1)
        or (args.batches is not None and args.batches < 1)
    ):
        parser.error("Invalid workers, batches or sample count")
    if args.batches and args.figure != "8":
        parser.error("--batches applies to Fig. 8")
    if args.samples and args.figure not in ("3", "5"):
        parser.error("--samples applies to Fig. 3 or 5")
    for n in range(1, 10) if args.figure == "all" else [int(args.figure)]:
        folder = FIG / f"fig{n:02}"
        if args.action == "compute":
            if n in (1, 7):
                print("Schematic. No calculation required.")
            else:
                compute(n, folder, args)
        else:
            render_or_check(n, folder, args)


if __name__ == "__main__":
    main()
