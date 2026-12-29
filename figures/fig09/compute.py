"""Independent spectral and midpoint estimates at the fourth-order resonance."""
from .midpoint import validate
from .standing_wave import spectral


def compute(out, cfg, workers):
    if (cfg["omega_over_ER"], cfg["epsilon_over_ER"], cfg["incident_energy"]) != (1.2, -0.4, 2.0):
        raise ValueError("The tracked resonant subspace is specific to the benchmark.")
    spectral(out, cfg)
    validate(out, cfg)
