"""Examples of user-supplied selection and photo-z models for make_collisions.py / pipeline.py.

Use them in the YAML as   function: validation/configs/custom_models.py:p_select
(a path to any .py file works, as does module:function for an installed module).

Selection: func(n_f, table, rng) -> p    n_f = number of targets within theta_arcsec
Photo-z:   func(z, table, rng) -> z_phot   table = the catalogue (pyarrow), e.g. for magnitudes
"""
import numpy as np


def p_select(n_f, table, rng):
    """smoother than the passes model: exponential loss with the local target density"""
    return np.exp(-0.35 * n_f)


def photoz_draw(z, table, rng):
    """magnitude-dependent scatter with a Student-t core (heavier tails than a Gaussian)"""
    mag = table["R_MAG_APP"].to_numpy() if "R_MAG_APP" in table.column_names else np.full(len(z), 18.0)
    sigma = 0.010 + 0.004 * np.clip(mag - 17.0, 0, None)       # fainter -> worse
    return z + sigma * (1 + z) * rng.standard_t(5, len(z))
