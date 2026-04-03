"""diff-mat-char: Inverse FEM parameter fitting for hyperelastic materials."""

from diff_mat_char.materials import NeoHookean, MooneyRivlin, MooneyRivlin2, NeuralMaterial
from diff_mat_char.fem_engine import HexMesh, FEMEngine
from diff_mat_char.fitting import (
    load_data,
    forward_solve,
    forward_solve_coupled,
    FittingProblemSchumacher,
    fit_model_schumacher,
    fit_model_adam,
    fit_model_coarse_to_fine,
    compute_parameter_uncertainty,
    save_fit_data,
)
from diff_mat_char.eval_distill import DistilledMaterial

__version__ = "0.1.0"
