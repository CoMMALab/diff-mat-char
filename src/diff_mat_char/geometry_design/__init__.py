"""Specimen geometry as a design variable: a neural signed-distance field and what is built on it.

The field is the design. Extracting a surface from it and meshing that surface are forward-only
steps that can be replaced; gradients reach the field's weights through the motion of its zero
level set. Units: mm. Everything is float64 (see ``experiment_design``).
"""

import jax

jax.config.update("jax_enable_x64", True)
