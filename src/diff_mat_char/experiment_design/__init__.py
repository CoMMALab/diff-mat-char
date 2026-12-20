"""Information-optimal experiment design on the diff-vbd ``newton_mk`` solver.

Units throughout: mm, N, MPa, s, tonne/mm^3. Everything here is float64, which
``newton_mk`` requires; x64 is switched on at import because the legacy modules of
this package switch it off.
"""

import jax

jax.config.update("jax_enable_x64", True)
