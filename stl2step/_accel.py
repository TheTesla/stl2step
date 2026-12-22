"""Optional numba acceleration.

All numerical kernels are written in the subset of Python understood by numba
and decorated with :func:`njit` from this module.  If numba is missing, or the
environment variable ``STL2STEP_NO_NUMBA`` is set, the decorator does nothing
and the very same source runs as (slow) plain Python.
"""

import os

HAVE_NUMBA = False
if not os.environ.get("STL2STEP_NO_NUMBA"):
    try:
        import numba

        HAVE_NUMBA = True
    except ImportError:
        pass


def njit(func):
    """Compile ``func`` with numba (cached on disk) or return it unchanged."""
    if HAVE_NUMBA:
        return numba.njit(cache=True, error_model="numpy")(func)
    return func
