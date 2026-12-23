"""Welded triangle mesh as returned by the converter."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Mesh:
    """Indexed mesh with consistent orientation.

    ``adj[i, k]`` is the triangle across edge ``k`` (from corner ``k`` to
    ``k + 1``) of triangle ``i`` or -1 for open and non-manifold edges.
    ``body`` labels the connected components.
    """

    v: np.ndarray
    t: np.ndarray
    adj: np.ndarray
    body: np.ndarray

    @property
    def triangles(self):
        """Corner points, shape (n, 3, 3)."""
        return self.v[self.t]

    @property
    def size(self):
        """Length of the bounding box diagonal."""
        return float(np.linalg.norm(np.ptp(self.v, axis=0)))

    @property
    def closed(self):
        """True if every edge joins exactly two triangles."""
        return bool((self.adj >= 0).all())

    def volume(self):
        """Enclosed (signed) volume."""
        a, b, c = (self.triangles - self.v[0]).transpose(1, 0, 2)
        return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)

    def area(self):
        """Total surface area."""
        a, b, c = self.triangles.transpose(1, 0, 2)
        return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)
