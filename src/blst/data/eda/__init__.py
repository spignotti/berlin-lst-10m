"""Exploratory tables for the published Berlin LST training release (thesis chapter 3.3).

The package reads published artifacts and writes descriptive tables. It does not change the
training release, the feature stacks or the urban-structure grouping. The 2025 test year stays
closed: no scene, cell, patch or table row of the ``test`` split is read or computed unless the
run is started with the explicit opt-in ``evaluate_test`` (see :mod:`blst.data.eda.rules`).
"""

from blst.data.eda.rules import RELEASE_ID

__all__ = ["RELEASE_ID"]
