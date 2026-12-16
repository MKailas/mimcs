"""The run phase, in a module of its own so that the loop's helpers (:mod:`.adapters`) can use it
without importing :mod:`.base`. Re-exported from :mod:`mimcs.samplers.base`, where it always lived."""

import enum


class Phase(enum.Enum):
    """Coarse run phase. WARMUP adapts and discards; SAMPLING freezes and saves."""

    WARMUP = "warmup"
    SAMPLING = "sampling"
