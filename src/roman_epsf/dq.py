"""
roman_epsf.dq
=============
Reusable Roman WFI Data Quality (DQ) bitmask interpreter for both ePSF
construction (``roman-epsf``) and light curve extraction (``roman-lcs``).

Bit definitions follow the Roman Calibration Pipeline DQ table
(``roman_datamodels.dqflags.pixel``):
https://roman-pipeline.readthedocs.io/en/latest/roman/references_general/references_general.html
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Union

import numpy as np

# Official Roman WFI pixel DQ bit flags (matches roman_datamodels.dqflags.pixel)
ROMAN_DQ_FLAGS: dict[str, int] = {
    "GOOD": 0,
    "DO_NOT_USE": 1 << 0,
    "SATURATED": 1 << 1,
    "JUMP_DET": 1 << 2,
    "DROPOUT": 1 << 3,
    "GW_AFFECTED_DATA": 1 << 4,
    "PERSISTENCE": 1 << 5,
    "AD_FLOOR": 1 << 6,
    "OUTLIER": 1 << 7,
    "UNRELIABLE_ERROR": 1 << 8,
    "NON_SCIENCE": 1 << 9,
    "DEAD": 1 << 10,
    "HOT": 1 << 11,
    "WARM": 1 << 12,
    "LOW_QE": 1 << 13,
    "TELEGRAPH": 1 << 15,
    "NONLINEAR": 1 << 16,
    "BAD_REF_PIXEL": 1 << 17,
    "NO_FLAT_FIELD": 1 << 18,
    "NO_GAIN_VALUE": 1 << 19,
    "NO_LIN_CORR": 1 << 20,
    "NO_SAT_CHECK": 1 << 21,
    "UNRELIABLE_BIAS": 1 << 22,
    "UNRELIABLE_DARK": 1 << 23,
    "UNRELIABLE_SLOPE": 1 << 24,
    "UNRELIABLE_FLAT": 1 << 25,
    "RESERVED_5": 1 << 26,
    "RESERVED_6": 1 << 27,
    "UNRELIABLE_RESET": 1 << 28,
    "RESERVED_7": 1 << 29,
    "OTHER_BAD_PIXEL": 1 << 30,
    "REFERENCE_PIXEL": 1 << 31,
}

SOFT_DQ_FLAGS: tuple[str, ...] = (
    "DO_NOT_USE",
    "SATURATED",
    "JUMP_DET",
    "DEAD",
    "HOT",
)

HARD_DQ_FLAGS: tuple[str, ...] = SOFT_DQ_FLAGS + (
    "DROPOUT",
    "GW_AFFECTED_DATA",
    "PERSISTENCE",
    "AD_FLOOR",
    "OUTLIER",
    "UNRELIABLE_ERROR",
    "NON_SCIENCE",
    "WARM",
    "LOW_QE",
    "TELEGRAPH",
    "NONLINEAR",
    "BAD_REF_PIXEL",
    "NO_FLAT_FIELD",
    "NO_GAIN_VALUE",
    "NO_LIN_CORR",
    "NO_SAT_CHECK",
    "UNRELIABLE_BIAS",
    "UNRELIABLE_DARK",
    "UNRELIABLE_SLOPE",
    "UNRELIABLE_FLAT",
    "UNRELIABLE_RESET",
    "OTHER_BAD_PIXEL",
    "REFERENCE_PIXEL",
)

__all__ = [
    "HARD_DQ_FLAGS",
    "ROMAN_DQ_FLAGS",
    "SOFT_DQ_FLAGS",
    "RomanDQMask",
]


def _resolve_flags_to_bitmask(flags: Union[str, int, Iterable[str]]) -> tuple[str, int]:
    """Convert a preset name, integer bitmask, or flag-name sequence to (mode, bitmask)."""
    do_not_use = ROMAN_DQ_FLAGS["DO_NOT_USE"]

    if isinstance(flags, (int, np.integer)):
        return "custom", int(flags) | do_not_use

    if isinstance(flags, str):
        key = flags.strip().lower()
        if key == "soft":
            mask = 0
            for name in SOFT_DQ_FLAGS:
                mask |= ROMAN_DQ_FLAGS[name]
            return "soft", mask | do_not_use
        if key == "hard":
            mask = 0
            for name in HARD_DQ_FLAGS:
                mask |= ROMAN_DQ_FLAGS[name]
            return "hard", mask | do_not_use
        # Single flag name (e.g. "JUMP_DET")
        upper = flags.strip().upper()
        if upper in ROMAN_DQ_FLAGS:
            return "custom", ROMAN_DQ_FLAGS[upper] | do_not_use
        raise ValueError(
            f"Unknown DQ mode or flag {flags!r}. Use 'soft', 'hard', an integer bitmask, "
            "or a sequence of Roman DQ flag names."
        )

    if isinstance(flags, Iterable):
        mask = 0
        for item in flags:
            if isinstance(item, (int, np.integer)):
                mask |= int(item)
            else:
                upper = str(item).strip().upper()
                if upper not in ROMAN_DQ_FLAGS:
                    raise ValueError(f"Unknown Roman DQ flag name: {item!r}")
                mask |= ROMAN_DQ_FLAGS[upper]
        return "custom", mask | do_not_use

    raise TypeError(f"Unsupported DQ mask specification: {type(flags).__name__}")


class RomanDQMask:
    """Interpret Roman WFI ``uint32`` DQ arrays into boolean bad/good pixel masks.

    ``DO_NOT_USE`` (bit 0 = 1) is always included in every mask configuration.

    Parameters
    ----------
    mode : {'soft', 'hard'}, int, or sequence of str, default='soft'
        * ``'soft'`` – ``DO_NOT_USE | SATURATED | JUMP_DET | DEAD | HOT``.
        * ``'hard'`` – ``'soft'`` plus all additional problematic calibration/detector
          flags from the Roman DQ table.
        * ``int`` or ``sequence of str`` – custom bitmask or flag names (always
          OR-ed with ``DO_NOT_USE``).
    """

    def __init__(self, mode: Union[str, int, Sequence[str]] = "soft") -> None:
        self.mode, self.bitmask = _resolve_flags_to_bitmask(mode)

    @classmethod
    def from_flags(cls, flags: Sequence[str]) -> "RomanDQMask":
        """Construct a custom :class:`RomanDQMask` from Roman DQ flag names."""
        return cls(list(flags))

    def bad_mask(self, dq: np.ndarray) -> np.ndarray:
        """Return a boolean array where ``True`` indicates flagged (bad) pixels."""
        dq_arr = np.asarray(dq)
        if np.issubdtype(dq_arr.dtype, np.floating):
            finite = np.isfinite(dq_arr)
            dq_int = np.where(finite, dq_arr, ROMAN_DQ_FLAGS["DO_NOT_USE"]).astype(np.uint64)
            return (~finite) | ((dq_int & np.uint64(self.bitmask)) != 0)
        return (dq_arr.astype(np.uint64) & np.uint64(self.bitmask)) != 0

    def good_mask(self, dq: np.ndarray) -> np.ndarray:
        """Return a boolean array where ``True`` indicates unflagged (good) pixels."""
        return ~self.bad_mask(dq)

    def describe(self) -> list[str]:
        """Return the sorted list of Roman DQ flag names enabled in this mask."""
        return [
            name
            for name, val in ROMAN_DQ_FLAGS.items()
            if val != 0 and (self.bitmask & val) != 0
        ]

    def __repr__(self) -> str:
        return f"RomanDQMask(mode={self.mode!r}, bitmask=0x{self.bitmask:x})"
