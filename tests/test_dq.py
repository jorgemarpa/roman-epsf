import numpy as np
import pandas as pd
import pytest

from roman_epsf import (
    HARD_DQ_FLAGS,
    ROMAN_DQ_FLAGS,
    SOFT_DQ_FLAGS,
    RomanDQMask,
    extract_star_cutouts,
)


def test_roman_dq_mask_presets_and_do_not_use_invariant():
    soft = RomanDQMask("soft")
    hard = RomanDQMask("hard")

    assert soft.mode == "soft"
    assert hard.mode == "hard"
    for name in SOFT_DQ_FLAGS:
        assert (soft.bitmask & ROMAN_DQ_FLAGS[name]) != 0
    for name in HARD_DQ_FLAGS:
        assert (hard.bitmask & ROMAN_DQ_FLAGS[name]) != 0

    # Custom mask without DO_NOT_USE still enforces DO_NOT_USE
    custom = RomanDQMask(["JUMP_DET"])
    assert (custom.bitmask & ROMAN_DQ_FLAGS["DO_NOT_USE"]) != 0
    assert (custom.bitmask & ROMAN_DQ_FLAGS["JUMP_DET"]) != 0
    assert (custom.bitmask & ROMAN_DQ_FLAGS["SATURATED"]) == 0

    # Integer bitmask 0 still enforces DO_NOT_USE
    zero_custom = RomanDQMask(0)
    assert zero_custom.bitmask == ROMAN_DQ_FLAGS["DO_NOT_USE"]

    with pytest.raises(ValueError):
        RomanDQMask("not_a_flag")


def test_roman_dq_mask_arrays():
    dq = np.array(
        [
            [0, ROMAN_DQ_FLAGS["DO_NOT_USE"], ROMAN_DQ_FLAGS["JUMP_DET"]],
            [ROMAN_DQ_FLAGS["PERSISTENCE"], ROMAN_DQ_FLAGS["HOT"], ROMAN_DQ_FLAGS["WARM"]],
        ],
        dtype=np.uint32,
    )

    soft_bad = RomanDQMask("soft").bad_mask(dq)
    expected_soft = np.array([[False, True, True], [False, True, False]])
    assert np.array_equal(soft_bad, expected_soft)

    hard_bad = RomanDQMask("hard").bad_mask(dq)
    expected_hard = np.array([[False, True, True], [True, True, True]])
    assert np.array_equal(hard_bad, expected_hard)


def test_extract_star_cutouts_uses_roman_dq_mask():
    rng = np.random.default_rng(0)
    img = rng.normal(10.0, 0.5, size=(60, 60))
    yy, xx = np.mgrid[0:60, 0:60]
    img += 500.0 * np.exp(-0.5 * (((xx - 30.0) ** 2 + (yy - 30.0) ** 2) / 1.5 ** 2))

    dq = np.zeros((60, 60), dtype=np.uint32)
    dq[30, 31] = ROMAN_DQ_FLAGS["JUMP_DET"]  # flagged by default "soft"

    stars = pd.DataFrame({"x_pix": [30.0], "y_pix": [30.0]})
    nd, _, _, _ = extract_star_cutouts(img, dq, stars, cutout_size=15, background="global")
    assert bool(nd.mask[30, 31]) is True
