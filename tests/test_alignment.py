"""Exact gather map: absent ids are -1 and become NaN; duplicates are refused."""
import numpy as np
import pytest

from quant_engine.api import Refusal, gather, gather_map


def test_absent_ids_never_take_the_last_row():
    gmap = gather_map(np.array([1, 5, 9]), np.array([9, 1]))
    assert gmap.tolist() == [1, -1, 0]
    out = gather(np.array([[90.0], [10.0]]), gmap)
    assert out[0, 0] == 10.0 and np.isnan(out[1, 0]) and out[2, 0] == 90.0


def test_empty_source_and_duplicates():
    assert gather_map(np.array([3, 4]), np.array([], dtype=np.int64)).tolist() == [-1, -1]
    with pytest.raises(Refusal):
        gather_map(np.array([1]), np.array([2, 2]))
