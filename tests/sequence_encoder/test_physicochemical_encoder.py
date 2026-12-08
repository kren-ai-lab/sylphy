from __future__ import annotations

import polars as pl
import pytest

from sylphy.sequence_encoder import PhysicochemicalEncoder


def test_physicochemical_uses_bundled_aaindex() -> None:
    """The AAIndex table ships with the package, so encoding needs no network."""
    df = pl.DataFrame({"sequence": ["ACD", "DA"]})
    enc = PhysicochemicalEncoder(
        dataset=df,
        sequence_column="sequence",
        max_length=5,
        type_descriptor="aaindex",
        name_property="ANDN920101",
    )
    enc.run_process()

    assert enc.coded_dataset.shape == (2, 6)
    assert list(enc.coded_dataset.row(0, named=False)[:5]) == pytest.approx([4.35, 4.65, 4.76, 0.0, 0.0])


def test_physicochemical_uses_bundled_group_table() -> None:
    df = pl.DataFrame({"sequence": ["AR"]})
    enc = PhysicochemicalEncoder(
        dataset=df, max_length=2, type_descriptor="group_based", name_property="Group_0"
    )
    enc.run_process()

    assert enc.coded_dataset.row(0, named=False)[:2] == pytest.approx((290.40675, 172.57738))


def test_physicochemical_raises_on_unknown_property() -> None:
    df = pl.DataFrame({"sequence": ["A"]})
    with pytest.raises(ValueError, match=r"Property 'NON_EXISTENT' not found"):
        PhysicochemicalEncoder(dataset=df, name_property="NON_EXISTENT")
