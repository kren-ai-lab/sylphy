from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from sylphy.sequence_encoder import (
    FFTEncoder,
    FrequencyEncoder,
    KMerEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    PhysicochemicalEncoder,
    create_encoder,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_factory_known_aliases(toy_df: pl.DataFrame) -> None:
    """Verify factory creates correct encoder for all known aliases."""
    cases: dict[str, type] = {
        "ordinal": OrdinalEncoder,
        "one_hot": OneHotEncoder,
        "onehot": OneHotEncoder,
        "frequency": FrequencyEncoder,
        "kmers": KMerEncoder,
        "kmer": KMerEncoder,
        "tfidf": KMerEncoder,
        "physicochemical": PhysicochemicalEncoder,
        "physchem": PhysicochemicalEncoder,
        "aaindex": PhysicochemicalEncoder,
        "fft": FFTEncoder,
    }
    for key, cls in cases.items():
        enc = create_encoder(key, dataset=toy_df, max_length=8)
        assert isinstance(enc, cls)


def test_factory_unknown_raises() -> None:
    """Verify factory raises ValueError for unknown encoder names."""
    with pytest.raises(ValueError, match=r"Unknown encoder 'nope'"):
        create_encoder("nope", dataset=pl.DataFrame({"sequence": ["AAA"]}))


def test_export_encoder_matches_cli_format(tmp_path: Path) -> None:
    """API export is keyed by id and carries no sequence column."""
    df = pl.DataFrame({"id": ["a", "b"], "sequence": ["ACD", "WYV"]})
    enc = create_encoder("ordinal", dataset=df, max_length=4)
    enc.run_process()
    out = tmp_path / "o.csv"
    enc.export_encoder(out)
    got = pl.read_csv(out)
    assert got.columns[0] == "id"
    assert "sequence" not in got.columns
    assert got["id"].to_list() == ["a", "b"]


def test_export_encoder_rejects_bad_ids(tmp_path: Path) -> None:
    """Missing or duplicated ids raise the library's DataError."""
    from sylphy.exceptions import DataError

    kw = {"sequence_column": "sequence", "max_length": 4}
    for df in (
        pl.DataFrame({"sequence": ["ACD", "WYV"]}),
        pl.DataFrame({"id": ["x", "x"], "sequence": ["ACD", "WYV"]}),
    ):
        enc = OrdinalEncoder(dataset=df, **kw)
        enc.run_process()
        with pytest.raises(DataError):
            enc.export_encoder(tmp_path / "o.csv")
