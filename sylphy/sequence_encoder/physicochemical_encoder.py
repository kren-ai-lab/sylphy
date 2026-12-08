"""Implement physicochemical-property encoding for sequence datasets."""

from __future__ import annotations

import logging
from importlib.resources import files

import polars as pl

from sylphy.exceptions import SylphyRuntimeError

from .encoder_base import EncoderBase, encode_physicochemical


class PhysicochemicalEncoder(EncoderBase):
    """Encode sequences using a selected physicochemical property (e.g., AAIndex).

    Notes:
        Residues missing from the property table are encoded as ``0.0``.

    """

    def __init__(
        self,
        dataset: pl.DataFrame | None = None,
        sequence_column: str | None = None,
        max_length: int = 1024,
        type_descriptor: str = "aaindex",
        name_property: str = "ANDN920101",
        *,
        allow_extended: bool = False,
        allow_unknown: bool = False,
        debug: bool = False,
        debug_mode: int = logging.INFO,
    ) -> None:
        """Initialize the physicochemical encoder."""
        super().__init__(
            dataset=dataset,
            sequence_column=sequence_column or "sequence",
            max_length=max_length,
            allow_extended=allow_extended,
            allow_unknown=allow_unknown,
            debug=debug,
            debug_mode=debug_mode,
            name_logging=PhysicochemicalEncoder.__name__,
        )

        self.name_property = name_property
        # _prop_map: residue (uppercase) → float value for name_property
        self._prop_map = self._load_prop_map(type_descriptor)

    def _load_prop_map(self, type_descriptor: str = "aaindex") -> dict[str, float]:
        """Load descriptor data and return a residue → value mapping for the chosen property."""
        if type_descriptor not in {"aaindex", "group_based"}:
            msg = f"Unsupported descriptor type: {type_descriptor}. Must be 'aaindex' or 'group_based'."
            self.__logger__.error(msg)
            raise ValueError(msg)

        filename = "aaindex_encoders.csv" if type_descriptor == "aaindex" else "cluster_encoders.csv"
        df = pl.read_csv(files("sylphy.resources").joinpath(filename).read_bytes())

        # First column is the residue key
        residue_col = df.columns[0]
        df = df.with_columns(pl.col(residue_col).cast(pl.String).str.to_uppercase())

        if self.name_property not in df.columns:
            msg = f"Property '{self.name_property}' not found in descriptor file."
            self.__logger__.error(msg)
            raise ValueError(msg)

        return dict(
            zip(
                df[residue_col].to_list(),
                df[self.name_property].cast(pl.Float64).to_list(),
                strict=True,
            )
        )

    def _encode_all(self) -> None:
        try:
            self.__logger__.info("Encoding dataset with physicochemical property: %s", self.name_property)
            sequences = self.dataset[self.sequence_column].to_list()
            matrix = encode_physicochemical(sequences, self._prop_map, self.max_length)
            self._finalize_encoding(sequences, matrix)
            self.__logger__.info("Encoding complete. Shape: %s", self.coded_dataset.shape)
        except Exception as e:
            self.__logger__.error("Error encoding dataset: %s", e)
            msg = "Failed to encode dataset."
            raise SylphyRuntimeError(msg) from e

    def run_process(self) -> None:
        """Encode validated sequences using the configured descriptor property."""
        self.__logger__.info("Running physicochemical encoding.")
        self._encode_all()
