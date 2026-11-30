"""Unit tests for reusable dataset ingestion."""

import pandas as pd
import pytest

from src.data.ingestion import load_table


@pytest.fixture
def schemas():
    """Provide a controlled dataset contract."""

    return {
        "customers": {
            "filename": "customers.csv",
            "required_columns": [
                "customer_id",
                "customer_zip_code_prefix",
            ],
        }
    }


def test_load_valid_table(tmp_path, schemas):
    """Verify loading and preservation of leading zeros."""

    file_path = tmp_path / "customers.csv"

    file_path.write_text(
        "customer_id,customer_zip_code_prefix\nC001,01234\nC002,56789\n",
        encoding="utf-8",
    )

    result = load_table(
        "customers",
        schemas,
        tmp_path,
    )

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2

    assert result.loc[0, "customer_zip_code_prefix"] == "01234"


def test_missing_dataset_file(tmp_path, schemas):
    """Verify missing dataset detection."""

    with pytest.raises(FileNotFoundError):
        load_table(
            "customers",
            schemas,
            tmp_path,
        )


def test_missing_required_columns(tmp_path, schemas):
    """Verify rejection of incomplete schemas."""

    file_path = tmp_path / "customers.csv"

    file_path.write_text(
        "customer_id\nC001\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="missing required columns",
    ):
        load_table(
            "customers",
            schemas,
            tmp_path,
        )


def test_empty_dataset_rejected(tmp_path, schemas):
    """Verify rejection of datasets without records."""

    file_path = tmp_path / "customers.csv"

    file_path.write_text(
        "customer_id,customer_zip_code_prefix\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="contains no records",
    ):
        load_table(
            "customers",
            schemas,
            tmp_path,
        )
