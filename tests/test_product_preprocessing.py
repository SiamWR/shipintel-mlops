"""Unit tests for product preprocessing."""

import pandas as pd
import pytest

from src.data.product_preprocessing import prepare_products


@pytest.fixture
def products():
    """Provide a controlled product record."""

    return pd.DataFrame(
        {
            "product_id": ["P001"],
            "product_category_name": ["beleza_saude"],
            "product_weight_g": ["500"],
            "product_length_cm": ["30"],
            "product_height_cm": ["10"],
            "product_width_cm": ["20"],
        }
    )


@pytest.fixture
def translations():
    """Provide a controlled category translation lookup."""

    return pd.DataFrame(
        {
            "product_category_name": ["beleza_saude"],
            "product_category_name_english": ["health_beauty"],
        }
    )


def test_valid_product_preparation(products, translations):
    """Verify category translation and volume calculation."""

    result, report = prepare_products(
        products,
        translations,
    )

    assert len(result) == 1
    assert result.loc[0, "product_category"] == "health_beauty"

    assert result.loc[0, "product_weight_g"] == pytest.approx(500.0)

    assert result.loc[0, "product_volume_cm3"] == pytest.approx(6000.0)

    assert report["prepared_products"] == 1


def test_missing_category_handled(products, translations):
    """Verify fallback for missing product categories."""

    products.loc[0, "product_category_name"] = None

    result, report = prepare_products(
        products,
        translations,
    )

    assert result.loc[0, "product_category"] == "unknown"

    assert report["category_summary"]["missing_category_rows"] == 1


def test_untranslated_category_preserved(products, translations):
    """Verify preservation of categories without translations."""

    products.loc[0, "product_category_name"] = "unmapped_category"

    result, report = prepare_products(
        products,
        translations,
    )

    assert result.loc[0, "product_category"] == "unmapped_category"

    assert report["category_summary"]["untranslated_category_rows"] == 1


def test_zero_weight_converted_to_missing(products, translations):
    """Verify handling of suspicious zero weights."""

    products.loc[0, "product_weight_g"] = "0"

    result, report = prepare_products(
        products,
        translations,
    )

    assert pd.isna(result.loc[0, "product_weight_g"])

    assert (
        report["measurement_summary"]["product_weight_g"][
            "zero_rows_converted_to_missing"
        ]
        == 1
    )


def test_missing_dimension_preserves_missing_volume(
    products,
    translations,
):
    """Verify that missing dimensions are not imputed."""

    products.loc[0, "product_height_cm"] = None

    result, report = prepare_products(
        products,
        translations,
    )

    assert pd.isna(result.loc[0, "product_height_cm"])
    assert pd.isna(result.loc[0, "product_volume_cm3"])
    assert report["missing_volume_rows"] == 1


def test_zero_dimension_converted_to_missing(
    products,
    translations,
):
    """Verify that suspicious zero dimensions become missing."""

    products.loc[0, "product_width_cm"] = "0"

    result, _ = prepare_products(
        products,
        translations,
    )

    assert pd.isna(result.loc[0, "product_width_cm"])
    assert pd.isna(result.loc[0, "product_volume_cm3"])


@pytest.mark.parametrize(
    "invalid_value",
    ["invalid", "-100", "inf"],
)
def test_invalid_measurements_rejected(
    products,
    translations,
    invalid_value,
):
    """Reject malformed, negative and infinite measurements."""

    products.loc[0, "product_weight_g"] = invalid_value

    with pytest.raises(
        ValueError,
        match="Invalid physical measurements",
    ):
        prepare_products(
            products,
            translations,
        )


def test_duplicate_product_identifiers_rejected(
    products,
    translations,
):
    """Reject duplicate product keys."""

    duplicated_products = pd.concat(
        [products, products],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate product identifiers",
    ):
        prepare_products(
            duplicated_products,
            translations,
        )


def test_duplicate_translation_keys_rejected(
    products,
    translations,
):
    """Reject ambiguous category translation mappings."""

    duplicated_translations = pd.concat(
        [translations, translations],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate category translation keys",
    ):
        prepare_products(
            products,
            duplicated_translations,
        )


def test_original_data_not_modified(products, translations):
    """Verify that both original DataFrames remain unchanged."""

    original_products = products.copy(deep=True)

    original_translations = translations.copy(deep=True)

    prepare_products(
        products,
        translations,
    )

    pd.testing.assert_frame_equal(
        products,
        original_products,
    )

    pd.testing.assert_frame_equal(
        translations,
        original_translations,
    )
