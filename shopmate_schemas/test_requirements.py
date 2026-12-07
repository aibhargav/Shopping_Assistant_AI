"""Unit tests for requirements.py.

Run from the project root (the directory containing shopmate_schemas/):
    python -m unittest -v shopmate_schemas.test_requirements
"""

import unittest
from pydantic import ValidationError

from shopmate_schemas.requirements import (
    Budget, Constraint, ProductPreferences, ProductRequirements, SearchRequest,
)


def constraint(
    constraint_id="c1", field="ram_gb", op="gte", value=16, **kwargs
):
    return Constraint(
        constraint_id=constraint_id, field=field, op=op, value=value, **kwargs
    )


class TestConstraint(unittest.TestCase):
    def test_valid_numeric_boolean_and_string_values(self):
        self.assertEqual(constraint(value=16).value, 16)
        self.assertIs(
            constraint(field="touchscreen", op="eq", value=True).value, True
        )
        self.assertEqual(
            constraint(field="cpu_family", op="eq", value="ryzen").value,
            "ryzen",
        )

    def test_in_requires_nonempty_list(self):
        self.assertEqual(
            constraint(op="in", value=["amd", "intel"]).value,
            ["amd", "intel"],
        )
        for value in ("amd", []):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                constraint(op="in", value=value)

    def test_contains_accepts_string_or_list(self):
        self.assertEqual(
            constraint(op="contains", value="IPS").value, "IPS"
        )
        self.assertEqual(
            constraint(op="contains", value=["wifi"]).value, ["wifi"]
        )

    def test_contains_rejects_numeric_and_boolean_values(self):
        for value in (16, True):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                constraint(op="contains", value=value)

    def test_numeric_operators_require_numeric_non_boolean_values(self):
        for op in ("gte", "lte", "gt", "lt"):
            self.assertEqual(constraint(op=op, value=16).value, 16)
            for value in ("16", True, ["16"]):
                with self.subTest(op=op, value=value):
                    with self.assertRaises(ValidationError):
                        constraint(op=op, value=value)

    def test_rejects_non_finite_float(self):
        for value in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                constraint(value=value)

    def test_strips_and_rejects_blank_ids_and_fields(self):
        item = constraint(constraint_id=" c1 ", field=" ram_gb ")
        self.assertEqual(item.constraint_id, "c1")
        self.assertEqual(item.field, "ram_gb")
        for kwargs in ({"constraint_id": " "}, {"field": " "}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                constraint(**kwargs)

    def test_weight_boundaries_and_invalid_values(self):
        self.assertEqual(constraint(weight=0).weight, 0)
        self.assertEqual(constraint(weight=1).weight, 1)
        for weight in (-0.1, 1.1, float("inf"), float("nan")):
            with self.subTest(weight=weight), self.assertRaises(ValidationError):
                constraint(weight=weight)


class TestBudget(unittest.TestCase):
    def test_defaults(self):
        budget = Budget()
        self.assertIsNone(budget.min_price)
        self.assertIsNone(budget.max_price)
        self.assertEqual(budget.currency, "INR")
        self.assertTrue(budget.inclusive)

    def test_valid_range_and_equal_bounds(self):
        self.assertEqual(Budget(min_price=30000, max_price=60000).max_price, 60000)
        self.assertEqual(
            Budget(min_price=50000, max_price=50000).min_price, 50000
        )

    def test_rejects_reversed_range(self):
        with self.assertRaises(ValidationError):
            Budget(min_price=60001, max_price=60000)

    def test_rejects_negative_and_nonfinite_prices(self):
        for value in (-1, float("inf"), float("-inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                Budget(max_price=value)

    def test_rejects_invalid_currency_format(self):
        for currency in ("inr", "IN", "INRR", "12R", ""):
            with self.subTest(currency=currency), self.assertRaises(ValidationError):
                Budget(currency=currency)


class TestProductRequirements(unittest.TestCase):
    def test_defaults(self):
        item = ProductRequirements()
        self.assertEqual(item.condition, ["new"])
        self.assertEqual(item.constraints, [])

    def test_brand_names_are_trimmed(self):
        item = ProductRequirements(brands_include=[" HP ", "Lenovo"])
        self.assertEqual(item.brands_include, ["HP", "Lenovo"])

    def test_rejects_blank_or_duplicate_brands(self):
        for brands in ([" "], ["HP", " hp "]):
            with self.subTest(brands=brands), self.assertRaises(ValidationError):
                ProductRequirements(brands_include=brands)

    def test_rejects_brand_in_both_include_and_exclude(self):
        with self.assertRaises(ValidationError):
            ProductRequirements(
                brands_include=[" HP "], brands_exclude=["hp"]
            )

    def test_rejects_duplicate_constraint_ids(self):
        with self.assertRaises(ValidationError):
            ProductRequirements(
                constraints=[constraint(), constraint(value=32)]
            )

    def test_condition_must_be_nonempty_and_unique(self):
        for conditions in ([], ["new", "new"]):
            with self.subTest(conditions=conditions), self.assertRaises(ValidationError):
                ProductRequirements(condition=conditions)


class TestProductPreferences(unittest.TestCase):
    def test_normalizes_preferred_brands(self):
        item = ProductPreferences(preferred_brands=[" ASUS "])
        self.assertEqual(item.preferred_brands, ["ASUS"])

    def test_rejects_blank_and_duplicate_preferred_brands(self):
        for brands in ([" "], ["Dell", " dell "]):
            with self.subTest(brands=brands), self.assertRaises(ValidationError):
                ProductPreferences(preferred_brands=brands)

    def test_rejects_duplicate_preference_constraint_ids(self):
        with self.assertRaises(ValidationError):
            ProductPreferences(constraints=[constraint(), constraint(value=32)])


class TestSearchRequest(unittest.TestCase):
    def make_request(self, **kwargs):
        data = {"category": "laptop", "requirements": ProductRequirements()}
        data.update(kwargs)
        return SearchRequest(**data)

    def test_defaults(self):
        item = self.make_request()
        self.assertEqual(item.marketplaces, ["amazon", "flipkart"])
        self.assertEqual(item.max_candidates, 12)
        self.assertEqual(item.version, 1)

    def test_usage_is_trimmed(self):
        item = self.make_request(usage=[" programming "])
        self.assertEqual(item.usage, ["programming"])

    def test_rejects_blank_or_case_insensitive_duplicate_usage(self):
        for usage in ([" "], ["Programming", " programming "]):
            with self.subTest(usage=usage), self.assertRaises(ValidationError):
                self.make_request(usage=usage)

    def test_rejects_duplicate_marketplaces(self):
        with self.assertRaises(ValidationError):
            self.make_request(marketplaces=["amazon", "amazon"])

    def test_validates_candidate_limit_and_version(self):
        for field, value in (
            ("max_candidates", 0), ("max_candidates", 31),
            ("max_candidates", "12"), ("version", 0), ("version", "1"),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValidationError):
                self.make_request(**{field: value})

    def test_rejects_constraint_id_collision_across_hard_and_soft_lists(self):
        hard = ProductRequirements(constraints=[constraint(constraint_id="same")])
        soft = ProductPreferences(
            constraints=[constraint(constraint_id="same", field="weight_kg", op="lte", value=2.0)]
        )
        with self.assertRaises(ValidationError):
            self.make_request(requirements=hard, preferences=soft)

    def test_accepts_distinct_hard_and_soft_constraint_ids(self):
        hard = ProductRequirements(constraints=[constraint(constraint_id="c1")])
        soft = ProductPreferences(
            constraints=[
                constraint(
                    constraint_id="p1", field="weight_kg", op="lte", value=2.0
                )
            ]
        )
        item = self.make_request(requirements=hard, preferences=soft)
        self.assertEqual(len(item.requirements.constraints), 1)
        self.assertEqual(len(item.preferences.constraints), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
