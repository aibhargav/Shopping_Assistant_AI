"""Unit tests for ShopMate AI shared schemas in common.py.

Run from the directory containing common.py:
    python -m pip install "pydantic>=2,<3"
    python -m unittest -v test_common.py
"""

import unittest
from datetime import date

from pydantic import ValidationError

from common import (
    AgentName,
    Category,
    FiniteNonNegative,
    Intent,
    Marketplace,
    Money,
    NonEmptyStr,
    SchemaModel,
    SourceRef,
    Status,
    ToolError,
    Verdict,
    AttrSource,
)


class TestCommonAliases(unittest.TestCase):
    def test_non_empty_string_strips_whitespace(self):
        # StringConstraints strips surrounding whitespace.
        from common import NonEmptyStr

        class Example(SchemaModel):
            value: NonEmptyStr

        self.assertEqual(Example(value="  hello  ").value, "hello")

    def test_non_empty_string_rejects_empty_and_whitespace(self):
        from common import NonEmptyStr

        class Example(SchemaModel):
            value: NonEmptyStr

        for value in ("", "   ", "\t\n"):
            with self.subTest(value=repr(value)):
                with self.assertRaises(ValidationError):
                    Example(value=value)

    def test_finite_non_negative_accepts_zero_and_positive(self):
        from common import FiniteNonNegative

        class Example(SchemaModel):
            value: FiniteNonNegative

        self.assertEqual(Example(value=0).value, 0)
        self.assertEqual(Example(value=12.5).value, 12.5)

    def test_finite_non_negative_rejects_negative_and_non_finite(self):
        from common import FiniteNonNegative

        class Example(SchemaModel):
            value: FiniteNonNegative

        for value in (-1, float("inf"), float("-inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    Example(value=value)


class TestMoney(unittest.TestCase):
    def test_valid_money_uses_inr_by_default(self):
        money = Money(amount=59999)
        self.assertEqual(money.amount, 59999)
        self.assertEqual(money.currency, "INR")

    def test_valid_explicit_currency(self):
        money = Money(amount=100, currency="USD")
        self.assertEqual(money.currency, "USD")

    def test_rejects_negative_amount(self):
        with self.assertRaises(ValidationError):
            Money(amount=-100)

    def test_rejects_non_finite_amount(self):
        for value in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    Money(amount=value)

    def test_rejects_invalid_currency_format(self):
        for currency in ("inr", "IN", "INRR", "12R", ""):
            with self.subTest(currency=currency):
                with self.assertRaises(ValidationError):
                    Money(amount=100, currency=currency)

    def test_rejects_unknown_fields(self):
        with self.assertRaises(ValidationError):
            Money(amount=100, unexpected_field="not allowed")

    def test_assignment_is_validated(self):
        money = Money(amount=100)
        with self.assertRaises(ValidationError):
            money.amount = -1


class TestToolError(unittest.TestCase):
    def test_valid_tool_error(self):
        error = ToolError(
            code="TIMEOUT",
            message="Marketplace request timed out",
            retryable=True,
            source="amazon",
            subject_id="listing-123",
        )
        self.assertEqual(error.code, "TIMEOUT")
        self.assertTrue(error.retryable)
        self.assertEqual(error.source, "amazon")
        self.assertEqual(error.subject_id, "listing-123")

    def test_rejects_invalid_error_code(self):
        with self.assertRaises(ValidationError):
            ToolError(code="BAD_CODE", message="Something failed")

    def test_rejects_empty_or_whitespace_message(self):
        for message in ("", "   ", "\t\n"):
            with self.subTest(message=repr(message)):
                with self.assertRaises(ValidationError):
                    ToolError(code="TIMEOUT", message=message)

    def test_optional_fields_default_to_none(self):
        error = ToolError(code="UNKNOWN", message="Unknown failure")
        self.assertIsNone(error.source)
        self.assertIsNone(error.subject_id)
        self.assertFalse(error.retryable)


class TestSourceRef(unittest.TestCase):
    def test_valid_source_reference(self):
        source = SourceRef(
            source_id="knowledge-001",
            title="Laptop processor guide",
            url="https://example.com/processor-guide",
            published=date(2026, 11, 28),
        )
        self.assertEqual(source.source_id, "knowledge-001")
        self.assertEqual(source.title, "Laptop processor guide")
        self.assertEqual(source.published, date(2026, 11, 28))
        self.assertEqual(str(source.url), "https://example.com/processor-guide")

    def test_optional_fields_can_be_omitted(self):
        source = SourceRef(
            source_id="knowledge-002",
            title="RAM basics",
        )
        self.assertIsNone(source.url)
        self.assertIsNone(source.published)

    def test_rejects_invalid_url(self):
        with self.assertRaises(ValidationError):
            SourceRef(
                source_id="knowledge-003",
                title="Invalid source",
                url="not-a-valid-url",
            )

    def test_rejects_blank_source_id_and_title(self):
        with self.assertRaises(ValidationError):
            SourceRef(source_id="   ", title="Valid title")

        with self.assertRaises(ValidationError):
            SourceRef(source_id="valid-id", title="   ")


class TestSharedConfiguration(unittest.TestCase):
    def test_base_schema_rejects_extra_fields(self):
        with self.assertRaises(ValidationError):
            Money(amount=100, extra_key="unexpected")

    def test_enum_aliases_contain_expected_values(self):
        # These assertions guard against accidental edits to shared contracts.
        self.assertEqual(Category.__args__, ("laptop", "smartphone", "tablet"))
        self.assertEqual(Marketplace.__args__, ("amazon", "flipkart"))
        self.assertIn("NEW_SEARCH", Intent.__args__)
        self.assertIn("recommendation", AgentName.__args__)
        self.assertEqual(Status.__args__, ("success", "partial", "failed"))
        self.assertEqual(Verdict.__args__, ("pass", "fail", "unverified"))
        self.assertIn("spec_block", AttrSource.__args__)


if __name__ == "__main__":
    unittest.main(verbosity=2)
