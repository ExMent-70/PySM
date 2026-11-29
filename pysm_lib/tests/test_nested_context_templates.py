"""Tests for nested context template expansion."""

import unittest

from pysm_lib.pysm_context import PySMContext


class NestedContextTemplateTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "wf_photo_session": {"type": "string", "value": "SCHOOL"},
            "sys_session": {"type": "json", "value": {"SCHOOL": {"prefix": "22"}}},
            "name": {"type": "string", "value": "Test_Merg"},
            "indirect": {"type": "string", "value": "{wf_photo_session}"},
        }

    def resolve(self, value):
        return PySMContext._resolve_template_from_snapshot(value, self.data)

    def test_nested_structured_path(self):
        self.assertEqual(self.resolve("{sys_session.{wf_photo_session}.prefix}"), "22")

    def test_nested_with_indirect_value_and_multiple_fields(self):
        self.assertEqual(self.resolve("{name}_{sys_session.{indirect}.prefix}"), "Test_Merg_22")

    def test_missing_values_are_preserved(self):
        self.assertEqual(self.resolve("{sys_session.{missing}.prefix}"), "{sys_session.{missing}.prefix}")
        self.assertEqual(self.resolve("{missing}"), "{missing}")

    def test_circular_values_do_not_hang(self):
        self.data["a"] = {"value": "{b}"}
        self.data["b"] = {"value": "{a}"}
        self.assertIn(self.resolve("{a}"), ("{a}", "{b}"))

    def test_existing_plain_and_dotted_templates(self):
        self.assertEqual(self.resolve("{name}_{sys_session.SCHOOL.prefix}"), "Test_Merg_22")


if __name__ == "__main__":
    unittest.main()
