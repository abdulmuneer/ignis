import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.calculator import divide, multiply


class CalculatorTest(unittest.TestCase):
    def test_divide_normal_values(self):
        self.assertEqual(divide(8, 2), 4)

    def test_divide_by_zero_returns_none(self):
        self.assertIsNone(divide(8, 0))

    def test_multiply(self):
        self.assertEqual(multiply(3, 4), 12)


if __name__ == '__main__':
    unittest.main()
