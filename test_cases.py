"""Boundary tests for a simple numeric helper."""
import unittest


def summarize_numbers(values):
    """Return count, minimum, maximum and mean for a non-empty list."""
    if values is None or len(values) == 0:
        raise ValueError("values must contain at least one number")
    numbers = [float(value) for value in values]
    return {
        "count": len(numbers),
        "min": min(numbers),
        "max": max(numbers),
        "mean": sum(numbers) / len(numbers),
    }


class TestSummarizeNumbers(unittest.TestCase):
    def test_empty_input(self):
        with self.assertRaises(ValueError):
            summarize_numbers([])

    def test_none_input(self):
        with self.assertRaises(ValueError):
            summarize_numbers(None)

    def test_single_item(self):
        self.assertEqual(summarize_numbers([5])["mean"], 5.0)

    def test_zero_and_negative(self):
        result = summarize_numbers([0, -2, 2])
        self.assertEqual(result["min"], -2.0)
        self.assertEqual(result["max"], 2.0)
        self.assertEqual(result["mean"], 0.0)

    def test_duplicates(self):
        result = summarize_numbers([4, 4, 4])
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["mean"], 4.0)


if __name__ == "__main__":
    unittest.main()
