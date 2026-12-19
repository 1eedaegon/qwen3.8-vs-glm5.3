import unittest
from stats import average
class TestAverage(unittest.TestCase):
    def test_positive(self): self.assertEqual(average([2,4,6]),4)
    def test_negative(self): self.assertEqual(average([-4,0,4]),0)
    def test_none(self): self.assertEqual(average([None,3,9,None]),6)
    def test_generator(self): self.assertEqual(average(x for x in [1,2,3]),2)
    def test_empty(self):
        with self.assertRaises(ValueError): average([])
    def test_only_none(self):
        with self.assertRaises(ValueError): average([None,None])
