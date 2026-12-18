import unittest

from diagnostics.compare_critic_runtime_results import numeric_differences


class RuntimeDifferenceTest(unittest.TestCase):
    def test_wall_time_is_observational(self):
        self.assertEqual(numeric_differences({"step": 200, "wall_seconds": 1.},
                                             {"step": 200, "wall_seconds": 99.}), [])

    def test_changed_prediction_is_quantified(self):
        rows = numeric_differences([{"q": 2.}], [{"q": 2.25}])
        self.assertEqual(rows, [{"field": "[0].q", "previous": 2., "isolated_cpu": 2.25,
                                 "absolute_difference": .25}])

    def test_changed_selection_is_reported_without_concealment(self):
        rows = numeric_differences({"selected_candidate": "actor"},
                                  {"selected_candidate": "random_1"})
        self.assertTrue(rows[0]["nonnumerical_value_changed"])
        self.assertEqual(rows[0]["isolated_cpu"], "random_1")

    def test_different_observation_schema_is_rejected(self):
        with self.assertRaises(ValueError):
            numeric_differences({"q": 1.}, {"q": 1., "extra": 2.})


if __name__ == "__main__":
    unittest.main()
