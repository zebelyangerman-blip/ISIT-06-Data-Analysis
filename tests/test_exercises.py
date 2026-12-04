"""Проверки содержания, пропусков, границ и чисел, показанных на графиках."""

import hashlib
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import (
    ROOT, DATA, load_titanic, integer_sequence, maximum_age,
    female_passengers, survival_by_port, age_quartiles, age_summary,
    class_survival_plot, age_survival_plot,
)


class TestExercises(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_titanic()

    def test_original_files_are_unchanged(self):
        expected = {
            "titanic.csv": "7d118fef8b6ccf7f81111877bc388536f7b1e498a655e3d649d19aaa010e9f6f",
            "test.csv": "56023b9948236f3c7a1c9448fcf418b283e109ef177fa8c7e069158dd7dd52b2",
        }
        for name, digest in expected.items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest(), digest)

    def test_input_dimensions_and_target(self):
        self.assertEqual(self.df.shape, (891, 12))
        self.assertEqual(set(self.df["Survived"]), {0, 1})
        test_data = pd.read_csv(ROOT / "data" / "test.csv")
        self.assertEqual(test_data.shape, (418, 11))
        self.assertNotIn("Survived", test_data.columns)

    def test_6_2_inclusive_range(self):
        np.testing.assert_array_equal(integer_sequence(), list(range(1, 11)))
        self.assertEqual(np.max(integer_sequence()), 10)

    def test_6_3_source_maximum(self):
        self.assertEqual(maximum_age(self.df), 80.0)
        self.assertEqual(self.df["Age"].isna().sum(), 177)

    def test_6_3_ignore_missing_without_mutation(self):
        sample = pd.DataFrame({"Age": [12.0, np.nan, 70.0]})
        original = sample.copy(deep=True)
        self.assertEqual(maximum_age(sample), 70.0)
        pd.testing.assert_frame_equal(sample, original)

    def test_6_3_no_known_age(self):
        for ages in ([], [np.nan, np.nan]):
            with self.subTest(ages=ages):
                with self.assertRaisesRegex(ValueError, "нет известного возраста"):
                    maximum_age(pd.DataFrame({"Age": ages}))

    def test_6_4_all_women_and_unchanged_source(self):
        before = self.df.copy(deep=True)
        women = female_passengers(self.df)
        self.assertEqual(len(women), 314)
        self.assertTrue(women["Sex"].eq("female").all())
        self.assertEqual(women.columns.tolist(), self.df.columns.tolist())
        self.assertEqual(women["PassengerId"].iloc[0], 2)
        pd.testing.assert_frame_equal(self.df, before)

    def test_6_4_missing_and_other_sex(self):
        sample = pd.DataFrame({"Sex": ["male", None, "female", "female"], "Age": [20, 30, None, 60]})
        women = female_passengers(sample)
        self.assertEqual(women.index.tolist(), [2, 3])
        self.assertTrue(pd.isna(women.iloc[0]["Age"]))

    def test_6_5_exact_port_rates(self):
        result = survival_by_port(self.df)
        self.assertEqual(result["Embarked"].tolist(), ["C", "Q", "S"])
        np.testing.assert_allclose(result["Survived"], [93 / 168, 30 / 77, 217 / 644])

    def test_6_5_unknown_port_not_imputed(self):
        sample = pd.DataFrame({"Embarked": ["C", "C", None, "S"], "Survived": [1, 0, 1, 0]})
        original = sample.copy(deep=True)
        result = survival_by_port(sample).set_index("Embarked")["Survived"].to_dict()
        self.assertEqual(result, {"C": 0.5, "S": 0.0})
        pd.testing.assert_frame_equal(sample, original)

    def test_6_7_quartiles_and_unknown_ages(self):
        ranged, edges = age_quartiles(self.df)
        np.testing.assert_allclose(edges, [0.42, 20.125, 28.0, 38.0, 80.0])
        self.assertTrue(ranged["Age_Range"].isna().equals(self.df["Age"].isna()))
        summary = age_summary(ranged)
        self.assertEqual(summary["Passengers"].tolist(), [179, 183, 175, 177])
        self.assertEqual(summary["Survivors"].tolist(), [82, 66, 76, 66])
        np.testing.assert_allclose(summary["Survival_Rate"], [82 / 179, 66 / 183, 76 / 175, 66 / 177])

    def test_6_7_does_not_modify_original(self):
        before = self.df.copy(deep=True)
        age_quartiles(self.df)
        pd.testing.assert_frame_equal(before, self.df)
        self.assertNotIn("Age_Range", self.df.columns)

    def test_6_7_minimum_maximum_and_closed_right_edges(self):
        ranged, _ = age_quartiles(self.df)
        categories = ranged["Age_Range"].cat.categories
        for age, expected_category in ((0.42, 0), (28.0, 1), (38.0, 2), (80.0, 3)):
            with self.subTest(age=age):
                selected = ranged.loc[ranged["Age"] == age, "Age_Range"]
                self.assertGreater(len(selected), 0)
                self.assertTrue((selected == categories[expected_category]).all())

    def test_6_6_counts_account_for_all_passengers(self):
        counts = self.df.groupby(["Pclass", "Sex", "Survived"]).size()
        self.assertEqual(int(counts.sum()), 891)
        self.assertEqual(int(self.df["Survived"].sum()), 342)
        self.assertEqual(int(counts.loc[(3, "male", 0)]), 300)
        self.assertEqual(int(counts.loc[(1, "female", 1)]), 91)

    def test_6_6_countplot_bar_values(self):
        fig = class_survival_plot(self.df)
        try:
            expected = [[77, 3, 45, 91], [91, 6, 17, 70], [300, 72, 47, 72]]
            for ax, values in zip(fig.axes, expected):
                heights = [bar.get_height() for container in ax.containers for bar in container]
                np.testing.assert_allclose(heights, values)
        finally:
            plt.close(fig)

    def test_6_7_barplot_rates_and_counts(self):
        ranged, _ = age_quartiles(self.df)
        fig = age_survival_plot(ranged)
        try:
            heights = [[bar.get_height() for container in ax.containers for bar in container] for ax in fig.axes]
            np.testing.assert_allclose(heights[0], [82 / 179, 66 / 183, 76 / 175, 66 / 177])
            np.testing.assert_allclose(heights[1], [82, 66, 76, 66])
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
