import unittest

import pandas as pd

from app import (
    AIResponseError,
    DatasetValidationError,
    compare_students,
    execute_search,
    exact_student_search,
    prepare_data,
    student_summary,
    subject_averages,
    validate_search_intent,
    validate_study_response,
)


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["S001", "Ranjith", "Mathematics", 32, 45, 80],
            ["S001", "Ranjith", "Physics", 20, 25, 80],
            ["S002", "Arun", "Mathematics", 35, 50, 95],
            ["S002", "Arun", "Physics", 30, 40, 95],
        ],
        columns=[
            "student_id",
            "name",
            "subject",
            "internal_marks",
            "external_marks",
            "attendance_pct",
        ],
    )


class PrepareDataTests(unittest.TestCase):
    def test_missing_required_column_is_rejected(self):
        frame = sample_frame().drop(columns="attendance_pct")
        with self.assertRaisesRegex(DatasetValidationError, "attendance_pct"):
            prepare_data(frame, minimum_rows=1)

    def test_empty_csv_is_rejected(self):
        with self.assertRaises(DatasetValidationError):
            prepare_data(pd.DataFrame(), minimum_rows=0)

    def test_dataset_below_sixty_rows_is_rejected_by_default(self):
        with self.assertRaisesRegex(DatasetValidationError, "at least 60"):
            prepare_data(sample_frame())

    def test_missing_marks_row_is_excluded_and_reported(self):
        frame = sample_frame()
        frame.loc[0, "internal_marks"] = None
        data, messages = prepare_data(frame, minimum_rows=1)
        self.assertEqual(len(data), 3)
        self.assertTrue(any("missing marks" in message for message in messages))

    def test_exact_duplicates_are_removed_and_reported(self):
        frame = pd.concat([sample_frame(), sample_frame().iloc[[0]]], ignore_index=True)
        data, messages = prepare_data(frame, minimum_rows=1)
        self.assertEqual(len(data), 4)
        self.assertTrue(any("exact duplicate" in message for message in messages))

    def test_conflicting_student_subject_duplicate_is_rejected(self):
        frame = pd.concat(
            [sample_frame(), sample_frame().iloc[[0]].assign(internal_marks=31)],
            ignore_index=True,
        )
        with self.assertRaisesRegex(DatasetValidationError, "non-identical"):
            prepare_data(frame, minimum_rows=1)

    def test_marks_out_of_range_are_rejected(self):
        frame = sample_frame()
        frame.loc[0, "internal_marks"] = 41
        with self.assertRaisesRegex(DatasetValidationError, "between 0 and 40"):
            prepare_data(frame, minimum_rows=1)

    def test_totals_and_subject_averages_are_pandas_calculated(self):
        data, _ = prepare_data(sample_frame(), minimum_rows=1)
        self.assertEqual(data.loc[0, "total_marks"], 77)
        math_average = subject_averages(data).set_index("subject").loc["Mathematics", "average_total"]
        self.assertEqual(math_average, 81)

    def test_student_weakest_subject_and_ranking(self):
        data, _ = prepare_data(sample_frame(), minimum_rows=1)
        summary = student_summary(data).set_index("name")
        self.assertEqual(summary.loc["Ranjith", "weakest_subject"], "Physics")
        self.assertEqual(summary.loc["Arun", "rank"], 1)

    def test_internal_marks_threshold_uses_pandas_filter(self):
        data, _ = prepare_data(sample_frame(), minimum_rows=1)
        intent = validate_search_intent(
            {
                "intent": "filter",
                "metric": "internal_marks",
                "operator": "gt",
                "value": 30,
                "subject": "Mathematics",
            },
            data,
        )
        results, _ = execute_search(data, intent)
        self.assertEqual(results["name"].tolist(), ["Ranjith", "Arun"])

    def test_attendance_filter_and_top_students(self):
        data, _ = prepare_data(sample_frame(), minimum_rows=1)
        low_attendance = validate_search_intent(
            {
                "intent": "filter",
                "metric": "attendance_pct",
                "operator": "lt",
                "value": 90,
                "subject": None,
            },
            data,
        )
        matches, _ = execute_search(data, low_attendance)
        self.assertEqual(matches["name"].unique().tolist(), ["Ranjith"])
        top, _ = execute_search(data, {"intent": "top", "limit": 1})
        self.assertEqual(top.iloc[0]["name"], "Arun")

    def test_exact_name_search_returns_student_records_without_ai(self):
        data, _ = prepare_data(sample_frame(), minimum_rows=1)
        results, description = exact_student_search(data, "arun")
        self.assertEqual(len(results), 2)
        self.assertTrue(results["name"].eq("Arun").all())
        self.assertEqual(description, "Records for Arun.")
        self.assertIsNone(exact_student_search(data, "unknown"))

    def test_student_comparison_includes_subject_winner(self):
        data, _ = prepare_data(sample_frame(), minimum_rows=1)
        comparison = compare_students(data, "Ranjith", "Arun").set_index("subject")
        self.assertEqual(comparison.loc["Mathematics", "higher total in subject"], "Arun")
        self.assertEqual(comparison.loc["Physics", "higher total in subject"], "Arun")

    def test_comparison_supports_duplicate_names_by_student_id(self):
        frame = sample_frame()
        frame.loc[frame["student_id"] == "S002", "name"] = "Ranjith"
        data, _ = prepare_data(frame, minimum_rows=1)
        comparison = compare_students(data, "S001", "S002").set_index("subject")
        self.assertIn("Ranjith (S001) total", comparison.columns)
        self.assertIn("Ranjith (S002) total", comparison.columns)

    def test_unknown_student_or_subject_is_rejected(self):
        data, _ = prepare_data(sample_frame(), minimum_rows=1)
        with self.assertRaises(AIResponseError):
            validate_search_intent(
                {
                    "intent": "weakest",
                    "subject": "Biology",
                },
                data,
            )

    def test_malformed_ai_schema_is_rejected_cleanly(self):
        data, _ = prepare_data(sample_frame(), minimum_rows=1)
        with self.assertRaises(AIResponseError):
            validate_search_intent({"intent": []}, data)
        with self.assertRaises(AIResponseError):
            validate_search_intent(
                {"intent": "top", "metric": [], "limit": 1},
                data,
            )

    def test_invalid_study_plan_numbers_or_schema_are_rejected(self):
        plan = [
            {"week": week, "focus_subject": "Physics", "tasks": ["Review key concepts"]}
            for week in range(1, 5)
        ]
        with self.assertRaises(AIResponseError):
            validate_study_response(
                {"explanation": "The student earned 45 marks.", "study_plan": plan},
                ["Mathematics", "Physics"],
            )
        with self.assertRaises(AIResponseError):
            validate_study_response(
                {"explanation": "Regular practice can build confidence.", "study_plan": plan[:3]},
                ["Mathematics", "Physics"],
            )

    def test_plan_focus_is_limited_to_pandas_weak_subjects(self):
        plan = [
            {"week": week, "focus_subject": "Mathematics", "tasks": ["Review key concepts"]}
            for week in range(1, 5)
        ]
        with self.assertRaises(AIResponseError):
            validate_study_response(
                {"explanation": "Regular practice can build confidence.", "study_plan": plan},
                ["Mathematics", "Physics"],
                ["Physics"],
            )

    def test_number_words_in_ai_explanation_are_rejected(self):
        plan = [
            {"week": week, "focus_subject": "Physics", "tasks": ["Review key concepts"]}
            for week in range(1, 5)
        ]
        with self.assertRaises(AIResponseError):
            validate_study_response(
                {
                    "explanation": "Focus on one area for regular practice.",
                    "study_plan": plan,
                },
                ["Physics"],
            )


if __name__ == "__main__":
    unittest.main()
