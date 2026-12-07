"""Регрессионные проверки найденных ошибок и математических инвариантов."""

import json
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import pandas as pd

from student_risk.config import CLASS_NAMES, FEATURES, PROJECT_ROOT, ExperimentConfig
from student_risk.data import DataError, OperationCancelled, download_dataset, parse_csv_bytes
from student_risk.data import (
    read_dataset,
    validate_features,
    validate_target,
    validate_training_data,
)
from student_risk.experiment import CANDIDATES, cross_validate, run_experiment
from student_risk.jobs import JobRunner
from student_risk.metrics import calculate_metrics
from student_risk.model import SavedModel, save_model
from student_risk.network import NeuralNetwork, softmax
from student_risk.preprocessing import Preprocessor
from student_risk.session import Session, prepare_dataset, prepare_download, prepare_model
from student_risk.splitting import stratified_folds, stratified_split
from student_risk.storage import export_predictions, read_latest_run, verify_manifest


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = read_dataset(PROJECT_ROOT / "data/uci_students.zip")

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name)
        self.small = self.frame.groupby("Target", sort=True).head(15).reset_index(drop=True)

    def tearDown(self):
        self.temporary.cleanup()

    def make_model(self, mode="onehot"):
        prep = Preprocessor(mode).fit(self.small)
        model = NeuralNetwork([len(prep.output_names), 8, 3])
        path = self.path / "model.npz"
        save_model(path, model, prep, {"test": True})
        return SavedModel(path), prep, model

    def test_real_dataset_size_and_classes(self):
        self.assertEqual(self.frame.shape, (4424, 37))
        self.assertEqual(set(self.frame.Target), set(CLASS_NAMES))
        self.assertEqual(len(validate_training_data(self.frame)), 4424)

    def test_csv_delimiters_and_bom(self):
        for delimiter in [";", ",", "\t"]:
            text = self.small.to_csv(index=False, sep=delimiter)
            frame = parse_csv_bytes(("\ufeff" + text).encode("utf-8"))
            self.assertEqual(frame.shape, self.small.shape)
            validate_training_data(frame)

    def test_duplicate_header_not_silently_renamed(self):
        with self.assertRaisesRegex(DataError, "Повторяющиеся"):
            parse_csv_bytes(b"a;a\n1;2\n3;4\n")

    def test_missing_and_nonfinite_features_rejected(self):
        with self.assertRaises(DataError):
            validate_features(self.small.drop(columns=[FEATURES[0]]))
        for bad in [np.nan, np.inf, -np.inf, "текст"]:
            frame = self.small.astype(object).copy()
            frame.loc[0, FEATURES[0]] = bad
            with self.assertRaises(DataError):
                validate_features(frame)

    def test_empty_data_rejected(self):
        with self.assertRaises(DataError):
            validate_features(self.small.iloc[:0])
        with self.assertRaises(DataError):
            parse_csv_bytes(b"a;b\n")

    def test_unknown_or_missing_target_rejected(self):
        frame = self.small.copy()
        for bad in [None, "Unknown"]:
            frame.loc[0, "Target"] = bad
            with self.assertRaises(DataError):
                validate_target(frame)
        with self.assertRaises(DataError):
            validate_target(self.small.drop(columns="Target"))

    def test_binary_and_category_codes_validated(self):
        frame = self.small.astype(object).copy()
        frame.loc[0, "Gender"] = 2
        with self.assertRaises(DataError):
            validate_features(frame)
        frame = self.small.astype(object).copy()
        frame.loc[0, "Course"] = 1.5
        with self.assertRaises(DataError):
            validate_features(frame)

    def test_corrupt_and_ambiguous_archives_rejected(self):
        file = self.path / "bad.zip"
        file.write_bytes(b"not a zip")
        with self.assertRaises(DataError):
            read_dataset(file)
        with zipfile.ZipFile(file, "w") as archive:
            archive.writestr("a.csv", "a;b\n1;2")
            archive.writestr("b.csv", "a;b\n1;2")
        with self.assertRaises(DataError):
            read_dataset(file)

    def test_train_valid_test_disjoint_and_reproducible(self):
        y = validate_target(self.frame)
        parts = stratified_split(y)
        self.assertEqual([len(x) for x in parts], [3097, 663, 664])
        self.assertEqual(len(np.unique(np.concatenate(parts))), 4424)
        for a, b in zip(parts, stratified_split(y), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_folds_cover_population_once(self):
        y = validate_target(self.small)
        folds = stratified_folds(y)
        np.testing.assert_array_equal(np.sort(np.concatenate(folds)), np.arange(len(y)))
        for fold in folds:
            self.assertEqual(set(y[fold]), {0, 1, 2})

    def test_scaling_uses_training_only(self):
        prep = Preprocessor("numeric").fit(self.small.iloc[:25])
        expected = self.small.iloc[:25][list(FEATURES)].astype(float).mean().to_numpy()
        np.testing.assert_allclose(prep.mean, expected)
        saved = prep.mean.copy()
        future = self.small.copy()
        future.loc[:, "Admission grade"] = 10000
        prep.transform(future)
        np.testing.assert_array_equal(prep.mean, saved)

    def test_unknown_categories_and_roundtrip_state(self):
        prep = Preprocessor().fit(self.small)
        future = self.small.copy()
        future.loc[0, "Course"] = 123456
        output = prep.transform(future)
        self.assertEqual(output[0, prep.output_names.index("Course=UNKNOWN")], 1)
        self.assertEqual(prep.unknown_categories(future)["Course"], 1)
        restored = Preprocessor.from_dict(prep.to_dict())
        np.testing.assert_array_equal(output, restored.transform(future))

    def test_softmax_stable(self):
        result = softmax(np.array([[10000, 10001, 9999]], dtype=float))
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result.sum(axis=1), 1)

    def test_gradient_matches_finite_difference(self):
        # Small numerical fixture tests backpropagation, not reported experiment quality.
        model = NeuralNetwork([2, 4, 3], seed=7)
        x = np.array([[0.2, -0.4], [0.7, 0.8], [-0.3, 0.1]])
        y = np.array([0, 1, 2])
        gradients, _ = model.gradients(x, y)
        epsilon = 1e-6
        for layer, row, col in [(0, 0, 1), (0, 1, 2), (1, 1, 0), (1, 2, 2)]:
            original = model.weights[layer][row, col]
            model.weights[layer][row, col] = original + epsilon
            plus = model.loss(x, y)
            model.weights[layer][row, col] = original - epsilon
            minus = model.loss(x, y)
            model.weights[layer][row, col] = original
            self.assertAlmostEqual(
                gradients[layer][row, col], (plus - minus) / (2 * epsilon), places=6
            )

    def test_model_roundtrip_and_column_order(self):
        loaded, prep, original = self.make_model()
        expected = original.predict_proba(prep.transform(self.small))
        actual = loaded.predict_proba(self.small[list(reversed(self.small.columns))])
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(actual.sum(axis=1), 1)

    def test_predict_without_target(self):
        loaded, _, _ = self.make_model()
        self.assertEqual(loaded.predict_proba(self.small.drop(columns="Target")).shape, (45, 3))

    def test_model_rejects_bad_input_and_corruption(self):
        loaded, _, _ = self.make_model()
        frame = self.small.astype(object).copy()
        frame.loc[0, FEATURES[0]] = np.nan
        with self.assertRaises(DataError):
            loaded.predict_proba(frame)
        corrupt = self.path / "bad.npz"
        corrupt.write_bytes(b"corrupt")
        with self.assertRaises(DataError):
            SavedModel(corrupt)
        with self.assertRaises(DataError):
            NeuralNetwork([4096, 4096, 3])

    def test_metrics_known_confusion_and_bad_probabilities(self):
        y = np.array([0, 0, 1, 2])
        p = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 1.0, 0], [0, 0, 1.0]])
        result = calculate_metrics(y, p)
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["dropout_recall"], 0.5)
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        for bad in [np.full((4, 3), np.nan), np.ones((4, 3))]:
            with self.assertRaises(DataError):
                calculate_metrics(y, bad)

    def test_failed_load_keeps_path_and_data_together(self):
        session = Session()
        original = prepare_dataset(PROJECT_ROOT / "data/uci_students.zip")
        session.set_dataset(original)
        bad = self.path / "bad.csv"
        bad.write_text("a;b\n1;2\n", encoding="utf-8")
        with self.assertRaises(DataError):
            session.set_dataset(prepare_dataset(bad))
        self.assertIs(session.data, original)

    def test_download_switches_both_path_and_table(self):
        session = Session()
        session.set_dataset(prepare_dataset(PROJECT_ROOT / "data/uci_students.zip"))
        new = self.small.copy()
        target = self.path / "new.zip"
        with patch("student_risk.session.download_dataset", return_value=new):
            session.set_dataset(prepare_download(target))
        self.assertEqual(session.data.path, target.resolve())
        self.assertIs(session.data.frame, new)
        self.assertEqual(session.data.profile["rows"], 45)

    def test_failed_model_load_keeps_previous_model(self):
        loaded, _, _ = self.make_model()
        session = Session()
        session.set_model(prepare_model(loaded.path))
        before = session.saved
        with self.assertRaises(DataError):
            session.set_model(prepare_model(self.path / "missing.npz"))
        self.assertIs(session.saved, before)

    def test_evaluate_rejects_unknown_labels_instead_of_zero_accuracy(self):
        loaded, _, _ = self.make_model()
        session = Session()
        session.set_dataset(prepare_dataset(PROJECT_ROOT / "data/uci_students.zip"))
        session.set_model(prepare_model(loaded.path))
        session.data.frame.loc[0, "Target"] = "wrong"
        with self.assertRaises(DataError):
            session.evaluate()

    def test_row_bounds_and_stale_result_rejected(self):
        loaded, _, _ = self.make_model()
        session = Session()
        session.set_dataset(prepare_dataset(PROJECT_ROOT / "data/uci_students.zip"))
        session.set_model(prepare_model(loaded.path))
        for number in [0, -1, 99999, "abc"]:
            with self.assertRaises(DataError):
                session.predict_row(number)
        old_revision = session.revision
        session.set_model(prepare_model(loaded.path))
        with self.assertRaises(DataError):
            session.accept_evaluation(np.ones((1, 3)) / 3, {}, old_revision)

    def test_export_contains_one_row_per_record(self):
        loaded, _, _ = self.make_model()
        target = self.path / "prediction.csv"
        export_predictions(target, self.small, loaded.predict_proba(self.small))
        result = pd.read_csv(target, sep=";")
        self.assertEqual(len(result), len(self.small))
        np.testing.assert_allclose(
            result[["score_" + n for n in CLASS_NAMES]].sum(axis=1), 1, atol=1e-9
        )

    def test_cancelled_download_preserves_existing_file(self):
        destination = self.path / "old.zip"
        destination.write_bytes(b"old contents")
        cancel = Event()
        cancel.set()
        with patch("urllib.request.urlopen") as mocked:
            response = mocked.return_value.__enter__.return_value
            response.geturl.return_value = "https://example.test/data.zip"
            with self.assertRaises(OperationCancelled):
                download_dataset(destination, "https://example.test/data.zip", cancel)
        self.assertEqual(destination.read_bytes(), b"old contents")

    def test_background_job_is_nonblocking_and_cancellable(self):
        runner = JobRunner()

        def operation(cancel, emit):
            while not cancel.wait(0.01):
                pass
            raise OperationCancelled("Отменено")

        started = time.monotonic()
        runner.start("test", operation)
        self.assertLess(time.monotonic() - started, 0.5)
        with self.assertRaises(RuntimeError):
            runner.start("second", operation)
        runner.cancel()
        events = []
        deadline = time.monotonic() + 3
        while runner.busy and time.monotonic() < deadline:
            events.extend(runner.poll())
            time.sleep(0.01)
        self.assertFalse(runner.busy)
        self.assertIn("cancelled", [event.kind for event in events])

    def test_cv_indices_never_include_final_test(self):
        y = validate_target(self.small)
        train, valid, test = stratified_split(y)
        development = np.sort(np.concatenate([train, valid]))
        config = ExperimentConfig(cv_epochs=1, linear_epochs=1, mlp_epochs=1)
        cv = cross_validate(self.small, y, development, test, CANDIDATES[0], config)
        heldout = []
        for fold in cv["folds"]:
            for name in ["train_indices", "early_stopping_indices", "heldout_indices"]:
                self.assertFalse(set(fold[name]) & set(test))
            self.assertFalse(set(fold["train_indices"]) & set(fold["heldout_indices"]))
            heldout.extend(fold["heldout_indices"])
        np.testing.assert_array_equal(np.sort(heldout), development)

    def test_cancelled_experiment_does_not_publish(self):
        source = self.path / "source.csv"
        self.small.to_csv(source, sep=";", index=False)
        output = self.path / "runs"
        cancel = Event()
        cancel.set()
        with self.assertRaises(OperationCancelled):
            run_experiment(source, output, ExperimentConfig(), cancel)
        self.assertFalse((output / "latest_run.json").exists())
        self.assertEqual(list(output.glob(".incomplete-*")), [])

    def test_complete_experiment_saved_model_matches_json(self):
        source = self.path / "source.csv"
        self.small.to_csv(source, sep=";", index=False)
        output = self.path / "runs"
        result = run_experiment(
            source, output, ExperimentConfig(linear_epochs=1, mlp_epochs=1, cv_epochs=1)
        )
        run = read_latest_run(output)
        self.assertTrue(verify_manifest(run)["verified"])
        indices = json.loads((run / "split_indices.json").read_text())["test"]
        loaded = SavedModel(run / "model4_onehot_mlp.npz")
        actual = calculate_metrics(
            validate_target(self.small)[indices], loaded.predict_proba(self.small.iloc[indices])
        )
        self.assertEqual(actual, result["models"]["onehot_mlp"]["test"])

    def test_quality_report_collects_multiple_errors(self):
        from student_risk.quality import inspect_quality

        frame = self.small.astype(object).copy()
        frame.loc[0, "Gender"] = 7
        frame.loc[1, "Course"] = "не число"
        frame.loc[2, "Admission grade"] = np.inf
        frame.loc[3, "Target"] = "Unknown"
        report = inspect_quality(frame)
        self.assertFalse(report["valid_for_prediction"])
        self.assertEqual(report["issues_total"], 4)
        self.assertEqual(len(report["details"]), 4)

    def test_threshold_counts_and_conditional_intervals(self):
        from student_risk.analysis import confidence_intervals, dropout_thresholds

        y = validate_target(self.small)
        p = np.eye(3)[y] * 0.8 + np.ones((len(y), 3)) / 15
        report = dropout_thresholds(y, p, thresholds=[0, 0.5, 1])
        self.assertEqual([row["flagged"] for row in report["rows"]], [45, 15, 0])
        intervals = confidence_intervals(y, p, repeats=50)
        self.assertEqual(
            intervals["intervals"]["accuracy"], {"estimate": 1.0, "lower": 1.0, "upper": 1.0}
        )

    def test_permutation_analysis_uses_model_feature_schema(self):
        from student_risk.analysis import permutation_importance

        loaded, _, _ = self.make_model()
        report = permutation_importance(loaded, self.small, repeats=1)
        self.assertEqual(len(report["rows"]), 36)
        self.assertEqual({row["feature"] for row in report["rows"]}, set(FEATURES))

    def test_html_report_escapes_user_supplied_names(self):
        from student_risk.analysis import diagnose_predictions
        from student_risk.reporting import analysis_html

        loaded, _, _ = self.make_model()
        diagnostics = diagnose_predictions(self.small, loaded.predict_proba(self.small))
        description = loaded.description()
        description["file"] = "<script>alert(1)</script>"
        result = analysis_html(self.small, description, diagnostics)
        self.assertNotIn("<script>", result)
        self.assertIn("&lt;script&gt;", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
