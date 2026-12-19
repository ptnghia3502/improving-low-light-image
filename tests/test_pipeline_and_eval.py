"""Unit and integration tests for research pipeline, DSP stages, diagnostics, and Flask app."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import app as web_app
from core.config import (
    BenchmarkConfig,
    DetectorConfig,
    ExperimentConfig,
    SimulationConfig,
    SplitConfig,
    load_experiment_config,
)
from core.detection import Detection, Detector, GroundTruth, UltralyticsDetector
from core.diagnostics import compute_fft2_spectrum, compute_high_freq_energy_ratio
from core.enhancers import (
    BilateralDenoiser,
    GammaClaheYEnhancer,
    MedianDenoiser,
    PipelineConfig,
    WienerDenoiser,
    run_experiment_pipelines_sequential,
)
from core.evaluation import (
    bootstrap_delta_map_ci,
    compute_psnr,
    compute_ssim,
    evaluate_predictions,
    summarize_brightness_curve,
)
from core.experiment import run_experiment
from scripts.prepare_manifest import build_exdark_manifest, build_syn_manifest
from core.simulation import create_illumination_field, simulate_low_light


class _MockBoxTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def cpu(self) -> "_MockBoxTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _MockBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = _MockBoxTensor(xyxy)
        self.conf = _MockBoxTensor(conf)
        self.cls = _MockBoxTensor(cls)

    def __len__(self) -> int:
        return len(self.conf._arr)


class _StubModel:
    def __init__(self) -> None:
        self.names = {0: "person", 9: "traffic light", 62: "tv"}

    def predict(self, **_kwargs):
        boxes = _MockBoxes(
            xyxy=np.array([[10, 10, 30, 30], [0, 0, 10, 10], [5, 5, 20, 20]], dtype=np.float32),
            conf=np.array([0.9, 0.8, 0.7], dtype=np.float32),
            cls=np.array([0, 9, 62], dtype=np.float32),
        )
        return [SimpleNamespace(boxes=boxes)]


class _FakeExperimentDetector(Detector):
    def __init__(self) -> None:
        self.seen_confs: list[float | None] = []

    def predict(
        self,
        image_bgr: np.ndarray,
        *,
        conf_override: float | None = None,
    ) -> list[Detection]:
        self.seen_confs.append(conf_override)
        all_dets = [
            Detection("", 1, (0.0, 0.0, 20.0, 20.0), 0.80),
            Detection("", 1, (30.0, 30.0, 50.0, 50.0), 0.10),
        ]
        if conf_override is None:
            return [d for d in all_dets if d.confidence >= 0.25]
        return [d for d in all_dets if d.confidence >= conf_override]


class TestEvaluationFixes(unittest.TestCase):
    def test_cross_image_matching_is_blocked(self) -> None:
        gts = [
            GroundTruth("img1", 1, (0.0, 0.0, 10.0, 10.0)),
            GroundTruth("img2", 1, (50.0, 50.0, 60.0, 60.0)),
        ]
        # Prediction in img1 overlaps img2's GT perfectly, but NOT img1's GT
        dets = [Detection("img1", 1, (50.0, 50.0, 60.0, 60.0), 0.95)]
        res = evaluate_predictions(dets, gts, confidence_threshold=0.25)
        self.assertEqual(res.map_50_95, 0.0)
        self.assertEqual(res.recall_at_confidence, 0.0)

    def test_exdark_class_id_collision_and_zero_gt_category_filtering(self) -> None:
        det = UltralyticsDetector.__new__(UltralyticsDetector)
        det.model = _StubModel()
        det.imgsz = 640
        det.confidence_threshold = 0.25
        det.ap_confidence_threshold = 0.001
        det.nms_iou = 0.7
        det.device = "cpu"
        det.agnostic_nms = False
        det._category_id_by_class_index = {}
        det._categories_configured = False

        exdark_categories = [
            {"id": 1, "name": "person"},
            {"id": 9, "name": "boat"},
            {"id": 62, "name": "chair"},
        ]
        det.configure_categories(exdark_categories)
        preds = det.predict(np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertEqual([p.category_id for p in preds], [1])

        # Unannotated category false positive must not reduce mAP of annotated class
        tagged_preds = [Detection("img1", p.category_id, p.bbox_xyxy, p.confidence) for p in preds]
        gts = [GroundTruth("img1", 1, (10.0, 10.0, 30.0, 30.0))]
        res_clean = evaluate_predictions(tagged_preds, gts, confidence_threshold=0.25)
        res_with_fp = evaluate_predictions(
            [*tagged_preds, Detection("img1", 99, (0.0, 0.0, 5.0, 5.0), 0.99)],
            gts,
            confidence_threshold=0.25,
        )
        self.assertEqual(res_clean.map_50_95, 1.0)
        self.assertEqual(res_with_fp.map_50_95, 1.0)

    def test_map_full_pr_vs_recall_at_conf_separation(self) -> None:
        gts = [
            GroundTruth("img1", 1, (0.0, 0.0, 20.0, 20.0)),
            GroundTruth("img1", 1, (30.0, 30.0, 50.0, 50.0)),
        ]
        dets = [
            Detection("img1", 1, (0.0, 0.0, 20.0, 20.0), 0.80),
            Detection("img1", 1, (30.0, 30.0, 50.0, 50.0), 0.10),
        ]
        res = evaluate_predictions(dets, gts, confidence_threshold=0.25)
        self.assertAlmostEqual(res.recall_at_confidence, 0.5, places=6)
        self.assertAlmostEqual(res.map_50_95, 1.0, places=6)

    def test_summarize_brightness_curve_cases(self) -> None:
        via_near_zero = summarize_brightness_curve({0.05: -0.02, 0.15: 0.001, 0.25: 0.03})
        self.assertTrue(via_near_zero.has_clear_sign_change)
        self.assertEqual(via_near_zero.crossover_interval, (0.05, 0.25))

        no_cross = summarize_brightness_curve({0.05: 0.01, 0.15: 0.03, 0.50: 0.02})
        self.assertFalse(no_cross.has_clear_sign_change)
        self.assertIsNone(no_cross.crossover_interval)
        self.assertIn("0.05", no_cross.note)
        self.assertIn("0.50", no_cross.note)

    def test_run_experiment_uses_ap_conf_and_outputs_delta_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_path = tmp_path / "img1.png"
            cv2.imwrite(str(img_path), np.full((64, 64, 3), 50, dtype=np.uint8))

            manifest_path = tmp_path / "manifest.jsonl"
            records = [
                {
                    "image_id": "img1_a05",
                    "split": "test",
                    "scenario": "alpha=0.50",
                    "image_path": str(img_path),
                    "annotations": [{"category_id": 1, "bbox_xyxy": [0, 0, 20, 20]}],
                    "categories": [{"id": 1, "name": "person"}],
                },
                {
                    "image_id": "img1_a015",
                    "split": "test",
                    "scenario": "alpha=0.15",
                    "image_path": str(img_path),
                    "annotations": [{"category_id": 1, "bbox_xyxy": [0, 0, 20, 20]}],
                    "categories": [{"id": 1, "name": "person"}],
                },
            ]
            manifest_path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )

            cfg = ExperimentConfig(
                name="test-exp",
                version=1,
                detector=DetectorConfig("stub.pt", 64, 0.25, 0.7, "cpu", 0.001),
                pipeline={
                    "gamma": 0.6,
                    "clahe_clip_limit": 2.0,
                    "clahe_tile_grid": [8, 8],
                    "denoise_method": "median",
                    "denoise_kernel": 3,
                    "unsharp_sigma": 1.0,
                    "unsharp_amount": 0.5,
                },
                simulation=SimulationConfig((0.5, 0.15), 0.006, 55.0, 2027, ()),
                split=SplitConfig(0.7, 0.15, 0.15, 2027),
                benchmark=BenchmarkConfig(1, 2, 1),
            )
            det = _FakeExperimentDetector()
            res = run_experiment(cfg, manifest_path, det, tmp_path / "out", splits={"test"})
            self.assertIn(0.001, det.seen_confs)
            self.assertEqual(res["configs"]["B0"]["delta_map_50_95"], 0.0)
            self.assertIn("B3", res["brightness_summary"])
            self.assertTrue((tmp_path / "out" / "metrics.json").is_file())


class TestSimulationDSPDiagnosticsAndConfig(unittest.TestCase):
    def test_config_loads_s1_s5_and_denoise_method(self) -> None:
        cfg = load_experiment_config(
            Path(__file__).resolve().parent.parent / "configs" / "experiment.json"
        )
        self.assertEqual(cfg.detector.ap_confidence_threshold, 0.001)
        self.assertEqual(cfg.pipeline["denoise_method"], "median")
        self.assertEqual([s["id"] for s in cfg.simulation.combined_scenarios], ["S1", "S2", "S3", "S4", "S5"])

    def test_illumination_field_normalized_and_seed_propagated(self) -> None:
        field = create_illumination_field(64, 64, seed=101)
        self.assertAlmostEqual(float(field.mean()), 1.0, places=5)

        img = np.full((64, 64, 3), 128, dtype=np.uint8)
        d1, m1 = simulate_low_light(img, alpha=0.25, sigma_read=0.006, photon_scale=55.0, seed=11)
        d2, m2 = simulate_low_light(img, alpha=0.25, sigma_read=0.006, photon_scale=55.0, seed=99)
        self.assertFalse(np.array_equal(d1, d2))
        self.assertAlmostEqual(m1.illumination_mean, 1.0, places=5)
        self.assertAlmostEqual(m2.illumination_mean, 1.0, places=5)

    def test_enhancers_and_sequential_pipeline(self) -> None:
        img = np.full((63, 65, 3), 40, dtype=np.uint8)
        img[15:45, 15:45] = 110

        b1 = GammaClaheYEnhancer(gamma=0.6).apply(img)
        self.assertEqual(b1.shape, img.shape)
        self.assertGreater(float(b1.mean()), float(img.mean()))

        for method in ("median", "bilateral", "wiener"):
            cfg = PipelineConfig(id="test", denoise_method=method, denoise_kernel=3)
            out = run_experiment_pipelines_sequential(img, cfg)
            self.assertEqual(set(out.keys()), {"B0", "B1", "B2", "B3"})
            self.assertTrue(np.array_equal(out["B0"][0], img))
            self.assertEqual(out["B0"][1], 0.0)
            self.assertGreaterEqual(out["B3"][1], out["B2"][1])

        with self.assertRaises(ValueError):
            WienerDenoiser(kernel_size=3, noise_var=-0.01)
        with self.assertRaises(ValueError):
            PipelineConfig(id="bad", denoise_method="invalid")
        MedianDenoiser(3).apply(img)
        BilateralDenoiser().apply(img)

    def test_fft2_and_hf_energy_bgr_and_gray(self) -> None:
        img = np.random.default_rng(0).integers(0, 255, size=(63, 65, 3), dtype=np.uint8)
        spec_bgr = compute_fft2_spectrum(img)
        spec_gray = compute_fft2_spectrum(img[:, :, 0])
        self.assertEqual(spec_bgr.shape, (63, 65, 3))
        self.assertEqual(spec_gray.shape, (63, 65, 3))
        hf_bgr = compute_high_freq_energy_ratio(img)
        hf_gray = compute_high_freq_energy_ratio(img[:, :, 0])
        self.assertTrue(0.0 <= hf_bgr <= 1.0)
        self.assertTrue(0.0 <= hf_gray <= 1.0)


class TestFlaskAppRoutes(unittest.TestCase):
    def test_prototype_routes_are_served_by_flask_app(self) -> None:
        client = web_app.app.test_client()

        r_short = client.get("/prototype")
        r_full = client.get("/prototype/low_light_processing_lab.html")
        r_missing = client.get("/prototype/missing.html")

        self.assertEqual(r_short.status_code, 200)
        self.assertEqual(r_full.status_code, 200)
        self.assertEqual(r_missing.status_code, 404)
        self.assertIn(b"Low-Light Image Enhancement", r_short.data)

    def test_samples_and_research_route_with_mocked_detector(self) -> None:
        client = web_app.app.test_client()

        r_samples = client.get("/api/samples")
        self.assertEqual(r_samples.status_code, 200)
        names = [s["name"] for s in r_samples.get_json()["samples"]]
        self.assertIn("test1.jpg", names)

        r_trav = client.get("/api/samples/..%2Fapp.py")
        self.assertEqual(r_trav.status_code, 404)

        mock_det = _FakeExperimentDetector()
        img = np.full((64, 64, 3), 35, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", img)
        self.assertTrue(ok)

        with patch.object(web_app, "get_research_detector", return_value=mock_det):
            resp = client.post(
                "/api/research",
                data={"image": (io.BytesIO(buf.tobytes()), "dark.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            payload = resp.get_json()
            self.assertEqual([r["id"] for r in payload["results"]], ["B0", "B1", "B2", "B3"])

            b0, b3 = payload["results"][0], payload["results"][3]
            self.assertEqual(b0["parameters"], {})
            self.assertIn("unsharp_lambda", b3["parameters"])
            self.assertNotIn("stages", b3)
            self.assertTrue(b3["image"].startswith("data:image/png;base64,"))
            self.assertTrue(b3["clean_image"].startswith("data:image/png;base64,"))
            self.assertTrue(b3["fft2"].startswith("data:image/png;base64,"))
            self.assertIn("high_freq_energy_ratio", b3)
            self.assertEqual(len(b3["histogram"]["values"]), 256)

            # Also verify sample= form parameter path
            resp_sample = client.post(
                "/api/research",
                data={"sample": "test1.jpg"},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp_sample.status_code, 200)

    def test_research_route_denoise_overrides(self) -> None:
        client = web_app.app.test_client()
        with patch.object(web_app, "get_research_detector", return_value=_FakeExperimentDetector()):
            resp = client.post(
                "/api/research",
                data={"sample": "test1.jpg", "denoise_method": "wiener", "denoise_kernel": "5"},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            b2 = resp.get_json()["results"][2]
            self.assertEqual(b2["parameters"]["denoise_method"], "wiener")
            self.assertEqual(b2["parameters"]["denoise_kernel"], 5)

            for bad in ({"denoise_method": "gaussian"}, {"denoise_kernel": "4"}, {"denoise_kernel": "abc"}):
                resp_bad = client.post(
                    "/api/research",
                    data={"sample": "test1.jpg", **bad},
                    content_type="multipart/form-data",
                )
                self.assertEqual(resp_bad.status_code, 400, bad)

    def test_get_research_detector_runs_warmup_once(self) -> None:
        calls: list[str] = []
        init_kwargs: dict = {}

        class _StubUltralytics:
            def __init__(self, *args, **kwargs):
                calls.append("init")
                init_kwargs.update(kwargs)

            def configure_categories(self, categories):
                calls.append("categories")

            def predict(self, image_bgr, **kwargs):
                calls.append("predict")
                return []

            def synchronize(self):
                calls.append("sync")

        orig_detector = web_app.research_detector
        try:
            web_app.research_detector = None
            with patch.object(web_app, "UltralyticsDetector", _StubUltralytics):
                det1 = web_app.get_research_detector()
                det2 = web_app.get_research_detector()
                self.assertIs(det1, det2)
        finally:
            web_app.research_detector = orig_detector

        self.assertEqual(calls, ["init", "categories", "predict", "sync"])
        self.assertTrue(init_kwargs.get("agnostic_nms"))


class TestIqaBootstrapAndManifestBuilder(unittest.TestCase):
    def test_psnr_and_ssim_behavior(self) -> None:
        rng = np.random.default_rng(7)
        ref = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
        noisy = np.clip(ref.astype(np.int16) + rng.integers(-15, 16, size=ref.shape), 0, 255).astype(np.uint8)

        self.assertEqual(compute_psnr(ref, ref), float("inf"))
        self.assertAlmostEqual(compute_ssim(ref, ref), 1.0, places=5)
        self.assertGreater(compute_psnr(ref, noisy), 20.0)
        self.assertLess(compute_psnr(ref, noisy), 40.0)
        ssim_noisy = compute_ssim(ref, noisy)
        self.assertGreater(ssim_noisy, 0.5)
        self.assertLess(ssim_noisy, 0.99)

    def test_bootstrap_paired_delta_map_ci(self) -> None:
        gts = [
            GroundTruth(f"img{i}", 1, (10.0, 10.0, 40.0, 40.0))
            for i in range(6)
        ]
        base = [
            Detection(f"img{i}", 1, (10.0, 10.0, 40.0, 40.0), 0.9)
            for i in range(3)
        ]
        cand = [
            Detection(f"img{i}", 1, (10.0, 10.0, 40.0, 40.0), 0.9)
            for i in range(6)
        ]
        groups = {f"img{i}": f"scene_{i}" for i in range(6)}

        ci1 = bootstrap_delta_map_ci(base, cand, gts, group_by_image_id=groups, n_resamples=40, seed=2027)
        ci2 = bootstrap_delta_map_ci(base, cand, gts, group_by_image_id=groups, n_resamples=40, seed=2027)
        self.assertIsNotNone(ci1)
        self.assertEqual(ci1, ci2)
        self.assertEqual(ci1.n_groups, 6)
        self.assertGreaterEqual(ci1.lower, 0.0)
        self.assertLessEqual(ci1.lower, ci1.upper)

    def test_prepare_syn_and_exdark_manifests_and_experiment_metrics(self) -> None:
        cfg = load_experiment_config(
            Path(__file__).resolve().parent.parent / "configs" / "experiment.json"
        )
        self.assertEqual(cfg.pipeline["denoise_kernel"], 3)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            images_dir = tmp_path / "src_images"
            labels_dir = tmp_path / "src_labels"
            images_dir.mkdir()
            labels_dir.mkdir()

            rng = np.random.default_rng(42)
            for idx in range(3):
                img = rng.integers(80, 200, size=(64, 64, 3), dtype=np.uint8)
                cv2.imwrite(str(images_dir / f"scene_{idx}.png"), img)
                (labels_dir / f"scene_{idx}.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

            syn_out = tmp_path / "syn_out"
            syn_manifest = build_syn_manifest(cfg, images_dir, labels_dir, syn_out)
            records = [
                json.loads(line)
                for line in syn_manifest.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            expected_per_source = len(cfg.simulation.alphas) + len(cfg.simulation.combined_scenarios)
            self.assertEqual(len(records), 3 * expected_per_source)

            # Verify zero split leakage & fixed illumination field per source_id
            by_source: dict[str, list[dict]] = {}
            for rec in records:
                by_source.setdefault(rec["source_id"], []).append(rec)
                self.assertTrue(Path(rec["image_path"]).is_file())
                self.assertTrue(Path(rec["reference_image_path"]).is_file())
            for sid, recs in by_source.items():
                self.assertEqual(len({r["split"] for r in recs}), 1, f"Split leakage for {sid}")
                field_stats = {
                    (
                        round(r["simulation"]["illumination_min"], 6),
                        round(r["simulation"]["illumination_max"], 6),
                    )
                    for r in recs
                }
                self.assertEqual(len(field_stats), 1, f"Illumination field drifted for {sid}")

            # Run full experiment on synthesized manifest and verify auxiliary IQA & CI
            eval_out = tmp_path / "eval_out"
            res = run_experiment(
                cfg,
                syn_manifest,
                _FakeExperimentDetector(),
                eval_out,
                bootstrap_resamples=20,
            )
            self.assertIsNotNone(res["configs"]["B1"]["mean_psnr_db"])
            self.assertIsNotNone(res["configs"]["B1"]["mean_ssim"])
            self.assertIsNotNone(res["configs"]["B1"]["delta_map_ci_95"])
            self.assertEqual(res["configs"]["B1"]["delta_map_ci_95"]["n_groups"], 3)

            # Also verify ExDark VOC manifest builder
            voc_dir = tmp_path / "voc"
            voc_dir.mkdir()
            (voc_dir / "scene_0.xml").write_text(
                "<annotation><filename>scene_0.png</filename>"
                "<object><name>People</name><bndbox>"
                "<xmin>10</xmin><ymin>10</ymin><xmax>40</xmax><ymax>40</ymax>"
                "</bndbox></object></annotation>",
                encoding="utf-8",
            )
            exdark_manifest = build_exdark_manifest(voc_dir, images_dir, tmp_path / "exdark_out")
            ex_records = [
                json.loads(line)
                for line in exdark_manifest.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(ex_records), 1)
            self.assertEqual(ex_records[0]["split"], "test")
            self.assertEqual(ex_records[0]["scenario"], "real-low-light")


if __name__ == "__main__":
    unittest.main()
