"""Select all categories on validation before evaluating any refined test result."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from src.benchmark import write_summary
from src.dataset import load_manifest, manifest_digest
from src.evaluate import evaluate_bundle, save_evaluation
from src.extract_dataset import CATEGORIES
from src.models import load_bundle, save_bundle
from src.optimization import SELECTION_POLICY, optimize_from_manifest
from src.preprocessing import PreprocessingConfig


def run_refinement(data_root: str | Path, source_reports: str | Path,
                   report_dir: str | Path, model_dir: str | Path,
                   categories: tuple[str, ...] = CATEGORIES,
                   preprocessing: PreprocessingConfig | None = None,
                   seed: int = 42, resume: bool = False, mlflow: bool = False) -> dict:
    """Freeze a proxy-validation protocol, save every selected model, then test.

    Official baseline test results are never read by the selection implementation.
    This is an exploratory follow-up on an already exposed test, not a new holdout.
    """
    preprocessing = preprocessing or PreprocessingConfig()
    if not categories or not set(categories) <= set(CATEGORIES) or len(categories) != len(set(categories)):
        raise ValueError("Select unique official categories.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid selection seed.")
    report_dir, model_dir, source_reports = Path(report_dir), Path(model_dir), Path(source_reports)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    settings = {"categories": list(categories), "policy": SELECTION_POLICY, "seed": seed,
                "preprocessing": asdict(preprocessing), "source_reports": str(source_reports.resolve()),
                "model_dir": str(model_dir.resolve()), "test_previously_exposed": True}
    config_path = report_dir / "run.json"
    if config_path.exists():
        if not resume:
            raise FileExistsError("Refinement exists; use --resume or new directories.")
        if json.loads(config_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Refinement settings changed.")
    else:
        config_path.write_text(json.dumps(settings, indent=2, sort_keys=True), encoding="utf-8")
    for index, category in enumerate(categories, 1):
        print(f"[selection {index}/{len(categories)}] {category}", flush=True)
        source = source_reports / f"{category}_splits.json"
        manifest = load_manifest(source, data_root)
        destination = report_dir / source.name
        if destination.exists():
            if json.loads(destination.read_text(encoding="utf-8")) != manifest.to_dict():
                raise ValueError(f"Manifest changed for {category}.")
        else:
            destination.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        model_path = model_dir / f"{category}.joblib"
        selection_path = report_dir / f"{category}_selection.json"
        if model_path.exists():
            bundle = load_bundle(model_path)
            if (bundle.provenance["manifest_sha256"] != manifest_digest(manifest)
                    or bundle.training_config.get("optimization_policy") != SELECTION_POLICY
                    or bundle.training_config.get("seed") != seed or bundle.preprocessing != preprocessing
                    or not selection_path.exists()):
                raise ValueError(f"Cannot resume inconsistent selection for {category}.")
        else:
            bundle, selection = optimize_from_manifest(data_root, destination, preprocessing, seed)
            selection_path.write_text(json.dumps(selection, indent=2, sort_keys=True), encoding="utf-8")
            save_bundle(bundle, model_path)
        print(f"  selected profile: {bundle.features.profile}; calibration={bundle.provenance['n_calibration']}", flush=True)
    print("All selections frozen. Beginning exploratory official-test evaluation.", flush=True)
    reports = []
    for index, category in enumerate(categories, 1):
        print(f"[evaluation {index}/{len(categories)}] {category}", flush=True)
        model_path = model_dir / f"{category}.joblib"
        report = evaluate_bundle(load_bundle(model_path), data_root, report_dir / f"{category}_splits.json")
        report["artifact_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        report["test_previously_exposed"] = True
        output = report_dir / f"{category}_evaluation.json"
        if output.exists():
            if json.loads(output.read_text(encoding="utf-8")) != report:
                raise ValueError(f"Existing evaluation changed for {category}.")
        else:
            save_evaluation(report, output)
        reports.append(report)
    summary = write_summary(reports, report_dir)
    # Clarify generated baseline template for the refined representation.
    markdown = report_dir / "summary.md"
    text = markdown.read_text(encoding="utf-8").replace("Baseline HOG + LBP", "Sélection sur validation synthétique")
    text = text.replace("Cette baseline en niveaux de gris", "Cette représentation sélectionnée")
    text = text.replace("cette baseline en niveaux de gris", "les représentations sélectionnées")
    text += "\nÉvaluation exploratoire : le test officiel a déjà été consulté lors de la baseline.\n"
    text += "La sélection utilise seulement les normales d'entraînement et les défauts synthétiques de validation.\n"
    markdown.write_text(text, encoding="utf-8")
    if (source_reports / "summary.json").exists():
        from src.reporting import compare_experiments
        compare_experiments(source_reports, report_dir)
    if mlflow:
        from src.tracking import log_benchmark
        log_benchmark(report_dir, model_dir, "VAD — Validation synthétique")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--source-reports", default=Path("reports/mvtec_baseline"), type=Path)
    parser.add_argument("--report-dir", default=Path("reports/mvtec_refined"), type=Path)
    parser.add_argument("--model-dir", default=Path("models/mvtec_refined"), type=Path)
    parser.add_argument("--categories", choices=CATEGORIES, nargs="+", default=list(CATEGORIES))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    try:
        summary = run_refinement(args.data_root, args.source_reports, args.report_dir, args.model_dir,
                                 tuple(args.categories), resume=args.resume, mlflow=args.mlflow)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Refinement failed: {exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
