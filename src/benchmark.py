"""Run fixed normal-only baselines independently on all 15 MVTec AD categories."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from src.dataset import build_manifest, load_manifest, manifest_digest, save_manifest
from src.evaluate import evaluate_bundle, save_evaluation
from src.extract_dataset import CATEGORIES
from src.feature_extraction import SOBEL_SCHEMA
from src.grid_features import GRID_EDGES_SCHEMA, GRID_SCHEMA
from src.local_inspection import LOCAL_SCHEMA, SPATIAL_SCHEMA
from src.models import load_bundle, save_bundle
from src.preprocessing import PreprocessingConfig
from src.representation import DEEP_SCHEMA, DEVIATION_SCHEMA, FeatureConfig
from src.train import TRAINING_PROFILES, TrainingConfig, train_from_manifest

METRICS = ("auroc", "precision", "recall", "f1")


def aggregate_reports(reports: list[dict]) -> dict:
    """Unweighted category means with explicit valid-category counts per metric.

    Scores from independent models/categories are never pooled for an AUROC.
    Missing metrics are excluded, never converted to zero.
    """
    if not reports or len({r["category"] for r in reports}) != len(reports):
        raise ValueError("Require reports from distinct categories.")
    model_names = reports[0]["models"].keys()
    if not model_names or any(report["models"].keys() != model_names for report in reports):
        raise ValueError("Require the same evaluated models for all categories.")
    models = {}
    for name in model_names:
        models[name] = {}
        for metric in METRICS:
            values = [r["models"][name]["metrics"][metric] for r in reports
                      if r["models"][name]["metrics"][metric] is not None]
            models[name][metric] = {
                "macro_mean": float(np.mean(values)) if values else None,
                "valid_categories": len(values), "total_categories": len(reports),
            }
    return {"categories": [r["category"] for r in reports], "models": models,
            "n_train": sum(r["n_train"] for r in reports),
            "n_validation": sum(r["n_validation"] for r in reports),
            "n_test": sum(len(r["labels"]) for r in reports)}


def write_summary(reports: list[dict], directory: Path) -> dict:
    """Regenerate owned aggregate reports (CSV, JSON and a readable Markdown table)."""
    summary = aggregate_reports(reports)
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    fields = ["category", "model", "n_train", "n_validation", "n_test", *METRICS, "threshold", "tn", "fp", "fn", "tp"]
    rows = []
    titles = {SOBEL_SCHEMA: "Sobel + HOG + LBP", GRID_SCHEMA: "Analyse locale des grilles",
              GRID_EDGES_SCHEMA: "Analyse locale des grilles, bords inclus",
              LOCAL_SCHEMA: "Comparaison locale et globale avec des images normales",
              SPATIAL_SCHEMA: "Détection locale par plus proches régions normales ResNet18"}
    titles[DEEP_SCHEMA] = "Isolation Forest et One-Class SVM sur caractéristiques ResNet18"
    titles[DEVIATION_SCHEMA] = "Isolation Forest et One-Class SVM sur écarts locaux ResNet18"
    schemas = {report.get("feature_schema") for report in reports}
    title = titles.get(next(iter(schemas)), "Baseline HOG + LBP") if len(schemas) == 1 else "Détection d’anomalies"
    lines = [f"# MVTec AD — {title}", "",
             "Évaluation par image, modèles et seuils distincts par catégorie.",
             "Hyperparamètres fixés avant l'évaluation ; seuils calibrés sur les normales de validation.", "",
             "| Catégorie | Modèle | AUROC | Précision | Rappel | F1 |",
             "|---|---|---:|---:|---:|---:|"]

    def display(value):
        return "N/D" if value is None else f"{value:.4f}"

    for report in reports:
        for name in summary["models"]:
            metrics = report["models"][name]["metrics"]
            rows.append({"category": report["category"], "model": name,
                         "n_train": report["n_train"], "n_validation": report["n_validation"],
                         **{key: metrics[key] for key in (*METRICS, "n_test", "threshold")},
                         **metrics["confusion_matrix"]})
            values = " | ".join(display(metrics[key]) for key in METRICS)
            lines.append(f"| {report['category']} | {name} | {values} |")
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines += ["", "## Moyennes non pondérées entre catégories", ""]
    for name, values in summary["models"].items():
        text = ", ".join(f"{key}={display(value['macro_mean'])} ({value['valid_categories']}/{value['total_categories']})"
                         for key, value in values.items())
        lines.append(f"- {name} : {text}.")
    lines += ["", f"Images : {summary['n_train']} entraînement, {summary['n_validation']} validation, {summary['n_test']} test.",
              "", "Ces résultats décrivent les modèles évalués à la résolution enregistrée.",
              "Les masques ne sont pas utilisés : aucune métrique de localisation n'est calculée.",
              "Les scores bruts des catégories ne sont pas agrégés en une AUROC globale.",
              "Le test exposé ici ne doit pas servir à sélectionner de nouveaux hyperparamètres.",
              "N/D : métrique indéfinie ; les raisons sont enregistrées dans les rapports par catégorie.", ""]
    (directory / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def run_benchmark(
    data_root: str | Path, report_dir: str | Path, model_dir: str | Path,
    categories: tuple[str, ...] = CATEGORIES, config: TrainingConfig | None = None,
    preprocessing: PreprocessingConfig | None = None, validation_fraction: float = 0.2,
    split_seed: int = 42, resume: bool = False, mlflow: bool = False,
    *, features: FeatureConfig | None = None,
) -> dict:
    """Run each category; resume only with identical settings and verified artifacts.

    An interrupted run keeps completed manifests/models. On resume, test reports
    are recomputed and compared to existing reports; nothing is refitted if its
    verified model exists. Any error stops the run without hiding a category.
    """
    config, preprocessing = config or TrainingConfig(), preprocessing or PreprocessingConfig()
    features = features or FeatureConfig()
    if features.profile not in TRAINING_PROFILES:
        raise ValueError("Select a supported benchmark profile.")
    if not categories or len(set(categories)) != len(categories) or not set(categories) <= set(CATEGORIES):
        raise ValueError("Select unique official MVTec categories.")
    report_dir, model_dir = Path(report_dir), Path(model_dir)
    settings = {
        "schema_version": 1, "categories": list(categories), "training_config": asdict(config),
        "preprocessing": asdict(preprocessing), "validation_fraction": validation_fraction,
        "split_seed": split_seed, "model_dir": str(model_dir.resolve()),
    }
    if features.profile != "baseline":
        settings["feature_schema"] = features.schema
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    settings_path = report_dir / "run.json"
    if settings_path.exists():
        if not resume:
            raise FileExistsError("Run exists; use --resume with identical settings or a new output directory.")
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Resume settings differ from the original run.")
    else:
        with settings_path.open("x", encoding="utf-8") as stream:
            json.dump(settings, stream, indent=2, sort_keys=True, allow_nan=False)
    reports = []
    for index, category in enumerate(categories, start=1):
        print(f"[{index}/{len(categories)}] {category}: checking split", flush=True)
        manifest_path = report_dir / f"{category}_splits.json"
        if manifest_path.exists():
            manifest = load_manifest(manifest_path, data_root)
            if (manifest.category, manifest.seed, manifest.validation_fraction) != (category, split_seed, validation_fraction):
                raise ValueError(f"Split settings mismatch for {category}.")
        else:
            manifest = build_manifest(data_root, category, validation_fraction, split_seed)
            save_manifest(manifest, manifest_path)
        model_path = model_dir / f"{category}.joblib"
        if model_path.exists():
            bundle = load_bundle(model_path)
            if (bundle.provenance.get("manifest_sha256") != manifest_digest(manifest)
                    or bundle.training_config != asdict(config) or bundle.preprocessing != preprocessing
                    or bundle.feature_schema != features.schema):
                raise ValueError(f"Existing model mismatch for {category}.")
            print(f"  {category}: reusing verified models", flush=True)
        else:
            print(f"  {category}: training both models", flush=True)
            bundle = train_from_manifest(data_root, manifest_path, config, preprocessing, features=features)
            save_bundle(bundle, model_path)
            bundle = load_bundle(model_path)
        print(f"  {category}: evaluating reserved test", flush=True)
        report = evaluate_bundle(bundle, data_root, manifest_path)
        report["artifact_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        report_path = report_dir / f"{category}_evaluation.json"
        if report_path.exists():
            if json.loads(report_path.read_text(encoding="utf-8")) != report:
                raise ValueError(f"Existing evaluation mismatch for {category}.")
        else:
            save_evaluation(report, report_path)
        reports.append(report)
        metrics = ", ".join(f"{name} AUROC={data['metrics']['auroc']}" for name, data in report["models"].items())
        print(f"  {category}: {metrics}", flush=True)
    summary = write_summary(reports, report_dir)
    if mlflow:
        from src.tracking import log_benchmark
        log_benchmark(report_dir, model_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--svm-nu", type=float, default=0.05)
    parser.add_argument("--svm-gamma", choices=("scale", "auto"), default="scale")
    parser.add_argument("--validation-fpr", type=float, default=0.05)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--profile", choices=TRAINING_PROFILES, default="baseline")
    args = parser.parse_args()
    directory = f"mvtec_{args.profile}"
    try:
        summary = run_benchmark(
            args.data_root, args.report_dir or Path("reports") / directory,
            args.model_dir or Path("models") / directory, tuple(args.categories),
            TrainingConfig(args.seed, args.n_estimators, args.svm_nu, args.svm_gamma, args.validation_fpr),
            PreprocessingConfig(args.height, args.width), args.validation_fraction, args.split_seed, args.resume, args.mlflow,
            features=FeatureConfig(args.profile),
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
