"""Compare saved experiments without selecting models from their test results."""

import json
import os
from pathlib import Path


def compare_experiments(baseline_dir: str | Path, refined_dir: str | Path) -> None:
    """Write descriptive figures and deltas; all values come from actual reports."""
    baseline_dir, refined_dir = Path(baseline_dir), Path(refined_dir)
    os.environ.setdefault("MPLCONFIGDIR", str(refined_dir / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    baseline = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    refined = json.loads((refined_dir / "summary.json").read_text(encoding="utf-8"))
    if baseline["categories"] != refined["categories"]:
        raise ValueError("Comparison requires identical category sets and ordering.")
    tables = [pd.read_csv(directory / "summary.csv") for directory in (baseline_dir, refined_dir)]
    lines = ["# Comparaison exploratoire des expériences", "",
             "Moyennes non pondérées entre catégories. Les données de test ont déjà été consultées.",
             "Aucun réglage n'est choisi à partir de ce tableau.", "",
             "| Modèle | Expérience | AUROC | Précision | Rappel | F1 |",
             "|---|---|---:|---:|---:|---:|"]
    for name in baseline["models"]:
        for label, summary in (("Baseline", baseline), ("Validation synthétique", refined)):
            values = [summary["models"][name][metric]["macro_mean"] for metric in ("auroc", "precision", "recall", "f1")]
            lines.append(f"| {name} | {label} | " + " | ".join("N/D" if v is None else f"{v:.4f}" for v in values) + " |")
    lines += ["", "Les défauts synthétiques ne couvrent pas nécessairement les vrais défauts industriels.",
              "Les normales de calibration sont séparées des sources des défauts synthétiques.",
              "La nouvelle cible nominale de fausses alertes est 10 %, contre 5 % pour la baseline ;",
              "les variations de rappel et de précision dépendent aussi de ce changement de seuil.",
              "Un nouveau test indépendant serait nécessaire pour confirmer la généralisation.", ""]
    (refined_dir / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), layout="constrained")
    for col, name in enumerate(("isolation_forest", "one_class_svm")):
        for row, metric in enumerate(("auroc", "recall")):
            ax = axes[row, col]
            x = np.arange(len(refined["categories"]))
            for index, (table, label, color) in enumerate(zip(tables, ("Baseline", "Synthetic validation"), ("#3B6B91", "#D58A25"))):
                values = table[table["model"] == name].set_index("category").reindex(refined["categories"])[metric]
                ax.bar(x + (index - 0.5) * 0.38, values, 0.38, label=label, color=color)
            ax.set_xticks(x, refined["categories"], rotation=60, ha="right")
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{name.replace('_', ' ').title()} — {metric.upper()}")
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.suptitle("MVTec AD | Exploratory comparison on previously exposed tests", fontsize=15)
    fig.savefig(refined_dir / "comparison.png", dpi=170)
    plt.close(fig)
