"""All selections must finish before the first refined test evaluation."""

import shutil

from src.dataset import build_manifest, save_manifest
from src.preprocessing import PreprocessingConfig


def test_refinement_freezes_all_categories_before_test(mvtec, tmp_path, monkeypatch):
    import src.optimization as optimization
    import src.refine as module

    monkeypatch.setitem(optimization.SELECTION_POLICY, "n_estimators", 5)
    monkeypatch.setitem(optimization.SELECTION_POLICY, "svm_nu", [0.05])
    monkeypatch.setitem(optimization.SELECTION_POLICY, "svm_gamma", ["scale"])
    shutil.copytree(mvtec / "bottle", mvtec / "cable")
    source = tmp_path / "source"
    source.mkdir()
    for category in ("bottle", "cable"):
        save_manifest(build_manifest(mvtec, category, validation_fraction=0.4), source / f"{category}_splits.json")
    reports, models = tmp_path / "refined", tmp_path / "models"
    original = module.evaluate_bundle

    def guarded(*args, **kwargs):
        assert len(list(models.glob("*.joblib"))) == 2
        assert len(list(reports.glob("*_selection.json"))) == 2
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "evaluate_bundle", guarded)
    summary = module.run_refinement(mvtec, source, reports, models, ("bottle", "cable"), PreprocessingConfig(32, 32))
    assert summary["n_test"] == 10
    repeated = module.run_refinement(mvtec, source, reports, models, ("bottle", "cable"), PreprocessingConfig(32, 32), resume=True)
    assert summary == repeated
