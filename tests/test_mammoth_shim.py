import os

from pmfcl import _mammoth


def test_mammoth_baselines_are_importable():
    root = _mammoth.mammoth_root()
    assert os.path.isdir(os.path.join(root, "models", "utils"))
    for cls in (_mammoth.Sgd, _mammoth.Er, _mammoth.Der, _mammoth.SI, _mammoth.EwcOn):
        assert issubclass(cls, _mammoth.ContinualModel)


def test_pmfcl_models_subclass_mammoth_continual_model():
    from pmfcl import PmfCl, PmfClLogistic

    assert issubclass(PmfCl, _mammoth.ContinualModel)
    assert issubclass(PmfClLogistic, _mammoth.ContinualModel)
