"""Export trained Keras weights to models/numpy_weights.npz for the TensorFlow-free server.

    python -m training.export_numpy

Runs automatically at the end of training/train.py. Needs TensorFlow (training
machine only); the server then loads the .npz with fer/npmodels.py.
"""
from __future__ import annotations

import numpy as np

import config
from fer import models as M


def _collect(model, net: str, out: dict) -> None:
    for layer in model.layers:
        if hasattr(layer, "layers"):            # nested encoder model
            _collect(layer, net, out)
            continue
        for i, w in enumerate(layer.get_weights()):
            out[f"{net}/{layer.name}/{i}"] = np.asarray(w, np.float32)
        if hasattr(layer, "moving_variance"):   # batch norm
            out[f"{net}/{layer.name}/epsilon"] = np.float32(layer.epsilon)


def export(path=config.NUMPY_WEIGHTS) -> list[str]:
    out, done = {}, []
    for net, build, wpath in (("cnn_only", M.build_cnn_only, config.CNN_WEIGHTS),
                              ("geometric_only", M.build_geometric_only, config.GEO_WEIGHTS),
                              ("fused", M.build_fused, config.FUSED_WEIGHTS)):
        if not wpath.is_file():
            continue
        m = build()
        m.load_weights(str(wpath))
        _collect(m, net, out)
        done.append(net)
    if done:
        np.savez_compressed(path, **out)
    return done


def main():
    done = export()
    if done:
        print("Exported", ", ".join(done), "->", config.NUMPY_WEIGHTS)
    else:
        print("No trained weights found in", config.MODELS_DIR)


if __name__ == "__main__":
    main()
