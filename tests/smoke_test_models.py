"""Quick check that TensorFlow, the three networks and weight save/load all work
on your machine (takes ~30 s, no dataset needed).

    python tests/smoke_test_models.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fer import models as M  # noqa: E402
from fer.geometry import GEO_DIM  # noqa: E402


def main():
    n = 16
    X = np.random.randint(0, 255, (n, 48, 48, 1)).astype("float32")
    G = np.random.randn(n, GEO_DIM).astype("float32")
    Q = np.random.rand(n, 1).astype("float32")
    y = np.eye(7)[np.random.randint(0, 7, n)].astype("float32")
    feeds = {"cnn": {"image": X}, "geometric": {"geometry": G},
             "fused": {"image": X, "geometry": G, "quality": Q}}
    with tempfile.TemporaryDirectory() as d:
        for name, build in (("cnn", M.build_cnn_only), ("geometric", M.build_geometric_only),
                            ("fused", M.build_fused)):
            m = build()
            m.compile("adam", "categorical_crossentropy")
            m.fit(feeds[name], y, epochs=1, verbose=0)
            p1 = m.predict(feeds[name], verbose=0)
            path = str(Path(d) / f"{name}.weights.h5")
            m.save_weights(path)
            m2 = build(explain=True) if name == "fused" else build()
            m2.load_weights(path)
            p2 = m2.predict(feeds[name], verbose=0)
            if name == "fused":
                p2, att = p2
                assert att.shape == (n, 64)
            assert p1.shape == (n, 7) and np.allclose(p1, p2, atol=1e-5), name
            print(f"OK  {name:10s} params={M.count_params(m):,}")
    print("All model checks passed.")


if __name__ == "__main__":
    main()
