"""A small independently generated example. No fitted study parameters are used."""
import numpy as np
from src.design import ALL_SITES, S


def generate(seed=314159, regions=4):
    rng = np.random.default_rng(seed)
    # Four larger targets allow the nested evaluation-size illustration.
    counts = [52 if s in S[:4] else 24 if s in S[4:6] else 34 if s in S else 12
              for s in ALL_SITES]
    site = np.repeat(ALL_SITES, counts)
    n = len(site)
    age = rng.uniform(18, 70, n)
    sex = rng.integers(1, 3, n)
    fd = rng.uniform(0.02, 0.18, n)

    def signal():
        shifts = np.repeat(rng.normal(0, 0.4, (len(counts), regions)), counts, axis=0)
        return shifts + rng.normal(size=(n, regions)) + (age[:, None] - 40) / 60

    return dict(subject_hash=np.array([f"synthetic-{i}" for i in range(n)]),
                site=site, age=age, sex=sex, education=rng.uniform(9, 20, n),
                mean_fd=fd, tr=rng.choice([1.5, 2.0], n), timepoints=rng.integers(150, 240, n),
                thickness=2.5 + 0.15 * signal(), falff=0.4 + 0.04 * signal() + fd[:, None])
