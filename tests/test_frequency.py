import csv

import numpy as np
import pytest
from PIL import Image

from signs.analysis.frequency import (
    FREQUENCY_FILE,
    conditions,
    frequency_filter,
    frequency_run,
    frequency_table,
    radial_frequency,
    summarize,
)
from signs.cli import main
from signs.training.trainer import train


def _stripes(period: int, size: int = 64) -> np.ndarray:
    x = np.arange(size)
    row = 0.5 + 0.4 * np.sin(2 * np.pi * x / period)
    return np.repeat(np.repeat(row[None, :, None], size, axis=0), 3, axis=2)


def test_radial_frequency_is_one_at_nyquist():
    radius = radial_frequency(8, 8)
    assert radius[0, 0] == 0
    assert radius[0, 4] == pytest.approx(1)


def test_low_pass_keeps_coarse_and_removes_fine_stripes():
    coarse, fine = _stripes(32), _stripes(3)  # 0.0625 and 0.67 of Nyquist
    assert np.std(frequency_filter(coarse, "low_pass", 0.3)) == pytest.approx(
        np.std(coarse), rel=0.05
    )
    # The gain at 0.67 of Nyquist is 0.03; the image edges leak a little more.
    assert np.std(frequency_filter(fine, "low_pass", 0.3)) < 0.1 * np.std(fine)


def test_high_pass_does_the_opposite_and_keeps_the_mean():
    coarse, fine = _stripes(32), _stripes(3)
    assert np.std(frequency_filter(coarse, "high_pass", 0.3)) < 0.1 * np.std(coarse)
    passed = frequency_filter(fine, "high_pass", 0.3)
    assert np.std(passed) == pytest.approx(np.std(fine), rel=0.1)
    assert passed.mean() == pytest.approx(fine.mean(), abs=0.01)


def test_filter_rejects_bad_arguments():
    with pytest.raises(ValueError, match="filter"):
        frequency_filter(_stripes(8), "band_pass", 0.3)
    with pytest.raises(ValueError, match="positive"):
        conditions([0])


def test_frequency_run_summary_and_cli(tiny_config, tmp_path):
    tiny_config.train.epochs = 1
    run_dirs = []
    for seed in (0, 1):
        tiny_config.seed = seed
        tiny_config.run_name = f"tiny-seed{seed}"
        train(tiny_config)
        run_dirs.append(tiny_config.run_dir)

    rows = frequency_run(run_dirs[0], [0.1, 0.5])
    assert [(r["filter"], r["cutoff"]) for r in rows] == [
        ("clean", ""),
        ("low_pass", 0.1),
        ("low_pass", 0.5),
        ("high_pass", 0.1),
        ("high_pass", 0.5),
    ]
    with (run_dirs[0] / FREQUENCY_FILE).open() as handle:
        assert all(0 <= float(r["ece"]) <= 1 for r in csv.DictReader(handle))

    main(["frequency", str(run_dirs[1]), "--cutoffs", "0.1", "0.5"])
    summary = summarize({"tiny": run_dirs})
    assert [row["seeds"] for row in summary] == [2] * 5
    assert "| tiny |" in frequency_table(summary)

    out = tmp_path / "frequency"
    main(
        [
            "frequency-summary",
            "tiny=" + ",".join(map(str, run_dirs)),
            "--min-size",
            "0",
            "--out",
            str(out),
        ]
    )
    for name in ("frequency.csv", "frequency.md", "frequency.png", "frequency_examples.png"):
        assert (out / name).is_file()


def test_summarize_rejects_runs_with_different_cutoffs(tiny_config):
    tiny_config.train.epochs = 1
    run_dirs = []
    for seed, cutoffs in ((0, [0.1]), (1, [0.2])):
        tiny_config.seed = seed
        tiny_config.run_name = f"tiny-seed{seed}"
        train(tiny_config)
        frequency_run(tiny_config.run_dir, cutoffs)
        run_dirs.append(tiny_config.run_dir)
    with pytest.raises(ValueError, match="same cutoffs"):
        summarize({"tiny": run_dirs})
    with pytest.raises(ValueError, match="other cutoffs"):
        summarize({"a": run_dirs[:1], "b": run_dirs[1:]})
    with pytest.raises(FileNotFoundError, match="signs frequency"):
        summarize({"none": [run_dirs[0].parent / "missing"]})


def test_examples_figure_on_a_real_sized_picture(tmp_path):
    from signs.viz.figures import plot_frequency_examples

    picture = Image.fromarray((_stripes(6, 80) * 255).astype(np.uint8))
    plot_frequency_examples(picture, 64, [0.1, 0.5], tmp_path / "examples.png")
    assert (tmp_path / "examples.png").is_file()
