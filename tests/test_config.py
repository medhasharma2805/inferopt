from inferopt import config


def test_provenance_dirs_are_separate():
    assert config.MEASURED_DIR != config.SIMULATED_DIR
    assert config.MEASURED_DIR.parent == config.SIMULATED_DIR.parent == config.DATA_DIR


def test_benchmark_batch_sizes_sorted_and_unique():
    sizes = config.BENCH_BATCH_SIZES
    assert list(sizes) == sorted(set(sizes))
