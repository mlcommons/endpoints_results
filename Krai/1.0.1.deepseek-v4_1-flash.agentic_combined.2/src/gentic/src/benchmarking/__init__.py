"""gentic-benchmarking: the quick benchmark of a small model and the MLPerf Endpoints harness.

    benchmarking quick --preset qwen3.6-35b-a3b --profile      short benchmark of a small model (quick.py)
    benchmarking mlperf --custom dsv41f [--slurm]               the MLPerf harness (prepare_runs.py + scripts/)
    benchmarking rank --default vlm short offline nvidia search  rank the runs of a search (rank_runs.py)

Each benchmark writes an experiment (common.layout, common.experiment) that every other library selects with the
same flags.
"""
__version__ = "0.4.0"
