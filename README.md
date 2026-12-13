# Final Project starter

Read [problem.md](problem.md) for deadlines, mathematical contracts, and grading.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reference_demo.py
make check
make experiments
make submission
```

Public checks intentionally fail until the TODO functions are implemented.
Upload `submission.zip` alone to the Code assignment. The written/report PDF
goes to its separate Gradescope assignment. Do not upload instructor material.



# Math 589A Final Project

## Nonlinear Parameter Estimation

This project investigates the numerical solution and conditioning of a nonlinear exponential decay model using Broyden's method and BFGS. It examines the relationship between residual accuracy, parameter recovery, observation intervals, and measurement noise.

## Environment Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Numerical Experiments

Run the reference demonstration, public numerical checks, core experiments, and noise sensitivity extension:

```sh
python scripts/reference_demo.py
make check
make experiments
python scripts/extension.py noise
```

The core experiment uses three observation intervals and four random seeds. The noise sensitivity extension uses three noise levels and four random seeds.

## HPC Benchmark

The parallel benchmark was executed on the University of Arizona Puma cluster using Slurm.

```sh
sbatch --account=math589 --partition=standard scripts/hpc_batch.sh
```

The benchmark uses 180 parameter fits, 1, 2, and 4 workers, three repetitions per worker count, and one BLAS thread per worker.

Job ID: 25037202.

All 1,620 fits converged, and all serial and parallel numerical comparisons passed.

To reproduce the numerical consistency comparison:

```sh
python scripts/compare_batches.py results/hpc/workers-1-repeat-1.json results/hpc/workers-*-repeat-*.json
```

## Results

- `results/core/`: Exact calibration, core numerical experiments, conditioning analysis, and gradient verification.
- `results/extension.json`: Noise sensitivity experiment.
- `results/hpc/`: Raw benchmark results for all nine runs.
- `math589-final-25037202.log`: Slurm execution log.
- `scripts/hpc_batch.sh`: HPC job script.

## Code Submission

```sh
make submission
```

The generated `submission.zip` is submitted separately through Gradescope, along with the final report in its designated assignment.

See `AUTHORS.md` for attribution and verification details.