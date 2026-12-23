# Colliding Star Clusters: Computational Physics Final Project

Code and results for the final project report. Two star clusters of 15,000 stars each fall together and merge over
5 million years. Gravity is computed with FFTs, and stars that touch are found during the run. Each star–star collision
is then replayed as a gas simulation (smoothed particle hydrodynamics).

## Folders

| Folder | What it holds | Report section |
|---|---|---|
| `simulation/` | The cluster simulation, the collision replays, the eight validation checks and the movie renderer | 1.1–1.2, 1.3.3 |
| `simulation/output/` | Results of the random-seed-46 run used in the report (isolated and periodic boundaries) | 1.3.3 |
| `fft_vs_pairwise/` | FFT gravity checked against exact pairwise gravity, with the data behind the plots | 1.3.1 |
| `convergence_study/` | The test used to choose 7,500 gas particles per star, with its results | 1.3.2 |
| `star_collision_v2/` | The gas code the convergence study runs; it uses the same gas-force routine as `simulation/` | 1.3.2 |

## Requirements

- Python 3 with NumPy, SciPy, Matplotlib and Pillow: `pip install numpy scipy matplotlib pillow`
- `gcc` with OpenMP. The simulation compiles its C files (`sph_forces.c`, `render.c`) automatically the first time
  they are needed.
- `ffmpeg`, only for the movie.

## Running

The times below are for a 16-core laptop.

**Validation checks** (about 30 seconds):

```bash
cd simulation
python3 validate.py
```

**The run used in the report** (about 36 minutes for the cluster run, then about 1.8 hours for the nine collision
replays):

```bash
cd simulation
python3 simulate.py config_seed46.txt --cluster-only
python3 simulate.py config_seed46.txt --replay-only
```

`run_all.sh` (or `run_all.bat` on Windows) runs everything: the checks, three random seeds, the replays and the movie.

**FFT against pairwise gravity** (about 10–15 minutes per run):

```bash
cd fft_vs_pairwise
gcc -O3 -march=native -fopenmp -shared -fPIC direct.c -o direct.so
PYTHONPATH=../simulation python3 compare_fft_pairwise.py simulate 192 prod192 900   # cells 0.01 parsecs
PYTHONPATH=../simulation python3 compare_fft_pairwise.py simulate 288 fixed288 900  # cells 0.0067 parsecs
python3 centre_shift.py
```

Each row of `divergence_<tag>.csv` is one moment in the run:

- `time_kyr`: time in thousands of years;
- `mean_dr_pc`, `median_dr_pc`: each star's distance from its pairwise twin in parsecs, averaged over all stars and for
  the median star;
- `mean_rel`, `median_rel`, `p90_rel`: that distance divided by the star's distance from its cluster centre, as the
  average, the median and the 90th percentile;
- `sep_fft_pc`, `sep_pair_pc`: the distance between the two cluster centres in the FFT run and in the pairwise run.

**Gas resolution test** (about 2 hours for all five particle counts):

```bash
cd convergence_study
python3 run_study.py    # skips particle counts already in results.csv
```

The report's chart is drawn directly from `results.csv`.

## Not included

The full frame dumps and the movie are too large for GitHub (files up to 755 MB; GitHub rejects anything over
100 MB). The commands above regenerate them in `simulation/output/`.
