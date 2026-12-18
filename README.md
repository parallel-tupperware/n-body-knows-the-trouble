# N-Body Simulation Framework (`n-body-knows-the-trouble`)

High-performance 2D N-body gravitational simulation framework with modular solvers, dual-extent video rendering, and computational complexity benchmarking.

---

## 1. Environment Setup

The repository includes an `environment.yml` specifying all required dependencies, including `ffmpeg` for video encoding.

### Create & activate the conda environment:
```bash
# Clone the repository (if not already local) and cd into it:
cd ~/wi4049tu/n-body-knows-the-trouble

# Create environment from environment.yml
conda env create -f environment.yml

# Activate the environment
conda activate nbody
```

---

## 2. Project Architecture

```
n-body-knows-the-trouble/
├── main.py              # Main simulation CLI entry point
├── model_factory.py     # ModelFactory dispatching to solver classes
├── models/              # Modular solver package
│   ├── __init__.py
│   ├── generic_model.py # GenericModel ABC (ICs, evaluation, saving)
│   ├── cpu_serial_model.py
│   ├── cpu_serial_barnes_hutt_model.py
│   ├── cpu_serial_barnes_hutt_fp32_model.py
│   ├── cpu_serial_fmm_model.py
│   ├── cpu_serial_fmm_fp32_model.py
│   ├── cpu_numba_upper_triangle_model.py
│   ├── cpu_numba_barnes_hutt_model.py
│   ├── cpu_numba_barnes_hutt_fp32_model.py
│   ├── cpu_numba_fmm_model.py
│   ├── cpu_numba_fmm_fp32_model.py
│   ├── cpu_mpi_base.py
│   ├── cpu_mpi_even_full_model.py
│   ├── cpu_mpi_even_symmetric_model.py
│   ├── cpu_mpi_even_symmetric_fp32_model.py
│   ├── cpu_mpi_hilbert_full_model.py
│   ├── cpu_mpi_hilbert_symmetric_model.py
│   ├── cpu_mpi_numba_symmetric_model.py
│   ├── gpu_pytorch_naive_model.py
│   ├── gpu_pytorch_upper_triangle_model.py
│   └── gpu_numba_model.py
├── renderers.py         # GenericRenderer ABC + DiscreteRenderer / DensityRenderer (+ CLI)
├── bench.py             # Benchmarking & complexity scaling analysis tool
├── verify.py            # Standalone trajectory verification CLI (reference vs. candidate)
├── environment.yml      # Conda environment definition
├── results/             # Saved simulation trajectories (.npy)
├── renders/             # Generated video animations (.mp4)
└── benchmarks/          # Benchmark scaling plots (.png) and metrics (.csv)
```

### Architecture Schematic

```mermaid
flowchart TD
    subgraph Setup ["Environment, Tooling & Tests"]
        ENV["environment.yml"]
        INST["install.py (Conda / DelftBlue SLURM setup)"]
        TEST["test.py (unittest suite)"]
        PROTO["Main.py (standalone prototype)"]
        ENV --> INST
    end

    subgraph CLI ["CLI Entry Points"]
        MAIN["main.py (Simulation CLI)"]
        BENCH["bench.py (Benchmarking & Scaling CLI)"]
        REND_CLI["renderers.py (Standalone Renderer CLI)"]
        VERIFY["verify.py (Trajectory Verification CLI)"]
    end

    subgraph Core ["Factory & Base Abstractions"]
        FACTORY["model_factory.py (ModelFactory)"]
        GENERIC["models/generic_model.py (GenericModel ABC)"]
        MPIBASE["models/cpu_mpi_base.py (CPUMPIBaseModel + Hilbert)"]
        ROOF["roofline.py (Hardware Probe & Roofline Model)"]
    end

    subgraph Solvers ["Solver Backends (models/)"]
        S_SER["CPU Serial (NumPy): Direct, Barnes-Hut (FP64/FP32), FMM (FP64/FP32)"]
        S_NB["CPU Numba (@njit): Upper-Triangle*, Barnes-Hut (FP64/FP32*), FMM (FP64/FP32*)"]
        S_MPI["CPU MPI (mpi4py): Even Full/Sym (FP64/FP32*), Hilbert Full/Sym, MPI+Numba Sym"]
        S_GPU["GPU (CUDA): PyTorch Naive/Upper-Tri, Numba CUDA*"]
    end

    subgraph Rendering ["Visualization (renderers.py)"]
        GREND["GenericRenderer ABC"]
        DISC["DiscreteRenderer (scatter)"]
        DENS["DensityRenderer (2D heatmap)"]
        GREND --> DISC
        GREND --> DENS
    end

    subgraph Outputs ["Generated Artifacts"]
        RES["results/*.npy (shape 2 x N x T+1)"]
        VID["renders/*.mp4 (full & initial extents)"]
        BMOUT["benchmarks/*.csv & *.png (scaling + roofline plots)"]
    end

    MAIN --> FACTORY
    MAIN --> GREND
    BENCH --> FACTORY
    BENCH --> ROOF
    REND_CLI --> GREND

    FACTORY --> S_SER
    FACTORY --> S_NB
    FACTORY --> S_MPI
    FACTORY --> S_GPU

    GENERIC -. "inherited by" .-> S_SER
    GENERIC -. "inherited by" .-> S_NB
    GENERIC -. "inherited by" .-> MPIBASE
    GENERIC -. "inherited by" .-> S_GPU
    MPIBASE -. "inherited by" .-> S_MPI

    S_SER --> RES
    S_NB --> RES
    S_MPI --> RES
    S_GPU --> RES

    RES --> GREND
    RES --> VERIFY
    DISC --> VID
    DENS --> VID
    BENCH --> BMOUT
    ROOF --> BMOUT

    TEST -. "validates" .-> MAIN
    TEST -. "validates" .-> BENCH
    TEST -. "validates" .-> FACTORY
    TEST -. "validates" .-> GREND
    TEST -. "validates" .-> ROOF
    TEST -. "validates" .-> INST
```

> `*` marks the 5 current (non-deprecated) solver classes in `ModelFactory.CURRENT_CLASSES`: `CPUMPIEvenSymmetricFP32Model`, `CPUNumbaBarnesHuttFP32Model`, `CPUNumbaFMMFP32Model`, `CPUNumbaUpperTriangleModel`, and `GPUNumbaModel`.

### Data Structures & File Conventions

- **Initial Conditions file** (`--initial-condition <path.npy>`):
  - 2D array of shape `(N, 2)`: each row is `[x, y]`.
  - Particles start with **zero initial velocity**.
  - If omitted, random coordinates are generated across a $[0, 150) \times [0, 150)$ domain.
- **Simulation Results** (`results/<timestamp>_<uuid>.npy`):
  - 3D array of shape `(2, N, T+1)`:
    - `data[0, :, t]`: x-coordinates of all $N$ particles at timestep $t$.
    - `data[1, :, t]`: y-coordinates of all $N$ particles at timestep $t$.
    - $t = 0$ is the initial condition; $t = T$ is the final step.

---

## 3. How to Use the Main Program (`main.py`)

`main.py` coordinates argument parsing, initial condition loading/generation, simulation solving, result persistence, and optional video rendering.

### CLI Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--processor` | string | **Required** | Choice of back-end: `cpu-serial`, `cpu-serial-barnes-hutt`, `cpu-serial-barnes-hutt-fp32`, `cpu-serial-fmm`, `cpu-serial-fmm-fp32`, `cpu-numba-upper-triangle`, `cpu-numba-barnes-hutt`, `cpu-numba-barnes-hutt-fp32`, `cpu-numba-fmm`, `cpu-numba-fmm-fp32`, `cpu-mpi-even-full`, `cpu-mpi-even-symmetric`, `cpu-mpi-even-symmetric-fp32`, `cpu-mpi-hilbert-full`, `cpu-mpi-hilbert-symmetric`, `cpu-mpi-numba-symmetric`, `gpu-pytorch-naive`, `gpu-pytorch-upper-triangle`, or `gpu-numba`. |
| `--theta` | float | `0.5` | Opening-angle threshold for Barnes-Hut / FMM solvers. |
| `--fmm-order` | int | `5` | Multipole expansion order for `cpu-serial-fmm` / `cpu-numba-fmm`. |
| `--n-bodies` | int | None | Number of random particles to generate (mutually exclusive with `--initial-condition`). |
| `--initial-condition` | path | None | Path to `.npy` file of shape `(N, 2)` with initial coordinates. |
| `--dt` | float | **Required** | Integrator timestep $\Delta t$ (e.g. `0.05`). |
| `--n-timesteps` | int | **Required** | Total integration steps $T$ (e.g. `1000`). |
| `--n-cores` | int | None | Optional CPU core count metadata. |
| `--render` | string | None | Optional renderer: `discrete` (scatter) or `density` (heatmap). |
| `--render-extent` | string | `both` | Extents to render: `both` (2 videos), `full`, or `initial`. |

---

### Sample Usages & Outputs (`main.py`)

#### Example A: Run Serial Simulation (No Video)
Runs a 400-body simulation for 500 timesteps:
```bash
python main.py --processor cpu-serial --n-bodies 400 --dt 0.05 --n-timesteps 500
```

**Output:**
```
Results saved → results/20261116_203512_a8b9c1d2.npy

────────────────────────────────────────────────────
 Simulation Performance  [CPUSerialModel]
────────────────────────────────────────────────────
 Particles (N)       : 400
 Timesteps (T)       : 500 (dt = 0.05)
 Total wall time     : 7.2140 s
 CPU time            : 7.2110 s (100.0% CPU)
 Time per step       : 14.428 ms
 Simulation rate     : 69.3 steps/s
 Pairwise throughput: 5.53 M pairs/s
 Peak heap memory    : 9.78 MB
 Process RSS memory  : 68.20 MB
────────────────────────────────────────────────────
```

#### Example B: Run Simulation and Generate Both Videos
Runs 300 bodies with `--render discrete` to produce both the **full extent** and **zoomed initial extent (+20%)** videos:
```bash
python main.py --processor cpu-serial --n-bodies 300 --dt 0.05 --n-timesteps 300 --render discrete
```

**Output:**
```
Results saved → results/20261116_204010_e4f5a6b7.npy

────────────────────────────────────────────────────
 Simulation Performance  [CPUSerialModel]
────────────────────────────────────────────────────
 Particles (N)       : 300
 Timesteps (T)       : 300 (dt = 0.05)
 Total wall time     : 2.4510 s
 CPU time            : 2.4490 s (99.9% CPU)
 Time per step       : 8.170 ms
 Simulation rate     : 122.4 steps/s
 Pairwise throughput: 5.49 M pairs/s
 Peak heap memory    : 5.52 MB
 Process RSS memory  : 65.40 MB
────────────────────────────────────────────────────

Rendering 301 frames (full extent) → renders/20261116_204010_e4f5a6b7_full.mp4 …
Video saved → renders/20261116_204010_e4f5a6b7_full.mp4
Rendering 301 frames (initial extent + 20%) → renders/20261116_204010_e4f5a6b7_initial.mp4 …
Video saved → renders/20261116_204010_e4f5a6b7_initial.mp4
```

---

## 4. How to Use the Benchmark Program (`bench.py`)

`bench.py` analyzes how computational runtime and memory scale with particle count $N$ across all available solver back-ends, fits a Roofline performance model for the detected hardware, and verifies whether each model matches its predicted Big-O complexity ($O(N^2)$, $O(N \log N)$, or $O(N)$). It fits empirical power-law models $T(N) = a \cdot N^b$ and plots comparison graphs.

### CLI Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--processor` | strings | all registered | One or more solver back-ends or group aliases (`all`, `cpu-all`, `cpu-mpi-all`, `gpu-all`). |
| `--n-cores` | ints | `4` | One or more CPU core / MPI rank counts to benchmark (e.g. `--n-cores 4 8 16 32`). |
| `--theta` | float | `0.5` | Barnes-Hut / FMM opening-angle threshold. |
| `--fmm-order` | int | `5` | Multipole expansion order for FMM. |
| `--n-bodies` | ints | `200 400 600 800` | List of particle counts to benchmark. |
| `--n-timesteps` | int | `20` | Number of timesteps per trial. |
| `--dt` | float | `0.05` | Integration timestep size. |
| `--repeats` | int | `2` | Number of repetitions per $N$ for averaging. |
| `--warmup` | int | `1` | Number of untimed warmup iterations per $N$. |
| `--output-plot` | path | `benchmarks/complexity_scaling.png` | Destination image file for plot. |
| `--output-data` | path | `benchmarks/scaling_data.csv` | Destination CSV file for metrics. |

---

### Sample Usages & Outputs (`bench.py`)

#### Example A: Run Standard Scaling Benchmark
```bash
python bench.py --n-bodies 50 100 200 400 800 --n-timesteps 100 --repeats 2
```

**Output:**
```
======================================================================
 Starting N-Body Scaling Benchmark  [cpu-serial]
 Particle counts (N) : [50, 100, 200, 400, 800]
 Timesteps (T)       : 100 (dt = 0.05)
 Repetitions per N   : 2 (warmup = 1)
======================================================================

     N |   Wall Time (s) |    Std (s) |   Time/Step (ms) |   Peak Heap (MB) |   Throughput (M/s)
────────────────────────────────────────────────────────────────────────────────────────────────
    50 |          0.0187 |     0.0020 |            0.187 |             0.20 |               6.62
   100 |          0.0330 |     0.0016 |            0.330 |             0.62 |              15.02
   200 |          0.2508 |     0.0093 |            2.508 |             2.45 |               7.95
   400 |          1.2995 |     0.0809 |           12.995 |             9.78 |               6.16
   800 |          3.8729 |     0.0120 |           38.729 |            39.09 |               8.25
────────────────────────────────────────────────────────────────────────────────────────────────

======================================================================
 Computational Complexity Analysis
======================================================================
 Empirical Model      : T(N) = 4.16e-06 · N^2.07
 Empirical Exponent   : b = 2.07  (R² = 0.9815)
 Theoretical Scaling  : O(N²) quadratic scaling (R² = 0.9903)
 Verdict              : Closely matches theoretical O(N²) all-pairs scaling!
======================================================================

Benchmark CSV data saved → benchmarks/scaling_data.csv
Benchmark plot successfully saved → benchmarks/complexity_scaling.png
```

#### Generated Benchmark Artifacts:
1. **Plot (`benchmarks/complexity_scaling.png`)**:
   - **Top-left**: Linear scaling $T(N)$ vs $N$ with empirical curve fit vs theoretical $O(N^2)$.
   - **Top-right**: Log-log scaling $\log T$ vs $\log N$ with empirical slope ($b = 2.07$) vs theoretical slope ($b = 2.00$).
   - **Bottom-left**: Pairwise throughput (million interaction pairs / sec) vs $N$.
   - **Bottom-right**: Peak heap memory footprint (MB) vs $N$.
2. **Data (`benchmarks/scaling_data.csv`)**:
   - Full tabular breakdown of mean and std dev across runs.

---

## 5. How to Use the Renderer (`renderers.py`)

`renderers.py` can be used directly from the command line to re-render any existing simulation result (`.npy`) without having to re-run the physics simulation.

### Dual Extent Support
Every render generates two perspectives by default:
1. **Full Extent (`_full.mp4`)**:
   Encompasses all particles across all simulation timesteps with a 5% border buffer.
2. **Initial Extent + 20% (`_initial.mp4`)**:
   Focuses on the initial particle envelope at $t = 0$, expanded by **20% on all sides**:
   $$x \in [x_{\min}^{(0)} - 0.20 \Delta x^{(0)},\; x_{\max}^{(0)} + 0.20 \Delta x^{(0)}]$$
   $$y \in [y_{\min}^{(0)} - 0.20 \Delta y^{(0)},\; y_{\max}^{(0)} + 0.20 \Delta y^{(0)}]$$

### CLI Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--input`, `-i` | path | **Required** | Path to `.npy` result file (shape `2×N×T`). |
| `--render`, `-r` | string | **Required** | `discrete` (scatter particles) or `density` (2D heatmap). |
| `--output`, `-o` | path | `renders/<input_stem>.mp4` | Base output path. Automatically appends `_full.mp4` and `_initial.mp4` when extent is `both`. |
| `--extent`, `-e` | string | `both` | Extent to render: `both` (default, 2 videos), `full`, or `initial`. |
| `--bins` | int | `64` | Number of histogram bins for the `density` renderer. |
| `--fps` | int | `30` | Frames per second. |
| `--dpi` | int | `100` | Matplotlib figure resolution. |

---

### Sample Usages & Outputs (`renderers.py`)

#### Example A: Render Heatmap Density Videos (Both Extents)
```bash
python renderers.py --input results/20261116_203301_052b4958.npy --render density
```

**Output:**
```
Rendering 16 frames (full extent) → renders/20261116_203301_052b4958_full.mp4 …
Video saved → renders/20261116_203301_052b4958_full.mp4
Rendering 16 frames (initial extent + 20%) → renders/20261116_203301_052b4958_initial.mp4 …
Video saved → renders/20261116_203301_052b4958_initial.mp4
```

#### Example B: Render Only the Zoomed Initial Extent as Particles
```bash
python renderers.py -i results/20261116_203301_052b4958.npy -r discrete --extent initial -o renders/zoom.mp4
```

**Output:**
```
Rendering 16 frames (initial extent + 20%) → renders/zoom.mp4 …
Video saved → renders/zoom.mp4
```

---

## 6. How to Use the Verification Tool (`verify.py`)

`verify.py` is a standalone CLI tool for checking whether a candidate simulation result (`.npy`) matches a reference result (`.npy`) that is assumed to be the true, physically accurate solution (for example, comparing an FP32 or approximate Barnes--Hut/FMM run against a double-precision exact reference started from the same initial conditions).

### What It Checks
Both `.npy` files must store trajectory arrays of shape `(2, N, T+1)`. `verify.py` casts both arrays to `float64` for analysis and evaluates:
1. **Shape & Finiteness:** Verifies identical `(2, N, T+1)` shapes and confirms no `NaN` or `Inf` values appear.
2. **Initial Condition Consistency ($t = 0$):** Confirms both runs started from the same initial particle coordinates (`--ic-tol`).
3. **Position Accuracy:** Computes global and final-step Euclidean RMSE, mean error, maximum single-particle error, and global relative $L_2$ error across all particles and timesteps.
4. **Physical Invariants:** Checks maximum center-of-mass (CoM) deviation against the reference (momentum conservation for an isolated equal-mass system) and reports each trajectory's CoM drift as well as maximum relative radius-of-gyration error.

The script exits with status code **`0`** on `PASS` and **`1`** on `FAIL`, making it suitable for automated pipelines.

### CLI Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--reference`, `-r` | path | **Required** | Path to the reference `.npy` file assumed to be true and physical. |
| `--candidate`, `-c` | path | **Required** | Path to the candidate `.npy` file to be checked. |
| `--rmse-tol` | float | `1e-2` | Maximum allowed global Euclidean position RMSE. |
| `--rel-tol` | float | `1e-2` | Maximum allowed global relative $L_2$ error. |
| `--com-tol` | float | `1e-3` | Maximum allowed center-of-mass deviation from the reference. |
| `--max-error-tol` | float | None | Optional hard upper bound on the single-particle max Euclidean error. |
| `--ic-tol` | float | `1e-5` | Maximum allowed Euclidean difference at $t = 0$. |
| `--plot` | path | None | Optional `.png` output path to save position and CoM error curves over time. |
| `--json` | path | None | Optional `.json` output path to save machine-readable verification metrics. |

### Sample Usages & Outputs (`verify.py`)

#### Example A: Verify a Candidate Trajectory Against a Reference
```bash
python verify.py --reference results/ref_exact_fp64.npy --candidate results/bh_fp32.npy
```

**Output:**
```
────────────────────────────────────────────────────────────
 N-Body Trajectory Verification  [PASS]
────────────────────────────────────────────────────────────
 Reference file      : results/ref_exact_fp64.npy (float64)
 Candidate file      : results/bh_fp32.npy (float32)
 Particles (N)       : 400
 Timesteps (T)       : 500
 IC max error (t=0)  : 3.1245e-06
 Global RMSE         : 1.4820e-03
 Global mean error   : 8.9104e-04
 Global max error    : 1.2035e-02
 Final-step RMSE     : 3.0412e-03
 Final-step max err  : 1.2035e-02
 Relative L2 error   : 1.6210e-05
 Max CoM deviation   : 4.1022e-05
 Ref / Cand CoM drift: 1.4211e-14 / 4.1022e-05
 Max rel Rg error    : 2.3180e-05
────────────────────────────────────────────────────────────
```

#### Example B: Custom Tolerances with Diagnostic Plot & JSON Report
```bash
python verify.py -r results/ref.npy -c results/cand.npy --rmse-tol 1e-3 --max-error-tol 5e-2 --plot benchmarks/verify_errors.png --json benchmarks/verify_report.json
```

---

## 7. Guide for Group Members Implementing New Solvers

To add a new CPU, MPI, or GPU solver, create a subclass of `GenericModel` in `models/`, implement `_run_solver(self)`, and register it in `ModelFactory.PROCESSOR_MAP` in `model_factory.py`.

Because all subclasses inherit from `GenericModel`, initial condition generation, timing, memory monitoring, result saving, benchmarking, and video rendering will automatically work without any extra boilerplate!

## 8. Reproduction of results:
To reproduce the experiments shown in the presentation, there are 3 separate scripts which each assume a clean install of a linux based system. As they activly clone the repo, adding them as a script in them would be superfluous.
They can be copied from the following code blocks for each type of benchmark. Make sure that the output locations exist on your machine.
As the project did not use Delftblue, no slurm files are given.

#### CPU Serial Benchmark

```
#!/usr/bin/bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b
~/miniconda3/bin/conda init
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda install -c conda-forge htop -y
git clone https://github.com/parallel-tupperware/n-body-knows-the-trouble.git
cd /n-body-knows-the-trouble
python install.py
conda activate nbody
python bench.py --processor cpu-numba-barnes-hutt-fp32 cpu-numba-fmm-fp32 --n-bodies 1000 10000 100000 1000000 --n-timesteps 1000 --warmup 0 --repeats 1 --plot-serial /workspace/serial_plots --output-data /workspace/serial_plots/scaling_data.csv --save --save-dir /workspace/serial_plots/results
runpodctl remove pod $RUNPOD_POD_ID
```

#### CPU MPI Benchmark

```
#!/usr/bin/bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b
~/miniconda3/bin/conda init
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda install -c conda-forge htop -y
git clone https://github.com/parallel-tupperware/n-body-knows-the-trouble.git
cd /n-body-knows-the-trouble
python install.py
conda activate nbody
python bench.py --processor cpu-mpi-even-symmetric-fp32 --n-cores 2 4 8 16 32 --n-bodies 500 1000 2000 5000 10000 20000 50000 100000 --n-timesteps 100 --warmup 0 --repeats 1 --plot-mpi /workspace/mpi_fp32_plots --output-data /workspace/serial_plots/scaling_data.csv --save --save-dir /workspace/serial_plots/results
runpodctl remove pod $RUNPOD_POD_ID
```

#### GPU Benchmark

```
#!/usr/bin/bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b
~/miniconda3/bin/conda init
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda install -c conda-forge nvtop -y
conda install -c conda-forge htop -y
git clone https://github.com/parallel-tupperware/n-body-knows-the-trouble.git
#pwd
#ls
cd /n-body-knows-the-trouble
python install.py
conda activate nbody
python bench.py --processor gpu-numba --n-bodies 10000 100000 1000000 --n-timesteps 1000 --warmup 1 --repeats 5 --output-plot /workspace/rtxpro6000/complexity_scaling_gpu.png --output-gpu-plot /workspace/rtxpro6000/gpu_plot.png --output-roofline-plot /workspace/rtxpro6000/roofline_plot.png --output-data /workspace/rtxpro6000/results.csv
runpodctl remove pod $RUNPOD_POD_ID	
```
