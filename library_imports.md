# Library Imports Overview

This document catalogs all Python library and module imports across all **30 `.py` files** in `n-body-knows-the-trouble`, explains why each is imported, and provides a summary of distinct values.

> **Note on `environment.yml`:** The Conda environment file declares `python=3.12`, `numpy>=1.26`, `scipy>=1.12`, `matplotlib>=3.8`, `psutil>=5.9`, `ffmpeg`, `mpi4py>=3.1`, and `pip`. While `scipy` is listed in `environment.yml`, it is not imported in any `.py` file in the repository. `ffmpeg` is an external binary used for video encoding via `matplotlib.animation` (and checked in `test.py`).

---

## 1. Distinct Imported Libraries & Modules

### Third-Party Libraries (6 distinct top-level packages)

| Library | Submodules / Symbols Imported | Files Importing It | Why It Is Used |
| :--- | :--- | :--- | :--- |
| **`numpy`** | `numpy` (as `np`) | 20 files (`Main.py`, `bench.py`, `renderers.py`, `roofline.py`, `test.py`, `models/generic_model.py`, and 14 solver models) | Core numerical array storage (`Pos`, `Vel`, masses, forces), vectorized N-body physics, `.npy` trajectory persistence, and roofline microbenchmarks. |
| **`matplotlib`** | `matplotlib`, `matplotlib.pyplot` (`plt`), `matplotlib.animation` (`animation`), `matplotlib.patches` (`mpatches`), `matplotlib.cm` (`cm`) | 5 files (`Main.py`, `bench.py`, `renderers.py`, `roofline.py`, `test.py`) | Rendering 2D particle/density animations (`.mp4`/`.gif`), plotting scaling benchmarks and roofline charts (Agg backend in headless mode), and verifying plot outputs in tests. |
| **`numba`** | `numba` (as `nb`), `njit`, `float32` (`nb_f32`), `float64`, `cuda` | 10 files (`bench.py`, `roofline.py`, `test.py`, `models/cpu_mpi_numba_symmetric_model.py`, `models/cpu_numba_*.py` (5), `models/gpu_numba_model.py`) | CPU JIT compilation (`@njit`) for Barnes–Hut, FMM, upper-triangle, and MPI-Numba solvers; CUDA GPU kernels (`@cuda.jit`) for `GPUNumbaModel`, hardware probing in `roofline.py`, and availability checks in `bench.py` / `test.py`. |
| **`mpi4py`** | `MPI` | 6 files (`bench.py`, `main.py`, `test.py`, `models/cpu_mpi_base.py`, `models/cpu_mpi_even_symmetric_fp32_model.py`, `models/cpu_mpi_numba_symmetric_model.py`) | Distributed-memory CPU parallelism (`MPI.COMM_WORLD`, `Allgather`, `Allgatherv`, `Allreduce`, rank/size coordination) across MPI N-body models and CLI/benchmark runners. |
| **`torch`** | `torch` (also as `pt`) | 5 files (`bench.py`, `roofline.py`, `test.py`, `models/gpu_pytorch_naive_model.py`, `models/gpu_pytorch_upper_triangle_model.py`) | GPU-accelerated tensor N-body force calculations on CUDA, plus CUDA device detection and GPU memory/compute roofline microbenchmarks. |
| **`psutil`** | `psutil` | 5 files (`roofline.py`, `models/generic_model.py`, `models/cpu_mpi_base.py`, `models/cpu_mpi_even_symmetric_fp32_model.py`, `models/cpu_mpi_numba_symmetric_model.py`) | Tracking per-process RSS memory usage (`Process().memory_info().rss`) during simulation runs and reading CPU core counts / total system RAM in `roofline.py`. |

### Python Standard Library Modules (25 distinct top-level modules)

| Module | Submodules / Symbols | Why It Is Used |
| :--- | :--- | :--- |
| **`__future__`** | `annotations` | Enables postponed evaluation of type annotations (PEP 563) in 11 files (`bench.py`, `install.py`, `roofline.py`, `test.py`, and 7 `models/*.py` files). |
| **`abc`** | `ABC`, `abstractmethod` | Defines abstract base interfaces `GenericModel` (`models/generic_model.py`) and `GenericRenderer` (`renderers.py`). |
| **`argparse`** | `argparse` | Parses CLI flags and arguments in `main.py`, `bench.py`, `install.py`, `renderers.py`, and `test.py`. |
| **`concurrent`** | `concurrent.futures.ThreadPoolExecutor` | Runs multi-threaded `np.copyto` memory-bandwidth probes in `roofline.py`. |
| **`csv`** | `csv` | Writes and validates benchmark scaling CSV files (`benchmarks/scaling_data.csv`) in `bench.py` and `test.py`. |
| **`dataclasses`** | `dataclass` | Defines structured hardware profile records (`DetectedSystem`) in `roofline.py`. |
| **`datetime`** | `datetime` | Generates timestamped run filenames in `models/generic_model.py` and benchmark timestamps in `bench.py`. |
| **`getpass`** | `getpass` | Fallback username lookup (`getpass.getuser()`) for DelftBlue scratch directory resolution in `install.py`. |
| **`json`** | `json` | Serializes and deserializes temporary MPI benchmark worker payloads in `bench.py`. |
| **`math`** | `math` | Scalar math operations (`sqrt`, `ceil`, `log2`, `floor`, `isfinite`) in `Main.py`, `roofline.py`, and 10 tree/FMM/CUDA solver models. |
| **`os`** | `os` | Environment variables, directory creation, path manipulation, CPU core counts, and MPI/headless settings across 10 files. |
| **`pathlib`** | `Path` | Object-oriented filesystem path handling in `bench.py`, `install.py`, and `test.py`. |
| **`platform`** | `platform` | Detects OS, architecture, and host node name in `install.py` and `roofline.py`. |
| **`re`** | `re` | Regex parsing of `nvidia-smi`, `lscpu`, `/proc/cpuinfo`, and CUDA version strings in `install.py` and `roofline.py`. |
| **`shutil`** | `shutil` | Locates external executables (`which` for `conda`, `mpirun`, `mpiexec`, `nvidia-smi`, `ffmpeg`) and disk/directory utilities in `bench.py`, `install.py`, `roofline.py`, and `test.py`. |
| **`socket`** | `socket` | Reads FQDN/hostname (`socket.getfqdn()`) for DelftBlue cluster detection and system identification in `install.py` and `roofline.py`. |
| **`struct`** | `struct` | Unpacks PNG header bytes (`>II`) in `test.py` to verify generated plot image dimensions. |
| **`subprocess`** | `subprocess` | Spawns MPI workers (`mpirun`/`mpiexec`), runs `nvidia-smi`/`conda`/CLI tests, and probes hardware in `bench.py`, `install.py`, `roofline.py`, and `test.py`. |
| **`sys`** | `sys` | Modifies `sys.path`, reads `sys.executable` / `sys.argv`, writes to `stderr`, and inspects Python version in `bench.py`, `install.py`, `main.py`, `roofline.py`, and `test.py`. |
| **`tempfile`** | `tempfile` | Creates temporary JSON files for MPI benchmark workers in `bench.py` and temporary directories/files for isolated unit tests in `test.py`. |
| **`time`** | `time` | High-resolution wall-clock timing (`perf_counter`) for simulation steps, benchmarks, and roofline probes in `roofline.py`, `models/generic_model.py`, and 3 MPI models. |
| **`tracemalloc`** | `tracemalloc` | Measures peak Python heap memory allocations during simulation runs in `models/generic_model.py` and 3 MPI models. |
| **`typing`** | `Any` | Type annotations in `roofline.py`. |
| **`unittest`** | `unittest`, `unittest.mock` | Unit test framework, `@skipUnless` guards, and mocking in `test.py`. |
| **`uuid`** | `uuid` | Generates short unique IDs for saved `.npy` simulation result filenames in `models/generic_model.py`. |

### Local Repository Modules & Packages (28 distinct imports)

- Top-level modules: `bench`, `install`, `main` (as `main_cli`), `model_factory`, `renderers`, `roofline`
- `models` package and its submodules: `models`, `generic_model`, `cpu_serial_model`, `cpu_serial_barnes_hutt_model`, `cpu_serial_barnes_hutt_fp32_model`, `cpu_serial_fmm_model`, `cpu_serial_fmm_fp32_model`, `cpu_numba_upper_triangle_model`, `cpu_numba_barnes_hutt_model`, `cpu_numba_barnes_hutt_fp32_model`, `cpu_numba_fmm_model`, `cpu_numba_fmm_fp32_model`, `cpu_mpi_base`, `cpu_mpi_even_full_model`, `cpu_mpi_even_symmetric_model`, `cpu_mpi_even_symmetric_fp32_model`, `cpu_mpi_hilbert_full_model`, `cpu_mpi_hilbert_symmetric_model`, `cpu_mpi_numba_symmetric_model`, `gpu_pytorch_naive_model`, `gpu_pytorch_upper_triangle_model`, `gpu_numba_model`

---

## 2. Why Each Third-Party Library Is Used in This Project

This project is a high-performance 2D N-body gravitational simulation and benchmarking framework designed to compare algorithmic complexities ($O(N^2)$, $O(N^2/2)$, $O(N \log N)$ Barnes–Hut, $O(N)$ FMM) and hardware backends (serial CPU, JIT-compiled multi-core CPU, distributed MPI CPU, and CUDA GPU). Each of the **6 distinct third-party libraries** serves a specific architectural role:

1. **`numpy` — Core Numerical Representation & Baseline Vectorization**
   - **Why:** Python lists are far too slow and memory-heavy for N-body particle simulations. `numpy` provides contiguous C-order `float64` and `float32` arrays for particle positions `(2, N, T+1)`, velocities, forces, and flat tree/multipole structures.
   - **Where it fits:** Acts as the universal data-exchange format across the entire repository (`GenericModel` I/O, `.npy` trajectory persistence, `renderers.py`, `bench.py` error validation), powers the baseline vectorized `CPUSerialModel`, and provides `np.copyto` / GEMM operations for `roofline.py` hardware microbenchmarks.

2. **`numba` — CPU JIT Compilation & Custom CUDA Kernels**
   - **Why:** Complex algorithms with irregular branching and pointer/index-chasing—such as Barnes–Hut quadtree construction/traversal, FMM sparse multipole passes, and symmetric upper-triangle loops—cannot be expressed cleanly as pure NumPy vector operations without excessive memory overhead or slow Python loop overhead. `numba` (`@njit`, `prange`) compiles these loops to native LLVM machine code on CPU, and `@cuda.jit` enables custom shared-memory tiled CUDA kernels (`GPUNumbaModel`) without writing separate C++/CUDA extensions.
   - **Where it fits:** Accelerates 5 CPU Numba models (`cpu_numba_*`), the hybrid MPI+Numba kernel (`cpu_mpi_numba_symmetric_model.py`), and the Numba CUDA GPU model (`gpu_numba_model.py`), while also exposing CUDA device attributes for `roofline.py`.

3. **`mpi4py` — Distributed-Memory Parallelism Across Ranks/Nodes**
   - **Why:** To scale CPU simulations beyond a single process or across HPC cluster nodes (e.g., DelftBlue via `mpirun`/`mpiexec`), the framework needs explicit message-passing parallelism. `mpi4py` provides Python bindings to MPI (`MPI.COMM_WORLD`, `Allgather`, `Allgatherv`, `Allreduce`) to partition particles evenly or along 2D Hilbert space-filling curves, exchange particle coordinates, and reduce symmetric force contributions across ranks.
   - **Where it fits:** Powers all 6 MPI solver variants (`cpu_mpi_*`), rank-0 coordination in `main.py`, subprocess MPI worker execution in `bench.py`, and multi-rank tests in `test.py`.

4. **`torch` — High-Level GPU Tensor Acceleration & CUDA Probing**
   - **Why:** PyTorch provides an immediate, high-throughput CUDA backend for dense pairwise $N 	imes N$ and upper-triangular force evaluations without writing low-level CUDA C or Numba PTX kernels. Its tensor broadcasting and GPU memory/event APIs make it ideal both as a GPU solver baseline (`GPUPyTorchNaiveModel`, `GPUPyTorchUpperTriangleModel`) and for empirical GPU compute/bandwidth roofline measurements.
   - **Where it fits:** Implements the two PyTorch GPU models and provides CUDA availability checks and GPU microbenchmarks in `bench.py`, `roofline.py`, and `test.py`.

5. **`matplotlib` — Simulation Rendering, Scaling Plots & Roofline Visualization**
   - **Why:** The project requires both qualitative visual verification of N-body dynamics (discrete particle scatter videos and 2D density heatmaps) and quantitative performance analysis (complexity scaling charts and Roofline Model plots). `matplotlib` (`pyplot`, `animation`, `patches`, `cm`) handles both offline video generation (with `ffmpeg`) and headless `Agg`-backend PNG chart generation.
   - **Where it fits:** Used in `renderers.py` and `Main.py` for `.mp4`/`.gif` animations, `bench.py` for scaling plots, `roofline.py` for dual-panel and 16:9 slide roofline plots, and `test.py` for verifying figure/plot outputs.

6. **`psutil` — Process Memory & Host Hardware Telemetry**
   - **Why:** Standard Python `tracemalloc` only tracks Python-level heap allocations and misses native C/NumPy/Numba/MPI buffer allocations. `psutil` (`Process().memory_info().rss`) measures true resident set size (RSS) memory per process/MPI rank during simulations, and queries physical/logical CPU core counts and total system RAM for hardware-aware Roofline modeling.
   - **Where it fits:** Used in `GenericModel` and MPI models for memory profiling, and in `roofline.py` for host CPU/RAM auto-detection.

*(Note: `scipy>=1.12` is declared in `environment.yml`, likely as a standard scientific-stack dependency, but is not currently imported by any `.py` file in the repository.)*

---

## 3. File-by-File Breakdown

### Root Scripts & Modules

#### `Main.py`
Standalone prototype N-body simulation and animation script.
- `numpy` (`np`): Stores particle positions/velocities and computes pairwise gravitational forces.
- `matplotlib.pyplot` (`plt`) *(imported twice)*: Creates figures and axes for plotting the simulation.
- `matplotlib.animation` (`animation`): Builds frame-by-frame particle animations.
- `matplotlib.patches` (`mpatches`): Draws geometric patches/overlays on the plot.
- `matplotlib.cm` (`cm`): Applies colormaps to particle/density visuals.
- `math`: Scalar math calculations for simulation setup.

#### `main.py`
Primary CLI entry point for running N-body simulations and rendering outputs.
- `os`: Path and environment handling (e.g., output directories).
- `argparse`: Parses CLI flags (`--processor`, `--N`, `--T`, `--dt`, `--render`, etc.).
- `sys`: Adjusts `sys.path` / exits cleanly on invalid arguments or MPI rank handling.
- `mpi4py.MPI`: Coordinates rank 0 vs. worker ranks when invoked under `mpirun`/`mpiexec`.
- Local (`model_factory.ModelFactory`, `models.generic_model.*`, `models.cpu_mpi_base.*`, `renderers.GenericRenderer`): Instantiates the requested solver model, loads default simulation constants, and renders results.

#### `model_factory.py`
Factory mapping CLI processor names to solver model classes.
- Local (`models.*`): Imports `GenericModel` and all 20 concrete CPU serial, CPU Numba, CPU MPI, GPU PyTorch, and GPU Numba model classes to register them in `ModelFactory`.

#### `renderers.py`
Visualization classes (`GenericRenderer`, `DiscreteRenderer`, `DensityRenderer`) for turning `.npy` trajectories into animations.
- `os`: Checks/creates output directories for rendered videos/GIFs.
- `argparse`: Supports standalone CLI rendering invocation.
- `numpy` (`np`): Loads trajectory arrays and computes 2D histograms/bounds for density plots.
- `matplotlib.pyplot` (`plt`): Creates figures, scatter plots, and 2D density images.
- `matplotlib.animation` (`animation`): Exports animations via `FuncAnimation` / writers.
- `abc` (`ABC`, `abstractmethod`): Defines the abstract `GenericRenderer` interface.

#### `bench.py`
Benchmarking suite for scaling, accuracy, and roofline analysis across CPU, MPI, and GPU models.
- `__future__.annotations`: Postponed type annotation evaluation.
- `argparse`: Parses benchmark CLI options (particle counts, processors, MPI ranks, output paths).
- `csv`: Saves benchmark results to `benchmarks/scaling_data.csv`.
- `datetime.datetime`: Timestamps benchmark runs.
- `json`: Passes serialized parameters/results between `bench.py` and MPI worker subprocesses.
- `os`, `sys`, `pathlib.Path`: Path resolution, `sys.executable` invocation, and environment setup.
- `shutil`: Locates `mpirun`/`mpiexec` executables.
- `subprocess`: Launches isolated MPI benchmark worker processes.
- `tempfile`: Creates temporary JSON files for MPI subprocess communication.
- `numpy` (`np`): Generates/compares reference trajectories and computes numerical error metrics.
- `matplotlib`, `matplotlib.pyplot` (`plt`): Configures non-interactive backend and plots scaling charts.
- `mpi4py.MPI`: Runs MPI worker mode and queries MPI availability.
- `torch`: Checks CUDA/GPU availability for PyTorch benchmark targets.
- `numba.cuda`: Checks CUDA/GPU availability for Numba CUDA benchmark targets.
- Local (`model_factory.ModelFactory`, `models.generic_model.*`, `models.cpu_mpi_base.*`, `roofline.*`): Runs models, gathers roofline hardware profiles, and generates roofline plots/summaries.

#### `roofline.py`
Hardware auto-detection, empirical bandwidth/FLOP microbenchmarks, and Roofline Model plotting.
- `__future__.annotations`: Postponed type annotations.
- `concurrent.futures.ThreadPoolExecutor`: Multi-threaded `np.copyto` memory bandwidth probe.
- `dataclasses.dataclass`: Defines `DetectedSystem` hardware specification container.
- `math`: Computes arithmetic intensity, FLOPs, log-scale ticks, and ridge points.
- `os`, `sys`, `pathlib` (via `os`/`shutil`): Reads `/proc/cpuinfo`, environment variables, and system paths.
- `platform`: Queries OS, CPU architecture, and node name.
- `re`: Parses `lscpu`, `/proc/cpuinfo`, and `nvidia-smi` output.
- `shutil`: Checks availability of `lscpu`, `nvidia-smi`, etc.
- `socket`: Gets host FQDN/name for hardware banners.
- `subprocess`: Executes `lscpu` / `nvidia-smi` to inspect CPU ISA and GPU specs.
- `time`: Measures `perf_counter` timings for bandwidth and GEMM microbenchmarks.
- `typing.Any`: Type hints for generic result dictionaries.
- `matplotlib`, `matplotlib.pyplot` (`plt`): Draws dual-panel and 16:9 slide-ready roofline plots.
- `numpy` (`np`): Runs FP32/FP64 DGEMM/SGEMM and memory-copy probes; computes plot coordinates.
- `psutil`: Reads physical/logical CPU core counts and total RAM.
- `torch`: Probes GPU compute/memory performance using PyTorch CUDA tensors and events.
- `numba.cuda`, `float32`, `float64`: Probes GPU device attributes and runs CUDA microbenchmarks.

#### `install.py`
DelftBlue HPC-aware environment installer and SLURM job script generator.
- `__future__.annotations`: Postponed type annotations.
- `argparse`: Parses installer flags (`--prefix`, `--scratch`, `--slurm`, etc.).
- `getpass`: Fallback username lookup for `/scratch/$USER` resolution.
- `os`, `pathlib.Path`: Manages environment variables (`CONDA_PKGS_DIRS`, `PIP_CACHE_DIR`, `TMPDIR`), scratch directories, and file paths.
- `platform`: Checks OS/machine architecture and node name.
- `re`: Extracts CUDA version from `nvidia-smi` output.
- `shutil`: Locates `conda`, `mamba`, and `nvidia-smi`.
- `socket`: Detects DelftBlue cluster hostnames (`socket.getfqdn()`).
- `subprocess`: Runs `conda`/`pip` installation commands and `nvidia-smi`.
- `sys`: Checks Python interpreter and exits on fatal setup errors.

#### `test.py`
Comprehensive `unittest` suite covering models, physics accuracy, MPI, GPU, renderers, CLI, benchmarks, installer, and roofline.
- `__future__.annotations`: Postponed type annotations.
- `argparse`, `sys`: Supports custom test runner flags and CLI tests.
- `csv`: Verifies benchmark CSV output format.
- `os`, `pathlib.Path`, `shutil`, `tempfile`: Creates isolated temp workspaces, checks `ffmpeg`/`mpirun`, and manages test artifacts.
- `subprocess`: Tests `main.py`, `bench.py`, and MPI multi-rank execution in subprocesses.
- `unittest`, `unittest.mock`: Defines test suites, `@unittest.skipUnless` hardware guards, and mocks for DelftBlue/GPU/CLI tests.
- `struct`: Unpacks PNG IHDR dimensions (`>II`) to verify generated plot image sizes.
- `matplotlib`, `matplotlib.pyplot` (`plt`): Uses Agg backend and inspects/verifies generated figures.
- `numpy` (`np`): Validates particle states, conservation/accuracy tolerances, and `.npy` outputs.
- `numba`, `numba.cuda`, `torch`, `mpi4py.MPI`: Runtime feature detection for conditional test execution.
- Local (`bench`, `install`, `main`, `renderers`, `roofline`, `model_factory`, `models.*`): Imports all project modules and classes under test.

---

### `models/` Package

#### `models/__init__.py`
Package initializer re-exporting `GenericModel`, default constants, helper functions, and all 20 concrete model classes.
- Local: Imports from `generic_model`, `cpu_serial_*`, `cpu_numba_*`, `cpu_mpi_*`, and `gpu_*`.

#### `models/generic_model.py`
Abstract base class for all N-body solvers, handling initialization, timing, memory profiling, and `.npy` persistence.
- `os`: Creates `results/` directory.
- `uuid`: Generates unique 8-char hex IDs for saved `.npy` filenames.
- `time`: Measures simulation wall-clock execution time.
- `tracemalloc`: Tracks peak Python heap memory during simulation.
- `numpy` (`np`): Allocates and updates particle position/velocity/mass arrays and saves `.npy` files.
- `abc` (`ABC`, `abstractmethod`): Enforces `step()` / solver interface on subclasses.
- `datetime.datetime`: Formats timestamps for output filenames.
- `psutil`: Measures process RSS memory usage.

#### `models/cpu_serial_model.py`
Naive $O(N^2)$ serial NumPy N-body solver.
- `numpy` (`np`): Vectorized pairwise distance and gravitational force calculations.
- Local (`generic_model.GenericModel`): Base class.

#### `models/cpu_serial_barnes_hutt_model.py` & `models/cpu_serial_barnes_hutt_fp32_model.py`
Pure-Python/NumPy Barnes–Hut quadtree solvers (FP64 and FP32).
- `math`: Scalar `sqrt` / geometric calculations during tree traversal.
- `numpy` (`np`): Particle state arrays and tree node/force accumulation.
- Local (`generic_model.GenericModel`): Base class.

#### `models/cpu_serial_fmm_model.py` & `models/cpu_serial_fmm_fp32_model.py`
Pure-Python/NumPy Fast Multipole Method (FMM) solvers (FP64 and FP32).
- `math`: Scalar math for multipole/local expansions and cell geometry.
- `numpy` (`np`): Particle arrays, multipole coefficients, and force accumulation.
- Local (`generic_model.GenericModel`): Base class.

#### `models/cpu_numba_upper_triangle_model.py`
Numba JIT-compiled symmetric $O(N^2/2)$ CPU solver.
- `numpy` (`np`): Particle arrays.
- `numba` (`nb`): `@nb.njit` / `prange` for compiled parallel force loops.
- Local (`generic_model.GenericModel`): Base class.

#### `models/cpu_numba_barnes_hutt_model.py` & `models/cpu_numba_barnes_hutt_fp32_model.py`
Numba JIT-compiled Barnes–Hut quadtree solvers (FP64 and FP32).
- `__future__.annotations`: Postponed type annotations.
- `math`: Scalar `sqrt` inside `@njit` tree-walk kernels.
- `numpy` (`np`): Contiguous arrays for flat quadtree representation and particle states.
- `numba` (`njit`, and `float32 as nb_f32` in FP32): Compiles quadtree construction and traversal to machine code.
- Local (`generic_model.GenericModel`): Base class.

#### `models/cpu_numba_fmm_model.py` & `models/cpu_numba_fmm_fp32_model.py`
Numba JIT-compiled Fast Multipole Method (FMM) solvers (FP64 and FP32).
- `__future__.annotations`: Postponed type annotations.
- `math`: Scalar math inside `@njit` FMM kernels.
- `numpy` (`np`): Arrays for sparse interaction tables, multipole/local expansions, and particles.
- `numba` (`njit`, and `float32 as nb_f32` in FP32): Compiles FMM P2M/M2M/M2L/L2L/L2P/P2P passes.
- Local (`generic_model.GenericModel`, and `cpu_numba_fmm_model.build_fmm_sparse_tables` in FP32): Base class and shared FMM table builder.

#### `models/cpu_mpi_base.py`
Shared base class and Hilbert space-filling curve / partitioning utilities for MPI CPU solvers.
- `__future__.annotations`: Postponed type annotations.
- `os`, `time`, `tracemalloc`: Result directory handling, wall-clock timing, and Python heap profiling.
- `numpy` (`np`): Local particle buffers and force arrays.
- `mpi4py.MPI`: Distributed communication (`Allgather`, `Allgatherv`, `Allreduce`, rank/size).
- `psutil`: Per-rank RSS memory measurement.
- Local (`generic_model.GenericModel`, `_HAS_PSUTIL`): Base class and psutil availability flag.

#### `models/cpu_mpi_even_full_model.py`, `models/cpu_mpi_even_symmetric_model.py`, `models/cpu_mpi_hilbert_full_model.py`, `models/cpu_mpi_hilbert_symmetric_model.py`
MPI solver variants differing by partitioning (even vs. Hilbert) and symmetry (full vs. Newton's 3rd law).
- Local (`cpu_mpi_base.CPUMPIBaseModel`): Inherits all MPI communication, profiling, and force logic, configuring variant flags.

#### `models/cpu_mpi_even_symmetric_fp32_model.py`
FP32 tiled symmetric MPI solver.
- `__future__.annotations`: Postponed type annotations.
- `os`, `time`, `tracemalloc`: Timing and memory profiling.
- `numpy` (`np`): FP32 tiled pairwise force kernels and communication buffers.
- `mpi4py.MPI`: Distributed reductions and collective gathers.
- `psutil`: Per-rank RSS memory tracking.
- Local (`generic_model.GenericModel`, `_HAS_PSUTIL`, `cpu_mpi_base.DEFAULT_TILE_SIZE`, `DEFAULT_DIAG_TILE_SIZE`, `partition_counts_and_displs`): Base class and partitioning helpers.

#### `models/cpu_mpi_numba_symmetric_model.py`
Hybrid MPI + Numba JIT symmetric solver using folded cyclic row distribution.
- `__future__.annotations`: Postponed type annotations.
- `math`: Scalar math in `@njit` kernels.
- `os`, `time`, `tracemalloc`: Timing and memory profiling.
- `numpy` (`np`): Particle and force arrays.
- `mpi4py.MPI`: Distributed collective communication across ranks.
- `numba.njit`: Compiles the symmetric pairwise force kernel on each MPI rank.
- `psutil`: Per-rank RSS memory tracking.
- Local (`generic_model.GenericModel`, `_HAS_PSUTIL`): Base class and psutil flag.

#### `models/gpu_numba_model.py`
CUDA GPU solver written with Numba CUDA kernels.
- `math`: `math.sqrt` inside `@cuda.jit` device kernels.
- `numpy` (`np`): Host-side particle arrays before/after device transfers.
- `numba` (`cuda`, `float32`, `float64`): Defines CUDA kernels, shared memory tiles, and host-device transfers.
- Local (`generic_model.GenericModel`): Base class.

#### `models/gpu_pytorch_naive_model.py` & `models/gpu_pytorch_upper_triangle_model.py`
CUDA GPU solvers implemented with PyTorch tensors (full $N \times N$ and upper-triangular pairwise).
- `torch` (as `pt`): Allocates GPU tensors and executes vectorized pairwise gravitational force operations on CUDA.
- Local (`generic_model.GenericModel`): Base class.
