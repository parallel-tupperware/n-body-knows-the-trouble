from .cpu_mpi_base import CPUMPIBaseModel


class CPUMPIHilbertSymmetricModel(CPUMPIBaseModel):
    """
    MPI-parallel naive O(N^2) CPU solver using Velocity-Verlet integration.

    * Domain decomposition: bodies are ordered along a 2D Hilbert space-filling
      curve for cache/memory locality and split evenly across MPI ranks.
    * Force computation: symmetric half-ring evaluation using Newton's 3rd law
      (computes each pairwise force F_IJ once and applies -F_IJ to body J,
      halving force evaluations).
    """

    EXPECTED_COMPLEXITY = "O(N^2)"
    DECOMPOSITION = "hilbert"
    SYMMETRIC_FORCES = True
