from .cpu_mpi_base import CPUMPIBaseModel


class CPUMPIEvenSymmetricModel(CPUMPIBaseModel):
    """
    MPI-parallel naive O(N^2) CPU solver using Velocity-Verlet integration.

    * Domain decomposition: bodies are split evenly across MPI ranks in
      contiguous slices of the state array.
    * Force computation: symmetric half-ring evaluation using Newton's 3rd law
      (computes each pairwise force F_IJ once and applies -F_IJ to body J,
      halving force evaluations).
    """

    EXPECTED_COMPLEXITY = "O(N^2)"
    DECOMPOSITION = "even"
    SYMMETRIC_FORCES = True
