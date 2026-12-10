from .cpu_mpi_base import CPUMPIBaseModel


class CPUMPIHilbertFullModel(CPUMPIBaseModel):
    """
    MPI-parallel naive O(N^2) CPU solver using Velocity-Verlet integration.

    * Domain decomposition: bodies are ordered along a 2D Hilbert space-filling
      curve for cache/memory locality and split evenly across MPI ranks.
    * Force computation: full all-pairs evaluation (computes both F_IJ and F_JI).
    """

    EXPECTED_COMPLEXITY = "O(N^2)"
    DECOMPOSITION = "hilbert"
    SYMMETRIC_FORCES = False
