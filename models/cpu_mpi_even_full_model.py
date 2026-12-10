from .cpu_mpi_base import CPUMPIBaseModel


class CPUMPIEvenFullModel(CPUMPIBaseModel):
    """
    MPI-parallel naive O(N^2) CPU solver using Velocity-Verlet integration.

    * Domain decomposition: bodies are split evenly across MPI ranks in
      contiguous slices of the state array.
    * Force computation: full all-pairs evaluation (computes both F_IJ and F_JI).
    """

    EXPECTED_COMPLEXITY = "O(N^2)"
    DECOMPOSITION = "even"
    SYMMETRIC_FORCES = False
