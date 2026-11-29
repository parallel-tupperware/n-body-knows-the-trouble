from .generic_model import GenericModel


class GPUModel(GenericModel):
    """
    GPU-accelerated solver (stub).

    TODO: implement with CuPy, Numba CUDA, or PyCUDA.
    """

    def _run_solver(self) -> None:
        raise NotImplementedError("GPUModel solver not yet implemented.")