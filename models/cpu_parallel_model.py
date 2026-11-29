from .generic_model import GenericModel


class CPUParallelModel(GenericModel):
    """
    Multi-core CPU solver (stub).

    TODO: implement parallel force computation (e.g. with multiprocessing,
          numba.prange, or joblib).
    """

    def _run_solver(self) -> None:
        raise NotImplementedError(
            "CPUParallelModel solver not yet implemented. "
            f"Would use {self.n_cores} cores."
        )


