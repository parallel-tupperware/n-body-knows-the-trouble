"""
Model package exposing GenericModel and solver subclasses.
"""

from .generic_model import GenericModel, DEFAULT_MG, DEFAULT_R0, DEFAULT_SIDE_LEN
from .cpu_serial_model import CPUSerialModel
from .cpu_serial_barnes_hutt_model import CPUSerialBarnesHuttModel
from .cpu_serial_fmm_model import CPUSerialFMMModel
from .cpu_numba_upper_triangle_model import CPUNumbaUpperTriangleModel
from .cpu_parallel_model import CPUParallelModel
from .gpu_model import GPUModel
from .gpu_pytorch_naive_model import GPUPyTorchNaiveModel
from .gpu_pytorch_upper_triangle_model import GPUPyTorchUpperTriangleModel
from .gpu_numba_model import GPUNumbaModel

__all__ = [
    "GenericModel",
    "DEFAULT_MG",
    "DEFAULT_R0",
    "DEFAULT_SIDE_LEN",
    "CPUSerialModel",
    "CPUSerialBarnesHuttModel",
    "CPUSerialFMMModel",
    "CPUNumbaUpperTriangleModel",
    "CPUParallelModel",
    "GPUModel",
    "GPUPyTorchNaiveModel",
    "GPUPyTorchUpperTriangleModel",
    "GPUNumbaModel",
]
