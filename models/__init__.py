"""
Model package exposing GenericModel and solver subclasses.
"""

from .generic_model import GenericModel, DEFAULT_MG, DEFAULT_R0, DEFAULT_SIDE_LEN
from .cpu_serial_model import CPUSerialModel
from .cpu_serial_barnes_hutt_model import CPUSerialBarnesHuttModel
from .cpu_serial_barnes_hutt_fp32_model import CPUSerialBarnesHuttFP32Model
from .cpu_serial_fmm_model import CPUSerialFMMModel
from .cpu_serial_fmm_fp32_model import CPUSerialFMMFP32Model
from .cpu_numba_upper_triangle_model import CPUNumbaUpperTriangleModel
from .cpu_numba_barnes_hutt_model import CPUNumbaBarnesHuttModel
from .cpu_numba_barnes_hutt_fp32_model import CPUNumbaBarnesHuttFP32Model
from .cpu_numba_fmm_model import CPUNumbaFMMModel, build_fmm_sparse_tables
from .cpu_numba_fmm_fp32_model import CPUNumbaFMMFP32Model
from .cpu_mpi_base import (
    CPUMPIBaseModel,
    DEFAULT_HILBERT_ORDER,
    DEFAULT_HILBERT_REBALANCE_EVERY,
    hilbert_indices_2d,
    partition_counts_and_displs,
)
from .cpu_mpi_even_full_model import CPUMPIEvenFullModel
from .cpu_mpi_even_symmetric_model import CPUMPIEvenSymmetricModel
from .cpu_mpi_even_symmetric_fp32_model import CPUMPIEvenSymmetricFP32Model
from .cpu_mpi_hilbert_full_model import CPUMPIHilbertFullModel
from .cpu_mpi_hilbert_symmetric_model import CPUMPIHilbertSymmetricModel
from .cpu_mpi_numba_symmetric_model import CPUMPINumbaSymmetricModel, folded_cyclic_rows
from .gpu_pytorch_naive_model import GPUPyTorchNaiveModel
from .gpu_pytorch_upper_triangle_model import GPUPyTorchUpperTriangleModel
from .gpu_numba_model import GPUNumbaModel

__all__ = [
    "GenericModel",
    "DEFAULT_MG",
    "DEFAULT_R0",
    "DEFAULT_SIDE_LEN",
    "DEFAULT_HILBERT_ORDER",
    "DEFAULT_HILBERT_REBALANCE_EVERY",
    "CPUSerialModel",
    "CPUSerialBarnesHuttModel",
    "CPUSerialBarnesHuttFP32Model",
    "CPUSerialFMMModel",
    "CPUSerialFMMFP32Model",
    "CPUNumbaUpperTriangleModel",
    "CPUNumbaBarnesHuttModel",
    "CPUNumbaBarnesHuttFP32Model",
    "CPUNumbaFMMModel",
    "CPUNumbaFMMFP32Model",
    "build_fmm_sparse_tables",
    "CPUMPIBaseModel",
    "CPUMPIEvenFullModel",
    "CPUMPIEvenSymmetricModel",
    "CPUMPIEvenSymmetricFP32Model",
    "CPUMPIHilbertFullModel",
    "CPUMPIHilbertSymmetricModel",
    "CPUMPINumbaSymmetricModel",
    "folded_cyclic_rows",
    "hilbert_indices_2d",
    "partition_counts_and_displs",
    "GPUPyTorchNaiveModel",
    "GPUPyTorchUpperTriangleModel",
    "GPUNumbaModel",
]
