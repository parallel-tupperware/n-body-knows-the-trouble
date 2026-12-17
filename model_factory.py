import warnings

from models.generic_model import GenericModel
from models.cpu_serial_model import CPUSerialModel
from models.cpu_serial_barnes_hutt_model import CPUSerialBarnesHuttModel
from models.cpu_serial_barnes_hutt_fp32_model import CPUSerialBarnesHuttFP32Model
from models.cpu_serial_fmm_model import CPUSerialFMMModel
from models.cpu_serial_fmm_fp32_model import CPUSerialFMMFP32Model
from models.cpu_numba_upper_triangle_model import CPUNumbaUpperTriangleModel
from models.cpu_numba_barnes_hutt_model import CPUNumbaBarnesHuttModel
from models.cpu_numba_barnes_hutt_fp32_model import CPUNumbaBarnesHuttFP32Model
from models.cpu_numba_fmm_model import CPUNumbaFMMModel
from models.cpu_numba_fmm_fp32_model import CPUNumbaFMMFP32Model
from models.cpu_mpi_even_full_model import CPUMPIEvenFullModel
from models.cpu_mpi_even_symmetric_model import CPUMPIEvenSymmetricModel
from models.cpu_mpi_even_symmetric_fp32_model import CPUMPIEvenSymmetricFP32Model
from models.cpu_mpi_hilbert_full_model import CPUMPIHilbertFullModel
from models.cpu_mpi_hilbert_symmetric_model import CPUMPIHilbertSymmetricModel
from models.cpu_mpi_numba_symmetric_model import CPUMPINumbaSymmetricModel
from models.gpu_pytorch_naive_model import GPUPyTorchNaiveModel
from models.gpu_pytorch_upper_triangle_model import GPUPyTorchUpperTriangleModel
from models.gpu_numba_model import GPUNumbaModel


class ModelFactory:
    CURRENT_CLASSES: tuple[type[GenericModel], ...] = (
        CPUMPIEvenSymmetricFP32Model,
        CPUNumbaBarnesHuttFP32Model,
        CPUNumbaFMMFP32Model,
        CPUNumbaUpperTriangleModel,
        GPUNumbaModel,
    )

    PROCESSOR_MAP: dict[str, type[GenericModel]] = {
        "cpu-serial": CPUSerialModel,
        "cpu-serial-barnes-hutt": CPUSerialBarnesHuttModel,
        "cpu-serial-barnes-hutt-fp32": CPUSerialBarnesHuttFP32Model,
        "cpu-serial-fmm": CPUSerialFMMModel,
        "cpu-serial-fmm-fp32": CPUSerialFMMFP32Model,
        "cpu-numba-upper-triangle": CPUNumbaUpperTriangleModel,
        "cpu-numba-barnes-hutt": CPUNumbaBarnesHuttModel,
        "cpu-numba-barnes-hutt-fp32": CPUNumbaBarnesHuttFP32Model,
        "cpu-numba-fmm": CPUNumbaFMMModel,
        "cpu-numba-fmm-fp32": CPUNumbaFMMFP32Model,
        "cpu-mpi-even-full": CPUMPIEvenFullModel,
        "cpu-mpi-even-symmetric": CPUMPIEvenSymmetricModel,
        "cpu-mpi-even-symmetric-fp32": CPUMPIEvenSymmetricFP32Model,
        "cpu-mpi-hilbert-full": CPUMPIHilbertFullModel,
        "cpu-mpi-hilbert-symmetric": CPUMPIHilbertSymmetricModel,
        "cpu-mpi-numba-symmetric": CPUMPINumbaSymmetricModel,
        "gpu-pytorch-naive": GPUPyTorchNaiveModel,
        "gpu-pytorch-upper-triangle": GPUPyTorchUpperTriangleModel,
        "gpu-numba": GPUNumbaModel,
    }

    @classmethod
    def available_processors(cls) -> list[str]:
        """Return all registered processor identifiers."""
        return list(cls.PROCESSOR_MAP.keys())

    @classmethod
    def get_model_class(cls, processor: str) -> type[GenericModel]:
        """Return the model class for the given processor name."""
        subclass = cls.PROCESSOR_MAP.get(processor)
        if subclass is None:
            raise ValueError(f"Unknown processor: {processor}")
        return subclass

    @classmethod
    def from_args(cls, args) -> "GenericModel":
        """
        Construct the right subclass from the parsed CLI ``args`` namespace.

        Dispatches on ``args.processor``.
        """
        # ── Initial conditions ───────────────────────────────────────────
        side_len = getattr(args, "side_len", None)
        if args.initial_condition is not None:
            positions = GenericModel.load_initial_conditions(args.initial_condition)
        elif side_len is not None:
            positions = GenericModel.generate_random_positions(args.n_bodies, side_len=side_len)
        else:
            positions = GenericModel.generate_random_positions(args.n_bodies)

        # ── Common kwargs ────────────────────────────────────────────────
        kwargs = dict(
            positions=positions,
            dt=args.dt,
            n_timesteps=args.n_timesteps,
            n_cores=getattr(args, "n_cores", None),
        )
        if getattr(args, "mG", None) is not None:
            kwargs["mG"] = args.mG
        if getattr(args, "r0", None) is not None:
            kwargs["r0"] = args.r0
        if side_len is not None:
            kwargs["side_len"] = side_len
        if args.processor in (
            "cpu-serial-barnes-hutt",
            "cpu-serial-barnes-hutt-fp32",
            "cpu-serial-fmm",
            "cpu-serial-fmm-fp32",
            "cpu-numba-barnes-hutt",
            "cpu-numba-barnes-hutt-fp32",
            "cpu-numba-fmm",
            "cpu-numba-fmm-fp32",
        ) and getattr(args, "theta", None) is not None:
            kwargs["theta"] = args.theta
        if args.processor in (
            "cpu-serial-fmm",
            "cpu-serial-fmm-fp32",
            "cpu-numba-fmm",
            "cpu-numba-fmm-fp32",
        ) and getattr(args, "fmm_order", None) is not None:
            kwargs["order"] = args.fmm_order
        if args.processor in ("cpu-mpi-hilbert-full", "cpu-mpi-hilbert-symmetric"):
            if getattr(args, "hilbert_order", None) is not None:
                kwargs["hilbert_order"] = args.hilbert_order
            if getattr(args, "hilbert_rebalance_every", None) is not None:
                kwargs["hilbert_rebalance_every"] = args.hilbert_rebalance_every
        if args.processor == "gpu-numba":
            if getattr(args, "n_tile_width", None) is not None:
                kwargs["n_tile_width"] = args.n_tile_width
            if getattr(args, "n_block_height", None) is not None:
                kwargs["n_block_height"] = args.n_block_height

        # ── Dispatch to subclass ─────────────────────────────────────────
        subclass = cls.get_model_class(args.processor)
        if subclass not in cls.CURRENT_CLASSES:
            warnings.warn(
                f"{subclass.__name__} is deprecated and may be removed in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )
        return subclass(**kwargs)