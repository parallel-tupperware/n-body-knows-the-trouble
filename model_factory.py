from models.generic_model import GenericModel
from models.cpu_serial_model import CPUSerialModel
from models.cpu_serial_barnes_hutt_model import CPUSerialBarnesHuttModel
from models.cpu_serial_fmm_model import CPUSerialFMMModel
from models.cpu_parallel_model import CPUParallelModel
from models.gpu_model import GPUModel


class ModelFactory:
    PROCESSOR_MAP: dict[str, type[GenericModel]] = {
        "cpu-serial": CPUSerialModel,
        "cpu-serial-barnes-hutt": CPUSerialBarnesHuttModel,
        "cpu-serial-fmm": CPUSerialFMMModel,
        "cpu-parallel": CPUParallelModel,
        "gpu": GPUModel,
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
        if args.initial_condition is not None:
            positions = GenericModel.load_initial_conditions(args.initial_condition)
        else:
            positions = GenericModel.generate_random_positions(args.n_bodies)

        # ── Common kwargs ────────────────────────────────────────────────
        kwargs = dict(
            positions=positions,
            dt=args.dt,
            n_timesteps=args.n_timesteps,
            n_cores=getattr(args, "n_cores", None),
        )
        if args.processor in ("cpu-serial-barnes-hutt", "cpu-serial-fmm") and getattr(args, "theta", None) is not None:
            kwargs["theta"] = args.theta
        if args.processor == "cpu-serial-fmm" and getattr(args, "fmm_order", None) is not None:
            kwargs["order"] = args.fmm_order

        # ── Dispatch to subclass ─────────────────────────────────────────
        subclass = cls.get_model_class(args.processor)
        return subclass(**kwargs)