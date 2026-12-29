"""MimicDuo-Metal Two-Horizon Training Package."""

from mimicduo_metal.train.config import (
    MimicDuoConfig,
    build_argparser,
    config_from_args,
    parse_int_tuple,
    resolve_tier1_tables_path,
)
from mimicduo_metal.train.runner import (
    MetalExamEngineAdapter,
    MimicDuoTrainer,
    TimingRecorder,
)

__all__ = [
    "MetalExamEngineAdapter",
    "MimicDuoConfig",
    "MimicDuoTrainer",
    "TimingRecorder",
    "build_argparser",
    "config_from_args",
    "parse_int_tuple",
    "resolve_tier1_tables_path",
]
