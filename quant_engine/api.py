"""Frozen public interface of the temporal/PIT/fallback/IO core (see README.md)."""
from .access.dataset import BaseDataset, load_dataset
from .access.interactive import open_context
from .alignment import gather, gather_map, sorted_unique_ids
from .catalog import Catalog, DatasetRegistry, select_version
from .planner import Dag, Planner, resolve_day, resolve_training_day, resolve_window
from .projection import ProjectedPanel, project_panel
from .records import (AlignedBlock, AlphaSpec, BarraRegionSpec, DayPlan, Operator, OperatorResult, PartitionRef,
                      Reason, Receipt, Refusal, RegionSpec, SourceNeed, SourceSpec, Status, TrainingNeed)
from .runtime import Engine, load_aligned_day, output_frame, run_operator, run_use_day, validate_and_commit
from .storage import OutputStore, frames_identical, read_partition, region_store_root
from .temporal import Calendar, parse_time
from .utils.config import load_region, load_regions

__all__ = [
    "AlignedBlock", "AlphaSpec", "Calendar", "Catalog", "Dag", "DatasetRegistry", "DayPlan", "Engine", "Operator",
    "OperatorResult", "OutputStore", "PartitionRef", "Planner", "ProjectedPanel", "Reason", "Receipt", "Refusal", "SourceNeed",
    "SourceSpec", "Status", "TrainingNeed", "frames_identical", "gather", "gather_map", "load_aligned_day",
    "open_context", "output_frame", "parse_time", "project_panel", "read_partition", "resolve_day", "resolve_training_day", "resolve_window",
    "run_operator", "run_use_day", "select_version", "sorted_unique_ids", "validate_and_commit",
    "BarraRegionSpec", "BaseDataset", "RegionSpec", "load_dataset", "load_region", "load_regions", "region_store_root",
]
