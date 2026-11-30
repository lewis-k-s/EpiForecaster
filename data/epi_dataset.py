import logging
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from einops import rearrange, repeat
import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset
from torch_geometric.data import Data

from constants import (
    EDAR_BIOMARKER_PREFIX,
    EDAR_BIOMARKER_VARIANTS,
)
from data import dtypes as dtype_utils
from data.context_assembly import pack_mask_bits, target_positions_in_context
from data.epi_batch import _replace_non_finite
from models.configs import EpiForecasterConfig
from utils.logging import suppress_zarr_warnings

suppress_zarr_warnings()

from .biomarker_preprocessor import BiomarkerPreprocessor  # noqa: E402
from .clinical_series_preprocessor import (  # noqa: E402
    ClinicalSeriesPreprocessor,
    ClinicalSeriesPreprocessorConfig,
)
from .mobility_preprocessor import (  # noqa: E402
    MobilityPreprocessor,
    MobilityPreprocessorConfig,
)
from .preprocess.config import REGION_COORD, TEMPORAL_COORD  # noqa: E402
from .preprocess.zarr_layout import open_zarr_store  # noqa: E402
from .region_embedding_store import RegionEmbeddingStore  # noqa: E402

if TYPE_CHECKING:
    from data.block_pipeline import RunBlockPipeline

logger = logging.getLogger(__name__)


def open_processed_dataset(path: Path | str, **kwargs: Any) -> xr.Dataset:
    """Open a processed dataset (packed ``*.zarr.zip`` or Zarr directory)."""
    return open_zarr_store(path, **kwargs)


_DEFAULT_REGION_NAME_SOURCE = Path("data/files/geo/fl_municipios_catalonia.geojson")
_SPATIAL_KNN_CRS = "EPSG:25831"
_STATIC_GRAPH_ADJACENCY_SOURCES = {"spatial_knn", "spatial_queen"}

StaticCovariates = dict[str, torch.Tensor]

# Full-dataset series that do not depend on the split's nodes or time range.
# Train builds them once; val and test datasets reuse them.
SHARED_SERIES_ATTRS = (
    "biomarker_data_start",
    "precomputed_hosp_hist",
    "precomputed_deaths_hist",
    "precomputed_cases_hist",
    "precomputed_hosp",
    "precomputed_hosp_mask",
    "precomputed_ww",
    "precomputed_ww_mask",
    "precomputed_cases_target",
    "precomputed_cases_mask",
    "precomputed_deaths",
    "precomputed_deaths_mask",
    "precomputed_S_target",
    "precomputed_I_target",
    "precomputed_H_target",
    "precomputed_R_target",
    "precomputed_D_target",
    "precomputed_death_flow_target",
    "precomputed_biomarkers",
    "precomputed_vaccination_hist",
    "temporal_covariates",
)

# Heavy per-run state: dense mobility and everything derived from it (k-hop
# closure, graph weights, context tables, static adjacency, device caches).
# Only the main process reads it (``inject_gpu_mobility``,
# ``data.context_assembly``, batch placement); DataLoader workers read the light
# series and index maps in ``__getitem__`` and never see it. Lazy curriculum
# datasets build it per block (``build_heavy_state``) and drop it afterwards
# (``release_heavy_state``); ``__getstate__`` never ships it to workers.
HEAVY_STATE_ATTRS = (
    "preloaded_mobility",
    "mobility_mask",
    "graph_mobility_weights",
    "static_graph_adjacency",
    "spatial_knn_adjacency",
    "_target_k_hop_reach",
    "_target_khop_mask",
    "_graph_node_ids",
    "_graph_region_indices",
    "_global_to_local_static",
    "target_local_positions",
    "context_target_slot_by_position",
    "context_feature_clinical",
    "context_feature_bio",
    "context_feature_ww",
    "context_bio_start",
    "context_neigh_table",
    "context_khop_table",
)
# Dict caches rebuilt from heavy state; emptied together with it.
_HEAVY_CACHE_ATTRS = ("_adjacency_cache", "_global_to_local_cache", "_full_graph_cache")
# Per-device copies created by ``utils.training_utils`` / ``data.context_assembly``.
_DEVICE_CACHE_ATTRS = ("_gpu_mobility_cache", "_context_device_cache")


@dataclass
class SharedSparseTopology:
    """Shared full-network sparse topology for all timesteps."""

    edge_index_by_time: list[torch.Tensor]
    edge_weight_by_time: list[torch.Tensor]
    num_nodes: int
    num_timesteps: int


@dataclass(frozen=True)
class WindowCoordinates:
    """The labels that place the windows of an ``EpiDataset`` in time and space.

    ``dates`` holds the date of every time index. ``region_ids`` and
    ``region_labels`` hold the ID and the display name of every region index.
    ``run_id`` identifies the scenario. Do not change the lists.
    """

    dates: list[Any]
    region_ids: list[str]
    region_labels: list[str]
    region_name_source: Path | None
    run_id: int | str | None


class EpiDatasetItem(TypedDict):
    node_label: str
    region_id: str
    target_node: int
    window_start: int
    bio_node: torch.Tensor
    # Clinical series inputs (3-channel: value, mask, age)
    hosp_hist: torch.Tensor  # [L, 3] Hospitalization history
    deaths_hist: torch.Tensor  # [L, 3] Deaths history
    cases_hist: torch.Tensor  # [L, 3] Reported cases history
    # Dense mobility features and the local graph placement (target position,
    # context node ids) are attached in the main process from the run's heavy
    # state (see ``utils.training_utils.inject_context_placement``).
    population: torch.Tensor
    run_id: int | str | None
    target_region_index: int | None
    # Temporal covariates (calendar/policy features)
    temporal_covariates: torch.Tensor  # [L, covariate_dim] or [L, 0] if unavailable
    # Vaccination rate (3-channel: value, mask, age)
    vaccination_hist: torch.Tensor  # [L, 3]
    # Joint inference targets (log1p per-100k space)
    ww_hist: torch.Tensor  # [L] Wastewater history in log1p target space
    ww_hist_mask: torch.Tensor  # [L] 1.0 if wastewater history is observed
    hosp_target: torch.Tensor  # [H] Hospitalization targets in log1p(per-100k)
    ww_target: torch.Tensor  # [H] Wastewater targets in log1p(per-100k)
    cases_target: torch.Tensor  # [H] Reported cases targets in log1p(per-100k)
    deaths_target: torch.Tensor  # [H] Deaths targets in log1p(per-100k)
    hosp_target_mask: torch.Tensor  # [H] 1.0 if hospitalization target is observed
    ww_target_mask: torch.Tensor  # [H] 1.0 if wastewater target is observed
    cases_target_mask: torch.Tensor  # [H] 1.0 if cases target is observed
    deaths_target_mask: torch.Tensor  # [H] 1.0 if deaths target is observed
    S_target: torch.Tensor | None  # [H+1] latent susceptible fraction target
    I_target: torch.Tensor | None  # [H+1] latent infected fraction target
    H_target: torch.Tensor | None  # [H+1] latent hospitalized fraction target
    R_target: torch.Tensor | None  # [H+1] latent recovered fraction target
    D_target: torch.Tensor | None  # [H+1] latent deceased fraction target
    death_flow_target: torch.Tensor | None  # [H] destination-dated death flow


class EpiDataset(Dataset):
    """
    Dataset loader for preprocessed epidemiological datasets.

    This class loads preprocessed epidemiological data stored in Zarr format
    and converts it to GraphEgoDataset for ego-graph processing.
    Args:
        zarr_path: Path to the Zarr dataset
        config: EpiForecasterTrainerConfig configuration
        defer_heavy_state: Build only the light state (series, masks, index maps)
            in ``__init__``; the main-process heavy state (dense mobility
            reduction, k-hop closure, context tables) is then built and dropped
            on demand by ``build_heavy_state`` / ``release_heavy_state`` (the
            curriculum's per-block pipeline). See ``HEAVY_STATE_ATTRS``.
    """

    def __init__(
        self,
        config: EpiForecasterConfig,
        target_nodes: list[int],
        context_nodes: list[int],
        biomarker_preprocessor: BiomarkerPreprocessor | None = None,
        mobility_preprocessor: MobilityPreprocessor | None = None,
        preloaded_mobility: torch.Tensor | None = None,
        mobility_mask: torch.Tensor | None = None,
        shared_sparse_topology: SharedSparseTopology | None = None,
        time_range: tuple[int, int] | None = None,
        run_id: str | None = None,
        region_embedding_store: RegionEmbeddingStore | None = None,
        shared_series: dict[str, torch.Tensor | None] | None = None,
        defer_heavy_state: bool = False,
    ):
        self.aligned_data_path = Path(config.data.dataset_path).resolve()
        self.config = config
        self.time_range = time_range

        # Determine effective run_id (argument overrides config)
        effective_run_id = run_id if run_id is not None else config.data.run_id

        if not effective_run_id:
            raise ValueError(
                "run_id must be provided either as argument or in config.data.run_id. "
                "This is required to prevent loading all runs into memory."
            )

        # Store run_id for curriculum sampler to identify real vs synthetic datasets
        self.run_id = effective_run_id
        self._region_embedding_store = region_embedding_store
        self._region_embedding_index_by_id: dict[str, int] | None = None
        self._graph_node_ids: torch.Tensor | None = None
        self._graph_region_indices: torch.Tensor | None = None

        # Load dataset with run_id filtering for memory efficiency
        # This ensures only the required run is loaded, not all runs
        self._dataset = self.load_canonical_dataset(
            self.aligned_data_path,
            run_id=effective_run_id,
            run_id_chunk_size=config.data.run_id_chunk_size,
        )

        self.num_nodes = self._dataset[REGION_COORD].size

        self.biomarker_variants = self._get_biomarker_variants()

        # Setup clinical series preprocessors for 3-channel [value, mask, age] format
        # Data is already log1p(per-100k) transformed from preprocessing pipeline
        clinical_config = ClinicalSeriesPreprocessorConfig(
            age_max=14,
        )

        if shared_series is not None:
            if set(shared_series) != set(SHARED_SERIES_ATTRS):
                raise ValueError("shared_series must contain every SHARED_SERIES_ATTRS")
            # Shared biomarkers were scaled by the source dataset's fitted scaler.
            if biomarker_preprocessor is None:
                raise ValueError(
                    "shared_series requires the fitted biomarker_preprocessor"
                )
            for name, value in shared_series.items():
                setattr(self, name, value)
        else:
            # Load biomarker data start offset if available
            if "biomarker_data_start" in self._dataset:
                self.biomarker_data_start = torch.from_numpy(
                    self._dataset["biomarker_data_start"].values
                ).to(torch.long)
            else:
                # Fallback: all regions have data starting at index 0
                self.biomarker_data_start = torch.zeros(
                    self.num_nodes, dtype=torch.long
                )

            # Precompute hospitalizations (3-channel)
            hosp_preprocessor = ClinicalSeriesPreprocessor(
                config=clinical_config,
                var_name="hospitalizations",
            )
            self.precomputed_hosp_hist = hosp_preprocessor.preprocess_dataset(
                self._dataset,
                population=self._dataset.get("population"),
            )
            self.precomputed_hosp_hist[..., 0] = _replace_non_finite(
                self.precomputed_hosp_hist[..., 0]
            )

            # Precompute deaths (3-channel)
            deaths_preprocessor = ClinicalSeriesPreprocessor(
                config=clinical_config,
                var_name="deaths",
            )
            self.precomputed_deaths_hist = deaths_preprocessor.preprocess_dataset(
                self._dataset,
                population=self._dataset.get("population"),
            )
            self.precomputed_deaths_hist[..., 0] = _replace_non_finite(
                self.precomputed_deaths_hist[..., 0]
            )

            # Precompute reported cases (3-channel)
            cases_preprocessor = ClinicalSeriesPreprocessor(
                config=clinical_config,
                var_name="cases",
            )
            self.precomputed_cases_hist = cases_preprocessor.preprocess_dataset(
                self._dataset,
                population=self._dataset.get("population"),
            )
            self.precomputed_cases_hist[..., 0] = _replace_non_finite(
                self.precomputed_cases_hist[..., 0]
            )

            # Precompute joint inference targets + masks (1D for loss computation).
            # Clinical targets use log1p(per-100k), while wastewater targets stay in
            # measurement space (log1p on raw concentration/proxy values).
            self.precomputed_hosp, self.precomputed_hosp_mask = (
                self._precompute_joint_target("hospitalizations", per_100k=True)
            )
            self.precomputed_ww, self.precomputed_ww_mask = (
                self._precompute_wastewater_target()
            )
            # Reported cases and deaths (optional, default to all-missing if not in dataset)
            self.precomputed_cases_target, self.precomputed_cases_mask = (
                self._precompute_joint_target("cases", per_100k=True)
            )
            self.precomputed_deaths, self.precomputed_deaths_mask = (
                self._precompute_joint_target("deaths", per_100k=True)
            )
            self.precomputed_S_target = self._precompute_latent_target("latent_S_true")
            self.precomputed_I_target = self._precompute_latent_target("latent_I_true")
            self.precomputed_H_target = self._precompute_latent_target("latent_H_true")
            self.precomputed_R_target = self._precompute_latent_target("latent_R_true")
            self.precomputed_D_target = self._precompute_latent_target("latent_D_true")
            self.precomputed_death_flow_target = self._precompute_latent_target(
                "latent_death_flow_true"
            )

        # Setup mobility preprocessor
        if mobility_preprocessor is None:
            mp_config = MobilityPreprocessorConfig(
                min_flow_raw=config.data.mobility_min_flow_raw,
                weight_clip_max=config.data.mobility_weight_clip_max,
            )
            self.mobility_preprocessor = MobilityPreprocessor(mp_config)
        else:
            self.mobility_preprocessor = mobility_preprocessor

        if (preloaded_mobility is None) != (mobility_mask is None):
            raise ValueError(
                "preloaded_mobility and mobility_mask must both be provided "
                "together, or both be None."
            )
        if defer_heavy_state and preloaded_mobility is not None:
            raise ValueError(
                "defer_heavy_state builds each run's own dense mobility; it cannot "
                "reuse shared preloaded_mobility."
            )

        # Lagged Mobility Features
        self.mobility_lags = config.data.mobility_lags
        self.use_imported_risk = config.data.use_imported_risk
        self.lagged_risk: torch.Tensor | None = None

        # Heavy state (see HEAVY_STATE_ATTRS). Eager datasets build it at the end
        # of ``__init__``; lazy datasets only on ``build_heavy_state``.
        self.lazy_heavy_state = defer_heavy_state
        self._heavy_ready = False
        self.heavy_build_timings: dict[str, float] = {}
        # Set by the curriculum builder on lazy datasets; builds/drops heavy state.
        self.block_pipeline: "RunBlockPipeline | None" = None
        # Initialization-time graph statistics; kept when heavy state is dropped.
        self.mobility_diagnostics: dict[str, Any] | None = None
        for name in HEAVY_STATE_ATTRS:
            setattr(self, name, None)
        self.shared_sparse_topology: SharedSparseTopology | None = (
            shared_sparse_topology
        )
        # Caches for full graphs / adjacency / global-to-local keyed by time step
        # (CPU tensors only).
        self._full_graph_cache: dict[int, Data] = {}
        self._adjacency_cache: dict[int, torch.Tensor] = {}
        self._global_to_local_cache: dict[int, torch.Tensor] = {}

        # Setup biomarker preprocessor
        if biomarker_preprocessor is None:
            self.biomarker_preprocessor = BiomarkerPreprocessor()

            # Log biomarker availability in train split
            # Regions with biomarker data have biomarker_data_start >= 0
            train_nodes_with_bio = [
                n for n in target_nodes if self.biomarker_data_start[n] >= 0
            ]
            logger.info(
                f"Train split: {len(train_nodes_with_bio)}/{len(target_nodes)} "
                f"nodes have biomarker data"
            )

            if len(train_nodes_with_bio) == 0:
                if self.config.model.type.biomarkers:
                    raise ValueError(
                        "Biomarkers enabled in config but no train nodes have biomarker data. "
                        "Disable biomarkers or use a different train split."
                    )
                logger.warning(
                    "No train nodes have biomarker data, using zero encoding"
                )

            if self.biomarker_variants:
                # Convert indices to region IDs for fit_scaler
                all_region_ids = self._dataset[REGION_COORD].values
                train_region_ids = [all_region_ids[n] for n in train_nodes_with_bio]

                # Fit only the training regions and training dates. Window
                # filtering alone does not prevent later values entering the scaler.
                scaler_dataset = self._dataset
                if self.time_range is not None:
                    start_idx, end_idx = self.time_range
                    scaler_dataset = scaler_dataset.isel(
                        {TEMPORAL_COORD: slice(start_idx, end_idx)}
                    )
                self.biomarker_preprocessor.fit_scaler(scaler_dataset, train_region_ids)
        else:
            self.biomarker_preprocessor = biomarker_preprocessor

        if shared_series is None:
            # Precompute biomarkers for the entire dataset
            # This returns a (TotalTime, NumNodes, 4 * variants) tensor: per variant
            # the channels are [value, mask, censor, age], concatenated on the last axis.
            if self.biomarker_variants:
                self.precomputed_biomarkers = torch.from_numpy(
                    self.biomarker_preprocessor.preprocess_dataset(self._dataset)
                ).to(dtype_utils.STORAGE_DTYPES["continuous"])
                self.precomputed_biomarkers[..., 0::4] = _replace_non_finite(
                    self.precomputed_biomarkers[..., 0::4]
                )
            else:
                T_total = len(self._dataset[TEMPORAL_COORD])
                # 4 channels per variant: value, mask, censor, age
                channel_count = max(1, len(self.biomarker_variants)) * 4
                # channels: value=0, mask=0, censor=0, age=1
                dummy = torch.zeros(
                    (T_total, self.num_nodes, channel_count),
                    dtype=dtype_utils.STORAGE_DTYPES["continuous"],
                )
                # For 4-channel layout [value, mask, censor, age], age is at indices 3, 7, 11, ...
                for idx in range(3, channel_count, 4):
                    dummy[:, :, idx] = 1.0
                self.precomputed_biomarkers = dummy

            # Precompute vaccination rate (3-channel) if enabled and available
            if (
                self.config.model.include_vaccination
                and "vaccination_rate" in self._dataset.data_vars
            ):
                vaccination_preprocessor = ClinicalSeriesPreprocessor(
                    config=clinical_config,
                    var_name="vaccination_rate",
                )
                self.precomputed_vaccination_hist = (
                    vaccination_preprocessor.preprocess_dataset(self._dataset)
                )
                self.precomputed_vaccination_hist[..., 0] = _replace_non_finite(
                    self.precomputed_vaccination_hist[..., 0]
                )
                logger.info(
                    f"Loaded vaccination history: shape={self.precomputed_vaccination_hist.shape}"
                )
            else:
                self.precomputed_vaccination_hist = None

            # Load temporal covariates if available in dataset
            if "temporal_covariates" in self._dataset:
                self.temporal_covariates = torch.from_numpy(
                    self._dataset["temporal_covariates"].values
                ).to(dtype_utils.STORAGE_DTYPES["continuous"])
                self.temporal_covariates = _replace_non_finite(self.temporal_covariates)
                logger.info(
                    f"Loaded temporal covariates: shape={self.temporal_covariates.shape}"
                )
            else:
                T_total = len(self._dataset[TEMPORAL_COORD])
                self.temporal_covariates = torch.zeros(
                    (T_total, 0), dtype=dtype_utils.STORAGE_DTYPES["continuous"]
                )
                logger.warn("No temporal covariates found in dataset")
        self.temporal_covariates_dim = self.temporal_covariates.shape[1]

        self.region_embeddings = (
            region_embedding_store.embeddings
            if region_embedding_store is not None
            else None
        )

        self.target_nodes = target_nodes
        self.context_mask = torch.zeros(
            self.num_nodes, dtype=dtype_utils.STORAGE_DTYPES["mask"]
        )
        self.context_mask[target_nodes] = True
        self.context_mask[context_nodes] = True
        self._target_khop_mask: torch.Tensor | None = None

        # Set dimensions
        self.time_dim_size = (
            config.model.input_window_length + config.model.forecast_horizon
        )
        self.window_stride = int(config.data.window_stride)
        self.min_history_observed_map = config.data.resolve_min_history_observed_map(
            config.model.input_window_length
        )
        self.min_horizon_observed_map = config.data.resolve_min_horizon_observed_map(
            config.model.forecast_horizon
        )
        self.window_starts = self._compute_window_starts()
        self._valid_window_starts_by_node = self._compute_valid_window_starts()
        self.window_starts = self._collect_valid_window_starts()
        self._index_map, self._index_lookup = self._build_index_map()

        self.node_static_covariates = self.static_covariates()
        self.scale_epsilon = 1e-6

        # Validate config dims match dataset expectations
        # Clinical series: 3 channels (value, mask, age) per series, 3 series total
        expected_clinical_dim = 9  # hosp(3) + deaths(3) + cases(3)
        if self.use_imported_risk:
            lag_dim = len(self.mobility_lags) if hasattr(self, "mobility_lags") else 0
            expected_clinical_dim += lag_dim
        expected_bio_dim = self.biomarkers_output_dim

        if self.config.model.cases_dim != expected_clinical_dim:
            raise ValueError(
                f"model.cases_dim={self.config.model.cases_dim} does not match "
                f"the dataset clinical feature width {expected_clinical_dim} "
                "(3 series x 3 channels, plus one column per mobility lag when "
                "data.use_imported_risk is true). Set model.params.cases_dim "
                f"to {expected_clinical_dim}."
            )
        if self.config.model.biomarkers_dim != expected_bio_dim:
            logger.info(
                "Updating biomarkers_dim from %d to %d based on dataset",
                self.config.model.biomarkers_dim,
                expected_bio_dim,
            )
            self.config.model.biomarkers_dim = expected_bio_dim

        # Extract metadata for workers to avoid zarr access in forked processes
        # This prevents hangs when workers try to reopen zarr files
        self._region_ids = [
            str(region_id) for region_id in self._dataset[REGION_COORD].values
        ]
        self._region_name_source = self._resolve_region_name_source()
        self._region_name_by_id = self._load_region_name_map(self._region_name_source)
        self._region_labels = [
            self._region_name_by_id.get(region_id, region_id)
            for region_id in self._region_ids
        ]
        self._temporal_coords = list(self._dataset[TEMPORAL_COORD].values)
        if self._region_embedding_store is not None:
            self._region_embedding_index_by_id = (
                self._region_embedding_store.region_id_to_index
            )
        # Extract sparsity level once during initialization (before dataset is closed)
        # Dataset is already filtered to a single run, so synthetic_sparsity_level is a scalar
        # Use .values to handle dask arrays (chunked loading)
        if "synthetic_sparsity_level" in self._dataset:
            self.sparsity_level = float(
                self._dataset["synthetic_sparsity_level"].values.item()
            )
        else:
            self.sparsity_level = None

        # Get run_id once and store as scalar
        try:
            run_id_val = self._dataset.mobility.run_id.item()
            try:
                self._run_id_value = int(run_id_val) if run_id_val is not None else None
            except (ValueError, TypeError):
                self._run_id_value = (
                    str(run_id_val).strip() if run_id_val is not None else None
                )
        except Exception:
            self._run_id_value = self.run_id  # Fallback to config value

        if defer_heavy_state:
            if self.mobility_lags and self.use_imported_risk:
                # Imported risk is a per-sample input workers read, so it is
                # light state; computing it needs the dense mobility once, which
                # is read transiently here and again by build_heavy_state.
                dense_weights, _ = self._load_dense_mobility(self._dataset)
                self.lagged_risk = self._compute_lagged_risk(dense_weights)
                del dense_weights
        else:
            self._build_heavy_state(self._dataset, preloaded_mobility, mobility_mask)

        # Close dataset and clear reference to avoid pickling issues
        self._dataset.close()
        self._dataset = None

    def _load_dense_mobility(self, ds: xr.Dataset) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the run's dense mobility: masked float16 weights and the edge mask."""
        mobility_da = ds.mobility
        # Ensure proper dimension ordering: Time, Origin, Destination
        mobility_da = self.mobility_preprocessor._ensure_time_first(mobility_da)

        # Select edges in raw-flow units while values are still in canonical
        # stored log1p space. The same mask controls all dynamic consumers.
        stored_log_flow = mobility_da.values
        mobility_mask_np = self.mobility_preprocessor.build_edge_mask(stored_log_flow)
        if "mobility_time_mask" in ds:
            time_mask_np = ds["mobility_time_mask"].values.astype(bool)
            while time_mask_np.ndim < mobility_mask_np.ndim:
                time_mask_np = np.expand_dims(time_mask_np, axis=-1)
            mobility_mask_np &= time_mask_np

        mobility_np = self.mobility_preprocessor.transform_edge_weights(
            stored_log_flow,
            mobility_mask_np,
        )

        # Convert to torch tensor (float16 for memory efficiency)
        weights = torch.from_numpy(mobility_np).to(
            dtype_utils.STORAGE_DTYPES["continuous"]
        )
        weights = _replace_non_finite(weights)
        return weights, torch.from_numpy(mobility_mask_np).to(torch.bool)

    def _compute_lagged_risk(self, mobility_weights: torch.Tensor) -> torch.Tensor:
        """Imported-risk lag features from the cases history and dense mobility."""
        logger.info(f"Pre-computing imported risk for lags: {self.mobility_lags}")
        # Use cases history value channel (index 0) for imported risk
        cases_val = self.precomputed_cases_hist[..., 0]
        if isinstance(cases_val, torch.Tensor):
            cases_val = cases_val.numpy()

        # Compute risk using dense mobility (supports time-varying)
        risk_np = self.mobility_preprocessor.compute_imported_risk(
            cases_val, mobility_weights.numpy(), self.mobility_lags
        )
        lagged_risk = torch.from_numpy(risk_np).to(
            dtype_utils.STORAGE_DTYPES["continuous"]
        )
        return _replace_non_finite(lagged_risk)

    def _build_mobility_state(
        self,
        ds: xr.Dataset,
        shared_mobility: torch.Tensor | None,
        shared_mask: torch.Tensor | None,
        *,
        compute_diagnostics: bool,
    ) -> dict[str, float]:
        """Everything that needs the dense mobility: weights, k-hop, mask tables.

        ``ds`` is the run's open canonical dataset. Reads only config, node
        sets, region ids and the mobility preprocessor, so it also runs on the
        reduced view a builder process uses (``_HeavyBuildView``). Returns the
        wall time of each phase. A lazy dataset ends with only the compact graph
        weights, the context node set and the bit-packed tables.
        """
        timings: dict[str, float] = {}
        tick = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal tick
            now = time.perf_counter()
            timings[name] = now - tick
            tick = now

        if shared_mobility is not None and shared_mask is not None:
            # Reuse shared tensors from another dataset (e.g., train -> val/test)
            self.preloaded_mobility = shared_mobility
            self.mobility_mask = shared_mask
            if torch.any(self.preloaded_mobility.masked_fill(self.mobility_mask, 0)):
                raise ValueError(
                    "Shared mobility weights must be zero outside mobility_mask"
                )
            if not torch.isfinite(self.preloaded_mobility).all() or torch.any(
                self.preloaded_mobility < 0
            ):
                raise ValueError(
                    "Shared mobility weights must be finite and nonnegative"
                )
            logger.info(
                f"Reusing shared mobility tensor: {self.preloaded_mobility.shape}, "
                f"{self.preloaded_mobility.element_size() * self.preloaded_mobility.numel() / 1e6:.2f} MB"
            )
        else:
            self.preloaded_mobility, self.mobility_mask = self._load_dense_mobility(ds)
            logger.info(
                f"Mobility preloaded: {self.preloaded_mobility.shape}, "
                f"{self.preloaded_mobility.element_size() * self.preloaded_mobility.numel() / 1e6:.2f} MB"
            )
        lap("dense_mobility_s")

        if not self.lazy_heavy_state and self.mobility_lags and self.use_imported_risk:
            self.lagged_risk = self._compute_lagged_risk(self.preloaded_mobility)
            lap("imported_risk_s")

        adjacency_source = self.config.model.graph_adjacency_source
        if adjacency_source in _STATIC_GRAPH_ADJACENCY_SOURCES:
            self.static_graph_adjacency = self._build_static_graph_adjacency(
                adjacency_source
            )
            if adjacency_source == "spatial_knn":
                self.spatial_knn_adjacency = self.static_graph_adjacency
            lap("static_adjacency_s")
        if compute_diagnostics:
            self.mobility_diagnostics = self._build_mobility_diagnostics()
            lap("diagnostics_s")

        # Precompute k-hop masks for all timesteps to avoid CPU bottleneck in
        # sampling: moves expensive matrix operations from per-sample to build time.
        self._target_k_hop_reach = self._precompute_target_k_hop_reach()
        self._target_khop_mask = self._compute_target_khop_mask()
        lap("k_hop_s")
        logger.info(
            f"Target k-hop mask: {self._target_khop_mask.sum().item()}/{self.num_nodes} nodes "
            f"(depth={self.config.model.gnn_depth}, targets={len(self.target_nodes)})"
        )
        self._graph_node_ids = torch.where(self._target_khop_mask)[0]

        self._build_context_positions()
        self._build_context_mobility_tables()
        lap("mobility_tables_s")

        if self.lazy_heavy_state:
            # Keep only the compact graph weights; the dense tensors and the
            # k-hop reachability are not needed once the tables exist.
            self.release_dense_mobility()
            lap("compaction_s")
        return timings

    def _finish_context_state(self) -> None:
        """Region indices and series-side context tables for ``_graph_node_ids``."""
        if self._region_embedding_index_by_id is not None:
            self._graph_region_indices = torch.tensor(
                [
                    self._region_embedding_index_by_id[self._region_ids[node_idx]]
                    for node_idx in self._graph_node_ids.tolist()
                ],
                dtype=torch.long,
            )
        self._build_context_feature_tables()

    def _build_heavy_state(
        self,
        ds: xr.Dataset,
        shared_mobility: torch.Tensor | None,
        shared_mask: torch.Tensor | None,
    ) -> None:
        """Eager build of the dense mobility state and the context tables."""
        timings = self._build_mobility_state(
            ds, shared_mobility, shared_mask, compute_diagnostics=True
        )
        tick = time.perf_counter()
        self._finish_context_state()
        timings["feature_tables_s"] = time.perf_counter() - tick
        self.heavy_build_timings = timings
        self._heavy_ready = True

    @property
    def window_coordinates(self) -> WindowCoordinates:
        """The dates, regions and scenario that label the windows."""
        return WindowCoordinates(
            dates=self._temporal_coords,
            region_ids=self._region_ids,
            region_labels=self._region_labels,
            region_name_source=self._region_name_source,
            run_id=self._run_id_value,
        )

    def window_index(self, target_node: int, window_start: int) -> int | None:
        """The sample index of a target region's window, or None if not valid."""
        return self._index_lookup.get((target_node, window_start))

    @property
    def heavy_state_ready(self) -> bool:
        """True while the main-process state (see HEAVY_STATE_ATTRS) is resident."""
        return self._heavy_ready

    def heavy_build_request(self) -> "HeavyBuildRequest":
        """Inputs a builder process needs to build this lazy run's heavy state.

        Small and picklable: the config, the run's identity and node sets, and
        the fitted mobility preprocessor. The series stay in this process; the
        builder re-reads the run's mobility from the zarr store.
        """
        if not self.lazy_heavy_state:
            raise RuntimeError(
                f"Run {self.run_id} builds its heavy state eagerly in __init__"
            )
        return HeavyBuildRequest(
            config=self.config,
            aligned_data_path=str(self.aligned_data_path),
            run_id=self.run_id,
            target_nodes=list(self.target_nodes),
            context_mask=self.context_mask.numpy(),
            region_ids=self._region_ids,
            num_time_steps=len(self._temporal_coords),
            mobility_preprocessor=self.mobility_preprocessor,
            # Diagnostics are a property of the run, not of a block: computed on
            # its first build and kept when the heavy state is released.
            compute_diagnostics=self.mobility_diagnostics is None,
        )

    def install_heavy_state(self, result: "HeavyBuildResult") -> None:
        """Install a builder's tensors and derive the series-side context tables.

        Runs in the main process. The builder returned everything that needs
        the dense mobility; the context node set it found is applied to the
        light series here (index_select over a few hundred MB at most).
        """
        if not self.lazy_heavy_state:
            raise RuntimeError(f"Run {self.run_id} builds its heavy state eagerly")
        started = time.perf_counter()
        for name, tensor in result.tensors.items():
            setattr(self, name, tensor)
        if (
            self.config.model.graph_adjacency_source == "spatial_knn"
            and self.static_graph_adjacency is not None
        ):
            self.spatial_knn_adjacency = self.static_graph_adjacency
        if result.diagnostics is not None:
            self.mobility_diagnostics = result.diagnostics
        self._build_context_positions()
        self._finish_context_state()
        timings = dict(result.phases)
        timings["install_s"] = time.perf_counter() - started
        self.heavy_build_timings = timings
        self._heavy_ready = True

    def build_heavy_state(self) -> float:
        """Build this lazy run's heavy state in this process; return seconds.

        The same code the builder processes run (``run_heavy_build``), without
        the process boundary. A no-op when the state is already resident.
        """
        if not self.lazy_heavy_state:
            raise RuntimeError(
                f"Run {self.run_id} builds its heavy state eagerly in __init__"
            )
        if self._heavy_ready:
            return 0.0
        started = time.perf_counter()
        self.install_heavy_state(run_heavy_build(self.heavy_build_request()))
        return time.perf_counter() - started

    def release_heavy_state(self) -> None:
        """Drop host and device copies of the heavy state (light state is kept).

        Tensors another dataset still references (e.g. shared eval mobility)
        stay alive through that dataset.
        """
        for name in HEAVY_STATE_ATTRS:
            setattr(self, name, None)
        for name in _HEAVY_CACHE_ATTRS:
            setattr(self, name, {})
        for name in _DEVICE_CACHE_ATTRS:
            self.__dict__.pop(name, None)
        self._heavy_ready = False

    def convert_to_lazy_heavy_state(self) -> None:
        """Turn an eagerly built dataset into a lazy one and drop its heavy state."""
        self.lazy_heavy_state = True
        self.release_heavy_state()

    def _require_heavy_state(self) -> None:
        if not self._heavy_ready:
            raise RuntimeError(
                f"Heavy state of run {self.run_id} is not resident; the block "
                "pipeline builds it before the run's batches are injected."
            )

    @property
    def mob_real_node_idx(self) -> torch.Tensor:
        """Region index (or node id) of each context node, in graph order."""
        self._require_heavy_state()
        if self._graph_region_indices is not None:
            return self._graph_region_indices
        return self._graph_node_ids

    def local_target_positions(self, target_nodes: torch.Tensor) -> torch.Tensor:
        """Positions of global target nodes inside the graph context node set."""
        self._require_heavy_state()
        return self._get_global_to_local_at_time(0)[target_nodes]

    def _build_context_tables(self) -> None:
        """Prebuild context tables consumed by ``data.context_assembly``."""
        self._build_context_positions()
        self._build_context_feature_tables()
        self._build_context_mobility_tables()

    def _build_context_positions(self) -> None:
        """Target positions inside the k-hop context node set (``_graph_node_ids``)."""
        node_ids = self._graph_node_ids  # (N_ctx,) k-hop closure around targets
        targets = torch.tensor(self.target_nodes, dtype=torch.long)  # (n_targets,)
        # (n_targets,) ctx slots; validated once here, not per batch
        positions = target_positions_in_context(node_ids, targets)
        self.target_local_positions = positions
        # Map a context-node position to its slot in the per-target tables so
        # assembly can translate batch-side local target positions.
        self.context_target_slot_by_position = torch.full(
            (node_ids.numel(),), -1, dtype=torch.long
        )
        self.context_target_slot_by_position[positions] = torch.arange(
            targets.numel(), dtype=torch.long
        )

    def _build_context_feature_tables(self) -> None:
        """Slice the light series to the context nodes (no mobility involved)."""
        node_ids = self._graph_node_ids
        if self.config.model.type.cases:
            clinical = torch.cat(
                [
                    self.precomputed_hosp_hist,
                    self.precomputed_deaths_hist,
                    self.precomputed_cases_hist,
                ],
                dim=-1,
            )
            if self.use_imported_risk and self.lagged_risk is not None:
                clinical = torch.cat([clinical, self.lagged_risk], dim=-1)
            # context_feature_clinical: (T, N_ctx, F_clin)
            self.context_feature_clinical = clinical[:, node_ids].contiguous()
        else:
            self.context_feature_clinical = None

        if self.config.model.type.biomarkers:
            # context_feature_bio: (T, N_ctx, F_bio)
            # context_feature_ww: (T, N_ctx, 2) = [value, mask]
            self.context_feature_bio = self.precomputed_biomarkers[
                :, node_ids
            ].contiguous()
            self.context_feature_ww = torch.stack(
                [self.precomputed_ww, self.precomputed_ww_mask], dim=-1
            )[:, node_ids].contiguous()
            self.context_bio_start = self.biomarker_data_start[node_ids].contiguous()
        else:
            self.context_feature_bio = None
            self.context_feature_ww = None
            self.context_bio_start = None

    def _build_context_mobility_tables(self) -> None:
        """Bit-packed neighbor and k-hop tables (need mobility or static adjacency)."""
        node_ids = self._graph_node_ids
        positions = self.target_local_positions
        targets = torch.tensor(self.target_nodes, dtype=torch.long)  # (n_targets,)
        target_count = targets.numel()
        total_time = len(self._temporal_coords)

        adjacency_source = self.config.model.graph_adjacency_source
        if adjacency_source in _STATIC_GRAPH_ADJACENCY_SOURCES:
            # Time-invariant incoming adjacency: (N_all, T_n) -> (T_n, N_ctx),
            # tiled across timesteps. Table layout: (time, target_slot, ctx_pos).
            static_incoming = self.static_graph_adjacency.index_select(1, targets)
            neighbor = static_incoming.t()[:, node_ids]
            neighbor_table = repeat(
                neighbor, "tgt pos -> time tgt pos", time=total_time
            )
        else:
            # Dynamic mobility mask (T, N_all, N_all): edges into each target,
            # restricted to context-node sources, reordered to the same
            # (time, target_slot, ctx_pos) layout.
            neighbor_table = rearrange(
                self.mobility_mask.index_select(2, targets).index_select(1, node_ids),
                "time pos tgt -> time tgt pos",
            ).contiguous()
        if self.context_mask is not None:
            neighbor_table = neighbor_table & self.context_mask[node_ids]
        time_index = torch.arange(total_time).unsqueeze(-1)
        target_index = torch.arange(target_count).unsqueeze(0)
        # Targets observe themselves regardless of adjacency source.
        neighbor_table[time_index, target_index, positions.unsqueeze(0)] = True
        # Bit-packed along ctx_pos: (time, target_slot, ceil(N_ctx / 8)) uint8.
        self.context_neigh_table = pack_mask_bits(neighbor_table)

        if self._target_k_hop_reach is not None:
            # Restrict (T, T_n, N_all) target reachability columns to context
            # nodes -> (T, T_n, N_ctx), matching the neighbor table layout.
            k_hop = self._target_k_hop_reach.index_select(2, node_ids)
            k_hop[time_index, target_index, positions.unsqueeze(0)] = True
            self.context_khop_table = pack_mask_bits(k_hop)
        else:
            self.context_khop_table = None

    def _get_biomarker_variants(self) -> list[str]:
        """Get biomarker variant names present in the dataset.

        Looks for edar_biomarker_{variant} variables where variant is one of
        EDAR_BIOMARKER_VARIANTS (N1, N2, IP4), excluding channel suffixes.
        """
        expected_names = [
            f"{EDAR_BIOMARKER_PREFIX}{v}" for v in EDAR_BIOMARKER_VARIANTS
        ]
        variant_names = [
            str(name) for name in self.dataset.data_vars if str(name) in expected_names
        ]
        return sorted(
            variant_names,
            key=lambda x: EDAR_BIOMARKER_VARIANTS.index(
                x.replace(EDAR_BIOMARKER_PREFIX, "")
            ),
        )

    @property
    def dataset(self) -> xr.Dataset:
        if self._dataset is not None:
            return self._dataset

        # Reload dataset after unpickling
        ds = open_processed_dataset(self.aligned_data_path)
        # Re-apply run_id filter (critical for DataLoader workers)
        effective_run_id = (
            self.run_id if self.run_id is not None else self.config.data.run_id
        )
        ds = self._filter_dataset_by_runs(ds, effective_run_id)
        self._dataset = ds
        return ds

    def __getstate__(self):
        """Allow pickling without the dataset handle or any heavy state."""
        state = self.__dict__.copy()
        state["_dataset"] = None
        # Full shared topology is only needed during init-time pruning.
        state["shared_sparse_topology"] = None
        # The pipeline owns threads and locks; workers never build heavy state.
        state["block_pipeline"] = None
        for name in HEAVY_STATE_ATTRS:
            state[name] = None
        for name in _HEAVY_CACHE_ATTRS:
            state[name] = {}
        for name in _DEVICE_CACHE_ATTRS:
            state.pop(name, None)
        state["_heavy_ready"] = False
        return state

    def close(self) -> None:
        """Explicitly close the zarr dataset to release resources.

        This is important for preventing semaphore leaks when used with
        PyTorch DataLoader workers. Each worker opens a zarr dataset,
        and without proper cleanup, file handles and semaphores accumulate.
        """
        if self._dataset is not None:
            try:
                self._dataset.close()
            except Exception:
                pass
            self._dataset = None

    @property
    def shared_series(self) -> dict[str, torch.Tensor | None]:
        """Split-independent series for reuse by datasets on the same source."""
        return {name: getattr(self, name) for name in SHARED_SERIES_ATTRS}

    def release_shared_sparse_topology(self) -> None:
        """Drop shared full sparse topology after split-specific pruning."""
        if self.shared_sparse_topology is not None:
            self.shared_sparse_topology = None
            logger.info("Released shared full sparse topology")

    def release_dense_mobility(self) -> None:
        """Keep only the mobility state that training reads after init.

        Dense ``(T, N, N)`` mobility weights, the edge mask, the per-timestep
        adjacency cache and the ``(T, n_targets, N)`` k-hop reachability are
        only needed to build the context tables. Training then reads the
        weights between graph nodes (``inject_gpu_mobility``) and the prebuilt
        context tables. This keeps the masked float16 weights restricted to
        graph nodes, laid out exactly as ``inject_gpu_mobility`` slices them,
        and drops everything else.

        Call it only on datasets whose dense tensors are not shared with other
        datasets that are built later. Tensors that another dataset still holds
        stay alive through that dataset.
        """
        self._adjacency_cache = {}
        self._target_k_hop_reach = None
        if self.config.model.graph_adjacency_source in _STATIC_GRAPH_ADJACENCY_SOURCES:
            # Static adjacency does not read dynamic weights after init.
            self.preloaded_mobility = None
            self.mobility_mask = None
            return
        if self.graph_mobility_weights is not None:
            return
        if self.preloaded_mobility is None or self.mobility_mask is None:
            raise RuntimeError("Dense mobility was released without graph weights")
        node_ids = torch.where(self._get_graph_node_mask())[0]
        rows = node_ids.unsqueeze(-1)
        weights = self.preloaded_mobility[:, rows, node_ids]
        mask = self.mobility_mask[:, rows, node_ids]
        self.graph_mobility_weights = weights.masked_fill(~mask, 0.0)
        self.preloaded_mobility = None
        self.mobility_mask = None
        logger.info(
            "Released dense mobility for run %s; kept graph weights %s (%.2f MB)",
            self.run_id,
            tuple(self.graph_mobility_weights.shape),
            self.graph_mobility_weights.numel()
            * self.graph_mobility_weights.element_size()
            / 1e6,
        )

    def __del__(self) -> None:
        """Cleanup zarr dataset on garbage collection.

        Provides automatic resource cleanup when the dataset object is
        destroyed, even if close() was not explicitly called.
        """
        self.close()

    def num_windows(self) -> int:
        """Number of window start positions valid for at least one target node."""
        return len(self.window_starts)

    @property
    def cases_output_dim(self) -> int:
        """DEPRECATED: Clinical series now use 3-channel format per series.

        Returns total dimension for all clinical series inputs:
        - hospitalizations: 3 channels (value, mask, age)
        - deaths: 3 channels (value, mask, age)
        - cases: 3 channels (value, mask, age)
        Plus optional imported risk lag features (value-only).
        """
        base_dim = 9  # 3 series x 3 channels
        if self.use_imported_risk:
            lag_dim = len(self.mobility_lags) if hasattr(self, "mobility_lags") else 0
            return base_dim + lag_dim
        return base_dim

    @property
    def biomarkers_output_dim(self) -> int:
        """Biomarkers dim (value/mask/censor/age per variant from preprocessor + has_data).

        Note: The preprocessor outputs 4 channels per variant. The has_data channel
        is added dynamically in __getitem__ based on biomarker_data_start.
        """
        variant_count = max(1, len(self.biomarker_variants))
        return variant_count * 4 + 1

    @property
    def biomarker_available_mask(self) -> torch.Tensor:
        """Compatibility property for plotting functions.

        Returns a (N, B) tensor indicating region-level availability based on
        biomarker_data_start. Regions with data start >= 0 have data (1.0),
        regions with sentinel -1 don't have data (0.0).
        """
        # Create (N, B) tensor with 1.0 for regions with data, 0.0 otherwise
        has_data = (self.biomarker_data_start >= 0).to(torch.float16)
        return has_data.unsqueeze(-1).expand(-1, self.biomarkers_output_dim)

    def index_for_target_node_window(self, *, target_node: int, window_idx: int) -> int:
        """Map a (window_idx, target_node) pair to a dataset index.

        window_idx indexes into the stride-based window starts (see ``num_windows``)
        and is filtered by missingness per target node.
        """
        if window_idx < 0 or window_idx >= len(self.window_starts):
            raise IndexError("Requested window exceeds available time windows")

        window_start = self.window_starts[window_idx]
        idx = self._index_lookup.get((target_node, window_start))
        if idx is None:
            raise KeyError(
                "Requested window is not valid for the specified target node"
            )
        return idx

    def __len__(self) -> int:
        """Number of samples in the dataset.

        One sample corresponds to a (window, node) pair. Windows are generated
        with the configured stride and filtered by missingness permit.
        """
        return len(self._index_map)

    def sample_window_starts(self) -> list[int]:
        """Window start of each sample, in index order."""
        return [start for _, start in self._index_map]

    def __getitem__(self, idx: int) -> EpiDatasetItem:
        """Return one ``(target_node, window_start)`` sample.

        Items carry only placement info and per-target series; dense mobility
        context features are assembled batch-side from the prebuilt tables in
        ``data/context_assembly.py``.
        """
        L = self.config.model.input_window_length
        H = self.config.model.forecast_horizon

        try:
            target_idx, range_start = self._index_map[idx]
        except IndexError as exc:
            raise IndexError("Sample index out of range") from exc

        # Use pre-extracted metadata to avoid zarr access in workers
        node_label = self._region_labels[target_idx]
        region_id = self._region_ids[target_idx]
        target_region_index = target_idx
        if self._region_embedding_index_by_id is not None:
            target_region_index = self._region_embedding_index_by_id[region_id]

        range_end = range_start + L
        forecast_targets = range_end + H
        T = len(self._temporal_coords)
        if forecast_targets > T:
            raise IndexError("Requested window exceeds available time steps")

        # Use pre-extracted run_id to avoid zarr access in workers
        run_id = self._run_id_value

        # Clinical Series Processing - extract 3-channel history windows for
        # the target node ([value, mask, age] channels)
        hosp_hist = self.precomputed_hosp_hist[range_start:range_end, target_idx]
        deaths_hist = self.precomputed_deaths_hist[range_start:range_end, target_idx]
        cases_hist = self.precomputed_cases_hist[range_start:range_end, target_idx]
        if self.use_imported_risk and self.lagged_risk is not None:
            # Lag channels are value-only.
            cases_hist = torch.cat(
                [
                    cases_hist,
                    self.lagged_risk[range_start:range_end, target_idx],
                ],
                dim=-1,
            )
        # Biomarker node channels plus the target's availability flag derived
        # from its data-start offset (-1 sentinel means no data)
        range_end_idx = range_end - 1
        target_data_start = int(self.biomarker_data_start[target_idx])
        target_has_data = torch.tensor(
            [target_data_start >= 0 and range_end_idx >= target_data_start],
            dtype=torch.float16,
        )
        bio_node = torch.cat(
            [
                self.precomputed_biomarkers[range_start:range_end, target_idx],
                target_has_data.expand(L, 1),
            ],
            dim=-1,
        )

        # Extract joint inference targets (log1p per-100k); precomputed in init
        ww_hist = self.precomputed_ww[range_start:range_end, target_idx]
        ww_hist_mask = self.precomputed_ww_mask[range_start:range_end, target_idx]
        hosp_target = self.precomputed_hosp[range_end:forecast_targets, target_idx]
        hosp_target_mask = self.precomputed_hosp_mask[
            range_end:forecast_targets, target_idx
        ]
        ww_target = self.precomputed_ww[range_end:forecast_targets, target_idx]
        ww_target_mask = self.precomputed_ww_mask[
            range_end:forecast_targets, target_idx
        ]
        cases_target = self.precomputed_cases_target[
            range_end:forecast_targets, target_idx
        ]
        cases_target_mask = self.precomputed_cases_mask[
            range_end:forecast_targets, target_idx
        ]
        deaths_target = self.precomputed_deaths[range_end:forecast_targets, target_idx]
        deaths_target_mask = self.precomputed_deaths_mask[
            range_end:forecast_targets, target_idx
        ]
        # H+1 latent states start at the final history step; observed flows start after it.
        S_target = self._slice_latent_target(
            self.precomputed_S_target, range_end - 1, forecast_targets, target_idx
        )
        I_target = self._slice_latent_target(
            self.precomputed_I_target, range_end - 1, forecast_targets, target_idx
        )
        H_target = self._slice_latent_target(
            self.precomputed_H_target, range_end - 1, forecast_targets, target_idx
        )
        R_target = self._slice_latent_target(
            self.precomputed_R_target, range_end - 1, forecast_targets, target_idx
        )
        D_target = self._slice_latent_target(
            self.precomputed_D_target, range_end - 1, forecast_targets, target_idx
        )
        if D_target is not None:
            D_target = D_target - D_target[0]
        death_flow_target = self._slice_latent_target(
            self.precomputed_death_flow_target,
            range_end,
            forecast_targets,
            target_idx,
        )

        population = self.node_static_covariates["Pop"][target_idx]

        # Extract temporal covariates for the history window
        temporal_covariates_hist = self.temporal_covariates[range_start:range_end]

        # Extract vaccination history if available
        if self.precomputed_vaccination_hist is not None:
            vaccination_hist = self.precomputed_vaccination_hist[
                range_start:range_end, target_idx, :
            ]  # (L, 3)
        else:
            vaccination_hist = torch.zeros(
                L, 3, dtype=dtype_utils.STORAGE_DTYPES["continuous"]
            )

        return {
            "node_label": node_label,
            "region_id": region_id,
            "target_node": target_idx,
            "target_region_index": target_region_index,
            "window_start": range_start,
            "hosp_hist": hosp_hist,  # (L, 3)
            "deaths_hist": deaths_hist,  # (L, 3)
            "cases_hist": cases_hist,  # (L, 3)
            "bio_node": bio_node,  # (L, B + 1)
            "population": population,
            "run_id": run_id,
            "temporal_covariates": temporal_covariates_hist,  # (L, cov_dim)
            "vaccination_hist": vaccination_hist,  # (L, 3)
            "ww_hist": ww_hist,
            "ww_hist_mask": ww_hist_mask,
            "hosp_target": hosp_target,
            "ww_target": ww_target,
            "cases_target": cases_target,
            "deaths_target": deaths_target,
            "hosp_target_mask": hosp_target_mask,
            "ww_target_mask": ww_target_mask,
            "cases_target_mask": cases_target_mask,
            "deaths_target_mask": deaths_target_mask,
            "S_target": S_target,
            "I_target": I_target,
            "H_target": H_target,
            "R_target": R_target,
            "D_target": D_target,
            "death_flow_target": death_flow_target,
        }

    def _resolve_region_name_source(self) -> Path | None:
        configured = self.config.data.regions_data_path.strip()
        if configured:
            configured_path = Path(configured)
            if not configured_path.is_absolute():
                configured_path = (Path.cwd() / configured_path).resolve()
            if (
                configured_path.exists()
                and configured_path.suffix.lower() == ".geojson"
            ):
                return configured_path
            logger.warning(
                "Configured regions_data_path is unavailable or unsupported for "
                "region-name lookup: %s",
                configured_path,
            )

        default_path = (Path.cwd() / _DEFAULT_REGION_NAME_SOURCE).resolve()
        if default_path.exists():
            return default_path
        return None

    def _load_region_name_map(self, source_path: Path | None) -> dict[str, str]:
        if source_path is None or source_path.suffix.lower() != ".geojson":
            return {}

        try:
            with source_path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception:
            logger.warning(
                "Failed to load region name source: %s", source_path, exc_info=True
            )
            return {}

        mapping: dict[str, str] = {}
        for feature in payload.get("features", []):
            properties = feature.get("properties", {})
            region_id = properties.get("id")
            region_name = properties.get("name")
            if region_id is None or region_name is None:
                continue
            mapping[str(region_id)] = str(region_name)
        return mapping

    def _build_static_graph_adjacency(self, adjacency_source: str) -> torch.Tensor:
        if adjacency_source == "spatial_knn":
            return self._build_spatial_knn_adjacency()
        if adjacency_source == "spatial_queen":
            return self._build_spatial_queen_adjacency()
        raise ValueError(
            f"Unsupported static graph adjacency source: {adjacency_source}"
        )

    def _load_ordered_regions_for_static_graph(
        self, adjacency_source: str
    ) -> tuple[Path, list[str], Any]:
        region_source = self._resolve_region_name_source()
        if region_source is None:
            raise ValueError(
                f"graph_adjacency_source={adjacency_source!r} requires a valid GeoJSON in "
                "data.regions_data_path or data/files/geo/fl_municipios_catalonia.geojson"
            )

        try:
            import geopandas as gpd
        except ImportError as exc:
            raise ImportError(
                f"geopandas is required for graph_adjacency_source={adjacency_source!r}"
            ) from exc

        regions = gpd.read_file(region_source)
        if "id" not in regions.columns:
            raise ValueError(f"GeoJSON {region_source} must contain an 'id' property")

        regions = regions[["id", "geometry"]].copy()
        regions["id"] = regions["id"].astype(str)
        regions = regions.drop_duplicates(subset="id", keep="first").set_index("id")

        dataset_region_ids = [str(region_id) for region_id in self._region_ids]
        missing = [
            region_id
            for region_id in dataset_region_ids
            if region_id not in regions.index
        ]
        if missing:
            preview = ", ".join(missing[:5])
            raise ValueError(
                f"GeoJSON {region_source} is missing {len(missing)} dataset region_id "
                f"values needed for {adjacency_source} adjacency: {preview}"
            )

        return region_source, dataset_region_ids, regions.loc[dataset_region_ids].copy()

    def _build_spatial_knn_adjacency(self) -> torch.Tensor:
        """Build a static symmetric binary KNN graph from municipality centroids."""
        region_source, dataset_region_ids, ordered = (
            self._load_ordered_regions_for_static_graph("spatial_knn")
        )
        if ordered.crs is None:
            logger.warning(
                "GeoJSON %s has no CRS metadata; assuming %s for spatial KNN",
                region_source,
                _SPATIAL_KNN_CRS,
            )
            ordered = ordered.set_crs(_SPATIAL_KNN_CRS)
        else:
            ordered = ordered.to_crs(_SPATIAL_KNN_CRS)

        centroids = ordered.geometry.centroid
        xy = np.column_stack([centroids.x.to_numpy(), centroids.y.to_numpy()])
        if not np.isfinite(xy).all():
            raise ValueError(
                f"GeoJSON {region_source} produced non-finite centroids for spatial_knn"
            )

        num_nodes = len(dataset_region_ids)
        k = min(int(self.config.model.max_neighbors), max(0, num_nodes - 1))
        adjacency = torch.zeros((num_nodes, num_nodes), dtype=torch.bool)
        if k == 0:
            return adjacency

        deltas = xy[:, None, :] - xy[None, :, :]
        distances = np.sum(deltas * deltas, axis=-1)
        np.fill_diagonal(distances, np.inf)
        nearest = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
        row_idx = np.repeat(np.arange(num_nodes), k)
        col_idx = nearest.reshape(-1)
        adjacency[row_idx, col_idx] = True
        adjacency = adjacency | adjacency.T
        adjacency.fill_diagonal_(False)
        return adjacency

    def _build_spatial_queen_adjacency(self) -> torch.Tensor:
        """Build a static symmetric binary queen-contiguity graph from polygons."""
        _, dataset_region_ids, ordered = self._load_ordered_regions_for_static_graph(
            "spatial_queen"
        )

        try:
            from libpysal import weights  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "libpysal is required for graph_adjacency_source='spatial_queen'"
            ) from exc

        if ordered.geometry.is_empty.any():
            raise ValueError(
                "GeoJSON contains empty geometries; cannot build spatial_queen adjacency"
            )

        ordered = ordered.reset_index()
        w = weights.Queen.from_dataframe(ordered, ids=dataset_region_ids)
        id_to_idx = {region_id: idx for idx, region_id in enumerate(dataset_region_ids)}
        adjacency = torch.zeros(
            (len(dataset_region_ids), len(dataset_region_ids)), dtype=torch.bool
        )
        for src_id, neighbors in w.neighbors.items():
            src_idx = id_to_idx[str(src_id)]
            for dst_id in neighbors:
                adjacency[src_idx, id_to_idx[str(dst_id)]] = True

        adjacency = adjacency | adjacency.T
        adjacency.fill_diagonal_(False)
        return adjacency

    def _load_target_values_and_mask(
        self, var_name: str
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Load a target variable and its observation mask from the canonical dataset."""
        ds = self._dataset
        if ds is None:
            raise RuntimeError(
                "Dataset not loaded. Call load_canonical_dataset() first."
            )

        if var_name not in ds.data_vars:
            return None, None

        da = ds[var_name]
        if da.ndim == 3:
            da = da.squeeze(drop=True)
        da = da.transpose(TEMPORAL_COORD, REGION_COORD)
        values = da.values.astype(np.float32)

        mask_name = f"{var_name}_mask"
        if mask_name in ds.data_vars:
            mask_da = ds[mask_name]
            if mask_da.ndim == 3:
                mask_da = mask_da.squeeze(drop=True)
            mask_da = mask_da.transpose(TEMPORAL_COORD, REGION_COORD)
            mask = (mask_da.values > 0).astype(np.float32)
        else:
            mask = np.isfinite(values).astype(np.float32)

        mask = (mask > 0) & np.isfinite(values) & (values >= 0.0)
        return values, mask.astype(np.float32)

    def _precompute_wastewater_target(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Build wastewater (biomarker) supervision target from EDAR variant channels.

        Values are already log1p-transformed from preprocessing pipeline.
        Returns masked mean across available biomarker variants.
        """
        ds = self._dataset
        if ds is None:
            raise RuntimeError(
                "Dataset not loaded. Call load_canonical_dataset() first."
            )

        # WW target is defined as masked mean across biomarker variants.
        ww_components = [
            "edar_biomarker_N1",
            "edar_biomarker_N2",
            "edar_biomarker_IP4",
        ]
        component_tensors: list[np.ndarray] = []
        component_masks: list[np.ndarray] = []

        for var_name in ww_components:
            values, mask = self._load_target_values_and_mask(var_name)
            if values is None or mask is None:
                continue
            component_tensors.append(values)
            component_masks.append(mask)

        if not component_tensors:
            logger.info(
                "No wastewater variable or EDAR components found; using all-missing WW target."
            )
            T = len(ds[TEMPORAL_COORD])
            values = torch.zeros((T, self.num_nodes), dtype=torch.float32)
            mask = torch.zeros((T, self.num_nodes), dtype=torch.float16)
            return values, mask

        stacked_values = np.stack(component_tensors, axis=0)  # (C, T, N)
        stacked_masks = np.stack(component_masks, axis=0).astype(bool)

        valid = (stacked_masks > 0.0) & np.isfinite(stacked_values)
        valid_count = valid.sum(axis=0)
        weighted_sum = np.where(valid, stacked_values, 0.0).sum(axis=0)
        combined_values = np.divide(
            weighted_sum,
            np.where(valid_count > 0.0, valid_count, 1.0),
        ).astype(np.float32)
        combined_mask = np.any(valid, axis=0)

        # Values are already log1p-transformed from preprocessing pipeline
        # Preserve missingness in WW targets when no observed variant is available.
        combined_values = np.where(combined_mask, combined_values, np.nan).astype(
            np.float32
        )

        logger.info(
            "Using WW target from biomarker components (masked mean): %s",
            ",".join(ww_components),
        )
        return (
            torch.from_numpy(combined_values),
            torch.from_numpy(combined_mask.astype(np.float16)),
        )

    def _precompute_joint_target(
        self,
        var_name: str,
        *,
        per_100k: bool,  # Ignored - kept for API compatibility
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute joint inference target (already log1p(per-100k) transformed).

        Args:
            var_name: Name of the variable in the dataset (e.g., "hospitalizations", "cases")
            per_100k: Ignored - values are already log1p(per-100k) transformed from pipeline

        Returns:
            Tuple of:
                - values: (T, N) tensor with log1p(per-100k) values (NaNs preserved)
                - mask: (T, N) tensor where 1.0 indicates observed/valid target
        """
        ds = self._dataset
        if ds is None:
            raise RuntimeError(
                "Dataset not loaded. Call load_canonical_dataset() first."
            )

        values, mask = self._load_target_values_and_mask(var_name)
        if values is None or mask is None:
            logger.info(
                f"Joint target '{var_name}' not found in dataset, using all-missing mask"
            )
            T = len(ds[TEMPORAL_COORD])
            return (
                torch.zeros((T, self.num_nodes), dtype=torch.float32),
                torch.zeros((T, self.num_nodes), dtype=torch.float16),
            )

        # Values are already log1p(per-100k) transformed from preprocessing pipeline
        # No additional transforms needed
        mask = (mask > 0) & np.isfinite(values)
        values = np.where(np.isfinite(values), values, np.nan)
        mask_t = torch.from_numpy(mask.astype(np.float16)).to(torch.float16)

        return torch.from_numpy(values.astype(np.float32)), mask_t

    def _precompute_latent_target(
        self,
        var_name: str,
    ) -> torch.Tensor | None:
        """Precompute dense synthetic latent trajectory target in fraction space."""
        ds = self._dataset
        if ds is None:
            raise RuntimeError(
                "Dataset not loaded. Call load_canonical_dataset() first."
            )

        if var_name not in ds.data_vars:
            logger.info(
                "Latent target '%s' not found in dataset; disabling it.", var_name
            )
            return None

        da = ds[var_name]
        if da.ndim == 3:
            da = da.squeeze(drop=True)
        da = da.transpose(TEMPORAL_COORD, REGION_COORD)
        values = da.values.astype(np.float32)

        values = np.where(np.isfinite(values), values, np.nan)
        return torch.from_numpy(values.astype(np.float32))

    @staticmethod
    def _slice_latent_target(
        target_tensor: torch.Tensor | None,
        start_idx: int,
        end_idx: int,
        target_idx: int,
    ) -> torch.Tensor | None:
        if target_tensor is None:
            return None
        return target_tensor[start_idx:end_idx, target_idx]

    def static_covariates(self) -> StaticCovariates:
        "Returns static covariates for the dataset. (num_nodes, num_features)"
        population_cov = self.dataset.population
        # Municipality populations can exceed float16's finite maximum (65,504).
        population_tensor = torch.from_numpy(population_cov.to_numpy()).to(
            torch.float32
        )
        population_tensor = _replace_non_finite(population_tensor)
        assert population_tensor.shape == (self.num_nodes,), (
            f"Static covariates shape mismatch: expected ({self.num_nodes},), got {population_tensor.shape}"
        )

        return {
            "Pop": population_tensor,
        }

    def _compute_window_starts(self) -> list[int]:
        """Compute window start indices given history, horizon, and stride.

        If time_range is set, only windows fully contained within that range
        (i.e., start + L + H <= end) are included.

        For multi-run datasets, also filters out windows that cross run boundaries
        to prevent context leakage between simulation runs.
        """
        L = self.config.model.input_window_length
        H = self.config.model.forecast_horizon
        T = len(self.dataset[TEMPORAL_COORD].values)
        seg = L + H
        if T < seg:
            return []

        max_lag = (
            max(self.mobility_lags, default=0) if hasattr(self, "mobility_lags") else 0
        )
        # Start at max_lag to avoid leakage/padding at start
        all_starts = list(range(max_lag, T - seg + 1, self.window_stride))

        # Filter by time_range if specified
        if self.time_range is not None:
            start_idx, end_idx = self.time_range
            # Only include windows where:
            # - Start is within or after start_idx
            # - Window fits entirely (start + L + H <= end_idx)
            valid_starts = [
                ws for ws in all_starts if ws >= start_idx and (ws + L + H) <= end_idx
            ]
            all_starts = valid_starts

        # Per curriculum architecture, EpiDataset always receives a singleton run_id.
        # The curriculum sampler handles run mixing at a higher level, so no run
        # boundary filtering is needed here.
        return all_starts

    def _compute_valid_window_starts(self) -> dict[int, list[int]]:
        return self.get_valid_window_starts_dict(mode="any")

    def get_valid_window_starts_dict(
        self, mode: str = "any", required_targets: list[str] | None = None
    ) -> dict[int, list[int]]:
        """Compute valid window starts per target node using mask-based permits.

        Args:
            mode: "any" (valid if any target meets threshold) or "all" (valid only if all required targets meet threshold)
            required_targets: list of target names that must pass if mode="all". If None, defaults to all available targets.
        """
        if not self.window_starts:
            return {target_idx: [] for target_idx in self.target_nodes}

        if mode not in ("any", "all"):
            raise ValueError(f"Unknown mode: {mode}")

        L = self.config.model.input_window_length
        H = self.config.model.forecast_horizon
        starts = np.asarray(self.window_starts, dtype=np.int64)

        mask_by_target = {
            "cases": self.precomputed_cases_mask,
            "deaths": self.precomputed_deaths_mask,
            "hospitalizations": self.precomputed_hosp_mask,
            "wastewater": self.precomputed_ww_mask,
        }

        if required_targets is not None:
            mask_by_target = {
                k: v for k, v in mask_by_target.items() if k in required_targets
            }

        # Presentation logic:
        # mode="any": Include a window for a node if ANY target has enough observed values
        # mode="all": Include a window for a node if ALL required targets have enough observed values
        valid_mask = (
            np.zeros((len(starts), self.num_nodes), dtype=bool)
            if mode == "any"
            else np.ones((len(starts), self.num_nodes), dtype=bool)
        )

        # If no targets required, valid_mask will just stay all ones
        if mode == "all" and not mask_by_target:
            valid_mask = np.zeros((len(starts), self.num_nodes), dtype=bool)

        for target_name, target_mask_t in mask_by_target.items():
            target_mask = target_mask_t.detach().cpu().numpy()
            observed = (target_mask > 0).astype(np.int32)

            cumsum = np.concatenate(
                [
                    np.zeros((1, self.num_nodes), dtype=np.int32),
                    np.cumsum(observed, axis=0),
                ],
                axis=0,
            )

            history_counts = cumsum[L:] - cumsum[:-L]
            target_counts = cumsum[L + H :] - cumsum[L:-H]

            history_counts = history_counts[starts]
            target_counts = target_counts[starts]

            history_threshold = int(self.min_history_observed_map.get(target_name, 0))
            target_threshold = int(self.min_horizon_observed_map.get(target_name, 0))
            target_valid = (history_counts >= history_threshold) & (
                target_counts >= target_threshold
            )

            if mode == "any":
                valid_mask |= target_valid
            else:
                valid_mask &= target_valid

        starts_by_node: dict[int, list[int]] = {}
        for target_idx in self.target_nodes:
            mask = valid_mask[:, target_idx]
            starts_by_node[target_idx] = [
                int(s) for s, ok in zip(starts, mask, strict=False) if ok
            ]

        return starts_by_node

    def _collect_valid_window_starts(self) -> list[int]:
        """Return sorted window starts that are valid for at least one target node."""
        unique_starts: set[int] = set()
        for starts in self._valid_window_starts_by_node.values():
            unique_starts.update(starts)
        return sorted(unique_starts)

    def _build_index_map(
        self,
    ) -> tuple[list[tuple[int, int]], dict[tuple[int, int], int]]:
        """Build index mappings for fast (node, window_start) lookup."""
        index_map: list[tuple[int, int]] = []
        index_lookup: dict[tuple[int, int], int] = {}
        sample_ordering = self.config.data.sample_ordering

        if sample_ordering == "time":
            starts_to_nodes = {start: [] for start in self.window_starts}
            for target_idx in self.target_nodes:
                for start in self._valid_window_starts_by_node.get(target_idx, []):
                    starts_to_nodes[start].append(target_idx)
            for start in self.window_starts:
                for target_idx in starts_to_nodes[start]:
                    idx = len(index_map)
                    index_map.append((target_idx, start))
                    index_lookup[(target_idx, start)] = idx
        else:
            for target_idx in self.target_nodes:
                for start in self._valid_window_starts_by_node.get(target_idx, []):
                    idx = len(index_map)
                    index_map.append((target_idx, start))
                    index_lookup[(target_idx, start)] = idx
        return index_map, index_lookup

    def _get_adjacency_at_time(self, time_step: int) -> torch.Tensor:
        if time_step in self._adjacency_cache:
            return self._adjacency_cache[time_step]

        adjacency_source = self.config.model.graph_adjacency_source
        if adjacency_source in _STATIC_GRAPH_ADJACENCY_SOURCES:
            if self.static_graph_adjacency is None:
                raise RuntimeError(
                    f"{adjacency_source} adjacency has not been initialized"
                )
            adjacency = self.static_graph_adjacency.clone()
        else:
            # Canonical mobility is [origin, destination], while dense graph rows
            # represent receiving nodes. Transpose without changing edge selection.
            adjacency = self.mobility_mask[time_step].T.clone()
        if self.context_mask is not None:
            mask = self.context_mask
            adjacency = adjacency & mask[:, None] & mask[None, :]

        self._adjacency_cache[time_step] = adjacency
        return adjacency

    def _get_clinical_neighbor_mask(
        self,
        *,
        range_start: int,
        range_end: int,
        target_idx: int,
    ) -> torch.Tensor:
        """Return the same incoming-neighbor mask used by the selected graph."""
        adjacency_source = self.config.model.graph_adjacency_source
        if adjacency_source in _STATIC_GRAPH_ADJACENCY_SOURCES:
            if self.static_graph_adjacency is None:
                raise RuntimeError(
                    f"{adjacency_source} adjacency has not been initialized"
                )
            incoming = self.static_graph_adjacency[:, target_idx]
            return incoming.unsqueeze(0).expand(range_end - range_start, -1).clone()
        return self.mobility_mask[range_start:range_end, :, target_idx].clone()

    def _build_mobility_diagnostics(self) -> dict[str, Any]:
        """Summarize the effective graph and record mask provenance."""
        node_mask = self.context_mask
        node_ids = torch.where(node_mask)[0]
        adjacency_source = self.config.model.graph_adjacency_source
        time_step_count = self.preloaded_mobility.shape[0]
        clip_max = float(self.config.data.mobility_weight_clip_max)
        dynamic_edge_count = 0
        clipped_edge_count = 0
        dynamic_non_finite_count = 0
        dynamic_negative_count = 0
        outside_mask_count = 0
        dynamic_incoming_degrees: list[torch.Tensor] = []

        for time_step in range(time_step_count):
            dynamic_mask_t = self.mobility_mask[time_step][
                node_ids.unsqueeze(-1),
                node_ids,
            ]
            dynamic_weights_t = self.preloaded_mobility[time_step][
                node_ids.unsqueeze(-1),
                node_ids,
            ]
            dynamic_edge_count += int(dynamic_mask_t.sum().item())
            clipped_edge_count += int(
                (dynamic_weights_t[dynamic_mask_t] >= clip_max).sum().item()
            )
            dynamic_non_finite_count += int(
                (~torch.isfinite(dynamic_weights_t)).sum().item()
            )
            dynamic_negative_count += int((dynamic_weights_t < 0).sum().item())
            outside_mask_count += int(
                ((dynamic_weights_t != 0) & ~dynamic_mask_t).sum().item()
            )
            dynamic_incoming_degrees.append(dynamic_mask_t.sum(dim=0).to(torch.float32))

        if adjacency_source in _STATIC_GRAPH_ADJACENCY_SOURCES:
            if self.static_graph_adjacency is None:
                raise RuntimeError(
                    f"{adjacency_source} adjacency has not been initialized"
                )
            effective_mask_2d = self.static_graph_adjacency[
                node_ids.unsqueeze(-1), node_ids
            ]
            incoming_degree = (
                effective_mask_2d.sum(dim=0).to(torch.float32).repeat(time_step_count)
            )
            positive_edge_count = int(effective_mask_2d.sum().item() * time_step_count)
            effective_non_finite_count = 0
            effective_negative_count = 0
            self_loop_count = int(
                effective_mask_2d.diagonal().sum().item() * time_step_count
            )
            graph_mask_source = adjacency_source
            clinical_mask_source = adjacency_source
            gpu_weight_source = adjacency_source
        else:
            incoming_degree = torch.cat(dynamic_incoming_degrees)
            positive_edge_count = dynamic_edge_count
            effective_non_finite_count = dynamic_non_finite_count
            effective_negative_count = dynamic_negative_count
            self_loop_count = sum(
                int(
                    self.mobility_mask[time_step][
                        node_ids,
                        node_ids,
                    ]
                    .sum()
                    .item()
                )
                for time_step in range(time_step_count)
            )
            graph_mask_source = "mobility_edge_mask"
            clinical_mask_source = "mobility_edge_mask"
            gpu_weight_source = "masked_log1p_mobility_weights"

        possible_edges = (
            time_step_count * int(node_ids.numel()) * max(int(node_ids.numel()) - 1, 0)
        )

        percentiles = {}
        for label, quantile in (("p10", 0.10), ("p50", 0.50), ("p90", 0.90)):
            percentiles[label] = (
                float(torch.quantile(incoming_degree, quantile).item())
                if incoming_degree.numel()
                else 0.0
            )

        diagnostics: dict[str, Any] = {
            "schema_version": 1,
            "run_id": str(self.run_id),
            "graph_adjacency_source": adjacency_source,
            "node_count": int(node_ids.numel()),
            "time_step_count": int(time_step_count),
            "mobility_min_flow_raw": float(self.config.data.mobility_min_flow_raw),
            "mobility_min_flow_stored_log1p": (
                self.mobility_preprocessor.stored_log_threshold
            ),
            "mobility_weight_clip_max": clip_max,
            "positive_edge_count": positive_edge_count,
            "positive_edge_density": (
                positive_edge_count / possible_edges if possible_edges else 0.0
            ),
            "mean_incoming_degree": (
                float(incoming_degree.mean().item()) if incoming_degree.numel() else 0.0
            ),
            "incoming_degree_percentiles": percentiles,
            "dynamic_selected_edge_count": dynamic_edge_count,
            "dynamic_clipped_edge_count": clipped_edge_count,
            "dynamic_clipped_edge_fraction": (
                clipped_edge_count / dynamic_edge_count if dynamic_edge_count else 0.0
            ),
            "non_finite_weight_count": int(effective_non_finite_count),
            "negative_weight_count": int(effective_negative_count),
            "nonzero_weight_outside_dynamic_mask_count": outside_mask_count,
            "self_loops_in_edge_mask_count": self_loop_count,
            "mask_sources": {
                "gnn_weights": gpu_weight_source,
                "k_hop_topology": graph_mask_source,
                "clinical_context": clinical_mask_source,
                "imported_risk": "masked_log1p_mobility_weights",
                "gpu_adjacency": gpu_weight_source,
            },
        }
        logger.info("Mobility initialization diagnostics: %s", diagnostics)
        return diagnostics

    def _get_global_to_local(self) -> torch.Tensor:
        """Compute global to local node index mapping (static, computed once).

        Since context_mask is immutable after initialization, this mapping
        is the same for all timesteps.
        """
        node_ids = torch.where(self._get_graph_node_mask())[0]

        global_to_local = torch.full(
            (self.num_nodes,), -1, dtype=torch.long, device=node_ids.device
        )
        global_to_local[node_ids] = torch.arange(
            node_ids.numel(), device=node_ids.device
        )
        return global_to_local

    def _get_graph_node_mask(self) -> torch.Tensor:
        """Get the node mask used for sparse graph topology construction."""
        if self._target_khop_mask is not None:
            return self._target_khop_mask
        if self.context_mask is not None:
            return self.context_mask
        return torch.ones(self.num_nodes, dtype=torch.bool)

    def _get_global_to_local_at_time(self, time_step: int) -> torch.Tensor:
        """Get global to local mapping (now static, ignores time_step)."""
        # Mapping is static since context_mask never changes after init
        # We compute it once lazily and cache
        if self._global_to_local_static is None:
            self._global_to_local_static = self._get_global_to_local()
        return self._global_to_local_static

    def _compute_target_khop_mask(self) -> torch.Tensor:
        """Compute nodes that are within gnn_depth hops of any target node."""
        if self.config.model.gnn_depth <= 0:
            if self.context_mask is not None:
                return self.context_mask.clone()
            return torch.ones(self.num_nodes, dtype=torch.bool)

        target_idx = torch.tensor(self.target_nodes, dtype=torch.long)
        target_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        target_mask[target_idx] = True
        khop_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        khop_mask[target_idx] = True

        # Fast path: reuse precomputed per-target k-hop masks if available.
        if self._target_k_hop_reach is not None:
            khop_mask = khop_mask | self._target_k_hop_reach.any(dim=1).any(dim=0)
        else:
            # Fallback path for safety if precomputed masks are unavailable.
            for time_step in range(len(self._temporal_coords)):
                adjacency = self._get_adjacency_at_time(time_step).to(torch.float32)
                reach = target_mask.clone()
                frontier = target_mask.to(torch.float32)
                for _ in range(self.config.model.gnn_depth):
                    frontier = (adjacency @ frontier) > 0
                    reach = reach | frontier
                khop_mask = khop_mask | reach

        if self.context_mask is not None:
            khop_mask = khop_mask & self.context_mask
        khop_mask[target_idx] = True
        return khop_mask

    def _precompute_target_k_hop_reach(self) -> torch.Tensor | None:
        """Precompute target k-hop reachability for all timesteps at startup.

        This moves expensive CPU matrix operations from per-sample __getitem__
        to initialization time, eliminating the 67% data loading bottleneck.
        Masks are stored as CPU tensors and shared across forked workers.

        Returns:
            (T, n_targets, N) boolean tensor where reach[t, slot, node] is True
            if node is within k hops of target_nodes[slot] at timestep t, or
            None when gnn_depth is 0.
        """
        if self.config.model.gnn_depth <= 0:
            return None

        gnn_depth = self.config.model.gnn_depth
        logger.info(
            f"Precomputing k-hop masks for {len(self._temporal_coords)} timesteps "
            f"(depth={gnn_depth}, nodes={self.num_nodes})..."
        )

        targets = torch.tensor(self.target_nodes, dtype=torch.long)
        rows = []
        for time_step in range(len(self._temporal_coords)):
            adjacency = self._get_adjacency_at_time(time_step)

            # Rows receive from source columns; each boolean product adds one
            # hop. Only target rows are kept, and (R @ A)[targets] equals
            # R[targets] @ A, so O(T * depth * n_targets * N^2) at init.
            reach = adjacency.index_select(0, targets)
            if gnn_depth > 1:
                adj_f = adjacency.to(torch.float32)
                for _ in range(1, gnn_depth):
                    reach = reach | ((reach.to(torch.float32) @ adj_f) > 0)
            rows.append(reach)

        reach = torch.stack(rows)
        # Exclude self.
        reach[:, torch.arange(targets.numel()), targets] = False
        logger.info(f"K-hop mask precomputation complete: {reach.shape[0]} masks")
        return reach

    def __repr__(self) -> str:
        """String representation of the dataset."""
        return (
            f"EpiDataset(source={self.aligned_data_path}, "
            f"seq_len={self.time_dim_size}, "
            f"nodes={self.num_nodes})"
        )

    @classmethod
    def load_canonical_dataset(
        cls,
        aligned_data_path: Path,
        run_id: str,
        run_id_chunk_size: int = 1,
    ) -> xr.Dataset:
        """Load the canonical dataset from the aligned data path.

        Args:
            aligned_data_path: Path to the Zarr dataset
            run_id: Specific run_id to filter by (e.g., "real", "0_Baseline").
                This is now mandatory to prevent accidental loading of all runs.
            run_id_chunk_size: Chunk size for run_id dimension. Default is 1 to
                ensure memory-efficient loading. Must be a positive integer.

        Returns:
            xarray Dataset filtered to the specified run_id with chunked loading.

        Raises:
            ValueError: If run_id is empty or not found in the dataset.
        """
        if not run_id:
            raise ValueError(
                "run_id is mandatory and must be a non-empty string. "
                "This prevents accidental loading of all runs which can cause OOM."
            )

        if run_id_chunk_size < 1:
            raise ValueError(
                f"run_id_chunk_size must be >= 1, got {run_id_chunk_size}. "
                "Use 1 for memory-efficient loading of a single run."
            )

        # Always chunk by run_id to prevent loading entire dataset into memory
        chunks = {"run_id": run_id_chunk_size}

        dataset = open_processed_dataset(aligned_data_path, chunks=chunks)

        # Validate run_id exists in dataset
        if "run_id" not in dataset.coords and "run_id" not in dataset.dims:
            dataset.close()
            raise ValueError(
                f"Dataset at {aligned_data_path} does not have a run_id dimension or coordinate."
            )

        # Filter by run_id (handle whitespace padding)
        if "run_id" in dataset.coords:
            available_runs = [str(r).strip() for r in dataset.run_id.values]
            if run_id not in available_runs:
                dataset.close()
                raise ValueError(
                    f"run_id '{run_id}' not found in dataset. "
                    f"Available runs: {available_runs[:10]}{'...' if len(available_runs) > 10 else ''}"
                )
            mask = dataset.run_id.str.strip() == run_id
            dataset = dataset.sel(run_id=mask).squeeze(drop=True)

        return dataset

    @classmethod
    def discover_available_runs(
        cls,
        aligned_data_path: Path,
    ) -> list[str]:
        """Discover all available run_ids in the dataset without loading data.

        This is a lightweight method that only reads the run_id coordinate
        to discover what runs are available. It does not load any actual data.

        Args:
            aligned_data_path: Path to the Zarr dataset

        Returns:
            List of available run_id strings

        Raises:
            ValueError: If the dataset does not have a run_id dimension or coordinate.
        """
        # Use chunking to prevent loading all data
        dataset = open_processed_dataset(aligned_data_path, chunks={"run_id": 1})

        try:
            if "run_id" not in dataset.coords and "run_id" not in dataset.dims:
                raise ValueError(
                    f"Dataset at {aligned_data_path} does not have a run_id dimension or coordinate."
                )

            # Get run_id values without loading the full dataset
            if "run_id" in dataset.coords:
                run_vals = dataset.run_id.values
            else:
                run_vals = dataset.coords["run_id"].values

            unique_runs = np.unique(run_vals)
            return sorted([str(r).strip() for r in unique_runs])
        finally:
            dataset.close()

    @classmethod
    def get_valid_nodes(
        cls,
        dataset_path: Path,
        run_id: str,
    ) -> np.ndarray:
        """Get valid node mask for a specific run_id.

        This is a lightweight method for the trainer to determine which nodes
        are valid before creating EpiDataset instances. It uses xarray's lazy
        loading to avoid loading the full dataset into memory.

        Args:
            dataset_path: Path to the Zarr dataset
            run_id: Specific run_id to get valid nodes for (e.g., "real", "0_Baseline").

        Returns:
            Boolean numpy array of shape (num_nodes,) where True indicates valid nodes.

        Raises:
            ValueError: If run_id is not found in the dataset.
        """
        aligned_dataset = cls.load_canonical_dataset(
            dataset_path, run_id_chunk_size=1, run_id=run_id
        )

        if "valid_targets" not in aligned_dataset:
            # No valid_targets filter - all nodes are valid
            num_nodes = aligned_dataset[REGION_COORD].size
            return np.ones(num_nodes, dtype=bool)

        # valid_targets is now 1D since we filtered by run_id at load time
        return aligned_dataset.valid_targets.values.astype(bool)

    @classmethod
    def _filter_dataset_by_runs(
        cls, dataset: xr.Dataset, run_id: str | None
    ) -> xr.Dataset:
        """Filter dataset by run_id (always present, no conditional logic).

        Args:
            dataset: xarray Dataset with run_id dimension/coordinate
            run_id: Single run_id string to filter by (e.g., "real", "synth_run_001")
                   If None, returns all runs (for future curriculum mode)

        Returns:
            Filtered xarray Dataset
        """
        assert "run_id" in dataset.coords or "run_id" in dataset.dims, (
            "run_id dimension or coordinate must be present in dataset"
        )

        if run_id is None:
            return dataset

        # Filter 1: Dimension-based (e.g., valid_targets with run_id dim)
        if "run_id" in dataset.dims:
            # Use flexible matching to handle whitespace padding
            mask = dataset.run_id.str.strip() == run_id
            dataset = dataset.sel(run_id=mask)
            # Load data into memory to avoid zarr indexing issues
            dataset = dataset.load()
            # Squeeze run_id dimension if it has size 1
            if dataset.sizes.get("run_id") == 1:
                dataset = dataset.squeeze("run_id")

        # Filter 2: Coordinate-based (e.g., mobility with run_id as time coord)
        if TEMPORAL_COORD in dataset.dims and "run_id" in dataset.coords:
            if dataset.run_id.dims == (TEMPORAL_COORD,):
                mask = dataset.run_id.str.strip() == run_id
                dataset = dataset.sel({TEMPORAL_COORD: mask})
                # Load data into memory
                dataset = dataset.load()

        return dataset


# Tensors a builder process hands back (see ``run_heavy_build``). Everything
# else of the heavy state is derived from these and the light series in the main
# process (``EpiDataset.install_heavy_state``).
_BUILDER_RESULT_ATTRS = (
    "graph_mobility_weights",
    "context_neigh_table",
    "context_khop_table",
    "_graph_node_ids",
    "_target_khop_mask",
    "static_graph_adjacency",
)


@dataclass(frozen=True)
class HeavyBuildRequest:
    """What a builder process needs to build one run's mobility-dependent state."""

    config: EpiForecasterConfig
    aligned_data_path: str
    run_id: str
    target_nodes: list[int]
    context_mask: np.ndarray
    region_ids: list[str]
    num_time_steps: int
    mobility_preprocessor: MobilityPreprocessor
    compute_diagnostics: bool


@dataclass
class HeavyBuildResult:
    """A builder's output: compact tensors, optional diagnostics, timings.

    Tensors travel through shared memory (``torch.multiprocessing``), not pickle
    bytes. ``started``/``finished`` are wall-clock seconds so they compare
    across processes.
    """

    tensors: dict[str, torch.Tensor | None]
    diagnostics: dict[str, Any] | None
    phases: dict[str, float]
    pid: int
    torch_threads: int
    started: float
    finished: float


class _HeavyBuildView(EpiDataset):
    """The slice of an ``EpiDataset`` the mobility-dependent build reads.

    A builder process has no series and no dataset handle; it constructs this
    from a ``HeavyBuildRequest`` and runs the very same ``_build_mobility_state``
    methods the eager build runs, so both paths produce identical tensors.
    ``EpiDataset.__init__`` is deliberately not called.
    """

    def __init__(self, request: HeavyBuildRequest) -> None:
        self._dataset = None
        self.config = request.config
        self.run_id = request.run_id
        self.aligned_data_path = Path(request.aligned_data_path)
        self.target_nodes = request.target_nodes
        self.context_mask = torch.from_numpy(request.context_mask)
        self.num_nodes = int(self.context_mask.numel())
        self._region_ids = request.region_ids
        self._temporal_coords = list(range(request.num_time_steps))
        self.mobility_preprocessor = request.mobility_preprocessor
        self.lazy_heavy_state = True
        self.mobility_diagnostics = None
        for name in HEAVY_STATE_ATTRS:
            setattr(self, name, None)
        self._adjacency_cache = {}


def run_heavy_build(request: HeavyBuildRequest) -> HeavyBuildResult:
    """Build one run's mobility-dependent heavy state; runs in a builder process."""
    started = time.time()
    view = _HeavyBuildView(request)
    ds = EpiDataset.load_canonical_dataset(
        view.aligned_data_path,
        run_id=request.run_id,
        run_id_chunk_size=request.config.data.run_id_chunk_size,
    )
    try:
        phases = view._build_mobility_state(
            ds, None, None, compute_diagnostics=request.compute_diagnostics
        )
    finally:
        ds.close()
    return HeavyBuildResult(
        tensors={name: getattr(view, name) for name in _BUILDER_RESULT_ATTRS},
        diagnostics=view.mobility_diagnostics,
        phases=phases,
        pid=os.getpid(),
        torch_threads=torch.get_num_threads(),
        started=started,
        finished=time.time(),
    )


def init_builder_process(torch_threads: int) -> None:
    """Pin a builder process's native thread pools to ``torch_threads``.

    The environment may say ``OMP_NUM_THREADS=<all cpus>`` for the trainer; N
    builders must not each fan out over every CPU (torch intra-op, dask chunk
    reads, blosc decompression).
    """
    import dask
    from numcodecs import blosc

    torch.set_num_threads(torch_threads)
    dask.config.set(num_workers=torch_threads)
    blosc.set_nthreads(torch_threads)


def builder_warmup() -> int:
    """No-op task that makes a builder process start and import this module."""
    return os.getpid()
