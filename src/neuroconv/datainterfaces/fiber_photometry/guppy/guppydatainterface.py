import json
import re
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas
from hdmf.common import DynamicTableRegion
from pydantic import DirectoryPath, validate_call
from pynwb.base import TimeSeries
from pynwb.core import VectorData
from pynwb.event import EventsTable
from pynwb.file import NWBFile

from neuroconv.basedatainterface import BaseDataInterface
from neuroconv.tools import get_package
from neuroconv.tools.fiber_photometry import get_fiber_photometry_table
from neuroconv.tools.nwb_helpers import get_module
from neuroconv.utils import DeepDict, calculate_regular_series_rate
from neuroconv.utils.json_schema import get_base_schema

from ._legacy_results import (
    LEGACY_TABLE_SUFFIX,
    is_legacy_results_folder,
    split_legacy_event_matrix,
    split_legacy_peak_auc,
)
from .nwb_linking import resolve_acquisition_store_rows

# GuPPy derived-trace prefix -> ndx-guppy trace_type controlled value.
_PREFIX_TO_TRACE_TYPE = dict(cntrl_sig_fit="control_fit", dff="dff", z_score="z_score")
# GuPPy derived-trace prefix -> unit (deterministic from the output, not user-editable).
_PREFIX_TO_UNIT = dict(cntrl_sig_fit="n.a.", dff="a.u.", z_score="a.u.")
# GuPPy's label prefix for a spontaneous-mode event: the transients of one metric standing in for a TTL.
_TRANSIENT_EVENT_PREFIX = "transients_"
# GuPPy store-label prefix marking a behavioral covariate (e.g. 'covariate_akinesia').
_COVARIATE_PREFIX = "covariate_"
# ndx-guppy trace_type -> the column holding its mean, in both binned_metrics_<recording_site>.csv
# (per bin) and tonic_means_<recording_site>.csv (per epoch).
_TRACE_TYPE_TO_MEAN_COLUMN = dict(z_score="mean_zscore", dff="mean_dff")
# A binned-metrics column name -> the (trace_type, metric) pair it stands for. GuPPy spells the two
# families differently ('mean_zscore' but 'transient_count_z_score'), so the mapping is written out.
_BINNED_METRIC_COLUMN_TO_TRACE_TYPE_AND_METRIC = {
    "mean_zscore": ("z_score", "mean"),
    "mean_dff": ("dff", "mean"),
    "transient_count_z_score": ("z_score", "transient_count"),
    "transient_count_dff": ("dff", "transient_count"),
}
# A trial-bin label, ``bin_(<start>-<stop>)``: integer edges for "# of trials" binning, decimal for "Time (min)".
_BIN_LABEL_PATTERN = re.compile(r"bin_\((\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\)")
# The PSTH and cross-correlation columns that are not trials: the x-axis and the across-trial summary.
_PSTH_NON_TRIAL_COLUMNS = ("timestamps", "mean", "err")
# The two registry tables every GuPPy product references. The recording sites table is shared with
# ``GuppyConverter``, which may author it instead of this interface.
_RECORDING_SITES_TABLE_NAME = "recording_sites"
_RECORDING_SITES_TABLE_DESCRIPTION = "GuPPy recording sites (one row per recording site)."
_EVENTS_TABLE_NAME = "events"
_EVENTS_TABLE_DESCRIPTION = "GuPPy behavioral events (one row per event GuPPy aligned to)."
# Default name of the core EventsTable this interface writes GuPPy's own analyzed onsets into.
_ANALYZED_EVENTS_TABLE_NAME = "GuppyEvents"


class GuppyInterface(BaseDataInterface):
    """
    Data Interface for converting GuPPy (Guided Photometry Analysis in Python) processed outputs.

    This interface writes the derived products that GuPPy computes as dedicated ``ndx-guppy`` neurodata types:

    * control-fit / ΔF/F / z-score traces
    * transient peaks and their per-(recording_site, trace_type) summary
    * peri-event PSTHs and peak / AUC summaries, including those GuPPy's spontaneous mode aligned to its
      own detected transients instead of to external TTLs
    * recording-site-pair cross-correlations
    * bootstrap significance of the PSTHs, where that optional GuPPy step was run
    * whole-session time-binned metrics, and the behavioral covariates binned onto and correlated
      against them, where those optional GuPPy steps were run
    * per-epoch tonic means, where GuPPy's optional tonic analysis was run

    plus the GuPPy parameters (``GuppyParameters``), the ``GuppyValidSignalIntervals`` object, and the two
    registry tables (``GuppyRecordingSitesTable``, ``GuppyEventsTable``) that give each recording_site and
    event a single structured identity referenced by every product.

    GuPPy writes its results tables as CSV; the ``.h5`` tables of a run from before that change are read
    as well.

    :meth:`add_to_nwbfile` takes **no linkage arguments** -- it writes only what the GuPPy output defines.
    The events registry's ``events`` DynamicTableRegion references an ``EventsTable`` of GuPPy's own
    analyzed onsets, written into ``nwbfile.events``, so every peri-event product reaches the
    occurrences it was built from however this interface is run.

    The recording sites registry carries the one outward link the GuPPy output cannot supply itself,
    ``fiber_photometry_table_region`` into the acquisition ``FiberPhotometryTable``. How much of that
    can be filled in depends on what the ``NWBFile`` already holds when this runs:

    * **A converter authored the registry.** ``GuppyConverter`` owns the acquisition interfaces for a
      session being converted from raw, so it builds the recording sites registry itself, in full,
      before this interface runs; it is reused as it stands.
    * **The NWBFile already holds the acquisition.** A session GuPPy processed out of an existing NWB
      file is converted by handing that file here: GuPPy's ``storesList.csv`` store ids were derived
      from its contents, so they address its response series directly and the registry is built linked
      into the table already there. Nothing is copied or rewritten.
    * **Neither**, or only some of GuPPy's stores address the file. The registry is built in its
      minimal link-free form -- one row per recording site, name only -- since the interface has no
      acquisition provenance to invent, and a partial resolution is reported as a warning naming the
      stores that did not resolve.

    A converter reaches the parsed identifiers it needs to build that registry itself, and to keep its
    raw events to the stores GuPPy processed, through the :attr:`recording_sites`,
    :attr:`acquisition_recording_site_to_store_ids`, and :attr:`event_store_to_event_name` read-only views.
    :attr:`recording_site_to_store_ids` retains the complete mapping from ``storesList.csv``.

    All products are placed in a ``ProcessingModule`` named ``guppy``.
    """

    keywords = ("fiber photometry", "GuPPy", "processed")
    display_name = "Guppy"
    info = "Data Interface for converting fiber photometry data processed by GuPPy."
    associated_suffixes = ("hdf5", "csv", "h5", "json")

    _DERIVED_TRACE_PREFIXES = ("cntrl_sig_fit", "dff", "z_score")
    _TRANSIENT_FEATURES = ("z_score", "dff")

    @validate_call
    def __init__(
        self,
        folder_path: DirectoryPath,
        *,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Initialize the GuppyInterface.

        Parameters
        ----------
        folder_path : DirectoryPath
            Path to the GuPPy output folder (the ``<session>_output_<N>`` directory containing
            ``storesList.csv``, the per-recording_site derived ``.hdf5`` files, and the
            ``GuPPyParamtersUsed.json`` provenance file). GuPPy always writes
            ``GuPPyParamtersUsed.json`` into this folder, so it is discovered automatically; if
            it is missing the folder is not a valid GuPPy output and construction fails.
        metadata_key : str, optional
            Key under ``metadata["FiberPhotometry"]["Guppy"]`` that scopes everything this interface
            writes, so two GuPPy interfaces in one conversion do not collide. Defaults to the GuPPy
            output folder's name, which is unique per output.
        verbose : bool, optional
            Whether to print status messages, default = False.
        """
        super().__init__(
            folder_path=folder_path,
            verbose=verbose,
        )

        folder_path = Path(folder_path)
        self.metadata_key = metadata_key if metadata_key is not None else folder_path.name
        stores_list_path = folder_path / "storesList.csv"
        assert (
            stores_list_path.is_file()
        ), f"storesList.csv not found in {folder_path}; this does not look like a GuPPy output folder."

        recording_sites = self._discover_recording_sites(stores_list_path)
        assert len(recording_sites) > 0, (
            f"No recording_sites discovered in {stores_list_path}. Expected store labels matching "
            f"'signal_<R>' (with optional matching 'control_<R>')."
        )
        recording_site_to_store_ids = self._discover_recording_site_to_store_ids(stores_list_path)
        event_store_to_event_name = self._discover_event_store_to_event_name(stores_list_path)
        covariate_to_store_id = self._discover_covariates(stores_list_path)
        event_names = sorted(set(event_store_to_event_name.values()))

        traces_by_recording_site = {
            recording_site: [
                prefix
                for prefix in self._DERIVED_TRACE_PREFIXES
                if (folder_path / f"{prefix}_{recording_site}.hdf5").is_file()
            ]
            for recording_site in recording_sites
        }
        transients_by_recording_site = {
            recording_site: [
                feature
                for feature in self._TRANSIENT_FEATURES
                if (folder_path / f"transientsOccurrences_{feature}_{recording_site}.csv").is_file()
            ]
            for recording_site in recording_sites
        }

        parameters_file_path = folder_path / "GuPPyParamtersUsed.json"
        assert (
            parameters_file_path.is_file()
        ), f"GuPPyParamtersUsed.json not found in {folder_path}; this does not look like a GuPPy output folder."
        with open(parameters_file_path, "r", encoding="utf-8") as parameters_file:
            guppy_parameters = json.load(parameters_file)

        transient_events = self._discover_transient_events(
            folder_path=folder_path,
            recording_sites=recording_sites,
            transients_by_recording_site=transients_by_recording_site,
        )
        # Spontaneous-mode events are events as far as every peri-event product is concerned, so the
        # products are discovered over both kinds. The registry rows differ (see the events table writer).
        transient_event_names = sorted({event_name for event_name, _ in transient_events})
        product_event_names = event_names + transient_event_names

        table_suffix = LEGACY_TABLE_SUFFIX if is_legacy_results_folder(folder_path) else ".csv"
        cross_correlations = self._discover_cross_correlations(
            folder_path=folder_path, recording_sites=recording_sites, table_suffix=table_suffix
        )
        psths = self._discover_psths(
            folder_path=folder_path,
            event_names=product_event_names,
            recording_sites=recording_sites,
            table_suffix=table_suffix,
        )
        peak_aucs = self._discover_peak_aucs(
            folder_path=folder_path,
            event_names=product_event_names,
            recording_sites=recording_sites,
            table_suffix=table_suffix,
        )
        psth_significance = self._discover_psth_significance(
            folder_path=folder_path,
            event_names=product_event_names,
            recording_sites=recording_sites,
            table_suffix=table_suffix,
        )
        valid_signal_intervals_by_recording_site = self._discover_valid_signal_intervals(
            folder_path=folder_path, recording_sites=recording_sites
        )
        binned_tables_by_recording_site = self._discover_binned_tables(
            folder_path=folder_path, recording_sites=recording_sites, table_suffix=table_suffix
        )
        tonic_epochs_by_recording_site = self._discover_tonic_epochs(
            folder_path=folder_path, recording_sites=recording_sites, table_suffix=table_suffix
        )
        analyzed_event_onsets = self._discover_analyzed_event_onsets(
            folder_path=folder_path, event_names=event_names, recording_sites=recording_sites
        )
        remove_artifacts_flag = guppy_parameters.get("removeArtifacts")
        if remove_artifacts_flag is True and not valid_signal_intervals_by_recording_site:
            warnings.warn(
                "GuPPy parameters specify removeArtifacts=True but no coordsForPreProcessing_<recording_site>.npy "
                "files were found; valid_signal_intervals will not be written.",
                UserWarning,
            )
        elif remove_artifacts_flag is False and valid_signal_intervals_by_recording_site:
            warnings.warn(
                "GuPPy parameters specify removeArtifacts=False but coordsForPreProcessing_<recording_site>.npy "
                "files were found; valid_signal_intervals will be written from the .npy files.",
                UserWarning,
            )

        self._folder_path = folder_path
        self._table_suffix = table_suffix
        self._recording_sites = recording_sites
        self._recording_site_to_store_ids = recording_site_to_store_ids
        self._event_store_to_event_name = event_store_to_event_name
        self._event_names = event_names
        self._traces_by_recording_site = traces_by_recording_site
        self._transients_by_recording_site = transients_by_recording_site
        self._cross_correlations = cross_correlations
        self._psths = psths
        self._peak_aucs = peak_aucs
        self._psth_significance = psth_significance
        self._valid_signal_intervals_by_recording_site = valid_signal_intervals_by_recording_site
        self._covariate_to_store_id = covariate_to_store_id
        self._binned_tables_by_recording_site = binned_tables_by_recording_site
        self._tonic_epochs_by_recording_site = tonic_epochs_by_recording_site
        self._analyzed_event_onsets = analyzed_event_onsets
        self._transient_events = transient_events
        self._transient_event_names = transient_event_names
        self._product_event_names = product_event_names
        self._guppy_parameters = guppy_parameters

    # ------------------------------------------------------------------ #
    # Read-only views of the parsed GuPPy identifiers, for a converter that owns the acquisition and
    # raw events interfaces and needs to name what GuPPy processed.
    # ------------------------------------------------------------------ #
    @property
    def recording_sites(self) -> list[str]:
        """The discovered recording-site names, in the canonical GuppyRecordingSitesTable row order."""
        return list(self._recording_sites)

    @property
    def event_names(self) -> list[str]:
        """The discovered event names, in the canonical GuppyEventsTable row order."""
        return list(self._event_names)

    @property
    def analyzed_event_onsets(self) -> dict[str, np.ndarray]:
        """The onsets GuPPy kept for each event, keyed by event name.

        These are the onsets GuPPy built trials around, which are what every peri-event product covers:
        an occurrence the raw acquisition recorded but GuPPy discarded is not here.
        """
        return {event_name: onsets.copy() for event_name, onsets in self._analyzed_event_onsets.items()}

    @property
    def recording_site_to_store_ids(self) -> dict[str, dict[str, str]]:
        """``{recording_site: {"signal": <store_id>, "control": <store_id>}}`` from storesList.csv."""
        return {recording_site: dict(stores) for recording_site, stores in self._recording_site_to_store_ids.items()}

    @property
    def acquisition_recording_site_to_store_ids(self) -> dict[str, dict[str, str]]:
        """Return the recorded stores, omitting controls synthesized by GuPPy."""
        stores_by_site = self.recording_site_to_store_ids
        if self._guppy_parameters.get("isosbestic_control") is False:
            for stores in stores_by_site.values():
                control = stores.get("control")
                if control is not None and re.fullmatch(r"cntrl\d+", control):
                    del stores["control"]
        return stores_by_site

    @property
    def event_store_to_event_name(self) -> dict[str, str]:
        """``{store_id: event_name}`` for the behavioral event stores listed in storesList.csv.

        A converter that also writes the raw acquisition's events needs this to keep exactly the
        stores GuPPy processed and give each the human-readable name recorded there (e.g. the
        ``PrtR`` store becomes the ``port_entries`` event type).
        """
        return dict(self._event_store_to_event_name)

    @staticmethod
    def _discover_recording_sites(stores_list_path: Path) -> list[str]:
        rows = stores_list_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(rows) >= 2, f"storesList.csv at {stores_list_path} must have at least two rows."
        store_labels = [name.strip() for name in rows[1].split(",")]
        return [name[len("signal_") :] for name in store_labels if name.startswith("signal_")]

    @staticmethod
    def _discover_recording_site_to_store_ids(stores_list_path: Path) -> dict[str, dict[str, str]]:
        """Return ``{recording_site: {"signal": <store>, "control": <store>}}`` from ``storesList.csv``.

        Row 0 of ``storesList.csv`` holds the acquisition store ids (e.g. ``Dv2A``) and row 1 holds
        the matching GuPPy store labels (e.g. ``signal_dms``). This mapping is the join key a
        converter uses to link GuPPy recording_sites to acquisition fiber-photometry table rows. Only the
        ``signal_<recording_site>`` and ``control_<recording_site>`` stores participate; behavioral stores
        (``port_entries``, nose pokes, ...) are ignored.
        """
        rows = stores_list_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(rows) >= 2, f"storesList.csv at {stores_list_path} must have at least two rows."
        store_ids = [name.strip() for name in rows[0].split(",")]
        store_labels = [name.strip() for name in rows[1].split(",")]
        assert len(store_ids) == len(store_labels), (
            f"storesList.csv at {stores_list_path} has mismatched row lengths: "
            f"{len(store_ids)} store ids vs {len(store_labels)} store labels."
        )
        recording_site_to_store_ids: dict[str, dict[str, str]] = {}
        for store_id, store_label in zip(store_ids, store_labels):
            for kind in ("signal", "control"):
                prefix = f"{kind}_"
                if store_label.startswith(prefix):
                    recording_site = store_label[len(prefix) :]
                    recording_site_to_store_ids.setdefault(recording_site, {})[kind] = store_id
        return recording_site_to_store_ids

    @staticmethod
    def _discover_event_store_to_event_name(stores_list_path: Path) -> dict[str, str]:
        """Return ``{store_id: event_name}`` for the behavioral event stores in ``storesList.csv``.

        Row 0 of ``storesList.csv`` holds the acquisition store ids (e.g. ``PrtN``) and row 1 the
        matching GuPPy store labels (e.g. ``port_entries``). The ``signal_<recording_site>`` and
        ``control_<recording_site>`` stores are the fiber photometry channels; every *other* store in the
        list is a behavioral event GuPPy processed (e.g. ``PrtN`` -> ``port_entries``,
        ``LNRW`` -> ``rewarded_nose_pokes``). Stores present in the TDT tank but absent from
        ``storesList.csv`` were not used by GuPPy and are excluded.
        """
        rows = stores_list_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(rows) >= 2, f"storesList.csv at {stores_list_path} must have at least two rows."
        store_ids = [name.strip() for name in rows[0].split(",")]
        store_labels = [name.strip() for name in rows[1].split(",")]
        assert len(store_ids) == len(store_labels), (
            f"storesList.csv at {stores_list_path} has mismatched row lengths: "
            f"{len(store_ids)} store ids vs {len(store_labels)} store labels."
        )
        event_store_to_event_name: dict[str, str] = {}
        for store_id, store_label in zip(store_ids, store_labels):
            if store_label.startswith(("signal_", "control_", _COVARIATE_PREFIX)):
                continue
            event_store_to_event_name[store_id] = store_label
        return event_store_to_event_name

    @staticmethod
    def _discover_covariates(stores_list_path: Path) -> dict[str, str]:
        """Return ``{covariate_name: store_id}`` for the behavioral covariate stores in ``storesList.csv``.

        A behavioral covariate is a continuous variable scored outside the rig, labeled
        ``covariate_<name>`` in row 1 (e.g. ``covariate_akinesia`` -> ``akinesia``). GuPPy writes its
        scored values into the run folder under the row-0 store id, so the mapping is what reaches them.
        """
        rows = stores_list_path.read_text(encoding="utf-8").strip().splitlines()
        store_ids = [name.strip() for name in rows[0].split(",")]
        store_labels = [name.strip() for name in rows[1].split(",")]
        return {
            store_label[len(_COVARIATE_PREFIX) :]: store_id
            for store_id, store_label in zip(store_ids, store_labels)
            if store_label.startswith(_COVARIATE_PREFIX)
        }

    @classmethod
    def _discover_cross_correlations(
        cls, folder_path: Path, recording_sites: list[str], table_suffix: str
    ) -> list[dict]:
        cross_correlation_folder = folder_path / "cross_correlation_output"
        if not cross_correlation_folder.is_dir():
            return []

        entries = []
        for cross_correlation_path in sorted(cross_correlation_folder.glob(f"corr_*{table_suffix}")):
            stem = cross_correlation_path.stem
            assert stem.startswith("corr_"), f"Unexpected cross-correlation filename: {cross_correlation_path.name}."
            remainder = stem[len("corr_") :]

            recording_site_2 = next(
                (recording_site for recording_site in recording_sites if remainder.endswith(f"_{recording_site}")), None
            )
            assert recording_site_2 is not None, (
                f"Could not parse target recording_site from {cross_correlation_path.name}; "
                f"expected suffix '_<recording_site>' with recording_site in {recording_sites}."
            )
            remainder = remainder[: -len(f"_{recording_site_2}")]

            recording_site_1 = next(
                (recording_site for recording_site in recording_sites if remainder.endswith(f"_{recording_site}")), None
            )
            assert recording_site_1 is not None, (
                f"Could not parse reference recording_site from {cross_correlation_path.name}; "
                f"expected suffix '_<recording_site>' with recording_site in {recording_sites}."
            )
            remainder = remainder[: -len(f"_{recording_site_1}")]

            feature = next((feat for feat in cls._TRANSIENT_FEATURES if remainder.endswith(f"_{feat}")), None)
            assert feature is not None, (
                f"Could not parse feature from {cross_correlation_path.name}; "
                f"expected suffix '_<feature>' with feature in {cls._TRANSIENT_FEATURES}."
            )
            event = remainder[: -len(f"_{feature}")]
            assert event, f"Could not parse event name from {cross_correlation_path.name}."

            entries.append(
                dict(
                    path=cross_correlation_path,
                    binned_path=cls._binned_path(cross_correlation_path),
                    event=event,
                    feature=feature,
                    recording_site_1=recording_site_1,
                    recording_site_2=recording_site_2,
                )
            )
        return entries

    @classmethod
    def _discover_psths(
        cls, folder_path: Path, event_names: list[str], recording_sites: list[str], table_suffix: str
    ) -> list[dict]:
        """Discover GuPPy peri-event PSTH files for each (event, recording_site, feature).

        GuPPy names PSTH files ``<event>_<recording_site>_<feature>_<recording_site><table_suffix>`` (baseline-corrected)
        and ``<event>_<recording_site>_baselineUncorrected_<feature>_<recording_site><table_suffix>`` (uncorrected),
        where ``table_suffix`` is ``.csv``, or ``.h5`` for a run from before GuPPy wrote CSV. Expected names
        are constructed from the discovered events/recording_sites/features and checked on disk, which avoids
        fragile filename parsing (event and recording_site names both contain underscores).
        """
        entries = []
        for event in event_names:
            for recording_site in recording_sites:
                for feature in cls._TRANSIENT_FEATURES:
                    corrected = folder_path / f"{event}_{recording_site}_{feature}_{recording_site}{table_suffix}"
                    if corrected.is_file():
                        entries.append(
                            dict(
                                path=corrected,
                                binned_path=cls._binned_path(corrected),
                                event=event,
                                recording_site=recording_site,
                                feature=feature,
                                baseline_corrected=True,
                            )
                        )
                    uncorrected = (
                        folder_path
                        / f"{event}_{recording_site}_baselineUncorrected_{feature}_{recording_site}{table_suffix}"
                    )
                    if uncorrected.is_file():
                        entries.append(
                            dict(
                                path=uncorrected,
                                binned_path=cls._binned_path(uncorrected),
                                event=event,
                                recording_site=recording_site,
                                feature=feature,
                                baseline_corrected=False,
                            )
                        )
        return entries

    @classmethod
    def _discover_peak_aucs(
        cls, folder_path: Path, event_names: list[str], recording_sites: list[str], table_suffix: str
    ) -> list[dict]:
        """Discover GuPPy peak/AUC files (``peak_AUC_<event>_<recording_site>_<feature>_<recording_site><table_suffix>``)."""
        entries = []
        for event in event_names:
            for recording_site in recording_sites:
                for feature in cls._TRANSIENT_FEATURES:
                    path = folder_path / f"peak_AUC_{event}_{recording_site}_{feature}_{recording_site}{table_suffix}"
                    if path.is_file():
                        entries.append(
                            dict(
                                path=path,
                                binned_path=cls._binned_path(path),
                                event=event,
                                recording_site=recording_site,
                                feature=feature,
                            )
                        )
        return entries

    @staticmethod
    def _binned_path(path: Path) -> Path | None:
        """Return the ``binned_`` companion GuPPy writes beside a PSTH-shaped table when it bins trials, or None."""
        binned_path = path.with_name(f"binned_{path.name}")
        return binned_path if binned_path.is_file() else None

    @classmethod
    def _discover_psth_significance(
        cls, folder_path: Path, event_names: list[str], recording_sites: list[str], table_suffix: str
    ) -> list[dict]:
        """Discover GuPPy PSTH significance files, absent unless the optional step ran.

        GuPPy writes one table per comparison into ``psth_significance_output/``, named
        ``significance_<event>_<recording_site>_<feature>_<recording_site><table_suffix>`` for a test against zero
        and ``significance_<event_a>_vs_<event_b>_<recording_site>_<feature>_<recording_site><table_suffix>`` for a
        comparison between two events. Expected names are constructed and checked on disk rather than
        parsed, for the same reason the PSTHs are: event and recording_site names both contain
        underscores, so ``_vs_`` is not a safe delimiter.

        Every event is tested against zero; the pairs are whichever the user named, so both directions
        are looked for. A comparison whose event has fewer than three trials is skipped by GuPPy rather
        than written, so the entries here are a subset of the PSTHs'.
        """
        directory = folder_path / "psth_significance_output"
        if not directory.is_dir():
            return []

        entries = []
        for recording_site in recording_sites:
            for feature in cls._TRANSIENT_FEATURES:
                suffix = f"{recording_site}_{feature}_{recording_site}{table_suffix}"
                for event in event_names:
                    path = directory / f"significance_{event}_{suffix}"
                    if path.is_file():
                        entries.append(
                            dict(
                                path=path,
                                event=event,
                                event_b=None,
                                recording_site=recording_site,
                                feature=feature,
                                paired=False,
                            )
                        )
                for event_a in event_names:
                    for event_b in event_names:
                        if event_a == event_b:
                            continue
                        path = directory / f"significance_{event_a}_vs_{event_b}_{suffix}"
                        if path.is_file():
                            entries.append(
                                dict(
                                    path=path,
                                    event=event_a,
                                    event_b=event_b,
                                    recording_site=recording_site,
                                    feature=feature,
                                    paired=True,
                                )
                            )
        return entries

    @classmethod
    def _discover_valid_signal_intervals(cls, folder_path: Path, recording_sites: list[str]) -> dict[str, np.ndarray]:
        """Return ``{recording_site: intervals_array}`` for each recording_site with a coords file.

        ``intervals_array`` has shape ``(N, 2)`` with columns
        ``[start_in_seconds, stop_in_seconds]``. These are the intervals that GuPPy
        kept (not the artifacts), per the format in
        ``coordsForPreProcessing_<recording_site>.npy``.
        """
        result = {}
        for recording_site in recording_sites:
            path = folder_path / f"coordsForPreProcessing_{recording_site}.npy"
            if not path.is_file():
                continue
            coords = np.load(path)
            time_values = coords[:, 0]
            assert (
                time_values.shape[0] % 2 == 0
            ), f"Expected even number of coordinates in {path}, got {time_values.shape[0]}."
            result[recording_site] = time_values.reshape(-1, 2)
        return result

    @classmethod
    def _discover_transient_events(
        cls, folder_path: Path, recording_sites: list[str], transients_by_recording_site: dict[str, list[str]]
    ) -> dict[tuple[str, str], np.ndarray]:
        """Return ``{(event_name, recording_site): onsets}`` for GuPPy's spontaneous-mode events.

        In spontaneous mode GuPPy stands its own detected transients in for external TTLs, writing each
        recording site's transient times to ``transients_<metric>_<recording_site>.hdf5`` under key ``ts``
        -- the shape of a corrected event file -- and building PSTHs and peak/AUC summaries around them.
        The labels never reach ``storesList.csv``, so the events are discovered from those files.

        Unlike a behavioral event, a transient train is *per recording site*: each site detects its own
        transients. And like any other event, the onsets here are the ones that survived trial rejection,
        so they are a subset of the detected transients in ``transientsOccurrences_<metric>_<recording_site>.csv``.
        """
        transient_events = {}
        for recording_site in recording_sites:
            for feature in transients_by_recording_site[recording_site]:
                event_name = _TRANSIENT_EVENT_PREFIX + feature
                onsets_path = folder_path / f"{event_name}_{recording_site}.hdf5"
                if not onsets_path.is_file():
                    continue
                with h5py.File(onsets_path, "r") as onsets_file:
                    transient_events[(event_name, recording_site)] = np.asarray(onsets_file["ts"][:], dtype=np.float64)
        return transient_events

    @classmethod
    def _discover_binned_tables(
        cls, folder_path: Path, recording_sites: list[str], table_suffix: str
    ) -> dict[str, dict]:
        """Return ``{recording_site: {"metrics": ..., "covariates": ..., "correlations": ...}}``.

        GuPPy's optional whole-session binning writes ``binned_metrics_<recording_site>.csv``: one row per
        fixed-width bin, indexed by bin number in its ``bin`` column, with ``bin_start``, ``bin_end``, ``n_samples``,
        ``mean_zscore``, ``mean_dff`` and a ``transient_count_<metric>`` column per metric the transient
        detector ran on. When the session also carries a behavioral covariate, two more tables are written
        on the same bins: ``binned_covariates_<recording_site>.csv`` (``bin_start``, ``bin_end``, a
        ``<covariate>`` mean column and an ``n_samples_<covariate>`` column per covariate) and
        ``covariate_correlations_<recording_site>.csv`` (one row per (metric, covariate) pair, indexed by
        its ``pair`` column, with ``metric``, ``covariate``, ``pearson_r``, ``spearman_rho`` and ``n_bins``).

        A run from before GuPPy wrote CSV writes the same tables as ``.h5`` files. The covariate tables are
        computed from the metrics table's own bins, so they never appear without it.
        """
        result: dict[str, dict] = {}
        for recording_site in recording_sites:
            metrics_path = folder_path / f"binned_metrics_{recording_site}{table_suffix}"
            covariates_path = folder_path / f"binned_covariates_{recording_site}{table_suffix}"
            correlations_path = folder_path / f"covariate_correlations_{recording_site}{table_suffix}"
            if not metrics_path.is_file():
                assert not covariates_path.is_file() and not correlations_path.is_file(), (
                    f"{folder_path} holds covariate tables for recording site '{recording_site}' but no "
                    f"{metrics_path.name}; GuPPy bins a covariate onto the bins of that table, so it "
                    f"cannot be missing."
                )
                continue
            assert covariates_path.is_file() == correlations_path.is_file(), (
                f"GuPPy writes {covariates_path.name} and {correlations_path.name} together, but only one "
                f"of them is in {folder_path}; the covariate outputs for recording site "
                f"'{recording_site}' are incomplete."
            )
            tables = dict(metrics=cls._read_table(metrics_path, index_col="bin"), covariates=None, correlations=None)
            if covariates_path.is_file():
                tables["covariates"] = cls._read_table(covariates_path, index_col="bin")
                tables["correlations"] = cls._read_table(
                    correlations_path, index_col="pair", dtype=dict(metric=str, covariate=str)
                )
            result[recording_site] = tables
        return result

    @classmethod
    def _discover_tonic_epochs(
        cls, folder_path: Path, recording_sites: list[str], table_suffix: str
    ) -> dict[str, pandas.DataFrame]:
        """Return ``{recording_site: epochs_dataframe}`` for each recording_site with tonic outputs.

        GuPPy's optional tonic analysis writes a recording site's epoch windows to
        ``tonic_epochs_<recording_site>.csv`` (columns ``label``, ``start``, ``end``, in seconds on the
        emitted timebase) and the mean of each trace over each window to ``tonic_means_<recording_site>.csv``
        (indexed by the epoch label in its ``epoch`` column, columns ``mean_zscore`` and ``mean_dff``), or to
        ``tonic_<recording_site>.h5`` for a run from before GuPPy wrote CSV. The two are written and deleted together, so a site with one and not the other is
        an incomplete output rather than a site without tonic analysis.

        ``epochs_dataframe`` is the join of the two on the epoch label, with columns ``label``,
        ``start``, ``end``, ``mean_zscore``, ``mean_dff``, in the order the windows were defined.
        """
        result = {}
        for recording_site in recording_sites:
            epochs_path = folder_path / f"tonic_epochs_{recording_site}.csv"
            if table_suffix == LEGACY_TABLE_SUFFIX:
                means_path = folder_path / f"tonic_{recording_site}{table_suffix}"
            else:
                means_path = folder_path / f"tonic_means_{recording_site}{table_suffix}"
            if not epochs_path.is_file() and not means_path.is_file():
                continue
            assert epochs_path.is_file() and means_path.is_file(), (
                f"GuPPy writes {epochs_path.name} and {means_path.name} together, but only one of them is in "
                f"{folder_path}; the tonic outputs for recording site '{recording_site}' are incomplete."
            )
            epochs = pandas.read_csv(epochs_path, dtype=dict(label=str))
            means = cls._read_table(means_path, index_col="epoch", dtype=dict(epoch=str))
            assert list(epochs["label"]) == list(means.index), (
                f"The epoch labels in {epochs_path.name} ({list(epochs['label'])}) do not match those in "
                f"{means_path.name} ({list(means.index)}) for recording site '{recording_site}'."
            )
            result[recording_site] = epochs.join(means.reset_index(drop=True))
        return result

    def _read_covariate_series(self) -> dict[str, dict[str, np.ndarray]]:
        """Return ``{covariate_name: {"timestamps": ..., "values": ...}}`` for each labeled covariate.

        Step 2 carries a covariate into the run folder as an ordinary store, ``<store_id>.hdf5`` with
        ``timestamps`` and ``data`` datasets, and leaves the scored values untouched.
        """
        covariate_series = {}
        for covariate_name, store_id in self._covariate_to_store_id.items():
            store_path = self._folder_path / f"{store_id}.hdf5"
            assert store_path.is_file(), (
                f"{store_path.name} not found in {self._folder_path}; storesList.csv labels store "
                f"'{store_id}' as the covariate '{covariate_name}', so its scored values should be here."
            )
            with h5py.File(store_path, "r") as store_file:
                covariate_series[covariate_name] = dict(
                    timestamps=np.asarray(store_file["timestamps"][:], dtype=np.float64),
                    values=np.asarray(store_file["data"][:], dtype=np.float64),
                )
        return covariate_series

    @staticmethod
    def _discover_analyzed_event_onsets(
        folder_path: Path, event_names: list[str], recording_sites: list[str]
    ) -> dict[str, np.ndarray]:
        """Read the onsets GuPPy kept for each event from ``<event>_<recording_site>.hdf5``.

        GuPPy does not build a trial for every occurrence of an event: it drops an onset that falls
        earlier than ``abs(baselineCorrectionStart)`` into the recording, and the later of any pair
        closer together than ``timeInterval``. The survivors are what every peri-event product is built
        from, so they are what the events registry should reference.

        The file is written per event per recording site during preprocessing and rewritten with the
        survivors when PSTHs are computed, so its contents are the right answer either way.
        """
        analyzed_event_onsets = {}
        for event_name in event_names:
            onsets_by_recording_site = {}
            for recording_site in recording_sites:
                onsets_path = folder_path / f"{event_name}_{recording_site}.hdf5"
                assert onsets_path.is_file(), (
                    f"{onsets_path.name} not found in {folder_path}; GuPPy writes one per event per "
                    f"recording site, so this does not look like a complete GuPPy output folder."
                )
                with h5py.File(onsets_path, "r") as onsets_file:
                    onsets_by_recording_site[recording_site] = np.asarray(onsets_file["ts"][:], dtype=np.float64)

            first_recording_site = recording_sites[0]
            reference_onsets = onsets_by_recording_site[first_recording_site]
            for recording_site, onsets in onsets_by_recording_site.items():
                assert np.array_equal(onsets, reference_onsets), (
                    f"GuPPy kept different onsets for event '{event_name}' on recording sites "
                    f"'{first_recording_site}' ({reference_onsets.size}) and '{recording_site}' "
                    f"({onsets.size}). GuppyEventsTable has one row per event and cannot represent a "
                    f"per-recording-site onset list."
                )
            analyzed_event_onsets[event_name] = reference_onsets
        return analyzed_event_onsets

    def _read_time_correction(self, recording_site: str) -> dict:
        time_correction_path = self._folder_path / f"timeCorrection_{recording_site}.hdf5"
        assert time_correction_path.is_file(), f"Missing {time_correction_path} for recording_site '{recording_site}'."
        with h5py.File(time_correction_path, "r") as f:
            return dict(
                timestamps=f["timestampNew"][:],
                sampling_rate=float(f["sampling_rate"][0]),
            )

    def _bin_basis(self) -> str:
        """Whether GuPPy PSTH/cross-correlation bins are defined over 'trials' or 'time'."""
        use_time_or_trials = self._guppy_parameters.get("use_time_or_trials")
        if isinstance(use_time_or_trials, str) and use_time_or_trials.strip().lower().startswith("time"):
            return "time"
        return "trials"

    def _guppy_parameters_kwargs(self) -> dict:
        """Map ``GuPPyParamtersUsed.json`` keys onto ``GuppyParameters`` constructor kwargs."""
        parameters = self._guppy_parameters
        text_keys = dict(
            guppy_version="guppy_version",
            zscore_method="zscore_method",
            artifactsRemovalMethod="artifacts_removal_method",
        )
        bool_keys = dict(
            isosbestic_control="isosbestic_control",
            removeArtifacts="remove_artifacts",
            useTransientsAsEvents="use_transients_as_events",
            computeBinnedMetrics="compute_binned_metrics",
            computePsthSignificance="compute_psth_significance",
        )
        int_keys = dict(bin_psth_trials="bin_psth_trials", psthBootstrapResamples="psth_bootstrap_resamples")
        float_keys = dict(
            baselineWindowStart="baseline_window_start",
            baselineWindowEnd="baseline_window_end",
            filter_window="filter_window",
            transientsThresh="transients_thresh",
            highAmpFilt="high_amp_filt",
            moving_window="moving_window",
            nSecPrev="n_sec_prev",
            nSecPost="n_sec_post",
            timeInterval="time_interval",
            baselineCorrectionStart="baseline_correction_start",
            baselineCorrectionEnd="baseline_correction_end",
            binnedMetricsWidth="binned_metrics_width",
            psthSignificanceAlpha="psth_significance_alpha",
        )

        kwargs = dict(name="guppy_parameters")
        for json_key, attribute in text_keys.items():
            if parameters.get(json_key) is not None:
                kwargs[attribute] = str(parameters[json_key])
        for json_key, attribute in bool_keys.items():
            if parameters.get(json_key) is not None:
                kwargs[attribute] = bool(parameters[json_key])
        for json_key, attribute in int_keys.items():
            if parameters.get(json_key) is not None:
                kwargs[attribute] = int(parameters[json_key])
        for json_key, attribute in float_keys.items():
            if parameters.get(json_key) is not None:
                kwargs[attribute] = float(parameters[json_key])
        # The comparison table is stored as two parallel lists and starts with one blank row, so a
        # session that ran only the tests against zero leaves nothing to record. These are the pairs
        # that were *requested*: one whose event had too few trials is skipped and appears in no product.
        comparison_events_a = parameters.get("psthComparisonsA") or []
        comparison_events_b = parameters.get("psthComparisonsB") or []
        requested_pairs = [
            (event_a.strip(), event_b.strip())
            for event_a, event_b in zip(comparison_events_a, comparison_events_b)
            # A blank row reaches the JSON as either "" or NaN, depending on how it was cleared.
            if isinstance(event_a, str) and isinstance(event_b, str) and event_a.strip() and event_b.strip()
        ]
        if requested_pairs:
            kwargs["psth_comparison_events_a"] = [event_a for event_a, _ in requested_pairs]
            kwargs["psth_comparison_events_b"] = [event_b for _, event_b in requested_pairs]
        # GuPPy pads peak_startPoint/peak_endPoint to a fixed length with NaN; keep only the real windows.
        if parameters.get("peak_startPoint") is not None:
            start_points = np.asarray(parameters["peak_startPoint"], dtype=np.float64)
            end_points = np.asarray(parameters["peak_endPoint"], dtype=np.float64)
            valid = ~np.isnan(start_points)
            kwargs["peak_start_points"] = start_points[valid]
            kwargs["peak_end_points"] = end_points[valid]
        return kwargs

    def _peak_windows(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the real (non-NaN-padded) peak window start/stop arrays from the parameters."""
        start_points = np.asarray(self._guppy_parameters.get("peak_startPoint"), dtype=np.float64)
        end_points = np.asarray(self._guppy_parameters.get("peak_endPoint"), dtype=np.float64)
        valid = ~np.isnan(start_points)
        return start_points[valid], end_points[valid]

    # ------------------------------------------------------------------ #
    # Object-name / metadata-key builders, shared by get_metadata and add_to_nwbfile.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _trace_name(recording_site: str, prefix: str) -> str:
        return f"{prefix}_{recording_site}"

    @staticmethod
    def _transients_name(recording_site: str, feature: str) -> str:
        return f"transients_{recording_site}_{feature}"

    @staticmethod
    def _cross_correlation_name(feature: str, recording_site_1: str, recording_site_2: str) -> str:
        return f"cross_correlation_{feature}_{recording_site_1}_{recording_site_2}"

    @staticmethod
    def _psth_name(recording_site: str, feature: str, baseline_corrected: bool) -> str:
        suffix = "" if baseline_corrected else "_baseline_uncorrected"
        return f"psth_{recording_site}_{feature}{suffix}"

    @staticmethod
    def _peak_auc_name(recording_site: str, feature: str) -> str:
        return f"peak_auc_{recording_site}_{feature}"

    @staticmethod
    def _psth_significance_name(recording_site: str, feature: str, paired: bool) -> str:
        kind = "significance_paired" if paired else "significance"
        return f"psth_{kind}_{recording_site}_{feature}"

    def get_metadata(self) -> DeepDict:
        """Return metadata pre-populated from the GuPPy outputs and parameters file."""
        metadata = super().get_metadata()

        guppy_parameters = self._guppy_parameters

        # Every product GuPPy emits is enumerated here so get_metadata is a full manifest of what the
        # file will contain. Each family is a dict keyed by the object's derived default name (the
        # "tag"); the value carries the editable presentation fields -- ``name`` (defaults to the tag,
        # a stable handle add_to_nwbfile recomputes) and a generic ``description``. Descriptions omit
        # processing parameters, which live once in the GuppyParameters lab metadata. Internal join
        # keys (recording_site, trace_basename, trace_type, recording-site pair, baseline flag, event
        # lists) and units are not stored here; add_to_nwbfile derives them from self._* instead.
        prefix_to_description_template = dict(
            cntrl_sig_fit="GuPPy fitted control trace for recording_site '{recording_site}'.",
            dff="GuPPy ΔF/F trace for recording_site '{recording_site}'.",
            z_score="GuPPy z-scored trace for recording_site '{recording_site}'.",
        )
        traces_metadata = {}
        for recording_site in self._recording_sites:
            for prefix in self._traces_by_recording_site[recording_site]:
                name = self._trace_name(recording_site, prefix)
                traces_metadata[name] = dict(
                    name=name, description=prefix_to_description_template[prefix].format(recording_site=recording_site)
                )

        transients_metadata = {}
        for recording_site in self._recording_sites:
            for feature in self._transients_by_recording_site[recording_site]:
                name = self._transients_name(recording_site, feature)
                transients_metadata[name] = dict(
                    name=name,
                    description=f"GuPPy-detected transient peaks in the '{feature}' trace for recording_site '{recording_site}'.",
                )

        cross_correlations_metadata = {}
        for feature, recording_site_1, recording_site_2 in self._group_by_condition(
            self._cross_correlations, ("feature", "recording_site_1", "recording_site_2")
        ):
            name = self._cross_correlation_name(feature, recording_site_1, recording_site_2)
            cross_correlations_metadata[name] = dict(
                name=name,
                description=(
                    f"GuPPy peri-event cross-correlation of the '{feature}' trace between recording_sites "
                    f"'{recording_site_1}' and '{recording_site_2}'."
                ),
            )

        psths_metadata = {}
        for recording_site, feature, baseline_corrected in self._group_by_condition(
            self._psths, ("recording_site", "feature", "baseline_corrected")
        ):
            name = self._psth_name(recording_site, feature, baseline_corrected)
            baseline = "baseline-corrected" if baseline_corrected else "baseline-uncorrected"
            psths_metadata[name] = dict(
                name=name,
                description=f"GuPPy peri-event PSTH of the '{feature}' trace for recording_site '{recording_site}' ({baseline}).",
            )

        peak_aucs_metadata = {}
        for recording_site, feature in self._group_by_condition(self._peak_aucs, ("recording_site", "feature")):
            name = self._peak_auc_name(recording_site, feature)
            peak_aucs_metadata[name] = dict(
                name=name,
                description=f"GuPPy peak/area summary of the '{feature}' PSTH for recording_site '{recording_site}'.",
            )

        guppy_version = guppy_parameters.get("guppy_version")
        processing_module_description = "GuPPy-derived fiber photometry processing outputs."
        if guppy_version is not None:
            processing_module_description = (
                f"GuPPy-derived fiber photometry processing outputs (GuPPy version {guppy_version})."
            )

        metadata["FiberPhotometry"]["Guppy"][self.metadata_key] = dict(
            ProcessingModule=dict(
                name="guppy",
                description=processing_module_description,
            ),
            Traces=traces_metadata,
            Transients=transients_metadata,
            TransientSummary=dict(
                name="transient_summary",
                description=(
                    "Per-(recording_site, trace_type) GuPPy transient summary: events/min and mean peak amplitude."
                ),
            ),
            CrossCorrelations=cross_correlations_metadata,
            PSTHs=psths_metadata,
            PeakAUCs=peak_aucs_metadata,
            Events=dict(
                name=_ANALYZED_EVENTS_TABLE_NAME,
                description=(
                    "Behavioral event occurrences GuPPy aligned its peri-event products to, as GuPPy "
                    "kept them: onsets it dropped while building trials are not here."
                ),
            ),
        )
        guppy_metadata = metadata["FiberPhotometry"]["Guppy"][self.metadata_key]

        # Whole-session binning and behavioral covariates are optional GuPPy steps, so their entries
        # appear only for a session that ran them.
        if self._binned_tables_by_recording_site:
            guppy_metadata["BinnedMetrics"] = dict(
                name="binned_metrics",
                description="GuPPy metrics reduced to fixed-width time bins, one row per (recording_site, bin, trace_type).",
            )
        if self._covariate_to_store_id:
            guppy_metadata["Covariates"] = {
                covariate_name: dict(
                    name=covariate_name,
                    description=f"Scored values of the behavioral covariate '{covariate_name}'.",
                )
                for covariate_name in self._covariate_to_store_id
            }
        if any(tables["covariates"] is not None for tables in self._binned_tables_by_recording_site.values()):
            guppy_metadata["BinnedCovariates"] = dict(
                name="binned_covariates",
                description=(
                    "Behavioral covariates averaged onto the binned-metrics bins, one row per "
                    "(recording_site, bin, covariate)."
                ),
            )
            guppy_metadata["CovariateCorrelations"] = dict(
                name="covariate_correlations",
                description=(
                    "Descriptive correlation of each behavioral covariate against each per-bin GuPPy " "metric."
                ),
            )
        # PSTH significance is an optional GuPPy step, so its entries appear only for a session that ran
        # it. The two comparison kinds are separate objects, so each gets its own entry.
        if self._psth_significance:
            psth_significance_metadata = {}
            for recording_site, feature, paired in self._group_by_condition(
                self._psth_significance, ("recording_site", "feature", "paired")
            ):
                name = self._psth_significance_name(recording_site, feature, paired)
                against = "each other" if paired else "zero"
                psth_significance_metadata[name] = dict(
                    name=name,
                    description=(
                        f"Bootstrap significance of the '{feature}' PSTH for recording_site "
                        f"'{recording_site}', testing event responses against {against}."
                    ),
                )
            guppy_metadata["PSTHSignificance"] = psth_significance_metadata
        # Tonic analysis is an optional GuPPy step, so its entry appears only for a session that ran it.
        if self._tonic_epochs_by_recording_site:
            guppy_metadata["TonicEpochs"] = dict(
                name="tonic_epochs",
                description=(
                    "Mean level of each GuPPy normalized trace within each tonic epoch window, one row "
                    "per (recording_site, epoch, trace_type)."
                ),
            )
        return metadata

    def get_metadata_schema(self) -> dict:
        """Return the metadata schema for this interface."""
        metadata_schema = super().get_metadata_schema()
        metadata_schema["properties"].setdefault("FiberPhotometry", get_base_schema(tag="FiberPhotometry"))

        # Every product family is a keyed collection: an object whose keys are the derived object names
        # mapping to a ``{name, description}`` value schema (additionalProperties), not a positional
        # array. name/description are the editable presentation surface; units and all internal join
        # keys are derived at write time and never appear here. The singular objects
        # (ProcessingModule, TransientSummary, Events) are plain ``{name, description}`` objects.
        named_object = dict(
            type="object",
            required=["name", "description"],
            properties=dict(name=dict(type="string"), description=dict(type="string")),
        )
        named_collection = dict(type="object", additionalProperties=named_object)

        guppy_namespace_schema = metadata_schema["properties"]["FiberPhotometry"]["properties"].setdefault(
            "Guppy", get_base_schema(tag="Guppy")
        )
        guppy_namespace_schema["properties"][self.metadata_key] = dict(
            type="object",
            additionalProperties=False,
            # The data-dependent families are empty ({}) for sessions that lack those products, which
            # validates fine, so only the always-present keys are required.
            required=[
                "ProcessingModule",
                "Traces",
                "TransientSummary",
                "Events",
            ],
            properties=dict(
                ProcessingModule=named_object,
                Traces=named_collection,
                Transients=named_collection,
                TransientSummary=named_object,
                CrossCorrelations=named_collection,
                PSTHs=named_collection,
                PeakAUCs=named_collection,
                PSTHSignificance=named_collection,
                Events=named_object,
                BinnedMetrics=named_object,
                Covariates=named_collection,
                BinnedCovariates=named_object,
                CovariateCorrelations=named_object,
                TonicEpochs=named_object,
            ),
        )
        return metadata_schema

    def _read_recording_site_timestamps(self) -> dict[str, np.ndarray]:
        """Return the GuPPy-emitted (time-corrected) timestamps for each recording_site."""
        return {
            recording_site: self._read_time_correction(recording_site)["timestamps"]
            for recording_site in self._recording_sites
        }

    def add_to_nwbfile(
        self,
        nwbfile: NWBFile,
        metadata: dict,
        *,
        stub_test: bool = False,
        always_write_timestamps: bool = False,
    ) -> None:
        """
        Add GuPPy-derived fiber photometry products to an NWBFile as ndx-guppy neurodata types.

        Builds the ``GuppyParameters`` lab metadata, the ``GuppyRecordingSitesTable`` and
        ``GuppyEventsTable`` registries, the per-product objects (traces, transients, summary,
        cross-correlation, PSTH, peak/AUC, binned metrics, binned covariates, covariate correlations) each
        referencing its registry rows, the ``GuppyValidSignalIntervals`` object, and, where GuPPy's optional
        tonic analysis and PSTH significance testing were run, the ``GuppyTonicEpochs`` and
        ``GuppyPSTHSignificance`` objects. Products are written on the timestamps
        GuPPy emits. Each behavioral covariate's scored values are written as a ``TimeSeries`` that the two
        covariate products reference.

        This method takes **no linkage arguments**: it writes only what the GuPPy output defines. The
        events registry references an ``EventsTable`` of GuPPy's own analyzed onsets, written into
        ``nwbfile.events``. A spontaneous-mode event is registered once per recording site, since each
        site stood its own detected transients in for the TTLs. The recording sites registry's acquisition
        ``fiber_photometry_table_region`` is the one link the GuPPy output cannot supply: a converter that
        owns the acquisition authors that registry before this method runs and the table found in the
        processing module is reused as it stands (see ``GuppyConverter``); failing that, the link is
        resolved against the ``FiberPhotometryTable`` the ``nwbfile`` already holds, and standalone the
        registry is written link-free.

        Parameters
        ----------
        nwbfile : NWBFile
            The in-memory NWBFile to add the data to.
        metadata : dict
            Metadata dictionary; must contain ``metadata["FiberPhotometry"]["Guppy"][self.metadata_key]``.
        stub_test : bool, optional
            If True, only a short slice of each large product is written. Default = False.
        always_write_timestamps : bool, optional
            If True, always write the explicit ``timestamps`` vector on each derived trace instead of the
            ``starting_time`` + ``rate`` representation used when the timestamps are regularly sampled.
            Default = False.
        """
        ndx_guppy = get_package(package_name="ndx_guppy", installation_instructions="pip install ndx-guppy")

        guppy_metadata = metadata["FiberPhotometry"]["Guppy"][self.metadata_key]
        processing_module_metadata = guppy_metadata["ProcessingModule"]
        processing_module = get_module(
            nwbfile=nwbfile,
            name=processing_module_metadata["name"],
            description=processing_module_metadata["description"],
        )

        recording_site_to_timestamps = self._read_recording_site_timestamps()
        recording_site_to_stub_end_time: dict[str, float] = {}
        bin_basis = self._bin_basis()

        # Session-wide typed parameters.
        self._add_guppy_parameters_to_nwbfile(ndx_guppy=ndx_guppy, nwbfile=nwbfile)

        # Registries: recording_site and event identity, referenced by every product. The recording
        # sites are reused as-is if a converter already authored them (with their fiber link), else
        # linked into the FiberPhotometryTable the nwbfile holds, else written link-free; the events
        # always reference GuPPy's own onsets, written here.
        recording_sites_table = self._get_or_add_guppy_recording_sites_table(
            ndx_guppy=ndx_guppy, nwbfile=nwbfile, processing_module=processing_module
        )
        events_table = self._add_guppy_events_table_to_nwbfile(
            ndx_guppy=ndx_guppy,
            nwbfile=nwbfile,
            processing_module=processing_module,
            events_metadata=guppy_metadata["Events"],
        )
        # Valid-signal (artifact-free) intervals: one object, one row per interval, referencing its site.
        self._add_guppy_valid_signal_intervals_to_nwbfile(
            ndx_guppy=ndx_guppy,
            processing_module=processing_module,
            recording_sites_table=recording_sites_table,
        )
        # Behavioral covariates: the scored series first, since the binned covariates and the
        # correlations reference it, then the whole-session binned tables.
        covariate_name_to_series = {}
        if self._covariate_to_store_id:
            covariate_name_to_series = self._add_guppy_covariate_series_to_nwbfile(
                processing_module=processing_module,
                covariates_metadata=guppy_metadata["Covariates"],
            )
        if self._binned_tables_by_recording_site:
            self._add_guppy_binned_metrics_to_nwbfile(
                ndx_guppy=ndx_guppy,
                processing_module=processing_module,
                recording_sites_table=recording_sites_table,
                binned_metrics_metadata=guppy_metadata["BinnedMetrics"],
            )
        if any(tables["covariates"] is not None for tables in self._binned_tables_by_recording_site.values()):
            self._add_guppy_binned_covariates_to_nwbfile(
                ndx_guppy=ndx_guppy,
                processing_module=processing_module,
                recording_sites_table=recording_sites_table,
                covariate_name_to_series=covariate_name_to_series,
                binned_covariates_metadata=guppy_metadata["BinnedCovariates"],
            )
            self._add_guppy_covariate_correlations_to_nwbfile(
                ndx_guppy=ndx_guppy,
                processing_module=processing_module,
                recording_sites_table=recording_sites_table,
                covariate_name_to_series=covariate_name_to_series,
                correlations_metadata=guppy_metadata["CovariateCorrelations"],
            )

        # Tonic epoch means: one object, one row per (recording_site, epoch, trace_type).
        if self._tonic_epochs_by_recording_site:
            self._add_guppy_tonic_epochs_to_nwbfile(
                ndx_guppy=ndx_guppy,
                processing_module=processing_module,
                recording_sites_table=recording_sites_table,
                tonic_epochs_metadata=guppy_metadata["TonicEpochs"],
            )

        # Derived continuous traces.
        self._add_guppy_derived_response_series_to_nwbfile(
            ndx_guppy=ndx_guppy,
            processing_module=processing_module,
            traces_metadata=guppy_metadata["Traces"],
            recording_site_to_timestamps=recording_site_to_timestamps,
            recording_sites_table=recording_sites_table,
            recording_site_to_stub_end_time=recording_site_to_stub_end_time,
            stub_test=stub_test,
            always_write_timestamps=always_write_timestamps,
        )

        # Per-(recording_site, trace_type) transient peak tables.
        self._add_guppy_transients_tables_to_nwbfile(
            ndx_guppy=ndx_guppy,
            processing_module=processing_module,
            transients_metadata=guppy_metadata["Transients"],
            recording_sites_table=recording_sites_table,
            recording_site_to_stub_end_time=recording_site_to_stub_end_time,
            stub_test=stub_test,
        )

        # Single per-session transient summary table.
        self._add_guppy_transient_summary_table_to_nwbfile(
            ndx_guppy=ndx_guppy,
            processing_module=processing_module,
            recording_sites_table=recording_sites_table,
            summary_metadata=guppy_metadata["TransientSummary"],
        )

        # Cross-correlations: one GuppyCrossCorrelation per (trace_type, recording-site-pair) condition.
        self._add_guppy_cross_correlations_to_nwbfile(
            ndx_guppy=ndx_guppy,
            processing_module=processing_module,
            cross_correlations_metadata=guppy_metadata["CrossCorrelations"],
            recording_sites_table=recording_sites_table,
            events_table=events_table,
            bin_basis=bin_basis,
            stub_test=stub_test,
        )

        # Peri-event PSTHs: one GuppyPSTH per (recording_site, trace_type, baseline) condition.
        self._add_guppy_psths_to_nwbfile(
            ndx_guppy=ndx_guppy,
            processing_module=processing_module,
            psths_metadata=guppy_metadata["PSTHs"],
            recording_sites_table=recording_sites_table,
            events_table=events_table,
            bin_basis=bin_basis,
            stub_test=stub_test,
        )

        # Peak/AUC summaries: one GuppyPeakAUC per (recording_site, trace_type) condition.
        self._add_guppy_peak_aucs_to_nwbfile(
            ndx_guppy=ndx_guppy,
            processing_module=processing_module,
            peak_aucs_metadata=guppy_metadata["PeakAUCs"],
            recording_sites_table=recording_sites_table,
            events_table=events_table,
            bin_basis=bin_basis,
        )

        # PSTH significance: one GuppyPSTHSignificance per (recording_site, trace_type, comparison kind),
        # written only for a session that ran that optional GuPPy step.
        if self._psth_significance:
            self._add_guppy_psth_significance_to_nwbfile(
                ndx_guppy=ndx_guppy,
                processing_module=processing_module,
                psth_significance_metadata=guppy_metadata["PSTHSignificance"],
                recording_sites_table=recording_sites_table,
                events_table=events_table,
            )

    def _add_guppy_psth_significance_to_nwbfile(
        self,
        *,
        ndx_guppy,
        processing_module,
        psth_significance_metadata: dict,
        recording_sites_table,
        events_table,
    ) -> None:
        """Add one GuppyPSTHSignificance per (recording_site, trace_type, comparison kind).

        Each comparison's table is one row per timepoint over the PSTH's own peri-event axis, so the
        comparisons of one condition stack into ``(num_samples, num_comparisons)`` matrices. The two
        comparison kinds are separate objects: the event-versus-event one additionally carries the
        ``event_b`` region and ``num_trials_b``, which is what distinguishes it, mirroring the ``n_b``
        column that distinguishes the two kinds on disk.
        """
        significance_groups = self._group_by_condition(self._psth_significance, ("recording_site", "feature", "paired"))
        for (recording_site, feature, paired), entries in significance_groups.items():
            entry_metadata = psth_significance_metadata[self._psth_significance_name(recording_site, feature, paired)]

            axis = None
            estimate_columns: list[np.ndarray] = []
            lower_columns: list[np.ndarray] = []
            upper_columns: list[np.ndarray] = []
            significant_columns: list[np.ndarray] = []
            num_trials: list[int] = []
            num_trials_b: list[int] = []
            event_names: list[str] = []
            event_b_names: list[str] = []

            for entry in entries:
                dataframe = self._read_table(entry["path"])

                comparison_axis = dataframe["timestamps"].to_numpy(dtype=np.float64)
                if axis is None:
                    axis = comparison_axis
                else:
                    assert np.array_equal(axis, comparison_axis), (
                        f"GuPPy significance files for one condition must share an identical peri-event "
                        f"axis to be concatenated across comparisons, but '{entry['path'].name}' differs."
                    )

                estimate_columns.append(dataframe["estimate"].to_numpy(dtype=np.float64))
                lower_columns.append(dataframe["ci_lower"].to_numpy(dtype=np.float64))
                upper_columns.append(dataframe["ci_upper"].to_numpy(dtype=np.float64))
                significant_columns.append(dataframe["significant"].to_numpy(dtype=bool))
                # alpha and n are constant down a file's rows.
                num_trials.append(int(dataframe["n"].iloc[0]))
                event_names.append(entry["event"])
                if paired:
                    num_trials_b.append(int(dataframe["n_b"].iloc[0]))
                    event_b_names.append(entry["event_b"])

            significance_kwargs = dict(
                name=entry_metadata["name"],
                description=entry_metadata["description"],
                trace_type=feature,
                unit="a.u.",
                recording_site=self._recording_site_reference(recording_sites_table, [recording_site]),
                event=self._event_reference(events_table, event_names, recording_site=recording_site),
                peri_event_time=axis,
                estimate=np.stack(estimate_columns, axis=1),
                confidence_interval_lower=np.stack(lower_columns, axis=1),
                confidence_interval_upper=np.stack(upper_columns, axis=1),
                significant=np.stack(significant_columns, axis=1),
                num_trials=np.array(num_trials, dtype=np.int32),
            )
            if paired:
                significance_kwargs.update(
                    event_b=self._event_reference(
                        events_table, event_b_names, name="event_b", recording_site=recording_site
                    ),
                    num_trials_b=np.array(num_trials_b, dtype=np.int32),
                )
            processing_module.add(ndx_guppy.GuppyPSTHSignificance(**significance_kwargs))

    def _recording_site_reference(self, recording_sites_table, recording_site_names: list[str]) -> DynamicTableRegion:
        """Build a DynamicTableRegion into the GuppyRecordingSitesTable for the given recording_site name(s)."""
        recording_site_to_row_index = {
            recording_site: index for index, recording_site in enumerate(self._recording_sites)
        }
        return DynamicTableRegion(
            name="recording_site",
            data=[recording_site_to_row_index[recording_site] for recording_site in recording_site_names],
            description="GuPPy recording_site(s) this object was computed from.",
            table=recording_sites_table,
        )

    def _event_row_indices(self) -> dict[object, int]:
        """Map each registry key to its row index: an event name, or (event name, recording site).

        A behavioral event is one row, since every recording site saw the same occurrences. A
        spontaneous-mode event is one row *per recording site*, since each site stood its own detected
        transients in for the TTLs, so those rows are keyed by the pair.
        """
        row_indices: dict[object, int] = {event_name: index for index, event_name in enumerate(self._event_names)}
        for event_name, recording_site in self._transient_event_keys():
            row_indices[(event_name, recording_site)] = len(row_indices)
        return row_indices

    def _transient_event_keys(self) -> list[tuple[str, str]]:
        """The (event name, recording site) pairs of the spontaneous-mode rows, in registry row order."""
        return [
            (event_name, recording_site)
            for event_name in self._transient_event_names
            for recording_site in self._recording_sites
            if (event_name, recording_site) in self._transient_events
        ]

    def _event_reference(
        self, events_table, event_names: list[str], name: str = "event", recording_site: str | None = None
    ) -> DynamicTableRegion:
        """Build a DynamicTableRegion into the GuppyEventsTable for the given event name(s).

        ``recording_site`` selects which row a spontaneous-mode event resolves to, since those rows are
        per recording site; it is unused for a behavioral event.
        """
        row_indices = self._event_row_indices()
        return DynamicTableRegion(
            name=name,
            data=[
                (
                    row_indices[(event_name, recording_site)]
                    if event_name in self._transient_event_names
                    else row_indices[event_name]
                )
                for event_name in event_names
            ],
            description="GuPPy behavioral event(s) this object's columns were aligned to.",
            table=events_table,
        )

    def _add_guppy_parameters_to_nwbfile(self, *, ndx_guppy, nwbfile: NWBFile) -> None:
        """Add the session-wide typed GuppyParameters lab metadata."""
        nwbfile.add_lab_meta_data(ndx_guppy.GuppyParameters(**self._guppy_parameters_kwargs()))

    @staticmethod
    def _timing_kwargs_from_timestamps(timestamps: np.ndarray, always_write_timestamps: bool) -> dict:
        """Choose the timing representation for a TimeSeries child from its timestamps.

        Regularly-sampled timestamps are written as ``starting_time`` + ``rate``; otherwise the explicit
        ``timestamps`` vector is written. ``always_write_timestamps`` forces the ``timestamps`` path. Mirrors
        ``BaseFiberPhotometryInterface._timing_kwargs_from_timestamps`` (this interface does not extend the
        fiber-photometry base, so it cannot inherit it).
        """
        if not always_write_timestamps:
            rate = calculate_regular_series_rate(series=timestamps)
            if rate is not None:
                return dict(starting_time=float(timestamps[0]), rate=float(rate))
        return dict(timestamps=timestamps)

    def _add_guppy_derived_response_series_to_nwbfile(
        self,
        *,
        ndx_guppy,
        processing_module,
        traces_metadata: dict,
        recording_site_to_timestamps: dict,
        recording_sites_table,
        recording_site_to_stub_end_time: dict,
        stub_test: bool,
        always_write_timestamps: bool = False,
    ) -> None:
        """Add each derived continuous trace as a GuppyDerivedResponseSeries.

        The source ``.hdf5`` basename, trace_type, and unit are derived from the interface's discovered
        state; the editable name/description come from ``traces_metadata`` (keyed by the trace's derived
        default name). Each series references its recording site; the acquisition fiber provenance is
        reached through that recording-site row (its ``fiber_photometry_table_region``, populated by the
        converter), so the inherited per-series ``fiber_photometry_table_region`` is left unset. Under
        ``stub_test`` each trace is truncated to its first ~1 s and the truncated end time is recorded in
        ``recording_site_to_stub_end_time`` so the transient tables can be clipped to match.
        """
        for recording_site in self._recording_sites:
            for prefix in self._traces_by_recording_site[recording_site]:
                trace_basename = self._trace_name(recording_site, prefix)
                entry = traces_metadata[trace_basename]
                trace_name = entry["name"]
                with h5py.File(self._folder_path / f"{trace_basename}.hdf5", "r") as f:
                    data = f["data"][:]
                timestamps = recording_site_to_timestamps[recording_site]
                if stub_test:
                    stub_sample_count = int(np.searchsorted(timestamps, timestamps[0] + 1.0, side="right"))
                    stub_sample_count = max(1, min(stub_sample_count, data.shape[0]))
                    data = data[:stub_sample_count]
                    timestamps = timestamps[:stub_sample_count]
                    recording_site_to_stub_end_time[recording_site] = float(timestamps[-1])

                timing_kwargs = self._timing_kwargs_from_timestamps(timestamps, always_write_timestamps)
                response_series = ndx_guppy.GuppyDerivedResponseSeries(
                    name=trace_name,
                    description=entry["description"],
                    data=data,
                    unit=_PREFIX_TO_UNIT[prefix],
                    trace_type=_PREFIX_TO_TRACE_TYPE[prefix],
                    recording_site=self._recording_site_reference(recording_sites_table, [recording_site]),
                    **timing_kwargs,
                )
                processing_module.add(response_series)

    def _add_guppy_transients_tables_to_nwbfile(
        self,
        *,
        ndx_guppy,
        processing_module,
        transients_metadata: dict,
        recording_sites_table,
        recording_site_to_stub_end_time: dict,
        stub_test: bool,
    ) -> None:
        """Add one GuppyTransientsTable per (recording_site, trace_type) of detected transient peaks.

        Recording site and trace_type (which is also the ``transientsOccurrences_*`` file key) are derived from
        the interface's discovered state; the editable name/description come from ``transients_metadata``
        (keyed by the table's derived default name).
        """
        recording_site_to_row_index = {
            recording_site: index for index, recording_site in enumerate(self._recording_sites)
        }
        for recording_site in self._recording_sites:
            for feature in self._transients_by_recording_site[recording_site]:
                entry = transients_metadata[self._transients_name(recording_site, feature)]
                trace_type = feature
                occurrences = pandas.read_csv(
                    self._folder_path / f"transientsOccurrences_{trace_type}_{recording_site}.csv"
                )
                peak_timestamps = occurrences["timestamps"].to_numpy(dtype=float)
                peak_amplitudes = occurrences["amplitude"].to_numpy(dtype=float)
                if stub_test:
                    stub_end_time = recording_site_to_stub_end_time.get(recording_site)
                    if stub_end_time is not None:
                        keep_mask = peak_timestamps <= stub_end_time
                        peak_timestamps = peak_timestamps[keep_mask]
                        peak_amplitudes = peak_amplitudes[keep_mask]

                transients_table = ndx_guppy.GuppyTransientsTable(
                    name=entry["name"],
                    description=entry["description"],
                    trace_type=trace_type,
                    unit="a.u.",
                    columns=[
                        DynamicTableRegion(
                            name="recording_site",
                            data=[recording_site_to_row_index[recording_site]] * len(peak_timestamps),
                            description=f"GuPPy recording_site '{recording_site}'.",
                            table=recording_sites_table,
                        ),
                        VectorData(
                            name="timestamp",
                            description="Timestamp of the detected transient peak (seconds, session clock).",
                            data=peak_timestamps.astype(np.float64),
                        ),
                        VectorData(
                            name="amplitude",
                            description="Trace value at the detected transient peak.",
                            data=peak_amplitudes.astype(np.float64),
                        ),
                    ],
                )
                processing_module.add(transients_table)

    def _add_guppy_cross_correlations_to_nwbfile(
        self,
        *,
        ndx_guppy,
        processing_module,
        cross_correlations_metadata: dict,
        recording_sites_table,
        events_table,
        bin_basis: str,
        stub_test: bool,
    ) -> None:
        """Add one GuppyCrossCorrelation per (trace_type, recording-site-pair) condition, concatenating every
        event's trials/bins along the trials/bin axes.

        Condition keys (trace_type, recording-site pair) are derived from the interface's discovered state; the
        editable name/description come from ``cross_correlations_metadata`` (keyed by the derived name).
        """
        cross_correlation_groups = self._group_by_condition(
            self._cross_correlations, ("feature", "recording_site_1", "recording_site_2")
        )
        for (feature, recording_site_1, recording_site_2), entries in cross_correlation_groups.items():
            entry = cross_correlations_metadata[
                self._cross_correlation_name(feature, recording_site_1, recording_site_2)
            ]
            concatenated = self._concatenate_event_matrices(entries, stub_test=stub_test)
            cross_correlation_kwargs = dict(
                name=entry["name"],
                description=entry["description"],
                trace_type=feature,
                unit="a.u.",
                recording_site=self._recording_site_reference(
                    recording_sites_table, [recording_site_1, recording_site_2]
                ),
                event=self._event_reference(events_table, concatenated["trial_event_names"]),
                summary_event=self._event_reference(
                    events_table, concatenated["summary_event_names"], name="summary_event"
                ),
                lag=concatenated["axis"],
                trial_onset_times=concatenated["trial_onset_times"],
                trials=concatenated["traces"],
                mean=concatenated["mean"],
                error=concatenated["error"],
            )
            if "bin_edges" in concatenated:
                cross_correlation_kwargs.update(
                    bin_edges=concatenated["bin_edges"],
                    bin_edges__bin_basis=bin_basis,
                    bin_event=self._event_reference(events_table, concatenated["bin_event_names"], name="bin_event"),
                    binned_mean=concatenated["binned_value"],
                    binned_error=concatenated["binned_error"],
                )
            processing_module.add(ndx_guppy.GuppyCrossCorrelation(**cross_correlation_kwargs))

    def _add_guppy_psths_to_nwbfile(
        self,
        *,
        ndx_guppy,
        processing_module,
        psths_metadata: dict,
        recording_sites_table,
        events_table,
        bin_basis: str,
        stub_test: bool,
    ) -> None:
        """Add one GuppyPSTH per (recording_site, trace_type, baseline) condition, concatenating every event's
        trials/bins along the trials/bin axes.

        Condition keys (recording_site, trace_type, baseline flag) are derived from the interface's discovered
        state; the editable name/description come from ``psths_metadata`` (keyed by the derived name).
        """
        psth_groups = self._group_by_condition(self._psths, ("recording_site", "feature", "baseline_corrected"))
        for (recording_site, feature, baseline_corrected), entries in psth_groups.items():
            entry = psths_metadata[self._psth_name(recording_site, feature, baseline_corrected)]
            concatenated = self._concatenate_event_matrices(entries, stub_test=stub_test)
            psth_kwargs = dict(
                name=entry["name"],
                description=entry["description"],
                trace_type=feature,
                baseline_corrected=bool(baseline_corrected),
                unit="a.u.",
                recording_site=self._recording_site_reference(recording_sites_table, [recording_site]),
                event=self._event_reference(
                    events_table, concatenated["trial_event_names"], recording_site=recording_site
                ),
                summary_event=self._event_reference(
                    events_table,
                    concatenated["summary_event_names"],
                    name="summary_event",
                    recording_site=recording_site,
                ),
                peri_event_time=concatenated["axis"],
                trial_onset_times=concatenated["trial_onset_times"],
                traces=concatenated["traces"],
                mean=concatenated["mean"],
                error=concatenated["error"],
            )
            if "bin_edges" in concatenated:
                psth_kwargs.update(
                    bin_edges=concatenated["bin_edges"],
                    bin_edges__bin_basis=bin_basis,
                    bin_event=self._event_reference(
                        events_table,
                        concatenated["bin_event_names"],
                        name="bin_event",
                        recording_site=recording_site,
                    ),
                    binned_mean=concatenated["binned_value"],
                    binned_error=concatenated["binned_error"],
                )
            processing_module.add(ndx_guppy.GuppyPSTH(**psth_kwargs))

    def _add_guppy_peak_aucs_to_nwbfile(
        self,
        *,
        ndx_guppy,
        processing_module,
        peak_aucs_metadata: dict,
        recording_sites_table,
        events_table,
        bin_basis: str,
    ) -> None:
        """Add one GuppyPeakAUC per (recording_site, trace_type) condition, concatenated across events.

        Condition keys (recording_site, trace_type) are derived from the interface's discovered state; the
        editable name/description come from ``peak_aucs_metadata`` (keyed by the derived name).
        """
        peak_auc_groups = self._group_by_condition(self._peak_aucs, ("recording_site", "feature"))
        for (recording_site, feature), entries in peak_auc_groups.items():
            entry = peak_aucs_metadata[self._peak_auc_name(recording_site, feature)]
            peak_auc = self._build_peak_auc(
                ndx_guppy=ndx_guppy,
                entries=entries,
                name=entry["name"],
                description=entry["description"],
                recording_site=recording_site,
                trace_type=feature,
                events_table=events_table,
                recording_sites_table=recording_sites_table,
                bin_basis=bin_basis,
            )
            processing_module.add(peak_auc)

    def _get_or_add_guppy_recording_sites_table(self, *, ndx_guppy, nwbfile, processing_module):
        """Reuse the GuppyRecordingSitesTable a converter authored, link into the acquisition, or build minimal.

        Three cases, in order. A converter that owns the acquisition FiberPhotometryTable builds this
        registry itself, with the ``fiber_photometry_table_region`` link populated, before this interface
        runs; that table is reused as it stands. Failing that, an ``nwbfile`` that already holds the
        acquisition answers for the link itself -- GuPPy's store ids address its response series, each of
        which states the table rows its columns were recorded on -- so the registry is built linked into
        the table already there. With neither, the interface does not know the acquisition row layout and
        builds the minimal version: one row per recording site, name only.
        """
        existing_table = processing_module.data_interfaces.get(_RECORDING_SITES_TABLE_NAME)
        if existing_table is not None:
            # Every product references its recording site by position in self._recording_sites, so a
            # registry whose rows sit in a different order would silently repoint every reference.
            assert list(existing_table["recording_site"].data) == self._recording_sites, (
                f"The existing '{_RECORDING_SITES_TABLE_NAME}' registry lists "
                f"{list(existing_table['recording_site'].data)}, which does not match the GuPPy recording "
                f"sites {self._recording_sites}; the products' registry references would point at the "
                "wrong rows."
            )
            return existing_table

        recording_site_to_rows = self._resolve_recording_site_rows(nwbfile=nwbfile)
        is_linked = recording_site_to_rows is not None
        table_kwargs = (
            {"target_tables": {"fiber_photometry_table_region": get_fiber_photometry_table(nwbfile=nwbfile)}}
            if is_linked
            else {}
        )

        recording_sites_table = ndx_guppy.GuppyRecordingSitesTable(
            name=_RECORDING_SITES_TABLE_NAME,
            description=_RECORDING_SITES_TABLE_DESCRIPTION,
            **table_kwargs,
        )
        for recording_site in self._recording_sites:
            row_kwargs = {"fiber_photometry_table_region": recording_site_to_rows[recording_site]} if is_linked else {}
            recording_sites_table.add_row(recording_site=recording_site, **row_kwargs)
        processing_module.add(recording_sites_table)
        return recording_sites_table

    def _resolve_recording_site_rows(self, *, nwbfile) -> dict[str, list[int]] | None:
        """Map each recording site to its FiberPhotometryTable rows, or ``None`` if the file cannot say.

        Every recorded store GuPPy listed must resolve to a row -- naming a response series that states which
        table rows its columns were recorded on -- since a registry linking only some of the sites would
        describe the acquisition as sparser than it is. A file holding no FiberPhotometryTable at all is
        the ordinary standalone case and is not warned about; one that holds a table GuPPy's stores do
        not address is a mismatch worth reporting, under whichever of the two causes applies.
        """
        if get_fiber_photometry_table(nwbfile=nwbfile) is None:
            return None

        stores_by_site = self.acquisition_recording_site_to_store_ids
        store_ids = [store_id for stores in stores_by_site.values() for store_id in stores.values()]
        store_id_to_row = resolve_acquisition_store_rows(nwbfile=nwbfile, store_ids=store_ids)
        stores_naming_no_series = [store_id for store_id in store_ids if store_id not in store_id_to_row]
        stores_without_region = [store_id for store_id, row in store_id_to_row.items() if row is None]
        if stores_naming_no_series:
            warnings.warn(
                f"GuPPy acquisition store(s) {stores_naming_no_series} name no FiberPhotometryResponseSeries "
                f"in the NWB file, so the '{_RECORDING_SITES_TABLE_NAME}' registry is written without links "
                f"to the FiberPhotometryTable. A multi-channel series is addressed as "
                f"'<series_name>_<column_index>'.",
                UserWarning,
                stacklevel=2,
            )
        if stores_without_region:
            warnings.warn(
                f"GuPPy acquisition store(s) {stores_without_region} name a FiberPhotometryResponseSeries "
                f"that carries no 'fiber_photometry_table_region', so the file states no "
                f"FiberPhotometryTable row for them and the '{_RECORDING_SITES_TABLE_NAME}' registry is "
                f"written without links to the table.",
                UserWarning,
                stacklevel=2,
            )
        if stores_naming_no_series or stores_without_region:
            return None

        recording_site_to_rows: dict[str, list[int]] = {}
        for recording_site in self._recording_sites:
            stores = stores_by_site[recording_site]
            recording_site_to_rows[recording_site] = sorted({store_id_to_row[store_id] for store_id in stores.values()})
        return recording_site_to_rows

    def _add_guppy_valid_signal_intervals_to_nwbfile(
        self,
        *,
        ndx_guppy,
        processing_module,
        recording_sites_table,
    ):
        """Build and add the GuppyValidSignalIntervals object, if any coordsForPreProcessing files exist.

        One row per valid ``[start, stop]`` window, each referencing its recording site via a
        DynamicTableRegion into the GuppyRecordingSitesTable. The windows are written on GuPPy's emitted
        recording timebase.
        """
        if not self._valid_signal_intervals_by_recording_site:
            return None

        recording_site_to_row_index = {
            recording_site: index for index, recording_site in enumerate(self._recording_sites)
        }
        valid_signal_intervals = ndx_guppy.GuppyValidSignalIntervals(
            name="valid_signal_intervals",
            description=(
                "Time intervals retained as valid signal (not removed as artifacts) during GuPPy "
                "preprocessing, one row per interval with a recording-site reference."
            ),
            target_tables={"recording_site": recording_sites_table},
        )
        for recording_site in self._recording_sites:
            intervals = self._valid_signal_intervals_by_recording_site.get(recording_site)
            if intervals is None:
                continue
            for start, stop in intervals:
                valid_signal_intervals.add_interval(
                    start_time=float(start),
                    stop_time=float(stop),
                    recording_site=recording_site_to_row_index[recording_site],
                )
        processing_module.add(valid_signal_intervals)
        return valid_signal_intervals

    def _add_guppy_covariate_series_to_nwbfile(self, *, processing_module, covariates_metadata: dict) -> dict:
        """Add each behavioral covariate's scored values as a TimeSeries, and return them by covariate name.

        The scores are what the experimenter supplied, carried through unchanged, and they are written on
        their own timestamps because a covariate is scored at whatever cadence suits it. The series is the
        covariate's identity: the binned-covariate and correlation tables reference it rather than
        re-spelling its name.
        """
        covariate_series = self._read_covariate_series()
        name_to_series = {}
        for covariate_name, series in covariate_series.items():
            entry = covariates_metadata[covariate_name]
            time_series = TimeSeries(
                name=entry["name"],
                description=entry["description"],
                data=series["values"],
                unit="a.u.",
                timestamps=series["timestamps"],
            )
            processing_module.add(time_series)
            name_to_series[covariate_name] = time_series
        return name_to_series

    def _add_guppy_binned_metrics_to_nwbfile(
        self, *, ndx_guppy, processing_module, recording_sites_table, binned_metrics_metadata: dict
    ):
        """Build and add the GuppyBinnedMetrics object over the bins GuPPy tiled each recording site into.

        One row per (recording_site, bin, trace_type), carrying that trace's mean over the bin and, where
        the transient detector ran on it, the number of transients the bin holds. ``n_samples`` is a
        property of the bin, so it repeats across the bin's rows.
        """
        recording_site_to_row_index = {
            recording_site: index for index, recording_site in enumerate(self._recording_sites)
        }
        binned_metrics = ndx_guppy.GuppyBinnedMetrics(
            name=binned_metrics_metadata["name"],
            description=binned_metrics_metadata["description"],
            target_tables={"recording_site": recording_sites_table},
        )
        for recording_site in self._recording_sites:
            tables = self._binned_tables_by_recording_site.get(recording_site)
            if tables is None:
                continue
            for row in tables["metrics"].itertuples(index=False):
                for trace_type in self._TRANSIENT_FEATURES:
                    count_column = f"transient_count_{trace_type}"
                    binned_metrics.add_interval(
                        start_time=float(row.bin_start),
                        stop_time=float(row.bin_end),
                        trace_type=trace_type,
                        mean=float(getattr(row, _TRACE_TYPE_TO_MEAN_COLUMN[trace_type])),
                        transient_count=float(getattr(row, count_column, np.nan)),
                        n_samples=int(row.n_samples),
                        recording_site=recording_site_to_row_index[recording_site],
                    )
        processing_module.add(binned_metrics)
        return binned_metrics

    def _add_guppy_binned_covariates_to_nwbfile(
        self,
        *,
        ndx_guppy,
        processing_module,
        recording_sites_table,
        covariate_name_to_series: dict,
        binned_covariates_metadata: dict,
    ):
        """Build and add the GuppyBinnedCovariates object, one row per (recording_site, bin, covariate).

        The bins are the ones the metrics table was reduced to, so the two tables line up row for row on
        their windows.
        """
        recording_site_to_row_index = {
            recording_site: index for index, recording_site in enumerate(self._recording_sites)
        }
        binned_covariates = ndx_guppy.GuppyBinnedCovariates(
            name=binned_covariates_metadata["name"],
            description=binned_covariates_metadata["description"],
            target_tables={"recording_site": recording_sites_table},
        )
        for recording_site in self._recording_sites:
            tables = self._binned_tables_by_recording_site.get(recording_site)
            if tables is None or tables["covariates"] is None:
                continue
            for row in tables["covariates"].itertuples(index=False):
                for covariate_name in self._covariate_to_store_id:
                    binned_covariates.add_interval(
                        start_time=float(row.bin_start),
                        stop_time=float(row.bin_end),
                        covariate=covariate_name_to_series[covariate_name],
                        mean=float(getattr(row, covariate_name)),
                        n_samples=int(getattr(row, f"n_samples_{covariate_name}")),
                        recording_site=recording_site_to_row_index[recording_site],
                    )
        processing_module.add(binned_covariates)
        return binned_covariates

    def _add_guppy_covariate_correlations_to_nwbfile(
        self,
        *,
        ndx_guppy,
        processing_module,
        recording_sites_table,
        covariate_name_to_series: dict,
        correlations_metadata: dict,
    ):
        """Build and add the GuppyCovariateCorrelations table.

        GuPPy names the correlated quantity with one composite string (``mean_zscore``,
        ``transient_count_dff``); it is split into the trace_type and metric it stands for, so a row names
        exactly the GuppyBinnedMetrics rows the coefficients were computed over.
        """
        recording_site_to_row_index = {
            recording_site: index for index, recording_site in enumerate(self._recording_sites)
        }
        correlations_table = ndx_guppy.GuppyCovariateCorrelations(
            name=correlations_metadata["name"],
            description=correlations_metadata["description"],
            target_tables={"recording_site": recording_sites_table},
        )
        for recording_site in self._recording_sites:
            tables = self._binned_tables_by_recording_site.get(recording_site)
            if tables is None or tables["correlations"] is None:
                continue
            for row in tables["correlations"].itertuples(index=False):
                assert row.metric in _BINNED_METRIC_COLUMN_TO_TRACE_TYPE_AND_METRIC, (
                    f"covariate_correlations_{recording_site}{self._table_suffix} correlates the covariate "
                    f"'{row.covariate}' against '{row.metric}', which is not a binned-metrics column this "
                    f"interface knows: expected one of "
                    f"{sorted(_BINNED_METRIC_COLUMN_TO_TRACE_TYPE_AND_METRIC)}."
                )
                trace_type, metric = _BINNED_METRIC_COLUMN_TO_TRACE_TYPE_AND_METRIC[row.metric]
                correlations_table.add_row(
                    recording_site=recording_site_to_row_index[recording_site],
                    trace_type=trace_type,
                    metric=metric,
                    covariate=covariate_name_to_series[row.covariate],
                    pearson_r=float(row.pearson_r),
                    spearman_rho=float(row.spearman_rho),
                    n_bins=int(row.n_bins),
                )
        processing_module.add(correlations_table)
        return correlations_table

    def _add_guppy_tonic_epochs_to_nwbfile(
        self,
        *,
        ndx_guppy,
        processing_module,
        recording_sites_table,
        tonic_epochs_metadata: dict,
    ):
        """Build and add the GuppyTonicEpochs object over the epochs the tonic analysis defined.

        One row per (recording_site, epoch, trace_type): the window is the epoch GuPPy averaged over,
        on its emitted recording timebase, and ``mean`` is that trace's mean over the window. Each row
        references its recording site via a DynamicTableRegion into the GuppyRecordingSitesTable.
        """
        recording_site_to_row_index = {
            recording_site: index for index, recording_site in enumerate(self._recording_sites)
        }
        tonic_epochs = ndx_guppy.GuppyTonicEpochs(
            name=tonic_epochs_metadata["name"],
            description=tonic_epochs_metadata["description"],
            target_tables={"recording_site": recording_sites_table},
        )
        for recording_site in self._recording_sites:
            epochs = self._tonic_epochs_by_recording_site.get(recording_site)
            if epochs is None:
                continue
            for epoch in epochs.itertuples(index=False):
                for trace_type in self._TRANSIENT_FEATURES:
                    tonic_epochs.add_interval(
                        start_time=float(epoch.start),
                        stop_time=float(epoch.end),
                        label=str(epoch.label),
                        trace_type=trace_type,
                        mean=float(getattr(epoch, _TRACE_TYPE_TO_MEAN_COLUMN[trace_type])),
                        recording_site=recording_site_to_row_index[recording_site],
                    )
        processing_module.add(tonic_epochs)
        return tonic_epochs

    def _add_guppy_events_table_to_nwbfile(self, *, ndx_guppy, nwbfile, processing_module, events_metadata: dict):
        """Build the GuppyEventsTable registry over GuPPy's own analyzed onsets.

        The occurrences the registry references are GuPPy's own output, written into ``nwbfile.events``
        by :meth:`_add_guppy_events_to_nwbfile`, so the registry is the same whether this interface runs
        standalone or inside ``GuppyConverter``, and every peri-event product reaches the occurrences it
        was built from either way.

        A spontaneous-mode event gets one row per recording site rather than one row: GuPPy stood each
        site's own detected transients in for the TTLs, so the sites do not share a train.

        A session that analyzed no event at all is the one registry without a link target: it has no rows,
        and there is nothing to write.
        """
        registry_keys = list(self._event_names) + self._transient_event_keys()
        if not registry_keys:
            events_table = ndx_guppy.GuppyEventsTable(
                name=_EVENTS_TABLE_NAME,
                description=_EVENTS_TABLE_DESCRIPTION,
            )
            processing_module.add(events_table)
            return events_table

        target_events_table, registry_key_to_rows = self._add_guppy_events_to_nwbfile(
            nwbfile=nwbfile, events_metadata=events_metadata
        )
        events_table = ndx_guppy.GuppyEventsTable(
            name=_EVENTS_TABLE_NAME,
            description=_EVENTS_TABLE_DESCRIPTION,
            target_tables={"events": target_events_table},
        )
        for registry_key in registry_keys:
            event_name = registry_key if isinstance(registry_key, str) else registry_key[0]
            events_table.add_row(event_name=event_name, events=registry_key_to_rows[registry_key])
        processing_module.add(events_table)
        return events_table

    def _add_guppy_events_to_nwbfile(
        self, *, nwbfile, events_metadata: dict
    ) -> tuple[EventsTable, dict[str, list[int]]]:
        """Write the onsets GuPPy analyzed as a core EventsTable, and return it with each event's rows.

        The rows are the onsets GuPPy kept: the ones it dropped while building trials are not here, and
        neither are durations, which GuPPy does not record. A file that also holds the raw events those
        onsets came from keeps them as they are, in their own tables.

        The table is laid out the way one an events interface wrote is: chronological, with an
        ``event_type`` column naming each row's event.
        """
        table_name = events_metadata["name"]
        assert nwbfile.events is None or table_name not in nwbfile.events, (
            f"The NWB file already holds an events table named '{table_name}', which is where GuPPy's "
            f"analyzed onsets would be written. Set a different name in "
            f"metadata['FiberPhotometry']['Guppy']['{self.metadata_key}']['Events']['name']."
        )

        # Chronological across every event, which is the order a table an events interface wrote is in.
        # The sort is stable, so onsets shared by two events keep the registry's row order. A
        # spontaneous-mode event contributes one train per recording site, keyed by the pair.
        registry_keys = list(self._event_names) + self._transient_event_keys()
        rows = [
            (float(onset), registry_key)
            for registry_key in registry_keys
            for onset in (
                self._analyzed_event_onsets[registry_key]
                if isinstance(registry_key, str)
                else self._transient_events[registry_key]
            )
        ]
        rows.sort(key=lambda row: row[0])

        events_table = EventsTable(name=table_name, description=events_metadata["description"])
        events_table.add_column(name="event_type", description="The event type of each event.")
        registry_key_to_rows: dict[object, list[int]] = {registry_key: [] for registry_key in registry_keys}
        for row_index, (onset, registry_key) in enumerate(rows):
            # The recording site is part of a spontaneous-mode event's type here, since two sites'
            # transient trains are different events sharing a name; the registry keeps them structured.
            event_type = registry_key if isinstance(registry_key, str) else "_".join(registry_key)
            events_table.add_row(timestamp=onset, event_type=event_type)
            registry_key_to_rows[registry_key].append(row_index)
        nwbfile.add_events_table(events_table)
        return events_table, registry_key_to_rows

    def _add_guppy_transient_summary_table_to_nwbfile(
        self, *, ndx_guppy, processing_module, recording_sites_table, summary_metadata: dict
    ):
        """Build and add the per-session GuppyTransientSummaryTable, if any freqAndAmp files exist."""
        recording_site_to_row_index = {
            recording_site: index for index, recording_site in enumerate(self._recording_sites)
        }
        summary_recording_site_indices: list[int] = []
        summary_trace_types: list[str] = []
        summary_frequencies: list[float] = []
        summary_amplitudes: list[float] = []
        for recording_site in self._recording_sites:
            for feature in self._transients_by_recording_site[recording_site]:
                freq_amp_path = self._folder_path / f"freqAndAmp_{feature}_{recording_site}{self._table_suffix}"
                if not freq_amp_path.is_file():
                    continue
                freq_amp_dataframe = self._read_table(freq_amp_path, index_col=0)
                summary_recording_site_indices.append(recording_site_to_row_index[recording_site])
                summary_trace_types.append(feature)
                summary_frequencies.append(float(freq_amp_dataframe["freq (events/min)"].iloc[0]))
                summary_amplitudes.append(float(freq_amp_dataframe["amplitude"].iloc[0]))

        if not summary_recording_site_indices:
            return

        transient_summary_table = ndx_guppy.GuppyTransientSummaryTable(
            name=summary_metadata["name"],
            description=summary_metadata["description"],
            columns=[
                DynamicTableRegion(
                    name="recording_site",
                    data=summary_recording_site_indices,
                    description="GuPPy recording_site for this summary row.",
                    table=recording_sites_table,
                ),
                VectorData(
                    name="trace_type",
                    description="Trace used for transient detection ('z_score' or 'dff').",
                    data=summary_trace_types,
                ),
                VectorData(
                    name="frequency_per_min",
                    description="Detected transient frequency in events per minute.",
                    data=summary_frequencies,
                ),
                VectorData(
                    name="mean_amplitude",
                    description="Mean amplitude of detected transient peaks.",
                    data=summary_amplitudes,
                ),
            ],
        )
        processing_module.add(transient_summary_table)

    def _group_by_condition(self, entries: list[dict], key_fields: tuple[str, ...]) -> dict[tuple, list[dict]]:
        """Group per-event discovery entries by a condition key, ordering each group by event.

        ``key_fields`` are the entry fields that define a condition (everything except the event),
        e.g. ``("recording_site", "feature", "baseline_corrected")`` for PSTHs. Within each group the entries
        are ordered by their event's position in ``self._product_event_names`` -- the behavioral events
        followed by any spontaneous-mode ones -- so concatenation across events is deterministic.
        """
        event_order = {event_name: index for index, event_name in enumerate(self._product_event_names)}
        groups: dict[tuple, list[dict]] = {}
        for entry in entries:
            key = tuple(entry[field] for field in key_fields)
            groups.setdefault(key, []).append(entry)
        for entry_list in groups.values():
            entry_list.sort(key=lambda entry: event_order[entry["event"]])
        return groups

    def _concatenate_event_matrices(self, entries: list[dict], stub_test: bool) -> dict:
        """Read each event's PSTH/cross-correlation table and concatenate across events.

        PSTH and cross-correlation files share a layout: an x-axis column ``timestamps``, one column
        per trial labeled by its onset time, and an across-trial ``mean``/``err``. When GuPPy bins
        trials, a ``binned_`` file beside each one holds the same ``timestamps`` followed by a
        ``bin_(a-b)``/``bin_err_(a-b)`` pair per bin. Trials and bins are concatenated across events
        (each column labeled by its event); the per-event ``mean``/``err`` become one column per event.
        """
        axis = None
        traces_blocks: list[np.ndarray] = []
        trial_onset_times: list[float] = []
        trial_event_names: list[str] = []
        mean_columns: list[np.ndarray] = []
        error_columns: list[np.ndarray] = []
        summary_event_names: list[str] = []
        bin_edges_blocks: list[np.ndarray] = []
        binned_value_blocks: list[np.ndarray] = []
        binned_error_blocks: list[np.ndarray] = []
        bin_event_names: list[str] = []

        for entry in entries:
            event_name = entry["event"]
            dataframe, binned_dataframe = self._read_event_matrix(entry)
            if stub_test:
                dataframe = dataframe.iloc[: min(len(dataframe), 100)]

            event_axis = dataframe["timestamps"].to_numpy(dtype=np.float64)
            if axis is None:
                axis = event_axis
            else:
                assert np.array_equal(axis, event_axis), (
                    f"GuPPy event files for one condition must share an identical x-axis to be "
                    f"concatenated across events, but '{entry['path'].name}' differs."
                )

            trial_columns = [column for column in dataframe.columns if column not in _PSTH_NON_TRIAL_COLUMNS]
            traces_blocks.append(dataframe[trial_columns].to_numpy(dtype=np.float64))
            trial_onset_times.extend(float(column) for column in trial_columns)
            trial_event_names.extend([event_name] * len(trial_columns))

            mean_columns.append(dataframe["mean"].to_numpy(dtype=np.float64))
            error_columns.append(dataframe["err"].to_numpy(dtype=np.float64))
            summary_event_names.append(event_name)

            if binned_dataframe is not None:
                binned_dataframe = binned_dataframe.iloc[: len(dataframe)]
                bin_labels = [column for column in binned_dataframe.columns if column.startswith("bin_(")]
                bin_edges_blocks.append(self._bin_edges(bin_labels))
                binned_value_blocks.append(binned_dataframe[bin_labels].to_numpy(dtype=np.float64))
                error_labels = [label.replace("bin_(", "bin_err_(", 1) for label in bin_labels]
                binned_error_blocks.append(binned_dataframe[error_labels].to_numpy(dtype=np.float64))
                bin_event_names.extend([event_name] * len(bin_labels))

        concatenated = dict(
            axis=axis,
            traces=np.concatenate(traces_blocks, axis=1),
            trial_onset_times=np.array(trial_onset_times, dtype=np.float64),
            trial_event_names=trial_event_names,
            mean=np.stack(mean_columns, axis=1),
            error=np.stack(error_columns, axis=1),
            summary_event_names=summary_event_names,
        )
        if bin_edges_blocks:
            concatenated.update(
                bin_edges=np.concatenate(bin_edges_blocks, axis=0),
                binned_value=np.concatenate(binned_value_blocks, axis=1),
                binned_error=np.concatenate(binned_error_blocks, axis=1),
                bin_event_names=bin_event_names,
            )
        return concatenated

    @staticmethod
    def _read_table(path: Path, **csv_options) -> pandas.DataFrame:
        """Read one GuPPy results table, from its CSV or, for a run from before GuPPy wrote CSV, its ``.h5``.

        ``csv_options`` are passed to ``pandas.read_csv``; a ``.h5`` table stores its index and dtypes.
        """
        if path.suffix == LEGACY_TABLE_SUFFIX:
            return pandas.read_hdf(path)
        return pandas.read_csv(path, **csv_options)

    @staticmethod
    def _read_event_matrix(entry: dict) -> tuple[pandas.DataFrame, pandas.DataFrame | None]:
        """Read a PSTH or cross-correlation table and its ``binned_`` table, None when GuPPy did not bin trials."""
        if entry["path"].suffix == LEGACY_TABLE_SUFFIX:
            return split_legacy_event_matrix(pandas.read_hdf(entry["path"]))
        dataframe = pandas.read_csv(entry["path"])
        binned_dataframe = None if entry["binned_path"] is None else pandas.read_csv(entry["binned_path"])
        return dataframe, binned_dataframe

    @staticmethod
    def _read_peak_auc(entry: dict) -> tuple[pandas.DataFrame, pandas.DataFrame | None]:
        """Read a peak/AUC table and its ``binned_`` table, None when GuPPy did not bin trials."""
        if entry["path"].suffix == LEGACY_TABLE_SUFFIX:
            return split_legacy_peak_auc(pandas.read_hdf(entry["path"]))
        dataframe = pandas.read_csv(entry["path"], dtype=dict(session=str, trial=str))
        if entry["binned_path"] is None:
            return dataframe, None
        return dataframe, pandas.read_csv(entry["binned_path"], dtype=dict(session=str, bin=str))

    @staticmethod
    def _bin_edges(bin_labels: list[str]) -> np.ndarray:
        """Return the ``(num_bins, 2)`` edges of GuPPy trial-bin labels ``bin_(<start>-<stop>)``."""
        return np.array(
            [[float(edge) for edge in _BIN_LABEL_PATTERN.fullmatch(label).groups()] for label in bin_labels],
            dtype=np.float64,
        )

    def _build_peak_auc(
        self,
        *,
        ndx_guppy,
        entries: list[dict],
        name: str,
        description: str,
        recording_site: str,
        trace_type: str,
        recording_sites_table,
        events_table,
        bin_basis: str,
    ):
        """Build a full-fidelity GuppyPeakAUC for one (recording_site, trace_type) condition, concatenated across events.

        Each event's ``peak_AUC_*.csv`` has a ``session`` and a ``trial`` column identifying the row
        (the trial's onset time, or ``mean`` for the row computed on the mean PSTH), then the
        per-window metrics ``peak_pos_<w>`` / ``peak_neg_<w>`` / ``area_<w>``. When GuPPy bins trials,
        ``binned_peak_AUC_*.csv`` holds the same metrics with a ``bin`` column (``bin_(a-b)``) in place
        of ``trial``. Per-trial and per-bin columns are concatenated across events (each labeled by its
        event); each event's mean becomes one column of the mean_* metrics.
        """
        window_start, window_stop = self._peak_windows()
        window_count = window_start.shape[0]

        def matrix(metric_prefix: str, rows: pandas.DataFrame) -> np.ndarray:
            """Return the ``(num_windows, num_rows)`` values of one metric."""
            columns = [f"{metric_prefix}_{window + 1}" for window in range(window_count)]
            return rows[columns].to_numpy(dtype=np.float64).T

        peak_positive_blocks: list[np.ndarray] = []
        peak_negative_blocks: list[np.ndarray] = []
        area_blocks: list[np.ndarray] = []
        trial_onset_times: list[float] = []
        trial_event_names: list[str] = []
        mean_peak_positive_columns: list[np.ndarray] = []
        mean_peak_negative_columns: list[np.ndarray] = []
        mean_area_columns: list[np.ndarray] = []
        summary_event_names: list[str] = []
        bin_edges_blocks: list[np.ndarray] = []
        binned_peak_positive_blocks: list[np.ndarray] = []
        binned_peak_negative_blocks: list[np.ndarray] = []
        binned_area_blocks: list[np.ndarray] = []
        bin_event_names: list[str] = []

        for entry in entries:
            event_name = entry["event"]
            dataframe, bin_rows = self._read_peak_auc(entry)
            is_mean_row = dataframe["trial"] == "mean"
            trial_rows = dataframe[~is_mean_row]
            mean_rows = dataframe[is_mean_row]

            peak_positive_blocks.append(matrix("peak_pos", trial_rows))
            peak_negative_blocks.append(matrix("peak_neg", trial_rows))
            area_blocks.append(matrix("area", trial_rows))
            trial_onset_times.extend(float(trial) for trial in trial_rows["trial"])
            trial_event_names.extend([event_name] * len(trial_rows))

            mean_peak_positive_columns.append(matrix("peak_pos", mean_rows).reshape(-1))
            mean_peak_negative_columns.append(matrix("peak_neg", mean_rows).reshape(-1))
            mean_area_columns.append(matrix("area", mean_rows).reshape(-1))
            summary_event_names.append(event_name)

            if bin_rows is not None:
                bin_edges_blocks.append(self._bin_edges(list(bin_rows["bin"])))
                binned_peak_positive_blocks.append(matrix("peak_pos", bin_rows))
                binned_peak_negative_blocks.append(matrix("peak_neg", bin_rows))
                binned_area_blocks.append(matrix("area", bin_rows))
                bin_event_names.extend([event_name] * len(bin_rows))

        kwargs = dict(
            name=name,
            description=description,
            trace_type=trace_type,
            unit="a.u.",
            recording_site=self._recording_site_reference(recording_sites_table, [recording_site]),
            event=self._event_reference(events_table, trial_event_names, recording_site=recording_site),
            summary_event=self._event_reference(
                events_table, summary_event_names, name="summary_event", recording_site=recording_site
            ),
            window_start=window_start,
            window_stop=window_stop,
            trial_onset_times=np.array(trial_onset_times, dtype=np.float64),
            peak_positive=np.concatenate(peak_positive_blocks, axis=1),
            peak_negative=np.concatenate(peak_negative_blocks, axis=1),
            area_under_curve=np.concatenate(area_blocks, axis=1),
            mean_peak_positive=np.stack(mean_peak_positive_columns, axis=1),
            mean_peak_negative=np.stack(mean_peak_negative_columns, axis=1),
            mean_area_under_curve=np.stack(mean_area_columns, axis=1),
        )
        if bin_edges_blocks:
            kwargs.update(
                bin_edges=np.concatenate(bin_edges_blocks, axis=0),
                bin_edges__bin_basis=bin_basis,
                bin_event=self._event_reference(
                    events_table, bin_event_names, name="bin_event", recording_site=recording_site
                ),
                binned_peak_positive=np.concatenate(binned_peak_positive_blocks, axis=1),
                binned_peak_negative=np.concatenate(binned_peak_negative_blocks, axis=1),
                binned_area_under_curve=np.concatenate(binned_area_blocks, axis=1),
            )
        return ndx_guppy.GuppyPeakAUC(**kwargs)
