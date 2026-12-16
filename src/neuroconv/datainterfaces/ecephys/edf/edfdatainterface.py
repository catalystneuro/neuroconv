from datetime import date
from typing import Literal

from pydantic import FilePath
from pynwb import NWBFile

from ..baserecordingextractorinterface import BaseRecordingExtractorInterface
from ....tools import get_package
from ....utils import DeepDict

# EDF+ writes the month as an English abbreviation, so it is mapped rather than read with ``%b``, which
# goes through ``LC_TIME`` and would fail on a machine not running an English locale.
# TODO: nothing tests this. Asserting it needs a non-English locale, which no runner image ships, so the
# test has to come with a `locale-gen` step in `testing.yml` and a fixture that restores `LC_TIME`.
_MONTH_NUMBERS = {
    name: number
    for number, name in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1
    )
}


def _parse_birthdate(birthdate: str) -> str | None:
    """Return an EDF+ birthdate as an ISO 8601 date, or ``None`` where the header does not state one.

    Parameters
    ----------
    birthdate : str
        The header's birthdate, which the readers hand back as ``"02 may 1951"``. EDF+ reserves ``"X"``
        for a field the recording does not state, and a file written outside the spec can hold anything,
        since it is a free-text patient field.

    Returns
    -------
    str or None
        The date as ``"1951-05-02"``, or ``None`` where the value is absent or not a date. It is returned
        as a string because that is what the metadata schema declares; the conversion to a ``datetime``
        happens once, where the subject is written.
    """
    parts = birthdate.strip().split()
    if len(parts) != 3:
        return None

    day, month_name, year = parts
    month = _MONTH_NUMBERS.get(month_name.lower())
    if month is None or not (day.isdigit() and year.isdigit()):
        return None

    try:
        return date(year=int(year), month=month, day=int(day)).isoformat()
    except ValueError:  # A day the month does not have.
        return None


class EDFRecordingInterface(BaseRecordingExtractorInterface):
    """
    Data interface class for converting European Data Format (EDF) data.

    Uses the :py:func:`~spikeinterface.extractors.read_edf` reader from SpikeInterface.

    Not supported on M1 macs.
    """

    display_name = "EDF Recording"
    keywords = BaseRecordingExtractorInterface.keywords + ("European Data Format",)
    associated_suffixes = (".edf",)
    info = "Interface for European Data Format (EDF) recording data."

    @classmethod
    def get_source_schema(cls) -> dict:
        source_schema = super().get_source_schema()
        source_schema["properties"]["file_path"]["description"] = "Path to the .edf file."
        return source_schema

    @classmethod
    def get_stream_names(cls, file_path: FilePath) -> list[str]:
        """
        Get the names of the streams available in an EDF file.

        A stream is a set of channels that share a sampling rate, so a file that sampled some of
        its signals at a different rate than the rest carries more than one.

        Parameters
        ----------
        file_path : FilePath
            Path to the EDF file

        Returns
        -------
        list of str
            List of the stream names in the EDF file
        """
        from spikeinterface.extractors.extractor_classes import EDFRecordingExtractor

        stream_names, _ = EDFRecordingExtractor.get_streams(file_path=file_path)
        return stream_names

    @staticmethod
    def get_available_channel_ids(file_path: FilePath) -> list:
        """
        Get all available channel names from an EDF file.

        The names span the whole file. A file that sampled some of its signals at a different rate
        than the rest holds them in separate streams, and an interface reads one stream at a time, so
        the channels of the stream it holds are a subset of these. They are read from the file's
        header, so this works on a file with more than one stream.

        Parameters
        ----------
        file_path : FilePath
            Path to the EDF file

        Returns
        -------
        list
            List of all channel names in the EDF file
        """
        from pyedflib import EdfReader

        edf_reader = EdfReader(str(file_path))
        try:
            channel_names = edf_reader.getSignalLabels()
        finally:
            # EDFlib refuses to open a file it already has open, so the handle is released here
            # rather than left to garbage collection.
            edf_reader.close()

        return channel_names

    @classmethod
    def get_extractor_class(cls):
        from spikeinterface.extractors.extractor_classes import EDFRecordingExtractor

        return EDFRecordingExtractor

    def _initialize_extractor(self, interface_kwargs: dict):
        """Override to add use_names_as_ids and pop channels_to_skip."""
        self.extractor_kwargs = interface_kwargs.copy()
        self.extractor_kwargs.pop("verbose", None)
        self.extractor_kwargs.pop("es_key", None)
        self.extractor_kwargs.pop("channels_to_skip")
        self.extractor_kwargs["all_annotations"] = True
        self.extractor_kwargs["use_names_as_ids"] = True

        extractor_class = self.get_extractor_class()
        extractor_instance = extractor_class(**self.extractor_kwargs)
        return extractor_instance

    def __init__(
        self,
        file_path: FilePath,
        *,
        verbose: bool = False,
        es_key: str | None = None,
        metadata_key: str | None = None,
        channels_to_skip: list | None = None,
        stream_name: str | None = None,
        channels_to_exclude: list | None = None,
    ):
        """
        Load and prepare data for EDF.
        Currently, only continuous EDF+ files (EDF+C) and original EDF files (EDF) are supported


        Parameters
        ----------
        file_path : str or Path
            Path to the edf file
        verbose : bool, default: False
            Allows verbose.
        es_key : str, default: "ElectricalSeries"
            Key for the ElectricalSeries metadata
        metadata_key : str, optional
            Key that indexes this interface's entries in the dict-based metadata. Defaults to
            ``"edf_recording"``.
        channels_to_skip : list, default: None
            Kept for backwards compatibility. It means the same as ``channels_to_exclude``, which is the
            argument to use.
        stream_name : str, optional
            Name of the stream to read, as returned by ``get_stream_names``. A file that sampled some
            of its signals at a different rate than the rest carries more than one stream and cannot
            be read without naming one, since a single recording holds a single sampling rate.
        channels_to_exclude : list, optional
            Channels to leave out, by the ids in ``channel_ids``. Every other channel is converted. A name that
            is not one of the interface's channels raises.
        """

        get_package(
            package_name="pyedflib",
            excluded_platforms_and_python_versions=dict(darwin=dict(arm=["3.9"])),
        )

        # `channels_to_exclude` is the intended argument. `channels_to_skip` is the older name for the same
        # thing, kept only for backwards compatibility, so it is translated into `channels_to_exclude`.
        if channels_to_skip and channels_to_exclude:
            raise ValueError("Pass `channels_to_exclude` only. `channels_to_skip` is its older name.")
        if channels_to_skip:
            channels_to_exclude = channels_to_skip

        if metadata_key is None:
            metadata_key = "edf_recording"

        super().__init__(
            file_path=file_path,
            verbose=verbose,
            es_key=es_key,
            metadata_key=metadata_key,
            channels_to_skip=channels_to_skip,
            stream_name=stream_name,
        )

        neo_reader = self.recording_extractor.neo_reader
        self.edf_header = dict(neo_reader.edf_header)
        # EDFlib counts the start's fraction of a second in units of 100 ns, and pyedflib 0.1.42 divides it by 100
        # instead of 10 to get microseconds (https://github.com/holgern/pyedflib/pull/315), so a start at 0.39 s
        # past the second reads as 0.039 s. The fraction is taken from the raw count instead. This is done before
        # channels are excluded, which replaces the extractor that holds the reader.
        # TODO: remove this correction once the pyedflib floor is a release that includes that pull request (merged
        # upstream on 2026-07-28, not in any release as of 0.1.42), and use the header's `startdate` as given.
        self.edf_header["startdate"] = self.edf_header["startdate"].replace(
            microsecond=neo_reader.edf_reader.starttime_subsecond // 10
        )

        self._exclude_channels(channels_to_exclude)

    def extract_nwb_file_metadata(self) -> dict:
        # The header names a single technician, while experimenter is a list of names.
        technician = self.edf_header["technician"]
        nwbfile_metadata = dict(
            session_start_time=self.edf_header["startdate"],
            experimenter=[technician] if technician else None,
        )

        # Filter empty values
        nwbfile_metadata = {property: value for property, value in nwbfile_metadata.items() if value}

        return nwbfile_metadata

    def extract_subject_metadata(self) -> dict:
        # The readers normalize the patient field's sex code to a word, and only wrote it under
        # "gender" before pyedflib 0.1.36. A file that does not state it leaves both empty.
        sex_in_header = self.edf_header.get("sex") or self.edf_header.get("gender") or ""

        subject_metadata = dict(
            subject_id=self.edf_header["patientcode"],
            sex={"male": "M", "female": "F"}.get(sex_in_header.lower()),
            date_of_birth=_parse_birthdate(self.edf_header.get("birthdate") or ""),
        )

        # Filter empty values
        subject_metadata = {property: value for property, value in subject_metadata.items() if value}

        return subject_metadata

    def get_metadata(self, *, use_new_metadata_format: bool = True) -> DeepDict:
        metadata = super().get_metadata(use_new_metadata_format=use_new_metadata_format)
        nwbfile_metadata = self.extract_nwb_file_metadata()
        metadata["NWBFile"].update(nwbfile_metadata)

        subject_metadata = self.extract_subject_metadata()
        # metadata is a DeepDict, which creates a key on access, so a file that carries no patient
        # information must not reach it at all or it gains an empty Subject.
        if subject_metadata:
            metadata["Subject"].update(subject_metadata)

        return metadata

    def add_to_nwbfile(
        self,
        nwbfile: NWBFile,
        metadata: dict | None = None,
        *,
        stub_test: bool = False,
        parent_container: Literal["acquisition", "processing/LFP", "processing/FilteredEphys"] = "acquisition",
        write_as: Literal["raw", "lfp", "processed"] | None = None,
        data_representation: Literal["digital_counts", "physical_units"] = "physical_units",
        write_electrical_series: bool = True,
        iterator_type: str | None = "v2",
        iterator_options: dict | None = None,
        always_write_timestamps: bool = False,
    ):
        """
        Add the EDF electrode channels to an NWB file as an ElectricalSeries.

        Parameters
        ----------
        nwbfile : NWBFile
            NWBFile to which the recording information is to be added.
        metadata : dict, optional
            Metadata info for constructing the NWB file.
        stub_test : bool, default: False
            If True, will truncate the data to run the conversion faster and take up less memory.
        parent_container : {'acquisition', 'processing/LFP', 'processing/FilteredEphys'}, default: 'acquisition'
            Which NWB container to write the trace data to.
        write_as : {'raw', 'processed', 'lfp'}, optional
            Deprecated. Use ``parent_container`` instead. Will be removed in v0.12.0.
        data_representation : {'digital_counts', 'physical_units'}, default='physical_units'
            How the trace values are stored. EDF gives every channel its own gain and offset, and an
            ElectricalSeries holds a single offset, so the default stores float physical values with each
            channel's gain and offset applied. 'digital_counts' stores the raw integer samples and works only
            when every channel shares one offset.
        write_electrical_series : bool, default: True
            If False, only the device, electrode groups and electrodes are written.
        iterator_type : {'v2', None}, default: 'v2'
            The type of iterator for chunked data writing.
        iterator_options : dict, optional
            Options for controlling iterative write when iterator_type='v2'.
        always_write_timestamps : bool, default: False
            Set to True to always write timestamps instead of a starting time and a rate.
        """
        super().add_to_nwbfile(
            nwbfile=nwbfile,
            metadata=metadata,
            stub_test=stub_test,
            parent_container=parent_container,
            write_as=write_as,
            data_representation=data_representation,
            write_electrical_series=write_electrical_series,
            iterator_type=iterator_type,
            iterator_options=iterator_options,
            always_write_timestamps=always_write_timestamps,
        )
