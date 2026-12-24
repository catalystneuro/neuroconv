from pydantic import FilePath

from ..baserecordingextractorinterface import BaseRecordingExtractorInterface
from ....utils import DeepDict


class Med64RecordingInterface(BaseRecordingExtractorInterface):
    """
    Primary data interface class for converting MED64 data from the Mobius software (Alpha MED Scientific).

    Uses the :py:func:`~spikeinterface.extractors.read_med64` reader from SpikeInterface.
    """

    display_name = "MED64 Recording"
    keywords = BaseRecordingExtractorInterface.keywords + ("Alpha MED Scientific", "Mobius")
    associated_suffixes = (".modat",)
    info = "Interface for MED64 recording data."

    @classmethod
    def get_extractor_class(cls):
        from spikeinterface.extractors.extractor_classes import Med64RecordingExtractor

        return Med64RecordingExtractor

    @classmethod
    def get_source_schema(cls) -> dict:
        schema = super().get_source_schema()
        schema["properties"]["file_path"]["description"] = "Path to the .modat file."
        return schema

    def __init__(
        self,
        file_path: FilePath,
        *,
        verbose: bool = False,
        metadata_key: str | None = None,
        channels_to_exclude: list | None = None,
    ):
        """
        Load and prepare data for MED64.

        Parameters
        ----------
        file_path : string or Path
            Path to the .modat file.
        verbose : bool, default: False
            Allows verbose.
        metadata_key : str, optional
            Key that indexes this interface's entries in the dict-based metadata. Defaults to
            ``"med64_recording"``.
        channels_to_exclude : list, optional
            Channels to leave out, by the ids in ``channel_ids``. Every other channel is converted. A name that
            is not one of the interface's channels raises.
        """

        if metadata_key is None:
            metadata_key = "med64_recording"

        super().__init__(file_path=file_path, verbose=verbose, metadata_key=metadata_key)

        # Read here because excluding channels replaces the extractor that holds the reader
        self._session_start_time = self.recording_extractor.neo_reader.raw_annotations["blocks"][0]["rec_datetime"]

        self._exclude_channels(channels_to_exclude)

    def get_metadata(self) -> DeepDict:
        metadata = super().get_metadata()
        if self._session_start_time is not None:
            metadata["NWBFile"]["session_start_time"] = self._session_start_time
        return metadata
