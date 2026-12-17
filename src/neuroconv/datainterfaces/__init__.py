# Behavior
from .behavior.anipose.aniposedatainterface import AniposeInterface
from .behavior.audio.audiointerface import AudioInterface
from .behavior.boris.borisdatainterface import BORISInterface
from .behavior.bsoid.bsoidinterface import BSOiDInterface
from .behavior.dannce.danncedatainterface import DANNCEInterface
from .behavior.deeplabcut.deeplabcutdatainterface import DeepLabCutInterface
from .behavior.ethovision.ethovisionmanualscoringinterface import (
    EthoVisionManualScoringInterface,
)
from .behavior.ethovision.ethovisiontrackinterface import EthoVisionTrackInterface
from .behavior.facemap.facemapdatainterface import FacemapInterface
from .behavior.fictrac.fictracdatainterface import FicTracDataInterface
from .behavior.lightningpose.lightningposedatainterface import (
    LightningPoseDataInterface,
)
from .behavior.medpc.medpcdatainterface import MedPCInterface
from .behavior.miniscope.miniscopedatainterface import MiniscopeBehaviorInterface
from .behavior.miniscope.miniscopeheadorientationinterface import MiniscopeHeadOrientationInterface
from .behavior.moseq.moseqkeypointsinterface import MoseqKeyPointsInterface
from .behavior.neuralynx.neuralynx_nvt_interface import NeuralynxNvtInterface
from .behavior.optitrack.optitrackdatainterface import OptiTrackInterface
from .behavior.sleap.sleapdatainterface import SLEAPInterface
from .behavior.vame.vamedatainterface import VameInterface
from .behavior.video.externalvideointerface import ExternalVideoInterface
from .behavior.video.internalvideointerface import InternalVideoInterface

# Ecephys
from .ecephys.alphaomega.alphaomegadatainterface import AlphaOmegaRecordingInterface
from .ecephys.axon.axonanaloginterface import AxonAnalogInterface
from .ecephys.axon.axondatainterface import AxonRecordingInterface
from .ecephys.axona.axonadatainterface import (
    AxonaLFPDataInterface,
    AxonaPositionDataInterface,
    AxonaRecordingInterface,
    AxonaUnitRecordingInterface,
)
from .ecephys.biocam.biocamdatainterface import BiocamRecordingInterface
from .ecephys.blackrock.blackrockdatainterface import (
    BlackrockRecordingInterface,
    BlackrockSortingInterface,
)
from .ecephys.cellexplorer.cellexplorerdatainterface import (
    CellExplorerLFPInterface,
    CellExplorerRecordingInterface,
    CellExplorerSortingInterface,
)
from .ecephys.edf.edfdatainterface import EDFRecordingInterface
from .ecephys.edf.edfanaloginterface import EDFAnalogInterface
from .ecephys.edf.edfeventsinterface import EDFEventsInterface
from .ecephys.intan.intandatainterface import IntanRecordingInterface
from .ecephys.intan.intananaloginterface import IntanAnalogInterface
from .ecephys.intan.intananalogueventsinterface import IntanAnalogEventsInterface
from .ecephys.intan.intandigitalinterface import IntanDigitalInterface
from .ecephys.intan.intanstiminterface import IntanStimInterface
from .ecephys.kilosort.kilosortdatainterface import KiloSortSortingInterface
from .ecephys.maxwell.maxonedatainterface import MaxOneRecordingInterface
from .ecephys.mda.mdadatainterface import MdaSortingInterface
from .ecephys.mcsraw.mcsrawdatainterface import MCSRawRecordingInterface
from .ecephys.mearec.mearecdatainterface import MEArecRecordingInterface
from .ecephys.neuralynx.neuralynxdatainterface import (
    NeuralynxRecordingInterface,
    NeuralynxSortingInterface,
)
from .ecephys.neuroexplorer.neuroexplorerdatainterface import NeuroExplorerSortingInterface
from .ecephys.neuroscope.neuroscopedatainterface import (
    NeuroScopeLFPInterface,
    NeuroScopeRecordingInterface,
    NeuroScopeSortingInterface,
)
from .ecephys.openephys.openephybinarysanaloginterface import OpenEphysBinaryAnalogInterface
from .ecephys.openephys.openephysbinarydatainterface import (
    OpenEphysBinaryRecordingInterface,
)
from .ecephys.openephys.openephysdatainterface import OpenEphysRecordingInterface
from .ecephys.openephys.openephyslegacyanaloginterface import OpenEphysLegacyAnalogInterface
from .ecephys.openephys.openephyslegacydatainterface import (
    OpenEphysLegacyRecordingInterface,
)
from .ecephys.openephys.openephyssortingdatainterface import OpenEphysSortingInterface
from .ecephys.phy.phydatainterface import PhySortingInterface
from .ecephys.plexon.plexon2eventsinterface import Plexon2EventsInterface
from .ecephys.plexon.plexondatainterface import (
    Plexon2RecordingInterface,
    PlexonRecordingInterface,
    PlexonLFPInterface,
    PlexonSortingInterface,
)
from .ecephys.plexon.plexoneventsinterface import PlexonEventsInterface
from .ecephys.spike2.spike2datainterface import Spike2RecordingInterface
from .ecephys.spikegadgets.spikegadgetsdatainterface import (
    SpikeGadgetsRecordingInterface,
)
from .ecephys.spikeglx.spikeglxdatainterface import SpikeGLXRecordingInterface
from .ecephys.spikeglx.spikeglxnidqanaloginterface import SpikeGLXNIDQAnalogInterface
from .ecephys.spikeglx.spikeglxnidqeventsinterface import SpikeGLXNIDQEventsInterface
from .ecephys.spikeglx.spikeglxnidqinterface import SpikeGLXNIDQInterface
from .ecephys.spikeglx.spikeglxsyncchannelinterface import SpikeGLXSyncChannelInterface
from .ecephys.spikeglx.spikeglxsynceventsinterface import SpikeGLXSyncEventsInterface
from .ecephys.tdt.tdtdatainterface import TdtRecordingInterface
from .ecephys.whitematter.whitematterdatainterface import WhiteMatterRecordingInterface
from .ecephys.xclust.xclustdatainterface import XClustSortingInterface

# Icephys
from .icephys.abf.abfdatainterface import AbfInterface
from .icephys.axon.axonintracellularinterface import AxonIntracellularInterface
from .icephys.axon.axoneventsinterface import AxonEventsInterface
from .icephys.brukervoltagerecording.brukervoltagerecordinginterface import BrukerVoltageRecordingInterface
from .icephys.wavesurfer.wavesurferintracellularinterface import WaveSurferIntracellularInterface

# Ophys
from .ophys.brukertiff.brukertiffdatainterface import (
    BrukerTiffImagingInterface,
    BrukerTiffMultiPlaneImagingInterface,
    BrukerTiffSinglePlaneImagingInterface,
)
from .ophys.caiman.caimandatainterface import CaimanSegmentationInterface
from .ophys.cnmfe.cnmfedatainterface import CnmfeSegmentationInterface
from .ophys.extract.extractdatainterface import ExtractSegmentationInterface
from .ophys.femtonics.femtonicsdatainterface import FemtonicsImagingInterface
from .ophys.hdf5.hdf5datainterface import Hdf5ImagingInterface
from .ophys.inscopix.inscopixsegmentationdatainterface import InscopixSegmentationInterface
from .ophys.inscopix.inscopiximagingdatainterface import InscopixImagingInterface
from .ophys.inscopix.inscopixgpiodatainterface import InscopixGpioInterface
from .ophys.micromanagertiff.micromanagertiffdatainterface import (
    MicroManagerTiffImagingInterface,
)
from .ophys.minian.miniandatainterface import MinianSegmentationInterface
from .ophys.miniscope.miniscopeimagingdatainterface import MiniscopeImagingInterface
from .ophys.sbx.sbxdatainterface import SbxImagingInterface
from .ophys.scanimage.scanimageimaginginterfaces import (
    ScanImageImagingInterface,
    ScanImageLegacyImagingInterface,
)
from .ophys.sima.simadatainterface import SimaSegmentationInterface
from .ophys.suite2p.suite2pdatainterface import Suite2pSegmentationInterface
from .fiber_photometry.csv.csvfiberphotometrydatainterface import CSVFiberPhotometryInterface
from .fiber_photometry.csv.multifilecsvfiberphotometrydatainterface import (
    MultiFileCSVFiberPhotometryInterface,
)
from .fiber_photometry.doric.doricfiberphotometrydatainterface import DoricFiberPhotometryInterface
from .fiber_photometry.guppy.guppydatainterface import GuppyInterface
from .fiber_photometry.npm.npmfiberphotometrydatainterface import (
    NPMFiberPhotometryInterface,
)
from .fiber_photometry.pyphotometry.pyphotometrydatainterface import (
    PyPhotometryFiberPhotometryInterface,
)
from .fiber_photometry.tdt.tdtfiberphotometrydatainterface import TDTFiberPhotometryInterface
from .ophys.tiff.tiffdatainterface import TiffImagingInterface
from .ophys.thor.thordatainterface import ThorImagingInterface

# Image
from .image.externalimageinterface import ExternalImageInterface
from .image.imageinterface import ImageInterface

# Text
from .text.csv.csvtimeintervalsinterface import CsvTimeIntervalsInterface
from .text.excel.exceltimeintervalsinterface import ExcelTimeIntervalsInterface

# Events
from .events.blackrock_events.blackrockeventsdatainterface import (
    BlackrockEventsInterface,
)
from .events.csv_events.csveventsdatainterface import CSVEventsInterface
from .events.doric_events.doriccsveventsdatainterface import DoricCSVEventsInterface
from .events.doric_events.doriceventsdatainterface import DoricEventsInterface
from .events.medpc_events.medpceventsdatainterface import (
    MedPCArrayEventsInterface,
    MedPCPackedEventsInterface,
)
from .events.neuralynx_events.neuralynxeventsdatainterface import (
    NeuralynxEventsInterface,
)
from .events.neuroexplorer_events.neuroexplorereventsdatainterface import (
    NeuroExplorerEventsInterface,
)
from .events.npm_events.npmeventsdatainterface import NPMEventsInterface
from .events.openephys_events.openephysbinaryeventsdatainterface import (
    OpenEphysBinaryEventsInterface,
)
from .events.pyphotometry_events.pyphotometryeventsdatainterface import (
    PyPhotometryEventsInterface,
)
from .events.tdt_events.tdteventsdatainterface import TDTEventsInterface
from .events.inscopix_gpio_events.inscopixgpioeventsdatainterface import InscopixGpioEventsInterface

interface_list = [
    # Ecephys
    NeuralynxRecordingInterface,
    NeuralynxSortingInterface,
    NeuroExplorerSortingInterface,
    NeuroScopeRecordingInterface,
    NeuroScopeSortingInterface,
    NeuroScopeLFPInterface,
    Spike2RecordingInterface,
    SpikeGLXRecordingInterface,
    SpikeGLXNIDQAnalogInterface,
    SpikeGLXNIDQEventsInterface,
    SpikeGLXNIDQInterface,
    SpikeGLXSyncChannelInterface,
    SpikeGLXSyncEventsInterface,
    SpikeGadgetsRecordingInterface,
    IntanRecordingInterface,
    IntanAnalogInterface,
    IntanAnalogEventsInterface,
    IntanDigitalInterface,
    IntanStimInterface,
    CellExplorerSortingInterface,
    CellExplorerRecordingInterface,
    CellExplorerLFPInterface,
    BlackrockRecordingInterface,
    BlackrockSortingInterface,
    OpenEphysRecordingInterface,
    OpenEphysBinaryRecordingInterface,
    OpenEphysLegacyRecordingInterface,
    OpenEphysSortingInterface,
    OpenEphysBinaryAnalogInterface,
    OpenEphysLegacyAnalogInterface,
    PhySortingInterface,
    KiloSortSortingInterface,
    MdaSortingInterface,
    AxonaRecordingInterface,
    AxonaPositionDataInterface,
    AxonaLFPDataInterface,
    AxonaUnitRecordingInterface,
    EDFRecordingInterface,
    EDFAnalogInterface,
    TdtRecordingInterface,
    PlexonRecordingInterface,
    PlexonLFPInterface,
    Plexon2RecordingInterface,
    PlexonSortingInterface,
    BiocamRecordingInterface,
    AlphaOmegaRecordingInterface,
    AxonRecordingInterface,
    AxonAnalogInterface,
    MEArecRecordingInterface,
    MCSRawRecordingInterface,
    MaxOneRecordingInterface,
    WhiteMatterRecordingInterface,
    XClustSortingInterface,
    # Icephys
    AbfInterface,
    AxonIntracellularInterface,
    BrukerVoltageRecordingInterface,
    WaveSurferIntracellularInterface,
    # Ophys
    CaimanSegmentationInterface,
    CnmfeSegmentationInterface,
    ExtractSegmentationInterface,
    FemtonicsImagingInterface,
    InscopixSegmentationInterface,
    SimaSegmentationInterface,
    Suite2pSegmentationInterface,
    SbxImagingInterface,
    TiffImagingInterface,
    Hdf5ImagingInterface,
    InscopixImagingInterface,
    InscopixGpioInterface,
    ScanImageImagingInterface,
    ScanImageLegacyImagingInterface,
    BrukerTiffImagingInterface,
    BrukerTiffMultiPlaneImagingInterface,
    BrukerTiffSinglePlaneImagingInterface,
    MicroManagerTiffImagingInterface,
    MiniscopeImagingInterface,
    CSVFiberPhotometryInterface,
    MultiFileCSVFiberPhotometryInterface,
    DoricFiberPhotometryInterface,
    TDTFiberPhotometryInterface,
    NPMFiberPhotometryInterface,
    PyPhotometryFiberPhotometryInterface,
    GuppyInterface,
    MinianSegmentationInterface,
    ThorImagingInterface,
    # Behavior
    AniposeInterface,
    BORISInterface,
    ExternalVideoInterface,
    InternalVideoInterface,
    AudioInterface,
    DANNCEInterface,
    DeepLabCutInterface,
    SLEAPInterface,
    MiniscopeBehaviorInterface,
    MiniscopeHeadOrientationInterface,
    EthoVisionTrackInterface,
    EthoVisionManualScoringInterface,
    FicTracDataInterface,
    NeuralynxNvtInterface,
    LightningPoseDataInterface,
    FacemapInterface,
    MedPCInterface,
    VameInterface,
    MoseqKeyPointsInterface,
    BSOiDInterface,
    OptiTrackInterface,
    # Text
    CsvTimeIntervalsInterface,
    ExcelTimeIntervalsInterface,
    # Image
    ImageInterface,
    ExternalImageInterface,
    # Events
    AxonEventsInterface,
    BlackrockEventsInterface,
    CSVEventsInterface,
    DoricCSVEventsInterface,
    DoricEventsInterface,
    EDFEventsInterface,
    MedPCArrayEventsInterface,
    MedPCPackedEventsInterface,
    NeuralynxEventsInterface,
    NeuroExplorerEventsInterface,
    NPMEventsInterface,
    OpenEphysBinaryEventsInterface,
    PlexonEventsInterface,
    Plexon2EventsInterface,
    PyPhotometryEventsInterface,
    TDTEventsInterface,
    InscopixGpioEventsInterface,
]

interfaces_by_category = dict(
    ecephys={
        interface.__name__.replace("RecordingInterface", ""): interface  # TODO: use removesuffix when 3.8 is dropped
        for interface in interface_list
        if "Recording" in interface.__name__
    },
    sorting={
        interface.__name__.replace("SortingInterface", ""): interface
        for interface in interface_list
        if "Sorting" in interface.__name__
    },
    imaging={
        interface.__name__.replace("ImagingInterface", ""): interface
        for interface in interface_list
        if "Imaging" in interface.__name__
    },
    segmentation={
        interface.__name__.replace("SegmentationInterface", ""): interface
        for interface in interface_list
        if "Segmentation" in interface.__name__
    },
    fiber_photometry={
        "DoricFiberPhotometry": DoricFiberPhotometryInterface,
        "TDTFiberPhotometry": TDTFiberPhotometryInterface,
        "NPMFiberPhotometry": NPMFiberPhotometryInterface,
        "PyPhotometryFiberPhotometry": PyPhotometryFiberPhotometryInterface,
        "CSVFiberPhotometry": CSVFiberPhotometryInterface,
        "MultiFileCSVFiberPhotometry": MultiFileCSVFiberPhotometryInterface,
    },
    analog=dict(
        OpenEphysAnalog=OpenEphysBinaryAnalogInterface,
        OpenEphysLegacyAnalog=OpenEphysLegacyAnalogInterface,
        AxonAnalog=AxonAnalogInterface,
        SpikeGLXNIDQ=SpikeGLXNIDQInterface,
        SpikeGLXNIDQAnalog=SpikeGLXNIDQAnalogInterface,
        SpikeGLXSync=SpikeGLXSyncChannelInterface,
        IntanAnalog=IntanAnalogInterface,
        IntanDigital=IntanDigitalInterface,
        IntanStim=IntanStimInterface,
        InscopixGpio=InscopixGpioInterface,
    ),
    icephys=dict(
        Abf=AbfInterface,
        AxonIntracellular=AxonIntracellularInterface,
        BrukerVoltageRecording=BrukerVoltageRecordingInterface,
        WaveSurferIntracellular=WaveSurferIntracellularInterface,
    ),
    behavior=dict(
        Anipose=AniposeInterface,
        ExternalVideo=ExternalVideoInterface,
        InternalVideo=InternalVideoInterface,
        DANNCE=DANNCEInterface,
        DeepLabCut=DeepLabCutInterface,
        SLEAP=SLEAPInterface,
        EthoVisionTrack=EthoVisionTrackInterface,
        FicTrac=FicTracDataInterface,
        LightningPose=LightningPoseDataInterface,
        Vame=VameInterface,
        BORIS=BORISInterface,
        EthoVisionManualScoring=EthoVisionManualScoringInterface,
        MoseqKeyPoints=MoseqKeyPointsInterface,
        BSOiD=BSOiDInterface,
        OptiTrack=OptiTrackInterface,
        Facemap=FacemapInterface,
        # Text
        CsvTimeIntervals=CsvTimeIntervalsInterface,
        ExcelTimeIntervals=ExcelTimeIntervalsInterface,
        MedPC=MedPCInterface,
    ),
    image=dict(
        Image=ImageInterface,
        ExternalImage=ExternalImageInterface,
    ),
    events=dict(
        AxonEvents=AxonEventsInterface,
        BlackrockEvents=BlackrockEventsInterface,
        CSVEvents=CSVEventsInterface,
        DoricCSVEvents=DoricCSVEventsInterface,
        DoricEvents=DoricEventsInterface,
        EDFEvents=EDFEventsInterface,
        IntanAnalogEvents=IntanAnalogEventsInterface,
        MedPCArrayEvents=MedPCArrayEventsInterface,
        MedPCPackedEvents=MedPCPackedEventsInterface,
        NeuralynxEvents=NeuralynxEventsInterface,
        NeuroExplorerEvents=NeuroExplorerEventsInterface,
        NPMEvents=NPMEventsInterface,
        OpenEphysBinaryEvents=OpenEphysBinaryEventsInterface,
        PlexonEvents=PlexonEventsInterface,
        Plexon2Events=Plexon2EventsInterface,
        PyPhotometryEvents=PyPhotometryEventsInterface,
        SpikeGLXNIDQEvents=SpikeGLXNIDQEventsInterface,
        SpikeGLXSyncEvents=SpikeGLXSyncEventsInterface,
        TDTEvents=TDTEventsInterface,
        InscopixGpioEvents=InscopixGpioEventsInterface,
    ),
)
