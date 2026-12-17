.. _conversion_gallery:

Conversion Gallery
==================

The examples here are guaranteed to be running correctly with our testing suite. Their aim is to be a showcase of the
library capabilities and to get you to hit the ground running with your own conversion.

Extracellular electrophysiology
-------------------------------

Recording
~~~~~~~~~

.. toctree::
    :maxdepth: 1

    AlphaOmega <recording/alphaomega>
    Axon <recording/axon>
    Axona <recording/axona>
    Biocam <recording/biocam>
    Blackrock <recording/blackrock>
    European Data Format (EDF) <recording/edf>
    Intan <recording/intan>
    MaxOne <recording/maxwell>
    MCSRaw <recording/mcsraw>
    MEArec <recording/mearec>
    Neuralynx <recording/neuralynx>
    NeuroScope <recording/neuroscope>
    OpenEphys <recording/openephys>
    Plexon <recording/plexon>
    Plexon2 <recording/plexon2>
    Spike2 <recording/spike2>
    Spikegadgets <recording/spikegadgets>
    SpikeGLX <recording/spikeglx>
    Tucker-Davis Technologies (TDT) <recording/tdt>
    White Matter <recording/whitematter>

Sorting
~~~~~~~

.. toctree::
    :maxdepth: 1

    Blackrock  <sorting/blackrock>
    Cell Explorer <sorting/cellexplorer>
    KiloSort <sorting/kilosort>
    MountainSort <sorting/mda>
    Neuralynx <sorting/neuralynx>
    NeuroExplorer <sorting/neuroexplorer>
    NeuroScope <sorting/neuroscope>
    Phy <sorting/phy>
    Plexon <sorting/plexon>
    XClust <sorting/xclust>

Intracellular electrophysiology
-------------------------------

.. toctree::
    :maxdepth: 1

    Axon Binary Format (ABF) <recording/abf>
    Bruker VoltageRecording <recording/brukervoltagerecording>
    WaveSurfer <recording/wavesurfer>

Optical physiology
------------------

Imaging
~~~~~~~

.. toctree::
    :maxdepth: 1

    Bruker <imaging/brukertiff>
    Femtonics <imaging/femtonics>
    HDF5 <imaging/hdf5imaging>
    Micro-Manager <imaging/micromanagertiff>
    Miniscope <imaging/miniscope>
    Inscopix <imaging/inscopix>
    Scanbox <imaging/scanbox>
    ScanImage <imaging/scanimage>
    Thor <imaging/thor>
    Tiff <imaging/tiff>

Segmentation
~~~~~~~~~~~~

.. toctree::
    :maxdepth: 1

    Caiman <segmentation/caiman>
    CNMFE <segmentation/cnmfe>
    EXTRACT <segmentation/extract>
    Inscopix <segmentation/inscopix>
    Suite2P <segmentation/suite2p>

.. _conversion_gallery_fiber_photometry:

Fiber Photometry
~~~~~~~~~~~~~~~~

.. toctree::
    :maxdepth: 1

    Doric <fiberphotometry/doric_fp>
    TDT <fiberphotometry/tdt_fp>
    NPM <fiberphotometry/npm_fp>
    pyPhotometry <fiberphotometry/pyphotometry_fp>
    CSV <fiberphotometry/csv_fp>
    GuPPy <fiberphotometry/guppy_fp>

.. _conversion_gallery_pose_estimation:

Pose estimation
---------------

Keypoint estimation
~~~~~~~~~~~~~~~~~~~

.. toctree::
    :maxdepth: 1

    Anipose <behavior/anipose>
    DANNCE <behavior/dannce>
    DeepLabCut <behavior/deeplabcut>
    LightningPose <behavior/lightningpose>
    SLEAP <behavior/sleap>

Behavioral segmentation
~~~~~~~~~~~~~~~~~~~~~~~

.. toctree::
    :maxdepth: 1

    B-SOiD <behavior/bsoid>
    VAME <behavior/vame>
    keypoint-MoSeq <behavior/moseq_keypoints>

Behavior
--------

.. toctree::
    :maxdepth: 1

    Audio <behavior/audio>
    BORIS <behavior/boris>
    EthoVision <behavior/ethovision>
    Facemap <behavior/facemap>
    FicTrac <behavior/fictrac>
    Neuralynx NVT <behavior/neuralynx_nvt>
    OptiTrack <behavior/optitrack>
    Videos <behavior/video>
    MedPC <behavior/medpc>


Events
------

.. toctree::
    :maxdepth: 1

    Axon <events/axon_events>
    Blackrock <events/blackrock_events>
    CSV <events/csv_events>
    Doric <events/doric_events>
    EDF+ and BDF+ <events/edf_events>
    Inscopix GPIO <events/inscopix_gpio>
    Intan <events/intan_events>
    MedPC <events/medpc_events>
    Neuralynx <events/neuralynx_events>
    NeuroExplorer <events/neuroexplorer_events>
    NPM <events/npm_events>
    OpenEphys Binary <events/openephys_events>
    Plexon <events/plexon_events>
    Plexon2 <events/plexon2_events>
    pyPhotometry <events/pyphotometry_events>
    SpikeGLX <events/spikeglx_events>
    TDT <events/tdt_events>


Image
-----

.. toctree::
    :maxdepth: 1

    Image (png, jpeg, tiff, etc) <imaging/image>

Text
----

.. toctree::
    :maxdepth: 1

    CSV <text/csv>
    Excel <text/excel>

Common interface combinations
-----------------------------

.. toctree::
    :maxdepth: 1

    combinations/spikeglx_and_phy
    combinations/tiff_and_suite2p
    combinations/ecephys_pose_estimation

.. note::
    If you do not see the format you need, feel free to `request it <https://github.com/catalystneuro/neuroconv/issues/new?assignees=&labels=enhancement,data+interfaces&template=format_request.yml>`_ or
    :ref:`build-data-interface`.
