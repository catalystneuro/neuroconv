Project Structure
=================

A data interface reads one source format and adds its data and metadata to
an NWB file. A converter coordinates one or more interfaces to assemble the
file. Use ``NWBConverter`` to declare interface classes and initialize them
from source data, or ``ConverterPipe`` to combine interfaces that are already
initialized. The diagram shows two format-specific interfaces as examples.

.. mermaid::

   classDiagram
       BaseDataInterface <|-- BaseTemporalAlignmentInterface
       BaseTemporalAlignmentInterface <|-- BaseExtractorInterface
       BaseTemporalAlignmentInterface <|-- AudioInterface
       BaseExtractorInterface <|-- BaseRecordingExtractorInterface
       BaseRecordingExtractorInterface <|-- BlackrockRecordingInterface
       NWBConverter <|-- ConverterPipe
       NWBConverter "1" o-- "0..*" BaseDataInterface : coordinates
