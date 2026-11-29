"""Read-only, stdlib-only reader for the Loomy DYO ground-truth **test data** and exporter to workbench bundles.

This path bypasses the Loomy runtime on purpose (decision 0001 prefers Loomy for production; this is only a way to
look at the real test data shipped in the reference project on a workstation without pyarrow / numpy / torch).

Modules:
  paths    long-path / symlink helpers (the test data uses git symlinks and > 260-char paths)
  snappy   raw snappy block decompression (parquet codec 1)
  thrift   Thrift compact protocol decoder (parquet footer and page headers)
  parquet  minimal parquet reader (PLAIN / dictionary / RLE levels, data page v1/v2, nested structs/lists/maps)
  delta    Delta Lake log replay (active file set) -> rows (+ partition values)
  lzf      LZF decompression (PCD ``binary_compressed``)
  pcd      PCD 0.7 reader (ascii / binary / binary_compressed)
  dataset  Loomy DYO test-data semantics: streams, samples, frames, calibration, labels, odometry
  export   CLI: dataset -> schema 1.2/1.4 workbench bundle under artifacts/runs/
"""

LOOMY_DIRECT_VERSION = "0.1.0"
