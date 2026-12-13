# Compatibility verification

This historical check used the original clgn-baseline at ef2e508b4d96d939532f52672200f7f02e570783. That baseline already contained main at 6b5f6fad02fe1f91be42c17eebfa68ac9e74016c. All 656 baseline files other than the expanded README are unchanged. All 583 non-README files from main are unchanged. Those counts precede external checkpoint storage. The current checkout uses [separately restored checkpoints](../../../../models/clgn/README.md).

Verilator tests were rerun in this checkout with 8 exact core cases, 2 SPI cases, and 4 missing/corrupt expected-data rejection cases. Five runner checks pass. The INT8 packed-weight check passes all 17 layouts. The pipeline model reproduces all five archived convolution cycle measurements and the FC measurement.

The previous 2,000-image validation evaluation, checkpoint export and Vivado reports are preserved with their source hashes. This integration does not rerun training, Vivado implementation or physical-board tests.
