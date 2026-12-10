# Restoring CLGN checkpoints

The checked-in JSON, RTL, ROMs and simulation fixtures work without PyTorch checkpoints. The optional `checkpoint.pt` files are stored separately. Use them to reproduce the PyTorch baseline check, regenerate ensemble ROMs or rerun the ensemble validation.

Run from the repository root with Python 3.10 or newer. Obtain `ZERO7_CLGN_checkpoints.zip` from the project team and keep it outside the checkout. Its SHA-256 is `3b0221bc72f3139020c60d3a0ae8c43a94b169fa04b3c4b3ea2048882286ed97`.

```sh
python scripts/restore_clgn.py --archive ../ZERO7_CLGN_checkpoints.zip
python scripts/restore_clgn.py --check
```

To install only the baseline, add `--baseline` to both commands. Each branch lists the files it needs in [checkpoints.json](checkpoints.json). The script validates the size and SHA-256 of each requested file before installation, uses only the specified archive entries, and refuses to overwrite a different local file. Restored checkpoints are ignored by Git.

If the ZIP is unavailable, `python scripts/restore_clgn.py --download` can retrieve the original files by their GitHub object IDs **while they remain available**. GitHub may remove unreferenced objects. Keep the team archive for long-term reproducibility. The downloader uses the same pinned checksums as the offline installer.

With NumPy and PyTorch installed, run `python python/l02_lgn.py verify` for the baseline. Checkpoints are only needed for the optional model steps. Do not load untrusted PyTorch files or commit the archive, extracted weights or local datasets.
