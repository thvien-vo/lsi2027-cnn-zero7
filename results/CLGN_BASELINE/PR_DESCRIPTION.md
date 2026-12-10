# Make L02 the CLGN baseline

Replace the active three-block L02 flow with the frozen four-block CLGN B0 baseline and its portable golden/generator/RTL checks. The canonical L02 JSON and commands now select CLGN. Keep the KD candidate separate, preserve L01/INT8/SPI/shared modules, and use Git history for the previous L02 instead of duplicating a legacy flow.

Use branch clgn-baseline and results/CLGN_BASELINE. Experiment seed information remains in metadata and limitations, not in branch or result-directory names. Models and RTL behavior are unchanged; archived PPA retains its original scope. No training, new test evaluation, remote push, PR or merge is part of this revision.
