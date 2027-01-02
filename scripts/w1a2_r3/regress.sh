#!/bin/bash
# Full W1A2-R3 regression: five modes at the real SPI rate, other byte rates, exact stop limits, the
# SPI top and the injected faults. About 40 minutes on two cores (JOBS=8 on a larger machine).
set -uo pipefail
cd "$(dirname "$0")" || exit 1
python3 check_inputs.py --count 58 || exit 1
python3 check_inputs.py --count 12 --spi || exit 1
e=0; . ../../tb/w1a2_r3/vec/limits.sh || exit 1
# Always run the documented set, even if a smoke-test override exists in the shell.
unset N EXTRA TAG ONLY
GAP=32 bash sim.sh 0 1 2 3 4 || e=1
N=12 GAP=0 TAG=_random bash sim.sh 3 || e=1
N=12 GAP=1 bash sim.sh 3 || e=1
# limits equal to the margins of two test images (continue only below), then one above them
N=12 GAP=1 TAG=_limit EXTRA="-GCHECK_INFO=0 -GM1=$LIM1 -GM2=$LIM2" bash sim.sh 3 || e=1
N=12 GAP=1 TAG=_limit_plus1 EXTRA="-GCHECK_INFO=0 -GM1=$((LIM1 + 1)) -GM2=$((LIM2 + 1))" bash sim.sh 3 || e=1
bash sim_spi.sh || e=1
bash mutate.sh || e=1
[ $e = 0 ] && echo REGRESSION_PASS || echo REGRESSION_FAIL; exit $e
