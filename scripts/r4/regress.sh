#!/bin/bash
# Full W1A2-R4 regression: five modes at the byte rate of SCLK 33.3 MHz, other byte rates, exact stop
# limits and the SPI top; with CIFAR=<folder cifar-10-batches-py> also the 200 test images of set200.csv.
# JOBS (default 2) simulations run at a time. About 20 minutes with JOBS=2, 3 minutes with JOBS=12.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
python3 scripts/r3/check_inputs.py --count 50 || exit 1          # R4 uses the vectors and weights of R3
python3 scripts/r4/check_thresholds.py || exit 1
. tb/r3/vec/limits.sh || exit 1
unset N EXTRA TAG
e=0; JOBS=${JOBS:-2}; part=$(( JOBS > 4 ? JOBS / 4 : 1 )); p=()
run() { if [ "$JOBS" -gt 4 ]; then "$@" & p+=($!); else "$@" || e=1; fi; }
S="bash scripts/r4/sim.sh"
run env JOBS=$part GAP=36 $S 0 1 2 3 4
run env N=12 GAP=0 TAG=_random $S 3
run env N=12 GAP=1 $S 3
# limits equal to the margins of two test images (continue only below), then one above them
run env N=12 GAP=1 TAG=_limit EXTRA="-GCHECK_INFO=0 -GM1=$LIM1 -GM2=$LIM2" $S 3
run env N=12 GAP=1 TAG=_limit_plus1 EXTRA="-GCHECK_INFO=0 -GM1=$((LIM1 + 1)) -GM2=$((LIM2 + 1))" $S 3
run env JOBS=$part bash scripts/r4/sim_spi.sh
for x in ${p[@]+"${p[@]}"}; do wait "$x" || e=1; done
if [ -n "${CIFAR:-}" ]; then python3 scripts/r4/run_set.py --cifar "$CIFAR" --jobs "$JOBS" || e=1
else echo "200-image set not run, set CIFAR=<folder cifar-10-batches-py>"; fi
[ $e = 0 ] && echo R4_REGRESSION_PASS || echo R4_REGRESSION_FAIL; exit $e
