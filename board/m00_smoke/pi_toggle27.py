#!/usr/bin/env python3
"""Toggle GPIO27 of the Raspberry Pi every second (ZERO7 smoke test).

Only GPIO27 is driven. Ctrl+C sets it back to 0 and exits.
"""
import time

from gpiozero import DigitalOutputDevice

PIN = 27
PERIOD_S = 1.0


def main():
    out = DigitalOutputDevice(PIN, initial_value=False)
    print("Toggling GPIO%d every %.0f s, press Ctrl+C to stop." % (PIN, PERIOD_S))
    try:
        while True:
            out.toggle()
            print("GPIO%d = %d" % (PIN, out.value), flush=True)
            time.sleep(PERIOD_S)
    except KeyboardInterrupt:
        print()
    finally:
        out.off()
        print("GPIO%d = %d, exiting." % (PIN, out.value))
        out.close()


if __name__ == "__main__":
    main()
