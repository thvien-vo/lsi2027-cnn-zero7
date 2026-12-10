# Sync main into clgn-baseline while retaining the CLGN L02 flow

Bring main's complete M04 foundation into clgn-baseline: clock/reset, image buffer, INT8 core/top, updated FC argmax and spec, test scripts, figures and reports. Keep the four-block CLGN L02 model/generator/RTL and KD candidate unchanged. README retains main's M04 results and clearly labels the added CLGN flow.

All main files are present; only README combines branch-specific content. This is a merge into the development branch, not into main. Main's top still selects the INT8 cnn_core; CLGN SPI/board integration is not claimed by this sync. Test results and scope are recorded in main_sync/checks.json.
