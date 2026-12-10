# Add the four-block CLGN baseline

Provide a reproducible logic-native image-classification implementation for the
four contest classes: frozen B0 and KD models, independent golden inference,
RTL generation, a streaming core and verification fixtures. Document the L01
building-block experiments and L02 architecture, accuracy, core utilization,
timing, commands and source files.

B0 and KD each pass 16 fixtures in two modes with stage/count/label, stall/reset
and mutation checks. INT8 regression covers FC, gather C16/32/64, CNN quick
(5 full-rate + 3 stalled images and watchdog), and top quick (2 SPI images).
Accuracy and routed core PPA come from archived measurements. CLGN SPI/board
integration is pending. See main_sync/checks.json for the exact verification scope.
