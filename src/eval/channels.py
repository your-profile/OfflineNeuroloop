CHANNELS_8 = [
    "L_O_DSI", "L_D_DSI", "L_O_DSphi", "L_D_DSphi",
    "R_O_DSI", "R_D_DSI", "R_O_DSphi", "R_D_DSphi",
]
# Intensity-only decoder channels: DSI, no DSphi.
CHANNELS_DSI = ["L_O_DSI", "L_D_DSI", "R_O_DSI", "R_D_DSI"]
CHANNELS_INTENSITY = CHANNELS_DSI
# Kept for older callers; intensity-only is the 4 DSI channels.
CHANNELS_6 = CHANNELS_DSI
SUSPECT = ["L_O_DSphi", "L_D_DSphi", "R_O_DSphi", "R_D_DSphi"]

PAIRS_8 = [
    ("L_O_DSI", "L_D_DSI"),
    ("R_O_DSI", "R_D_DSI"),
    ("L_O_DSphi", "L_D_DSphi"),
    ("R_D_DSphi", "R_O_DSphi"),
]
PAIRS_DSI = [
    ("L_O_DSI", "L_D_DSI"),
    ("R_O_DSI", "R_D_DSI"),
]
PAIRS_6 = PAIRS_DSI
PAIRS_INTENSITY = PAIRS_DSI

DOMAINS = ["R", "F", "L"]
CONDS = ["RW", "FW", "LW", "RP", "FP", "LP"]
