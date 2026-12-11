# ── Shared ────────────────────────────────────────────────────────────────
HIDDEN_DIM = 32
WINDOW_K   = 5    # local congestion window (K × K)

# ── XVU3P architecture (site grid: 169 columns × 300 rows) ───────────────
MAX_X = 168
MAX_Y = 299

# ── PlacerGNN ─────────────────────────────────────────────────────────────
PLACER_LR     = 0.01
PLACER_EPOCHS = 500
PLACER_K_HOP  = 3

# ── RouterGNN ─────────────────────────────────────────────────────────────
ROUTER_LR       = 0.001
ROUTER_EPOCHS   = 500
ROUTER_K_HOP    = 2
ROUTER_EDGE_DIM = 10
