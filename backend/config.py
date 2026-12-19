"""Central streaming recognition, latency & NMM configuration for MED-04."""

STRIDE = 3
WINDOW = 24
AGREE_N = 2
COOLDOWN_MS = 1000
END_SILENCE_MS = 1100

# Continuous (streaming) emission: as soon as a new sign is confirmed it is
# emitted while the signer keeps moving, instead of waiting for END_SILENCE_MS of
# stillness. The running sequence resets once it reaches this length so a long
# signing session stays bounded.
MAX_PHRASE_GLOSSES = 12

MOTION_ACTIVE_THRESHOLD = 0.015
MIN_EMIT_CONFIDENCE = 0.45
EMA_STEPS = 2
EMA_ALPHA = 0.65

DEFAULT_FPS = 15
FEATURE_DIM_WITH_FACE = 152
FEATURE_DIM_NO_FACE = 144

# Restrict the recognizer output to the locally-recorded signs plus the core
# clinical signs (see recognition.RECOGNITION_ALLOWLIST), so INCLUDE-only classes
# are never emitted. Set to False to allow the full model vocabulary again.
ENFORCE_RECOGNITION_ALLOWLIST = True

# Facial Non-Manual Marker (NMM) thresholds (configurable; tuned on dev only)
NMM_DIM = 20
NMM_MAX_YAW_DEG = 35.0
NMM_MAX_PITCH_DEG = 30.0
NMM_MIN_VALID_FRAMES = 3
NMM_MIN_VALID_FRACTION = 0.40

NMM_BROW_RAISE_Z = 1.85
NMM_BROW_FURROW_Z = 1.85
NMM_EMPHASIS_Z = 3.20
NMM_MIN_DURATION_MS = 400
NMM_MIN_SUSTAINED_FRAC = 0.40

NMM_SHAKE_YAW_DEG = 14.0
NMM_SHAKE_MIN_CROSSINGS = 3
NMM_NOD_PITCH_DEG = 14.0
NMM_NOD_MIN_CROSSINGS = 3

NMM_POSSIBLE_CONF = 0.45
NMM_STRONG_CONF = 0.72
NMM_UNCALIBRATED_CAP = 0.68
