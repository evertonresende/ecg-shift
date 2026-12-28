"""Canonical signal and label constants for ecg-shift."""

CANONICAL_12_LEADS: tuple[str, ...] = (
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)

INDEPENDENT_8_LEADS: tuple[str, ...] = (
    "I",
    "II",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)

PRIMARY_CLASSES: tuple[str, ...] = (
    "AF",
    "SB",
    "STach",
    "1AVB",
    "LBBB",
    "RBBB",
)

DESCRIPTIVE_CLASSES: tuple[str, ...] = (
    "NSR",
    "AFL",
)

DEFAULT_SAMPLING_RATE_HZ: int = 250
