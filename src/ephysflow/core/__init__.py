"""Core handoff abstractions for EphysFlow v2."""

from .bundle import (
    BUNDLE_LOCK_NAME,
    CanonicalEphysBundle,
    bundle_lock_path,
    freeze_canonical_bundle,
    load_canonical_bundle,
)

__all__ = [
    "BUNDLE_LOCK_NAME",
    "CanonicalEphysBundle",
    "bundle_lock_path",
    "freeze_canonical_bundle",
    "load_canonical_bundle",
]
