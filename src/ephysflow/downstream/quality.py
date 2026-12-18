"""Read-only checks on a reviewed roster. Unreviewed sort products are never loaded."""

from ..unit_overlap import screen_pairs
from .exposure import ExposureClock


def reviewed_overlaps(bundle, recording_id):
    """Return high-coincidence pairs on the locked WBC exposure of retained units only."""
    units = bundle.curated_units(recording_id)
    clock = ExposureClock.from_bundle(bundle, recording_id, domain="WBC")
    spans = {
        str(row.unit_key): clock.clean_spans(clock.active_start_s, clock.active_stop_s, mask_key=row.mask_key)
        for row in units.itertuples()
    }
    return _screen(recording_id, units, bundle.unit_spike_trains(recording_id), spans)


def _screen(rid, units, trains, spans):
    contacts = None
    if (
        "quality_profile" in units
        and units.quality_profile.eq("microwire").any()
        and "quality_version" in units
        and units.quality_version.eq(5).any()
    ):
        contacts = dict(zip(units.unit_key, units.peak_channel_id))
    return screen_pairs(rid, trains, spans, wire_contacts=contacts)


def session_overlaps(s):
    """Map flagged pairs to advanced-analysis profile IDs in this recording."""
    if "quality_profile" not in s.roster:
        return set()
    wire = (
        "quality_version" in s.roster
        and s.roster.quality_version.eq(5).any()
        and s.roster.quality_profile.eq("microwire").any()
    )
    if not wire and not s.roster.quality_profile.eq("neuropixels").any():
        return set()
    ids = dict(zip(s.roster.unit_key, s.roster.profile_id))
    return {
        tuple(sorted((ids[p.unit_key_a], ids[p.unit_key_b])))
        for p in _screen(s.rid, s.roster, s.trains, s.spans).itertuples()
    }
