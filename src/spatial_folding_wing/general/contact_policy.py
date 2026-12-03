"""Explicit, versioned interaction scope; no implicit relaxation of old tasks."""
from collections.abc import Mapping

STRICT_SKIN = "INITIAL_MATING_FACE_ONLY_THEN_STRICT_SEPARATION"
LEGACY_SKIN = "INITIAL_MATING_FACE_ONLY_THEN_GLOBAL_CLEARANCE"
PLANAR_LINKS = "PLANAR_PROJECTION_OVERLAP_ALLOWED_SPATIAL_LAYOUT_UNVERIFIED"
LEGACY_LINKS = "FORBID_NONLOCAL_PLANAR_CONTACT"


def contact_policy(task):
    contract = task.get("skin_and_installation", {})
    if not isinstance(contract, Mapping):
        raise ValueError("contact policy requires a material contract mapping")
    skin = contract.get("skin_contact_policy", LEGACY_SKIN)
    links = contract.get("link_link_contact_policy", LEGACY_LINKS)
    if skin not in (STRICT_SKIN, LEGACY_SKIN) or links not in (PLANAR_LINKS, LEGACY_LINKS):
        raise ValueError("unknown explicit contact policy")
    return {"schema_version": "interaction-contact-policy.v1",
            "skin_contact_policy": skin, "link_link_contact_policy": links,
            "spatial_link_layout": "NOT_VERIFIED", "continuous_safety": "NOT_PROVEN"}


def skin_required_clearance(task, default):
    return 0. if contact_policy(task)["skin_contact_policy"] == STRICT_SKIN else default


def screen_link_link(task):
    return contact_policy(task)["link_link_contact_policy"] != PLANAR_LINKS


def pose_box_policy(task, pairs, default):
    """Select declared constrained pairs and explicit per-pair thresholds."""
    include_links = screen_link_link(task)
    selected = tuple(p for p in pairs if include_links or not all(s.startswith("link:") for s in p))
    overrides = {tuple(p): skin_required_clearance(task, default) for p in selected
                 if any(s.startswith("fixed-boundary:") for s in p)
                 and any(s.startswith("moving-boundary:") for s in p)}
    return selected, overrides


def authorize_planar_contact_policy(task):
    """Only call on an explicit user-authorized migration, not legacy replay."""
    contract = task["skin_and_installation"]
    contract["skin_contact_policy"] = STRICT_SKIN
    contract["link_link_contact_policy"] = PLANAR_LINKS
    return contact_policy(task)
