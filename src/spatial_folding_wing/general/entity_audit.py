"""Fail-closed initial full-entity installation audit for general 2-D tasks."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import cos, isfinite, pi, sin
from typing import Any

from .planar_topology import canonical_planar_topology_code

Point = tuple[float, float]
Segment = tuple[Point, Point]
_EPSILON = 1e-9
# The synthesis records are stored as decimal JSON coordinates.  This tolerance
# permits serialization noise but does not allow a link endpoint to drift away
# from its declared revolute joint.
_CENTERLINE_ENDPOINT_TOLERANCE = 1e-6
SEMANTIC_ANCHOR_BINDING_SCHEMA_VERSION = "0.1"


@dataclass(frozen=True, slots=True)
class SemanticAnchorBindingAudit:
    """Result of checking a frozen semantic-to-topology binding contract."""

    status: str
    violations: tuple[str, ...]
    canonical_sha256: str | None


def canonical_json_sha256(value: object) -> str:
    """Hash an RFC-8259-compatible value using one repository-local encoding.

    Object keys are sorted, ASCII escapes are mandatory, whitespace is omitted,
    and non-finite numbers or non-string object keys are rejected.  Arrays are
    deliberately not reordered because their order is part of the contract.
    """

    normalized = _canonical_json_value(value)
    encoded = json.dumps(
        normalized,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return sha256(encoded).hexdigest()


def audit_semantic_anchor_binding(
    task: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    crossing_link_ids: Sequence[str] = (),
) -> SemanticAnchorBindingAudit:
    """Validate the optional formal semantic-anchor binding fail-closed.

    ``anchor_bindings`` remains an exploratory proposal.  A candidate that
    publishes ``semantic_anchor_binding`` instead commits to every semantic
    anchor, all physical topology joints, selected drives, and actual interface
    crossings.  Any malformed or inconsistent published contract is a FAIL.
    """

    raw = candidate.get("semantic_anchor_binding")
    if raw is None:
        return SemanticAnchorBindingAudit("NOT_DECLARED", (), None)
    if not isinstance(raw, Mapping):
        return SemanticAnchorBindingAudit(
            "FAIL", ("SEMANTIC_ANCHOR_BINDING_INVALID",), None
        )

    required = {
        "schema_version",
        "topology",
        "anchors",
        "drive_joint_ids",
        "interface_crossing_link_ids",
        "sha256",
    }
    if set(raw) != required or raw.get("schema_version") != SEMANTIC_ANCHOR_BINDING_SCHEMA_VERSION:
        return SemanticAnchorBindingAudit(
            "FAIL", ("SEMANTIC_ANCHOR_BINDING_INVALID",), None
        )
    declared_hash = raw.get("sha256")
    if not isinstance(declared_hash, str) or len(declared_hash) != 64:
        return SemanticAnchorBindingAudit(
            "FAIL", ("SEMANTIC_ANCHOR_BINDING_INVALID",), None
        )
    try:
        actual_hash = canonical_json_sha256(
            {key: value for key, value in raw.items() if key != "sha256"}
        )
    except (TypeError, ValueError):
        return SemanticAnchorBindingAudit(
            "FAIL", ("SEMANTIC_ANCHOR_BINDING_INVALID",), None
        )
    if declared_hash != actual_hash:
        return SemanticAnchorBindingAudit(
            "FAIL", ("SEMANTIC_ANCHOR_BINDING_HASH_MISMATCH",), actual_hash
        )

    violations: list[str] = []
    topology_joints = _binding_topology_joints(raw.get("topology"), candidate, violations)
    if topology_joints is None:
        return SemanticAnchorBindingAudit("FAIL", tuple(dict.fromkeys(violations)), actual_hash)

    task_owners = _task_anchor_owners(task)
    anchors = raw.get("anchors")
    if task_owners is None or not _is_sequence_of_mappings(anchors):
        violations.append("SEMANTIC_ANCHOR_BINDING_INVALID")
    else:
        _validate_binding_anchors(anchors, task_owners, topology_joints, violations)
    _validate_binding_drives(raw.get("drive_joint_ids"), candidate, topology_joints, violations)
    _validate_binding_links(candidate, topology_joints, violations)
    _validate_binding_interface(
        raw.get("interface_crossing_link_ids"), crossing_link_ids, violations
    )
    _validate_legacy_anchor_bindings(candidate.get("anchor_bindings"), raw.get("anchors"), violations)
    return SemanticAnchorBindingAudit(
        "PASS" if not violations else "FAIL",
        tuple(dict.fromkeys(violations)),
        actual_hash,
    )


@dataclass(frozen=True, slots=True)
class InitialEntityAudit:
    status: str
    violations: tuple[str, ...]
    crossing_link_ids: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        """Return a stable machine-readable witness for candidate/result export."""

        witnesses: list[dict[str, str]] = []
        for violation in self.violations:
            reason_code, *details = violation.split(":")
            witness = {"reason_code": reason_code}
            if details:
                witness["entity_id"] = details[0]
            if len(details) > 1:
                witness["owner"] = details[1]
            witnesses.append(witness)
        return {
            "status": self.status,
            "is_admissible": self.status == "PASS",
            "authority": "EXACT_INITIAL_2D_ENTITY_ENVELOPE_AUDIT",
            "boundary_mode": "STRICT_OPEN",
            "violation_codes": list(self.violations),
            "violation_witnesses": witnesses,
            "crossing_link_ids": list(self.crossing_link_ids),
        }


def audit_initial_entity_installation(
    task: Mapping[str, Any], candidate: Mapping[str, Any]
) -> InitialEntityAudit:
    """Audit links, joint discs and actuator discs against the strict open domain."""

    violations: list[str] = []
    skin = task.get("skin_and_installation")
    interface = task.get("interface_constraint")
    if not isinstance(skin, Mapping) or not isinstance(interface, Mapping):
        return InitialEntityAudit("UNKNOWN", ("OPEN_DOMAIN_CONTRACT_MISSING",), ())
    domain = _polygon(skin["unified_installation_domain"])
    boundary = _polygon_segments(domain)

    joint_radius = float(task["link_envelope"]["joint_envelope_radius"])
    actuator_radius = float(task["link_envelope"]["actuator_envelope_radius"])
    if joint_radius <= 0.0:
        violations.append("JOINT_ENVELOPE_RADIUS_NOT_POSITIVE")
    if actuator_radius <= 0.0:
        violations.append("ACTUATOR_ENVELOPE_RADIUS_NOT_POSITIVE")

    joints: dict[str, tuple[Point, bool]] = {}
    for joint in candidate.get("joints", ()):
        joint_id = str(joint["joint_id"])
        point = _point(joint["initial_position"])
        if joint_id in joints:
            violations.append(f"JOINT_ID_DUPLICATE:{joint_id}")
            continue
        joints[joint_id] = (point, bool(joint.get("actuated")))
        if joint_radius <= 0.0 or not _disc_strictly_inside(point, joint_radius, domain, boundary):
            violations.append(f"JOINT_ENVELOPE_NOT_STRICTLY_CONTAINED:{joint_id}")

    crossing_ids: list[str] = []
    interface_edge = tuple(_point(value) for value in interface["common_edge"])
    passage = tuple(_point(value) for value in interface["open_passage_segment"])
    seen_link_ids: set[str] = set()
    for link in candidate.get("links", ()):
        link_id = str(link["link_id"])
        if link_id in seen_link_ids:
            violations.append(f"LINK_ID_DUPLICATE:{link_id}")
            continue
        seen_link_ids.add(link_id)
        radius = float(link.get("effective_radius", 0.0))
        if radius <= 0.0:
            violations.append(f"LINK_EFFECTIVE_RADIUS_NOT_POSITIVE:{link_id}")
        centerline = link.get("centerline", {})
        if centerline.get("type") not in {"STRAIGHT", "POLYLINE"}:
            violations.append(f"LINK_CENTERLINE_NOT_EXACT_POLYLINE:{link_id}")
            continue
        points = tuple(_point(value) for value in centerline.get("control_points", ()))
        is_topologically_bound = _link_joint_binding_is_valid(
            link_id, link, points, joints, violations
        )
        if (
            len(points) < 2
            or radius <= 0.0
            or not _polyline_capsule_strictly_inside(points, radius, domain, boundary)
        ):
            violations.append(f"LINK_ENVELOPE_NOT_STRICTLY_CONTAINED:{link_id}")
        if is_topologically_bound and _polyline_crosses_open_interface(
            points, radius, interface_edge, passage
        ):
            crossing_ids.append(link_id)

    for drive in candidate.get("drives", ()):
        joint_id = str(drive["joint_id"])
        if joint_id not in joints:
            violations.append(f"DRIVE_REFERENCES_UNKNOWN_JOINT:{joint_id}")
            continue
        point = joints[joint_id][0]
        if actuator_radius <= 0.0 or not _disc_strictly_inside(
            point, actuator_radius, domain, boundary
        ):
            violations.append(f"DRIVE_ENVELOPE_NOT_STRICTLY_CONTAINED:{joint_id}")

    violations.extend(_anchor_role_violations(task, candidate, joints, domain))
    semantic_binding = audit_semantic_anchor_binding(
        task,
        candidate,
        crossing_link_ids=crossing_ids,
    )
    violations.extend(semantic_binding.violations)
    required_crossings = int(interface.get("minimum_crossing_links", 1))
    if len(crossing_ids) < required_crossings:
        violations.append("MINIMUM_REAL_INTERFACE_CROSSING_LINKS_NOT_MET")
    unresolved_only = bool(violations) and all(
        violation.startswith("SEMANTIC_ANCHOR_BINDING_UNRESOLVED")
        for violation in violations
    )
    return InitialEntityAudit(
        "UNKNOWN" if unresolved_only else "PASS" if not violations else "FAIL",
        tuple(dict.fromkeys(violations)),
        tuple(crossing_ids),
    )


def _canonical_json_value(value: object) -> object:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("canonical JSON does not permit non-finite numbers")
        return value
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("canonical JSON object keys must be strings")
        return {
            key: _canonical_json_value(value[key])
            for key in sorted(value)
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_canonical_json_value(item) for item in value]
    raise TypeError("canonical JSON value is not serializable")


def _binding_topology_joints(
    topology: object,
    candidate: Mapping[str, Any],
    violations: list[str],
) -> dict[str, frozenset[str]] | None:
    if not isinstance(topology, Mapping) or not {
        "topology_id",
        "canonical_hash",
        "body_ids",
        "joints",
    }.issubset(topology) or set(topology) - {
        "topology_id",
        "canonical_hash",
        "body_ids",
        "joints",
        "revolute_joint_count",
    }:
        violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_INVALID")
        return None
    topology_id = topology.get("topology_id")
    canonical_hash = topology.get("canonical_hash")
    body_ids = _string_sequence(topology.get("body_ids"), require_sorted=False)
    records = topology.get("joints")
    candidate_topology = candidate.get("topology")
    if (
        not isinstance(topology_id, str)
        or not topology_id
        or not isinstance(canonical_hash, str)
        or len(canonical_hash) != 64
        or body_ids is None
        or len(set(body_ids)) != len(body_ids)
        or not _is_sequence_of_mappings(records)
        or not isinstance(candidate_topology, Mapping)
        or candidate_topology.get("topology_id") != topology_id
        or candidate_topology.get("canonical_hash") != canonical_hash
        or tuple(candidate_topology.get("body_ids", ())) != body_ids
    ):
        violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_MISMATCH")
        return None
    if topology.get("revolute_joint_count") not in {None, len(records)}:
        violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_MISMATCH")
    if candidate_topology.get("revolute_joint_count") not in {None, len(records)}:
        violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_MISMATCH")

    joint_bodies: dict[str, frozenset[str]] = {}
    for record in records:
        if set(record) != {"topology_joint_id", "incident_body_ids"}:
            violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_INVALID")
            continue
        joint_id = record.get("topology_joint_id")
        incident = _string_sequence(record.get("incident_body_ids"), require_sorted=True)
        if (
            not isinstance(joint_id, str)
            or not joint_id
            or incident is None
            or len(incident) != 2
            or len(set(incident)) != 2
            or set(incident) - set(body_ids)
            or joint_id in joint_bodies
        ):
            violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_INVALID")
            continue
        joint_bodies[joint_id] = frozenset(incident)
    if len(joint_bodies) != len(records):
        return None
    if tuple(joint_bodies) != tuple(sorted(joint_bodies)):
        violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_INVALID")
    try:
        topology_code = canonical_planar_topology_code(
            body_ids, tuple(tuple(sorted(bodies)) for bodies in joint_bodies.values())
        )
        if sha256(topology_code.encode("utf-8")).hexdigest() != canonical_hash:
            violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_HASH_MISMATCH")
    except (TypeError, ValueError):
        violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_INVALID")

    candidate_joints = candidate.get("joints")
    if not _is_sequence_of_mappings(candidate_joints):
        violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_MISMATCH")
        return None
    observed: dict[str, frozenset[str]] = {}
    for joint in candidate_joints:
        joint_id = joint.get("joint_id")
        first, second = joint.get("body_i"), joint.get("body_j")
        if (
            not isinstance(joint_id, str)
            or not isinstance(first, str)
            or not isinstance(second, str)
            or not joint_id
            or first == second
            or joint_id in observed
        ):
            violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_MISMATCH")
            continue
        observed[joint_id] = frozenset((first, second))
    if observed != joint_bodies:
        violations.append("SEMANTIC_ANCHOR_BINDING_TOPOLOGY_MISMATCH")
    return joint_bodies


def _task_anchor_owners(task: Mapping[str, Any]) -> dict[str, str] | None:
    owners: dict[str, str] = {}
    for rule in task.get("anchor_role_constraints", ()):
        if not isinstance(rule, Mapping):
            return None
        owner = rule.get("owner")
        joint_ids = _string_sequence(rule.get("joint_ids"), require_sorted=False)
        if (
            owner not in {"FIXED_WING", "MOVING_WING", "UNIFIED_INSTALLATION_DOMAIN"}
            or joint_ids is None
            or not joint_ids
        ):
            return None
        for semantic_id in joint_ids:
            if semantic_id in owners:
                return None
            owners[semantic_id] = owner
    return owners


def _validate_binding_anchors(
    anchors: Sequence[Mapping[str, Any]],
    task_owners: Mapping[str, str],
    joint_bodies: Mapping[str, frozenset[str]],
    violations: list[str],
) -> None:
    observed: dict[str, str] = {}
    physical_ids: set[str] = set()
    for anchor in anchors:
        if set(anchor) != {
            "semantic_anchor_id",
            "owner",
            "topology_joint_id",
            "incident_body_ids",
        }:
            violations.append("SEMANTIC_ANCHOR_BINDING_INVALID")
            continue
        semantic_id = anchor.get("semantic_anchor_id")
        owner = anchor.get("owner")
        joint_id = anchor.get("topology_joint_id")
        incident = _string_sequence(anchor.get("incident_body_ids"), require_sorted=True)
        if (
            not isinstance(semantic_id, str)
            or not semantic_id
            or not isinstance(owner, str)
            or not isinstance(joint_id, str)
            or not joint_id
            or incident is None
            or frozenset(incident) != joint_bodies.get(joint_id)
        ):
            violations.append("SEMANTIC_ANCHOR_BINDING_INVALID")
            continue
        if semantic_id in observed or joint_id in physical_ids:
            violations.append("SEMANTIC_ANCHOR_BINDING_NOT_ONE_TO_ONE")
            continue
        observed[semantic_id] = owner
        physical_ids.add(joint_id)
        if task_owners.get(semantic_id) != owner:
            violations.append(f"SEMANTIC_ANCHOR_BINDING_OWNER_MISMATCH:{semantic_id}")
        required_body = {"FIXED_WING": "G", "MOVING_WING": "W"}.get(owner)
        if required_body is not None and required_body not in joint_bodies[joint_id]:
            violations.append(f"SEMANTIC_ANCHOR_BINDING_INCIDENT_BODY_MISMATCH:{semantic_id}")
    if set(observed) != set(task_owners):
        violations.append("SEMANTIC_ANCHOR_BINDING_ANCHOR_SET_MISMATCH")
    if tuple(anchor.get("semantic_anchor_id") for anchor in anchors) != tuple(sorted(observed)):
        violations.append("SEMANTIC_ANCHOR_BINDING_ANCHORS_NOT_CANONICAL")


def _validate_binding_drives(
    declared: object,
    candidate: Mapping[str, Any],
    joint_bodies: Mapping[str, frozenset[str]],
    violations: list[str],
) -> None:
    declared_ids = _string_sequence(declared, require_sorted=True)
    drives = candidate.get("drives")
    if declared_ids is None or not _is_sequence_of_mappings(drives):
        violations.append("SEMANTIC_ANCHOR_BINDING_DRIVE_MISMATCH")
        return
    observed: list[str] = []
    for drive in drives:
        joint_id = drive.get("joint_id")
        if not isinstance(joint_id, str) or joint_id not in joint_bodies:
            violations.append("SEMANTIC_ANCHOR_BINDING_DRIVE_MISMATCH")
            return
        observed.append(joint_id)
    if len(set(observed)) != len(observed) or tuple(sorted(observed)) != declared_ids:
        violations.append("SEMANTIC_ANCHOR_BINDING_DRIVE_MISMATCH")
    actuated = {
        str(joint.get("joint_id"))
        for joint in candidate.get("joints", ())
        if isinstance(joint, Mapping) and joint.get("actuated") is True
    }
    if actuated != set(declared_ids):
        violations.append("SEMANTIC_ANCHOR_BINDING_DRIVE_MISMATCH")


def _validate_binding_links(
    candidate: Mapping[str, Any],
    joint_bodies: Mapping[str, frozenset[str]],
    violations: list[str],
) -> None:
    links = candidate.get("links")
    if not _is_sequence_of_mappings(links):
        violations.append("SEMANTIC_ANCHOR_BINDING_LINK_INVALID")
        return
    link_ids: set[str] = set()
    for link in links:
        link_id = link.get("link_id")
        body_id = link.get("body_id")
        joint_ids = _string_sequence(link.get("joint_ids"), require_sorted=False)
        if (
            not isinstance(link_id, str)
            or not link_id
            or link_id in link_ids
            or not isinstance(body_id, str)
            or not body_id
            or joint_ids is None
            or len(joint_ids) < 2
            or any(joint_id not in joint_bodies for joint_id in joint_ids)
            or any(body_id not in joint_bodies[joint_id] for joint_id in joint_ids)
        ):
            violations.append(
                f"SEMANTIC_ANCHOR_BINDING_LINK_INCIDENCE_MISMATCH:{link_id or 'UNKNOWN'}"
            )
            continue
        link_ids.add(link_id)


def _validate_binding_interface(
    declared: object,
    crossing_link_ids: Sequence[str],
    violations: list[str],
) -> None:
    declared_ids = _string_sequence(declared, require_sorted=True)
    if declared_ids is None or len(set(declared_ids)) != len(declared_ids):
        violations.append("SEMANTIC_ANCHOR_BINDING_INTERFACE_MISMATCH")
        return
    if declared_ids != tuple(sorted(str(link_id) for link_id in crossing_link_ids)):
        violations.append("SEMANTIC_ANCHOR_BINDING_INTERFACE_MISMATCH")


def _validate_legacy_anchor_bindings(
    legacy: object,
    anchors: object,
    violations: list[str],
) -> None:
    if legacy is None:
        return
    if not _is_sequence_of_mappings(legacy) or not _is_sequence_of_mappings(anchors):
        violations.append("SEMANTIC_ANCHOR_BINDING_LEGACY_MISMATCH")
        return
    expected = {
        str(anchor["semantic_anchor_id"]): str(anchor["topology_joint_id"])
        for anchor in anchors
    }
    observed: dict[str, str] = {}
    for binding in legacy:
        if binding.get("status") != "BOUND":
            violations.append("SEMANTIC_ANCHOR_BINDING_LEGACY_MISMATCH")
            return
        semantic_id = binding.get("semantic_joint_id")
        topology_joint_id = binding.get("topology_joint_id")
        if not isinstance(semantic_id, str) or not isinstance(topology_joint_id, str):
            violations.append("SEMANTIC_ANCHOR_BINDING_LEGACY_MISMATCH")
            return
        observed[semantic_id] = topology_joint_id
    if observed != expected:
        violations.append("SEMANTIC_ANCHOR_BINDING_LEGACY_MISMATCH")


def _string_sequence(value: object, *, require_sorted: bool) -> tuple[str, ...] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    normalized = tuple(value)
    if not all(isinstance(item, str) and item for item in normalized):
        return None
    if require_sorted and normalized != tuple(sorted(normalized)):
        return None
    return normalized


def _is_sequence_of_mappings(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and all(
        isinstance(item, Mapping) for item in value
    )


def _link_joint_binding_is_valid(
    link_id: str,
    link: Mapping[str, Any],
    centerline: Sequence[Point],
    joints: Mapping[str, tuple[Point, bool]],
    violations: list[str],
) -> bool:
    """Validate that a reported link is attached to real topology joints.

    The first and last centerline points are the physical end joints.  A link
    cannot earn an interface-crossing credit from an independently drawn line
    segment, even if that segment happens to pass through the interface.
    """

    joint_ids = link.get("joint_ids")
    if not isinstance(joint_ids, Sequence) or isinstance(joint_ids, (str, bytes)):
        violations.append(f"LINK_JOINT_IDS_MISSING:{link_id}")
        return False
    normalized_ids = tuple(str(value) for value in joint_ids)
    if len(normalized_ids) < 2:
        violations.append(f"LINK_JOINT_IDS_MISSING:{link_id}")
        return False
    if len(set(normalized_ids)) != len(normalized_ids):
        violations.append(f"LINK_JOINT_IDS_NOT_UNIQUE:{link_id}")
        return False
    missing_ids = tuple(joint_id for joint_id in normalized_ids if joint_id not in joints)
    if missing_ids:
        violations.extend(
            f"LINK_REFERENCES_UNKNOWN_JOINT:{link_id}:{joint_id}" for joint_id in missing_ids
        )
        return False
    if len(centerline) < 2:
        return False

    first_joint = joints[normalized_ids[0]][0]
    last_joint = joints[normalized_ids[-1]][0]
    if not _points_within_tolerance(centerline[0], first_joint):
        violations.append(f"LINK_CENTERLINE_START_NOT_AT_JOINT:{link_id}:{normalized_ids[0]}")
        return False
    if not _points_within_tolerance(centerline[-1], last_joint):
        violations.append(f"LINK_CENTERLINE_END_NOT_AT_JOINT:{link_id}:{normalized_ids[-1]}")
        return False
    return True


def _points_within_tolerance(first: Point, second: Point) -> bool:
    return (first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2 <= (
        _CENTERLINE_ENDPOINT_TOLERANCE**2
    )


def _anchor_role_violations(
    task: Mapping[str, Any],
    candidate: Mapping[str, Any],
    joints: Mapping[str, tuple[Point, bool]],
    domain: Sequence[Point],
) -> list[str]:
    violations: list[str] = []
    installation_zones = _installation_zone_hosts(task)
    hosts = {
        "FIXED_WING": installation_zones.get("FIXED_WING"),
        "MOVING_WING": installation_zones.get("MOVING_WING"),
        "UNIFIED_INSTALLATION_DOMAIN": domain,
    }
    bindings = candidate.get("anchor_bindings", ())
    semantic_to_physical: dict[str, str] = {}
    if bindings:
        for binding in bindings:
            if not isinstance(binding, Mapping):
                violations.append("SEMANTIC_ANCHOR_BINDING_INVALID")
                continue
            semantic = str(binding.get("semantic_joint_id", ""))
            physical = str(binding.get("topology_joint_id", ""))
            status = str(binding.get("status", "BOUND"))
            if status != "BOUND":
                violations.append(f"SEMANTIC_ANCHOR_BINDING_UNRESOLVED:{semantic}")
                continue
            if not semantic or not physical or semantic in semantic_to_physical:
                violations.append("SEMANTIC_ANCHOR_BINDING_NOT_ONE_TO_ONE")
                continue
            if physical in semantic_to_physical.values() or physical not in joints:
                violations.append("SEMANTIC_ANCHOR_BINDING_NOT_ONE_TO_ONE")
                continue
            semantic_to_physical[semantic] = physical
    for rule in task.get("anchor_role_constraints", ()):
        owner = str(rule["owner"])
        host = hosts[owner]
        if host is None:
            violations.append(f"INSTALLATION_ZONE_FOR_OWNER_MISSING:{owner}")
            continue
        for joint_id in rule["joint_ids"]:
            semantic_id = str(joint_id)
            if semantic_id not in joints and semantic_id not in semantic_to_physical:
                violations.append(f"SEMANTIC_ANCHOR_BINDING_UNRESOLVED:{semantic_id}")
                continue
            physical_id = semantic_to_physical.get(semantic_id, semantic_id)
            record = joints.get(physical_id)
            if record is None or not _point_in_polygon(record[0], host, strict=True):
                violations.append(f"ANCHOR_ROLE_STRICT_OPEN_VIOLATION:{joint_id}:{owner}")
    return violations


def _installation_zone_hosts(task: Mapping[str, Any]) -> dict[str, tuple[Point, ...]]:
    """Return the declared anchor installation zones in the world frame.

    The full wing is not an admissible substitute: role anchors are required
    to lie in their owner-specific open installation region.
    """

    hosts: dict[str, tuple[Point, ...]] = {}
    for zone in task.get("installation_zones", ()):
        if not isinstance(zone, Mapping):
            continue
        owner = str(zone.get("owner", ""))
        geometry = zone.get("geometry")
        if owner not in {"FIXED_WING", "MOVING_WING"} or not isinstance(geometry, Mapping):
            continue
        polygon = _polygon(geometry)
        if owner == "MOVING_WING":
            moving = task.get("moving_wing")
            if not isinstance(moving, Mapping):
                continue
            pose = moving.get("initial_pose_in_world")
            if not isinstance(pose, Mapping):
                continue
            tx, ty = _point(pose["translation"])
            angle = float(pose.get("rotation_deg", 0.0)) * pi / 180.0
            polygon = tuple(
                (tx + cos(angle) * x - sin(angle) * y, ty + sin(angle) * x + cos(angle) * y)
                for x, y in polygon
            )
        hosts[owner] = polygon
    return hosts


def _polyline_capsule_strictly_inside(
    points: Sequence[Point], radius: float, domain: Sequence[Point], boundary: Sequence[Segment]
) -> bool:
    if any(not _point_in_polygon(point, domain, strict=True) for point in points):
        return False
    return all(
        _segment_distance(segment, edge) > radius + _EPSILON
        for segment in _polyline_segments(points)
        for edge in boundary
    )


def _disc_strictly_inside(
    point: Point, radius: float, domain: Sequence[Point], boundary: Sequence[Segment]
) -> bool:
    return _point_in_polygon(point, domain, strict=True) and all(
        _point_segment_distance(point, edge) > radius + _EPSILON for edge in boundary
    )


def _polyline_crosses_open_interface(
    points: Sequence[Point], radius: float, interface: Segment, passage: Segment
) -> bool:
    direction = _subtract(interface[1], interface[0])
    signed = [_cross(direction, _subtract(point, interface[0])) for point in points]
    if not (min(signed) < -_EPSILON and max(signed) > _EPSILON):
        return False
    for segment in _polyline_segments(points):
        crossing = _line_segment_intersection(interface, segment)
        if crossing is not None and _on_segment(crossing, passage):
            return min(
                _point_segment_distance(crossing, (passage[0], passage[0])),
                _point_segment_distance(crossing, (passage[1], passage[1])),
            ) > radius + _EPSILON
    return False


def _line_segment_intersection(line: Segment, segment: Segment) -> Point | None:
    line_direction = _subtract(line[1], line[0])
    segment_direction = _subtract(segment[1], segment[0])
    denominator = _cross(line_direction, segment_direction)
    if abs(denominator) <= _EPSILON:
        return None
    offset = _subtract(segment[0], line[0])
    segment_parameter = _cross(offset, line_direction) / denominator
    if -_EPSILON <= segment_parameter <= 1.0 + _EPSILON:
        return (
            segment[0][0] + segment_parameter * segment_direction[0],
            segment[0][1] + segment_parameter * segment_direction[1],
        )
    return None


def _world_polygon(record: Mapping[str, Any]) -> tuple[Point, ...]:
    points = _polygon(record["geometry"])
    pose = record.get("initial_pose_in_world")
    if not isinstance(pose, Mapping):
        return points
    tx, ty = _point(pose["translation"])
    angle = float(pose["rotation_deg"]) * pi / 180.0
    return tuple(
        (tx + cos(angle) * x - sin(angle) * y, ty + sin(angle) * x + cos(angle) * y)
        for x, y in points
    )


def _polygon(value: Mapping[str, Any]) -> tuple[Point, ...]:
    return tuple(_point(point) for point in value["vertices"])


def _point(value: Sequence[float]) -> Point:
    return float(value[0]), float(value[1])


def _polyline_segments(points: Sequence[Point]) -> tuple[Segment, ...]:
    return tuple(zip(points, points[1:], strict=False))


def _polygon_segments(points: Sequence[Point]) -> tuple[Segment, ...]:
    return tuple(zip(points, (*points[1:], points[0]), strict=True))


def _point_in_polygon(point: Point, polygon: Sequence[Point], *, strict: bool) -> bool:
    if any(_on_segment(point, edge) for edge in _polygon_segments(polygon)):
        return not strict
    inside = False
    x, y = point
    for (x1, y1), (x2, y2) in _polygon_segments(polygon):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _segment_distance(first: Segment, second: Segment) -> float:
    if _segments_intersect(first, second):
        return 0.0
    return min(
        _point_segment_distance(first[0], second),
        _point_segment_distance(first[1], second),
        _point_segment_distance(second[0], first),
        _point_segment_distance(second[1], first),
    )


def _segments_intersect(first: Segment, second: Segment) -> bool:
    a, b = first
    c, d = second
    return (
        _cross(_subtract(b, a), _subtract(c, a)) * _cross(_subtract(b, a), _subtract(d, a))
        <= _EPSILON
        and _cross(_subtract(d, c), _subtract(a, c))
        * _cross(_subtract(d, c), _subtract(b, c))
        <= _EPSILON
        and max(min(a[0], b[0]), min(c[0], d[0]))
        <= min(max(a[0], b[0]), max(c[0], d[0])) + _EPSILON
        and max(min(a[1], b[1]), min(c[1], d[1]))
        <= min(max(a[1], b[1]), max(c[1], d[1])) + _EPSILON
    )


def _point_segment_distance(point: Point, segment: Segment) -> float:
    vector = _subtract(segment[1], segment[0])
    denominator = vector[0] ** 2 + vector[1] ** 2
    if denominator <= _EPSILON:
        return ((point[0] - segment[0][0]) ** 2 + (point[1] - segment[0][1]) ** 2) ** 0.5
    ratio = max(
        0.0,
        min(
            1.0,
            ((point[0] - segment[0][0]) * vector[0] + (point[1] - segment[0][1]) * vector[1])
            / denominator,
        ),
    )
    closest = (segment[0][0] + ratio * vector[0], segment[0][1] + ratio * vector[1])
    return ((point[0] - closest[0]) ** 2 + (point[1] - closest[1]) ** 2) ** 0.5


def _on_segment(point: Point, segment: Segment) -> bool:
    return abs(_cross(_subtract(segment[1], segment[0]), _subtract(point, segment[0]))) <= _EPSILON and (
        min(segment[0][0], segment[1][0]) - _EPSILON
        <= point[0]
        <= max(segment[0][0], segment[1][0]) + _EPSILON
        and min(segment[0][1], segment[1][1]) - _EPSILON
        <= point[1]
        <= max(segment[0][1], segment[1][1]) + _EPSILON
    )


def _subtract(first: Point, second: Point) -> Point:
    return first[0] - second[0], first[1] - second[1]


def _cross(first: Point, second: Point) -> float:
    return first[0] * second[1] - first[1] * second[0]
