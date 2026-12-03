"""Task geometry and contact evidence for deployed, driven and saved poses."""
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, product
import math

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from spatial_folding_wing.dual_route.storage import identity
from spatial_folding_wing.ideal_planar_v38.model import initial_geometry

RULE = "folding-wing-physical-geometry/20261124.1"
PAIR_KINDS = ("LINE_CONTOUR", "LINE_INFINITE_CONTOUR", "CONTOUR_CONTOUR",
              "CONTOUR_INFINITE_CONTOUR", "INFINITE_CONTOUR_INFINITE_CONTOUR",
              "KEEPOUT", "CONTOUR_KEEPOUT", "WING_OUTLINE_KEEPOUT")
CUT_INDEPENDENT = frozenset(PAIR_KINDS[i] for i in (1,4,5,7))


@dataclass(frozen=True)
class Geometry:
    task: dict
    spec: dict
    adapter: object
    built: dict
    signature: str
    shapes: tuple
    pair_indices: np.ndarray
    pair_kinds: tuple
    matching_seams: np.ndarray
    polygons: dict

    @property
    def tolerance(self):
        return float(self.task["sampling"]["tolerance_mm"])



def declare_port_paths(task, spec):
    """Declare each new multi-port rigid body as a solid plate."""
    result = deepcopy(spec)
    if "physical_members" in result or "member_segments" in result:
        return result
    adapter, built = initial_geometry(task, spec)
    points = built["initial_joints"]
    result["physical_members"] = {}
    for owner, joint_names in adapter.owner_joints.items():
        if len(joint_names) < 3:
            continue
        ports = sorted(joint_names)
        try:
            vertices = ConvexHull([points[j] for j in ports]).vertices
        except QhullError as exc:
            raise ValueError("SOLID_PLATE_OUTLINE_NUMERICALLY_UNRESOLVED") from exc
        boundary = [ports[i] for i in vertices]
        result["physical_members"][owner] = {"shape": "SOLID_PLATE", "ports": ports, "outline_ports": boundary}
    return result


def _port_trees(ports):
    for edges in combinations(combinations(sorted(ports), 2), len(ports) - 1):
        reached = {ports[0]}
        for _ in edges:
            for a, b in edges:
                if a in reached or b in reached:
                    reached.update((a, b))
        if len(reached) == len(ports):
            yield edges


def _shape_trajectory(geom, frames, *, owner=None):
    """Return first contact and separation evidence for the supplied branch."""
    shape_ids = {m["id"] for m in geom.built["members"] if m["owner"] == owner}
    relevant = lambda witness: owner is None or any(i in shape_ids for i in witness.get("pair", ()))
    minimum, first_contact, unresolved = math.inf, None, None
    for i, frame in enumerate(frames):
        result = check_pose(geom, frame, deployed=i == 0 and frame["angle_deg"] == 0.)
        hit = next((w for w in result["contacts"] if relevant(w)), None)
        near = next((w for w in result["unresolved"] if relevant(w)), None)
        least = result["minimum"]
        if least is not None:
            minimum = min(minimum, least["gap_mm"])
        if hit is not None:
            first_contact = hit
            break
        if near is not None and unresolved is None:
            unresolved = near
    return first_contact, unresolved, minimum


def affected_plate_owners(geom, contacts):
    """Identify solid bodies implicated by an actual contact witness."""
    touched = {item for witness in contacts for item in witness.get("pair", ())}
    return {owner for owner, (_, ids) in geom.polygons.items() if touched.intersection(ids)}


def resolve_member_geometry(task, spec, frames):
    """Keep clear plates and explicitly remove edges only to cure a demonstrated contact."""
    trial = declare_port_paths(task, spec)
    geometry = build_geometry(task, trial)
    if not frames:
        return trial, {"status": "INSUFFICIENT_SHAPE_TRAJECTORY"}
    first, uncertainty, minimum = _shape_trajectory(geometry, frames)
    evidence = {"status": "SAMPLED_CLEAR", "plate_contact": first,
                "shape_trials": {}, "minimum_sampled_gap_mm": minimum}
    if first is None:
        if uncertainty is not None:
            evidence.update(status="NUMERICAL_UNRESOLVED", first_unresolved=uncertainty)
        return trial, evidence

    if not affected_plate_owners(geometry, [first]):
        evidence["status"] = "CONTACT"
        return trial, evidence

    owners = {}
    for owner, declaration in trial.get("physical_members", {}).items():
        if declaration["shape"] != "SOLID_PLATE":
            continue
        contact, _, _ = _shape_trajectory(geometry, frames, owner=owner)
        if contact is not None:
            owners[owner] = contact
    if not owners:
        evidence["status"] = "CONTACT"
        return trial, evidence

    choices = {}
    for owner, contact in owners.items():
        declaration = trial["physical_members"][owner]
        ports = declaration["ports"]
        boundary = declaration.get("outline_ports", ports)
        border = {tuple(sorted((a, b))) for a, b in zip(boundary, boundary[1:] + boundary[:1])}
        choices[owner] = []
        evidence["shape_trials"][owner] = []
        for edges in _port_trees(ports):
            removed = sorted(border - set(edges))
            if len(ports) == 3:
                elbow = next(iter(set(edges[0]) & set(edges[1])))
                a, b = sorted(set(ports) - {elbow})
                shape = {"shape": "FOLDED_ROD", "ports": [a, elbow, b]}
            else:
                shape = {"shape": "ROD_SEGMENTS", "segments": [list(edge) for edge in edges]}
            shape.update(removed_edges=[list(edge) for edge in removed], plate_contact=contact)
            candidate = {**trial, "physical_members": {**trial["physical_members"], owner: shape}}
            rejected, unresolved, _ = _shape_trajectory(build_geometry(task, candidate), frames, owner=owner)
            status = "CONTACT" if rejected else "NUMERICAL_UNRESOLVED" if unresolved else "SAMPLED_CLEAR"
            evidence["shape_trials"][owner].append({"retained_edges": [list(edge) for edge in edges],
                                                    "removed_edges": shape["removed_edges"],
                                                    "status": status, "first_failure_witness": rejected or unresolved})
            if not rejected and not unresolved:
                choices[owner].append(shape)
    best, clearance = None, -math.inf
    for shapes in product(*choices.values()):
        candidate = {**trial, "physical_members": {**trial["physical_members"], **dict(zip(choices, shapes))}}
        rejected, unresolved, gap = _shape_trajectory(build_geometry(task, candidate), frames)
        if not rejected and not unresolved and gap > clearance:
            best, clearance = candidate, gap
    if best is None:
        evidence["status"] = "CONTACT"
        return trial, evidence
    evidence["minimum_sampled_gap_mm"] = clearance
    return best, evidence


def build_geometry(task, spec, *, historical=False):
    """A declared path lists its ports in physical order, with both legs moving as one body.

    Historical records use the original minimum spanning tree when no declaration was saved.
    """
    adapter, built = initial_geometry(task, spec)
    declarations = spec.get("physical_members")
    explicit_segments = spec.get("member_segments")
    if explicit_segments is not None:
        by_owner = {}
        for row in explicit_segments:
            owner = row["owner"]
            by_owner.setdefault(owner,[]).append(row["ports"])
        if set(by_owner) != set(adapter.bodies):
            raise ValueError("MEMBER_SEGMENTS_MUST_COVER_EACH_RIGID_BODY")
        if declarations:
            raise ValueError("AMBIGUOUS_PHYSICAL_MEMBER_DECLARATIONS")
        declarations = {owner:{"shape":"ROD_SEGMENTS","segments":edges}
                        for owner,edges in by_owner.items()}
    if declarations is None and not historical and any(len(p) > 2 for p in adapter.owner_joints.values()):
        raise ValueError("MULTIPORT_MEMBER_SHAPE_REQUIRED")
    declarations = declarations or {}
    if not historical and any(len(p)>2 and b not in declarations for b,p in adapter.owner_joints.items()):
        raise ValueError("MULTIPORT_MEMBER_SHAPE_REQUIRED")
    if set(declarations) - set(adapter.bodies):
        raise ValueError("UNKNOWN_PHYSICAL_MEMBER_OWNER")
    members = [m for m in built["members"] if m["owner"] not in declarations]
    polygons = {}
    points = built["initial_joints"]
    for owner, shape in declarations.items():
        form = shape["shape"]
        if form == "ROD_SEGMENTS":
            edges = [tuple(edge) for edge in shape["segments"]]
            ports = list(dict.fromkeys(j for e in edges for j in e))
            reached = {ports[0]} if ports else set()
            for _ in ports:
                reached.update(j for e in edges if set(e)&reached for j in e)
            if (len(reached) != len(ports) or len(edges) != len(ports)-1
                    or any(len(e) != 2 or e[0] == e[1] for e in edges)):
                raise ValueError("PHYSICAL_ROD_SEGMENTS_MUST_FORM_A_TREE")
        else:
            ports = list(shape["ports"])
            if form == "SOLID_PLATE":
                outline = list(shape.get("outline_ports", ports))
                if len(outline) < 3 or len(outline) != len(set(outline)) or not set(outline) <= set(ports):
                    raise ValueError("INVALID_SOLID_PLATE_OUTLINE_PORTS")
                path = outline + outline[:1]
            else:
                path = ports
            edges = list(zip(path,path[1:]))
        if len(ports) != len(set(ports)) or set(ports) != set(adapter.owner_joints[owner]):
            raise ValueError("PHYSICAL_MEMBER_PORTS_MUST_MATCH_TOPOLOGY")
        if form not in ("FOLDED_ROD", "SOLID_PLATE", "ROD_SEGMENTS") or len(ports) < (2 if form == "ROD_SEGMENTS" else 3):
            raise ValueError("INVALID_MULTIPORT_MEMBER_SHAPE")
        indices = []
        for i, (a, b) in enumerate(edges):
            indices.append(f"line:{owner}:{i}")
            members.append({"id": indices[-1], "owner": owner, "shape": "LINE_SEGMENT",
                            "physical_shape": form, "ports": [a, b], "points": [points[a].tolist(), points[b].tolist()]})
        if form == "SOLID_PLATE":
            vertices = np.asarray([points[j] for j in outline])
            try:
                hull = list(ConvexHull(vertices).vertices)
            except QhullError as exc:
                raise ValueError("SOLID_PLATE_OUTLINE_NUMERICALLY_UNRESOLVED") from exc
            edges_in_order = list(zip(hull, hull[1:] + hull[:1]))
            if len(hull) != len(outline) or not any(
                all((direction * (b - a)) % len(outline) == 1 for a, b in edges_in_order)
                for direction in (-1, 1)
            ):
                raise ValueError("SOLID_PLATE_PORTS_MUST_TRACE_CONVEX_BOUNDARY")
            for joint in set(ports) - set(outline):
                cross = _cross(np.roll(vertices, -1, axis=0) - vertices, points[joint] - vertices)
                if not (np.all(cross >= 0.) or np.all(cross <= 0.)):
                    raise ValueError("SOLID_PLATE_INTERIOR_PORT_OUTSIDE_OUTLINE")
            polygons[owner] = (vertices, indices)
    built["members"] = members
    built["solid_plates"] = [
        {"id": f"plate:{owner}", "owner": owner, "points": vertices.tolist()}
        for owner, (vertices, _) in polygons.items()
    ]
    built["physical_member_source"] = ("HISTORICAL_ORIGINAL_PORT_TREE" if historical and not declarations
                                       else "DECLARED_PHYSICAL_MEMBERS")
    return _assemble(task,spec,adapter,built,polygons)



def prepared_geometry(task,spec):
    """Existing adapter/built interface, including explicit physical geometry."""
    g = build_geometry(task,spec,historical=True)
    return g.adapter,g.built

def _assemble(task,spec,adapter,built,polygons):
    members, skins, rays = built["members"],built["skins"],built["rays"]
    keepout = []
    for i, box in enumerate(task.get("internal_keepout_boxes") or ()):
        x0, x1, y0, y1 = (float(box[k]) for k in ("xmin", "xmax", "ymin", "ymax"))
        if not x0 < x1 or not y0 < y1:
            raise ValueError("INVALID_KEEPOUT_BOX")
        corners = [(x0,y0), (x1,y0), (x1,y1), (x0,y1)]
        owner = box.get("owner","G")
        if owner not in ("G","W"):
            raise ValueError("INVALID_KEEPOUT_OWNER")
        keepout.extend({"id": f"keepout:{box.get('id', i)}:edge:{j}", "owner": owner,
                        "shape": "LINE_SEGMENT", "points": [a,b], "box_index": i}
                       for j, (a,b) in enumerate(zip(corners, corners[1:]+corners[:1])))
    shapes = tuple(members + skins + rays + keepout)
    keys = {id(shape): i for i, shape in enumerate(shapes)}
    groups = [[s for s in group if s["owner"] == o] for group in (skins, rays) for o in ("G", "W")]
    gs, ws, gr, wr = groups
    pairs = [(a,b,k) for k, items in enumerate((
        product(members, skins), product(members, rays), product(gs, ws),
        list(product(gs, wr)) + list(product(ws, gr)), product(gr, wr),
        product(members, keepout),
        ((s,b) for s,b in product(skins,keepout) if s["owner"] != b["owner"]),
        ((r,b) for r,b in product(rays,keepout) if r["owner"] != b["owner"]),
    )) for a,b in items]
    return Geometry(task, spec, adapter, built, identity([task, spec, RULE, built["physical_member_source"]]) if spec else RULE,
                    shapes, np.asarray([(keys[id(a)], keys[id(b)]) for a,b,_ in pairs], dtype=int).reshape(-1,2),
                    tuple(PAIR_KINDS[k] for _,_,k in pairs),
                    np.asarray([k == 2 and a["id"].split(":")[-1] == b["id"].split(":")[-1]
                                for a,b,k in pairs],dtype=bool), polygons)



def sample_shape_distances(built, poses, boxes=()):
    """Shared narrow-phase distances for a wing-only or assembled preview."""
    members = built.get("members",[])
    plates = {v["owner"]:(np.asarray(v["points"]),
                         [m["id"] for m in members if m["owner"] == v["owner"]])
              for v in built.get("solid_plates",())}
    geom = _assemble({"internal_keepout_boxes":boxes},{},None,{**built,"members":members},plates)
    values,_,_ = _distances(geom,poses,False)
    for (i,j),kind,value in zip(geom.pair_indices,geom.pair_kinds,values):
        yield geom.shapes[i]["id"],geom.shapes[j]["id"],kind,float(value)


def cut_candidates_by_poses(geom, frames, low, high):
    """Certify sampled-pose cut intervals by a distance variation bound."""
    if high <= low or not frames:
        return []
    lo_spec = {**geom.spec, "cut": {**geom.spec["cut"], "x0_mm": low}}
    hi_spec = {**geom.spec, "cut": {**geom.spec["cut"], "x0_mm": high}}
    lo = build_geometry(geom.task, lo_spec, historical=True)
    hi = build_geometry(geom.task, hi_spec, historical=True)
    # Shifting the cut moves only finite skin endpoints. Their maximum affine
    # motion bounds segment Hausdorff motion, even against an unbounded ray.
    rate = np.asarray([
        0. if a["shape"] == "RAY" else
        np.linalg.norm(np.asarray(b["points"]) - a["points"], axis=1).max() / (high - low)
        for a, b in zip(lo.shapes, hi.shapes)
    ])
    i, j = geom.pair_indices.T
    loss = rate[i] + rate[j]
    for index, frame in enumerate(frames):
        fixed = check_pose(geom, frame, deployed=index == 0 and frame["angle_deg"] == 0.,
                           kinds=CUT_INDEPENDENT)
        if fixed["status"] != "CLEAR":
            return []

    def divide(left, right, depth):
        center = left + (right - left) / 2
        spec = {**geom.spec, "cut": {**geom.spec["cut"], "x0_mm": center}}
        g = build_geometry(geom.task, spec, historical=True)
        for index, frame in enumerate(frames):
            deployed = index == 0 and frame["angle_deg"] == 0.
            distances, _, seam = _distances(g, frame["poses"], deployed)
            if (deployed and np.any(seam > geom.tolerance)) or np.any(
                distances - loss * ((right - left) / 2) <= geom.tolerance
            ):
                break
        else:
            return [(left, right)]
        # This bounds search cost. Unproved cells are never emitted as clear.
        if depth == 0 or center == left or center == right:
            return []
        return divide(left, center, depth - 1) + divide(center, right, depth - 1)

    merged = []
    for left, right in divide(low, high, 7):
        if merged and left == merged[-1][1]:
            merged[-1] = (merged[-1][0], right)
        else:
            merged.append((left, right))
    return merged


def boundary_margins(geom):
    """Signed installation and cavity margins at deployment in millimetres."""
    task, spec, built = geom.task, geom.spec, geom.built
    aircraft = task["aircraft"]
    lo, hi = built["normal_levels"]
    normal = built["normal"]
    cut, slope = spec["cut"]["x0_mm"], spec["cut"]["s"]
    hulls = {owner: ConvexHull(task["installation_center_zones"][owner]).equations
             for owner in ("G", "W")}
    rows = []
    for mount in built["mounts"]:
        p = np.asarray(mount["point"])
        owner = mount["owner"]
        level = float((p-[0,150]) @ normal)
        h = hulls[owner]
        side = (p[0]+slope*(p[1]-150)-cut)/math.hypot(1,slope)
        rows.append({**mount, "cut_mm": float(side if owner == "W" else -side),
                     "lower_skin_mm": level-lo, "upper_skin_mm": hi-level,
                     "installation_mm": float(np.min(-(h[:,:2]@p+h[:,2])))})
    return {"mounts": rows, "task_scale_mm": max(aircraft["H"], aircraft["LG"]+aircraft["LW"])}


def placed_geometry(geom, poses, *, include_plates=True):
    """World-space physical segments, rays and explicit plates for checks and rendering."""
    placed = []
    for shape in geom.shapes:
        R, T = map(np.asarray, poses[shape["owner"]])
        if shape["shape"] == "RAY":
            placed.append({**shape, "origin": (R@shape["origin"]+T).tolist(),
                           "direction": (R@shape["direction"]).tolist()})
        else:
            placed.append({**shape, "points": (np.asarray(shape["points"])@R.T+T).tolist()})
    if include_plates:
        for plate in geom.built.get("solid_plates", ()):
            R, T = map(np.asarray, poses[plate["owner"]])
            placed.append({**plate, "shape": "SOLID_PLATE",
                           "points": (np.asarray(plate["points"]) @ R.T + T).tolist()})
    return placed


def _cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def _dot(a,b):
    return np.einsum("...i,...i->...", a,b)


def _project(p, origin, direction, cap):
    param = np.clip(_dot(p-origin,direction)/_dot(direction,direction), 0, cap)
    return origin+param[:,None]*direction


def _distances(geom, poses, deployed):
    placed = placed_geometry(geom, poses, include_plates=False)
    origins, vectors, caps = [], [], []
    for s in placed:
        if s["shape"] == "RAY":
            origins.append(s["origin"])
            vectors.append(s["direction"])
            caps.append(np.inf)
        else:
            a,b = map(np.asarray,s["points"])
            origins.append(a)
            vectors.append(b-a)
            caps.append(1.)
    origins, vectors, caps = map(np.asarray,(origins,vectors,caps))
    i,j = geom.pair_indices.T
    a,b,u,v,h,k = origins[i],origins[j],vectors[i],vectors[j],caps[i],caps[j]
    ae = a+np.where(np.isfinite(h),h,0.)[:,None]*u
    be = b+np.where(np.isfinite(k),k,0.)[:,None]*v
    xy = np.stack((np.stack((a,_project(a,b,v,k)),axis=1), np.stack((ae,_project(ae,b,v,k)),axis=1),
                   np.stack((_project(b,a,u,h),b),axis=1), np.stack((_project(be,a,u,h),be),axis=1)))
    sq = np.sum((xy[:,:,0]-xy[:,:,1])**2,axis=-1)
    pick = np.argmin(sq,axis=0)
    seq = np.arange(len(i))
    witnesses = xy[pick,seq]
    distances = np.sqrt(sq[pick,seq])
    denom = _cross(u,v)
    with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
        s,t = _cross(b-a,v)/denom,_cross(b-a,u)/denom
        intersect = (denom != 0.) & (s >= 0.) & (s <= h) & (t >= 0.) & (t <= k)
    hits = a[intersect]+s[intersect,None]*u[intersect]
    witnesses[intersect] = hits[:,None,:]
    distances[intersect] = 0.
    # A segment wholly inside a forbidden rectangle or a plate is contact even
    # when it crosses no boundary edge.
    for n, box in enumerate(geom.task.get("internal_keepout_boxes") or ()):
        edges = np.array([s.get("box_index",-1) == n for s in placed])
        test = edges[j]
        R,T = map(np.asarray,poses[box.get("owner","G")])
        p = (a[test]-T)@R
        inside = (p[:,0]>=box["xmin"]) & (p[:,0]<=box["xmax"]) & (p[:,1]>=box["ymin"]) & (p[:,1]<=box["ymax"])
        rows = np.flatnonzero(test)[inside]
        distances[rows], witnesses[rows] = 0., a[rows,None,:]
    for owner,(vertices,ids) in geom.polygons.items():
        R,T = map(np.asarray,poses[owner])
        p = vertices@R.T+T
        edges = np.roll(p,-1,axis=0)-p
        test = np.isin(i,[idx for idx,v in enumerate(placed) if v["id"] in ids])
        other = b[test]
        sides = _cross(edges[None,:,:],other[:,None,:]-p)
        inside = np.all(sides>=0.,axis=1) | np.all(sides<=0.,axis=1)
        rows = np.flatnonzero(test)[inside]
        distances[rows], witnesses[rows] = 0., b[rows,None,:]
    seam_gaps = np.linalg.norm(a[geom.matching_seams]+u[geom.matching_seams]-b[geom.matching_seams],axis=1)
    if deployed:
        distances[geom.matching_seams] = np.inf
    return distances, witnesses, seam_gaps


def _witness(geom, index, values, positions, angle):
    i,j = geom.pair_indices[index]
    return {"angle_deg": float(angle), "kind": geom.pair_kinds[index],
            "pair": [geom.shapes[i]["id"],geom.shapes[j]["id"]],
            "owners": [geom.shapes[i]["owner"],geom.shapes[j]["owner"]],
            "gap_mm": float(values[index]), "witness_points_mm": positions[index].tolist()}


def _pose_evidence(geom, frame, *, deployed=False, kinds=None):
    angle = float(frame["angle_deg"])
    d,p,seam = _distances(geom,frame["poses"],deployed)
    subset = np.asarray([kinds is None or k in kinds for k in geom.pair_kinds])
    order = np.flatnonzero(subset & np.isfinite(d))
    hits = [_witness(geom,i,d,p,angle) for i in order if d[i] == 0.]
    near = [_witness(geom,i,d,p,angle) for i in order if 0. < d[i] <= geom.tolerance]
    if deployed and kinds is None and np.any(seam > geom.tolerance):
        hits.append({"angle_deg": angle, "kind": "INITIAL_SEAM_NOT_CLOSED",
                     "seam_distances_mm": seam.tolist()})
    index = min(order,key=d.__getitem__) if len(order) else None
    return {"status": "CONTACT" if hits else "UNRESOLVED" if near else "CLEAR",
            "contacts": hits, "unresolved": near,
            "minimum": _witness(geom,index,d,p,angle) if index is not None else None,
            "seam_gaps_mm": seam.tolist()}, d


def check_pose(geom, frame, *, deployed=False, kinds=None):
    return _pose_evidence(geom,frame,deployed=deployed,kinds=kinds)[0]


def screen_deployment(geom):
    task, spec, built = geom.task, geom.spec, geom.built
    tol = geom.tolerance
    for k in ("x0_mm","s"):
        if not task["cut_bounds"][k][0] <= spec["cut"][k] <= task["cut_bounds"][k][1]:
            return {"allowed":False,"reason":"CUT_OUTSIDE_EXTERNAL_DOMAIN"}
    ac = task["aircraft"]
    lower,upper = built["normal_levels"]
    for name, p in built["initial_joints"].items():
        z = (p-[0,150])@built["normal"]
        if not (-ac["LG"]-tol <= p[0] <= ac["LW"]+tol and lower-tol <= z <= upper+tol):
            return {"allowed":False,"reason":"INITIAL_JOINT_OUTSIDE_CAVITY","joint":name}
    for a,b in combinations(built["initial_joints"],2):
        if np.linalg.norm(built["initial_joints"][a]-built["initial_joints"][b]) <= tol:
            return {"allowed":False,"reason":"NUMERICAL_COINCIDENT_PIVOTS","pair":[a,b]}
    margins = boundary_margins(geom)
    for m in margins["mounts"]:
        if m["installation_mm"] <= tol or m["cut_mm"] <= tol:
            return {"allowed":False,"reason":"INSTALLATION_BOUNDARY","mount":m}
    initial = {"angle_deg":0.,"poses":{o:(np.eye(2),np.zeros(2)) for o in geom.adapter.bodies}}
    check = check_pose(geom,initial,deployed=True)
    return {"allowed":check["status"] == "CLEAR","reason":check["status"],
            "pose":check,"boundary_margins":margins,"geometry_rule":RULE,"geometry_id":geom.signature}


def _interval_bounds(geom, a, b, da, db, certificate):
    """Provider bounds separation loss per pair on the actual closed branch.

    An initial seam requires an explicit one-sided opening proof. Zero is the
    correct infimum there. A missing or nonfinite bound leaves the cell open.
    """
    evidence = certificate(geom, a, b)
    if evidence is None or not evidence.get("branch_verified"):
        return None
    if "subdivision_lower_mm" in evidence:
        lower = float(evidence["subdivision_lower_mm"])
        if not math.isfinite(lower) or lower < 0.:
            raise ValueError("INVALID_SUBDIVISION_LOWER_BOUND")
        return lower
    loss = np.asarray(evidence["pair_distance_loss_mm"],dtype=float)
    if loss.shape != da.shape or np.any(np.isnan(loss)) or np.any(loss < 0.):
        raise ValueError("INVALID_PAIR_DISTANCE_BOUND")
    anchor = evidence.get("bound_anchor", "BOTH")
    if anchor not in ("LEFT", "BOTH"):
        raise ValueError("INVALID_DISTANCE_BOUND_ANCHOR")
    lower = (da if anchor == "LEFT" else np.maximum(da,db))-loss
    initial = float(a["angle_deg"]) == 0. and np.any(np.isinf(da[geom.matching_seams]))
    mask = geom.matching_seams if initial else np.zeros_like(geom.matching_seams)
    if np.any(mask):
        if not evidence.get("one_sided_opening_verified"):
            return None
        lower[mask] = 0.
    if np.any(lower[~mask] <= geom.tolerance) or not np.all(np.isfinite(lower)):
        return None
    return float(np.min(lower))


def review_trajectory(geom, frames, *, certificate=None, sampling_source="SAVED_OR_SOLVED_POSES"):
    """Keep actual drive order, the first observed contact and the proven prefix."""
    target = float(geom.task["target_fold_angle_deg"])
    sign = math.copysign(1.,target)
    sampled_last = certified_last = -1
    first_contact = first_unknown = first_interval = minimum = departure = None
    last_values = None
    lower = []
    checked = []
    angle_precision = math.degrees(geom.task["sampling"]["closure_tolerance_mm"] /
                                   max(geom.task["aircraft"][k] for k in ("H","LG","LW")))
    for i,frame in enumerate(frames):
        t = float(frame["angle_deg"])
        if not math.isfinite(t):
            raise ValueError("NONFINITE_FOLD_ANGLE")
        sample,values = _pose_evidence(geom,frame,deployed=i == 0 and t == 0.)
        checked.append(t)
        candidate = sample["minimum"]
        if candidate and (minimum is None or candidate["gap_mm"] < minimum["gap_mm"]):
            minimum = candidate
        proof = None
        if i and certified_last == i-1 and certificate is not None and sample["status"] != "UNRESOLVED":
            proof = certificate(geom,frames[i-1],frame)
        subcontact = (proof or {}).get("first_subcell_contact")
        if subcontact:
            first_contact = {"pose_index":i,"contact_source":"SOLVED_BETWEEN_SAVED_POSES",**subcontact}
            minimum = min(subcontact["contacts"],key=lambda w:w["gap_mm"])
            break
        if sample["status"] == "CONTACT":
            first_contact = {"pose_index":i,"bracket_deg":[checked[sampled_last] if sampled_last >= 0 else None,t],
                             "input_angle_deg":frame.get("input_angle_deg"),
                             "contact_source":"CHECKED_POSE","contacts":sample["contacts"]}
            break
        if i == 0 and t != 0.:
            first_interval = {"angle_interval_deg":[0.,t],"reason":"DEPLOYED_POSE_UNVERIFIED"}
        if sign*t < -angle_precision and departure is None and not any(sign*q > angle_precision for q in checked[:-1]):
            departure = {"pose_index":i,"angle_deg":t,"reason":"OPPOSITE_INITIAL_FOLD_DIRECTION"}
        if sample["status"] == "UNRESOLVED" and first_unknown is None:
            first_unknown = {"pose_index":i,"angle_deg":t,"witnesses":sample["unresolved"]}
        if first_unknown is None and departure is None:
            sampled_last = i
        if i == 0 and t == 0. and sample["status"] == "CLEAR":
            certified_last = 0
        if i and certified_last == i-1:
            bound = (_interval_bounds(geom,frames[i-1],frame,last_values,values,lambda *_:proof)
                     if proof and sample["status"] == "CLEAR" and departure is None else None)
            if bound is None and first_interval is None:
                reason = (departure["reason"] if departure else
                          "NUMERICAL_SEPARATION_UNRESOLVED" if sample["status"] == "UNRESOLVED" else
                          "SAME_BRANCH_SEPARATION_BOUND_UNAVAILABLE")
                first_interval = {"angle_interval_deg":[checked[-2],t],"reason":reason}
            if bound is not None:
                certified_last = i
                lower.append(bound)
        last_values = values
        if sign*t >= abs(target) and not math.isclose(target,0.):
            break
    reach = bool(checked and sign*checked[-1] >= abs(target)-angle_precision)
    status = ("CONTACT" if first_contact else "CLEAR" if reach and certified_last == len(checked)-1 and certified_last >= 0
              else "UNRESOLVED")
    return {"status":status,"geometry_rule":RULE,"geometry_id":geom.signature,
            "physical_member_source":geom.built["physical_member_source"], "sampling_source":sampling_source,
            "contacts_checked":{kind:geom.pair_kinds.count(kind) for kind in PAIR_KINDS},
            "first_contact":first_contact,"first_numerical_uncertainty":first_unknown,"departure_violation":departure,
            "first_unverified_interval":first_interval,
            "last_sampled_clear_index":sampled_last,"last_certified_clear_index":certified_last,
            "last_sampled_clear_angle_deg":checked[sampled_last] if sampled_last >= 0 else None,
            "last_certified_clear_angle_deg":checked[certified_last] if certified_last >= 0 else None,
            "sampled_minimum":minimum,"certified_interval_lower_bound_mm":min(lower,default=None),
            "target_sampled":reach,"pose_count":len(checked),
            "largest_checked_step_deg":max((abs(b-a) for a,b in zip(checked,checked[1:])),default=0.)}

