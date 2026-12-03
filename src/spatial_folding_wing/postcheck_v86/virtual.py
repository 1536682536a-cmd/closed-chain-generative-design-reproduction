"""Basic dyads, closed four-link rings and reduction on the measured motion branch."""
from collections import defaultdict
from itertools import combinations, product
import math
import numpy as np

ROT_FLOOR = 5.
PIVOT_FLOOR_MM = 10.
REDUCED_MAX_MM = 5.
REDUCED_MAX_DEG = 2.


def rings(names, edges):
    """Unique unoriented simple four-body cycles, with their joint indices."""
    nbr = defaultdict(set)
    joint = defaultdict(list)
    for j,(a,b) in enumerate(edges):
        if a != b:
            nbr[a].add(b); nbr[b].add(a); joint[frozenset((a,b))].append(j)
    for a in sorted(names):
        for b in sorted(nbr[a]):
            for c in sorted(nbr[b] - {a}):
                for d in sorted((nbr[c] & nbr[a]) - {b}):
                    if a != min(a,b,c,d) or b >= d:
                        continue
                    cycle = (a,b,c,d)
                    js = [joint[frozenset((cycle[i-1], cycle[i]))] for i in range(4)]
                    for ids in product(*js):
                        yield cycle, ids


def dyads(names, edges, root):
    """Peel RRR dyads: two new bodies, one internal joint, two attachments."""
    if not set(root) <= set(names) or len(set(root)) != 2:
        return None
    def connected(bodies):
        reached = {min(bodies)}
        while True:
            more = {v for a,b in edges for u,v in ((a,b),(b,a)) if u in reached and v in bodies}
            if more <= reached:
                return reached == bodies
            reached |= more
    def peel(active):
        if active == set(root):
            return [] if connected(active) else None
        for a,b in combinations(sorted(active-set(root)),2):
            pair = {a,b}
            incidence = [(u,v) for u,v in edges if u in active and v in active and ({u,v}&pair)]
            if len(incidence)!=3 or sum({u,v}==pair for u,v in incidence)!=1:
                continue
            keep = active-pair
            if not connected(keep):
                continue
            peeled = peel(keep)
            if peeled is not None:
                return peeled + [{"moving_bodies":[a,b],"joints":[list(e) for e in incidence]}]
        return None
    return peel(set(names))


def parallelograms(names, edges, initial, world=None):
    out = []
    for body, ids in rings(names, edges):
        pts = np.asarray(initial)[list(ids)]
        v = np.roll(pts,-1,axis=0)-pts
        length = np.linalg.norm(v,axis=1)
        if np.min(length) <= 1e-10:
            continue
        ratio = [float(min(length[a],length[b])/max(length[a],length[b])) for a,b in ((0,2),(1,3))]
        if min(ratio) <= .90:
            continue
        path = np.asarray(world)[:,list(ids),:] if world is not None else pts[None,:,:]
        delta = np.roll(path,-1,axis=1)-path
        cos = (delta[:,:2]*delta[:,2:]).sum(2) / np.linalg.norm(delta[:,:2],axis=2) / np.linalg.norm(delta[:,2:],axis=2)
        ang = np.degrees(np.arccos(np.clip(np.abs(cos),0.,1.)))
        row = int(np.argmin(np.max(ang,axis=1)))
        if np.max(ang[row]) < 5.:
            out.append({"bodies":list(body),"joints":[i+1 for i in ids],"opposite_length_ratios":ratio,
                        "opposite_angles_deg":ang[row].tolist(),"pose_index":row})
    return out


def rotate_sequence(bodies, frames):
    return {b: np.unwrap(np.arctan2([f["poses"][b][0][1,0] for f in frames],
                                  [f["poses"][b][0][0,0] for f in frames])) for b in bodies}


def fixed_center(R, T):
    A = (np.eye(2)-R).reshape(-1,2)
    b = T.reshape(-1)
    center, _, rank, _ = np.linalg.lstsq(A,b,rcond=None)
    if rank != 2 or np.max(np.linalg.norm(R-R[0],axis=(1,2))) < 1e-8:
        return None
    return {"center_mm":center.tolist(),"max_residual_mm":float(np.linalg.norm((A@center-b).reshape(-1,2),axis=1).max())}


def fourbar_from_ring(p, angle_a, W_index, W_points, R_W, T_W):
    """Drive a four-link loop from its first crank and match the deployed branch."""
    o, u0, v0, g = np.asarray(p)
    ab, cb = np.linalg.norm(v0-u0),np.linalg.norm(v0-g)
    if min(ab,cb,np.linalg.norm(u0-o),np.linalg.norm(g-o)) <=1e-8:
        return None
    phi=angle_a-angle_a[0]; a=u0-o
    q=o+np.column_stack((np.cos(phi)*a[0]-np.sin(phi)*a[1],np.sin(phi)*a[0]+np.cos(phi)*a[1]))
    offset=g-q; d=np.linalg.norm(offset,axis=1)
    if np.any(d < 1e-8) or np.any(d > ab+cb+1e-7) or np.any(d < abs(ab-cb)-1e-7):
        return None
    unit=offset/d[:,None]; proj=(ab*ab-cb*cb+d*d)/(2*d)
    high=np.sqrt(np.maximum(0., ab*ab-proj*proj))
    perp=np.column_stack((-unit[:,1],unit[:,0]))
    along=q+proj[:,None]*unit
    candidates=(along+high[:,None]*perp, along-high[:,None]*perp)
    # With an interior branch sign, track that same assembly for the entire
    # input sweep; a deployed equal-branch singularity gives no proof.
    choices=[np.linalg.norm(c[0]-v0) for c in candidates]
    if abs(choices[0]-choices[1]) <= 1e-7:
        return None
    v=candidates[int(np.argmin(choices))]
    if W_index == 1:
        src0,src1,dst0,dst1=o,u0,np.broadcast_to(o,q.shape),q
    elif W_index == 2:
        src0,src1,dst0,dst1=u0,v0,q,v
    else:
        src0,src1,dst0,dst1=v0,g,v,np.broadcast_to(g,v.shape)
    base=src1-src0; edge=dst1-dst0
    phase=np.arctan2(edge[:,1],edge[:,0])-math.atan2(base[1],base[0])
    cos,sin=np.cos(phase),np.sin(phase)
    R=np.stack((cos,-sin,sin,cos),axis=-1).reshape(-1,2,2)
    T=dst0-np.einsum("tij,j->ti",R,src0)
    test=np.einsum("tij,kj->tki",R,W_points)+T[:,None,:]
    actual=np.einsum("tij,kj->tki",R_W,W_points)+T_W[:,None,:]
    expected=np.arctan2(R_W[:,1,0],R_W[:,0,0])
    error=np.degrees(np.arctan2(np.sin(phase-expected),np.cos(phase-expected)))
    return {"max_path_error_mm":float(np.linalg.norm(test-actual,axis=-1).max()),
            "max_rotation_error_deg":float(np.max(np.abs(error)))}


def reduction(names, edges, points, frames, wing_points, angles, pairs, Rw, Tw):
    """Test four-bar paths in the original and motion-compatible joined graph."""
    edges = list(edges)
    transforms = {b:(np.array([f["poses"][b][0] for f in frames]),
                     np.array([f["poses"][b][1] for f in frames])) for b in names}
    # Each joined class is pairwise compatible as a rigid body. Near-parallel
    # orientation alone does not justify joining a translating member.
    eligible = set()
    for (a,b),span in pairs.items():
        if span >= REDUCED_MAX_DEG:
            continue
        Ra,Ta=transforms[a]; _,Tb=transforms[b]
        relative=np.einsum("tji,tj->ti",Ra,Tb-Ta)
        if np.linalg.norm(relative-relative[0],axis=1).max()<REDUCED_MAX_MM:
            eligible.add(frozenset((a,b)))
    clusters = [{b} for b in names]
    for a,b in combinations(names,2):
        ga=next(g for g in clusters if a in g); gb=next(g for g in clusters if b in g)
        if ga is gb or not all(frozenset((u,v)) in eligible for u,v in product(ga,gb)):
            continue
        clusters.remove(ga); clusters.remove(gb); clusters.append(ga|gb)
    reps={b:next((x for x in ("G","W") if x in group),min(group)) for group in clusters for b in group}
    maps=[{b:b for b in names}]
    if any(b!=r for b,r in reps.items()):
        maps.append(reps)
    trials=[]
    for mapping in maps:
        q_edges=[(mapping[a],mapping[b]) for a,b in edges]
        if mapping["W"]=="G":
            continue
        for ring,js in rings(set(mapping.values()),q_edges):
            if "G" not in ring or mapping["W"] not in ring:
                continue
            for directed in ((0,1,2,3),(0,3,2,1)):
                # Rotate body and joint sequences together: joint i connects
                # body i to the preceding body.
                k=ring.index("G"); bodies=ring[k:]+ring[:k]; j=js[k:]+js[:k]
                if directed[1]==3:
                    bodies=(bodies[0],bodies[3],bodies[2],bodies[1])
                    j=(j[1],j[0],j[3],j[2])
                metrics=fourbar_from_ring(points[list(j[1:]+j[:1])],angles[bodies[1]],
                    bodies.index(mapping["W"]),wing_points,Rw,Tw)
                if metrics:
                    trials.append({**metrics,"bodies":list(bodies),"joint_indices":[i+1 for i in j],
                                   "joined_bodies":{b:r for b,r in mapping.items() if b!=r}})
    passes=[x for x in trials if x["max_path_error_mm"]<REDUCED_MAX_MM and x["max_rotation_error_deg"]<REDUCED_MAX_DEG]
    key=lambda x:max(x["max_path_error_mm"]/REDUCED_MAX_MM,x["max_rotation_error_deg"]/REDUCED_MAX_DEG)
    return {"reproduced_by_four_bar":bool(passes),"evaluated_four_bar_branches":len(trials),
            "best_candidate":min(passes or trials,key=key,default=None)}


def virtual_audit(record, adapter, built, frames):
    names=list(adapter.bodies); edges=list(map(tuple,adapter.pairs))
    pts=np.asarray([built["initial_joints"][next(iter(set(adapter.owner_joints[a])&set(adapter.owner_joints[b]))) ] for a,b in edges])
    root=tuple(record["drive_pair"])
    structure={"body_count":len(names),"joint_count":len(edges),
               "counted_mobility":3*(len(names)-1)-2*len(edges),
               "four_body_circuits":len(list(rings(names,edges))),"rrr_dyad_decomposition":dyads(names,edges,root)}
    if len(frames)<2:
        return {"structure":structure,"available":False,"parallel_equal_rings":parallelograms(names,edges,pts)}
    angles=rotate_sequence(names,frames)
    spans={(a,b):float(np.degrees(np.ptp(angles[a]-angles[b]))) for a,b in combinations(names,2)}
    all_pairs=[{"pair":[a,b],"span_deg":span} for (a,b),span in spans.items()]
    rel=[row for row in all_pairs if row["span_deg"]<ROT_FLOOR]
    Rw=np.array([f["poses"]["W"][0] for f in frames]); Tw=np.array([f["poses"]["W"][1] for f in frames])
    pivot=fixed_center(Rw,Tw)
    world=np.stack([np.einsum("tij,j->ti",np.array([f["poses"][a][0] for f in frames]),p)
           +np.array([f["poses"][a][1] for f in frames]) for (a,_),p in zip(edges,pts)],axis=1)
    loops=parallelograms(names,edges,pts,world)
    wing=np.concatenate([np.asarray(s["points"]) for s in built["skins"] if s["owner"]=="W"])
    high=len(names)>4
    reducible=reduction(names,edges,pts,frames,wing,angles,spans,Rw,Tw) if high else None
    return {"structure":structure,"available":True,"all_body_pair_spans_deg":all_pairs,
            "minimum_all_body_pair_span_deg":min(spans.values()),"near_sync_pairs":rel,
            "parallel_equal_rings":loops,"fixed_center_fit":pivot,"four_bar_reproduction":reducible,
            "virtual_flags": (["ALL_BODY_NEAR_SYNCHRONY"] if rel else [])
            + (["PARALLEL_EQUAL_FOUR_BODY_RING"] if loops else [])
            + (["HIGHER_ORDER_FIXED_CENTER"] if high and pivot and pivot["max_residual_mm"]<PIVOT_FLOOR_MM else [])
            + (["HIGHER_ORDER_REPRODUCED_BY_FOUR_BAR"] if reducible and reducible["reproduced_by_four_bar"] else [])}
