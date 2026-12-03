"""Independent driven closure and conservative cell bounds for the geometry review."""
import math

import numpy as np
from scipy.optimize import brentq, least_squares

from .shared_geometry import _cross, _interval_bounds, _pose_evidence, boundary_margins

DENSE_STEP_DEG = 0.25


class DrivenBranch:
    """Solve the selected relative rotation with fixed-wing coordinates held fixed."""

    def __init__(self, geom, drive_pair):
        self.geom = geom
        self.bodies = [b for b in geom.adapter.bodies if b != "G"]
        self.slots = {b:3*i for i,b in enumerate(self.bodies)}
        self.n = 3*len(self.bodies)
        if self.n != 2*len(geom.adapter.pairs)+1:
            raise ValueError("DRIVEN_CLOSURE_REQUIRES_ONE_DOF")
        if frozenset(drive_pair) not in map(frozenset, geom.adapter.pairs):
            raise ValueError("DRIVE_IS_NOT_A_REVOLUTE_JOINT")
        self.scale = boundary_margins(geom)["task_scale_mm"]
        points = geom.built["initial_joints"]
        self.centers = {b:np.mean([points[j] for j in geom.adapter.owner_joints[b]],axis=0)
                        for b in self.bodies}
        self.joints = []
        self.lipschitz = 0.
        for a,b in geom.adapter.pairs:
            j, = set(geom.adapter.owner_joints[a]) & set(geom.adapter.owner_joints[b])
            entries = [(owner,sign,(points[j]-self.centers[owner])/self.scale)
                       for owner,sign in ((a,1.),(b,-1.)) if owner != "G"]
            self.joints.append(entries)
            self.lipschitz = max(self.lipschitz,sum(np.linalg.norm(p) for _,_,p in entries))
        self.drive = np.zeros(self.n)
        for b,sign in zip(drive_pair,(-1,1)):
            if b != "G":
                self.drive[self.slots[b]+2] = sign

    def _rotation(self, x, b):
        t = x[self.slots[b]+2]
        c,s = math.cos(t),math.sin(t)
        return np.array([[c,-s],[s,c]])

    def system(self, x, q, jacobian=False):
        result = np.zeros((self.n,self.n)) if jacobian else np.zeros(self.n)
        rotations = {b:self._rotation(x,b) for b in self.bodies}
        for k,entries in enumerate(self.joints):
            row = slice(2*k,2*k+2)
            for owner,sign,p in entries:
                i = self.slots[owner]
                rp = rotations[owner]@p
                if jacobian:
                    result[row,i:i+2] += sign*np.eye(2)
                    result[row,i+2] += sign*np.array([-rp[1],rp[0]])
                else:
                    result[row] += sign*(x[i:i+2]+rp-p)
        result[-1] = self.drive if jacobian else self.drive@x-q
        return result

    def frame(self, x, q):
        angles = x[2::3]
        poses = {"G":(np.eye(2),np.zeros(2))}
        for b in self.bodies:
            i = self.slots[b]
            R = self._rotation(x,b)
            c = self.centers[b]
            poses[b] = (R,self.scale*x[i:i+2]+c-R@c)
        return {"angle_deg":math.degrees(angles[self.slots["W"]//3]),
                "input_angle_deg":math.degrees(q),"poses":poses,
                "_drive_state":x,"_drive_radians":q,"_solved_drive_state":True,
                "closure_residual_mm":float(np.linalg.norm(self.system(x,q)[:-1],ord=np.inf)*self.scale)}

    def solve(self, q, guess):
        fit = least_squares(self.system,guess,args=(q,),
                            jac=lambda x,q:self.system(x,q,True),method="lm",max_nfev=100,
                            ftol=1e-12,xtol=1e-12,gtol=1e-12)
        J = self.system(fit.x,q,True)
        floor = self.geom.task["sampling"]["singularity_floor"]
        tol = self.geom.task["sampling"]["closure_tolerance_mm"]/self.scale
        if (not fit.success or np.linalg.norm(self.system(fit.x,q),ord=np.inf) > tol
                or np.linalg.svd(J,compute_uv=False)[-1] < floor):
            raise ValueError("DRIVEN_CLOSURE_OR_RANK_UNRESOLVED")
        return fit.x

    def _ball(self, a, b):
        x,q = a["_drive_state"],a["_drive_radians"]
        y,q1 = b["_drive_state"],b["_drive_radians"]
        J = self.system(x,q,True)
        try:
            inv = np.linalg.inv(J)
        except np.linalg.LinAlgError:
            return None
        resid = np.linalg.norm(inv@self.system(x,q),ord=np.inf)
        velocity = inv[:,-1]
        # A fixed-point map centred at the left solve encloses all drive values
        # in the cell. Matrix variation follows from the planar rotation bound.
        rounding = np.finfo(float).eps*self.n*max(1.,np.linalg.norm(x,ord=np.inf),abs(q),abs(q1))
        radius = 2.*max(resid+abs(q1-q)*np.linalg.norm(velocity,ord=np.inf)+rounding,
                        np.linalg.norm(y-x,ord=np.inf))
        contraction = np.linalg.norm(inv,ord=np.inf)*self.lipschitz*radius
        if contraction >= .5 or not math.isfinite(contraction):
            return None
        sensitivity = contraction*np.linalg.norm(velocity,ord=np.inf)/(1.-contraction)
        return radius,velocity,sensitivity,(resid+rounding)/(1.-contraction)

    @staticmethod
    def _separating_normal(vectors, lower_bounds, seam_delta):
        """Find a unit normal satisfying the strict projected margins."""
        lengths = np.linalg.norm(vectors, axis=1)
        if np.any(lengths <= lower_bounds) or not np.all(np.isfinite(lengths)):
            return None
        directions = vectors / lengths[:, None]
        bounds = lower_bounds / lengths
        phases = np.arctan2(directions[:, 1], directions[:, 0])
        half_widths = np.arccos(bounds)
        limits = np.concatenate((phases - half_widths, phases + half_widths))
        if np.any(seam_delta):
            phase = math.atan2(seam_delta[1], seam_delta[0])
            limits = np.append(limits, [phase - math.pi / 2, phase + math.pi / 2])
        limits = np.sort(np.mod(limits, math.tau))
        next_limits = np.append(limits[1:], limits[0] + math.tau)
        # Between consecutive boundaries, the truth of each strict inequality
        # is constant. Deployed tips may lie together on the separator.
        for angle in (limits + next_limits) / 2:
            normal = np.array([math.cos(angle), math.sin(angle)])
            if np.all(directions @ normal > bounds) and seam_delta @ normal >= 0.:
                return normal
        return None

    def _one_sided_opening(self, geom, a, b, radius, velocity, sensitivity):
        sign = math.copysign(1., b["_drive_radians"] - a["_drive_radians"])
        i = self.slots["W"]
        fixed_rotation, fixed_translation = a["poses"]["G"]
        moving_rotation, moving_translation = a["poses"]["W"]
        seam_pairs = geom.pair_indices[geom.matching_seams]
        if len(seam_pairs) != 2:
            return False
        for g, w in seam_pairs:
            g_outer, g_tip = np.asarray(geom.shapes[g]["points"])
            w_tip, w_outer = np.asarray(geom.shapes[w]["points"])
            fixed_direction = fixed_rotation @ (g_tip - g_outer)
            moving_direction = moving_rotation @ (w_outer - w_tip)
            seam_delta = (moving_rotation @ w_tip + moving_translation
                          - (fixed_rotation @ g_tip + fixed_translation))
            arm = moving_rotation @ (w_tip - self.centers["W"])
            tip_rate = sign * (self.scale * velocity[i:i+2]
                               + velocity[i+2] * np.array([-arm[1], arm[0]]))
            error = (math.sqrt(2) * self.scale * sensitivity
                     + np.linalg.norm(arm) * (sensitivity + radius * abs(velocity[i+2])))
            vectors = np.array([fixed_direction, moving_direction, tip_rate])
            margins = np.array([0., np.linalg.norm(moving_direction) * radius, error])
            if self._separating_normal(vectors, margins, seam_delta) is None:
                return False
        return True

    def certificate(self, geom, a, b):
        if not a.keys() >= {"_drive_state","_drive_radians"} or not b.keys() >= {"_drive_state","_drive_radians"}:
            return None
        if a["_drive_radians"] == b["_drive_radians"]:
            return None
        proof = self._ball(a,b)
        if proof is None:
            return None
        radius,velocity,sensitivity,root_error = proof
        dq = abs(b["_drive_radians"]-a["_drive_radians"])
        origins,directions,motion,turn = [],[],[],[]
        for shape in geom.shapes:
            owner = shape["owner"]
            R,T = a["poses"][owner]
            is_ray = shape["shape"] == "RAY"
            points = np.asarray([shape["origin"]] if is_ray else shape["points"])
            d = np.asarray(shape["direction"]) if is_ray else np.zeros(2)
            directions.append(R@d/np.linalg.norm(d) if is_ray else d)
            origins.append(R@points[0]+T)
            if owner == "G":
                angular = movement = 0.
            else:
                i = self.slots[owner]
                local = np.linalg.norm(points-self.centers[owner],axis=1).max()
                # Integrate the enclosed rates and account for the numerical
                # left-anchor solve residual before measuring displacement.
                if a.get("_solved_drive_state"):
                    error = root_error
                    angular = min(radius,dq*(abs(velocity[i+2])+sensitivity)+error)
                    trans = min(math.sqrt(2)*radius,dq*(np.linalg.norm(velocity[i:i+2])+math.sqrt(2)*sensitivity)
                                +math.sqrt(2)*error)
                else:
                    angular,trans = radius,math.sqrt(2)*radius
                movement = self.scale*trans+local*angular
            turn.append(angular if is_ray else 0.)
            motion.append(movement)
        origins,directions,motion,turn = map(np.asarray,(origins,directions,motion,turn))
        i,j = geom.pair_indices.T
        # A nearest point on a ray paired with a bounded segment is no farther
        # along the ray than the greatest origin-to-segment-end displacement.
        lengths = np.array([np.linalg.norm(np.diff(s["points"],axis=0)) if s["shape"] != "RAY" else 0.
                            for s in geom.shapes])
        base = motion[i]+motion[j]
        origin_gap = np.linalg.norm(origins[i]-origins[j],axis=1)+base
        span_i, span_j = origin_gap+lengths[j], origin_gap+lengths[i]
        both = (np.linalg.norm(directions[i],axis=1)>0)&(np.linalg.norm(directions[j],axis=1)>0)
        if np.any(both):
            d,e = directions[i[both]],directions[j[both]]
            uncertainty = turn[i[both]]+turn[j[both]]
            opposite = np.sum(d*e,axis=1)+uncertainty <= 0.
            det = np.abs(_cross(d,e))-uncertainty
            with np.errstate(divide="ignore",invalid="ignore"):
                reach = np.where(opposite,origin_gap[both],
                                 np.where(det>0.,origin_gap[both]/det,np.inf))
            span_i[both] = span_j[both] = reach
        with np.errstate(invalid="ignore"):
            # The enclosure is based on the left anchor only.
            loss = base+np.where(turn[i]>0.,turn[i]*span_i,0.)+np.where(turn[j]>0.,turn[j]*span_j,0.)
        moving = a["angle_deg"] == 0. and a["_drive_radians"] == 0. and not np.any(a["_drive_state"]) and self._one_sided_opening(geom,a,b,radius,velocity,sensitivity)
        return {"branch_verified":True,"pair_distance_loss_mm":loss,
                "bound_anchor":"LEFT","one_sided_opening_verified":moving}


    def adaptive_certificate(self, geom, a, b, *, depth_limit=8):
        """Refine a saved interval without changing its original pose indices."""
        ea,da = _pose_evidence(geom,a,deployed=a["angle_deg"] == 0. and not np.any(a["_drive_state"]))
        eb,db = _pose_evidence(geom,b)
        if ea["status"] != "CLEAR" or eb["status"] == "UNRESOLVED":
            return None
        def prove(left,right,lv,rv,right_evidence,depth):
            bound = _interval_bounds(geom,left,right,lv,rv,self.certificate)
            if bound is not None and right_evidence["status"] == "CLEAR":
                return {"branch_verified":True,"subdivision_lower_mm":bound}
            if depth >= depth_limit:
                return None
            # The exterior poses must share a certified local branch, or the
            # finer cells must separately connect to both saved endpoints.
            q0,q1 = left["_drive_radians"],right["_drive_radians"]
            q = (q0+q1)/2
            if q in (q0,q1):
                return None
            try:
                middle = self.frame(self.solve(q,left["_drive_state"]),q)
            except (ValueError,np.linalg.LinAlgError):
                return None
            evidence,mv = _pose_evidence(geom,middle)
            if evidence["status"] == "CONTACT" and self._ball(left,middle) is not None:
                return {"first_subcell_contact":{"bracket_deg":[left["angle_deg"],middle["angle_deg"]],
                          "input_angle_deg":middle["input_angle_deg"],"contacts":evidence["contacts"]}}
            if evidence["status"] != "CLEAR":
                return None
            first = prove(left,middle,lv,mv,evidence,depth+1)
            if not first or first.get("first_subcell_contact"):
                return first
            second = prove(middle,right,mv,rv,right_evidence,depth+1)
            if not second or second.get("first_subcell_contact"):
                return second
            return {"branch_verified":True,"subdivision_lower_mm":
                    min(first["subdivision_lower_mm"],second["subdivision_lower_mm"])}
        return prove(a,b,da,db,eb,0)


def _cut_face_departure(level, tip, velocity, slope, normal, beta_cut):
    vx, vy = map(float, velocity)
    speed = math.hypot(vx, vy)
    separation = vx + slope * vy
    projection = normal[0] * (separation / speed) if speed else None
    gamma = math.degrees(math.asin(max(-1., min(1., projection)))) if speed else None
    opens = separation > 0.
    if vy == 0.:
        beta_critical = None
        relation = "ALL_ANGLES" if opens else "NO_ANGLE"
        delta_beta = 0. if opens else None
        margin = None
    else:
        direction = math.copysign(1., vy)
        beta_critical = math.degrees(math.atan2(-direction * vx, abs(vy)))
        relation = ">" if vy > 0. else "<"
        signed_margin = direction * (beta_cut - beta_critical)
        delta_beta = 0. if opens else max(0., -signed_margin)
        margin = max(0., signed_margin) if opens else None
    return {"level":level, "cut_tip_mm":tip.tolist(),
            "velocity_mm_per_rad_of_input_travel":[vx, vy],
            "beta_cut_deg":beta_cut, "gamma_deg":gamma,
            "beta_critical_deg":beta_critical, "beta_inequality":relation,
            "delta_beta_deg":delta_beta, "positive_beta_margin_deg":margin,
            "departure_status":("STATIONARY_FIRST_ORDER" if not speed else
                                "SEPARATING" if opens else "NON_SEPARATING")}


def startup_cut_face_diagnostics(geom, drive_pair, delta_deg):
    """Report local first-order face departure for the commanded input direction."""
    try:
        stroke = float(delta_deg)
    except (ValueError, TypeError):
        return {"status":"INPUT_DIRECTION_UNRESOLVED", "skins":[]}
    if not math.isfinite(stroke) or stroke == 0.:
        return {"status":"INPUT_DIRECTION_UNRESOLVED", "skins":[]}
    try:
        branch = DrivenBranch(geom, drive_pair)
        jacobian = branch.system(np.zeros(branch.n), 0., jacobian=True)
        singular_values = np.linalg.svd(jacobian, compute_uv=False)
        if singular_values[-1] < geom.task["sampling"]["singularity_floor"]:
            return {"status":"STARTUP_JACOBIAN_UNRESOLVED", "skins":[]}
        rhs = np.zeros(branch.n)
        rhs[-1] = math.copysign(1., stroke)
        rate = np.linalg.solve(jacobian, rhs)
    except (ValueError, np.linalg.LinAlgError):
        return {"status":"STARTUP_JACOBIAN_UNRESOLVED", "skins":[]}
    if not np.all(np.isfinite(rate)):
        return {"status":"STARTUP_JACOBIAN_UNRESOLVED", "skins":[]}
    slope = float(geom.spec["cut"]["s"])
    beta_cut = math.degrees(math.atan(slope))
    normal = np.array([1., slope]) / math.hypot(1., slope)
    slot = branch.slots["W"]
    skins = []
    for _, moving in geom.pair_indices[geom.matching_seams]:
        skin = geom.shapes[moving]
        level = int(skin["id"].rsplit(":", 1)[-1])
        tip = np.asarray(skin["points"][0])
        arm = tip - branch.centers["W"]
        velocity = (branch.scale * rate[slot:slot+2]
                    + rate[slot+2] * np.array([-arm[1], arm[0]]))
        skins.append(_cut_face_departure(level, tip, velocity, slope, normal, beta_cut))
    return {"status":"LOCAL_FIRST_ORDER_DIAGNOSTIC", "cut_normal_fixed_to_moving":normal.tolist(),
            "skins":sorted(skins, key=lambda row:row["level"])}


def trace_driven(geom, drive_pair, delta_deg, *, step_deg=DENSE_STEP_DEG, refine_depth=7,
                 fold_step_deg=None, certify_intervals=True, stop_at_contact=True):
    """Reconstruct in input order and preserve the prefix at the first failed solve."""
    if not math.isfinite(delta_deg) or not math.isfinite(step_deg) or step_deg <= 0.:
        raise ValueError("INVALID_DRIVE_TRACE_RANGE")
    if fold_step_deg is not None and (not math.isfinite(fold_step_deg) or fold_step_deg <= 0.):
        raise ValueError("INVALID_FOLD_STEP")
    branch = DrivenBranch(geom,drive_pair)
    n = max(1,math.ceil(abs(delta_deg)/step_deg))
    x = np.zeros(branch.n)
    frames = [branch.frame(x,0.)]
    failure = None
    target = geom.task["target_fold_angle_deg"]
    direction = math.copysign(1.,target)
    angle_tol = math.degrees(geom.task["sampling"]["closure_tolerance_mm"]/branch.scale)
    geom_prefix = True
    reached = False
    a_evidence,a_values = _pose_evidence(geom,frames[0],deployed=True)
    contact = a_evidence["status"] == "CONTACT"

    def advance(q, depth=0):
        nonlocal x,geom_prefix,reached,a_evidence,a_values,contact,failure
        if reached or (stop_at_contact and contact):
            return
        left = frames[-1]
        q0 = left["_drive_radians"]
        candidate = branch.solve(q,x)
        f = branch.frame(candidate,q)
        if fold_step_deg is not None and abs(f["angle_deg"]-left["angle_deg"]) > fold_step_deg + angle_tol:
            midpoint = (q0+q)/2
            if midpoint in (q0,q):
                raise ValueError("DENSE_FOLD_STEP_UNRESOLVED")
            advance(midpoint,depth+1)
            advance(q,depth+1)
            return
        if direction*(f["angle_deg"]-target) > angle_tol and direction*(left["angle_deg"]-target) < 0.:
            def crossing(value):
                return branch.frame(branch.solve(value,x),value)["angle_deg"]-target
            q = brentq(crossing,min(q0,q),max(q0,q),xtol=1e-14)
            candidate = branch.solve(q,x)
            f = branch.frame(candidate,q)
        b_evidence,b_values = _pose_evidence(geom,f) if stop_at_contact or certify_intervals else (None,None)
        branch_bound = branch._ball(left,f)
        certificate = (certify_intervals and b_evidence["status"] == "CLEAR" and branch_bound is not None and
                       _interval_bounds(geom,left,f,a_values,b_values,branch.certificate) is not None)
        geometry_refinement = certify_intervals and geom_prefix and not certificate
        contact_refinement = stop_at_contact and b_evidence["status"] == "CONTACT"
        if depth < refine_depth and (branch_bound is None or geometry_refinement or contact_refinement):
            advance((q0+q)/2,depth+1)
            advance(q,depth+1)
            return
        if branch_bound is None:
            sign_before, _ = np.linalg.slogdet(branch.system(x, q0, jacobian=True))
            sign_after, _ = np.linalg.slogdet(branch.system(candidate, q, jacobian=True))
            if sign_before == 0. or sign_before != sign_after or np.max(np.abs(candidate[2::3]-x[2::3])) >= math.pi/2:
                raise ValueError("DRIVEN_SAME_BRANCH_UNRESOLVED")
            if failure is None:
                failure = {"input_interval_deg":[left["input_angle_deg"],f["input_angle_deg"]],
                           "reason":"SAME_BRANCH_BOUND_MISSING_SAMPLED_SOLVE"}
        x = candidate
        frames.append(f)
        a_evidence,a_values = b_evidence,b_values
        geom_prefix &= certificate
        reached = direction*(f["angle_deg"]-target) >= -angle_tol and target != 0.
        contact = b_evidence is not None and b_evidence["status"] == "CONTACT"

    for q in np.linspace(0.,math.radians(delta_deg),n+1)[1:]:
        if reached or (stop_at_contact and contact):
            break
        try:
            advance(float(q))
        except (ValueError,np.linalg.LinAlgError) as exc:
            failure = {"input_interval_deg":[frames[-1]["input_angle_deg"],math.degrees(q)],"reason":str(exc)}
            break
    return frames,branch.certificate if certify_intervals else None,failure
