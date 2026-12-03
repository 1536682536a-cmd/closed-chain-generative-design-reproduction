"""Conditional cut-parameter conflict cells from segment orientation roots.

At fixed computed joint layout/branch/pose, contour vertices are affine in
cut x. Orientation tests are at most quadratic. Roots partition the bounded
cut axis into cells with unchanged intersection predicates. Only interior
collision cells are removed; numerical root neighborhoods stay searchable.
"""
import numpy as np
from spatial_folding_wing.ideal_planar_v38.model import segment_gap

def cross(a,b):return a[0]*b[1]-a[1]*b[0]

def orientation_coefficients(a,b,c):
    # Each point is [constant_xy, cut_slope_xy].
    u0,u1=b-a;v0,v1=c-a
    return np.array([cross(u0,v0),cross(u0,v1)+cross(u1,v0),cross(u1,v1)])

def collision_cells(first,second,lo,hi):
    a,b=first;c,d=second;polys=[orientation_coefficients(a,b,c),orientation_coefficients(a,b,d),orientation_coefficients(c,d,a),orientation_coefficients(c,d,b)]
    roots=[float(lo),float(hi)]
    for p in polys:
        scale=max(1.,float(np.max(np.abs(p))));order=2
        while order>0 and abs(p[order])<scale*1e-13:order-=1
        if order:
            for z in np.polynomial.polynomial.polyroots(p[:order+1]):
                if abs(z.imag)<1e-8 and lo<z.real<hi:roots.append(float(z.real))
    # Coordinate ordering also matters when orientation polynomials vanish
    # identically (collinear contact over an interval).
    if any(np.max(np.abs(p))<1e-10 for p in polys):
        points=[a,b,c,d]
        for i,p in enumerate(points):
            for q in points[i+1:]:
                for k in range(2):
                    denom=p[1,k]-q[1,k]
                    if abs(denom)>1e-13:
                        z=-(p[0,k]-q[0,k])/denom
                        if lo<z<hi:roots.append(float(z))
    roots=sorted(set(roots));bad=[]
    for x,y in zip(roots,roots[1:]):
        guard=1e-7*(1+max(abs(x),abs(y)));left,right=x+guard,y-guard
        if left>=right:continue
        mid=(left+right)/2;u=np.array([p[0]+mid*p[1] for p in first]);v=np.array([p[0]+mid*p[1] for p in second])
        if segment_gap(u,v)==0:bad.append((left,right))
    return bad

def subtract(intervals,bad):
    out=intervals
    for x,y in bad:
        new=[]
        for a,b in out:
            if y<=a or x>=b:new.append((a,b));continue
            if a<x:new.append((a,x))
            if y<b:new.append((y,b))
        out=new
    return out

def conditioned_cut_domain(g,c):
    intervals=g.owner_interval();rules=[]
    if not intervals:return intervals,rules
    lo,hi=g.task['cut_bounds']['x0_mm']
    for f,m,s in g.worst_rod_skin_pairs(c):
        rod=np.stack([g.rods[f,m],np.zeros((2,2))],axis=1)
        skin=np.stack([g.skin_base[f,s],g.skin_slope[f,s]],axis=1)
        bad=collision_cells(rod,skin,lo,hi)
        if bad:
            rules.append({'angle_deg':float(g.angles[f]),'pair':[g.built['members'][m]['id'],g.built['skins'][s]['id']],
                'excluded_open_cut_intervals_mm':bad,'scope':'This fixed layout, computed assembly branch, pose and task geometry only; numerical root neighborhoods retained.'})
            rules[-1].update(rod_segment_mm=g.rods[f,m].tolist(),skin_affine_segment_coefficients=skin.tolist())
            intervals=subtract(intervals,bad)
        if not intervals:break
    return intervals,rules
