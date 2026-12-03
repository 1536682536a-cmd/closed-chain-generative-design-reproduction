"""Distance to a closed half-strip: finite cap plus two genuine infinite rays.

No long finite surrogate or global half-plane is substituted for the wing.
Distances are Euclidean at a saved pose. This is not continuous certification.
"""
from dataclasses import dataclass
import numpy as np


def cross(a,b):return float(a[0]*b[1]-a[1]*b[0])


def point_segment(p,a,b):
    d=b-a;t=float((p-a)@d)/float(d@d) if d@d>1e-24 else 0.
    return float(np.linalg.norm(p-a-np.clip(t,0,1)*d))


def point_ray(p,a,u):
    return float(np.linalg.norm(p-a-max(0.,float((p-a)@u)/float(u@u))*u))


def boundary_distance(a,u,ray_a,b,v,ray_b):
    determinant=cross(u,v);scale=max(1.,np.linalg.norm(u)*np.linalg.norm(v))
    if abs(determinant)>1e-14*scale:
        t=cross(b-a,v)/determinant;s=cross(b-a,u)/determinant
        if t>=-1e-12 and s>=-1e-12 and (ray_a or t<=1+1e-12) and (ray_b or s<=1+1e-12):return 0.
    da=point_ray if ray_a else lambda p,a,u:point_segment(p,a,a+u)
    db=point_ray if ray_b else lambda p,a,u:point_segment(p,a,a+u)
    values=[db(a,b,v),da(b,a,u)]
    if not ray_a:values.append(db(a+u,b,v))
    if not ray_b:values.append(da(b+v,a,u))
    return min(values)


@dataclass
class HalfStrip:
    cap: np.ndarray
    direction: np.ndarray
    A: np.ndarray
    b: np.ndarray
    owner: str=''

    @classmethod
    def reference(cls,owner,x,normal,lower,upper):
        n=np.array(normal,dtype=float);side=-1. if owner=='G' else 1.
        cap=np.array([[x,(lower-n[0]*x)/n[1]],[x,(upper-n[0]*x)/n[1]]])
        direction=side*np.array([1.,-n[0]/n[1]]);direction/=np.linalg.norm(direction)
        A=np.array([[-side,0.],n,-n]);b=np.array([-side*x,upper,-lower])
        return cls(cap,direction,A,b,owner)

    def moved(self,R,T):
        A=self.A@np.asarray(R).T
        return HalfStrip(self.cap@np.asarray(R).T+T,np.asarray(R)@self.direction,A,self.b+A@T,self.owner)

    def contains(self,p,tolerance=1e-10):return bool(np.max(self.A@p-self.b)<=tolerance)

    def boundaries(self):
        return [(self.cap[0],self.cap[1]-self.cap[0],False),
                (self.cap[0],self.direction,True),(self.cap[1],self.direction,True)]

    def point_distances(self,points):
        p=np.asarray(points,dtype=float);a,b=self.cap;d=b-a
        t=np.clip((p-a)@d/(d@d),0,1);distance=np.linalg.norm(p-a-t[:,None]*d,axis=1)
        for start in self.cap:
            t=np.maximum(0,(p-start)@self.direction)
            distance=np.minimum(distance,np.linalg.norm(p-start-t[:,None]*self.direction,axis=1))
        violation=p@self.A.T-self.b
        inside=np.all(violation<=1e-10,axis=1);distance[inside]=0.
        return distance

    def segment_distance(self,a,b):
        # Liang-Barsky clipping against the three defining half-planes.
        lo,hi=0.,1.;d=b-a
        for normal,bound in zip(self.A,self.b):
            q=float(normal@d);r=float(bound-normal@a)
            if abs(q)<1e-14:
                if r<0:break
            elif q>0:hi=min(hi,r/q)
            else:lo=max(lo,r/q)
            if lo>hi:break
        else:
            if lo<=hi:return 0.
        return min(boundary_distance(a,d,False,p,u,ray) for p,u,ray in self.boundaries())

    def polygon_distance(self,points):
        p=np.asarray(points,dtype=float)
        if any(self.contains(q) for q in p):return 0.
        from spatial_folding_wing.collision.envelope2d import _point_in_polygon
        if any(_point_in_polygon(tuple(q),tuple(map(tuple,p))) for q in self.cap):return 0.
        return min(self.segment_distance(a,b) for a,b in zip(p,np.roll(p,-1,axis=0)))

    def distance(self,other):
        if any(self.contains(p) for p in other.cap) or any(other.contains(p) for p in self.cap):return 0.
        return min(boundary_distance(a,u,ra,b,v,rb) for a,u,ra in self.boundaries() for b,v,rb in other.boundaries())

    def record(self):return {'owner':self.owner,'cap_mm':self.cap.tolist(),'outward_infinite_direction':self.direction.tolist(),
        'halfplanes_A':self.A.tolist(),'halfplanes_b':self.b.tolist(),'shape':'CLOSED_UNBOUNDED_HALF_STRIP'}
