"""Independently continue a declared R-joint drive without imposing W poses."""
import math
import time
import numpy as np
from scipy.optimize import least_squares


def forward_audit(adapter,built,task,seconds=30,*,drive_pair=None):
    frames=built['frames'];initial=frames[0]['joints'];moving=tuple(o for o in adapter.bodies if o!='G')
    index={o:3*i for i,o in enumerate(moving)};n=3*len(moving)
    if 2*len(adapter.pairs)+1!=n:raise ValueError('Forward audit requires generic one-DOF R linkage')
    ports=[]
    for a,b in adapter.pairs:
        common=set(adapter.owner_joints[a])&set(adapter.owner_joints[b])
        if len(common)!=1:raise ValueError('Ambiguous drive joint')
        ports.append((a,b,next(iter(common))))
    angles={o:np.unwrap([math.atan2(f['poses'][o][0][1][0],f['poses'][o][0][0][0]) for f in frames]) for o in adapter.bodies}
    choices=[]
    for a,b,j in ports:
        if drive_pair is not None:
            if set(drive_pair) != {a,b}:
                continue
            a,b=drive_pair
        q=angles[b]-angles[a];q=q-q[0];d=np.diff(q)
        if len(d) and (np.all(d>1e-10) or np.all(d<-1e-10)):
            choices.append((int('G' in (a,b)),float(np.min(np.abs(d)/np.maximum(1e-12,np.abs(np.diff([f['angle_deg'] for f in frames]))))),a,b,j,q))
    if not choices:return {'status':'UNKNOWN_NO_REGULAR_MONOTONE_JOINT_DRIVE_FOUND'}
    _,_,drive_a,drive_b,drive_j,inputs=max(choices,key=lambda c:(c[0],c[1]))
    length=max(task['aircraft']['H'],task['aircraft']['LG']+task['aircraft']['LW'])
    def pose(x,o):
        if o=='G':return np.eye(2),np.zeros(2),0.
        k=index[o];theta=x[k+2];c,s=math.cos(theta),math.sin(theta)
        return np.array([[c,-s],[s,c]]),x[k:k+2],theta
    def residual(x,q):
        values=[]
        for a,b,j in ports:
            A,T,_=pose(x,a);B,U,_=pose(x,b);p=np.array(initial[j]);values.extend(A@p+T-B@p-U)
        values.append(length*(pose(x,drive_b)[2]-pose(x,drive_a)[2]-q))
        return np.array(values)
    def jacobian(x,q):
        J=np.zeros((n,n))
        for i,(a,b,j) in enumerate(ports):
            p=np.array(initial[j]);perp=np.array([-p[1],p[0]])
            for o,sign in ((a,1),(b,-1)):
                if o=='G':continue
                k=index[o];R,_,_=pose(x,o);J[2*i:2*i+2,k:k+2]+=sign*np.eye(2);J[2*i:2*i+2,k+2]+=sign*(R@perp)
        for o,sign in ((drive_a,-1),(drive_b,1)):
            if o!='G':J[-1,index[o]+2]=sign*length
        return J
    scales=np.full(n,length);scales[2::3]=1
    previous=np.zeros(n);started=time.perf_counter();rows=[];maximum=0.;max_output=0.
    for frame,q in zip(frames,inputs):
        if time.perf_counter()-started>seconds:return {'status':'UNKNOWN_FORWARD_DRIVE_TIME_LIMIT','checked_poses':len(rows)}
        solved=least_squares(residual,previous,jac=jacobian,args=(q,),method='lm',max_nfev=100,ftol=1e-11,xtol=1e-11,gtol=1e-11)
        error=float(np.max(np.abs(residual(solved.x,q))));minimum=float(np.linalg.svd(jacobian(solved.x,q)*scales[None,:]/length,compute_uv=False).min())
        if not solved.success or error>task['sampling']['closure_tolerance_mm'] or minimum<task['sampling']['singularity_floor']:
            return {'status':'UNKNOWN_FORWARD_DRIVE_CLOSURE_OR_SINGULARITY','angle_deg':frame['angle_deg'],'residual_mm':error,'minimum_scaled_singular_value':minimum}
        if rows and np.max(np.abs((solved.x-previous)[2::3]))>.5:return {'status':'UNKNOWN_FORWARD_DRIVE_BRANCH_STEP','angle_deg':frame['angle_deg']}
        for owner,js in adapter.owner_joints.items():
            R,T,_=pose(solved.x,owner)
            for j in js:maximum=max(maximum,float(np.linalg.norm(R@initial[j]+T-frame['joints'][j])))
        theta=pose(solved.x,'W')[2];max_output=max(max_output,abs(math.degrees(theta)-frame['angle_deg']))
        if maximum>1e-5 or max_output>1e-5:return {'status':'UNKNOWN_FORWARD_DRIVE_MOTION_MISMATCH','maximum_joint_difference_mm':maximum,'maximum_output_angle_difference_deg':max_output}
        rows.append({'output_angle_deg':frame['angle_deg'],'drive_angle_deg':math.degrees(q),'minimum_scaled_singular_value':minimum,'closure_residual_mm':error})
        previous=solved.x
    return {'status':'PASSED_INDEPENDENT_R_JOINT_DRIVE','drive_joint':drive_j,'drive_pair':[drive_a,drive_b],'ground_mounted':'G' in (drive_a,drive_b),
        'pose_count':len(rows),'maximum_joint_difference_mm':maximum,'maximum_output_angle_difference_deg':max_output,'rows':rows,
        'scope':'Continuation from the initial assembly using one relative R-joint angle only; W rotation and translation are solved, never supplied as closure constraints.'}
