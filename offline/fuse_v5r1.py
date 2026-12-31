"""V5-R1 ablation (still V5) on 5.json per GPT plan B-G cumulative.
A=old fuse6, B=3axis bias full static, C=quaternion+dynamic gravity,
D=extrinsic approx (grid-searched small offsets), E=deskew timing refined,
F=scan-to-submap, G=3D vertical-plane walls (no 25cm merge/0.6m suppression).
"""
import json, math, bisect, itertools
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

DATA='/home/hatch/workspace/user/files/5.json'
d=json.load(open(DATA)); IMU=d['imu']; A1=d['a1']
MONO=np.array([r['mono'] for r in IMU],float)
GYRO=np.array([r['gyro'] for r in IMU],float)  # deg/s phone frame
ACC=np.array([r['acc'] for r in IMU],float)
PM=np.array([f['phone_mono'] for f in A1],float)
ESP=np.array([f['frame']['esp_ms'] for f in A1],float)

# ---------- static window / bias ----------
def static_bias():
    # static segment nearest first A1 frame: |gyro|<6, |acc| in [9.3,10.2], within +-2.5s of first frame
    gn=np.linalg.norm(GYRO,axis=1); an=np.linalg.norm(ACC,axis=1)
    ok=(gn<6)&(an>9.3)&(an<10.2)&(np.abs(MONO-PM[0])<2500)
    idx=np.where(ok)[0]
    # longest contiguous-ish run (allow small gaps in index)
    best=[]; cur=[idx[0]]
    for i in idx[1:]:
        if i-cur[-1]<=3: cur.append(i)
        else:
            if len(cur)>len(best): best=cur
            cur=[i]
    if len(cur)>len(best): best=cur
    sel=np.array(best)
    bias=np.median(GYRO[sel],axis=0)
    return bias, sel

BIAS3, STATIC_SEL = static_bias()
# old scalar bias (fuse6)
def old_scalar_bias():
    best=None
    for i in range(0,max(1,min(300,len(IMU)-70)),5):
        vals=[-np.dot(GYRO[j],ACC[j])/np.linalg.norm(ACC[j]) for j in range(i,i+70)]
        m=np.mean(np.abs(vals))
        if best is None or m<best[0]: best=(m,float(np.mean(vals)))
    return max(-0.6,min(0.6,best[1]))
BIAS_OLD=old_scalar_bias()

# ---------- quaternion helpers (proper frame B': x=phone x, y=phone y, z=-phone z) ----------
# gyro' axial transform under mirror diag(1,1,-1): (-gx,-gy,gz); acc' polar: (ax,ay,-az)
GYRO_P=np.column_stack([GYRO[:,0],GYRO[:,1],-GYRO[:,2]])
BIAS_P=np.array([BIAS3[0],BIAS3[1],-BIAS3[2]])
ACC_P=np.column_stack([ACC[:,0],ACC[:,1],-ACC[:,2]])

def qmul(a,b):
    w1,x1,y1,z1=a; w2,x2,y2,z2=b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
def qmat(q):
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def q_from_up(up):
    # R such that R @ up = [0,0,1] (minimal rotation), q body->world
    up=up/np.linalg.norm(up); z=np.array([0,0,1.])
    axis=np.cross(up,z); s=np.linalg.norm(axis); c=float(up@z)
    if s<1e-8: return np.array([1.,0,0,0])
    axis/=s; ang=math.acos(max(-1,min(1,c)))
    return np.array([math.cos(ang/2),*(axis*math.sin(ang/2))])
def slerp(qa,qb,t):
    dot=float(qa@qb)
    if dot<0: qb=-qb; dot=-dot
    if dot>0.9995:
        q=qa+t*(qb-qa); return q/np.linalg.norm(q)
    th=math.acos(max(-1,min(1,dot))); s=math.sin(th)
    return (math.sin((1-t)*th)*qa+math.sin(t*th)*qb)/s

def attitude_series(alpha=0.02):
    """Quaternion integration + dynamic gravity correction. Returns list of q, reliability."""
    up0=np.median(ACC_P[STATIC_SEL],axis=0); up0/=np.linalg.norm(up0)
    q=q_from_up(up0); qs=[]; rel=[]; start=int(STATIC_SEL[0])
    for i in range(len(IMU)):
        if i<start:
            qs.append(q.copy()); rel.append(1.0); continue
        if i>start:
            dt=(MONO[i]-MONO[i-1])/1000
            if 0<dt<0.1:
                om=np.radians(GYRO_P[i]-BIAS_P)  # rad/s body
                ang=np.linalg.norm(om)*dt
                if ang>1e-9:
                    ax=om/np.linalg.norm(om)
                    dq=np.array([math.cos(ang/2),*(ax*math.sin(ang/2))])
                    q=qmul(q,dq); q/=np.linalg.norm(q)
                # gravity correction (roll/pitch only)
                an=np.linalg.norm(ACC_P[i])
                if alpha>0 and an>1:
                    up_meas=ACC_P[i]/an
                    R=qmat(q); up_pred=R.T@np.array([0,0,1.])
                    gn=np.linalg.norm(GYRO[i]-BIAS3)
                    w=alpha*math.exp(-((an-9.8)/0.6)**2)/(1+(gn/80)**2)
                    delta=w*np.cross(up_meas,up_pred)  # body-frame small rotation (derived)
                    da=np.linalg.norm(delta)
                    if da>1e-12:
                        dq=np.array([math.cos(da/2),*(delta/da*math.sin(da/2))])
                        q=qmul(q,dq); q/=np.linalg.norm(q)
                    rel.append(float(w/alpha) if alpha else 0)
                else: rel.append(0.0)
            else: rel.append(0.0)
        else: rel.append(1.0)
        qs.append(q.copy())
    return qs, rel

def q_at(qs,mono):
    i=bisect.bisect_left(MONO.tolist(),mono)
    if i<=0: return qs[0]
    if i>=len(qs): return qs[-1]
    t=(mono-MONO[i-1])/max(1,MonoDiff(i))
    return slerp(qs[i-1],qs[i],min(1,max(0,t)))
def MonoDiff(i): return MONO[i]-MONO[i-1]

# ---------- old A/B series ----------
def old_series(use3axis):
    yaw=0; out=[]
    for i in range(len(IMU)):
        if i:
            dt=(MONO[i]-MONO[i-1])/1000
            if 0<dt<0.1:
                g=(GYRO[i]-BIAS3) if use3axis else GYRO[i]
                om=-np.dot(g,ACC[i])/np.linalg.norm(ACC[i])
                yaw+=math.radians(om-(0 if use3axis else BIAS_OLD))*dt
        up=-ACC[i]/np.linalg.norm(ACC[i])
        out.append((yaw,up))
    return out

def hybrid_series(alpha=0.1):
    yaw=0; out=[]; up=None
    for i in range(len(IMU)):
        meas=-ACC[i]/np.linalg.norm(ACC[i])
        if up is None: up=meas.copy()
        if i:
            dt=(MONO[i]-MONO[i-1])/1000
            if 0<dt<0.1:
                g=GYRO[i]-BIAS3
                om=-np.dot(g,ACC[i])/np.linalg.norm(ACC[i])
                yaw+=math.radians(om)*dt
                up=up-np.cross(np.radians(g),up)*dt; up/=np.linalg.norm(up)
                an=np.linalg.norm(ACC[i]); gn=np.linalg.norm(g)
                w=alpha*math.exp(-((an-9.8)/0.6)**2)/(1+(gn/80)**2)
                up=up+w*(meas-up); up/=np.linalg.norm(up)
        out.append((yaw,up.copy()))
    return out

def old_at(s,mono):
    i=bisect.bisect_left(MONO.tolist(),mono)
    if i<=0: return s[0]
    if i>=len(s): return s[-1]
    t=(mono-MONO[i-1])/max(1,MONO[i]-MONO[i-1])
    yaw=s[i-1][0]+(s[i][0]-s[i-1][0])*t
    up=s[i-1][1]*(1-t)+s[i][1]*t; up/=np.linalg.norm(up)
    return yaw,up

# ---------- frame points ----------
def rot_ext(yaw_d=0,pitch_d=0,roll_d=0):
    y,p,r=[math.radians(v) for v in (yaw_d,pitch_d,roll_d)]
    Rz=np.array([[math.cos(y),-math.sin(y),0],[math.sin(y),math.cos(y),0],[0,0,1]])
    Ry=np.array([[math.cos(p),0,math.sin(p)],[0,1,0],[-math.sin(p),0,math.cos(p)]])
    Rx=np.array([[1,0,0],[0,math.cos(r),-math.sin(r)],[0,math.sin(r),math.cos(r)]])
    return Rz@Ry@Rx

def build_frames(stage, alpha=0.1, ext=(0,0,0), t_ext=(0,0,0.03), T=180, offset=0, reverse=False):
    """Return list of dicts: pts_ref Nx3 (in frame ref attitude), R_ref or None, yaw_code, tilt, dyn"""
    frames=[]
    if stage in ('A','B','C','D','E','F','G'):
        s=old_series(use3axis=False) if stage=='A' else (old_series(use3axis=True) if stage=='B' else hybrid_series(alpha))
        for fi,f in enumerate(A1):
            mono=PM[fi]; pts=[]; yaws=[]
            for k,v in enumerate(f['frame']['data']['ranges']):
                if not v or not (0.12<v<12): continue
                kk=(359-k) if reverse else k
                ti=mono+offset-T+kk/360*T
                yaw,up=old_at(s,ti)
                a=k*math.pi/180; local=np.array([math.sin(a)*v,math.cos(a)*v,0.])
                if stage in ('D','E','F','G'): local=rot_ext(*ext)@local+np.array(t_ext,float)
                z=float(local@up); h=local-z*up
                fwd=np.array([0,1,0.])-up[1]*up; n=np.linalg.norm(fwd)
                fwd=fwd/n if n>1e-6 else np.array([0,1,0.]); right=np.cross(fwd,up)
                pts.append([float(h@right),float(h@fwd),z]); yaws.append(yaw)
            yaw0,up0=old_at(s,mono)
            i=bisect.bisect_left(MONO.tolist(),mono); i=min(i,len(IMU)-1)
            frames.append(dict(pts=np.array(pts),yaws=np.array(yaws),R=None,yaw_code=yaw0,
                               tilt=math.acos(max(-1,min(1,up0[2]))),dyn=abs(np.linalg.norm(ACC[i])-9.8)))
    else:
        qs,rel=attitude_series(alpha)
        Re=rot_ext(*ext); te=np.array(t_ext,float)
        for fi,f in enumerate(A1):
            mono=PM[fi]
            qref=q_at(qs,mono+offset); Rref=qmat(qref)
            pts=[]
            for k,v in enumerate(f['frame']['data']['ranges']):
                if not v or not (0.12<v<12): continue
                kk=(359-k) if reverse else k
                ti=mono+offset-T+kk/360*T
                Rti=qmat(q_at(qs,ti))
                a=k*math.pi/180; local=np.array([math.sin(a)*v,math.cos(a)*v,0.])
                if stage in ('D','E','F','G'): local=Re@local+te
                pts.append(Rref.T@(Rti@local))
            # tilt from Rref: body z vs world z
            tilt=math.acos(max(-1,min(1,Rref[2,2])))
            i=bisect.bisect_left(MONO.tolist(),mono); i=min(i,len(IMU)-1)
            # true heading of body y; code yaw = -true
            true_yaw=math.atan2(Rref[0,1],Rref[1,1])
            frames.append(dict(pts=np.array(pts),yaws=None,R=Rref,yaw_code=-true_yaw,
                               tilt=tilt,dyn=abs(np.linalg.norm(ACC[i])-9.8)))
    return frames

def world_pts(fr,x,y,dyaw):
    pts=fr['pts']
    if fr['R'] is None:
        yy=fr['yaws']+dyaw; c,sn=np.cos(yy),np.sin(yy)
        return np.column_stack([x+pts[:,0]*c+pts[:,1]*sn, y-pts[:,0]*sn+pts[:,1]*c, pts[:,2]+1.7])  # z 绝对高度,与 raw/v4 同口径
    else:
        # dyaw here is code-convention correction; world rotation = RotZ(-dyaw)
        c,sn=math.cos(-dyaw),math.sin(-dyaw)
        Rz=np.array([[c,-sn,0],[sn,c,0],[0,0,1]])
        return (Rz@fr['R']@pts.T).T+np.array([x,y,1.7])  # z 绝对高度,与 raw/v4 同口径

def icp(fr,map_pts,x,y,dyaw):
    tree=cKDTree(map_pts[:,:2]); resid=None; inl_ratio=0
    for it in range(12):
        sub={**fr,'pts':fr['pts'][::2]}
        if fr['yaws'] is not None: sub['yaws']=fr['yaws'][::2]
        cur=world_pts(sub,x,y,dyaw)[:,:2]
        dist,idx=tree.query(cur)
        thr=0.25 if it<6 else 0.12; mask=dist<thr
        resid=dist; inl_ratio=float(mask.mean()) if len(mask) else 0
        if mask.sum()<40: break
        A,B=cur[mask],map_pts[idx[mask],:2]; ca,cb=A.mean(0),B.mean(0)
        H=(A-ca).T@(B-cb); U,S,Vt=np.linalg.svd(H); R=Vt.T@U.T
        if np.linalg.det(R)<0: Vt[-1]*=-1; R=Vt.T@U.T
        dth=max(-0.04,min(0.04,math.atan2(R[1,0],R[0,0])))
        dyaw-=dth  # code convention both branches (world Rot(-yaw_code))
        t=cb-(R@ca)
        if np.linalg.norm(t)>0.12: t=t/np.linalg.norm(t)*0.12
        x+=t[0]; y+=t[1]
    return x,y,dyaw,resid,inl_ratio

def voxel_add(map_list,pts,cell=0.03,seen=None):
    if seen is None: seen=set()
    out=[]
    for p in pts:
        k=(int(p[0]/cell),int(p[1]/cell))
        if k not in seen: seen.add(k); out.append(p)
    return out,seen

def run(stage,submap_mode='recent',**kw):
    frames=build_frames(stage,**kw)
    x=y=dyaw=0; map_pts=[]; seen=set(); traj=[]; frame_world=[]; residuals=[]; inl=[]
    submap=[]  # list of (frame_idx, pts)
    for fi,fr in enumerate(frames):
        if len(fr['pts'])<40:
            traj.append((x,y,fr['yaw_code']+dyaw)); frame_world.append(np.zeros((0,3))); continue
        if stage in ('F','G'):
            sm=[p for j,p in submap if fi-j<=40]
            if submap_mode=='both' and len(map_pts)>500 and sm:
                target=np.vstack([np.array(map_pts)]+sm)
            else:
                target=np.vstack(sm) if sm and sum(len(p) for p in sm)>500 else (np.array(map_pts) if len(map_pts)>500 else None)
        else:
            target=np.array(map_pts) if len(map_pts)>500 else None
        if target is not None:
            x,y,dyaw,resid,ir=icp(fr,target,x,y,dyaw)
            if resid is not None and fi>5: residuals.extend(resid.tolist()); inl.append(ir)
        world=world_pts(fr,x,y,dyaw)
        frame_world.append(world)
        w=0.3 if (fr['tilt']>math.radians(55) or fr['dyn']>3.0) else 1.0
        if w>0.5:
            new,seen=voxel_add(map_pts,world[::2],seen=seen); map_pts.extend(new)
            submap.append((fi,world[::2]))
        traj.append((x,y,fr['yaw_code']+dyaw))
    return dict(map=np.array(map_pts),traj=traj,frames=frame_world,residuals=np.array(residuals),
                inl=float(np.mean(inl)) if inl else 0,stage=stage)

# ---------- walls (same RANSAC for A-F comparability) ----------
def walls2d(pts):
    if len(pts)<200: return []
    remain=pts[:,:2].copy(); rng=np.random.default_rng(0); out=[]
    for _ in range(10):
        if len(remain)<200: break
        best=None
        for _ in range(400):
            i,j=rng.integers(0,len(remain),2); a,b=remain[i],remain[j]
            if np.linalg.norm(b-a)<0.5: continue
            dd=(b-a)/np.linalg.norm(b-a); n=np.array([-dd[1],dd[0]])
            dist=np.abs((remain-a)@n); inl=dist<0.03
            if best is None or inl.sum()>best[0]: best=(int(inl.sum()),a,dd,inl)
        if not best or best[0]<120: break
        cnt,a,dd,inl=best; P=remain[inl]; c=P.mean(0)
        U,S,Vt=np.linalg.svd(P-c); dd=Vt[0]; n=np.array([-dd[1],dd[0]])
        dist=np.abs((P-c)@n); t=(P-c)@dd
        out.append(dict(length=round(float(t.max()-t.min()),2),
            angle=round(float(math.degrees(math.atan2(dd[1],dd[0]))%180),1),inliers=cnt,
            rms_cm=round(float(np.sqrt(np.mean(dist**2))*100),1),
            p90_cm=round(float(np.percentile(dist,90)*100),1),
            start=(c+dd*t.min()).round(2).tolist(),end=(c+dd*t.max()).round(2).tolist()))
        remain=remain[~inl]
    return out

def walls3d(res):
    """G: vertical plane RANSAC in 3D, strict merge only, soft Manhattan report."""
    pts=res['map']
    # frame support: count frames with points near plane (approx via frame_world)
    remain=np.arange(len(pts)); rng=np.random.default_rng(2); out=[]
    P=pts
    for _ in range(12):
        if len(remain)<150: break
        best=None
        for _ in range(600):
            idx=rng.choice(remain,3,replace=False); a,b,c=P[idx]
            n=np.cross(b-a,c-a); nn=np.linalg.norm(n)
            if nn<1e-6: continue
            n/=nn
            if abs(n[2])>0.25: continue  # vertical plane
            dist=np.abs((P[remain]-a)@n); inl=dist<0.035
            if best is None or inl.sum()>best[0]: best=(int(inl.sum()),a,n,inl)
        if not best or best[0]<80: break
        cnt,a,n,inl=best; sel=remain[inl]; Q=P[sel]
        cen=Q.mean(0); U,S,Vt=np.linalg.svd(Q-cen); n=Vt[2]
        if abs(n[2])>0.35: remain=np.setdiff1d(remain,sel); continue
        dd=np.array([-n[1],n[0],0.]); dd/=np.linalg.norm(dd)
        t=(Q-cen)@dd; dist=np.abs((Q-cen)@n)
        # independent frame support
        sup=0
        for fw in res['frames']:
            if len(fw)==0: continue
            if np.sum(np.abs((fw-cen)@n)<0.05)>=5: sup+=1
        out.append(dict(length=round(float(t.max()-t.min()),2),
            angle=round(float(math.degrees(math.atan2(dd[1],dd[0]))%180),1),inliers=cnt,
            rms_cm=round(float(np.sqrt(np.mean(dist**2))*100),1),
            p90_cm=round(float(np.percentile(dist,90)*100),1),
            z_range=[round(float(Q[:,2].min()),2),round(float(Q[:,2].max()),2)],
            frame_support=sup,
            start=(cen[:2]+dd[:2]*t.min()).round(2).tolist(),
            end=(cen[:2]+dd[:2]*t.max()).round(2).tolist()))
        remain=np.setdiff1d(remain,sel)
    return out

def metrics(res,walls=None):
    w=walls if walls is not None else walls2d(res['map'])
    traj=res['traj']; end=traj[-1]
    # top band support: points within 0.15m of max-y extent band
    top_y=np.percentile(res['map'][:,1],99) if len(res['map']) else 0
    return dict(stage=res['stage'],end=[round(end[0],2),round(end[1],2)],
        closure_m=round(float(math.hypot(end[0],end[1])),3),
        yaw_deg=round(math.degrees(end[2])%360,1),map_pts=int(len(res['map'])),
        icp_resid_med_cm=round(float(np.median(res['residuals'])*100),1) if len(res['residuals']) else None,
        icp_resid_p90_cm=round(float(np.percentile(res['residuals'],90)*100),1) if len(res['residuals']) else None,
        icp_inlier_ratio=round(res['inl'],3),walls=len(w),
        wall_rms_avg_cm=round(float(np.mean([x['rms_cm'] for x in w])),1) if w else None,
        wall_p90_avg_cm=round(float(np.mean([x['p90_cm'] for x in w])),1) if w else None,
        wall_total_len_m=round(float(sum(x['length'] for x in w)),2),
        bbox=[np.round(res['map'][:,:2].min(0),2).tolist(),np.round(res['map'][:,:2].max(0),2).tolist()],
        top_band_pts=int(np.sum(res['map'][:,1]>top_y-0.15)),
        wall_list=w)

def render(res,path,title,walls=None):
    pts=res['map']; img=Image.new('RGB',(1000,800),(5,10,20)); dr=ImageDraw.Draw(img)
    mn,mx=pts[:,:2].min(0),pts[:,:2].max(0); sc=min(940/max(mx[0]-mn[0],.1),720/max(mx[1]-mn[1],.1))
    P=lambda p:(30+(p[0]-mn[0])*sc,770-(p[1]-mn[1])*sc)
    for p in pts: dr.point(P(p),(60,255,140))
    dr.line([P(t) for t in res['traj']],fill=(255,200,60),width=2)
    for w in (walls or []): dr.line([P(w['start']),P(w['end'])],fill=(255,0,255),width=3)
    dr.text((10,10),title,fill=(220,230,255)); img.save(path)

if __name__=='__main__':
    print('static sel',len(STATIC_SEL),'t rel first A1 ms',int(MONO[STATIC_SEL[0]]-PM[0]),int(MONO[STATIC_SEL[-1]]-PM[0]))
    print('bias3 deg/s',np.round(BIAS3,3),'std',np.round(GYRO[STATIC_SEL].std(0),3),
          'acc mean',np.round(ACC[STATIC_SEL].mean(0),3),'old scalar bias',round(BIAS_OLD,3))
    print('scan period phone dt median',np.median(np.diff(PM)),'esp median',np.median(np.diff(ESP)))
    results={}
    for stage in ['A','B']:
        r=run(stage); m=metrics(r); results[stage]=m; print(json.dumps(m,ensure_ascii=False))
    # C alpha search
    for alpha in [0,0.005,0.02,0.05]:
        r=run('C',alpha=alpha); m=metrics(r); print('C alpha',alpha,json.dumps({k:v for k,v in m.items() if k!='wall_list'}))
