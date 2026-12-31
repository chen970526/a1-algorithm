import fuse_v5r1 as F, math, json
import numpy as np
from scipy.spatial import cKDTree

START_BIAS=F.BIAS3.copy()
gn=np.linalg.norm(F.GYRO,axis=1); an=np.linalg.norm(F.ACC,axis=1)
ok=np.where((gn<6)&(an>9.3)&(an<10.2)&(F.MONO>F.PM[-1]-3000))[0]
END_BIAS=np.median(F.GYRO[ok],axis=0)
# strict start: gyro norm<3
ok2=np.where((gn<3)&(an>9.4)&(an<10.1)&(np.abs(F.MONO-F.PM[0])<2500))[0]
STRICT_BIAS=np.median(F.GYRO[ok2],axis=0) if len(ok2)>20 else START_BIAS

def icp2(fr,target,x,y,dyaw):
    tree=cKDTree(target[:,:2]); resid=None; ir=0
    for it in range(12):
        sub={**fr,'pts':fr['pts'][::2],'yaws':fr['yaws'][::2]}
        cur=F.world_pts(sub,x,y,dyaw)[:,:2]
        dist,idx=tree.query(cur); thr=0.25 if it<6 else 0.12; mask=dist<thr
        resid=dist; ir=float(mask.mean())
        if mask.sum()<40: break
        A,B=cur[mask],target[idx[mask],:2]; ca,cb=A.mean(0),B.mean(0)
        H=(A-ca).T@(B-cb); U,S,Vt=np.linalg.svd(H); R=Vt.T@U.T
        if np.linalg.det(R)<0: Vt[-1]*=-1; R=Vt.T@U.T
        dth=max(-0.04,min(0.04,math.atan2(R[1,0],R[0,0]))); dyaw-=dth
        t=cb-(R@ca)
        if np.linalg.norm(t)>0.12: t=t/np.linalg.norm(t)*0.12
        x+=t[0]; y+=t[1]
    p90=float(np.percentile(resid,90)) if resid is not None and len(resid) else 9
    conf=float(ir*math.exp(-p90/0.08)/(1+max(0,math.degrees(fr['tilt'])-30)/60)/(1+fr['dyn']/3))
    return x,y,dyaw,resid,ir,conf

def run(frames,gate=0.3):
    x=y=dyaw=0; map_pts=[]; seen=set(); traj=[]; fw=[]; residuals=[]; inl=[]
    for fi,fr in enumerate(frames):
        if len(map_pts)>500:
            nx,ny,nd,resid,ir,conf=icp2(fr,np.array(map_pts),x,y,dyaw)
            if conf<gate: nd=dyaw
            x,y,dyaw=nx,ny,nd; inl.append(ir)
            if resid is not None and fi>5: residuals.extend(resid.tolist())
        world=F.world_pts(fr,x,y,dyaw); fw.append(world)
        if not (fr['tilt']>math.radians(55) or fr['dyn']>3.0):
            new,seen=F.voxel_add(map_pts,world[::2],seen=seen); map_pts.extend(new)
        traj.append((x,y,fr['yaw_code']+dyaw))
    return dict(map=np.array(map_pts),traj=traj,frames=fw,residuals=np.array(residuals),
                inl=float(np.mean(inl)),stage='V5-R3',yaw0=frames[0]['yaw_code'])

def walls_v2(res):
    """RANSAC 4cm, accept by length/coverage/frame-support not raw count; then associate."""
    pts=res['map'][:,:2]; remain=np.arange(len(pts)); rng=np.random.default_rng(1); cand=[]
    for _ in range(14):
        if len(remain)<80: break
        best=None
        for _ in range(800):
            i,j=rng.choice(remain,2,replace=False); a,b=pts[i],pts[j]
            if np.linalg.norm(b-a)<0.8: continue
            dd=(b-a)/np.linalg.norm(b-a); n=np.array([-dd[1],dd[0]])
            dist=np.abs((pts[remain]-a)@n); inl=dist<0.04
            if best is None or inl.sum()>best[0]: best=(int(inl.sum()),a,dd,remain[inl])
        if not best or best[0]<50: break
        cnt,a,dd,sel=best; P=pts[sel]; c=P.mean(0)
        U,S,Vt=np.linalg.svd(P-c); dd=Vt[0]; n=np.array([-dd[1],dd[0]])
        dist=np.abs((P-c)@n); t=(P-c)@dd
        length=float(t.max()-t.min())
        bins=len(set(((t-t.min())/0.2).astype(int)))
        coverage=bins/max(1,int(length/0.2))
        # frame support
        frames=[]
        for fi,fw in enumerate(res['frames']):
            if len(fw)==0: continue
            d=np.abs((fw[:,:2]-c)@n); tt=(fw[:,:2]-c)@dd
            if np.sum((d<0.05)&(tt>t.min()-0.1)&(tt<t.max()+0.1))>=5: frames.append(fi)
        cand.append(dict(length=round(length,2),angle=round(float(math.degrees(math.atan2(dd[1],dd[0]))%180),1),
            inliers=cnt,rms_cm=round(float(np.sqrt(np.mean(dist**2))*100),1),
            p90_cm=round(float(np.percentile(dist,90)*100),1),
            start=(c+dd*t.min()).round(2).tolist(),end=(c+dd*t.max()).round(2).tolist(),
            coverage=round(float(coverage),2),frame_support=len(frames),source_frames=frames,
            _c=c,_dd=dd,_n=n,_sel=sel))
        remain=np.setdiff1d(remain,sel)
    # accept: length>=1.2, coverage>=0.35, support>=12
    acc=[w for w in cand if w['length']>=1.2 and w['coverage']>=0.35 and w['frame_support']>=12]
    # associate duplicates: angle diff<8deg and normal offset diff<0.40 -> one object, refit all pts near
    groups=[]
    for w in acc:
        placed=False
        for g in groups:
            r=g[0]; da=abs((w['angle']-r['angle']+90)%180-90)
            off=abs(float((w['_c']-r['_c'])@r['_n']))
            if da<8 and off<0.40: g.append(w); placed=True; break
        if not placed: groups.append([w])
    out=[]
    for gi,g in enumerate(groups):
        sel=np.concatenate([w['_sel'] for w in g]); P=pts[sel]; c=P.mean(0)
        U,S,Vt=np.linalg.svd(P-c); dd=Vt[0]; n=np.array([-dd[1],dd[0]])
        # refit iteratively with 6cm band around group line to include diffuse obs
        for _ in range(2):
            dist=np.abs((pts-c)@n); t=(pts-c)@dd
            m=(dist<0.06)&(t>np.percentile(t[dist<0.06],1)-0.1)&(t<np.percentile(t[dist<0.06],99)+0.1) if np.sum(dist<0.06)>50 else dist<0.06
            P=pts[m]; c=P.mean(0); U,S,Vt=np.linalg.svd(P-c); dd=Vt[0]; n=np.array([-dd[1],dd[0]])
        dist=np.abs((P-c)@n); t=(P-c)@dd
        frames=sorted(set().union(*[set(w['source_frames']) for w in g]))
        out.append(dict(id=f'W{gi+1}',length=round(float(np.percentile(t,99)-np.percentile(t,1)),2),
            angle=round(float(math.degrees(math.atan2(dd[1],dd[0]))%180),1),inliers=int(len(P)),
            rms_cm=round(float(np.sqrt(np.mean(dist**2))*100),1),
            p90_cm=round(float(np.percentile(dist,90)*100),1),
            start=(c+dd*np.percentile(t,1)).round(2).tolist(),end=(c+dd*np.percentile(t,99)).round(2).tolist(),
            normal_offset_m=round(float(c@n),3),frame_support=len(frames),source_frames=frames,
            support_pts=int(len(P)),observations=len(g),
            confidence=round(min(1,len(frames)/60)*max(0,1-float(np.sqrt(np.mean(dist**2))*100)/5),3)))
    out.sort(key=lambda w:-w['length'])
    for i,w in enumerate(out): w['id']=f'W{i+1}'
    return out,cand

def summ(res,walls):
    m=F.metrics(res,walls=walls); m.pop('wall_list')
    m['yaw_closure_err_deg']=round(abs((math.degrees(res['traj'][-1][2]-res['yaw0'])+180)%360-180),2)
    return m

if __name__=='__main__':
    print('bias start',START_BIAS.round(3),'end',END_BIAS.round(3),'strict',STRICT_BIAS.round(3),len(ok2))
    for name,bias in [('start',START_BIAS),('end',END_BIAS),('mid',(START_BIAS+END_BIAS)/2),('strict',STRICT_BIAS),('zero',np.zeros(3))]:
        F.BIAS3=bias
        frames=F.build_frames('E',T=163,offset=-40)
        res=run(frames); walls,cand=walls_v2(res)
        print(name,json.dumps(summ(res,walls)))
        print(' walls',[(w['id'],w['length'],w['angle'],w['rms_cm'],w['frame_support'],w['observations'],w['start'],w['end']) for w in walls])
        print(' cand',[(w['length'],w['angle'],w['inliers'],w['coverage'],w['frame_support']) for w in cand])

def walls_hist(res):
    pts=res['map'][:,:2]; out=[]
    for axis in [1,0]:  # y=horizontal walls, x=vertical
        vals=pts[:,axis]; bins=np.arange(vals.min(),vals.max()+0.03,0.03)
        hist,_=np.histogram(vals,bins=bins)
        smooth=np.convolve(hist,[1,2,3,2,1],mode='same')
        peaks=[]
        for i in range(2,len(smooth)-2):
            if smooth[i]>=smooth[i-1] and smooth[i]>=smooth[i+1] and smooth[i]>60:
                peaks.append((smooth[i],(bins[i]+bins[i+1])/2))
        peaks.sort(reverse=True); chosen=[]
        for s,c in peaks:
            if all(abs(c-o)>0.25 for o in chosen): chosen.append(c)
            if len(chosen)>=4: break
        for c in chosen:
            m=np.abs(vals-c)<0.04; P=pts[m]; other=P[:,1-axis]
            lo,hi=np.percentile(other,2),np.percentile(other,98)
            length=float(hi-lo)
            cov=len(set(((other-lo)/0.2).astype(int)))/max(1,int(length/0.2))
            frames=[]
            for fi,fw in enumerate(res['frames']):
                if len(fw) and np.sum(np.abs(fw[:,axis]-c)<0.05)>=5: frames.append(fi)
            if length<1.2 or cov<0.35 or len(frames)<12: continue
            start=[0,0]; end=[0,0]
            start[axis]=round(float(c),2); end[axis]=round(float(c),2)
            start[1-axis]=round(float(lo),2); end[1-axis]=round(float(hi),2)
            out.append(dict(length=round(length,2),angle=0.0 if axis==1 else 90.0,
                inliers=int(m.sum()),rms_cm=round(float(np.sqrt(np.mean((vals[m]-c)**2))*100),1),
                p90_cm=round(float(np.percentile(np.abs(vals[m]-c),90)*100),1),
                start=start,end=end,normal_offset_m=round(float(c),3),
                frame_support=len(frames),source_frames=frames,support_pts=int(m.sum()),
                coverage=round(float(cov),2),observations=1,
                confidence=round(min(1,len(frames)/60)*max(0,1-float(np.sqrt(np.mean((vals[m]-c)**2))*100)/5),3)))
    out.sort(key=lambda w:-w['length'])
    for i,w in enumerate(out): w['id']=f'W{i+1}'
    return out
