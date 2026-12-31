import fuse_v5r1 as F, math, json
import numpy as np
from scipy.spatial import cKDTree

FRAMES=F.build_frames('E',T=163,offset=-40)

def icp2(fr,target,x,y,dyaw,gain=1.0,lim=0.04):
    tree=cKDTree(target[:,:2]); resid=None; ir=0; dth_tot=0
    for it in range(12):
        sub={**fr,'pts':fr['pts'][::2],'yaws':fr['yaws'][::2]}
        cur=F.world_pts(sub,x,y,dyaw)[:,:2]
        dist,idx=tree.query(cur); thr=0.25 if it<6 else 0.12; mask=dist<thr
        resid=dist; ir=float(mask.mean())
        if mask.sum()<40: break
        A,B=cur[mask],target[idx[mask],:2]; ca,cb=A.mean(0),B.mean(0)
        H=(A-ca).T@(B-cb); U,S,Vt=np.linalg.svd(H); R=Vt.T@U.T
        if np.linalg.det(R)<0: Vt[-1]*=-1; R=Vt.T@U.T
        dth=max(-lim,min(lim,math.atan2(R[1,0],R[0,0])))*gain
        dyaw-=dth; dth_tot-=dth
        t=cb-(R@ca)
        if np.linalg.norm(t)>0.12: t=t/np.linalg.norm(t)*0.12
        x+=t[0]; y+=t[1]
    # confidence: inlier ratio, residual p90, point count, tilt/dyn penalty
    p90=float(np.percentile(resid,90)) if resid is not None and len(resid) else 9
    conf=float(ir*math.exp(-p90/0.08)/(1+max(0,math.degrees(fr['tilt'])-30)/60)/(1+fr['dyn']/3))
    return x,y,dyaw,resid,ir,conf,math.degrees(dth_tot)

def run(gain=1.0,lim=0.04,conf_gate=0.0,yaw_smooth=0.0):
    x=y=dyaw=0; map_pts=[]; seen=set(); traj=[]; fw=[]; diag=[]; residuals=[]
    prev_dyaw=0
    for fi,fr in enumerate(FRAMES):
        dyaw_before=dyaw; conf=None; ir=None; dth=0
        if len(map_pts)>500:
            nx,ny,ndyaw,resid,ir,conf,dth=icp2(fr,np.array(map_pts),x,y,dyaw,gain,lim)
            if conf_gate and conf<conf_gate:
                # keep translation, reject yaw change
                ndyaw=dyaw
            if yaw_smooth:
                ndyaw=dyaw+(ndyaw-dyaw)*(1-yaw_smooth)
            x,y,dyaw=nx,ny,ndyaw
            if resid is not None and fi>5: residuals.extend(resid.tolist())
        world=F.world_pts(fr,x,y,dyaw); fw.append(world)
        if not (fr['tilt']>math.radians(55) or fr['dyn']>3.0):
            new,seen=F.voxel_add(map_pts,world[::2],seen=seen); map_pts.extend(new)
        traj.append((x,y,fr['yaw_code']+dyaw))
        diag.append(dict(frame=fi,t_ms=int(F.PM[fi]-F.PM[0]),
            imu_yaw_deg=round(math.degrees(fr['yaw_code']-FRAMES[0]['yaw_code']),2),
            fused_yaw_deg=round(math.degrees(fr['yaw_code']+dyaw-FRAMES[0]['yaw_code']),2),
            icp_dyaw_deg=round(math.degrees(dyaw),2),icp_step_deg=round(dth,3),
            conf=round(conf,3) if conf is not None else None,
            inlier=round(ir,3) if ir is not None else None,
            tilt_deg=round(math.degrees(fr['tilt']),1),dyn=round(float(fr['dyn']),2),
            x=round(x,3),y=round(y,3)))
    res=dict(map=np.array(map_pts),traj=traj,frames=fw,residuals=np.array(residuals),
             inl=float(np.mean([d['inlier'] for d in diag if d['inlier']])),stage='V5-R2')
    return res,diag

def summ(res,diag):
    m=F.metrics(res); m.pop('wall_list')
    m['yaw_rel_deg']=round(diag[-1]['fused_yaw_deg'],2)
    m['imu_yaw_rel_deg']=round(diag[-1]['imu_yaw_deg'],2)
    m['yaw_closure_err_deg']=round(abs((diag[-1]['fused_yaw_deg']+180)%360-180),2)
    return m

if __name__=='__main__':
    for name,kw in [('base',{}),('gain1.5',dict(gain=1.5)),('lim0.08',dict(lim=0.08)),
                    ('gate0.3',dict(conf_gate=0.3)),('gate0.5',dict(conf_gate=0.5)),
                    ('smooth0.5',dict(yaw_smooth=0.5)),('gain0.5',dict(gain=0.5))]:
        r,d=run(**kw); print(name,json.dumps(summ(r,d)))

def wall_objects(res):
    walls=F.walls2d(res['map']); out=[]
    for i,w in enumerate(walls):
        a=np.array(w['start']); b=np.array(w['end']); d=(b-a)/np.linalg.norm(b-a); n=np.array([-d[1],d[0]])
        frames=[]; cnt=0
        for fi,fw in enumerate(res['frames']):
            if len(fw)==0: continue
            dist=np.abs((fw[:,:2]-a)@n); t=(fw[:,:2]-a)@d
            c=int(np.sum((dist<0.05)&(t>-0.1)&(t<w['length']+0.1)))
            if c>=5: frames.append(fi); cnt+=c
        out.append({**w,'id':f'W{i+1}','normal_offset_m':round(float(a@n),3),
            'frame_support':len(frames),'source_frames':frames,'support_pts':cnt,
            'confidence':round(min(1,len(frames)/60)*max(0,1-w['rms_cm']/5),3)})
    return out

def top_trace(res):
    # top region y>2.9 (above side walls end ~2.8), x in [-1,2]
    raw=desk=trans=proj=acc=0; src=set(); ys=[]; xs=[]
    for fi,fr in enumerate(FRAMES):
        fw=res['frames'][fi]
        m=(fw[:,1]>2.9)&(fw[:,0]>-1.1)&(fw[:,0]<2.1)
        if m.sum(): src.add(fi); ys.extend(fw[m,1].tolist()); xs.extend(fw[m,0].tolist())
        proj+=int(m.sum())
        if not (fr['tilt']>math.radians(55) or fr['dyn']>3.0): acc+=int(m[::2].sum())
    ranges=[f['frame']['data']['ranges'] for f in F.A1]
    raw=sum(1 for r in ranges for v in r if v and 0.12<v<12)
    mp=res['map']; top=mp[(mp[:,1]>2.9)]
    # horizontal line support scan: best y band 6cm
    best=(0,None)
    for y0 in np.arange(2.9,3.45,0.02):
        c=int(np.sum(np.abs(mp[:,1]-y0)<0.03))
        if c>best[0]: best=(c,round(float(y0),2))
    return dict(region='y>2.9',raw_valid_total=raw,projected_top_pts=proj,accepted_top_pts=acc,
        map_top_pts=int(len(top)),source_frames=sorted(src),n_source_frames=len(src),
        x_range=[round(min(xs),2),round(max(xs),2)] if xs else None,
        y_range=[round(min(ys),2),round(max(ys),2)] if ys else None,
        y_std_cm=round(float(np.std(ys)*100),1) if ys else None,
        best_horizontal_band_6cm=dict(pts=best[0],y=best[1]),
        verdict='F墙段提取失败/观测弥散:有观测但y散布大,无水平线支持' if best[0]<80 else '有水平支持')

def calib():
    def window(sel,label):
        g=F.GYRO[sel]; a=F.ACC[sel]
        return dict(label=label,n=int(len(sel)),t_rel_first_a1_ms=[int(F.MONO[sel[0]]-F.PM[0]),int(F.MONO[sel[-1]]-F.PM[0])],
            bias_median=np.round(np.median(g,axis=0),3).tolist(),bias_mean=np.round(g.mean(0),3).tolist(),
            gyro_std=np.round(g.std(0),3).tolist(),acc_mean=np.round(a.mean(0),3).tolist(),
            acc_norm_mean=round(float(np.linalg.norm(a,axis=1).mean()),3),
            quality='good' if len(sel)>50 and g.std(0).max()<2 else 'poor')
    start=window(F.STATIC_SEL,'start')
    gn=np.linalg.norm(F.GYRO,axis=1); an=np.linalg.norm(F.ACC,axis=1)
    ok=np.where((gn<6)&(an>9.3)&(an<10.2)&(F.MONO>F.PM[-1]-3000))[0]
    end=window(ok,'end') if len(ok) else None
    return dict(start=start,end=end,
        bias_delta=np.round(np.array(end['bias_median'])-np.array(start['bias_median']),3).tolist() if end else None)
