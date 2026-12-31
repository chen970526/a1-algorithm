import json,math,sys
import numpy as np
sys.path.insert(0,'/home/hatch/workspace/proactivity/a1-combined-20261228')
from fuse6 import run, walls as walls6, render

def angdiff(a,b):
 d=abs((a-b)%180); return min(d,180-d)

def raw_walls(pts):
 # more candidates than fuse6: reuse its RANSAC but via lower threshold by monkey? reimplement
 remain=pts[:,:2].copy(); rng=np.random.default_rng(1); out=[]
 for _ in range(16):
  if len(remain)<150: break
  best=None
  for _ in range(600):
   i,j=rng.integers(0,len(remain),2); a,b=remain[i],remain[j]
   if np.linalg.norm(b-a)<0.6: continue
   d=(b-a)/np.linalg.norm(b-a); n=np.array([-d[1],d[0]])
   dist=np.abs((remain-a)@n); inl=dist<0.035
   if best is None or inl.sum()>best[0]: best=(int(inl.sum()),a,d,inl)
  if not best or best[0]<80: break
  cnt,a,d,inl=best; P=remain[inl]
  c=P.mean(0); U,S,Vt=np.linalg.svd(P-c); d=Vt[0]
  if d[0]<0 or (abs(d[0])<1e-9 and d[1]<0): d=-d
  n=np.array([-d[1],d[0]]); t=(P-c)@d; dd=np.abs((P-c)@n)
  out.append(dict(start=c+d*t.min(),end=c+d*t.max(),center=c,dir=d,inliers=cnt,
    length=float(t.max()-t.min()),angle=float(math.degrees(math.atan2(d[1],d[0]))%180),
    rms_cm=float(np.sqrt(np.mean(dd**2))*100)))
  remain=remain[~inl]
 return out

def merge(ws,pts,dir_tol=2.0,normal_tol=0.05,gap_tol=0.35):
 # strict merge per task: direction<2deg, normal distance<5cm, plus along-gap check
 ws=[dict(w) for w in ws]; changed=True; merges=0
 while changed:
  changed=False
  for i in range(len(ws)):
   for j in range(i+1,len(ws)):
    a,b=ws[i],ws[j]
    if angdiff(a['angle'],b['angle'])>=dir_tol: continue
    d=a['dir']; n=np.array([-d[1],d[0]])
    if abs(float((b['center']-a['center'])@n))>=normal_tol: continue
    ta=sorted([float((a['start']-a['center'])@d),float((a['end']-a['center'])@d)]); tb=sorted([float((b['start']-b['center'])@d),float((b['end']-b['center'])@d)])
    # shift b interval into a frame
    shift=float((b['center']-a['center'])@d); tb=[t+shift for t in tb]
    gap=max(tb[0]-ta[1],ta[0]-tb[1])
    if gap>gap_tol: continue
    # weighted center/dir
    wa,wb=a['inliers'],b['inliers']; c=(a['center']*wa+b['center']*wb)/(wa+wb)
    dd=a['dir']*wa+(b['dir'] if np.dot(a['dir'],b['dir'])>0 else -b['dir'])*wb; dd/=np.linalg.norm(dd)
    if dd[0]<0: dd=-dd
    lo,hi=min(ta[0],tb[0]),max(ta[1],tb[1])
    nn=np.array([-dd[1],dd[0]]); off=float(c@nn)
    base=nn*off+dd*float(a['center']@dd)
    start=base+dd*lo; end=base+dd*hi
    ws[i]=dict(start=start,end=end,center=(start+end)/2,dir=dd,inliers=wa+wb,
      length=float(hi-lo),angle=float(math.degrees(math.atan2(dd[1],dd[0]))%180),rms_cm=0)
    del ws[j]; merges+=1; changed=True; break
   if changed: break
 return ws,merges

def manhattan(ws,pts):
 # dominant axis: weighted circular mean of angle*2 folded to 90deg (angle mod 90, x4)
 if not ws: return ws,None,0
 angs=np.array([w['angle'] for w in ws]); wts=np.array([w['inliers']*max(w['length'],0.1) for w in ws],float)
 z=np.sum(wts*np.exp(1j*np.radians(angs*4))); theta0=(math.degrees(np.angle(z))/4)%90
 snapped=0
 for w in ws:
  # nearest of theta0, theta0+90
  cand=[theta0,theta0+90]
  best=min(cand,key=lambda c:angdiff(w['angle'],c))
  dev=angdiff(w['angle'],best)
  if dev<=8:
   snapped+=1; d=np.array([math.cos(math.radians(best)),math.sin(math.radians(best))])
   n=np.array([-d[1],d[0]]); off=float(w['center']@n)
   ta=[float(w['start']@d),float(w['end']@d)]; lo,hi=min(ta),max(ta)
   w['dir']=d; w['angle']=best%180; w['start']=d*lo+n*off; w['end']=d*hi+n*off
   w['center']=(w['start']+w['end'])/2; w['length']=float(hi-lo); w['snapped_deg']=round(dev,2)
  else: w['snapped_deg']=None
 return ws,round(theta0,2),snapped

def finalize(ws,pts):
 out=[]
 P=pts[:,:2]
 for idx,w in enumerate(sorted(ws,key=lambda x:-x['length'])):
  d=w['dir']; n=np.array([-d[1],d[0]])
  dist=np.abs((P-w['center'])@n); t=(P-w['center'])@d
  sel=(dist<0.05)&(t>=-w['length']/2-0.05)&(t<=w['length']/2+0.05)
  dd=dist[sel]
  out.append(dict(id=idx+1,length=round(w['length'],2),angle=round(w['angle'],1),
    start=np.round(w['start'],2).tolist(),end=np.round(w['end'],2).tolist(),
    inliers=int(w['inliers']),support_pts=int(sel.sum()),
    rms_cm=round(float(np.sqrt(np.mean(dd**2))*100),1) if len(dd) else None,
    p90_cm=round(float(np.percentile(dd,90)*100),1) if len(dd) else None,
    snapped_deg=w.get('snapped_deg')))
 return out

if __name__=='__main__':
 r=run('5.json','new'); pts=r['map']
 w6=walls6(pts); ws=[]
 for x in w6:
  d=np.array(x['end'],float)-np.array(x['start'],float); d/=np.linalg.norm(d)
  ws.append(dict(start=np.array(x['start'],float),end=np.array(x['end'],float),
    center=(np.array(x['start'])+np.array(x['end']))/2,dir=d,inliers=x['inliers'],length=x['length'],angle=x['angle']))
 strict,merges_strict=merge([dict(w) for w in ws],pts)  # dir<2deg normal<5cm
 mh,theta0,snapped=manhattan([dict(w) for w in ws],pts)
 dropped=[round(w['angle'],1) for w in mh if w.get('snapped_deg') is None]
 mh=[w for w in mh if w.get('snapped_deg') is not None]
 m2,merges_relaxed=merge(mh,pts,dir_tol=2.0,normal_tol=0.25,gap_tol=0.5)
 # parallel duplicate suppression: same direction, normal<0.6m keep stronger
 m2=sorted(m2,key=lambda w:-w['inliers']); kept=[]; suppressed=[]
 for w in m2:
  dup=False
  for k in kept:
   if angdiff(w['angle'],k['angle'])<2:
    n=np.array([-k['dir'][1],k['dir'][0]])
    if abs(float((w['center']-k['center'])@n))<0.6: dup=True; suppressed.append(round(w['length'],2)); break
  if not dup: kept.append(w)
 print('parallel duplicate suppressed lengths',suppressed)
 final=finalize(kept,pts)
 print('mappts',len(pts),'end',round(r['traj'][-1][0],2),round(r['traj'][-1][1],2),'yaw',round(math.degrees(r['traj'][-1][2])%360))
 print('fuse6 walls',len(w6),[(x['length'],x['angle']) for x in w6])
 print('strict merge dir<2 normal<5cm merges',merges_strict,'->',len(strict),'(duplicates offset 8-20cm, strict fails)')
 print('manhattan theta0',theta0,'snapped',snapped,'/',len(ws),'dropped non-manhattan angles',dropped)
 print('relaxed duplicate merge dir<2 normal<25cm merges',merges_relaxed,'-> final',len(final))
 for w in final: print(w)
 rms=[w['rms_cm'] for w in final if w['rms_cm']]
 print('final RMS avg cm',round(np.mean(rms),1),'total wall length',round(sum(w['length'] for w in final),2))
 render(r,'/home/hatch/workspace/your_files/a1-fuse7-5.png','5.json fuse7')
 json.dump(dict(frames=r['frames'],traj=[[round(a,2),round(b,2),round(math.degrees(c)%360)] for a,b,c in r['traj']],
   walls=final,theta0=theta0),open('/tmp/fuse7.json','w'))
 print('saved /tmp/fuse7.json')
