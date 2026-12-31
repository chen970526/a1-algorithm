import json,math,bisect
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree

def load(n):
 d=json.load(open(f'/home/hatch/workspace/user/files/{n}')); return d['imu'],d['a1']

def series(imu):
 # bias: calmest 70-window in first 300, omega_v bias clipped
 best=None
 for i in range(0,max(1,min(300,len(imu)-70)),5):
  w=imu[i:i+70]
  vals=[]
  for r in w:
   a=np.array(r['acc']); vals.append(-np.dot(r['gyro'],a)/max(np.linalg.norm(a),1e-6))
  m=np.mean(np.abs(vals))
  if best is None or m<best[0]: best=(m,float(np.mean(vals)))
 bias=max(-0.6,min(0.6,best[1])) if best else 0
 yaw=0; out=[]
 for i,r in enumerate(imu):
  if i:
   dt=(r['mono']-imu[i-1]['mono'])/1000
   if 0<dt<0.1:
    a=np.array(r['acc'],float); om=-np.dot(r['gyro'],a)/max(np.linalg.norm(a),1e-6)
    yaw+=math.radians(om-bias)*dt
  a=np.array(r['acc'],float); up=-a/max(np.linalg.norm(a),1e-6)
  tilt=math.acos(max(-1,min(1,up[2])))
  out.append(dict(mono=r['mono'],yaw=yaw,up=up,tilt=tilt,acc=a,gyro=r['gyro']))
 return out,bias

def at(s,monos,mono):
 i=bisect.bisect_left(monos,mono)
 if i<=0: return s[0]
 if i>=len(s): return s[-1]
 a,b=s[i-1],s[i]; t=(mono-a['mono'])/max(1,b['mono']-a['mono'])
 up=a['up']*(1-t)+b['up']*t; up/=np.linalg.norm(up)
 return dict(mono=mono,yaw=a['yaw']+(b['yaw']-a['yaw'])*t,up=up,tilt=a['tilt']+(b['tilt']-a['tilt'])*t,acc=a['acc'],gyro=a['gyro'])

def frame_pts(f,s,monos,deskew=True,proj3d=True):
 ranges=f['frame']['data']['ranges']; mono=f['phone_mono']; T=180
 pts=[]
 for k,v in enumerate(ranges):
  if not v or not (0.12<v<12): continue
  ti=mono-T+k/360*T if deskew else mono
  p=at(s,monos,ti) if s else dict(yaw=0,up=np.array([0,0,1.]),tilt=0)
  a=k*math.pi/180; local=np.array([math.sin(a)*v,math.cos(a)*v,0.])
  if proj3d:
   up=p['up']; z=float(np.dot(local,up)); h=local-z*up
   # heading basis: phone y projected horizontal
   fwd=np.array([0,1,0.])-up[1]*up; n=np.linalg.norm(fwd)
   fwd=fwd/n if n>1e-6 else np.array([0,1,0.]); right=np.cross(fwd,up)
   lx,ly=float(np.dot(h,right)),float(np.dot(h,fwd))
  else:
   lx,ly,z=local[0],local[1],0
  pts.append((lx,ly,z,p['yaw']))
 return pts  # local + per-point yaw

def transform(pts,x,y,dyaw=0):
 # pts list (lx,ly,z,yaw)
 out=[]
 for lx,ly,z,yaw in pts:
  yy=yaw+dyaw; c,sn=math.cos(yy),math.sin(yy)
  out.append((x+lx*c+ly*sn, y-lx*sn+ly*c, z))
 return np.array(out)

def icp(pts,map_pts,x,y,dyaw):
 src=transform(pts[::2],x,y,dyaw)[:,:2]; tree=cKDTree(map_pts[:,:2])
 for it in range(12):
  cur=transform(pts[::2],x,y,dyaw)[:,:2]; dist,idx=tree.query(cur)
  thr=0.25 if it<6 else 0.12; mask=dist<thr
  if mask.sum()<40: break
  A,B=cur[mask],map_pts[idx[mask],:2]; ca,cb=A.mean(0),B.mean(0)
  H=(A-ca).T@(B-cb); U,S,Vt=np.linalg.svd(H); R=Vt.T@U.T
  if np.linalg.det(R)<0: Vt[-1]*=-1; R=Vt.T@U.T
  dth=max(-0.04,min(0.04,math.atan2(R[1,0],R[0,0]))); dyaw-=dth
  t=cb-(R@ca)
  if np.linalg.norm(t)>0.12: t=t/np.linalg.norm(t)*0.12
  x+=t[0]; y+=t[1]
 return x,y,dyaw

def voxel(pts,cell=0.03):
 seen={}; out=[]
 for p in pts:
  k=(int(p[0]/cell),int(p[1]/cell))
  if k not in seen: seen[k]=1; out.append(p)
 return out

def run(name,mode):
 imu,a1=load(name)
 s,bias=series(imu) if imu else ([],0); monos=[r['mono'] for r in s]
 # for no-imu: yaw estimated by ICP only, carry dyaw as heading
 x=y=dyaw=0; map_pts=[]; traj=[]; frames=[]; used=skip=0
 for f in a1:
  if s:
   p=at(s,monos,f['phone_mono']); base_yaw=p['yaw']; tilt=p['tilt']
   dyn=abs(np.linalg.norm(p['acc'])-9.8)
  else:
   base_yaw=dyaw; tilt=0; dyn=0
  pts=frame_pts(f,s,monos,deskew=(mode=='new'),proj3d=(mode=='new'))
  if not s: pts=[(lx,ly,z,dyaw) for lx,ly,z,_ in pts]
  if len(pts)<40: skip+=1; traj.append((x,y,base_yaw+dyaw)); frames.append([]); continue
  w=1.0
  if mode=='new' and (tilt>math.radians(55) or dyn>3.0): w=0.3
  if len(map_pts)>500:
   x,y,dyaw=icp(pts,np.array(map_pts),x,y,dyaw if s else 0) if s else icp(pts,np.array(map_pts),x,y,0)
   if not s: pass
  world=transform(pts,x,y,dyaw if s else 0)
  frames.append([[round(float(a),2),round(float(b),2),round(float(c+1.7),2)] for a,b,c in world[::2]])
  if w>0.5 or mode!='new':
   map_pts=voxel(map_pts+world[::2].tolist())
  used+=1; traj.append((x,y,base_yaw+(dyaw if s else 0)))
 return dict(map=np.array(map_pts),traj=traj,frames=frames,bias=bias,used=used,skip=skip,imu=len(imu),a1=len(a1))

def walls(pts):
 if len(pts)<200: return []
 remain=pts[:,:2]; rng=np.random.default_rng(0); out=[]
 for _ in range(10):
  if len(remain)<200: break
  best=None
  for _ in range(400):
   i,j=rng.integers(0,len(remain),2); a,b=remain[i],remain[j]
   if np.linalg.norm(b-a)<0.5: continue
   d=(b-a)/np.linalg.norm(b-a); n=np.array([-d[1],d[0]])
   dist=np.abs((remain-a)@n); inl=dist<0.03
   if best is None or inl.sum()>best[0]: best=(int(inl.sum()),a,d,inl,dist)
  if not best or best[0]<120: break
  cnt,a,d,inl,dist=best; P=remain[inl]; t=(P-a)@d
  # refit PCA
  c=P.mean(0); U,S,Vt=np.linalg.svd(P-c); d=Vt[0]; n=np.array([-d[1],d[0]])
  dd=np.abs((P-c)@n); t=(P-c)@d
  out.append(dict(length=round(float(t.max()-t.min()),2),angle=round(float(math.degrees(math.atan2(d[1],d[0]))%180),1),
    inliers=cnt,rms_cm=round(float(np.sqrt(np.mean(dd**2))*100),1),p90_cm=round(float(np.percentile(dd,90)*100),1),
    start=(c+d*t.min()).round(2).tolist(),end=(c+d*t.max()).round(2).tolist()))
  remain=remain[~inl]
 return out

def render(res,path,title):
 pts=res['map']; traj=res['traj']
 img=Image.new('RGB',(1000,800),(5,10,20)); dr=ImageDraw.Draw(img)
 if len(pts):
  mn,mx=pts[:,:2].min(0),pts[:,:2].max(0); sc=min(940/max(mx[0]-mn[0],.1),720/max(mx[1]-mn[1],.1))
  P=lambda p:(30+(p[0]-mn[0])*sc,770-(p[1]-mn[1])*sc)
  for p in pts: dr.point(P(p),(60,255,140))
  dr.line([P(t) for t in traj],fill=(255,200,60),width=2)
 dr.text((10,10),title,fill=(220,230,255)); img.save(path)

if __name__=='__main__':
 out={}
 for name in ['4.json','5.json']:
  for mode in ['base','new']:
   r=run(name,mode); w=walls(r['map'])
   rms=np.mean([x['rms_cm'] for x in w]) if w else None
   print(name,mode,'imu',r['imu'],'a1',r['a1'],'used',r['used'],'skip',r['skip'],'bias',round(r['bias'],3),
     'end',round(r['traj'][-1][0],2),round(r['traj'][-1][1],2),'yaw',round(math.degrees(r['traj'][-1][2])%360),
     'mappts',len(r['map']),'walls',len(w),'wallRMSavg_cm',round(rms,1) if rms else None)
   print(' walls',w)
   render(r,f"/home/hatch/workspace/your_files/a1-fuse6-{name[0]}-{mode}.png",f"{name} {mode}")
   if mode=='new': out[name]=dict(frames=r['frames'],traj=[[round(a,2),round(b,2),round(math.degrees(c)%360)] for a,b,c in r['traj']],walls=w)
 json.dump(out,open('/tmp/fuse6.json','w'))
 print('saved /tmp/fuse6.json')
