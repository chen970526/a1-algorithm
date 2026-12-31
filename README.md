# A1 算法

终态 2D 户型/墙体建图，3D 只作诊断。`offline/` 离线 Python 融合（fuse_v6 为当前版，fuse6/7、fuse_v5r1/r2/r3 为演进版），`realtime/` 实时 JS（v7-live 当前版），`local_api.py` 本地建图服务。

## 本地算法服务（前端 /fuse 代理到这里）
```powershell
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
uvicorn local_api:app --host 127.0.0.1 --port 8000
```
POST /fuse，body `{"imu":[...],"a1":[...]}`，返回 fuse_v6 建图结果（walls/traj/occ_points/frame_pts/metrics）。

## 离线跑一份数据
```powershell
python offline/fuse_v6.py --input imu-xxx.json.gz --out ./out_v6
```

## 数据格式
- imu: `[{mono, gyro:[deg/s x3], acc:[m/s2 x3]}]` 约 66Hz，手机时钟
- a1: `[{phone_mono, phone_wall, frame:{type:"a1", esp_ms, data:{ranges:[360]}}}]`

## 实时回放
`node realtime/replay.js realtime/v7-live.js <数据.json>`（见文件头注释）。

提交规范见 docs/commit-convention.md。
