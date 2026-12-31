# a1-algorithm
A1 建图算法：终态 2D 户型/墙体，3D 仅诊断。
- offline/：fuse_v6.py（SO(3)+高度带+LogOdds 墙）、fuse_v5r1/r2/r3.py、fuse6/fuse7.py
- realtime/：v7-live.js（V7 lost 冻结+全局重定位+防串图，v7:false 切回 V6）、v6-live.js、replay.js
- docs/：算法文档与版本记录
数据格式：{imu:[{mono,gyro[deg/s],acc[m/s2]}], a1:[{phone_mono,frame:{data:{ranges[360]}}}]}，约 6Hz 帧/66Hz IMU。回放：node 用 createV6Live/createV7Live feedImu/feedFrame 逐批喂入；离线 python3 fuse_v6.py 按脚本内入口。示例大 json 不入库，数据在 Personal Cloud Hub 线上 a1-imu 列表。
版本：V5 修复沿用 V5 号；V6 SO(3) 版；V7 防串图（2026-12-30 上线）。
