#!/usr/bin/env python3
"""A1 本地建图服务：POST /fuse {imu:[...], a1:[...]} -> fuse_v6 建图结果 JSON。
启动: uvicorn local_api:app --host 127.0.0.1 --port 8000
前端 vite 代理 /fuse -> http://127.0.0.1:8000；登录/查询走线上 Worker，不经此服务。
"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "offline"))
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fuse_v6 import run_v6

app = FastAPI(title="A1 local fusion")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/fuse")
def fuse(payload: dict):
    if "imu" not in payload or "a1" not in payload:
        raise HTTPException(400, "需要 {imu:[...], a1:[...]}")
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "input.json")
        with open(inp, "w", encoding="utf-8") as f:
            json.dump({"imu": payload["imu"], "a1": payload["a1"]}, f)
        run_v6(input_path=inp, out_dir=td)
        with open(os.path.join(td, "result_v6.json"), encoding="utf-8") as f:
            return json.load(f)
