
// A1 V6/V7/V8 realtime engine:
// - cfg.v7=false reproduces V6 exactly.
// - createV7Live() (cfg.v7=true, cfg.v8=false) reproduces original V7 baseline 100% identically.
// - createV8Live() (cfg.v7=true, cfg.v8=true) enables V8 optimizations:
//   1) SO(3) Rx(180) IMU body-frame normalization when acc[2]<0 + calibrated Deskew timing
//   2) Near-body/hand occlusion range filter (bodyMinRange)
//   3) IMU dropout & ESP gap-aware recovery with distance-regularized scoring
//   4) IRLS Cauchy-weighted ICP + constant-velocity prediction + IMU yaw soft prior
//   5) Continuous kinematic-quality outlier gate (replaces clamp-and-pollute)
//   6) LogOdds-weighted peak-ridge wall extraction + collinear merge + parallel ghost suppression
// - cfg.arch=true (default in createV8Live; arch:false reproduces V8 above exactly) adds
//   architecture fixes for whole-house runs: dynamic expandable map (no 18x18m clip),
//   submap/PoseGraph loop closure, point-to-line corridor refinement with degeneracy
//   prior, local-Manhattan wall extraction, coverage/closure (gaps + closed rooms).
(function (root) {
  'use strict';
  var DEF = {
    res: 0.03, ox: -9, oy: -9, W: 600, H: 600,
    alpha: 0.015, deskewReverse: true, deskewOffsetMs: 60, scanPeriodMs: 163,
    zFlat: 0.35, zTilt: 0.22, tiltSkipDeg: 50, minRange: 0.15, maxRange: 8,
    occThr: 1.8, mapThr: 1.2, sensorZ: 1.7, wallEveryMs: 2000,
    v7: true, lostInl: 0.40, suspectInl: 0.45, jumpGate: 0.55, dyawGate: 0.60,
    relocAcceptInl: 0.70, relocMargin: 0.20, relocTransRad: 1.6, relocTransStep: 0.4,
    pinchValidMin: 40, maxStep: 0.30, maxDyawStep: 0.30, stallEspMs: 900, gyroFastDeg: 260, dropStaleMs: 0, maxPending: 8,
    // V8 configurable parameters (disabled by default in createV7Live so V7 stays 100% original; enabled in createV8Live)
    v8: false,
    imuZFlip: true,
    v8DeskewReverse: false,
    v8DeskewOffsetMs: -40,
    bodyMinRange: 0.32,
    irlsSigma: 0.06,
    yawPriorW: 2.0,
    velPred: true,
    gapDistPenalty: 0.05,
    maxVelMps: 1.8,
    stepBaseM: 0.08,
    dyawBaseRad: 0.22,
    highConfInl: 0.72,
    highConfMed: 0.038,
    mapInsertInl: 0.62,
    mapInsertMed: 0.045,
    wallOpt: true,
    wallBandM: 0.12,
    wallCoreM: 0.06,
    wallMergePerp: 0.10,
    wallMergeGap: 0.35,
    wallDupPerp: 0.18,
    wallMinLen: 0.48,
    wallMinSupport: 30,
    // Architecture layer (whole-house): on in createV8Live, arch:false = pure V8
    arch: false,
    mapGrowMarginM: 1.0,
    p2l: true, degenRatio: 0.04, degenPrior: 60,
    kfEveryUsed: 8, kfDistM: 0.45, kfYawRad: 0.45, submapKf: 6,
    loopMinKfGap: 10, loopMaxDistM: 1.6, loopAcceptInl: 0.62, loopMaxCorrM: 0.70, loopMaxCorrRad: 0.40,
    graphOdomW: 1.0, graphLoopW: 2.5, graphIters: 8, graphMaxFrames: 4000,
    localTileM: 3.5, localThetaMinPts: 60, localThetaMergeDeg: 3, localMaxThetas: 3,
    gapMinM: 0.25, gapMaxM: 1.6, closeSnapM: 0.30, roomMinAreaM2: 1.0,
    // Perf layer (burst: exiting a room -> inl drops -> reloc/coarse storms,
    // map index rebuild, wall extract). perf:false reproduces pre-perf V8+arch.
    perf: false, relocCooldownFrames: 4, frameBudgetMs: 0,
    wallMinOccDeltaRatio: 0.015, wallAdaptive: true
  };
  function qmul(a, b) {
    return [
      a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3],
      a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
      a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1],
      a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]];
  }
  function qnorm(q) { var n = Math.hypot(q[0],q[1],q[2],q[3]) || 1; return [q[0]/n,q[1]/n,q[2]/n,q[3]/n]; }
  function qmat(q) {
    var w=q[0],x=q[1],y=q[2],z=q[3];
    return [
      [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]];
  }
  function qAlign(vFrom, vTo) {
    var d = vFrom[0]*vTo[0]+vFrom[1]*vTo[1]+vFrom[2]*vTo[2];
    if (d > 0.999999) return [1,0,0,0];
    if (d < -0.999999) return [0,1,0,0];
    var c = [vFrom[1]*vTo[2]-vFrom[2]*vTo[1], vFrom[2]*vTo[0]-vFrom[0]*vTo[2], vFrom[0]*vTo[1]-vFrom[1]*vTo[0]];
    return qnorm([1+d, c[0], c[1], c[2]]);
  }
  function slerp(a, b, t) {
    var d = a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];
    if (d < 0) { b = [-b[0],-b[1],-b[2],-b[3]]; d = -d; }
    if (d > 0.9995) return qnorm([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]),a[2]+t*(b[2]-a[2]),a[3]+t*(b[3]-a[3])]);
    var th = Math.acos(Math.min(1,d)), s = Math.sin(th);
    var wa = Math.sin((1-t)*th)/s, wb = Math.sin(t*th)/s;
    return [wa*a[0]+wb*b[0], wa*a[1]+wb*b[1], wa*a[2]+wb*b[2], wa*a[3]+wb*b[3]];
  }

  function createV6Live(cfgIn) {
    var cfg = {}; for (var k in DEF) cfg[k] = DEF[k];
    if (cfgIn) for (var k2 in cfgIn) cfg[k2] = cfgIn[k2];
    var optOn = !!(cfg.v7 && cfg.v8);
    var archOn = !!(optOn && cfg.arch);
    var perfOn = !!(archOn && cfg.perf);
    var effDeskewRev = optOn ? cfg.v8DeskewReverse : cfg.deskewReverse;
    var effDeskewOff = optOn ? cfg.v8DeskewOffsetMs : cfg.deskewOffsetMs;
    var S;
    function reset() {
      S = {
        q: null, upSign: 0, imuFlip: false, gRef: 9.8, bias: [0,0,0], biasN: 0, stillMs: 0,
        lastMono: 0, imuBuf: [], imuGapAt: -1, lastUsedPmClean: -1, lastUsedEsp: 0,
        x: 0, y: 0, dyaw: 0, vx: 0, vy: 0, traj: [], framePts: [], walls: [], doorways: [], theta0: 0,
        grid: new Float32Array(cfg.W * cfg.H),
        used: 0, skipped: {tilt:0, few:0, icp:0, lost:0, pinch:0, stale:0}, gaps: 0, relocCount: 0, lostStreak: 0, frameLog: [], gyroMag: 0, lastRanges: null, lastEsp: 0, espOffset: null,
        pending: [], lastInl: 0, lastMed: 0, tiltDeg: 0, yawDisp: 0, pitch: 0, roll: 0,
        lastWallAt: 0, wallPending: false, framesSeen: 0, procMs: 0, occSet: new Set(), wallMs: 0, missStamp: new Int32Array(cfg.W*cfg.H), stampCur: 0,
        keyframes: [], graphFrames: [], loopEdges: [], odomEdges: [], lastOptKf: -99, graphCapped: false, submapCache: {},
        graphStats: {nodes:0, submaps:0, loops:0, optRuns:0, maxCorrM:0, maxCorrDeg:0, reverted:0},
        degenStats: {frames:0, degenFrames:0, lastRatio:1}, coverage: null, mapBounds: null, localThetas: [],
        mapCache: null, mapDirty: new Set(), lastRelocFrame: -999, lastWallOcc: -1, drainTimer: false,
        perfStats: {mapRebuilds:0, mapDeltaCells:0, relocCalls:0, relocCooldownSkips:0,
                    wallExtracts:0, wallSkips:0, budgetYields:0, droppedStale:0}
      };
    }
    reset();

    function feedImu(list) {
      for (var i = 0; i < list.length; i++) {
        var r = list[i], gyro = r.gyro, acc = r.acc;
        if (!S.q) {
          if (optOn && cfg.imuZFlip && acc[2] < 0) { S.imuFlip = true; S.upSign = 1; }
          else { S.imuFlip = false; S.upSign = acc[2] < 0 ? -1 : 1; }
          if (S.imuFlip) { acc = [acc[0], -acc[1], -acc[2]]; gyro = [gyro[0], -gyro[1], -gyro[2]]; }
          var an0 = Math.hypot(acc[0], acc[1], acc[2]) || 9.8;
          var up0 = [S.upSign*acc[0]/an0, S.upSign*acc[1]/an0, S.upSign*acc[2]/an0];
          S.q = qAlign(up0, [0,0,1]); S.gRef = an0; S.lastMono = r.mono;
          S.imuBuf.push({mono: r.mono, q: S.q.slice()});
          continue;
        }
        if (S.imuFlip) { acc = [acc[0], -acc[1], -acc[2]]; gyro = [gyro[0], -gyro[1], -gyro[2]]; }
        var an = Math.hypot(acc[0], acc[1], acc[2]) || 9.8;
        var dt = (r.mono - S.lastMono) / 1000;
        if (optOn && dt >= 0.1) S.imuGapAt = r.mono;
        // still-detection bias (replaces offline quietest window)
        var gn0 = Math.hypot(gyro[0]-S.bias[0], gyro[1]-S.bias[1], gyro[2]-S.bias[2]);
        if (gn0 < 4 && Math.abs(an - S.gRef) < 0.35 && dt > 0 && dt < 0.1) {
          S.stillMs += dt * 1000;
          if (S.stillMs > 300) {
            var w = S.biasN < 60 ? 1/(S.biasN+1) : 0.02;
            for (var a = 0; a < 3; a++) S.bias[a] += (gyro[a] - S.bias[a]) * w;
            S.biasN++;
          }
        } else S.stillMs = 0;
        if (dt > 0 && dt < 0.1) {
          var om = [(gyro[0]-S.bias[0])*Math.PI/180, (gyro[1]-S.bias[1])*Math.PI/180, (gyro[2]-S.bias[2])*Math.PI/180];
          var omn = Math.hypot(om[0], om[1], om[2]), ang = omn * dt;
          if (ang > 1e-9) {
            var s = Math.sin(ang/2) / omn;
            S.q = qnorm(qmul(S.q, [Math.cos(ang/2), om[0]*s, om[1]*s, om[2]*s]));
          }
          if (cfg.alpha > 0 && an > 1) {
            var upMeas = [S.upSign*acc[0]/an, S.upSign*acc[1]/an, S.upSign*acc[2]/an];
            var R = qmat(S.q);
            var upPred = [R[2][0], R[2][1], R[2][2]]; // R^T @ [0,0,1]
            var gn = Math.hypot(gyro[0]-S.bias[0], gyro[1]-S.bias[1], gyro[2]-S.bias[2]);
            var wgt = cfg.alpha * Math.exp(-Math.pow((an - S.gRef)/0.45, 2)) / (1 + Math.pow(gn/60, 2));
            var delta = [
              wgt*(upMeas[1]*upPred[2]-upMeas[2]*upPred[1]),
              wgt*(upMeas[2]*upPred[0]-upMeas[0]*upPred[2]),
              wgt*(upMeas[0]*upPred[1]-upMeas[1]*upPred[0])];
            var da = Math.hypot(delta[0], delta[1], delta[2]);
            if (da > 1e-12) {
              var s2 = Math.sin(da/2) / da;
              S.q = qnorm(qmul(S.q, [Math.cos(da/2), delta[0]*s2, delta[1]*s2, delta[2]*s2]));
            }
          }
        }
        S.lastMono = r.mono; S.gyroMag = Math.hypot(gyro[0],gyro[1],gyro[2]);
        S.imuBuf.push({mono: r.mono, q: S.q.slice()});
      }
      // keep last 6s of attitude history
      var cut = S.lastMono - 6000;
      var drop = 0; while (drop < S.imuBuf.length && S.imuBuf[drop].mono < cut) drop++;
      if (drop > 0) S.imuBuf.splice(0, drop);
      drainPending(false);
    }

    function quatAt(t) {
      var buf = S.imuBuf;
      if (!buf.length) return [1,0,0,0];
      if (t <= buf[0].mono) return buf[0].q;
      if (t >= buf[buf.length-1].mono) return buf[buf.length-1].q;
      var lo = 0, hi = buf.length - 1;
      while (lo < hi) { var mid = (lo+hi)>>1; if (buf[mid].mono < t) lo = mid+1; else hi = mid; }
      var b = buf[lo], a = buf[lo-1];
      var f = (t - a.mono) / Math.max(1e-6, b.mono - a.mono);
      return slerp(a.q, b.q, Math.min(1, Math.max(0, f)));
    }

    function feedFrame(f) {
      S.pending.push(f);
      var staleMs = cfg.dropStaleMs > 0 ? cfg.dropStaleMs : (perfOn && cfg.frameBudgetMs > 0 ? 1200 : 0);
      if (cfg.v7 && staleMs > 0) {
        // queue backlog: drop stale frames, keep newest (raw export is stored by page separately)
        while (S.pending.length > 1 && S.lastMono && S.pending[0].phone_mono < S.lastMono - staleMs) {
          S.pending.shift(); S.skipped.stale++; S.perfStats.droppedStale++;
        }
      }
      if (cfg.v7 && (cfg.dropStaleMs > 0 || perfOn)) {
        while (S.pending.length > cfg.maxPending) { S.pending.shift(); S.skipped.stale++; S.perfStats.droppedStale++; }
      }
      drainPending(false);
    }
    function flush() { drainPending(true); if (archOn) { tryLoopClosure(true); optimizeGraph(true); } extractWalls(true); }
    function drainPending(force) {
      var budgetEnd = (!force && perfOn && cfg.frameBudgetMs > 0) ? Date.now() + cfg.frameBudgetMs : 0;
      while (S.pending.length) {
        if (budgetEnd && Date.now() >= budgetEnd) {
          // burst backlog: yield so render/input stay alive, resume next tick
          S.perfStats.budgetYields++;
          if (!S.drainTimer && typeof setTimeout !== 'undefined') {
            S.drainTimer = true;
            setTimeout(function () { S.drainTimer = false; drainPending(false); }, 0);
          }
          return;
        }
        var f = S.pending[0];
        var pm = f.phone_mono, esp = f.frame && f.frame.esp_ms;
        // ESP clock lower-envelope sync (realtime version of sync_esp_clock)
        var pmClean = pm;
        if (typeof esp === 'number') {
          var off = pm - esp;
          if (S.espOffset === null || off < S.espOffset) S.espOffset = off;
          else S.espOffset += 0.02; // slow decay so envelope can rise
          pmClean = esp + S.espOffset;
        }
        var tEnd = pmClean + effDeskewOff;
        if (!force && S.lastMono && S.lastMono < tEnd && S.pending.length < 4) break; // wait IMU catch up
        S.pending.shift();
        processFrame(f, pmClean, esp);
      }
    }

    function deskew(f, pmClean) {
      var ranges = (f.frame && f.frame.data && f.frame.data.ranges) || [];
      var n = ranges.length, tEnd = pmClean + effDeskewOff;
      var Rref = qmat(quatAt(tEnd));
      var tilt = Math.acos(Math.min(1, Math.abs(Rref[2][2]))) * 180/Math.PI;
      var minR = optOn ? cfg.bodyMinRange : cfg.minRange;
      var pts = [];
      for (var k = 0; k < n; k++) {
        var v = ranges[k];
        if (!v || !(v > minR && v < cfg.maxRange)) continue;
        var kk = effDeskewRev ? (n - 1 - k) : k;
        var ti = tEnd - cfg.scanPeriodMs + (kk / Math.max(1, n)) * cfg.scanPeriodMs;
        var q = quatAt(ti), qw=q[0], qx=q[1], qy=q[2], qz=q[3];
        var ang = k * 2*Math.PI / Math.max(1, n);
        var lx = Math.sin(ang)*v, ly = Math.cos(ang)*v;
        pts.push([
          (1-2*(qy*qy+qz*qz))*lx + 2*(qx*qy-qz*qw)*ly,
          2*(qx*qy+qz*qw)*lx + (1-2*(qx*qx+qz*qz))*ly,
          2*(qx*qz-qy*qw)*lx + 2*(qy*qz+qx*qw)*ly]);
      }
      // display heading from forward vector
      var fw = [Rref[0][1], Rref[1][1], Rref[2][1]];
      var rt = [Rref[0][0], Rref[1][0], Rref[2][0]];
      var c = Math.cos(S.dyaw), s = Math.sin(S.dyaw);
      var fwx = c*fw[0]-s*fw[1], fwy = s*fw[0]+c*fw[1];
      S.yawDisp = Math.atan2(fwx, fwy);
      S.pitch = Math.asin(Math.max(-1, Math.min(1, fw[2]))) * 180/Math.PI;
      S.roll = Math.asin(Math.max(-1, Math.min(1, rt[2]))) * 180/Math.PI;
      return {pts: pts, tilt: tilt, tEnd: tEnd};
    }

    function bucketKey(cx, cy) { return (cx+100000)*200001 + (cy+100000); }
    // Incremental spatial index (perf): persistent point arrays + buckets,
    // rayUpdate marks touched cells dirty; only deltas are applied per frame
    // instead of rebuilding the whole-house index every frame.
    function mapCacheApply() {
      var cell = 0.12, mc = S.mapCache;
      if (!mc) {
        mc = S.mapCache = {xs: [], ys: [], ws: [], buckets: new Map(), pos: new Map(), rev: [],
                           cell: cell, normalCache: {}};
        S.occSet.forEach(function (idx) {
          var g = S.grid[idx]; if (g <= cfg.mapThr) return;
          var ix = idx % cfg.W, iy = (idx / cfg.W) | 0;
          var x = cfg.ox + (ix+0.5)*cfg.res, y = cfg.oy + (iy+0.5)*cfg.res;
          var i = mc.xs.length;
          mc.xs.push(x); mc.ys.push(y);
          mc.ws.push(Math.min(4, Math.max(0.5, (g - cfg.mapThr) * 0.5)));
          mc.pos.set(idx, i); mc.rev.push(idx);
          var bk = bucketKey(Math.floor(x/cell), Math.floor(y/cell));
          var arr = mc.buckets.get(bk); if (!arr) { arr = []; mc.buckets.set(bk, arr); }
          arr.push(i);
        });
        S.mapDirty.clear(); S.perfStats.mapRebuilds++;
      } else if (S.mapDirty.size) {
        S.perfStats.mapDeltaCells += S.mapDirty.size;
        S.mapDirty.forEach(function (idx) {
          var g = S.grid[idx], i = mc.pos.get(idx);
          if (g > cfg.mapThr) {
            var w = Math.min(4, Math.max(0.5, (g - cfg.mapThr) * 0.5));
            if (i === undefined) {
              var ix = idx % cfg.W, iy = (idx / cfg.W) | 0;
              var x = cfg.ox + (ix+0.5)*cfg.res, y = cfg.oy + (iy+0.5)*cfg.res;
              i = mc.xs.length; mc.xs.push(x); mc.ys.push(y); mc.ws.push(w); mc.pos.set(idx, i); mc.rev.push(idx);
              var bk = bucketKey(Math.floor(x/cell), Math.floor(y/cell));
              var arr = mc.buckets.get(bk); if (!arr) { arr = []; mc.buckets.set(bk, arr); }
              arr.push(i);
            } else mc.ws[i] = w;
          } else if (i !== undefined) {
            // swap-remove last point into i, fix its bucket entry
            var last = mc.xs.length - 1;
            var bkOld = bucketKey(Math.floor(mc.xs[i]/cell), Math.floor(mc.ys[i]/cell));
            var arrOld = mc.buckets.get(bkOld);
            if (arrOld) { var oi = arrOld.indexOf(i); if (oi >= 0) arrOld.splice(oi, 1); }
            if (i !== last) {
              mc.xs[i] = mc.xs[last]; mc.ys[i] = mc.ys[last]; mc.ws[i] = mc.ws[last];
              var movedIdx = mc.rev[last];
              mc.pos.set(movedIdx, i); mc.rev[i] = movedIdx;
              var bkM = bucketKey(Math.floor(mc.xs[i]/cell), Math.floor(mc.ys[i]/cell));
              var arrM = mc.buckets.get(bkM);
              if (arrM) { var mi = arrM.indexOf(last); if (mi >= 0) arrM[mi] = i; }
            }
            mc.xs.pop(); mc.ys.pop(); mc.ws.pop(); mc.rev.pop(); mc.pos.delete(idx);
          }
        });
        S.mapDirty.clear();
        mc.normalCache = {}; mc.hitGrid = null; // neighbor normals / hit grid may have changed
      }
      return {pts: mc.xs, xs: mc.xs, ys: mc.ys, ws: mc.ws, buckets: mc.buckets,
              cell: cell, normalCache: mc.normalCache, mc: mc};
    }
    function mapHash() {
      if (perfOn) return mapCacheApply();
      var cell = 0.12, pxs = [], pys = [], pws = [];
      S.occSet.forEach(function (idx) {
        var g = S.grid[idx];
        if (g <= cfg.mapThr) return;
        var ix = idx % cfg.W, iy = (idx / cfg.W) | 0;
        pxs.push(cfg.ox + (ix+0.5)*cfg.res); pys.push(cfg.oy + (iy+0.5)*cfg.res);
        if (optOn) pws.push(Math.min(4, Math.max(0.5, (g - cfg.mapThr) * 0.5)));
      });
      var n = pxs.length;
      var xs = new Float32Array(n), ys = new Float32Array(n), ws = optOn ? new Float32Array(n) : null;
      if (!archOn) {
        var NB = 256, counts = new Int32Array(NB*NB);
        for (var i = 0; i < n; i++) {
          xs[i] = pxs[i]; ys[i] = pys[i]; if (optOn) ws[i] = pws[i];
          counts[(Math.floor(pys[i]/cell)+128)*NB + (Math.floor(pxs[i]/cell)+128)]++;
        }
        var starts = new Int32Array(NB*NB+1);
        for (var b = 0; b < NB*NB; b++) starts[b+1] = starts[b] + counts[b];
        var order = new Int32Array(n), cursor = starts.slice(0, NB*NB);
        for (var j = 0; j < n; j++) {
          var bk = (Math.floor(pys[j]/cell)+128)*NB + (Math.floor(pxs[j]/cell)+128);
          order[cursor[bk]++] = j;
        }
        return {pts: pxs, xs: xs, ys: ys, ws: ws, starts: starts, order: order, NB: NB, cell: cell};
      }
      var buckets = new Map();
      for (var i2 = 0; i2 < n; i2++) {
        xs[i2] = pxs[i2]; ys[i2] = pys[i2]; if (optOn) ws[i2] = pws[i2];
        var bk2 = bucketKey(Math.floor(pxs[i2]/cell), Math.floor(pys[i2]/cell));
        var arr = buckets.get(bk2); if (!arr) { arr = []; buckets.set(bk2, arr); }
        arr.push(i2);
      }
      return {pts: pxs, xs: xs, ys: ys, ws: ws, buckets: buckets, cell: cell, normalCache: {}};
    }
    function nn(map, x, y, maxD) {
      var cell = map.cell, cx = Math.floor(x/cell), cy = Math.floor(y/cell);
      var best = -1, bestD2 = maxD*maxD, ringMax = Math.ceil(maxD/cell);
      for (var ring = 0; ring <= ringMax; ring++) {
        for (var dx = -ring; dx <= ring; dx++) for (var dy = -ring; dy <= ring; dy++) {
          if (Math.max(Math.abs(dx), Math.abs(dy)) !== ring) continue;
          var barr = null, bk = 0;
          if (map.buckets) { barr = map.buckets.get((cx+dx+100000)*200001 + (cy+dy+100000)); if (!barr) continue; }
          else { bk = (cy+dy+128)*map.NB + (cx+dx+128);
            if (bk < 0 || bk >= map.NB*map.NB) continue; }
          for (var oi = 0; oi < (barr ? barr.length : map.starts[bk+1]-map.starts[bk]); oi++) {
            var pi = barr ? barr[oi] : map.order[map.starts[bk]+oi];
            var ddx = map.xs[pi]-x, ddy = map.ys[pi]-y, d2 = ddx*ddx+ddy*ddy;
            if (d2 < bestD2) { bestD2 = d2; best = pi; }
          }
        }
        if (best >= 0 && ring*cell > Math.sqrt(bestD2)) break;
      }
      return best < 0 ? null : {idx: best, dist: Math.sqrt(bestD2)};
    }

    // --- arch: point-to-line refinement after V8 IRLS. Corridor degeneracy
    // (weak longitudinal direction) gets a prior to the IRLS pose along the
    // weak axis; result accepted only if inlier/median do not regress.
    function mapNormal(map, idx) {
      if (!map.normalCache) map.normalCache = {};
      var hit = map.normalCache[idx]; if (hit) return hit;
      var x = map.xs[idx], y = map.ys[idx], cell = map.cell;
      var cx = Math.floor(x/cell), cy = Math.floor(y/cell);
      var n = 0, mx = 0, my = 0, pts = [];
      for (var dx = -1; dx <= 1; dx++) for (var dy = -1; dy <= 1; dy++) {
        var arr = map.buckets ? map.buckets.get((cx+dx+100000)*200001 + (cy+dy+100000)) : null;
        if (!arr) continue;
        for (var oi = 0; oi < arr.length; oi++) {
          var pi = arr[oi], ddx = map.xs[pi]-x, ddy = map.ys[pi]-y;
          if (ddx*ddx+ddy*ddy <= 0.0324) { pts.push(pi); mx += map.xs[pi]; my += map.ys[pi]; n++; }
        }
      }
      var out;
      if (n < 5) out = {nx:0, ny:0, w:0};
      else {
        mx /= n; my /= n;
        var sxx=0, sxy=0, syy=0;
        for (var i = 0; i < pts.length; i++) {
          var ex = map.xs[pts[i]]-mx, ey = map.ys[pts[i]]-my;
          sxx += ex*ex; sxy += ex*ey; syy += ey*ey;
        }
        var tr = sxx+syy, det = sxx*syy-sxy*sxy;
        var disc = Math.sqrt(Math.max(0, tr*tr/4-det));
        var lmax = tr/2+disc, lmin = Math.max(0, tr/2-disc);
        var nx, ny;
        if (Math.abs(sxy) > 1e-12) { nx = sxy; ny = lmin-sxx; }
        else if (sxx <= syy) { nx = 1; ny = 0; } else { nx = 0; ny = 1; }
        var nl = Math.hypot(nx, ny) || 1;
        var lin = lmax > 1e-9 ? 1 - lmin/lmax : 0;
        out = {nx: nx/nl, ny: ny/nl, w: Math.max(0.15, lin)};
      }
      map.normalCache[idx] = out;
      return out;
    }
    function solve3(A, b) {
      var M = [A[0].concat(b[0]), A[1].concat(b[1]), A[2].concat(b[2])];
      for (var c = 0; c < 3; c++) {
        var piv = c; for (var r = c+1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
        if (Math.abs(M[piv][c]) < 1e-12) return null;
        var tmp = M[c]; M[c] = M[piv]; M[piv] = tmp;
        for (var r2 = 0; r2 < 3; r2++) { if (r2 === c) continue;
          var f = M[r2][c]/M[c][c];
          for (var k = c; k < 4; k++) M[r2][k] -= f*M[c][k];
        }
      }
      return [M[0][3]/M[0][0], M[1][3]/M[1][1], M[2][3]/M[2][2]];
    }
    function evalPose(pts, map, tx, ty, ta) {
      var c = Math.cos(ta), sn = Math.sin(ta), dists = [], inl = 0;
      for (var k = 0; k < pts.length; k++) {
        var wx = c*pts[k][0]-sn*pts[k][1]+tx, wy = sn*pts[k][0]+c*pts[k][1]+ty;
        var mm = nn(map, wx, wy, 0.30);
        var d = mm ? mm.dist : 0.30; dists.push(d); if (d < 0.08) inl++;
      }
      dists.sort(function(a,b){return a-b;});
      return {inl: pts.length?inl/pts.length:0, med: dists.length?dists[dists.length>>1]:0};
    }
    function refineP2L(pts, map, x, y, dyaw, yawPriorRef, yawPriorW) {
      var tx = x, ty = y, ta = dyaw;
      var sub = []; for (var si = 0; si < pts.length; si += 2) sub.push(pts[si]);
      var lastRatio = 1;
      for (var it = 0; it < 8; it++) {
        var c = Math.cos(ta), sn = Math.sin(ta), thr = it < 3 ? 0.16 : 0.10;
        var H = [[0,0,0],[0,0,0],[0,0,0]], g = [0,0,0], used = 0;
        var Ht = [[0,0],[0,0]];
        for (var i = 0; i < sub.length; i++) {
          var rx = c*sub[i][0]-sn*sub[i][1], ry = sn*sub[i][0]+c*sub[i][1];
          var px = rx+tx, py = ry+ty;
          var m = nn(map, px, py, thr); if (!m) continue;
          var nm = mapNormal(map, m.idx); if (!nm.w) continue;
          var res = nm.nx*(px-map.xs[m.idx]) + nm.ny*(py-map.ys[m.idx]);
          var hub = Math.abs(res) > 0.05 ? 0.05/Math.abs(res) : 1;
          var w = nm.w * hub * (map.ws ? Math.min(2, map.ws[m.idx]) : 1);
          var J = [nm.nx, nm.ny, nm.nx*(-ry) + nm.ny*(rx)];
          for (var a = 0; a < 3; a++) { g[a] += w*J[a]*res;
            for (var b = 0; b < 3; b++) H[a][b] += w*J[a]*J[b]; }
          Ht[0][0] += w*nm.nx*nm.nx; Ht[0][1] += w*nm.nx*nm.ny; Ht[1][1] += w*nm.ny*nm.ny;
          used++;
        }
        if (used < 25) break;
        Ht[1][0] = Ht[0][1];
        var tr = Ht[0][0]+Ht[1][1], det = Ht[0][0]*Ht[1][1]-Ht[0][1]*Ht[0][1];
        var disc = Math.sqrt(Math.max(0, tr*tr/4-det));
        var lmax = tr/2+disc, lmin = Math.max(0, tr/2-disc);
        lastRatio = lmax > 1e-9 ? lmin/lmax : 1;
        if (lastRatio < cfg.degenRatio) {
          var ux, uy;
          if (Math.abs(Ht[0][1]) > 1e-12) { ux = Ht[0][1]; uy = lmin-Ht[0][0]; }
          else if (Ht[0][0] <= Ht[1][1]) { ux = 1; uy = 0; } else { ux = 0; uy = 1; }
          var ul = Math.hypot(ux, uy) || 1; ux /= ul; uy /= ul;
          var pw = cfg.degenPrior * (1 - lastRatio/cfg.degenRatio);
          var pres = ux*(tx-x) + uy*(ty-y);
          H[0][0] += pw*ux*ux; H[0][1] += pw*ux*uy; H[1][0] += pw*ux*uy; H[1][1] += pw*uy*uy;
          g[0] += pw*ux*pres; g[1] += pw*uy*pres;
        }
        if (yawPriorW > 0 && yawPriorRef !== undefined) {
          var yw = yawPriorW * 4;
          var yres = Math.atan2(Math.sin(ta-yawPriorRef), Math.cos(ta-yawPriorRef));
          H[2][2] += yw; g[2] += yw*yres;
        }
        H[0][0] += 1e-4; H[1][1] += 1e-4; H[2][2] += 1e-3;
        var d = solve3(H, [-g[0], -g[1], -g[2]]); if (!d) break;
        d[2] = Math.max(-0.08, Math.min(0.08, d[2]));
        var step = Math.hypot(d[0], d[1]);
        if (step > 0.20) { d[0] *= 0.20/step; d[1] *= 0.20/step; }
        tx += d[0]; ty += d[1]; ta += d[2];
        if (step < 0.001 && Math.abs(d[2]) < 0.0005) break;
      }
      S.degenStats.frames++; S.degenStats.lastRatio = lastRatio;
      if (lastRatio < cfg.degenRatio) S.degenStats.degenFrames++;
      var before = evalPose(pts, map, x, y, dyaw);
      var after = evalPose(pts, map, tx, ty, ta);
      var degen = lastRatio < cfg.degenRatio;
      var improves = after.med <= before.med - 0.001 || after.inl >= before.inl + 0.01;
      if (!degen || after.inl < before.inl - 0.01 || after.med > before.med + 0.002)
        return {x:x, y:y, dyaw:dyaw, degenRatio:lastRatio, accepted:false};
      return {x:tx, y:ty, dyaw:ta, degenRatio:lastRatio, accepted:true};
    }
    function icp(pts, map, x, y, dyaw, maxDt, yawPriorRef, yawPriorW) {
      maxDt = maxDt || 0.35;
      var tx = x, ty = y, ta = dyaw;
      if (!optOn) {
        var sub0 = []; for (var si0 = 0; si0 < pts.length; si0 += 2) sub0.push(pts[si0]);
        for (var it0 = 0; it0 < 15; it0++) {
          var c0 = Math.cos(ta), s0 = Math.sin(ta), thr0 = it0 < 6 ? 0.25 : 0.10;
          var A = [], B = [];
          for (var i0 = 0; i0 < sub0.length; i0++) {
            var px0 = c0*sub0[i0][0]-s0*sub0[i0][1]+tx, py0 = s0*sub0[i0][0]+c0*sub0[i0][1]+ty;
            var m0 = nn(map, px0, py0, thr0);
            if (m0) { A.push([px0, py0]); B.push([map.xs[m0.idx], map.ys[m0.idx]]); }
          }
          if (A.length < 25) break;
          var cax0=0,cay0=0,cbx0=0,cby0=0;
          A.forEach(function(p){cax0+=p[0];cay0+=p[1];}); B.forEach(function(p){cbx0+=p[0];cby0+=p[1];});
          cax0/=A.length; cay0/=A.length; cbx0/=B.length; cby0/=B.length;
          var cross0=0, dot0=0;
          for (var j0 = 0; j0 < A.length; j0++) {
            var ax0=A[j0][0]-cax0, ay0=A[j0][1]-cay0, bx0=B[j0][0]-cbx0, by0=B[j0][1]-cby0;
            cross0 += ax0*by0-ay0*bx0; dot0 += ax0*bx0+ay0*by0;
          }
          var da0 = Math.max(-0.12, Math.min(0.12, Math.atan2(cross0, dot0)));
          ta += da0;
          var c20=Math.cos(da0), s20=Math.sin(da0);
          var tnx0 = c20*tx - s20*ty + (cbx0 - (c20*cax0 - s20*cay0));
          var tny0 = s20*tx + c20*ty + (cby0 - (s20*cax0 + c20*cay0));
          var dx0 = tnx0-tx, dy0 = tny0-ty, step0 = Math.hypot(dx0, dy0);
          if (step0 > maxDt) { dx0 *= maxDt/step0; dy0 *= maxDt/step0; }
          tx += dx0; ty += dy0;
        }
      } else {
        var stride = pts.length > 220 ? 2 : 1;
        var sub = []; for (var si = 0; si < pts.length; si += stride) sub.push(pts[si]);
        for (var it = 0; it < 18; it++) {
          var c = Math.cos(ta), s = Math.sin(ta), thr = it < 6 ? 0.30 : 0.12;
          var sigma = it < 6 ? 0.18 : cfg.irlsSigma;
          var invS2 = 1 / (sigma * sigma);
          var sw = 0, cax = 0, cay = 0, cbx = 0, cby = 0;
          var Ax = [], Ay = [], Bx = [], By = [], W = [];
          for (var i = 0; i < sub.length; i++) {
            var px = c*sub[i][0]-s*sub[i][1]+tx, py = s*sub[i][0]+c*sub[i][1]+ty;
            var m = nn(map, px, py, thr);
            if (m) {
              var w = map.ws[m.idx] / (1 + m.dist*m.dist*invS2);
              Ax.push(px); Ay.push(py); Bx.push(map.xs[m.idx]); By.push(map.ys[m.idx]); W.push(w);
              sw += w; cax += w*px; cay += w*py; cbx += w*map.xs[m.idx]; cby += w*map.ys[m.idx];
            }
          }
          if (Ax.length < 25 || sw < 1e-6) break;
          cax /= sw; cay /= sw; cbx /= sw; cby /= sw;
          var cross = 0, dot = 0;
          for (var j = 0; j < Ax.length; j++) {
            var ax = Ax[j]-cax, ay = Ay[j]-cay, bx = Bx[j]-cbx, by = By[j]-cby, ww = W[j];
            cross += ww*(ax*by - ay*bx); dot += ww*(ax*bx + ay*by);
          }
          if (yawPriorW > 0 && yawPriorRef !== undefined) {
            var dPrior = Math.atan2(Math.sin(yawPriorRef - ta), Math.cos(yawPriorRef - ta));
            var effW = yawPriorW * sw * 0.04;
            cross += effW * Math.sin(dPrior); dot += effW * Math.cos(dPrior);
          }
          var da = Math.max(-0.12, Math.min(0.12, Math.atan2(cross, dot)));
          ta += da;
          var c2 = Math.cos(da), s2 = Math.sin(da);
          var tnx = c2*tx - s2*ty + (cbx - (c2*cax - s2*cay));
          var tny = s2*tx + c2*ty + (cby - (s2*cax + c2*cay));
          var dx = tnx-tx, dy = tny-ty, step = Math.hypot(dx, dy);
          if (step > maxDt) { dx *= maxDt/step; dy *= maxDt/step; }
          tx += dx; ty += dy;
          if (it >= 6 && step < 0.001 && Math.abs(da) < 0.0005) break;
        }
      }
      if (archOn && cfg.p2l && map.buckets) {
        var rf = refineP2L(pts, map, tx, ty, ta, yawPriorRef, yawPriorW);
        tx = rf.x; ty = rf.y; ta = rf.dyaw;
      }
      var cc = Math.cos(ta), ss = Math.sin(ta), wpts = [], dists = [], inl = 0;
      for (var k = 0; k < pts.length; k++) {
        var wx = cc*pts[k][0]-ss*pts[k][1]+tx, wy = ss*pts[k][0]+cc*pts[k][1]+ty;
        wpts.push([wx, wy, pts[k][2]]);
        var mm = nn(map, wx, wy, 0.30);
        var d = mm ? mm.dist : 0.30; dists.push(d); if (d < 0.08) inl++;
      }
      dists.sort(function(a,b){return a-b;});
      return {x:tx, y:ty, dyaw:ta, med: dists.length?dists[dists.length>>1]:0,
              inl: pts.length?inl/pts.length:0, wpts:wpts};
    }

    function hitTest(map, x, y) { // nn<=0.12 hit test (screening for coarse/reloc)
      if (perfOn && map.mc) {
        // dense dilated occupancy lookup: one array read per query instead
        // of 9 bucket Map gets; built lazily, invalidated on map delta.
        var mc = map.mc;
        if (!mc.hitGrid) {
          var hg = new Uint8Array(cfg.W * cfg.H), rad = Math.ceil(0.12 / cfg.res);
          for (var pi2 = 0; pi2 < mc.xs.length; pi2++) {
            var gx = Math.floor((mc.xs[pi2]-cfg.ox)/cfg.res), gy = Math.floor((mc.ys[pi2]-cfg.oy)/cfg.res);
            for (var dy2 = -rad; dy2 <= rad; dy2++) for (var dx2 = -rad; dx2 <= rad; dx2++) {
              if (dx2*dx2 + dy2*dy2 > rad*rad) continue;
              var hx = gx+dx2, hy = gy+dy2;
              if (hx >= 0 && hx < cfg.W && hy >= 0 && hy < cfg.H) hg[hy*cfg.W+hx] = 1;
            }
          }
          mc.hitGrid = hg;
        }
        var qx = Math.floor((x-cfg.ox)/cfg.res), qy = Math.floor((y-cfg.oy)/cfg.res);
        return qx >= 0 && qx < cfg.W && qy >= 0 && qy < cfg.H && mc.hitGrid[qy*cfg.W+qx] === 1;
      }
      var cell = map.cell, cx = Math.floor(x/cell), cy = Math.floor(y/cell);
      for (var dx = -1; dx <= 1; dx++) for (var dy = -1; dy <= 1; dy++) {
        var barr = null, bk = 0;
        if (map.buckets) { barr = map.buckets.get((cx+dx+100000)*200001 + (cy+dy+100000)); if (!barr) continue; }
        else { bk = (cy+dy+128)*map.NB + (cx+dx+128);
          if (bk < 0 || bk >= map.NB*map.NB) continue; }
        for (var oi = 0; oi < (barr ? barr.length : map.starts[bk+1]-map.starts[bk]); oi++) {
          var pi = barr ? barr[oi] : map.order[map.starts[bk]+oi];
          var ddx = map.xs[pi]-x, ddy = map.ys[pi]-y;
          if (ddx*ddx+ddy*ddy < 0.0144) return true;
        }
      }
      return false;
    }
    function coarse(pts, map, x, y, dyaw, rad, degRange, degStep, transStep) {
      degRange = degRange || 25; degStep = degStep || 5; transStep = transStep || 0.2;
      var sub = []; for (var si = 0; si < pts.length; si += 5) sub.push(pts[si]);
      // candidates evaluated promising-first with branch-and-bound pruning;
      // tie-break by original order, so selection is identical to exhaustive scan
      var cands = [], oi = 0;
      for (var ddeg = -degRange; ddeg <= degRange; ddeg += degStep)
        for (var ddx = -rad; ddx <= rad+1e-6; ddx += transStep)
          for (var ddy = -rad; ddy <= rad+1e-6; ddy += transStep)
            cands.push({ddeg: ddeg, ddx: ddx, ddy: ddy, oi: oi++,
                        pri: Math.abs(ddeg)/Math.max(1,degRange) + Math.hypot(ddx, ddy)});
      cands.sort(function (p, q) { return p.pri - q.pri; });
      var rpCache = {};
      var best = {sc:-1, x:x, y:y, a:dyaw}, bestHit = -1, bestOi = 1e9;
      for (var ci = 0; ci < cands.length; ci++) {
        var cd = cands[ci];
        var rp = rpCache[cd.ddeg];
        if (!rp) {
          var a = dyaw + cd.ddeg*Math.PI/180, c = Math.cos(a), sn = Math.sin(a);
          rp = sub.map(function(p){return [c*p[0]-sn*p[1], sn*p[0]+c*p[1]];});
          rpCache[cd.ddeg] = rp;
        }
        var hit = 0, tx = x+cd.ddx, ty = y+cd.ddy;
        for (var i = 0; i < rp.length; i++) {
          if (hit + (rp.length - i) < bestHit ||
              (hit + (rp.length - i) === bestHit && cd.oi > bestOi)) { hit = -1; break; }
          if (hitTest(map, rp[i][0]+tx, rp[i][1]+ty)) hit++;
        }
        if (hit > bestHit || (hit === bestHit && cd.oi < bestOi)) {
          bestHit = hit; bestOi = cd.oi;
          best = {sc: rp.length ? hit/rp.length : 0, x: tx, y: ty, a: dyaw + cd.ddeg*Math.PI/180};
        }
      }
      return best;
    }

    function candScore(r, x0, y0) {
      var dist = Math.hypot(r.x - x0, r.y - y0);
      return r.inl - cfg.gapDistPenalty * dist - Math.max(0, r.med - 0.025) * 1.5;
    }

    function gapCoarse(pts, map, x, y, dyaw, rad, degRange, useYawPrior) {
      degRange = degRange || 12;
      var sub = []; for (var si = 0; si < pts.length; si += 4) sub.push(pts[si]);
      var cands = [], step = rad > 1.2 ? 0.30 : 0.20, topSc = [];
      for (var ddeg = -degRange; ddeg <= degRange; ddeg += 5) {
        var a = dyaw + ddeg*Math.PI/180, c = Math.cos(a), sn = Math.sin(a);
        var rp = sub.map(function(p){return [c*p[0]-sn*p[1], sn*p[0]+c*p[1]];});
        for (var ddx = -rad; ddx <= rad+1e-6; ddx += step)
          for (var ddy = -rad; ddy <= rad+1e-6; ddy += step) {
            if (ddx*ddx + ddy*ddy > (rad+0.15)*(rad+0.15)) continue;
            var tx = x+ddx, ty = y+ddy, hit = 0;
            // perf B&B: sc0 upper bound from remaining points vs 5th best
            var pen = cfg.gapDistPenalty * 0.6 * Math.hypot(ddx, ddy) + (useYawPrior ? Math.abs(ddeg) * 0.002 : 0);
            var threshSc = (perfOn && topSc.length >= 5) ? topSc[4] : -1e9;
            for (var i = 0; i < rp.length; i++) {
              if (perfOn && (hit + (rp.length - i)) / Math.max(1, rp.length) - pen < threshSc) { hit = -1; break; }
              if (hitTest(map, rp[i][0]+tx, rp[i][1]+ty)) hit++;
            }
            if (hit < 0) continue;
            var dist = Math.hypot(ddx, ddy);
            var sc0 = (rp.length ? hit / rp.length : 0) - cfg.gapDistPenalty * 0.6 * dist - (useYawPrior ? Math.abs(ddeg) * 0.002 : 0);
            cands.push({hit: hit, sc0: sc0, x: tx, y: ty, a: a, dist: dist});
            if (perfOn) { topSc.push(sc0); topSc.sort(function(p,q){return q-p;}); if (topSc.length > 5) topSc.length = 5; }
          }
      }
      cands.sort(function(p, q){ return q.sc0 - p.sc0; });
      var best = null, bestSc = -1e9, ypw = useYawPrior ? cfg.yawPriorW : 0;
      for (var ti = 0; ti < Math.min(5, cands.length); ti++) {
        var cd = cands[ti];
        if (best && cd.hit < best.hit0 * 0.72) break;
        var r = icp(pts, map, cd.x, cd.y, cd.a, 0.50, dyaw, ypw);
        r.hit0 = cd.hit;
        var sc = candScore(r, x, y);
        if (!best || sc > bestSc) { best = r; bestSc = sc; }
      }
      return best;
    }

    function preferGapCand(gc, r) {
      if (!gc) return false;
      var gcDist = Math.hypot(gc.x - S.x, gc.y - S.y);
      var rDist = Math.hypot(r.x - S.x, r.y - S.y);
      if (gcDist > 0.60 && rDist <= 0.35 && r.inl >= 0.72 && r.med <= 0.035) {
        return gc.inl >= r.inl + 0.12 && gc.med < r.med;
      }
      return candScore(gc, S.x, S.y) > candScore(r, S.x, S.y) + 0.015;
    }

    function mapBoundsNow() {
      return {ox: cfg.ox, oy: cfg.oy, wM: cfg.W*cfg.res, hM: cfg.H*cfg.res,
              minX: cfg.ox, maxX: cfg.ox+cfg.W*cfg.res, minY: cfg.oy, maxY: cfg.oy+cfg.H*cfg.res};
    }
    function ensureBounds(minX, minY, maxX, maxY) {
      var m = cfg.mapGrowMarginM;
      if (minX >= cfg.ox+m && minY >= cfg.oy+m &&
          maxX <= cfg.ox+cfg.W*cfg.res-m && maxY <= cfg.oy+cfg.H*cfg.res-m) return;
      var needW = Math.ceil((maxX-minX)/cfg.res)+Math.ceil(2*m/cfg.res)+2;
      var needH = Math.ceil((maxY-minY)/cfg.res)+Math.ceil(2*m/cfg.res)+2;
      var nW = cfg.W, nH = cfg.H;
      while (nW < needW) nW *= 2;
      while (nH < needH) nH *= 2;
      if (nW === cfg.W && nH === cfg.H) { nW *= 2; nH *= 2; }
      var shx = Math.round((cfg.ox - ((minX+maxX)/2 - nW*cfg.res/2))/cfg.res);
      var shy = Math.round((cfg.oy - ((minY+maxY)/2 - nH*cfg.res/2))/cfg.res);
      shx = Math.max(0, Math.min(nW-cfg.W, shx));
      shy = Math.max(0, Math.min(nH-cfg.H, shy));
      var nox = cfg.ox - shx*cfg.res, noy = cfg.oy - shy*cfg.res;
      var ng = new Float32Array(nW*nH), nm = new Int32Array(nW*nH), nocc = new Set();
      for (var y = 0; y < cfg.H; y++) {
        ng.set(S.grid.subarray(y*cfg.W, (y+1)*cfg.W), (y+shy)*nW+shx);
        nm.set(S.missStamp.subarray(y*cfg.W, (y+1)*cfg.W), (y+shy)*nW+shx);
      }
      S.occSet.forEach(function (idx) { nocc.add(((idx/cfg.W|0)+shy)*nW + (idx%cfg.W) + shx); });
      cfg.ox = nox; cfg.oy = noy; cfg.W = nW; cfg.H = nH;
      S.grid = ng; S.missStamp = nm; S.occSet = nocc;
      S.mapCache = null; S.mapDirty.clear(); // cell indices remapped
      S.mapBounds = mapBoundsNow();
    }
    function rayUpdate(x0, y0, wpts, wHit, wMiss) {
      if (archOn && wpts.length) {
        var mnx=x0,mny=y0,mxx=x0,mxy=y0;
        for (var bi=0;bi<wpts.length;bi++){var bp=wpts[bi];
          if(bp[0]<mnx)mnx=bp[0]; if(bp[0]>mxx)mxx=bp[0];
          if(bp[1]<mny)mny=bp[1]; if(bp[1]>mxy)mxy=bp[1];}
        ensureBounds(mnx,mny,mxx,mxy);
      }
      var cx = Math.floor((x0-cfg.ox)/cfg.res), cy = Math.floor((y0-cfg.oy)/cfg.res);
      if (!(cx>=0 && cx<cfg.W && cy>=0 && cy<cfg.H)) return;
      S.stampCur++;
      var missList = [], hits = [];
      wpts.forEach(function(p){
        var ex = Math.floor((p[0]-cfg.ox)/cfg.res), ey = Math.floor((p[1]-cfg.oy)/cfg.res);
        var dx = ex-cx, dy = ey-cy, ln = Math.hypot(dx, dy);
        if (ln > 2) {
          var ex2 = Math.round(cx + dx*(ln-1.5)/ln), ey2 = Math.round(cy + dy*(ln-1.5)/ln);
          var steps = Math.max(Math.abs(ex2-cx), Math.abs(ey2-cy));
          for (var i = 0; i <= steps; i++) {
            var mx = Math.round(cx + (ex2-cx)*i/steps), my = Math.round(cy + (ey2-cy)*i/steps);
            if (mx>=0 && mx<cfg.W && my>=0 && my<cfg.H) {
              var mi = my*cfg.W+mx;
              if (S.missStamp[mi] !== S.stampCur) { S.missStamp[mi] = S.stampCur; missList.push(mi); }
            }
          }
        }
        if (ex>=0 && ex<cfg.W && ey>=0 && ey<cfg.H) hits.push(ey*cfg.W+ex);
      });
      for (var mi2 = 0; mi2 < missList.length; mi2++) S.grid[missList[mi2]] -= wMiss;
      hits.forEach(function(idx){ S.grid[idx] += wHit; });
      // clamp + occSet only for touched cells (miss deduped, hits may repeat: stamp again)
      S.stampCur++;
      function touch(ti) {
        if (S.missStamp[ti] === S.stampCur) return;
        S.missStamp[ti] = S.stampCur;
        if (S.grid[ti] > 8) S.grid[ti] = 8; else if (S.grid[ti] < -4) S.grid[ti] = -4;
        var wasOcc = S.occSet.has(ti);
        if (S.grid[ti] > cfg.mapThr) S.occSet.add(ti); else S.occSet.delete(ti);
        // only cells in/near the index matter; miss-ray cells below thr are noise
        if (perfOn && (wasOcc || S.grid[ti] > cfg.mapThr)) S.mapDirty.add(ti);
      }
      missList.forEach(touch); hits.forEach(touch);
    }

    // V7 global relocalization: dyaw full +-180 search + translation grid around current
    // pose and map centroid, occ hit-test scoring, top candidates refined by ICP.
    function globalReloc(pts, map) {
      // perf: failed reloc (new territory / still lost) must not re-run the
      // full +-180deg search every frame; retry after cooldown frames.
      if (perfOn) {
        if (S.framesSeen - S.lastRelocFrame < cfg.relocCooldownFrames) {
          S.perfStats.relocCooldownSkips++; return null;
        }
        S.lastRelocFrame = S.framesSeen; S.perfStats.relocCalls++;
      }
      var sub = []; for (var si = 0; si < pts.length; si += 4) sub.push(pts[si]);
      var cx = 0, cy = 0;
      for (var mi = 0; mi < map.xs.length; mi++) { cx += map.xs[mi]; cy += map.ys[mi]; }
      cx /= Math.max(1, map.xs.length); cy /= Math.max(1, map.xs.length);
      var centers = [[S.x, S.y], [cx, cy]];
      var cands = [];
      if (!perfOn) {
        for (var ddeg = -180; ddeg < 180; ddeg += 5) {
          var a = S.dyaw + ddeg*Math.PI/180, c = Math.cos(a), sn = Math.sin(a);
          var rp = sub.map(function(p){return [c*p[0]-sn*p[1], sn*p[0]+c*p[1]];});
          for (var ci = 0; ci < centers.length; ci++) {
            for (var ddx = -cfg.relocTransRad; ddx <= cfg.relocTransRad+1e-6; ddx += cfg.relocTransStep)
              for (var ddy = -cfg.relocTransRad; ddy <= cfg.relocTransRad+1e-6; ddy += cfg.relocTransStep) {
                var tx = centers[ci][0]+ddx, ty = centers[ci][1]+ddy, hit = 0;
                for (var i = 0; i < rp.length; i++)
                  if (hitTest(map, rp[i][0]+tx, rp[i][1]+ty)) hit++;
                cands.push({hit: hit, x: tx, y: ty, a: a});
              }
          }
        }
      } else {
        var candList = [], oi = 0;
        for (var dd2 = -180; dd2 < 180; dd2 += 5)
          for (var ci2 = 0; ci2 < centers.length; ci2++)
            for (var dx2 = -cfg.relocTransRad; dx2 <= cfg.relocTransRad+1e-6; dx2 += cfg.relocTransStep)
              for (var dy2 = -cfg.relocTransRad; dy2 <= cfg.relocTransRad+1e-6; dy2 += cfg.relocTransStep)
                candList.push({ddeg: dd2, ci: ci2, ddx: dx2, ddy: dy2, oi: oi++,
                               pri: Math.abs(dd2)/180 + ci2 + Math.hypot(dx2, dy2)});
        candList.sort(function (p, q) { return p.pri - q.pri; });
        var rpCache = {}, topHits = [];
        var subS = []; for (var ssi = 0; ssi < sub.length; ssi += 4) subS.push(sub[ssi]);
        for (var cci = 0; cci < candList.length; cci++) {
          var cd = candList[cci];
          var rp2 = rpCache[cd.ddeg];
          if (!rp2) {
            var a2 = S.dyaw + cd.ddeg*Math.PI/180, c2 = Math.cos(a2), sn2 = Math.sin(a2);
            rp2 = subS.map(function(p){return [c2*p[0]-sn2*p[1], sn2*p[0]+c2*p[1]];});
            rpCache[cd.ddeg] = rp2;
          }
          var thresh = topHits.length >= 60 ? topHits[59] : -1;
          var tx2 = centers[cd.ci][0]+cd.ddx, ty2 = centers[cd.ci][1]+cd.ddy, hit2 = 0;
          for (var i2 = 0; i2 < rp2.length; i2++) {
            if (hit2 + (rp2.length - i2) < thresh) { hit2 = -1; break; }
            if (hitTest(map, rp2[i2][0]+tx2, rp2[i2][1]+ty2)) hit2++;
          }
          if (hit2 < 0) continue;
          cands.push({hit: hit2, x: tx2, y: ty2, a: S.dyaw + cd.ddeg*Math.PI/180, oi: cd.oi});
          topHits.push(hit2); topHits.sort(function (p, q) { return q - p; });
          if (topHits.length > 60) topHits.length = 60;
        }
        // stage2: rescore top-40 screened candidates on full sub points
        cands.sort(function(p,q){ return q.hit-p.hit || p.oi-q.oi; });
        cands = cands.slice(0, 60);
        for (var rci = 0; rci < cands.length; rci++) {
          var rc = cands[rci], rcc = Math.cos(rc.a), rcs = Math.sin(rc.a), rh = 0;
          for (var ri2 = 0; ri2 < sub.length; ri2++) {
            var wx2 = rcc*sub[ri2][0]-rcs*sub[ri2][1]+rc.x;
            var wy2 = rcs*sub[ri2][0]+rcc*sub[ri2][1]+rc.y;
            if (hitTest(map, wx2, wy2)) rh++;
          }
          rc.hit = rh;
        }
        cands.sort(function(p,q){ return q.hit-p.hit || p.oi-q.oi; });
      }
      if (!perfOn) cands.sort(function(p,q){return q.hit-p.hit;});
      var best = null, maxTry = optOn ? 5 : 4, minRatio = optOn ? 0.72 : 0.7;
      for (var ti = 0; ti < Math.min(maxTry, cands.length); ti++) {
        var cd = cands[ti];
        if (best && cd.hit < best.hit0 * minRatio) break;
        var r = icp(pts, map, cd.x, cd.y, cd.a, 0.60);
        r.hit0 = cd.hit;
        if (!best || (optOn ? (r.inl > best.inl + 0.01 || (Math.abs(r.inl - best.inl) <= 0.01 && r.med < best.med)) : (r.inl > best.inl))) best = r;
      }
      return best;
    }

    function processFrameInner(f, pmClean, esp) {
      var t0 = Date.now();
      S.framesSeen++;
      var fr = deskew(f, pmClean);
      S.tiltDeg = fr.tilt;
      var espDt = (typeof esp === 'number' && S.lastEsp) ? esp - S.lastEsp : 0;
      var espDtUsed = (typeof esp === 'number' && S.lastUsedEsp) ? esp - S.lastUsedEsp : espDt;
      if (typeof esp === 'number') S.lastEsp = esp;
      var hasImuGap = optOn && S.lastUsedPmClean > 0 && S.imuGapAt > S.lastUsedPmClean - 100 && S.imuGapAt <= fr.tEnd + 100;
      if (fr.tilt > cfg.tiltSkipDeg) { S.skipped.tilt++; S.traj.push([S.x,S.y,S.dyaw]); return; }
      if (cfg.v7) {
        // pinch/stall: rotor held -> near-empty ranges or esp frame stall; skip, no map insert
        var ranges0 = (f.frame && f.frame.data && f.frame.data.ranges) || [];
        var valid0 = 0; for (var vi = 0; vi < ranges0.length; vi++) if (ranges0[vi]) valid0++;
        if (valid0 < cfg.pinchValidMin || espDt > cfg.stallEspMs && valid0 < 120) {
          S.skipped.pinch++; S.traj.push([S.x,S.y,S.dyaw]); return;
        }
      }
      var zb = fr.tilt < 15 ? cfg.zFlat : cfg.zTilt;
      var use = []; for (var ui = 0; ui < fr.pts.length; ui++) if (Math.abs(fr.pts[ui][2]) <= zb) use.push(fr.pts[ui]);
      if (use.length < 40) { S.skipped.few++; S.traj.push([S.x,S.y,S.dyaw]); return; }
      var map = mapHash(), wpts;
      if (!optOn) {
        if (map.pts.length >= 80) {
          var r = icp(use, map, S.x, S.y, S.dyaw);
          if (r.inl < 0.55 || espDt > 400) {
            if (espDt > 400) S.gaps++;
            var co = coarse(use, map, S.x, S.y, S.dyaw, espDt > 400 ? 0.8 : 0.35);
            var r2 = icp(use, map, co.x, co.y, co.a, 0.60);
            if (!cfg.v7 || r2.inl >= r.inl) r = r2;
          }
          if (cfg.v7 && S.used >= 8) {
            var jump = Math.hypot(r.x - S.x, r.y - S.y);
            var dyawJump = Math.abs(Math.atan2(Math.sin(r.dyaw - S.dyaw), Math.cos(r.dyaw - S.dyaw)));
            var suspect = r.inl < cfg.suspectInl ||
                          (dyawJump > cfg.dyawGate && r.inl < 0.60) ||
                          S.lostStreak > 0;
            if (suspect) {
              var g = globalReloc(use, map);
              if (g && g.inl >= cfg.relocAcceptInl && g.inl >= r.inl + cfg.relocMargin &&
                  Math.hypot(g.x - S.x, g.y - S.y) <= 2.5) {
                g.reloc = true; r = g; S.relocCount++; S.lostStreak = 0;
              } else if (r.inl < cfg.lostInl && S.used >= 40) {
                // lost: freeze map insertion, keep last pose, retry reloc next frame
                S.skipped.lost++; S.lostStreak++;
                S.traj.push([S.x,S.y,S.dyaw]); return;
              }
            }
          }
          if (r.inl < 0.45 && S.used >= 8) {
            S.skipped.icp++; S.traj.push([S.x,S.y,S.dyaw]); return;
          }
          S.lostStreak = 0;
          if (cfg.v7 && !r.reloc) {
            // pose step clamp: one ICP frame cannot teleport; reloc acceptance is exempt
            var jx = r.x - S.x, jy = r.y - S.y, jl = Math.hypot(jx, jy);
            var da2 = Math.atan2(Math.sin(r.dyaw - S.dyaw), Math.cos(r.dyaw - S.dyaw));
            if (jl > cfg.maxStep || Math.abs(da2) > cfg.maxDyawStep) {
              var sc2 = jl > cfg.maxStep ? cfg.maxStep / jl : 1;
              var nx = S.x + jx * sc2, ny = S.y + jy * sc2;
              var na = S.dyaw + Math.max(-cfg.maxDyawStep, Math.min(cfg.maxDyawStep, da2));
              var cc2 = Math.cos(na), ss2 = Math.sin(na);
              r = {x: nx, y: ny, dyaw: na, inl: r.inl, med: r.med,
                   wpts: use.map(function(p){ return [cc2*p[0]-ss2*p[1]+nx, ss2*p[0]+cc2*p[1]+ny, p[2]]; })};
            }
          }
          S.x = r.x; S.y = r.y; S.dyaw = r.dyaw; S.lastInl = r.inl; S.lastMed = r.med; wpts = r.wpts;
        } else {
          var c0 = Math.cos(S.dyaw), s0 = Math.sin(S.dyaw);
          wpts = use.map(function(p){ return [c0*p[0]-s0*p[1]+S.x, s0*p[0]+c0*p[1]+S.y, p[2]]; });
        }
        var wsc0 = fr.tilt <= 18 ? 1.0 : 0.45; if (cfg.v7 && S.lastInl && S.lastInl < 0.6) wsc0 *= 0.5; if (cfg.v7 && S.gyroMag > cfg.gyroFastDeg) wsc0 *= 0.6;
        rayUpdate(S.x, S.y, wpts, 0.90*wsc0, 0.20*wsc0);
      } else {
        // V7-Opt matching, gap recovery, and kinematic-quality gating
        if (map.pts.length >= 80) {
          var dtSec = Math.max(0.16, espDtUsed / 1000);
          var isEspGap = espDtUsed > 360;
          var isGap = isEspGap || hasImuGap;
          if (espDt > 400) S.gaps++;

          var initX = S.x, initY = S.y;
          if (cfg.velPred && !isGap && dtSec <= 0.36) {
            var pxp = S.vx * dtSec, pyp = S.vy * dtSec;
            var pLen = Math.hypot(pxp, pyp);
            if (pLen > 0.22) { pxp *= 0.22/pLen; pyp *= 0.22/pLen; }
            initX += pxp; initY += pyp;
          }

          var yawPriorW = (!hasImuGap && S.used >= 8) ? cfg.yawPriorW : 0;
          var ro = icp(use, map, initX, initY, S.dyaw, 0.35, S.dyaw, yawPriorW);

          if (hasImuGap && S.used >= 8) {
            if (ro.inl < 0.80 || ro.med > 0.032) {
              var gc1 = gapCoarse(use, map, S.x, S.y, S.dyaw, Math.min(1.6, 0.55 + 0.35 * dtSec), 35, false);
              if (preferGapCand(gc1, ro)) ro = gc1;
            }
            if (ro.inl < 0.78 || ro.med > 0.032) {
              var g1 = globalReloc(use, map);
              if (g1 && g1.inl >= cfg.relocAcceptInl && g1.inl >= ro.inl + 0.08 && Math.hypot(g1.x - S.x, g1.y - S.y) <= 2.5) {
                g1.reloc = true; ro = g1; S.relocCount++; S.lostStreak = 0;
              }
            }
          } else if (isEspGap) {
            if (ro.inl < 0.78 || ro.med > 0.032 || Math.hypot(ro.x - S.x, ro.y - S.y) > 0.30) {
              var rad = Math.min(2.2, 0.55 + 0.45 * dtSec);
              var gc2 = gapCoarse(use, map, S.x, S.y, S.dyaw, rad, 10, true);
              if (preferGapCand(gc2, ro)) ro = gc2;
            }
          } else if (ro.inl < 0.60) {
            var coo = coarse(use, map, S.x, S.y, S.dyaw, 0.35, 10, 5, 0.15);
            var r2o = icp(use, map, coo.x, coo.y, coo.a, 0.40, S.dyaw, yawPriorW * 0.5);
            if (preferGapCand(r2o, ro)) ro = r2o;
          }

          if (S.used >= 8 && !ro.reloc) {
            var dyawJumpO = Math.abs(Math.atan2(Math.sin(ro.dyaw - S.dyaw), Math.cos(ro.dyaw - S.dyaw)));
            var suspectO = ro.inl < cfg.suspectInl || (dyawJumpO > cfg.dyawGate && ro.inl < 0.65) || S.lostStreak > 0;
            if (suspectO) {
              var g2 = globalReloc(use, map);
              if (g2 && g2.inl >= cfg.relocAcceptInl && g2.inl >= ro.inl + cfg.relocMargin &&
                  Math.hypot(g2.x - S.x, g2.y - S.y) <= 2.5) {
                g2.reloc = true; ro = g2; S.relocCount++; S.lostStreak = 0;
              } else if (ro.inl < cfg.lostInl && S.used >= 40) {
                S.skipped.lost++; S.lostStreak++; S.vx *= 0.5; S.vy *= 0.5;
                S.traj.push([S.x,S.y,S.dyaw]); return;
              }
            }
          }

          if (ro.inl < 0.45 && S.used >= 8) {
            S.skipped.icp++; S.vx *= 0.5; S.vy *= 0.5; S.traj.push([S.x,S.y,S.dyaw]); return;
          }

          if (!ro.reloc && S.used >= 25) {
            var jlo = Math.hypot(ro.x - S.x, ro.y - S.y);
            var da2o = Math.abs(Math.atan2(Math.sin(ro.dyaw - S.dyaw), Math.cos(ro.dyaw - S.dyaw)));
            var maxKinStep = Math.min(2.4, cfg.stepBaseM + cfg.maxVelMps * dtSec);
            var maxKinDyaw = hasImuGap ? 0.65 : cfg.dyawBaseRad;
            var highConf = ro.inl >= cfg.highConfInl && ro.med <= cfg.highConfMed;
            if (jlo > maxKinStep && !(highConf && jlo <= maxKinStep * 1.4)) {
              S.skipped.icp++; S.vx *= 0.5; S.vy *= 0.5; S.traj.push([S.x,S.y,S.dyaw]); return;
            }
            if ((jlo > 0.22 || da2o > maxKinDyaw) && !highConf) {
              if (!isGap) {
                var coTight = coarse(use, map, S.x, S.y, S.dyaw, 0.20, 10, 5, 0.10);
                var rTight = icp(use, map, coTight.x, coTight.y, coTight.a, 0.22, S.dyaw, cfg.yawPriorW * 2);
                var jlT = Math.hypot(rTight.x - S.x, rTight.y - S.y);
                var daT = Math.abs(Math.atan2(Math.sin(rTight.dyaw - S.dyaw), Math.cos(rTight.dyaw - S.dyaw)));
                if (jlT <= 0.22 && daT <= maxKinDyaw && rTight.inl >= 0.60 && rTight.med <= 0.045) ro = rTight;
                else { S.skipped.icp++; S.vx *= 0.5; S.vy *= 0.5; S.traj.push([S.x,S.y,S.dyaw]); return; }
              } else { S.skipped.icp++; S.vx *= 0.5; S.vy *= 0.5; S.traj.push([S.x,S.y,S.dyaw]); return; }
            }
          }

          if (!isGap && !ro.reloc && dtSec <= 0.36 && ro.inl >= 0.70) {
            var ivx = (ro.x - S.x) / dtSec, ivy = (ro.y - S.y) / dtSec;
            S.vx = 0.5 * S.vx + 0.5 * ivx;
            S.vy = 0.5 * S.vy + 0.5 * ivy;
          } else { S.vx = 0; S.vy = 0; }

          S.lostStreak = 0;
          S.x = ro.x; S.y = ro.y; S.dyaw = ro.dyaw; S.lastInl = ro.inl; S.lastMed = ro.med; wpts = ro.wpts;
        } else {
          var co0 = Math.cos(S.dyaw), so0 = Math.sin(S.dyaw);
          wpts = use.map(function(p){ return [co0*p[0]-so0*p[1]+S.x, so0*p[0]+co0*p[1]+S.y, p[2]]; });
        }

        if (typeof esp === 'number') S.lastUsedEsp = esp;
        S.lastUsedPmClean = fr.tEnd;

        var wsc = fr.tilt <= 18 ? 1.0 : (fr.tilt <= 30 ? 0.35 : 0.12);
        if (S.used >= 8) {
          if (S.lastMed > cfg.mapInsertMed) wsc *= 0.15;
          else if (S.lastInl < cfg.mapInsertInl) wsc *= (S.used < 35 ? 0.80 : 0.35);
          else if (S.lastInl < 0.78) wsc *= 0.65;
        }
        if (S.gyroMag > cfg.gyroFastDeg) wsc *= 0.35;
        else if (S.gyroMag > 160) wsc *= 0.65;
        rayUpdate(S.x, S.y, wpts, 0.90*wsc, 0.20*wsc);
      }
      if (archOn) recordGraphFrame(use, fr.tilt);
      S.used++;
      for (var wi = 0; wi < wpts.length; wi++) wpts[wi][2] += cfg.sensorZ;
      S.framePts.push(wpts);
      if (S.framePts.length > 400) S.framePts.splice(0, S.framePts.length-400);
      S.traj.push([S.x, S.y, S.dyaw]); if (S.traj.length > 3000) { var nt=[]; for (var ti=0;ti<S.traj.length;ti+=2) nt.push(S.traj[ti]); S.traj=nt; } // 长录制traj抽稀上限
      S.procMs = S.procMs*0.8 + (Date.now()-t0)*0.2;
      // perf: wall interval grows with map size; defer while frame backlog
      var wallEvery = cfg.wallEveryMs * (perfOn && cfg.wallAdaptive ? 1 + S.occSet.size / 4000 : 1);
      if (Date.now() - S.lastWallAt > wallEvery && !S.wallPending &&
          !(perfOn && S.pending.length > 2)) {
        S.lastWallAt = Date.now();
        if (typeof setTimeout !== 'undefined') {
          S.wallPending = true;
          setTimeout(function () { S.wallPending = false; extractWalls(); }, 0);
        } else extractWalls();
      }
    }

    function processFrame(f, pmClean, esp) {
      var usedBefore = S.used;
      processFrameInner(f, pmClean, esp);
      if (cfg.recordLog) {
        var wpts = S.used > usedBefore ? S.framePts[S.framePts.length-1] : [];
        S.frameLog.push({pose:[S.x,S.y,S.dyaw], yawDisp:S.yawDisp, pitch:S.pitch, roll:S.roll,
                         inl:S.lastInl, pts:wpts});
      }
    }

    // --- arch: submap / PoseGraph loop closure ---
    function relPose(a, b) { // b in a frame: [dx, dy, dth]
      var c = Math.cos(-a[2]), sn = Math.sin(-a[2]);
      var dx = b[0]-a[0], dy = b[1]-a[1];
      return [c*dx-sn*dy, sn*dx+c*dy, Math.atan2(Math.sin(b[2]-a[2]), Math.cos(b[2]-a[2]))];
    }
    function recordGraphFrame(use, tilt) {
      if (S.graphFrames.length >= cfg.graphMaxFrames) { S.graphCapped = true; return; }
      var w = tilt <= 18 ? 1.0 : (tilt <= 30 ? 0.35 : 0.12);
      if (S.lastInl && S.lastInl < 0.62) w *= 0.5;
      var gf = {pose: [S.x, S.y, S.dyaw], trajIdx: S.traj.length, w: w,
                pts: use.map(function(q){ return [q[0], q[1], q[2]]; })};
      S.graphFrames.push(gf);
      var last = S.keyframes[S.keyframes.length-1];
      var need = !last || (S.used - last.used >= cfg.kfEveryUsed) ||
        Math.hypot(S.x-last.pose[0], S.y-last.pose[1]) >= cfg.kfDistM ||
        Math.abs(Math.atan2(Math.sin(S.dyaw-last.pose[2]), Math.cos(S.dyaw-last.pose[2]))) >= cfg.kfYawRad;
      if (need) {
        var kf = {pose: gf.pose.slice(), trajIdx: gf.trajIdx, used: S.used,
                  gfIdx: S.graphFrames.length-1,
                  submap: Math.floor(S.keyframes.length / cfg.submapKf),
                  pts: gf.pts.filter(function(_, i){ return i % 2 === 0; })};
        if (last) S.odomEdges.push({a: S.keyframes.length-1, b: S.keyframes.length,
                                    meas: relPose(last.pose, kf.pose), w: cfg.graphOdomW});
        S.keyframes.push(kf);
        S.graphStats.nodes = S.keyframes.length;
        S.graphStats.submaps = kf.submap + 1;
        tryLoopClosure(false); // backend opt runs at flush, frontend stays V8
      }
    }
    function submapMap(kfIdx) {
      if (S.submapCache[kfIdx]) return S.submapCache[kfIdx];
      // occupied-point map built from graph frames around an old keyframe (its submap)
      var cell = 0.12, xsA = [], ysA = [], seen = {};
      var lo = Math.max(0, S.keyframes[kfIdx].gfIdx - cfg.kfEveryUsed*2);
      var hi = Math.min(S.graphFrames.length-1, S.keyframes[kfIdx].gfIdx + cfg.kfEveryUsed*2);
      for (var gi = lo; gi <= hi; gi++) {
        var gf = S.graphFrames[gi], c = Math.cos(gf.pose[2]), sn = Math.sin(gf.pose[2]);
        for (var i = 0; i < gf.pts.length; i += 2) {
          var wx = c*gf.pts[i][0]-sn*gf.pts[i][1]+gf.pose[0];
          var wy = sn*gf.pts[i][0]+c*gf.pts[i][1]+gf.pose[1];
          var key = Math.round(wx/0.03)+','+Math.round(wy/0.03);
          if (seen[key]) continue; seen[key] = 1;
          xsA.push(wx); ysA.push(wy);
        }
      }
      var buckets = new Map();
      for (var j = 0; j < xsA.length; j++) {
        var bk = bucketKey(Math.floor(xsA[j]/cell), Math.floor(ysA[j]/cell));
        var arr = buckets.get(bk); if (!arr) { arr = []; buckets.set(bk, arr); }
        arr.push(j);
      }
      var out = {pts: xsA, xs: new Float32Array(xsA), ys: new Float32Array(ysA),
              ws: new Float32Array(xsA.length).fill(1), buckets: buckets, cell: cell, normalCache: {}};
      S.submapCache[kfIdx] = out;
      return out;
    }
    function tryLoopClosure(force) {
      var n = S.keyframes.length;
      if (n < cfg.loopMinKfGap + 1 || S.graphCapped) return;
      var cur = S.keyframes[n-1];
      if (!force && cur.used < 40) return;
      var candIdx = [];
      for (var ci = 0; ci <= n-1-cfg.loopMinKfGap; ci++) {
        var dd = Math.hypot(cur.pose[0]-S.keyframes[ci].pose[0], cur.pose[1]-S.keyframes[ci].pose[1]);
        if (dd <= cfg.loopMaxDistM) candIdx.push([dd, ci]);
      }
      candIdx.sort(function(a,b){ return a[0]-b[0]; });
      candIdx = candIdx.slice(0, 3).map(function(z){ return z[1]; });
      var best = null;
      for (var cii = 0; cii < candIdx.length; cii++) {
        var i = candIdx[cii];
        var old = S.keyframes[i];
        var dup = S.loopEdges.some(function(e){ return Math.abs(e.a-i) <= 2 && Math.abs(e.b-(n-1)) <= 2; });
        if (dup) continue;
        var map = submapMap(i);
        if (map.pts.length < 80) continue;
        var r = icp(cur.pts, map, cur.pose[0], cur.pose[1], cur.pose[2], 0.60);
        var corr = Math.hypot(r.x-cur.pose[0], r.y-cur.pose[1]);
        var corrA = Math.abs(Math.atan2(Math.sin(r.dyaw-cur.pose[2]), Math.cos(r.dyaw-cur.pose[2])));
        if (r.inl >= cfg.loopAcceptInl && corr <= cfg.loopMaxCorrM && corrA <= cfg.loopMaxCorrRad) {
          if (!best || r.inl > best.r.inl) best = {i: i, r: r, corr: corr};
        }
      }
      if (best) {
        S.loopEdges.push({a: best.i, b: n-1,
          meas: relPose(S.keyframes[best.i].pose, [best.r.x, best.r.y, best.r.dyaw]),
          w: cfg.graphLoopW * best.r.inl, inl: best.r.inl});
        S.graphStats.loops = S.loopEdges.length;
      }
    }
    function graphResiduals(nodes, edges) {
      var out = [];
      edges.forEach(function(e){
        var pred = relPose(nodes[e.a], nodes[e.b]);
        out.push({e: e, r: [e.meas[0]-pred[0], e.meas[1]-pred[1],
          Math.atan2(Math.sin(e.meas[2]-pred[2]), Math.cos(e.meas[2]-pred[2]))]});
      });
      return out;
    }
    function solveDense(A, b) {
      var n = b.length;
      var M = A.map(function(row, i){ return row.concat(b[i]); });
      for (var c = 0; c < n; c++) {
        var piv = c;
        for (var r = c+1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
        if (Math.abs(M[piv][c]) < 1e-12) continue;
        var tmp = M[c]; M[c] = M[piv]; M[piv] = tmp;
        for (var r2 = c+1; r2 < n; r2++) {
          var f = M[r2][c]/M[c][c]; if (!f) continue;
          for (var k = c; k <= n; k++) M[r2][k] -= f*M[c][k];
        }
      }
      var x = new Array(n).fill(0);
      for (var i = n-1; i >= 0; i--) {
        var sum = M[i][n];
        for (var j = i+1; j < n; j++) sum -= M[i][j]*x[j];
        x[i] = Math.abs(M[i][i]) > 1e-12 ? sum/M[i][i] : 0;
      }
      return x;
    }
    function wallQuality() {
      extractWalls(true);
      if (!S.walls.length) return {q: 1e9, len: 0};
      var num = 0, den = 0;
      S.walls.forEach(function(w){ num += w.rms_cm*w.rms_cm*w.length_m; den += w.length_m; });
      return {q: Math.sqrt(num/Math.max(den, 1e-9)) + occupiedPts().length * 0.0005, len: den};
    }
    function optimizeGraph(force) {
      var n = S.keyframes.length;
      if (!S.loopEdges.length || n < 4 || S.graphCapped) return;
      if (!force && n - S.lastOptKf < 12) return;
      S.lastOptKf = n;
      var edges = S.odomEdges.concat(S.loopEdges);
      var nodes = S.keyframes.map(function(k){ return k.pose.slice(); });
      var orig = nodes.map(function(q){ return q.slice(); });
      for (var iter = 0; iter < cfg.graphIters; iter++) {
        var res = graphResiduals(nodes, edges);
        var dim = n*3, H = [], g = new Array(dim).fill(0);
        for (var hi = 0; hi < dim; hi++) H.push(new Array(dim).fill(0));
        function addRes(varIdx, r, w) {
          // numeric Jacobian rows for this residual triple
          var eps = 1e-6, J = [[], [], []];
          varIdx.forEach(function(vi){
            var node = nodes[(vi/3)|0], comp = vi%3, save = node[comp];
            node[comp] = save + eps;
            var rp = graphResiduals(nodes, [resCur.e])[0].r;
            node[comp] = save;
            for (var q = 0; q < 3; q++) J[q].push((rp[q]-r[q])/eps);
          });
          for (var a = 0; a < 3; a++) for (var ii = 0; ii < varIdx.length; ii++) {
            g[varIdx[ii]] += w * J[a][ii] * r[a] * (a === 2 ? 4 : 1);
            for (var jj = 0; jj < varIdx.length; jj++)
              H[varIdx[ii]][varIdx[jj]] += w * J[a][ii] * J[a][jj] * (a === 2 ? 4 : 1);
          }
        }
        var resCur = null;
        res.forEach(function(rr){
          resCur = rr;
          addRes([rr.e.a*3, rr.e.a*3+1, rr.e.a*3+2, rr.e.b*3, rr.e.b*3+1, rr.e.b*3+2], rr.r, rr.e.w);
        });
        // anchor first node
        for (var ai = 0; ai < 3; ai++) { H[ai][ai] += 100; g[ai] += 100*(nodes[0][ai]-orig[0][ai]); }
        for (var di = 0; di < dim; di++) H[di][di] += 1e-6;
        var delta = solveDense(H, g.map(function(v){ return -v; }));
        var maxD = 0;
        for (var ni = 0; ni < n; ni++) for (var ci = 0; ci < 3; ci++) {
          var dv = Math.max(-0.3, Math.min(0.3, delta[ni*3+ci]));
          nodes[ni][ci] += dv; maxD = Math.max(maxD, Math.abs(dv));
        }
        if (maxD < 1e-4) break;
      }
      var maxCorr = 0, maxCorrA = 0;
      nodes.forEach(function(q, i){
        maxCorr = Math.max(maxCorr, Math.hypot(q[0]-orig[i][0], q[1]-orig[i][1]));
        maxCorrA = Math.max(maxCorrA, Math.abs(Math.atan2(Math.sin(q[2]-orig[i][2]), Math.cos(q[2]-orig[i][2]))));
      });
      if (maxCorr < 0.005 && maxCorrA < 0.005) return; // nothing to fix
      if (maxCorr > 1.2) return; // implausible, keep frontend map
      // snapshot for revert-if-worse
      var snap = {grid: S.grid, occSet: S.occSet, missStamp: S.missStamp,
                  traj: S.traj.map(function(q){ return q.slice(); }),
                  x: S.x, y: S.y, dyaw: S.dyaw, framePts: S.framePts,
                  gfPoses: S.graphFrames.map(function(f){ return f.pose.slice(); }),
                  kfPoses: orig, ox: cfg.ox, oy: cfg.oy, W: cfg.W, H: cfg.H};
      var qBefore = wallQuality();
      // interpolate corrections over trajectory / graph frames by trajIdx
      function corrAt(trajIdx) {
        var kfs = S.keyframes;
        if (trajIdx <= kfs[0].trajIdx) return [nodes[0][0]-orig[0][0], nodes[0][1]-orig[0][1], nodes[0][2]-orig[0][2]];
        for (var i = 1; i < kfs.length; i++) {
          if (trajIdx <= kfs[i].trajIdx) {
            var f = (trajIdx-kfs[i-1].trajIdx)/Math.max(1, kfs[i].trajIdx-kfs[i-1].trajIdx);
            return [0,1,2].map(function(c){
              return (nodes[i-1][c]-orig[i-1][c])*(1-f) + (nodes[i][c]-orig[i][c])*f;
            });
          }
        }
        var L = kfs.length-1;
        return [nodes[L][0]-orig[L][0], nodes[L][1]-orig[L][1], nodes[L][2]-orig[L][2]];
      }
      S.traj = S.traj.map(function(q, i){ var c = corrAt(i); return [q[0]+c[0], q[1]+c[1], q[2]+c[2]]; });
      S.graphFrames.forEach(function(f){ var c = corrAt(f.trajIdx);
        f.pose = [f.pose[0]+c[0], f.pose[1]+c[1], f.pose[2]+c[2]]; });
      S.keyframes.forEach(function(k, i){ k.pose = nodes[i].slice(); });
      var lastGf = S.graphFrames[S.graphFrames.length-1];
      if (lastGf) { S.x = lastGf.pose[0]; S.y = lastGf.pose[1]; S.dyaw = lastGf.pose[2]; }
      // rebuild occupancy grid from corrected poses (kills double walls)
      S.grid = new Float32Array(cfg.W*cfg.H);
      S.missStamp = new Int32Array(cfg.W*cfg.H);
      S.occSet = new Set(); S.stampCur = 0; S.mapCache = null; S.mapDirty.clear();
      S.graphFrames.forEach(function(f){
        var c = Math.cos(f.pose[2]), sn = Math.sin(f.pose[2]);
        var wpts = f.pts.map(function(q){ return [c*q[0]-sn*q[1]+f.pose[0], sn*q[0]+c*q[1]+f.pose[1], q[2]]; });
        rayUpdate(f.pose[0], f.pose[1], wpts, 0.90*f.w, 0.20*f.w);
      });
      S.framePts = S.graphFrames.slice(-400).map(function(f){
        var c = Math.cos(f.pose[2]), sn = Math.sin(f.pose[2]);
        return f.pts.map(function(q){ return [c*q[0]-sn*q[1]+f.pose[0], sn*q[0]+c*q[1]+f.pose[1], q[2]+cfg.sensorZ]; });
      });
      var qAfter = wallQuality();
      S.graphStats.optRuns++;
      S.graphStats.maxCorrM = Math.max(S.graphStats.maxCorrM, +maxCorr.toFixed(3));
      S.graphStats.maxCorrDeg = Math.max(S.graphStats.maxCorrDeg, +(maxCorrA*180/Math.PI).toFixed(2));
      if (qAfter.q > qBefore.q - 0.02 || qAfter.len < 0.95*qBefore.len) {
        S.grid = snap.grid; S.occSet = snap.occSet; S.missStamp = snap.missStamp;
        S.traj = snap.traj; S.x = snap.x; S.y = snap.y; S.dyaw = snap.dyaw;
        S.framePts = snap.framePts;
        S.graphFrames.forEach(function(f, i){ f.pose = snap.gfPoses[i]; });
        S.keyframes.forEach(function(k, i){ k.pose = snap.kfPoses[i]; });
        cfg.ox = snap.ox; cfg.oy = snap.oy; cfg.W = snap.W; cfg.H = snap.H;
        S.graphStats.reverted++;
        S.mapCache = null; S.mapDirty.clear();
        extractWalls(true);
      }
    }

    // --- arch: local Manhattan + coverage/closure ---
    function thetaScore(pts, th) {
      var c = Math.cos(th), sn = Math.sin(th), sc = 0;
      var b0 = new Map(), b1 = new Map();
      for (var i = 0; i < pts.length; i++) {
        var k0 = Math.floor((pts[i][0]*c+pts[i][1]*sn)/cfg.res);
        var k1 = Math.floor((-pts[i][0]*sn+pts[i][1]*c)/cfg.res);
        b0.set(k0, (b0.get(k0)||0)+1); b1.set(k1, (b1.get(k1)||0)+1);
      }
      b0.forEach(function(v){ sc += v*v; }); b1.forEach(function(v){ sc += v*v; });
      return sc;
    }
    function bestTheta(pts) {
      var sub = pts.filter(function(_, i){ return i % Math.max(1, Math.floor(pts.length/3000)) === 0; });
      var best = -1, bt = 0;
      for (var deg = -45; deg < 45; deg += 0.5) {
        var sc = thetaScore(sub, deg*Math.PI/180);
        if (sc > best) { best = sc; bt = deg*Math.PI/180; }
      }
      for (var d2 = -0.5; d2 <= 0.51; d2 += 0.1) {
        var th = bt + d2*Math.PI/180, sc2 = thetaScore(sub, th);
        if (sc2 > best) { best = sc2; bt = th; }
      }
      return bt;
    }
    function angDiff90(a, b) { // manhattan axes repeat every 90deg
      var d = Math.abs(a-b) % (Math.PI/2);
      return Math.min(d, Math.PI/2-d);
    }
    function localThetaClusters(worldPts) {
      var tiles = {};
      worldPts.forEach(function(q){
        var key = Math.floor(q[0]/cfg.localTileM)+','+Math.floor(q[1]/cfg.localTileM);
        (tiles[key] = tiles[key] || []).push(q);
      });
      var clusters = [];
      Object.keys(tiles).forEach(function(key){
        var pts = tiles[key];
        if (pts.length < cfg.localThetaMinPts) return;
        var th = bestTheta(pts);
        var found = null;
        clusters.forEach(function(cl){ if (angDiff90(cl.theta, th) < cfg.localThetaMergeDeg*Math.PI/180) found = cl; });
        if (found) { found.pts += pts.length; found.tiles.push(key); }
        else clusters.push({theta: th, pts: pts.length, tiles: [key]});
      });
      clusters.sort(function(a,b){ return b.pts-a.pts; });
      return clusters.slice(0, cfg.localMaxThetas);
    }
    function extractThetaWalls(worldPts, theta) {
      var res = cfg.res;
      var c = Math.cos(-theta), sn = Math.sin(-theta);
      var rot = worldPts.map(function(q){ return [q[0]*c-q[1]*sn, q[0]*sn+q[1]*c]; });
      var minx = 1e9, miny = 1e9;
      rot.forEach(function(q){ minx = Math.min(minx, q[0]); miny = Math.min(miny, q[1]); });
      var cellSet = {};
      rot.forEach(function(q){
        cellSet[Math.floor((q[1]-miny)/res)+','+Math.floor((q[0]-minx)/res)] = 1;
      });
      function bandRuns(transpose) {
        var bridge = Math.max(1, Math.round(0.28/res)), rows = {};
        Object.keys(cellSet).forEach(function(key){
          var parts = key.split(','), yv = +parts[0], xv = +parts[1];
          var r = transpose ? xv : yv, col = transpose ? yv : xv;
          (rows[r] = rows[r] || []).push(col);
        });
        var rowRuns = [];
        Object.keys(rows).forEach(function(r){
          var cols = rows[r].sort(function(a,b){return a-b;}), st = 0;
          for (var i = 1; i <= cols.length; i++) {
            if (i === cols.length || cols[i]-cols[i-1] > bridge+1) {
              var lo = cols[st], hi = cols[i-1], n = i-st;
              if (hi-lo+1 >= 5 && n >= 0.35*(hi-lo+1)) rowRuns.push([+r, lo, hi, n]);
              st = i;
            }
          }
        });
        rowRuns.sort(function(a,b){return b[3]-a[3];});
        var mrows = Math.max(1, Math.round(0.15/res));
        var used = rowRuns.map(function(){return false;}), out = [];
        for (var i = 0; i < rowRuns.length; i++) {
          if (used[i]) continue;
          var grp = [rowRuns[i]]; used[i] = true;
          var changed = true;
          while (changed) {
            changed = false;
            var lo2 = Math.min.apply(null, grp.map(function(z){return z[1];}));
            var hi2 = Math.max.apply(null, grp.map(function(z){return z[2];}));
            var tot0 = grp.reduce(function(a,z){return a+z[3];},0);
            var cy = grp.reduce(function(a,z){return a+z[0]*z[3];},0)/tot0;
            for (var j = 0; j < rowRuns.length; j++) {
              if (used[j] || Math.abs(rowRuns[j][0]-cy) > mrows) continue;
              var ov = Math.min(hi2, rowRuns[j][2]) - Math.max(lo2, rowRuns[j][1]);
              if (ov >= -bridge) { grp.push(rowRuns[j]); used[j] = true; changed = true; }
            }
          }
          var colHits = {};
          grp.forEach(function(g){
            (rows[g[0]]||[]).forEach(function(col){
              if (col >= g[1] && col <= g[2]) colHits[col] = (colHits[col]||0)+1;
            });
          });
          var tot = grp.reduce(function(a,z){return a+z[3];},0);
          var cy2 = grp.reduce(function(a,z){return a+z[0]*z[3];},0)/tot;
          var rms = Math.sqrt(grp.reduce(function(a,z){return a+Math.pow(z[0]-cy2,2)*z[3];},0)/tot)*res*100;
          var scols = Object.keys(colHits).map(Number).sort(function(a,b){return a-b;});
          var st2 = 0;
          for (var k = 1; k <= scols.length; k++) {
            if (k === scols.length || scols[k]-scols[k-1] > bridge+1) {
              var lo3 = scols[st2], hi3 = scols[k-1], len = (hi3-lo3+1)*res;
              if (len >= 0.45) {
                var sup = 0; for (var m = st2; m < k; m++) sup += colHits[scols[m]];
                out.push([(cy2+0.5)*res, lo3*res, (hi3+1)*res, rms, sup]);
              }
              st2 = k;
            }
          }
        }
        return out;
      }
      var segs = [];
      bandRuns(false).forEach(function(r){ segs.push([minx+r[1], miny+r[0], minx+r[2], miny+r[0], r[3], r[4]]); });
      bandRuns(true).forEach(function(r){ segs.push([minx+r[0], miny+r[1], minx+r[0], miny+r[2], r[3], r[4]]); });
      var c2 = Math.cos(theta), s2 = Math.sin(theta);
      return segs.map(function(z){
        var p1 = [z[0]*c2-z[1]*s2, z[0]*s2+z[1]*c2];
        var p2 = [z[2]*c2-z[3]*s2, z[2]*s2+z[3]*c2];
        return {start: p1, end: p2, length_m: Math.hypot(p2[0]-p1[0], p2[1]-p1[1]),
                rms_cm: z[4], support_pts: z[5], theta_deg: theta*180/Math.PI};
      }).filter(function(w){ return w.length_m >= 0.45; });
    }
    function applyLocalManhattan(occRel) {
      var world = occRel.map(function(q){ return [q[0]+cfg.ox, q[1]+cfg.oy]; });
      var clusters = localThetaClusters(world);
      S.localThetas = clusters.map(function(cl){
        return {theta_deg: +(cl.theta*180/Math.PI).toFixed(2), pts: cl.pts, tiles: cl.tiles.length};
      });
      if (clusters.length < 2) return;
      var spread = 0;
      clusters.forEach(function(cl){ spread = Math.max(spread, angDiff90(cl.theta, clusters[0].theta)); });
      if (spread < cfg.localThetaMergeDeg*Math.PI/180) return; // single manhattan frame: keep V8 walls
      // tile -> cluster theta lookup
      var tileTheta = {};
      clusters.forEach(function(cl){ cl.tiles.forEach(function(t){ tileTheta[t] = cl.theta; }); });
      var all = [];
      clusters.forEach(function(cl){
        extractThetaWalls(world, cl.theta).forEach(function(w){
          var mx = (w.start[0]+w.end[0])/2, my = (w.start[1]+w.end[1])/2;
          var key = Math.floor(mx/cfg.localTileM)+','+Math.floor(my/cfg.localTileM);
          var tt = tileTheta[key];
          if (tt === undefined || angDiff90(tt, cl.theta) < cfg.localThetaMergeDeg*Math.PI/180) all.push(w);
        });
      });
      // dedupe near-identical segments, keep longer
      all.sort(function(a,b){ return b.length_m-a.length_m; });
      var kept = [];
      all.forEach(function(w){
        var dup = kept.some(function(k){
          var d1 = Math.hypot(w.start[0]-k.start[0], w.start[1]-k.start[1]) +
                   Math.hypot(w.end[0]-k.end[0], w.end[1]-k.end[1]);
          var d2 = Math.hypot(w.start[0]-k.end[0], w.start[1]-k.end[1]) +
                   Math.hypot(w.end[0]-k.start[0], w.end[1]-k.start[1]);
          return Math.min(d1, d2) < 0.30;
        });
        if (!dup) kept.push(w);
      });
      var oldLen = S.walls.reduce(function(a,w){ return a+w.length_m; }, 0);
      var newLen = kept.reduce(function(a,w){ return a+w.length_m; }, 0);
      if (kept.length >= 3 && newLen >= 0.7*oldLen) {
        S.walls = kept;
        S.walls.forEach(function(w,i){ w.id = 'W'+(i+1); });
      }
    }
    function computeCoverage() {
      var walls = S.walls || [];
      if (!walls.length) { S.coverage = {closed:false, rooms:[], gaps:[], coverageRatio:0}; return; }
      function distPtSeg(p, a, b) {
        var dx = b[0]-a[0], dy = b[1]-a[1], l2 = dx*dx+dy*dy || 1e-9;
        var u = Math.max(0, Math.min(1, ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/l2));
        return Math.hypot(p[0]-(a[0]+u*dx), p[1]-(a[1]+u*dy));
      }
      // endpoints not touching another wall = open ends; pair nearest open ends as gaps
      var ends = [];
      walls.forEach(function(w, wi){
        [w.start, w.end].forEach(function(p){
          var touch = walls.some(function(o, oi){ return oi !== wi && distPtSeg(p, o.start, o.end) <= cfg.closeSnapM; });
          if (!touch) ends.push({p: p, wi: wi, used: false});
        });
      });
      var gaps = [];
      ends.forEach(function(e){
        if (e.used) return;
        var best = null, bd = 1e9;
        ends.forEach(function(o){
          if (o === e || o.used || o.wi === e.wi) return;
          var d = Math.hypot(e.p[0]-o.p[0], e.p[1]-o.p[1]);
          if (d < bd) { bd = d; best = o; }
        });
        if (best && bd >= cfg.gapMinM && bd <= cfg.gapMaxM) {
          e.used = true; best.used = true;
          gaps.push({a: e.p, b: best.p, len_m: +bd.toFixed(2)});
        }
      });
      ends.forEach(function(e){
        if (!e.used) gaps.push({a: e.p, b: e.p, len_m: 0, openEnd: true});
      });
      // closed rooms: cycles in endpoint-snapped wall graph
      var nodes = [], adj = [];
      function nodeId(p) {
        for (var i = 0; i < nodes.length; i++)
          if (Math.hypot(nodes[i][0]-p[0], nodes[i][1]-p[1]) <= cfg.closeSnapM) return i;
        nodes.push(p); adj.push([]);
        return nodes.length-1;
      }
      walls.forEach(function(w){
        var a = nodeId(w.start), b = nodeId(w.end);
        if (a !== b) { adj[a].push(b); adj[b].push(a); }
      });
      var rooms = [], seenCycle = {};
      function dfs(start, cur, prev, path) {
        if (path.length > 12 || rooms.length >= 8) return;
        adj[cur].forEach(function(nb){
          if (nb === start && path.length >= 3) {
            var key = path.slice().sort(function(x,y){return x-y;}).join(',');
            if (seenCycle[key]) return; seenCycle[key] = 1;
            var poly = path.map(function(id){ return nodes[id]; });
            var area = 0, per = 0;
            for (var i = 0; i < poly.length; i++) {
              var p1 = poly[i], p2 = poly[(i+1)%poly.length];
              area += p1[0]*p2[1]-p2[0]*p1[1];
              per += Math.hypot(p2[0]-p1[0], p2[1]-p1[1]);
            }
            area = Math.abs(area)/2;
            if (area >= cfg.roomMinAreaM2)
              rooms.push({polygon: poly, area_m2: +area.toFixed(2), perimeter_m: +per.toFixed(2)});
          } else if (nb !== prev && path.indexOf(nb) < 0) {
            dfs(start, nb, cur, path.concat(nb));
          }
        });
      }
      for (var si = 0; si < nodes.length; si++) dfs(si, si, -1, [si]);
      var totLen = walls.reduce(function(a,w){ return a+w.length_m; }, 0);
      var gapLen = gaps.reduce(function(a,g){ return a+g.len_m; }, 0);
      S.coverage = {
        closed: rooms.length > 0 && gaps.length === 0,
        rooms: rooms, gaps: gaps,
        coverageRatio: totLen+gapLen > 0 ? +(totLen/(totLen+gapLen)).toFixed(3) : 0
      };
    }
    function extractWalls(force) { var wallT0 = Date.now();
      // perf: skip re-extract when occupied map barely grew (burst frames
      // mostly re-see known walls); flush() forces.
      if (perfOn && !force && S.lastWallOcc > 0 &&
          Math.abs(S.occSet.size - S.lastWallOcc) < Math.max(20, S.lastWallOcc * cfg.wallMinOccDeltaRatio)) {
        S.perfStats.wallSkips++; return;
      }
      S.lastWallOcc = S.occSet.size; S.perfStats.wallExtracts++;
      var res = cfg.res, occ = [], useWallOpt = optOn && cfg.wallOpt;
      S.occSet.forEach(function (idx) {
        var g = S.grid[idx];
        if (g <= cfg.occThr) return;
        var ix = idx % cfg.W, iy = (idx / cfg.W) | 0, nb = 0;
        for (var dy = -1; dy <= 1; dy++) for (var dx = -1; dx <= 1; dx++) {
          var jx = ix+dx, jy = iy+dy;
          if (jx>=0 && jx<cfg.W && jy>=0 && jy<cfg.H && S.grid[jy*cfg.W+jx] > cfg.occThr) nb++;
        }
        if (nb >= 2) occ.push([(ix+0.5)*res, (iy+0.5)*res, g - cfg.occThr]);
      });
      if (occ.length < 50) { S.walls = []; S.wallMs = Date.now()-wallT0; return; }
      var sub = occ.filter(function(_,i){ return i % Math.max(1, Math.floor(occ.length/4000)) === 0; });
      function score(th) {
        var c = Math.cos(th), sn = Math.sin(th), sc = 0;
        if (archOn) {
          var m0 = new Map(), m1 = new Map();
          for (var i3 = 0; i3 < sub.length; i3++) {
            var p3 = sub[i3], w3 = useWallOpt ? Math.min(4, p3[2]) : 1;
            var k0 = Math.floor((p3[0]*c+p3[1]*sn)/res), k1 = Math.floor((-p3[0]*sn+p3[1]*c)/res);
            m0.set(k0, (m0.get(k0)||0)+w3); m1.set(k1, (m1.get(k1)||0)+w3);
          }
          m0.forEach(function(v){ sc += v*v; }); m1.forEach(function(v){ sc += v*v; });
          return sc;
        }
        var b0 = useWallOpt ? new Float32Array(2048) : new Int32Array(2048);
        var b1 = useWallOpt ? new Float32Array(2048) : new Int32Array(2048);
        for (var i = 0; i < sub.length; i++) {
          var p = sub[i], w = useWallOpt ? Math.min(4, p[2]) : 1;
          b0[Math.floor((p[0]*c+p[1]*sn)/res)+1024] += w;
          b1[Math.floor((-p[0]*sn+p[1]*c)/res)+1024] += w;
        }
        for (var j = 0; j < 2048; j++) sc += b0[j]*b0[j] + b1[j]*b1[j];
        return sc;
      }
      var bestSc = -1, bestTh = 0, deg;
      for (deg = -45; deg < 45; deg += 0.5) {
        var sc1 = score(deg*Math.PI/180);
        if (sc1 > bestSc) { bestSc = sc1; bestTh = deg*Math.PI/180; }
      }
      for (deg = -0.5; deg <= 0.51; deg += 0.1) {
        var th = bestTh + deg*Math.PI/180, sc2 = score(th);
        if (sc2 > bestSc) { bestSc = sc2; bestTh = th; }
      }
      S.theta0 = bestTh*180/Math.PI;
      var c = Math.cos(-bestTh), s = Math.sin(-bestTh);
      var rot = occ.map(function(p){ return [p[0]*c-p[1]*s, p[0]*s+p[1]*c, p[2]]; });
      var minx = 1e9, miny = 1e9;
      for (var ri = 0; ri < rot.length; ri++) { if (rot[ri][0] < minx) minx = rot[ri][0]; if (rot[ri][1] < miny) miny = rot[ri][1]; }
      var segs = [];
      if (!useWallOpt) {
        var cellSet = {};
        rot.forEach(function(p){
          cellSet[Math.floor((p[1]-miny)/res)+','+Math.floor((p[0]-minx)/res)] = 1;
        });
        function bandRuns0(transpose) {
          var bridge = Math.max(1, Math.round(0.28/res)), rows = {};
          Object.keys(cellSet).forEach(function(key){
            var parts = key.split(','), yv = +parts[0], xv = +parts[1];
            var r = transpose ? xv : yv, col = transpose ? yv : xv;
            (rows[r] = rows[r] || []).push(col);
          });
          var rowRuns = [];
          Object.keys(rows).forEach(function(r){
            var cols = rows[r].sort(function(a,b){return a-b;}), st = 0;
            for (var i = 1; i <= cols.length; i++) {
              if (i === cols.length || cols[i]-cols[i-1] > bridge+1) {
                var lo = cols[st], hi = cols[i-1], n = i-st;
                if (hi-lo+1 >= 5 && n >= 0.35*(hi-lo+1)) rowRuns.push([+r, lo, hi, n]);
                st = i;
              }
            }
          });
          rowRuns.sort(function(a,b){return b[3]-a[3];});
          var mrows = Math.max(1, Math.round(0.18/res));
          var used = rowRuns.map(function(){return false;}), out = [];
          for (var i = 0; i < rowRuns.length; i++) {
            if (used[i]) continue;
            var grp = [rowRuns[i]]; used[i] = true;
            var changed = true;
            while (changed) {
              changed = false;
              var lo2 = Math.min.apply(null, grp.map(function(z){return z[1];}));
              var hi2 = Math.max.apply(null, grp.map(function(z){return z[2];}));
              var tot0 = grp.reduce(function(a,z){return a+z[3];},0);
              var cy = grp.reduce(function(a,z){return a+z[0]*z[3];},0)/tot0;
              for (var j = 0; j < rowRuns.length; j++) {
                if (used[j] || Math.abs(rowRuns[j][0]-cy) > mrows) continue;
                var ov = Math.min(hi2, rowRuns[j][2]) - Math.max(lo2, rowRuns[j][1]);
                if (ov >= -bridge) { grp.push(rowRuns[j]); used[j] = true; changed = true; }
              }
            }
            var colHits = {};
            grp.forEach(function(g){
              (rows[g[0]]||[]).forEach(function(col){
                if (col >= g[1] && col <= g[2]) colHits[col] = (colHits[col]||0)+1;
              });
            });
            var tot = grp.reduce(function(a,z){return a+z[3];},0);
            var cy2 = grp.reduce(function(a,z){return a+z[0]*z[3];},0)/tot;
            var rms = Math.sqrt(grp.reduce(function(a,z){return a+Math.pow(z[0]-cy2,2)*z[3];},0)/tot)*res*100;
            var scols = Object.keys(colHits).map(Number).sort(function(a,b){return a-b;});
            var st2 = 0;
            for (var k = 1; k <= scols.length; k++) {
              if (k === scols.length || scols[k]-scols[k-1] > bridge+1) {
                var lo3 = scols[st2], hi3 = scols[k-1], len = (hi3-lo3+1)*res;
                if (len >= 0.45) {
                  var sup = 0; for (var m = st2; m < k; m++) sup += colHits[scols[m]];
                  out.push([(cy2+0.5)*res, lo3*res, (hi3+1)*res, rms, sup]);
                }
                st2 = k;
              }
            }
          }
          return out;
        }
        bandRuns0(false).forEach(function(r){ segs.push([minx+r[1], miny+r[0], minx+r[2], miny+r[0], true, r[3], r[4]]); });
        bandRuns0(true).forEach(function(r){ segs.push([minx+r[0], miny+r[1], minx+r[0], miny+r[2], false, r[3], r[4]]); });
      } else {
        var cellW = {};
        for (var ci = 0; ci < rot.length; ci++) {
          var rp = rot[ci], ck = Math.floor((rp[1]-miny)/res)+','+Math.floor((rp[0]-minx)/res);
          cellW[ck] = Math.max(cellW[ck] || 0, Math.min(6, rp[2]));
        }
        function bandRunsOpt(transpose) {
          var bridge = Math.max(1, Math.round(0.28/res)), rows = {};
          Object.keys(cellW).forEach(function(key){
            var parts = key.split(','), yv = +parts[0], xv = +parts[1];
            var r = transpose ? xv : yv, col = transpose ? yv : xv;
            (rows[r] = rows[r] || []).push([col, cellW[key]]);
          });
          var rowRuns = [];
          Object.keys(rows).forEach(function(r){
            var arr = rows[r].sort(function(a,b){return a[0]-b[0];}), st = 0;
            for (var i = 1; i <= arr.length; i++) {
              if (i === arr.length || arr[i][0]-arr[i-1][0] > bridge+1) {
                var lo = arr[st][0], hi = arr[i-1][0], n = i-st;
                if (hi-lo+1 >= 5 && n >= 0.35*(hi-lo+1)) {
                  var wt = 0; for (var u = st; u < i; u++) wt += arr[u][1];
                  rowRuns.push([+r, lo, hi, n, wt]);
                }
                st = i;
              }
            }
          });
          rowRuns.sort(function(a,b){return b[4]-a[4];});
          var mrows = Math.max(1, Math.round(cfg.wallBandM/res));
          var coreRows = Math.max(1, Math.round(cfg.wallCoreM/res));
          var used = rowRuns.map(function(){return false;}), out = [];
          for (var i = 0; i < rowRuns.length; i++) {
            if (used[i]) continue;
            var grp = [rowRuns[i]]; used[i] = true;
            var changed = true;
            while (changed) {
              changed = false;
              var lo2 = 1e9, hi2 = -1e9, tot0 = 0, cyNum = 0;
              for (var zi = 0; zi < grp.length; zi++) {
                var z = grp[zi];
                if (z[1]<lo2) lo2=z[1]; if (z[2]>hi2) hi2=z[2]; tot0 += z[4]; cyNum += z[0]*z[4];
              }
              var cy = cyNum / Math.max(1e-6, tot0);
              for (var j = 0; j < rowRuns.length; j++) {
                if (used[j] || Math.abs(rowRuns[j][0]-cy) > mrows) continue;
                var ov = Math.min(hi2, rowRuns[j][2]) - Math.max(lo2, rowRuns[j][1]);
                if (ov >= -bridge) { grp.push(rowRuns[j]); used[j] = true; changed = true; }
              }
            }
            var rowWt = {}, peakR = grp[0][0], peakW = -1;
            for (var gi = 0; gi < grp.length; gi++) {
              var g0 = grp[gi];
              rowWt[g0[0]] = (rowWt[g0[0]] || 0) + g0[4];
              if (rowWt[g0[0]] > peakW) { peakW = rowWt[g0[0]]; peakR = g0[0]; }
            }
            var coreW = 0, coreR = 0, coreR2 = 0, colHits = {};
            for (var gi2 = 0; gi2 < grp.length; gi2++) {
              var g1 = grp[gi2];
              if (Math.abs(g1[0] - peakR) > coreRows) continue;
              var rArr = rows[g1[0]] || [];
              for (var ai = 0; ai < rArr.length; ai++) {
                var cw = rArr[ai];
                if (cw[0] >= g1[1] && cw[0] <= g1[2]) {
                  colHits[cw[0]] = (colHits[cw[0]] || 0) + 1;
                  coreW += cw[1]; coreR += g1[0]*cw[1];
                }
              }
            }
            if (coreW < 1e-6) continue;
            var cy2 = coreR / coreW;
            for (var gi3 = 0; gi3 < grp.length; gi3++) {
              var g2 = grp[gi3];
              if (Math.abs(g2[0] - peakR) > coreRows) continue;
              var rArr2 = rows[g2[0]] || [];
              for (var ai2 = 0; ai2 < rArr2.length; ai2++) {
                var cw2 = rArr2[ai2];
                if (cw2[0] >= g2[1] && cw2[0] <= g2[2]) coreR2 += Math.pow(g2[0] - cy2, 2) * cw2[1];
              }
            }
            var rms = Math.sqrt(coreR2 / coreW) * res * 100;
            var scols = Object.keys(colHits).map(Number).sort(function(a,b){return a-b;});
            var st2 = 0;
            for (var k = 1; k <= scols.length; k++) {
              if (k === scols.length || scols[k]-scols[k-1] > bridge+1) {
                var lo3 = scols[st2], hi3 = scols[k-1], len = (hi3-lo3+1)*res;
                if (len >= cfg.wallMinLen) {
                  var sup = 0; for (var m = st2; m < k; m++) sup += colHits[scols[m]];
                  out.push([(cy2+0.5)*res, lo3*res, (hi3+1)*res, rms, sup, coreW]);
                }
                st2 = k;
              }
            }
          }
          return out;
        }
        bandRunsOpt(false).forEach(function(r){ segs.push([minx+r[1], miny+r[0], minx+r[2], miny+r[0], true, r[3], r[4], r[5]]); });
        bandRunsOpt(true).forEach(function(r){ segs.push([minx+r[0], miny+r[1], minx+r[0], miny+r[2], false, r[3], r[4], r[5]]); });
        // Collinear segment merge
        var merged = true;
        while (merged) {
          merged = false;
          for (var i1 = 0; i1 < segs.length && !merged; i1++) {
            for (var j1 = i1 + 1; j1 < segs.length && !merged; j1++) {
              var sa = segs[i1], sb = segs[j1];
              if (sa[4] !== sb[4]) continue;
              var horiz = sa[4], pa = horiz ? sa[1] : sa[0], pb = horiz ? sb[1] : sb[0];
              if (Math.abs(pa - pb) > cfg.wallMergePerp) continue;
              var alo = horiz ? sa[0] : sa[1], ahi = horiz ? sa[2] : sa[3];
              var blo = horiz ? sb[0] : sb[1], bhi = horiz ? sb[2] : sb[3];
              if (Math.max(alo, blo) - Math.min(ahi, bhi) <= cfg.wallMergeGap) {
                var wTot = sa[6] + sb[6], pNew = (pa*sa[6]+pb*sb[6])/Math.max(1,wTot);
                var rmsNew = Math.sqrt((sa[5]*sa[5]*sa[6] + sb[5]*sb[5]*sb[6])/Math.max(1,wTot));
                segs[i1] = horiz ? [Math.min(alo,blo), pNew, Math.max(ahi,bhi), pNew, true, rmsNew, wTot, sa[7]+sb[7]]
                                 : [pNew, Math.min(alo,blo), pNew, Math.max(ahi,bhi), false, rmsNew, wTot, sa[7]+sb[7]];
                segs.splice(j1, 1); merged = true;
              }
            }
          }
        }
        // Parallel ghost wall suppression
        segs.sort(function(a,b){ return b[6] - a[6]; });
        var keep = segs.map(function(){ return true; });
        for (var i2 = 0; i2 < segs.length; i2++) {
          if (!keep[i2]) continue;
          var ka = segs[i2], kh = ka[4], kpa = kh ? ka[1] : ka[0], kalo = kh ? ka[0] : ka[1], kahi = kh ? ka[2] : ka[3];
          for (var j2 = i2 + 1; j2 < segs.length; j2++) {
            if (!keep[j2] || segs[j2][4] !== kh) continue;
            var kb = segs[j2], kpb = kh ? kb[1] : kb[0], kblo = kh ? kb[0] : kb[1], kbhi = kh ? kb[2] : kb[3];
            if (Math.abs(kpa - kpb) > cfg.wallDupPerp) continue;
            if (Math.min(kahi, kbhi) - Math.max(kalo, kblo) > 0.5*(kbhi-kblo) && kb[6] < 0.55*ka[6]) keep[j2] = false;
          }
        }
        segs = segs.filter(function(_, idx){ return keep[idx]; });
      }
      // corner snap / overhang trim
      segs.forEach(function(a){
        segs.forEach(function(b){
          if (a[4] === b[4]) return;
          var ix = a[4] ? b[0] : a[0];
          var iy = a[4] ? a[1] : b[1];
          var along = a[4] ? ix : iy;
          var lo = a[4] ? a[0] : a[1], hi = a[4] ? a[2] : a[3];
          var blo = b[4] ? b[0] : b[1], bhi = b[4] ? b[2] : b[3];
          var cross = a[4] ? iy : ix;
          if (!(blo-0.30 <= cross && cross <= bhi+0.30)) return;
          if (lo-0.30 <= along && along <= lo+0.30 && along < hi-0.27) { if (a[4]) a[0]=ix; else a[1]=iy; }
          else if (hi-0.30 <= along && along <= hi+0.30 && along > lo+0.27) { if (a[4]) a[2]=ix; else a[3]=iy; }
        });
      });
      if (useWallOpt) {
        segs = segs.filter(function(z){
          var len = Math.hypot(z[2]-z[0], z[3]-z[1]);
          return len >= cfg.wallMinLen && !(len < 0.85 && z[6] < cfg.wallMinSupport);
        });
      } else {
        segs = segs.filter(function(z){ return Math.hypot(z[2]-z[0], z[3]-z[1]) >= 0.45; });
      }
      var c2 = Math.cos(bestTh), s2 = Math.sin(bestTh);
      function back(x, y) { return [cfg.ox + x*c2 - y*s2, cfg.oy + x*s2 + y*c2]; }
      S.walls = segs.map(function(z){
        var p1 = back(z[0], z[1]), p2 = back(z[2], z[3]);
        return {start:p1, end:p2, length_m: Math.hypot(p2[0]-p1[0], p2[1]-p1[1]),
                rms_cm: z[5], support_pts: z[6]};
      }).sort(function(a,b){return b.length_m-a.length_m;});
      S.walls.forEach(function(w,i){ w.id = 'W'+(i+1); });
      if (archOn) { applyLocalManhattan(occ); computeCoverage(); S.mapBounds = mapBoundsNow(); }
      S.wallMs = Date.now()-wallT0;
    }

    function occupiedPts() {
      var pts = [];
      S.occSet.forEach(function (idx) {
        if (S.grid[idx] > cfg.occThr) {
          var ix = idx % cfg.W, iy = (idx / cfg.W) | 0;
          pts.push([cfg.ox+(ix+0.5)*cfg.res, cfg.oy+(iy+0.5)*cfg.res]);
        }
      });
      return pts;
    }

    return {
      reset: reset, feedImu: feedImu, feedFrame: feedFrame, flush: flush,
      extractWalls: extractWalls, occupiedPts: occupiedPts,
      state: function(){ return S; }, cfg: cfg,
      archTest: cfg.archTest ? {ensureBounds: ensureBounds, localThetaClusters: localThetaClusters,
        extractThetaWalls: extractThetaWalls, computeCoverage: computeCoverage,
        refineP2L: refineP2L, mapHash: mapHash} : null
    };
  }
  function createV8Live(cfgIn) {
    var c = {v7: true, v8: true, arch: true, perf: true};
    if (cfgIn) for (var k in cfgIn) c[k] = cfgIn[k];
    return createV6Live(c);
  }
  root.createV6Live = createV6Live; root.createV7Live = createV6Live; root.createV8Live = createV8Live;
  if (typeof module !== 'undefined' && module.exports) module.exports = {createV6Live: createV6Live, createV7Live: createV6Live, createV8Live: createV8Live};
})(typeof window !== 'undefined' ? window : globalThis);


