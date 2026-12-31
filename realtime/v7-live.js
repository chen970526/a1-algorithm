// A1 V7 realtime: V6 core + lost-freeze + global relocalization (dyaw +-180) + pinch/stall skip + stale-queue drop.
// cfg.v7=false reproduces V6 exactly (switch back).
// (mapHash/occupiedPts/extractWalls iterate occupied cells, clamp touches only updated cells)
// Config-driven, reusable: createV6Live(cfg) -> {reset, feedImu, feedFrame, flush, state}
// Offline V6 differences (realtime): bias from still-detection instead of quietest-window,
// deskew fixed reverse/offset (verified on imu-5) instead of auto sweep, walls periodic.
(function (root) {
  'use strict';
  var DEF = {
    res: 0.03, ox: -9, oy: -9, W: 600, H: 600,
    alpha: 0.015, deskewReverse: true, deskewOffsetMs: 60, scanPeriodMs: 163,
    zFlat: 0.35, zTilt: 0.22, tiltSkipDeg: 50, minRange: 0.15, maxRange: 8,
    occThr: 1.8, mapThr: 1.2, sensorZ: 1.7, wallEveryMs: 2000,
    v7: true, lostInl: 0.40, suspectInl: 0.45, jumpGate: 0.55, dyawGate: 0.60,
    relocAcceptInl: 0.70, relocMargin: 0.20, relocTransRad: 1.6, relocTransStep: 0.4,
    pinchValidMin: 40, maxStep: 0.30, maxDyawStep: 0.30, stallEspMs: 900, gyroFastDeg: 260, dropStaleMs: 0, maxPending: 8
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
    var S;
    function reset() {
      S = {
        q: null, upSign: 0, gRef: 9.8, bias: [0,0,0], biasN: 0, stillMs: 0,
        lastMono: 0, imuBuf: [], // {mono,q}
        x: 0, y: 0, dyaw: 0, traj: [], framePts: [], walls: [], doorways: [], theta0: 0,
        grid: new Float32Array(cfg.W * cfg.H),
        used: 0, skipped: {tilt:0, few:0, icp:0, lost:0, pinch:0, stale:0}, gaps: 0, relocCount: 0, lostStreak: 0, frameLog: [], gyroMag: 0, lastRanges: null, lastEsp: 0, espOffset: null,
        pending: [], lastInl: 0, lastMed: 0, tiltDeg: 0, yawDisp: 0, pitch: 0, roll: 0,
        lastWallAt: 0, wallPending: false, framesSeen: 0, procMs: 0, occSet: new Set(), wallMs: 0, missStamp: new Int32Array(cfg.W*cfg.H), stampCur: 0
      };
    }
    reset();

    function feedImu(list) {
      for (var i = 0; i < list.length; i++) {
        var r = list[i], gyro = r.gyro, acc = r.acc;
        var an = Math.hypot(acc[0], acc[1], acc[2]) || 9.8;
        if (!S.q) {
          S.upSign = acc[2] < 0 ? -1 : 1;
          var up0 = [S.upSign*acc[0]/an, S.upSign*acc[1]/an, S.upSign*acc[2]/an];
          S.q = qAlign(up0, [0,0,1]); S.gRef = an; S.lastMono = r.mono;
          S.imuBuf.push({mono: r.mono, q: S.q.slice()});
          continue;
        }
        var dt = (r.mono - S.lastMono) / 1000;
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
      if (cfg.v7 && cfg.dropStaleMs > 0) {
        // queue backlog: drop stale frames, keep newest (raw export is stored by page separately)
        while (S.pending.length > 1 && S.lastMono && S.pending[0].phone_mono < S.lastMono - cfg.dropStaleMs) {
          S.pending.shift(); S.skipped.stale++;
        }
        while (S.pending.length > cfg.maxPending) { S.pending.shift(); S.skipped.stale++; }
      }
      drainPending(false);
    }
    function flush() { drainPending(true); extractWalls(); }
    function drainPending(force) {
      while (S.pending.length) {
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
        var tEnd = pmClean + cfg.deskewOffsetMs;
        if (!force && S.lastMono && S.lastMono < tEnd && S.pending.length < 4) break; // wait IMU catch up
        S.pending.shift();
        processFrame(f, pmClean, esp);
      }
    }

    function deskew(f, pmClean) {
      var ranges = (f.frame && f.frame.data && f.frame.data.ranges) || [];
      var n = ranges.length, tEnd = pmClean + cfg.deskewOffsetMs;
      var Rref = qmat(quatAt(tEnd));
      var tilt = Math.acos(Math.min(1, Math.abs(Rref[2][2]))) * 180/Math.PI;
      var pts = [];
      for (var k = 0; k < n; k++) {
        var v = ranges[k];
        if (!v || !(v > cfg.minRange && v < cfg.maxRange)) continue;
        var kk = cfg.deskewReverse ? (n - 1 - k) : k;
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
      return {pts: pts, tilt: tilt};
    }

    function mapHash() {
      var cell = 0.12, pxs = [], pys = [];
      S.occSet.forEach(function (idx) {
        if (S.grid[idx] <= cfg.mapThr) return;
        var ix = idx % cfg.W, iy = (idx / cfg.W) | 0;
        pxs.push(cfg.ox + (ix+0.5)*cfg.res); pys.push(cfg.oy + (iy+0.5)*cfg.res);
      });
      var n = pxs.length;
      var xs = new Float32Array(n), ys = new Float32Array(n);
      var NB = 256, counts = new Int32Array(NB*NB);
      for (var i = 0; i < n; i++) {
        xs[i] = pxs[i]; ys[i] = pys[i];
        counts[(Math.floor(pys[i]/cell)+128)*NB + (Math.floor(pxs[i]/cell)+128)]++;
      }
      var starts = new Int32Array(NB*NB+1);
      for (var b = 0; b < NB*NB; b++) starts[b+1] = starts[b] + counts[b];
      var order = new Int32Array(n), cursor = starts.slice(0, NB*NB);
      for (var j = 0; j < n; j++) {
        var bk = (Math.floor(pys[j]/cell)+128)*NB + (Math.floor(pxs[j]/cell)+128);
        order[cursor[bk]++] = j;
      }
      return {pts: pxs, xs: xs, ys: ys, starts: starts, order: order, NB: NB, cell: cell};
    }
    function nn(map, x, y, maxD) {
      var cell = map.cell, cx = Math.floor(x/cell), cy = Math.floor(y/cell);
      var best = -1, bestD2 = maxD*maxD, ringMax = Math.ceil(maxD/cell);
      for (var ring = 0; ring <= ringMax; ring++) {
        for (var dx = -ring; dx <= ring; dx++) for (var dy = -ring; dy <= ring; dy++) {
          if (Math.max(Math.abs(dx), Math.abs(dy)) !== ring) continue;
          var bk = (cy+dy+128)*map.NB + (cx+dx+128);
          for (var oi = map.starts[bk]; oi < map.starts[bk+1]; oi++) {
            var pi = map.order[oi];
            var ddx = map.xs[pi]-x, ddy = map.ys[pi]-y, d2 = ddx*ddx+ddy*ddy;
            if (d2 < bestD2) { bestD2 = d2; best = pi; }
          }
        }
        if (best >= 0 && ring*cell > Math.sqrt(bestD2)) break;
      }
      return best < 0 ? null : {idx: best, dist: Math.sqrt(bestD2)};
    }

    function icp(pts, map, x, y, dyaw, maxDt) {
      maxDt = maxDt || 0.35;
      var tx = x, ty = y, ta = dyaw;
      var sub = []; for (var si = 0; si < pts.length; si += 2) sub.push(pts[si]);
      for (var it = 0; it < 15; it++) {
        var c = Math.cos(ta), s = Math.sin(ta), thr = it < 6 ? 0.25 : 0.10;
        var A = [], B = [];
        for (var i = 0; i < sub.length; i++) {
          var px = c*sub[i][0]-s*sub[i][1]+tx, py = s*sub[i][0]+c*sub[i][1]+ty;
          var m = nn(map, px, py, thr);
          if (m) { A.push([px, py]); B.push([map.xs[m.idx], map.ys[m.idx]]); }
        }
        if (A.length < 25) break;
        var cax=0,cay=0,cbx=0,cby=0;
        A.forEach(function(p){cax+=p[0];cay+=p[1];}); B.forEach(function(p){cbx+=p[0];cby+=p[1];});
        cax/=A.length; cay/=A.length; cbx/=B.length; cby/=B.length;
        var cross=0, dot=0;
        for (var j = 0; j < A.length; j++) {
          var ax=A[j][0]-cax, ay=A[j][1]-cay, bx=B[j][0]-cbx, by=B[j][1]-cby;
          cross += ax*by-ay*bx; dot += ax*bx+ay*by;
        }
        var da = Math.max(-0.12, Math.min(0.12, Math.atan2(cross, dot)));
        ta += da;
        var c2=Math.cos(da), s2=Math.sin(da);
        var tnx = c2*tx - s2*ty + (cbx - (c2*cax - s2*cay));
        var tny = s2*tx + c2*ty + (cby - (s2*cax + c2*cay));
        var dx = tnx-tx, dy = tny-ty, step = Math.hypot(dx, dy);
        if (step > maxDt) { dx *= maxDt/step; dy *= maxDt/step; }
        tx += dx; ty += dy;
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

    function hitTest(map, x, y) { // exact nn<=0.12 hit test with early exit
      var cell = map.cell, cx = Math.floor(x/cell), cy = Math.floor(y/cell);
      for (var dx = -1; dx <= 1; dx++) for (var dy = -1; dy <= 1; dy++) {
        var bk = (cy+dy+128)*map.NB + (cx+dx+128);
        for (var oi = map.starts[bk]; oi < map.starts[bk+1]; oi++) {
          var pi = map.order[oi];
          var ddx = map.xs[pi]-x, ddy = map.ys[pi]-y;
          if (ddx*ddx+ddy*ddy < 0.0144) return true;
        }
      }
      return false;
    }
    function coarse(pts, map, x, y, dyaw, rad) {
      var sub = []; for (var si = 0; si < pts.length; si += 5) sub.push(pts[si]);
      // candidates evaluated promising-first with branch-and-bound pruning;
      // tie-break by original order, so selection is identical to exhaustive scan
      var cands = [], oi = 0;
      for (var ddeg = -25; ddeg <= 25; ddeg += 5)
        for (var ddx = -rad; ddx <= rad+1e-6; ddx += 0.2)
          for (var ddy = -rad; ddy <= rad+1e-6; ddy += 0.2)
            cands.push({ddeg: ddeg, ddx: ddx, ddy: ddy, oi: oi++,
                        pri: Math.abs(ddeg)/25 + Math.hypot(ddx, ddy)});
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

    function rayUpdate(x0, y0, wpts, wHit, wMiss) {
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
        if (S.grid[ti] > cfg.mapThr) S.occSet.add(ti); else S.occSet.delete(ti);
      }
      missList.forEach(touch); hits.forEach(touch);
    }

    // V7 global relocalization: dyaw full +-180 search + translation grid around current
    // pose and map centroid, occ hit-test scoring, top candidates refined by ICP.
    function globalReloc(pts, map) {
      var sub = []; for (var si = 0; si < pts.length; si += 4) sub.push(pts[si]);
      var cx = 0, cy = 0;
      for (var mi = 0; mi < map.xs.length; mi++) { cx += map.xs[mi]; cy += map.ys[mi]; }
      cx /= Math.max(1, map.xs.length); cy /= Math.max(1, map.xs.length);
      var centers = [[S.x, S.y], [cx, cy]];
      var cands = [];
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
      cands.sort(function(p,q){return q.hit-p.hit;});
      var best = null;
      for (var ti = 0; ti < Math.min(4, cands.length); ti++) {
        var cd = cands[ti];
        if (best && cd.hit < best.hit0 * 0.7) break;
        var r = icp(pts, map, cd.x, cd.y, cd.a, 0.60);
        r.hit0 = cd.hit;
        if (!best || r.inl > best.inl) best = r;
      }
      return best;
    }

    function processFrameInner(f, pmClean, esp) {
      var t0 = Date.now();
      S.framesSeen++;
      var fr = deskew(f, pmClean);
      S.tiltDeg = fr.tilt;
      var espDt = (typeof esp === 'number' && S.lastEsp) ? esp - S.lastEsp : 0;
      if (typeof esp === 'number') S.lastEsp = esp;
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
        var c = Math.cos(S.dyaw), s = Math.sin(S.dyaw);
        wpts = use.map(function(p){ return [c*p[0]-s*p[1]+S.x, s*p[0]+c*p[1]+S.y, p[2]]; });
      }
      var wsc = fr.tilt <= 18 ? 1.0 : 0.45; if (cfg.v7 && S.lastInl && S.lastInl < 0.6) wsc *= 0.5; if (cfg.v7 && S.gyroMag > cfg.gyroFastDeg) wsc *= 0.6;
      rayUpdate(S.x, S.y, wpts, 0.90*wsc, 0.20*wsc);
      S.used++;
      for (var wi = 0; wi < wpts.length; wi++) wpts[wi][2] += cfg.sensorZ;
      S.framePts.push(wpts);
      if (S.framePts.length > 400) S.framePts.splice(0, S.framePts.length-400);
      S.traj.push([S.x, S.y, S.dyaw]); if (S.traj.length > 3000) { var nt=[]; for (var ti=0;ti<S.traj.length;ti+=2) nt.push(S.traj[ti]); S.traj=nt; } // 长录制traj抽稀上限
      S.procMs = S.procMs*0.8 + (Date.now()-t0)*0.2;
      if (Date.now() - S.lastWallAt > cfg.wallEveryMs && !S.wallPending) {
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
    function extractWalls() { var wallT0 = Date.now();
      var res = cfg.res, occ = [];
      S.occSet.forEach(function (idx) {
        if (S.grid[idx] <= cfg.occThr) return;
        var ix = idx % cfg.W, iy = (idx / cfg.W) | 0, nb = 0;
        for (var dy = -1; dy <= 1; dy++) for (var dx = -1; dx <= 1; dx++) {
          var jx = ix+dx, jy = iy+dy;
          if (jx>=0 && jx<cfg.W && jy>=0 && jy<cfg.H && S.grid[jy*cfg.W+jx] > cfg.occThr) nb++;
        }
        if (nb >= 2) occ.push([(ix+0.5)*res, (iy+0.5)*res]);
      });
      if (occ.length < 50) { S.walls = []; S.wallMs = Date.now()-wallT0; return; }
      var sub = occ.filter(function(_,i){ return i % Math.max(1, Math.floor(occ.length/4000)) === 0; });
      function score(th) {
        var c = Math.cos(th), sn = Math.sin(th), sc = 0;
        var b0 = new Int32Array(2048), b1 = new Int32Array(2048);
        for (var i = 0; i < sub.length; i++) {
          var p = sub[i];
          b0[Math.floor((p[0]*c+p[1]*sn)/res)+1024]++;
          b1[Math.floor((-p[0]*sn+p[1]*c)/res)+1024]++;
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
      var rot = occ.map(function(p){ return [p[0]*c-p[1]*s, p[0]*s+p[1]*c]; });
      var minx = Math.min.apply(null, rot.map(function(p){return p[0];}));
      var miny = Math.min.apply(null, rot.map(function(p){return p[1];}));
      var cellSet = {};
      rot.forEach(function(p){
        cellSet[Math.floor((p[1]-miny)/res)+','+Math.floor((p[0]-minx)/res)] = 1;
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
      var segs = [];
      bandRuns(false).forEach(function(r){ segs.push([minx+r[1], miny+r[0], minx+r[2], miny+r[0], true, r[3], r[4]]); });
      bandRuns(true).forEach(function(r){ segs.push([minx+r[0], miny+r[1], minx+r[0], miny+r[2], false, r[3], r[4]]); });
      // corner snap / overhang trim
      segs.forEach(function(a){
        segs.forEach(function(b){
          if (a[4] === b[4]) return;
          var ix = b[0] && a[4] ? b[0] : a[0]; ix = a[4] ? b[0] : a[0];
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
      segs = segs.filter(function(z){ return Math.hypot(z[2]-z[0], z[3]-z[1]) >= 0.45; });
      var c2 = Math.cos(bestTh), s2 = Math.sin(bestTh);
      function back(x, y) { return [cfg.ox + x*c2 - y*s2, cfg.oy + x*s2 + y*c2]; }
      S.walls = segs.map(function(z){
        var p1 = back(z[0], z[1]), p2 = back(z[2], z[3]);
        return {start:p1, end:p2, length_m: Math.hypot(p2[0]-p1[0], p2[1]-p1[1]),
                rms_cm: z[5], support_pts: z[6]};
      }).sort(function(a,b){return b.length_m-a.length_m;});
      S.walls.forEach(function(w,i){ w.id = 'W'+(i+1); });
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
      state: function(){ return S; }, cfg: cfg
    };
  }
  root.createV6Live = createV6Live; root.createV7Live = createV6Live;
  if (typeof module !== 'undefined' && module.exports) module.exports = {createV6Live: createV6Live, createV7Live: createV6Live};
})(typeof window !== 'undefined' ? window : globalThis);
