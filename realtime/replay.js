// Replay harness: node replay.js <engine.js> <data.json> [--trace]
const fs = require('fs');
const engPath = process.argv[2], dataPath = process.argv[3];
const trace = process.argv.includes('--trace');
const mod = require(engPath);
const create = mod.createV7Live || mod.createV6Live;
const d = JSON.parse(fs.readFileSync(dataPath, 'utf8'));
const eng = create(process.env.CFG ? JSON.parse(process.env.CFG) : {});
const t0 = Date.now();
let ai = 0, frameTimes = [], worst = 0, worstIdx = -1;
// feed in realtime batches: imu chunks of 20, a1 frames whose phone_mono <= chunk end
for (let i = 0; i < d.imu.length; i += 20) {
  const chunk = d.imu.slice(i, i + 20);
  eng.feedImu(chunk);
  while (ai < d.a1.length && d.a1[ai].phone_mono <= chunk[chunk.length - 1].mono) {
    const ft = process.hrtime.bigint();
    eng.feedFrame(d.a1[ai]);
    const ms = Number(process.hrtime.bigint() - ft) / 1e6;
    frameTimes.push(ms); if (ms > worst) { worst = ms; worstIdx = ai; }
    if (trace) {
      const S = eng.state();
      console.log(ai, 'used', S.used, 'inl', S.lastInl.toFixed(2), 'med', (S.lastMed*100).toFixed(1),
        'x', S.x.toFixed(2), 'y', S.y.toFixed(2), 'dyaw', (S.dyaw*180/Math.PI).toFixed(0),
        'tilt', S.tiltDeg.toFixed(0), 'skip', JSON.stringify(S.skipped),
        S.lost ? 'LOST' : '', S.relocCount ? 'reloc' + S.relocCount : '');
    }
    ai++;
  }
}
while (ai < d.a1.length) { eng.feedFrame(d.a1[ai]); ai++; }
eng.flush();
const S = eng.state();
const total = Date.now() - t0;
const avg = frameTimes.reduce((a,b)=>a+b,0)/Math.max(1,frameTimes.length);
console.log(JSON.stringify({
  frames: d.a1.length, used: S.used, skipped: S.skipped, gaps: S.gaps,
  walls: S.walls.map(w => w.id + ' ' + w.length_m.toFixed(2)),
  wallCount: S.walls.length,
  end: [ +S.x.toFixed(2), +S.y.toFixed(2) ], dyawDeg: +(S.dyaw*180/Math.PI).toFixed(1),
  closure: +Math.hypot(S.x, S.y).toFixed(3),
  trajLen: S.traj.length,
  occPts: eng.occupiedPts().length,
  totalMs: total, feedAvgMs: +avg.toFixed(2), feedWorstMs: +worst.toFixed(1), worstIdx,
  lost: !!S.lost, relocCount: S.relocCount || 0, relocLog: S.relocLog || []
}, null, 1));
