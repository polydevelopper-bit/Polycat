/* PolyDev hero: a small 2D active ragdoll (Verlet physics, canvas).
   - He stands by pulling every joint toward a target pose ("muscle strength" 0..1).
   - Hard hits drain strength; at ~0 he goes limp, lies there, then gets back up.
   - Fixed 120 Hz physics step, so it behaves the same on 60/90/120/144 Hz screens.
   - Sleeps (stops the animation loop) whenever everything is at rest.
   Physics (createWorld) and drawing (draw) have no DOM dependency; mount() is the browser glue. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.PolyRagdoll = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const DT = 1 / 120, G = 2000;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  /* target pose in "units" (1 unit = height/10), y points up */
  const POSE = {
    head: [0, 9.1], neck: [0, 8.0],
    sL: [-1.15, 7.6], sR: [1.15, 7.6],
    hL: [-.62, 4.7], hR: [.62, 4.7],
    eL: [-1.65, 5.9], eR: [1.65, 5.9],
    wL: [-1.85, 4.1], wR: [1.85, 4.1],
    kL: [-.66, 2.4], kR: [.66, 2.4],
    fL: [-.7, .4], fR: [.7, .4]
  };
  const NAMES = Object.keys(POSE);
  const LINKS = [
    ['head', 'neck'], ['neck', 'sL'], ['neck', 'sR'], ['sL', 'sR'], ['hL', 'hR'],
    ['sL', 'hL'], ['sR', 'hR'], ['sL', 'hR'], ['sR', 'hL'], ['neck', 'hL'], ['neck', 'hR'],
    
    ['sL', 'eL'], ['eL', 'wL'], ['sR', 'eR'], ['eR', 'wR'],
    ['hL', 'kL'], ['kL', 'fL'], ['hR', 'kR'], ['kR', 'fR']
  ];

  const JOINTS = [
    ['sL', 'sR', 'neck', 'head', -32, 32],
    ['sL', 'hL', 'sL', 'eL', -30, 150], ['sR', 'hR', 'sR', 'eR', -150, 30],
    ['sL', 'eL', 'eL', 'wL', -25, 135], ['sR', 'eR', 'eR', 'wR', -135, 25],
    ['sL', 'hL', 'hL', 'kL', -20, 70], ['sR', 'hR', 'hR', 'kR', -70, 20],
    ['hL', 'kL', 'kL', 'fL', -105, 8], ['hR', 'kR', 'kR', 'fR', -8, 105]
  ];
  const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));

  function createWorld(W, H, opt) {
    opt = opt || {};
    const ground = H - (opt.groundOffset || 58);
    const u = Math.min(H * 0.6, 270) / 10;           /* 1 unit in px */
    const sc = u / 27;                               /* tuning is done at u = 27 px */
    const w = { W, H, ground, u, hitMax: 0, dt: DT, iter: 10, maxSteps: 8, lowFx: false, awakeT: 0, errT: 0, tangles: 0, falls: 0, state: 'down', s: 0, downT: 0, hitFlag: 0, hitMax: 0, face: 1, asleep: false, calm: 0, held: null, time: 0, streak: 0, lastPoke: -9 };
    w.anchorX = clamp(W * 0.42, u * 3, W - u * 3);
    w.K = 320; w.C = 34; w.damp = .996;   /* muscle stiffness / damping / air drag */

    w.P = NAMES.map(n => {
      const p = { n, tx: POSE[n][0], ty: POSE[n][1], x: 0, y: 0, px: 0, py: 0 };
      p.r = (n === 'head' ? 1.0 : n[0] === 'f' ? .4 : n[0] === 'w' ? .32 : .35) * u;
      p.k = n[0] === 'f' ? 1.7 : n === 'head' ? 1.1 : n[0] === 'w' ? .6 : 1;
      p.m = n === 'head' ? 1.6 : n[0] === 'f' ? 1.3 : 1;
      p.grip = 0;
      return p;
    });
    const idx = {}; w.P.forEach((p, i) => idx[p.n] = i); w.idx = idx;
    w.L = LINKS.map(([a, b]) => {
      const A = POSE[a], B = POSE[b];
      return { a: idx[a], b: idx[b], len: Math.hypot(A[0] - B[0], A[1] - B[1]) * u };
    });

    const restAngle = ([a, b, j, c]) => {
      const rx = POSE[b][0] - POSE[a][0], ry = POSE[a][1] - POSE[b][1], dx = POSE[c][0] - POSE[j][0], dy = POSE[j][1] - POSE[c][1];
      return Math.atan2(rx * dy - ry * dx, rx * dx + ry * dy);
    };
    w.J = JOINTS.map(q => ({ a: idx[q[0]], b: idx[q[1]], j: idx[q[2]], c: idx[q[3]], rest: restAngle(q), lo: q[4] * Math.PI / 180, hi: q[5] * Math.PI / 180, last: 0 }));
    const relAngle = J => {
      const P = w.P, rx = P[J.b].x - P[J.a].x, ry = P[J.b].y - P[J.a].y, dx = P[J.c].x - P[J.j].x, dy = P[J.c].y - P[J.j].y;
      return wrap(Math.atan2(rx * dy - ry * dx, rx * dx + ry * dy) - J.rest);
    };
    w.relAngle = relAngle;
    /* rotate a bone back inside its range. Mass weighted, so it never adds a push of its own */
    function limitJoint(J, held) {
      const P = w.P, A = P[J.a], B = P[J.b], O = P[J.j], C = P[J.c];
      const t = J.last + wrap(relAngle(J) - J.last);          /* continuous: a limb can't sneak round the back */
      const goal = clamp(t, J.lo, J.hi); J.last = goal;
      const err = t - goal; if (Math.abs(err) < 1e-4) return;
      const rx = B.x - A.x, ry = B.y - A.y, dx = C.x - O.x, dy = C.y - O.y, r2 = rx * rx + ry * ry || 1, d2 = dx * dx + dy * dy || 1;
      const g = new Map(), add = (p, x, y) => { const v = g.get(p) || [0, 0]; v[0] += x; v[1] += y; g.set(p, v); };
      add(C, -dy / d2, dx / d2); add(O, dy / d2, -dx / d2); add(B, ry / r2, -rx / r2); add(A, -ry / r2, rx / r2);
      let sum = 0; for (const [p, v] of g) if (!(held && held.p === p)) sum += (v[0] * v[0] + v[1] * v[1]) / p.m;
      if (sum < 1e-12) return;
      const l = -clamp(err, -.35, .35) * .8 / sum;
      for (const [p, v] of g) if (!(held && held.p === p)) { p.x += l * v[0] / p.m; p.y += l * v[1] / p.m; }
    }
    /* the torso is one solid piece: fit its rest shape by rotation only, so it can never fold inside out */
    const TORSO = ['neck', 'sL', 'sR', 'hL', 'hR'].map(n => idx[n]);
    function solidTorso(held) {
      const P = w.P, mass = p => held && held.p === p ? 1e4 : p.m;
      let M = 0, cx = 0, cy = 0, qx = 0, qy = 0;
      for (const i of TORSO) { const p = P[i], m = mass(p); M += m; cx += m * p.x; cy += m * p.y; qx += m * p.tx * u; qy -= m * p.ty * u; }
      cx /= M; cy /= M; qx /= M; qy /= M;
      let dot = 0, cross = 0;
      for (const i of TORSO) {
        const p = P[i], m = mass(p), ax = p.tx * u - qx, ay = -p.ty * u - qy, bx = p.x - cx, by = p.y - cy;
        dot += m * (ax * bx + ay * by); cross += m * (ax * by - ay * bx);
      }
      const t = Math.atan2(cross, dot), c = Math.cos(t), sn = Math.sin(t);
      for (const i of TORSO) {
        const p = P[i]; if (held && held.p === p) continue;
        const ax = p.tx * u - qx, ay = -p.ty * u - qy;
        p.x += (cx + ax * c - ay * sn - p.x) * .6; p.y += (cy + ax * sn + ay * c - p.y) * .6;
      }
    }
    /* hard stop after the solver: swing everything below the joint back into range (bone lengths are untouched) */
    const BELOW = { head: ['head'], eL: ['eL', 'wL'], eR: ['eR', 'wR'], wL: ['wL'], wR: ['wR'], kL: ['kL', 'fL'], kR: ['kR', 'fR'], fL: ['fL'], fR: ['fR'] };
    w.J.forEach(J => { const names = BELOW[NAMES[J.c]]; J.below = w.P.filter(p => names.includes(p.n)); J.above = w.P.filter(p => !names.includes(p.n)); });
    function hardStop(J, held) {
      const a = relAngle(J); if (a >= J.lo && a <= J.hi) return;
      const toLo = wrap(J.lo - a), toHi = wrap(J.hi - a);
      let turn = Math.abs(toLo) < Math.abs(toHi) ? toLo : toHi, pts = J.below;
      if (held && pts.includes(held.p)) { pts = J.above; turn = -turn; }     /* the held part stays put, the body follows */
      const O = w.P[J.j], ox = O.x, oy = O.y, c = Math.cos(turn), sn = Math.sin(turn);
      for (const p of pts) {
        const x = ox + (p.x - ox) * c - (p.y - oy) * sn, y = oy + (p.x - ox) * sn + (p.y - oy) * c;
        p.px += (x - p.x) * .9; p.py += (y - p.y) * .9; p.x = x; p.y = y;     /* no added bounce */
      }
      J.last = clamp(relAngle(J), J.lo, J.hi);
    }
    const resetJoints = () => { for (const J of w.J) J.last = clamp(relAngle(J), J.lo, J.hi); };

    w.ball = { kind: 'ball', x: 0, y: 0, vx: 0, vy: 0, r: clamp(1.35 * u, 22, 40), m: 4, e: .58, rot: 0, w: 0, held: 0 };
    w.crate = { kind: 'crate', x: 0, y: 0, vx: 0, vy: 0, r: 1.7 * u, m: 10, e: .12, rot: 0, w: 0, held: 0, fixed: 1 };   /* fixed: a static box floating in the air, never moves */
    w.props = [w.ball, w.crate];

    /* ---- reset: ragdoll drops in, props rest on the floor ---- */
    w.resetRag = function (dropIn) {
      const lift = dropIn ? Math.max(0, Math.min(u * 5, ground - 10.2 * u - 2)) : 0;   /* drop-in height never starts above the stage */
      for (const p of w.P) {
        p.x = w.anchorX + p.tx * u + (dropIn ? (Math.random() - .5) * u * .6 * (p.ty / 9) : 0);
        p.y = ground - p.ty * u - lift;
        p.px = p.x - (dropIn ? 6 * (Math.random() - .5) * sc : 0); p.py = p.y; p.on = 0;
      }
      w.state = dropIn ? 'down' : 'stand'; w.s = dropIn ? 0 : 1; w.downT = dropIn ? .55 : 0; w.hitFlag = 0; w.held = null; w.errT = 0;
      for (const o of w.props) o.held = 0;
      resetJoints();
      w.asleep = false; w.calm = 0; w.calm2 = 0; w.awakeT = 0;
    };
    w.resetProps = function () {
      const pg = ground + u * .25;
      w.ball.held = w.crate.held = 0;
      w.ball.x = clamp(W * .78, w.ball.r + 6, W - w.ball.r - 6); w.ball.y = pg - w.ball.r; w.ball.vx = w.ball.vy = w.ball.w = 0;
      w.crate.x = clamp(W * .86, w.crate.r + 6, W - w.crate.r - 6); w.crate.y = ground - 5.2 * u; w.crate.vx = w.crate.vy = w.crate.w = 0; w.crate.rot = 0;
    };
    w.reset = function (dropIn) { w.resetRag(dropIn); w.resetProps(); };
    w.setDt = function (dt) {                 /* change the step size without a velocity jump */
      const k = dt / w.dt; for (const p of w.P) { p.px = p.x - (p.x - p.px) * k; p.py = p.y - (p.y - p.py) * k; } w.dt = dt;
    };

    w.wake = () => { w.asleep = false; w.calm = 0; w.calm2 = 0; };
    w.touch = () => { w.wake(); w.awakeT = 0; };         /* user input: also restarts the run-time watchdog */
    w.hit = power => { if (power <= 0) return; w.s = Math.max(0, w.s - power); w.hitFlag = 1; if (power > w.hitMax) w.hitMax = power; w.wake(); };

    /* ---- input helpers ---- */
    w.shove = function (dir, power, yFrac) {
      if (w.state === 'down') {   /* poking a ragdoll on the floor just rolls it */
        for (const p of w.P) p.px -= dir * power * .35 * sc * DT;
        w.touch(); return;
      }
      for (const p of w.P) {
        const h = clamp((ground - p.y) / (9 * u), 0, 1);     /* higher = pushed more -> he tilts */
        p.px -= dir * power * sc * Math.pow(h, 1.2) * (yFrac == null ? 1 : yFrac) * DT;
      }
      w.hit(.26 + Math.min(w.streak, 4) * .16);
    };
    w.poke = function (dir) {
      w.streak = (w.time - w.lastPoke < .9) ? w.streak + 1 : 0; w.lastPoke = w.time;
      w.shove(dir, 420 + w.streak * 160, 1);
    };
    w.throwBall = function (fromLeft) {
      const b = w.ball, c = w.P[w.idx.neck];
      b.held = 0;
      b.x = fromLeft ? b.r + 4 : W - b.r - 4; b.y = ground - 4 * u; b.rot = 0;
      const dir = fromLeft ? 1 : -1, vx = dir * (820 + Math.random() * 380) * sc;
      const dx = c.x - b.x, t = Math.max(.12, Math.abs(dx / vx)), ty = ground - 5.6 * u;
      b.vx = (dx / t); b.vy = ((ty - b.y) - .5 * G * t * t) / t;
      w.touch();
    };

    w.grab = function (x, y, pad) {
      let best = null, bd = pad;
      for (const o of w.props) {
        if (o.fixed) continue;
        const d = Math.hypot(x - o.x, y - o.y) - o.r;
        if (d < bd) { bd = d; best = { kind: 'prop', o, ox: x - o.x, oy: y - o.y }; }
      }
      for (const l of w.L) {
        const A = w.P[l.a], B = w.P[l.b], abx = B.x - A.x, aby = B.y - A.y;
        const t = clamp(((x - A.x) * abx + (y - A.y) * aby) / (abx * abx + aby * aby || 1), 0, 1);
        const cx = A.x + abx * t, cy = A.y + aby * t;
        const d = Math.hypot(x - cx, y - cy) - Math.min(A.r, B.r);
        if (d < bd) { bd = d; const p = t < .5 ? A : B; best = { kind: 'rag', p, ox: x - p.x, oy: y - p.y }; }
      }
      if (best) {
        w.held = best; best.tx = x - best.ox; best.ty = y - best.oy;
        if (best.kind === 'prop') { best.o.held = 1; best.o.vx = best.o.vy = 0; }
        w.touch();
      }
      return best;
    };
    w.dragTo = (x, y) => { if (w.held) { w.held.tx = clamp(x, 0, W) - w.held.ox; w.held.ty = clamp(y, 0, H) - w.held.oy; w.touch(); } };
    w.release = function (vx, vy) {
      const h = w.held; if (!h) return; w.held = null;
      if (h.kind === 'prop') {
        h.o.held = 0; h.o.vx = vx; h.o.vy = vy; h.o.w = vx * .004 / sc;
      } else {
        const m = Math.min(1, 2600 * sc / (Math.hypot(vx, vy) || 1));
        h.p.px = h.p.x - vx * m * w.dt; h.p.py = h.p.y - vy * m * w.dt;
      }
      w.touch();
    };

    /* ---- one fixed physics step ---- */
    function propStep(o, dt) {
      if (o.fixed) return;
      if (o.held) {
        const nx = o.x + (w.held.tx - o.x) * .4, ny = o.y + (w.held.ty - o.y) * .4;
        o.x = nx; o.y = ny; o.vx = o.vy = 0;
      } else {
        o.vy += G * dt; o.x += o.vx * dt; o.y += o.vy * dt; o.rot += o.w * dt;
      }
      const gy = ground + u * .25; let on = false;
      if (o.y + o.r > gy) {
        o.y = gy - o.r; on = true;
        if (o.vy > 0) o.vy = o.vy > 160 * sc ? -o.vy * o.e : 0;
      }
      if (o.x < o.r) { o.x = o.r; o.vx = Math.abs(o.vx) * .55; }
      if (o.x > W - o.r) { o.x = W - o.r; o.vx = -Math.abs(o.vx) * .55; }
      if (o.y < o.r) { o.y = o.r; o.vy = Math.abs(o.vy) * .4; }
      if (on && !o.held) {
        if (o.kind === 'ball') { o.vx *= 1 - .45 * dt; o.w = o.vx / o.r; }
        else {
          o.vx *= 1 - 5 * dt; o.w *= 1 - 9 * dt;
          const q = Math.PI / 2, tgt = Math.round(o.rot / q) * q;
          if (Math.abs(o.vx) < 140) o.rot += (tgt - o.rot) * Math.min(1, 7 * dt);
        }
      }
      o.on = on;
    }

    /* velocity response: once per step, from the positions at the start of the step */
    function propImpulse(o, dt) {
      const mo = (o.held || o.fixed) ? 1e5 : o.m; let power = 0;
      for (const p of w.P) {
        const dx = o.x - p.x, dy = o.y - p.y, d = Math.hypot(dx, dy), min = o.r + p.r;
        if (d >= min || d < 1e-4) continue;
        const nx = dx / d, ny = dy / d;
        const vpx = (p.x - p.px) / dt, vpy = (p.y - p.py) / dt;
        if (ny < -.6 && !o.held && !o.fixed) o.vx += (Math.abs(nx) < .03 ? (o.x > w.W / 2 ? -1 : 1) : Math.sign(nx)) * 160 * sc * dt;  /* nothing balances on a head */
        const rel = (o.vx - vpx) * nx + (o.vy - vpy) * ny;
        if (rel < 0) {
          const j = -(1 + Math.max(.2, o.e)) * rel / (1 / mo + 1 / p.m);
          if (!o.held && !o.fixed) { o.vx += j * nx / o.m; o.vy += j * ny / o.m; }
          p.px += j * nx / p.m * dt; p.py += j * ny / p.m * dt;
          if (-rel > 150 * sc) power += j;   /* resting contact is not a hit */
        }
      }
      if (power > 0) w.hit(power / u * .011);
    }
    /* positional separation: runs INSIDE the constraint loop so skeleton, props, floor and walls are solved together (stable resting contact) */
    function propSeparate(o) {
      const mo = (o.held || o.fixed) ? 1e5 : o.m;
      for (const p of w.P) {
        const dx = o.x - p.x, dy = o.y - p.y, d = Math.hypot(dx, dy), min = o.r + p.r;
        if (d >= min || d < 1e-4) continue;
        const nx = dx / d, ny = dy / d, ov = min - d, tot = mo + p.m;
        if (o.fixed) { p.x -= nx * ov; p.y -= ny * ov; continue; }
        o.x += nx * ov * (p.m / tot); o.y += ny * ov * (p.m / tot);
        p.x -= nx * ov * (mo / tot); p.y -= ny * ov * (mo / tot);
      }
      if (o.fixed) return;
      const gy = ground + u * .25 - o.r; if (o.y > gy) o.y = gy; if (o.y < o.r) o.y = o.r;
      if (o.x < o.r) o.x = o.r; else if (o.x > W - o.r) o.x = W - o.r;
    }

    function propVsProp(a, b) {
      const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy), min = a.r + b.r;
      if (d >= min || d < 1e-4) return;
      const nx = dx / d, ny = dy / d, ov = min - d, af = a.held || a.fixed, bf = b.held || b.fixed, ma = af ? 1e5 : a.m, mb = bf ? 1e5 : b.m, tot = ma + mb;
      if (a.fixed) { b.x += nx * ov; b.y += ny * ov; } else if (b.fixed) { a.x -= nx * ov; a.y -= ny * ov; }
      else { a.x -= nx * ov * (mb / tot); a.y -= ny * ov * (mb / tot); b.x += nx * ov * (ma / tot); b.y += ny * ov * (ma / tot); }
      const rel = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny;
      if (rel < 0) {
        const j = -(1 + .4) * rel / (1 / ma + 1 / mb);
        if (!af) { a.vx -= j * nx / a.m; a.vy -= j * ny / a.m; }
        if (!bf) { b.vx += j * nx / b.m; b.vy += j * ny / b.m; }
      }
    }

    w.step = function (dt) {
      w.time += dt;
      const P = w.P, held = w.held && w.held.kind === 'rag' ? w.held : null;
      const maxD = .8 * u, K = w.K, C = w.C, DAMP = Math.pow(w.damp, dt / DT), vmax = 3000 * sc, fk = dt / DT;

      /* --- strength / state machine --- */
      const calmNow = (() => { let m = 0; for (const p of P) m = Math.max(m, Math.hypot(p.x - p.px, p.y - p.py) / dt); return m < 70 * sc; })();
      if (held) { w.state = 'down'; w.downT = 0; w.s = 0; }
      else if (w.state === 'stand') {
        const cap = 1;
        if (w.s > cap) w.s = Math.max(cap, w.s - 4 * dt); else w.s = Math.min(cap, w.s + .9 * dt);
        if (!held && w.s < .27) { w.state = 'down'; w.downT = 0; w.falls++; if (w.onFall) w.onFall(w.falls); }
      } else if (w.state === 'down') {
        w.s = Math.max(0, w.s - 3 * dt); w.downT += dt;
        if (w.downT > 1.15 && (calmNow || w.downT > 2.8) && !held) {
          w.state = 'rise'; w.hitFlag = 0;
          w.anchorX = clamp(P[w.idx.hL].x * .5 + P[w.idx.hR].x * .5, u * 3, W - u * 3);
        }
      } else if (w.state === 'rise') {
        w.s = Math.min(1, w.s + (.25 + .6 * w.s) * dt);
        if (held) w.state = 'stand';
        else if (w.hitMax > .3) { w.state = 'down'; w.downT = .5; }
        else if (w.s >= 1) w.state = 'stand';
        w.hitFlag = 0;
      }
      w.hitMax = 0;
      const s = w.s;

      /* --- integrate ragdoll --- */
      for (const p of P) {
        let vx = (p.x - p.px) / dt, vy = (p.y - p.py) / dt;
        const spd = Math.hypot(vx, vy); if (spd > vmax) { vx *= vmax / spd; vy *= vmax / spd; }
        let ax = 0, ay = G;
        if (s > 0) {
          const tx = w.anchorX + p.tx * u, ty = ground - p.ty * u;
          const ex = clamp(tx - p.x, -maxD, maxD), ey = clamp(ty - p.y, -maxD, maxD);
          ax += ex * K * s * p.k - vx * C * s;
          ay += ey * K * s * p.k - vy * C * s - G * s * .88;
        }
        const nx = p.x + vx * DAMP * dt + ax * dt * dt, ny = p.y + vy * DAMP * dt + ay * dt * dt;
        p.px = p.x; p.py = p.y; p.x = nx; p.y = ny;
      }

      /* --- props --- */
      for (const o of w.props) propStep(o, dt);
      propVsProp(w.ball, w.crate);
      for (const o of w.props) propImpulse(o, dt);

      /* --- held ragdoll joint follows the pointer --- */
      if (held) {
        const p = held.p, gx = clamp(held.tx, p.r + 2, W - p.r - 2), gy = clamp(held.ty, p.r + 2, ground - p.r - u * .5),   /* can't be pushed through the floor or walls */
          dx = (gx - p.x) * .35, dy = (gy - p.y) * .35, m = Math.min(1, 2600 * sc * dt / (Math.hypot(dx, dy) || 1));
        p.px = p.x; p.py = p.y; p.x += dx * m; p.y += dy * m;
      }

      /* --- constraints + ground/walls --- */
      let landed = 0;
      for (let it = 0; it < w.iter; it++) {
        for (const l of w.L) {
          const A = P[l.a], B = P[l.b];
          const dx = B.x - A.x, dy = B.y - A.y, d = Math.hypot(dx, dy) || 1e-4;
          const wa = held && held.p === A ? 0 : 1 / A.m, wb = held && held.p === B ? 0 : 1 / B.m;
          if (wa + wb === 0) continue;
          const k = (d - l.len) / d / (wa + wb);
          A.x += dx * k * wa; A.y += dy * k * wa; B.x -= dx * k * wb; B.y -= dy * k * wb;
        }
        solidTorso(held);
        for (const J of w.J) limitJoint(J, held);
        for (const o of w.props) propSeparate(o);
        for (const p of P) {
          const gy = ground - p.r;
          if (p.y > gy) {
            if (!p.on) { const v = (p.y - p.py) / dt; if (v > 520 * sc) landed = Math.max(landed, v - 520 * sc); }
            p.y = gy; p.on = 1;
          }
          if (p.x < p.r + 2) p.x = p.r + 2; else if (p.x > W - p.r - 2) p.x = W - p.r - 2;
          if (p.y < p.r + 2) { p.y = p.r + 2; if (p.py > p.y) p.py = p.y; }   /* ceiling */
        }
      }
      for (const l of w.L) {
        const A = P[l.a], B = P[l.b];
        const rx = (B.x - B.px) - (A.x - A.px), ry = (B.y - B.py) - (A.y - A.py), f = .012 * fk / (A.m + B.m);
        if (!(held && held.p === A)) { A.px -= rx * f * B.m; A.py -= ry * f * B.m; }
        if (!(held && held.p === B)) { B.px += rx * f * A.m; B.py += ry * f * A.m; }
      }
      for (const p of P) {
        if (p.on) {                                   /* ground friction */
          const f = Math.min(.9, ((p.n[0] === 'f' && s > .5) ? .25 : .07) * fk);
          p.px += (p.x - p.px) * f;
          if (p.y < ground - p.r - 2) p.on = 0;
        }
        p.on = p.y >= ground - p.r - 1.5 ? 1 : 0;
      }
      if (landed > 0 && (w.state === 'stand' || w.state === 'rise')) w.hit(landed / u * .0016);


      for (const J of w.J) hardStop(J, held);

      /* --- final boundary pass (anti-flip / pinning can move things after the solver) --- */
      for (const p of P) {
        if (p.y > ground - p.r) p.y = ground - p.r;
        if (p.y < p.r + 2) p.y = p.r + 2;
        if (p.x < p.r + 2) p.x = p.r + 2; else if (p.x > W - p.r - 2) p.x = W - p.r - 2;
      }

      /* --- watchdogs: never let a glitch run forever --- */
      w.awakeT += dt;
      if (w.state !== 'down' && !held && w.s > .5) {
        let err = 0; for (const p of P) err += Math.hypot(p.x - (w.anchorX + p.tx * u), p.y - (ground - p.ty * u));
        w.errT = err / P.length > 1.1 * u ? w.errT + dt : 0;
      } else w.errT = 0;
      if (((w.time * 4) | 0) !== ((w.time * 4 - dt * 4) | 0)) {            /* ~4x per second: is the skeleton badly stretched? */
        let m = 0; for (const l of w.L) { const A = P[l.a], B = P[l.b], e = Math.abs(Math.hypot(B.x - A.x, B.y - A.y) - l.len) / l.len; if (e > m) m = e; }
        w.distT = m > .3 && !w.held ? (w.distT || 0) + .25 : 0;
      }
      if ((w.errT > 2.5 || w.awakeT > 20 || w.distT > 1.2) && !held && !w.held) { w.distT = 0; w.tangles++; w.resetRag(true); w.resetProps(); }
      let bad = false; for (const p of P) if (!(p.x === p.x && p.y === p.y && Math.abs(p.x) < 1e5 && Math.abs(p.y) < 1e5)) bad = true;
      for (const o of w.props) if (!(o.x === o.x && o.y === o.y)) bad = true;
      if (bad) w.reset(true);

      /* --- facing + sleep --- */
      const head = P[w.idx.head], dxb = w.ball.x - head.x;
      if (Math.abs(dxb) > u) w.face = dxb > 0 ? 1 : -1;

      let e = 0; for (const p of P) e = Math.max(e, Math.hypot(p.x - p.px, p.y - p.py) / dt);
      for (const o of w.props) e = Math.max(e, Math.hypot(o.vx, o.vy) + Math.abs(o.w) * o.r * (o.on ? 1 : 0));
      const rest = w.state === 'stand' && w.s >= .999 && !w.held && e < 5 * sc;
      w.calm = rest ? w.calm + 1 : 0;
      const loose = w.state === 'stand' && w.s >= .999 && !w.held && e < 30 * sc;
      w.calm2 = loose ? (w.calm2 || 0) + 1 : 0;             /* safety net: ~4 s of near-rest also sleeps */
      if (w.calm > 36 || w.calm2 > 480) {
        for (const p of P) { p.px = p.x; p.py = p.y; }
        for (const o of w.props) { o.vx = o.vy = 0; o.w = 0; }
        w.asleep = true; w.awakeT = 0;
      }
    };

    w.advance = function (dtReal, acc) {      /* returns remaining accumulator */
      acc += Math.min(dtReal, .1);
      let n = 0;
      while (acc >= w.dt && n < w.maxSteps) { w.step(w.dt); acc -= w.dt; n++; if (w.asleep) { acc = 0; break; } }
      if (n >= w.maxSteps) acc = 0;           /* too slow: run in slow motion rather than pile up work */
      return acc;
    };

    w.reset(false);
    return w;
  }

  /* ---------------- drawing ---------------- */
  const PAL = {
    dark: { ink: '#021417', skin: '#d6f21a', skinD: '#7bd90f', cap: '#1b2428', capL: '#3a464c', shoe: '#10161a', crate: '#222a2f', crateLine: '#4b5961' },
    light: { ink: '#0a2a30', skin: '#d6f21a', skinD: '#7bd90f', cap: '#1b2428', capL: '#3a464c', shoe: '#10161a', crate: '#222a2f', crateLine: '#4b5961' }
  };

  function poly(ctx, pts) { ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath(); }

  /* props are painted once into small offscreen canvases (when a DOM exists) and then just blitted every frame */
  function paintBall(ctx, r, c) {
    ctx.fillStyle = c.ink; ctx.beginPath(); ctx.arc(0, r * .16, r, 0, 7); ctx.fill();
    const gr = ctx.createRadialGradient(-r * .3, -r * .35, r * .1, 0, 0, r);
    gr.addColorStop(0, '#ff8a7a'); gr.addColorStop(.55, '#ff4d3d'); gr.addColorStop(1, '#b81f14');
    ctx.fillStyle = gr;
    ctx.beginPath(); ctx.arc(0, 0, r, 0, 7); ctx.fill();
  }
  function paintCrate(ctx, s, c) {
    ctx.fillStyle = c.crate; ctx.fillRect(-s, -s, s * 2, s * 2);
    ctx.strokeStyle = c.crateLine; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 1; i < 3; i++) { const t = -s + s * 2 * i / 3; ctx.moveTo(t, -s); ctx.lineTo(t, s); ctx.moveTo(-s, t); ctx.lineTo(s, t); }
    ctx.stroke(); ctx.strokeRect(-s, -s, s * 2, s * 2);
  }
  function sprite(w, key, size, dpr, paint) {
    if (typeof document === 'undefined') return null;
    w._spr = w._spr || {};
    let sp = w._spr[key]; if (sp) return sp;
    const cv = document.createElement('canvas'); cv.width = Math.ceil(size * dpr); cv.height = Math.ceil(size * dpr);
    const x = cv.getContext('2d'); if (!x) return null;
    x.scale(dpr, dpr); x.translate(size / 2, size / 2); paint(x);
    return (w._spr[key] = { c: cv, size });
  }

  function draw(ctx, w, theme, dpr) {
    dpr = dpr || 1;
    const c = PAL[theme] || PAL.dark, u = w.u, P = w.P, I = w.idx, ow = Math.max(3, u * .15);
    const g = n => P[I[n]];
    ctx.clearRect(0, 0, w.W, w.H);
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';

    /* floor shadows */
    const hips = (g('hL').x + g('hR').x) / 2;
    if (!w.lowFx) {
      const shadow = (x, rx, h) => {
        const a = clamp(.28 - h / (u * 18), 0, .28); if (a <= .01) return;
        ctx.fillStyle = 'rgba(2,20,23,' + a + ')'; ctx.beginPath(); ctx.ellipse(x, w.ground + u * .2, rx, rx * .26, 0, 0, 7); ctx.fill();
      };
      const lowFoot = Math.max(g('fL').y, g('fR').y);
      shadow(hips, u * 2.6, Math.max(0, w.ground - lowFoot - g('fL').r));
      for (const o of w.props) shadow(o.x, o.r * 1.1, Math.max(0, w.ground + u * .25 - (o.y + o.r)));
    }

    /* props */
    const prop = o => {
      if (o.kind === 'ball') {
        const size = Math.ceil(o.r * 2 + o.r * .7), sp = sprite(w, 'ball' + theme + dpr + o.r, size, dpr, x => paintBall(x, o.r, c));
        if (sp) ctx.drawImage(sp.c, o.x - size / 2, o.y - size / 2, size, size);
        else { ctx.save(); ctx.translate(o.x, o.y); paintBall(ctx, o.r, c); ctx.restore(); }
        ctx.save(); ctx.translate(o.x, o.y); ctx.rotate(o.rot);        /* rolling highlight */
        ctx.strokeStyle = 'rgba(255,255,255,.55)'; ctx.lineWidth = Math.max(2, o.r * .08);
        ctx.beginPath(); ctx.arc(0, 0, o.r * .55, -.4, 1.0); ctx.stroke(); ctx.restore();
      } else {
        const s = o.r / .95;
        ctx.save(); ctx.translate(o.x + 6, o.y + 7); ctx.rotate(o.rot); ctx.fillStyle = c.ink; ctx.fillRect(-s, -s, s * 2, s * 2); ctx.restore();
        const size = Math.ceil(s * 2 + 6), sp = sprite(w, 'crate' + theme + dpr + o.r, size, dpr, x => paintCrate(x, s, c));
        ctx.save(); ctx.translate(o.x, o.y); ctx.rotate(o.rot);
        if (sp) ctx.drawImage(sp.c, -size / 2, -size / 2, size, size); else paintCrate(ctx, s, c);
        ctx.restore();
      }
    };
    prop(w.crate);

    /* limbs: outline pass then fill pass */
    const limb = (names, width, col) => {
      const a = g(names[0]), b = g(names[1]), d = g(names[2]);
      ctx.strokeStyle = c.ink; ctx.lineWidth = width + ow * 2; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.lineTo(d.x, d.y); ctx.stroke();
      ctx.strokeStyle = col; ctx.lineWidth = width; ctx.stroke();
    };
    const shoe = n => {
      const p = g(n); ctx.fillStyle = c.shoe; ctx.beginPath();
      ctx.ellipse(p.x + w.face * u * .18, p.y + u * .04, u * .72, u * .46, 0, 0, 7); ctx.fill();
    };
    const hand = n => {
      const p = g(n); ctx.fillStyle = c.skin; ctx.strokeStyle = c.ink; ctx.lineWidth = ow;
      ctx.beginPath(); ctx.arc(p.x, p.y, u * .46, 0, 7); ctx.fill(); ctx.stroke();
    };

    limb(['hL', 'kL', 'fL'], u * .98, c.skinD); limb(['hR', 'kR', 'fR'], u * .98, c.skin);
    shoe('fL'); shoe('fR');

    /* torso: flat skin + one darker facet (low-poly look, no per-frame gradient) */
    const sL = g('sL'), sR = g('sR'), hL = g('hL'), hR = g('hR'), nk = g('neck');
    ctx.fillStyle = c.skin; ctx.strokeStyle = c.ink; ctx.lineWidth = ow * 2;
    poly(ctx, [[sL.x, sL.y], [nk.x, nk.y - u * .2], [sR.x, sR.y], [hR.x, hR.y], [hL.x, hL.y]]); ctx.stroke(); ctx.fill();
    ctx.fillStyle = c.skinD; poly(ctx, [[nk.x, nk.y], [sR.x, sR.y], [hR.x, hR.y], [(hL.x + hR.x) / 2, (hL.y + hR.y) / 2]]); ctx.fill();

    /* arms */
    limb(['sL', 'eL', 'wL'], u * .8, c.skinD); limb(['sR', 'eR', 'wR'], u * .8, c.skin);
    hand('wL'); hand('wR');

    /* head: low-poly egg + cap, rotated with the neck->head axis */
    const hd = g('head'), ang = Math.atan2(hd.x - nk.x, -(hd.y - nk.y));
    ctx.save(); ctx.translate(hd.x, hd.y); ctx.rotate(ang); ctx.scale(w.face * u, u);
    ctx.lineWidth = ow * 2 / u; ctx.strokeStyle = c.ink;
    ctx.fillStyle = c.skin; poly(ctx, HEAD); ctx.stroke(); ctx.fill();
    ctx.fillStyle = c.skinD; poly(ctx, HEAD_SHADE); ctx.fill();
    ctx.fillStyle = c.cap; poly(ctx, CAP); ctx.stroke(); ctx.fill();
    ctx.fillStyle = c.capL; poly(ctx, CAP_SHINE); ctx.fill();
    ctx.fillStyle = c.cap; poly(ctx, BRIM); ctx.stroke(); ctx.fill();
    ctx.restore();

    prop(w.ball);
  }
  const HEAD = [[-.85, -.35], [-.55, -.9], [.15, -1.0], [.8, -.6], [.95, .1], [.7, .8], [.1, 1.0], [-.55, .8], [-.9, .2]];
  const HEAD_SHADE = [[.15, -1.0], [.8, -.6], [.95, .1], [.7, .8], [.1, 1.0], [.25, .1]];
  const CAP = [[-.98, -.12], [-.82, -.88], [-.2, -1.2], [.55, -1.08], [.98, -.5], [.9, -.08]];
  const CAP_SHINE = [[-.2, -1.2], [.55, -1.08], [.98, -.5], [.2, -.7]];
  const BRIM = [[.7, -.32], [1.75, -.02], [1.68, .2], [.85, .1]];

  /* ---------------- browser glue ---------------- */
  /* quality levels: the governor moves down a level if frames get expensive (weak PC / phone) */
  const LEVELS = [
    { dpr: 1.5, iter: 10, dt: 1 / 120, steps: 8, fps: 0, lowFx: false },
    { dpr: 1, iter: 8, dt: 1 / 90, steps: 5, fps: 0, lowFx: false },
    { dpr: 1, iter: 6, dt: 1 / 60, steps: 3, fps: 40, lowFx: true }
  ];

  function mount(canvas, opt) {
    opt = opt || {};
    const ctx = canvas.getContext('2d'); if (!ctx) throw new Error('no 2d canvas');
    const root = document.documentElement, nav = navigator, conn = nav.connection || {};
    const reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
    /* start light on hardware that is probably weak: <=4 GB, <=2 cores, data saver, or Windows 7 */
    const weak = (nav.deviceMemory && nav.deviceMemory <= 4) || (nav.hardwareConcurrency && nav.hardwareConcurrency <= 2) || conn.saveData === true || /Windows NT 6\.[01]/.test(nav.userAgent || '');
    let level = opt.level != null ? opt.level : (weak ? 1 : 0), LV = LEVELS[level], dpr = 1;
    let world = null, acc = 0, last = 0, raf = 0, visible = true, grab = null, samples = [], tapT = 0, tapX = 0, tapY = 0, moved = 0, blockScroll = false;
    let emaCost = 0, emaDt = 1 / 60, frames = 0, rs = 0;
    const theme = () => root.dataset.theme === 'light' ? 'light' : 'dark';

    function applyLevel() {
      LV = LEVELS[level]; dpr = Math.min(LV.dpr, window.devicePixelRatio || 1);
      const r = canvas.getBoundingClientRect(), W = Math.round(r.width), H = Math.round(r.height);
      canvas.width = Math.max(1, Math.round(W * dpr)); canvas.height = Math.max(1, Math.round(H * dpr)); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (world) { world.iter = LV.iter; world.maxSteps = LV.steps; world.lowFx = LV.lowFx; world.setDt(LV.dt); world._spr = null; }
      frames = 0; emaCost = 0;
    }
    function size() {
      const r = canvas.getBoundingClientRect(), W = Math.round(r.width), H = Math.round(r.height);
      if (!W || !H) return;
      if (world && Math.abs(world.W - W) < 2 && Math.abs(world.H - H) < 2) return;
      const falls = world ? world.falls : 0;
      world = createWorld(W, H, { groundOffset: opt.groundOffset }); world.falls = falls; world.onFall = opt.onFall;
      applyLevel();
      world.reset(!reduce); if (reduce) world.asleep = true;
      draw(ctx, world, theme(), dpr); kick();
    }
    const queueSize = () => { if (!rs) rs = requestAnimationFrame(() => { rs = 0; size(); }); };
    function govern(cost, dt) {
      frames++; emaCost += (cost - emaCost) * .1; emaDt += (Math.min(dt, .2) - emaDt) * .1;
      if (frames > 40 && level < LEVELS.length - 1 && (emaCost > 8 || emaDt > .042)) { level++; applyLevel(); if (opt.onLevel) opt.onLevel(level); }
    }
    function frame(t) {
      raf = 0; if (!world || !visible || document.hidden) return;
      if (LV.fps && last && t - last < 1000 / LV.fps - 2) { raf = requestAnimationFrame(frame); return; }
      const dt = last ? (t - last) / 1000 : 0; last = t;
      const t0 = performance.now();
      acc = world.advance(dt, acc);
      draw(ctx, world, theme(), dpr);
      govern(performance.now() - t0, dt);
      if (!world.asleep) raf = requestAnimationFrame(frame); else last = 0;
    }
    function kick() { if (!raf && world && visible && !document.hidden) { last = 0; raf = requestAnimationFrame(frame); } }
    function pos(e) { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
    const padFor = e => e.pointerType === 'touch' ? 40 : 18;
    function hover(x, y, pad) {
      for (const o of world.props) if (!o.fixed && Math.hypot(x - o.x, y - o.y) - o.r < pad) return true;
      for (const p of world.P) if (Math.hypot(x - p.x, y - p.y) - p.r < pad) return true;
      return false;
    }

    if (window.PointerEvent) {
      canvas.addEventListener('pointerdown', e => {
        if (!world || e.button > 0) return;
        const [x, y] = pos(e);
        grab = world.grab(x, y, padFor(e));
        if (!grab) return;
        canvas.setPointerCapture(e.pointerId); canvas.style.cursor = 'grabbing';
        samples = [[performance.now(), x, y]]; tapT = performance.now(); tapX = x; tapY = y; moved = 0;
        e.preventDefault(); kick();
      });
      canvas.addEventListener('pointermove', e => {
        if (!world) return;
        const [x, y] = pos(e);
        if (!grab) { if (e.pointerType !== 'touch') canvas.style.cursor = hover(x, y, padFor(e)) ? 'grab' : ''; return; }
        world.dragTo(x, y); moved = Math.max(moved, Math.hypot(x - tapX, y - tapY));
        const n = performance.now(); samples.push([n, x, y]); while (samples.length > 2 && n - samples[0][0] > 90) samples.shift();
        kick();
      });
      const end = e => {
        if (!grab || !world) return;
        const g = grab; grab = null; canvas.style.cursor = '';
        const [x] = pos(e), a = samples[0], b = samples[samples.length - 1], dt = Math.max(.016, (b[0] - a[0]) / 1000);
        let vx = (b[1] - a[1]) / dt, vy = (b[2] - a[2]) / dt;
        const sp = Math.hypot(vx, vy), cap = 2200 * (world.u / 27); if (sp > cap) { vx *= cap / sp; vy *= cap / sp; }
        const tap = e.type === 'pointerup' && moved < 8 && performance.now() - tapT < 280;
        world.release(tap ? 0 : vx, tap ? 0 : vy);
        if (tap) {
          if (g.kind === 'rag') { const c = world.P[world.idx.hL].x * .5 + world.P[world.idx.hR].x * .5; world.poke(x < c ? 1 : -1); }
          else { const d = x < g.o.x ? 1 : -1; g.o.vx = d * 520 * (world.u / 27); g.o.vy = -380 * (world.u / 27); g.o.w = d * 6; }
        }
        kick();
      };
      canvas.addEventListener('pointerup', end); canvas.addEventListener('pointercancel', end);
      /* let the page scroll with a finger unless the finger lands on something grabbable */
      canvas.addEventListener('touchstart', e => {
        const t = e.touches[0]; if (!t || !world) return;
        const r = canvas.getBoundingClientRect(); blockScroll = hover(t.clientX - r.left, t.clientY - r.top, 40);
        if (blockScroll) e.preventDefault();
      }, { passive: false });
      canvas.addEventListener('touchmove', e => { if (blockScroll) e.preventDefault(); }, { passive: false });
      canvas.addEventListener('touchend', () => { blockScroll = false; });
    }
    canvas.addEventListener('contextmenu', e => e.preventDefault());

    if (window.ResizeObserver) new ResizeObserver(queueSize).observe(canvas); else addEventListener('resize', queueSize);
    if (window.IntersectionObserver) new IntersectionObserver(es => { visible = es[0].isIntersecting; if (visible) kick(); }).observe(canvas);
    document.addEventListener('visibilitychange', kick);
    if (window.MutationObserver) new MutationObserver(() => world && draw(ctx, world, theme(), dpr)).observe(root, { attributes: true, attributeFilter: ['data-theme'] });
    size();

    return {
      shove() { if (!world) return; world.poke(Math.random() < .5 ? 1 : -1); kick(); },
      throwBall() { if (!world) return; world.throwBall(Math.random() < .5); kick(); },
      get falls() { return world ? world.falls : 0; },
      get level() { return level; }
    };
  }

  return { createWorld, draw, mount, DT };
});
