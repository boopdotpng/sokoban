// Canvas renderer: a 3/4-view warehouse. Floor and goals are cached in a
// layer; walls, boxes and the worker are drawn row by row so nearer things
// overlap farther ones.

const C = {
  floor: [58, 67, 88],
  grout: '#2E3547',
  wallTop: '#56637E',
  wallSide: '#323A4F',
  wallLight: '#7886A3',
  wallDark: '#465169',
  kraft: '#C99B5E',
  kraftDone: '#D8B06F',
  kraftSide: '#8F6A3C',
  kraftEdge: '#7A5A33',
  tape: '#E7CC98',
  tapeDone: '#7FCB9C',
  safety: '#F2C230',
  vest: '#FF8A3D',
  vestDark: '#D9692A',
  stripe: '#ECE8DD',
  helmet: '#F7D046',
  brim: '#D4A21C',
};

const SEQ = [[0, [40, 11, 84]], [0.35, [140, 41, 129]], [0.65, [222, 73, 104]], [1, [254, 196, 120]]];
const NEG = [78, 168, 222];
const POS = [242, 165, 65];

function seqColor(v) {
  for (let k = 1; k < SEQ.length; k++) {
    if (v <= SEQ[k][0]) {
      const [t0, a] = SEQ[k - 1], [t1, b] = SEQ[k];
      const u = (v - t0) / (t1 - t0);
      return a.map((x, j) => Math.round(x + (b[j] - x) * u));
    }
  }
  return SEQ[SEQ.length - 1][1];
}

const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const hash = (i) => {
  let x = (i + 1) * 2654435761;
  x ^= x >>> 13;
  x = Math.imul(x, 1274126177);
  return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
};

export class Board {
  constructor(canvas, { depth = 0.17 } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.depthFrac = depth;
    this.lv = null;
  }

  setLevel(lv) {
    this.lv = lv;
    this.lastView = null;
    this.size = null;
    // Bounding box of everything visible, so rooms with lots of void still fill the canvas.
    let r0 = lv.h, r1 = 0, c0 = lv.w, c1 = 0;
    for (let i = 0; i < lv.h * lv.w; i++) {
      if (!lv.inside[i] && !lv.shownWall[i]) continue;
      const r = Math.floor(i / lv.w), c = i % lv.w;
      r0 = Math.min(r0, r); r1 = Math.max(r1, r); c0 = Math.min(c0, c); c1 = Math.max(c1, c);
    }
    this.bbox = { r0, r1, c0, c1 };
    this.resize();
  }

  resize() {
    const lv = this.lv;
    const W = this.canvas.clientWidth, H = this.canvas.clientHeight;
    if (!lv || !W || !H) return false;
    const dpr = window.devicePixelRatio || 1;
    const size = `${W}x${H}@${dpr}`;
    if (size === this.size) return true;
    this.size = size;
    // Setting the canvas size clears it. Redraw right away (below) so a resize never shows a blank frame.
    this.canvas.width = Math.round(W * dpr);
    this.canvas.height = Math.round(H * dpr);
    this.dpr = dpr;
    const { r0, r1, c0, c1 } = this.bbox;
    const rows = r1 - r0 + 1 + this.depthFrac, cols = c1 - c0 + 1;
    this.T = Math.max(4, Math.floor(Math.min(W / cols, H / rows)));
    const T = this.T;
    this.ox = Math.round((W - cols * T) / 2 - c0 * T);
    this.oy = Math.round((H - rows * T) / 2 + this.depthFrac * T - r0 * T);
    this.buildFloor(W, H);
    if (this.lastView) this.render(this.lastView);
    return true;
  }

  cellXY(i) {
    return [Math.floor(i / this.lv.w), i % this.lv.w];
  }

  buildFloor(W, H) {
    const lv = this.lv, T = this.T, dpr = this.dpr;
    const layer = document.createElement('canvas');
    layer.width = Math.round(W * dpr);
    layer.height = Math.round(H * dpr);
    const g = layer.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const gap = Math.max(1, T * 0.035);
    for (let i = 0; i < lv.h * lv.w; i++) {
      if (!lv.inside[i]) continue;
      const [r, c] = this.cellXY(i);
      const x = this.ox + c * T, y = this.oy + r * T;
      g.fillStyle = C.grout;
      g.fillRect(x, y, T, T);
      const j = (hash(i) - 0.5) * 7;
      g.fillStyle = `rgb(${C.floor.map((v) => Math.round(v + j)).join(',')})`;
      g.fillRect(x + gap / 2, y + gap / 2, T - gap, T - gap);
      // contact shadow under walls to the north and west
      if (r > 0 && lv.walls[i - lv.w]) {
        const grd = g.createLinearGradient(0, y, 0, y + T * 0.45);
        grd.addColorStop(0, 'rgba(12,16,28,0.45)');
        grd.addColorStop(1, 'rgba(12,16,28,0)');
        g.fillStyle = grd;
        g.fillRect(x, y, T, T * 0.45);
      }
      if (c > 0 && lv.walls[i - 1]) {
        const grd = g.createLinearGradient(x, 0, x + T * 0.22, 0);
        grd.addColorStop(0, 'rgba(12,16,28,0.28)');
        grd.addColorStop(1, 'rgba(12,16,28,0)');
        g.fillStyle = grd;
        g.fillRect(x, y, T * 0.22, T);
      }
    }
    for (let i = 0; i < lv.h * lv.w; i++) {
      if (lv.goals[i]) this.drawGoal(g, i);
    }
    this.floorLayer = layer;
  }

  drawGoal(g, i) {
    const T = this.T;
    const [r, c] = this.cellXY(i);
    const x = this.ox + c * T, y = this.oy + r * T;
    const m = T * 0.17;
    g.save();
    g.strokeStyle = C.safety;
    g.globalAlpha = 0.9;
    g.lineWidth = Math.max(1.5, T * 0.055);
    g.setLineDash([T * 0.13, T * 0.085]);
    g.lineDashOffset = T * 0.06;
    g.beginPath();
    g.roundRect(x + m, y + m, T - 2 * m, T - 2 * m, T * 0.06);
    g.stroke();
    g.setLineDash([]);
    g.fillStyle = C.safety;
    const s = T * 0.1;
    g.beginPath();
    g.moveTo(x + T / 2, y + T / 2 - s);
    g.lineTo(x + T / 2 + s, y + T / 2);
    g.lineTo(x + T / 2, y + T / 2 + s);
    g.lineTo(x + T / 2 - s, y + T / 2);
    g.closePath();
    g.fill();
    g.restore();
  }

  // view: { state, ev, t, overlay: { data, scale, diverging } | null, overlayAlpha, dim }
  render(view) {
    const lv = this.lv;
    if (!lv || !this.floorLayer) return;
    this.lastView = view;
    const g = this.ctx, T = this.T, dpr = this.dpr;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, this.canvas.width, this.canvas.height);
    g.drawImage(this.floorLayer, 0, 0);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (view.overlay) this.drawOverlay(g, view.overlay, view.overlayAlpha ?? 0.7);

    const s = view.state, ev = view.ev;
    const t = ev ? ease(Math.min(1, Math.max(0, view.t ?? 1))) : 1;
    const rc = (i) => this.cellXY(i);
    const lerp = (a, b) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];

    // Things to draw, bucketed by (fractional) row.
    const items = [];
    for (let i = 0; i < lv.h * lv.w; i++) {
      if (lv.shownWall[i]) items.push({ kind: 'wall', i, rc: rc(i) });
      if (s.boxes[i]) {
        const p = ev && ev.pushed && i === ev.boxTo ? lerp(rc(ev.boxFrom), rc(ev.boxTo)) : rc(i);
        items.push({ kind: 'box', i, rc: p, done: lv.goals[i] && (!ev || i !== ev.boxTo || t > 0.85) });
      }
    }
    let prc = rc(s.player);
    let bump = 0;
    if (ev && ev.moved) prc = lerp(rc(ev.playerFrom), rc(s.player));
    else if (ev && !ev.moved) bump = Math.sin(Math.PI * Math.min(1, view.t ?? 1)) * 0.13;
    items.push({ kind: 'player', rc: prc, facing: s.facing, bump });
    const order = { wall: 0, box: 1, player: 2 };
    items.sort((a, b) => Math.round(a.rc[0] * 100) - Math.round(b.rc[0] * 100) || order[a.kind] - order[b.kind]);
    for (const it of items) {
      if (it.kind === 'wall') this.drawWall(g, it.i);
      else if (it.kind === 'box') this.drawBox(g, it.rc, it.done);
      else this.drawPlayer(g, it.rc, it.facing, it.bump);
    }
    if (view.dim) {
      g.fillStyle = 'rgba(28,34,50,0.45)';
      g.fillRect(0, 0, this.canvas.width / dpr, this.canvas.height / dpr);
    }
  }

  drawOverlay(g, ov, alpha) {
    const lv = this.lv, T = this.T;
    for (let i = 0; i < lv.h * lv.w; i++) {
      if (!lv.inside[i]) continue;
      let v = ov.data[i] / (ov.scale || 1);
      if (!Number.isFinite(v) || Math.abs(v) < 1e-3) continue;
      let col, a;
      if (ov.diverging) {
        v = Math.max(-1, Math.min(1, v));
        col = v < 0 ? NEG : POS;
        a = Math.sqrt(Math.abs(v));
      } else {
        v = Math.max(0, Math.min(1, v));
        col = seqColor(v);
        a = Math.sqrt(v);
      }
      const [r, c] = this.cellXY(i);
      g.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${(a * alpha).toFixed(3)})`;
      g.fillRect(this.ox + c * T, this.oy + r * T, T, T);
    }
  }

  drawWall(g, i) {
    const lv = this.lv, T = this.T, d = T * this.depthFrac;
    const [r, c] = this.cellXY(i);
    const x = this.ox + c * T, y = this.oy + r * T;
    const wall = (rr, cc) => rr >= 0 && rr < lv.h && cc >= 0 && cc < lv.w && lv.shownWall[rr * lv.w + cc];
    g.fillStyle = C.wallSide;
    g.fillRect(x, y + T - d, T, d);
    g.fillStyle = C.wallTop;
    g.fillRect(x, y - d, T, T);
    const e = Math.max(1, T * 0.045);
    if (!wall(r - 1, c)) { g.fillStyle = C.wallLight; g.fillRect(x, y - d, T, e); }
    if (!wall(r, c - 1)) { g.fillStyle = C.wallLight; g.fillRect(x, y - d, e, T); }
    if (!wall(r, c + 1)) { g.fillStyle = C.wallDark; g.fillRect(x + T - e, y - d, e, T); }
    // faint seams so long walls read as stacked blocks
    if (wall(r, c - 1)) { g.fillStyle = 'rgba(40,48,68,0.18)'; g.fillRect(x, y - d + T * 0.12, 1, T * 0.76); }
  }

  drawBox(g, [r, c], done) {
    const T = this.T, d = T * this.depthFrac * 0.85;
    const m = T * 0.1, s = T - 2 * m;
    const x = this.ox + c * T + m, y = this.oy + r * T + m;
    const rad = T * 0.07;
    g.fillStyle = 'rgba(10,14,24,0.35)';
    g.beginPath();
    g.roundRect(x + T * 0.04, y + T * 0.06, s, s, rad);
    g.fill();
    g.fillStyle = C.kraftSide;
    g.beginPath();
    g.roundRect(x, y, s, s, rad);
    g.fill();
    g.fillStyle = done ? C.kraftDone : C.kraft;
    g.beginPath();
    g.roundRect(x, y - d, s, s, rad);
    g.fill();
    g.strokeStyle = C.kraftEdge;
    g.lineWidth = Math.max(1, T * 0.025);
    g.stroke();
    // packing tape down the middle, and the flap seam across it
    g.fillStyle = done ? C.tapeDone : C.tape;
    const tw = s * 0.2;
    g.fillRect(x + s / 2 - tw / 2, y - d + T * 0.012, tw, s - T * 0.024);
    g.fillStyle = 'rgba(90,64,30,0.35)';
    g.fillRect(x + T * 0.05, y - d + s / 2 - 0.5, s - T * 0.1, Math.max(1, T * 0.018));
    if (done) {
      g.strokeStyle = '#2F6B4A';
      g.lineWidth = Math.max(1.5, T * 0.05);
      g.lineCap = 'round';
      g.beginPath();
      const cx = x + s / 2, cy = y - d + s / 2;
      g.moveTo(cx - tw * 0.38, cy);
      g.lineTo(cx - tw * 0.08, cy + tw * 0.3);
      g.lineTo(cx + tw * 0.42, cy - tw * 0.32);
      g.stroke();
    }
  }

  drawPlayer(g, [r, c], facing, bump) {
    const T = this.T;
    const ang = [0, Math.PI, -Math.PI / 2, Math.PI / 2][facing ?? 1];
    const dir = [[0, -1], [0, 1], [-1, 0], [1, 0]][facing ?? 1];
    const cx = this.ox + (c + 0.5) * T + dir[0] * bump * T;
    const cy = this.oy + (r + 0.5) * T + dir[1] * bump * T - T * this.depthFrac * 0.5;
    g.fillStyle = 'rgba(10,14,24,0.38)';
    g.beginPath();
    g.ellipse(cx + T * 0.03, cy + T * 0.16, T * 0.3, T * 0.2, 0, 0, Math.PI * 2);
    g.fill();
    g.save();
    g.translate(cx, cy);
    g.rotate(ang);
    const R = T * 0.3;
    // shoulders: an oval wider than deep, so facing reads clearly
    g.fillStyle = C.vest;
    g.beginPath();
    g.ellipse(0, T * 0.03, R, R * 0.78, 0, 0, Math.PI * 2);
    g.fill();
    g.save();
    g.clip();
    g.fillStyle = C.stripe;
    g.fillRect(-R, T * 0.05, 2 * R, R * 0.22);
    g.fillStyle = C.vestDark;
    g.fillRect(-R, T * 0.17, 2 * R, R * 0.5);
    g.restore();
    // hard hat, brim toward the facing direction
    g.fillStyle = C.brim;
    g.beginPath();
    g.ellipse(0, -T * 0.1, T * 0.15, T * 0.1, 0, 0, Math.PI * 2);
    g.fill();
    g.fillStyle = C.helmet;
    g.beginPath();
    g.arc(0, -T * 0.02, T * 0.16, 0, Math.PI * 2);
    g.fill();
    g.fillStyle = 'rgba(255,255,255,0.45)';
    g.fillRect(-T * 0.018, -T * 0.16, T * 0.036, T * 0.24);
    g.restore();
  }
}
