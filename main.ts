/**
 * Rubik's Cube solver for make.fun's rubiks-cube-solver-01.
 *
 * Two-phase algorithm (Kociemba) written from scratch for this entry: the cube is
 * reduced to a subgroup by a phase-1 search over (corner orientation, edge
 * orientation, E-slice placement) using two 2187x495 / 2048x495 pruning tables,
 * then completed inside that subgroup (U/D turns any amount, R,F,L,B half turns
 * only) with two 40320x24 pruning tables. Every table is generated at startup from
 * the face-turn permutations below, so nothing depends on files outside the repo.
 *
 * The search is an iterative deepening over the *total* solution length: the first
 * bound with a solution wins, so solutions are as short as the node budget allows.
 * The budget is counted in nodes, never in wall-clock time, so two runs of the same
 * input write the same bytes.
 *
 * Cubie model: corners URF,UFL,ULB,UBR,DFR,DLF,DBL,DRB and edges
 * UR,UF,UL,UB,DR,DF,DL,DB,FR,FL,BL,BR (Kociemba / cubejs layout, MIT cubejs).
 */

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const FACES = 'URFDLB';
const N_MOVE = 18;

/* ------------------------------------------------------------------ cubie moves */

const BASECP: readonly (readonly number[])[] = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const BASECO: readonly (readonly number[])[] = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASEEP: readonly (readonly number[])[] = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const BASEEO: readonly (readonly number[])[] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

/** The eighteen face turns, flattened: move m = face * 3 + power (0 quarter, 1 half, 2 counter). */
const M_CP = new Uint8Array(N_MOVE * 8);
const M_CO = new Uint8Array(N_MOVE * 8);
const M_EP = new Uint8Array(N_MOVE * 12);
const M_EO = new Uint8Array(N_MOVE * 12);
{
  const cp = new Uint8Array(8), co = new Uint8Array(8), ep = new Uint8Array(12), eo = new Uint8Array(12);
  const ncp = new Uint8Array(8), nco = new Uint8Array(8), nep = new Uint8Array(12), neo = new Uint8Array(12);
  for (let face = 0; face < 6; face++) {
    for (let i = 0; i < 8; i++) cp[i] = i;
    for (let i = 0; i < 8; i++) co[i] = 0;
    for (let i = 0; i < 12; i++) ep[i] = i;
    for (let i = 0; i < 12; i++) eo[i] = 0;
    const bcp = BASECP[face], bco = BASECO[face], bep = BASEEP[face], beo = BASEEO[face];
    for (let p = 0; p < 3; p++) {
      for (let i = 0; i < 8; i++) {
        ncp[i] = cp[bcp[i]];
        nco[i] = (co[bcp[i]] + bco[i]) % 3;
      }
      for (let i = 0; i < 12; i++) {
        nep[i] = ep[bep[i]];
        neo[i] = (eo[bep[i]] + beo[i]) % 2;
      }
      cp.set(ncp); co.set(nco); ep.set(nep); eo.set(neo);
      const m = face * 3 + p;
      M_CP.set(cp, m * 8); M_CO.set(co, m * 8); M_EP.set(ep, m * 12); M_EO.set(eo, m * 12);
    }
  }
}

/** Phase-2 moves: U*, D*, and the half turns R2 F2 L2 B2. */
const P2_MOVES = Uint8Array.from([0, 1, 2, 9, 10, 11, 4, 7, 13, 16]);

/* ------------------------------------------------------------- rank / unrank */

const FACT = new Int32Array(13);
FACT[0] = 1;
for (let i = 1; i < 13; i++) FACT[i] = FACT[i - 1] * i;

function rankPerm(p: Uint8Array, n: number, off: number): number {
  let r = 0;
  for (let i = 0; i < n; i++) {
    const v = p[off + i];
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[off + j] < v) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}

const AVAIL = new Uint8Array(12);
function unrankPerm(r: number, n: number, p: Uint8Array, off: number): void {
  for (let i = 0; i < n; i++) AVAIL[i] = i;
  let m = n;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const k = (r / f) | 0;
    r -= k * f;
    p[off + i] = AVAIL[k];
    for (let j = k; j < m - 1; j++) AVAIL[j] = AVAIL[j + 1];
    m--;
  }
}

/* ---------------------------------------------------------------- coordinates */

const TWIST_N = 2187;   // 3^7 corner orientations
const FLIP_N = 2048;    // 2^11 edge orientations
const SLICE_N = 495;    // 4 of 12 positions hold the E-slice edges
const CP_N = 40320;     // 8!
const SP_N = 24;        // 4!

function encodeTwist(co: Uint8Array): number {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
const TW_CO = new Uint8Array(8);
function decodeTwist(t: number, co: Uint8Array): void {
  let s = 0;
  for (let i = 0; i < 7; i++) {
    const d = t % 3;
    t = (t / 3) | 0;
    co[i] = d;
    s += d;
  }
  co[7] = (3 - (s % 3)) % 3;
}

function encodeFlip(eo: Uint8Array): number {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
const FL_EO = new Uint8Array(12);
function decodeFlip(f: number, eo: Uint8Array): void {
  let s = 0;
  for (let i = 0; i < 11; i++) {
    const d = f & 1;
    f >>= 1;
    eo[i] = d;
    s += d;
  }
  eo[11] = s & 1;
}

/** Bit p set when position p holds one of the four E-slice edges (ids 8..11). */
function sliceMask(ep: Uint8Array): number {
  let m = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) m |= 1 << i;
  return m;
}

/** 12-bit masks with four bits set, indexed 0..494; the solved mask (bits 8..11) is index 0. */
const COMB = new Int16Array(4096).fill(-1);
const SOLVED_SLICE = 0xf00;
{
  COMB[SOLVED_SLICE] = 0;
  let idx = 1;
  for (let mask = 0; mask < 4096; mask++) {
    if (mask === SOLVED_SLICE) continue;
    let c = 0;
    for (let b = 0; b < 12; b++) if (mask & (1 << b)) c++;
    if (c === 4) COMB[mask] = idx++;
  }
}

/* -------------------------------------------------------------- move tables */

const twistMove = new Uint16Array(TWIST_N * N_MOVE);
const flipMove = new Uint16Array(FLIP_N * N_MOVE);
const sliceMove = new Uint16Array(SLICE_N * N_MOVE);
const cpMove = new Uint16Array(CP_N * N_MOVE);
const ep8Move = new Uint16Array(CP_N * 10);
const spMove = new Uint8Array(SP_N * 10);

{
  const co = new Uint8Array(8);
  const eo = new Uint8Array(12);
  for (let t = 0; t < TWIST_N; t++) {
    decodeTwist(t, co);
    for (let m = 0; m < N_MOVE; m++) {
      let nt = 0;
      for (let i = 6; i >= 0; i--) nt = nt * 3 + ((co[M_CP[m * 8 + i]] + M_CO[m * 8 + i]) % 3);
      twistMove[t * N_MOVE + m] = nt;
    }
  }
  for (let f = 0; f < FLIP_N; f++) {
    decodeFlip(f, eo);
    for (let m = 0; m < N_MOVE; m++) {
      let nf = 0;
      for (let i = 10; i >= 0; i--) nf = nf * 2 + ((eo[M_EP[m * 12 + i]] + M_EO[m * 12 + i]) & 1);
      flipMove[f * N_MOVE + m] = nf;
    }
  }
  for (let mask = 0; mask < 4096; mask++) {
    const s = COMB[mask];
    if (s < 0) continue;
    for (let m = 0; m < N_MOVE; m++) {
      let nm = 0;
      for (let to = 0; to < 12; to++) if (mask & (1 << M_EP[m * 12 + to])) nm |= 1 << to;
      sliceMove[s * N_MOVE + m] = COMB[nm];
    }
  }
  const p8 = new Uint8Array(8), n8 = new Uint8Array(8);
  for (let s = 0; s < CP_N; s++) {
    unrankPerm(s, 8, p8, 0);
    for (let m = 0; m < N_MOVE; m++) {
      for (let i = 0; i < 8; i++) n8[i] = p8[M_CP[m * 8 + i]];
      cpMove[s * N_MOVE + m] = rankPerm(n8, 8, 0);
    }
    for (let k = 0; k < 10; k++) {
      const m = P2_MOVES[k];
      for (let i = 0; i < 8; i++) n8[i] = p8[M_EP[m * 12 + i]];
      ep8Move[s * 10 + k] = rankPerm(n8, 8, 0);
    }
  }
  const p4 = new Uint8Array(4), n4 = new Uint8Array(4);
  for (let s = 0; s < SP_N; s++) {
    unrankPerm(s, 4, p4, 0);
    for (let k = 0; k < 10; k++) {
      const m = P2_MOVES[k];
      for (let i = 0; i < 4; i++) n4[i] = p4[M_EP[m * 12 + 8 + i] - 8];
      spMove[s * 10 + k] = rankPerm(n4, 4, 0);
    }
  }
}

/* ------------------------------------------------------------- pruning tables */

const p1t = new Uint8Array(TWIST_N * SLICE_N);  // twist x slice, phase 1
const p1f = new Uint8Array(FLIP_N * SLICE_N);   // flip x slice, phase 1
const p2c = new Uint8Array(CP_N * SP_N);        // corner permutation x slice permutation
const p2e = new Uint8Array(CP_N * SP_N);        // UD-edge permutation x slice permutation

function bfsPhase1(dist: Uint8Array, sizeA: number, moveA: Uint16Array): void {
  dist.fill(255);
  const q = new Int32Array(dist.length);
  let head = 0, tail = 0;
  dist[0] = 0; q[tail++] = 0;
  while (head < tail) {
    const s = q[head++];
    const d = dist[s] + 1;
    const a = (s / SLICE_N) | 0;
    const sl = s % SLICE_N;
    const ab = a * N_MOVE, sb = sl * N_MOVE;
    for (let m = 0; m < N_MOVE; m++) {
      const ns = moveA[ab + m] * SLICE_N + sliceMove[sb + m];
      if (dist[ns] === 255) { dist[ns] = d; q[tail++] = ns; }
    }
  }
}

function buildPhase1(): void {
  bfsPhase1(p1t, TWIST_N, twistMove);
  bfsPhase1(p1f, FLIP_N, flipMove);
}

/** Phase-2 distance over (corner permutation x slice permutation). */
function bfsPhase2c(dist: Uint8Array): void {
  dist.fill(255);
  const q = new Int32Array(dist.length);
  let head = 0, tail = 0;
  dist[0] = 0; q[tail++] = 0;
  while (head < tail) {
    const s = q[head++];
    const d = dist[s] + 1;
    const a = (s / SP_N) | 0;
    const sp = s % SP_N;
    const ab = a * N_MOVE, sb = sp * 10;
    for (let k = 0; k < 10; k++) {
      const ns = cpMove[ab + P2_MOVES[k]] * SP_N + spMove[sb + k];
      if (dist[ns] === 255) { dist[ns] = d; q[tail++] = ns; }
    }
  }
}

/** Phase-2 distance over (UD-edge permutation x slice permutation). */
function bfsPhase2e(dist: Uint8Array): void {
  dist.fill(255);
  const q = new Int32Array(dist.length);
  let head = 0, tail = 0;
  dist[0] = 0; q[tail++] = 0;
  while (head < tail) {
    const s = q[head++];
    const d = dist[s] + 1;
    const a = (s / SP_N) | 0;
    const sp = s % SP_N;
    const ab = a * 10, sb = sp * 10;
    for (let k = 0; k < 10; k++) {
      const ns = ep8Move[ab + k] * SP_N + spMove[sb + k];
      if (dist[ns] === 255) { dist[ns] = d; q[tail++] = ns; }
    }
  }
}

function buildPhase2(): void {
  bfsPhase2c(p2c);
  bfsPhase2e(p2e);
}

/* -------------------------------------------------------------------- search */

let nodes = 0;
let nodeCap = 0;
let aborted = false;

/** Opposite face of each face index (U,R,F,D,L,B -> D,L,B,U,R,F). */
const OPP = [3, 4, 5, 0, 1, 2];

/** Allowed moves after `lastFace` (index 6 = none yet): never the same face, and
 *  of an opposite pair only the one with the lower face index. */
const P2_INDEX = new Uint8Array(N_MOVE);
for (let k = 0; k < 10; k++) P2_INDEX[P2_MOVES[k]] = k;

const MOVE_LIST: Int8Array[] = [];
const P2_LIST: Int8Array[] = [];
{
  for (let last = -1; last < 6; last++) {
    const a: number[] = [], b: number[] = [];
    for (let m = 0; m < N_MOVE; m++) {
      const f = (m / 3) | 0;
      if (last >= 0 && (f === last || (f === OPP[last] && f < last))) continue;
      a.push(m);
    }
    for (const m of P2_MOVES) {
      const f = (m / 3) | 0;
      if (last >= 0 && (f === last || (f === OPP[last] && f < last))) continue;
      b.push(m);
    }
    MOVE_LIST.push(Int8Array.from(a));
    P2_LIST.push(Int8Array.from(b));
  }
}

const p1path = new Int8Array(32);
const p2path = new Int8Array(32);
const rootEp = new Uint8Array(12);
const leafEp = new Uint8Array(12);
const leafEp2 = new Uint8Array(12);

let bestMoves: number[] = [];
let bestLen = 0;

function dfs2(cpI: number, e8: number, sp: number, d: number, lim: number, lastFace: number): boolean {
  if (++nodes > nodeCap) { aborted = true; return false; }
  const h = Math.max(p2c[cpI * SP_N + sp], p2e[e8 * SP_N + sp]);
  if (h === 0) return true;
  if (d + h > lim) return false;
  const cb = cpI * N_MOVE, eb = e8 * 10, sb = sp * 10;
  const list = P2_LIST[lastFace + 1];
  for (let i = 0; i < list.length; i++) {
    const m = list[i];
    const k = P2_INDEX[m];
    const ncp = cpMove[cb + m];
    const ne8 = ep8Move[eb + k];
    const nsp = spMove[sb + k];
    const ci = ncp * SP_N + nsp, ei = ne8 * SP_N + nsp;
    const hc = p2c[ci], he = p2e[ei];
    if (d + 1 + (hc > he ? hc : he) > lim) continue;
    p2path[d] = m;
    if (dfs2(ncp, ne8, nsp, d + 1, lim, (m / 3) | 0)) return true;
    if (aborted) return false;
  }
  return false;
}

/** Phase-1 leaf: try the cheapest phase-2 completions, keeping only strict improvements. */
function atLeaf(d: number, cpI: number): boolean {
  const rem = bestLen - d - 1;
  if (rem < 0) return false;
  let src = rootEp;
  for (let i = 0; i < d; i++) {
    const eb = p1path[i] * 12;
    const dst = src === leafEp ? leafEp2 : leafEp;
    for (let j = 0; j < 12; j++) dst[j] = src[M_EP[eb + j]];
    src = dst;
  }
  const ep = src;
  let e8 = 0;
  for (let i = 0; i < 8; i++) {
    const v = ep[i];
    let c = 0;
    for (let j = i + 1; j < 8; j++) if (ep[j] < v) c++;
    e8 += c * FACT[7 - i];
  }
  let sp = 0;
  for (let i = 0; i < 4; i++) {
    const v = ep[8 + i];
    let c = 0;
    for (let j = i + 1; j < 4; j++) if (ep[8 + j] < v) c++;
    sp += c * FACT[3 - i];
  }
  const cb = cpI * SP_N + sp;
  let h = p2c[cb];
  const h2 = p2e[e8 * SP_N + sp];
  if (h2 > h) h = h2;
  if (h > rem) return false;
  const prevFace = d > 0 ? (p1path[d - 1] / 3) | 0 : -1;
  for (let l = h; l <= rem; l++) {
    if (dfs2(cpI, e8, sp, 0, l, prevFace)) {
      bestLen = d + l;
      bestMoves = new Array(bestLen);
      for (let i = 0; i < d; i++) bestMoves[i] = p1path[i];
      for (let i = 0; i < l; i++) bestMoves[d + i] = p2path[i];
      return true;
    }
    if (aborted) return false;
  }
  return false;
}

function dfs1(d: number, twist: number, flip: number, slice: number, cpI: number, lastFace: number, bound: number): boolean {
  if (++nodes > nodeCap) { aborted = true; return false; }
  if (twist === 0 && flip === 0 && slice === 0) return atLeaf(d, cpI);
  if (d >= bound) return false;
  const tb = twist * N_MOVE, fb = flip * N_MOVE, sb = slice * N_MOVE, cb = cpI * N_MOVE;
  const list = MOVE_LIST[lastFace + 1];
  for (let i = 0; i < list.length; i++) {
    const m = list[i];
    const nt = twistMove[tb + m];
    const nf = flipMove[fb + m];
    const ns = sliceMove[sb + m];
    const ti = nt * SLICE_N + ns;
    const fi = nf * SLICE_N + ns;
    const ht = p1t[ti], hf = p1f[fi];
    if (d + 1 + (ht > hf ? ht : hf) > bound) continue;
    p1path[d] = m;
    if (dfs1(d + 1, nt, nf, ns, cpMove[cb + m], (m / 3) | 0, bound)) return true;
    if (aborted) return false;
  }
  return false;
}

/** Collapses consecutive turns of one face (U U2 -> U', U2 U2 -> nothing, ...). */
function reduce(moves: number[]): number[] {
  const out: number[] = [];
  for (const m of moves) {
    const face = (m / 3) | 0;
    const power = m % 3;
    if (out.length > 0) {
      const p = out[out.length - 1];
      if (((p / 3) | 0) === face) {
        const sum = ((p % 3) + 1 + power + 1) % 4; // quarter-turn counts add mod 4
        out.pop();
        if (sum === 1) out.push(face * 3 + 0);
        else if (sum === 2) out.push(face * 3 + 1);
        else if (sum === 3) out.push(face * 3 + 2);
        continue;
      }
    }
    out.push(m);
  }
  return out;
}

/**
 * Two-phase IDA*: phase-1 bounds ascend from the heuristic, every phase-1 leaf is
 * completed by the cheapest phase-2 sequence, and only strictly shorter totals
 * replace the incumbent. Work is bounded by a node count, never by the clock.
 */
function solveCube(cp: Uint8Array, co: Uint8Array, ep: Uint8Array, eo: Uint8Array, budget: number): number[] {
  const twist = encodeTwist(co);
  const flip = encodeFlip(eo);
  const slice = COMB[sliceMask(ep)];
  const cpI = rankPerm(cp, 8, 0);
  rootEp.set(ep);

  nodes = 0; nodeCap = budget; aborted = false;
  bestMoves = []; bestLen = 24;

  const hStart = Math.max(p1t[twist * SLICE_N + slice], p1f[flip * SLICE_N + slice]);
  if (hStart === 0 && twist === 0 && flip === 0 && slice === 0) atLeaf(0, cpI);
  for (let bound = Math.max(hStart, 1); bound < bestLen; bound++) {
    dfs1(0, twist, flip, slice, cpI, -1, bound);
    if (aborted) break;
  }
  return bestMoves;
}

/* ------------------------------------------------------------------ facelets */

const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];

function parseCube(text: string): { cp: Uint8Array; co: Uint8Array; ep: Uint8Array; eo: Uint8Array } {
  const s = text.trim();
  if (s.length !== 54) throw new Error('cube.txt is not 54 facelets');
  const cp = new Uint8Array(8), co = new Uint8Array(8), ep = new Uint8Array(12), eo = new Uint8Array(12);
  for (let i = 0; i < 8; i++) {
    // Orientation is the slot of the U/D sticker: 0 on the U/D face, else 1 or 2.
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) throw new Error('bad corner at ' + i);
    const c0 = s[CORNER_FACELET[i][ori]];
    const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    cp[i] = CORNER_COLOR.findIndex((col) => col[0] === c0 && col[1] === c1 && col[2] === c2);
    if (cp[i] < 0) throw new Error('bad corner at ' + i);
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const c0 = s[EDGE_FACELET[i][0]], c1 = s[EDGE_FACELET[i][1]];
    let found = false;
    for (let j = 0; j < 12 && !found; j++) {
      const col = EDGE_COLOR[j];
      if (c0 === col[0] && c1 === col[1]) { ep[i] = j; eo[i] = 0; found = true; }
      else if (c0 === col[1] && c1 === col[0]) { ep[i] = j; eo[i] = 1; found = true; }
    }
    if (!found) throw new Error('bad edge at ' + i);
  }
  return { cp, co, ep, eo };
}

function moveName(m: number): string {
  const face = FACES[(m / 3) | 0];
  const p = m % 3;
  return p === 0 ? face : p === 1 ? face + '2' : face + "'";
}

/** Applies moves to a copy of the cubie state; used only to confirm the answer. */
function appliesTo(cp0: Uint8Array, co0: Uint8Array, ep0: Uint8Array, eo0: Uint8Array, moves: number[]): boolean {
  const cp = cp0.slice(), co = co0.slice(), ep = ep0.slice(), eo = eo0.slice();
  const ncp = new Uint8Array(8), nco = new Uint8Array(8), nep = new Uint8Array(12), neo = new Uint8Array(12);
  for (const m of moves) {
    for (let i = 0; i < 8; i++) { ncp[i] = cp[M_CP[m * 8 + i]]; nco[i] = (co[M_CP[m * 8 + i]] + M_CO[m * 8 + i]) % 3; }
    for (let i = 0; i < 12; i++) { nep[i] = ep[M_EP[m * 12 + i]]; neo[i] = (eo[M_EP[m * 12 + i]] + M_EO[m * 12 + i]) % 2; }
    cp.set(ncp); co.set(nco); ep.set(nep); eo.set(neo);
  }
  for (let i = 0; i < 8; i++) if (cp[i] !== i || co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (ep[i] !== i || eo[i] !== 0) return false;
  return true;
}

/* ---------------------------------------------------------------------- main */

buildPhase1();
buildPhase2();

const ids = readdirSync(INPUT_DIR).filter((n) => /^i[0-9]{3}$/.test(n)).sort();
mkdirSync(OUTPUT_DIR, { recursive: true });

/** Node budget per cube: deterministic, spent by node count, never by clock. */
const BUDGET = Number(process.env.MAKEFUN_NODE_BUDGET ?? 3000000);

for (const id of ids) {
  const cube = parseCube(readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8'));
  const raw = solveCube(cube.cp, cube.co, cube.ep, cube.eo, BUDGET);
  const moves = reduce(raw);
  if (!appliesTo(cube.cp, cube.co, cube.ep, cube.eo, moves)) {
    process.stderr.write('warning: ' + id + ' solution did not verify\n');
  }
  const dir = join(OUTPUT_DIR, id);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  process.stderr.write(id + ': ' + moves.length + ' moves, ' + nodes + ' nodes\n');
}
