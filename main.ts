// Nonogram solver entry for make.fun bounty nonogram-solver-01-run-20261202.
// Strategy: exact DP line solving to a fixed point, then budgeted probing
// (each unknown cell tried both ways; a value that contradicts is ruled out),
// then depth-first search branching on the most constrained line (fewest
// unknown cells): its placements while there are few of them, else one cell,
// FILLED first. Search is incremental: only the branch's lines re-solve.
// Deterministic: work is budgeted by counted line solves and search nodes,
// never by the clock, so two runs write identical bytes.
// Node 22 builtins only, no dependencies.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Branch on a line's placements only while it has at most this many; count
// placements only up to this cap when choosing the branch line.
const PLACE_BRANCH_MAX = 16;
const PLACE_COUNT_CAP = 64;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

/** puzzle.txt's text: line 1 "width height", then row clues, then column clues. */
function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

/** The block lengths of one line of cells (FILLED runs). */
function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Whether a full grid satisfies every clue. */
function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const W = puzzle.width;
  const H = puzzle.height;
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    if (!sameClue(lineClue(buf.subarray(0, W)), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    if (!sameClue(lineClue(buf.subarray(0, H)), puzzle.cols[x])) return false;
  }
  return true;
}

/** Reusable scratch for the DP line solver, sized to the puzzle's maxima. */
type LineScratch = {
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
};

function makeLineScratch(maxLen: number, maxK: number): LineScratch {
  return {
    emptyBefore: new Int32Array(maxLen + 1),
    filledBefore: new Int32Array(maxLen + 1),
    fwd: new Uint8Array((maxK + 1) * (maxLen + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxLen + 2)),
    canEmpty: new Uint8Array(maxLen),
    fillMark: new Int32Array(maxLen + 1),
  };
}

/**
 * One line solved exactly: `line` against `clue`; every arrangement of the
 * blocks consistent with it weighed. Writes the cells every arrangement
 * agrees on into `out` and answers true, or false when no arrangement fits.
 * (DP over block placements, forward/backward reachability.)
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array, ls: LineScratch): boolean {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = ls;
  // Scratch is reused across calls: every cell this DP reads must be written
  // or zeroed here first (fresh allocation would give zeros).
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  fwd.fill(0, 0, (k + 1) * (L + 1));
  bwd.fill(0, 0, (k + 1) * (L + 2));
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  canEmpty.fill(0, 0, L);
  fillMark.fill(0, 0, L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

type PropStatus = 'solved' | 'stuck' | 'contradiction';

/** Scratch buffers reused across propagate/probe for one puzzle. */
type Scratch = {
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  ls: LineScratch;
};

function makeScratch(puzzle: Puzzle): Scratch {
  let maxK = 0;
  for (const c of puzzle.rows) maxK = Math.max(maxK, c.length);
  for (const c of puzzle.cols) maxK = Math.max(maxK, c.length);
  return {
    rowDirty: new Uint8Array(puzzle.height),
    colDirty: new Uint8Array(puzzle.width),
    rowBuf: new Int8Array(puzzle.width),
    rowOut: new Int8Array(puzzle.width),
    colBuf: new Int8Array(puzzle.height),
    colOut: new Int8Array(puzzle.height),
    ls: makeLineScratch(Math.max(puzzle.width, puzzle.height), maxK),
  };
}

/**
 * Line solving to a fixed point on `grid` (changed in place), from the dirty
 * lines given (all of them by default). {status, work}: work counts the line
 * solves spent; it stops at `budget` with status 'stuck'.
 */
function lineSolve(
  puzzle: Puzzle,
  grid: Int8Array,
  sc: Scratch,
  budget: number,
  dirtyRows: Uint8Array | null,
  dirtyCols: Uint8Array | null,
): { status: PropStatus; work: number } {
  const W = puzzle.width;
  const H = puzzle.height;
  const rowDirty = dirtyRows ?? sc.rowDirty.fill(1);
  const colDirty = dirtyCols ?? sc.colDirty.fill(1);
  const { rowBuf, rowOut, colBuf, colOut, ls } = sc;
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, puzzle.rows[y], rowOut, ls)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, puzzle.cols[x], colOut, ls)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

/** Line solving with one cell set, on a copy: the copy and its status. */
function trial(
  puzzle: Puzzle,
  grid: Int8Array,
  sc: Scratch,
  cell: number,
  value: number,
  budget: number,
): { grid: Int8Array; status: PropStatus; work: number } {
  const g = grid.slice();
  g[cell] = value;
  const W = puzzle.width;
  const H = puzzle.height;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(puzzle, g, sc, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

/**
 * Probing on `grid` (changed in place), within `budget` line solves: line
 * solving, then each unknown cell tried filled and empty; a value that
 * contradicts is ruled out (the other set), the cells both trials agree on
 * are set, and it goes on until a full pass moves nothing. Partial progress
 * is kept when the budget runs out.
 */
function probe(
  puzzle: Puzzle,
  grid: Int8Array,
  sc: Scratch,
  budget: number,
): { status: PropStatus; work: number } {
  let work = 0;
  let r = lineSolve(puzzle, grid, sc, budget, null, null);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, sc, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(puzzle, grid, sc, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = lineSolve(puzzle, grid, sc, budget - work, null, null);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

/**
 * Enumerate a line's placements consistent with its known cells, counting
 * up to cap + 1 and storing at most storeLimit of them (each a full line:
 * FILLED where a block sits, EMPTY elsewhere). Deterministic order.
 */
function enumPlacements(
  line: Int8Array,
  clue: number[],
  cap: number,
  storeLimit: number,
): { count: number; placements: Int8Array[] } {
  const L = line.length;
  const k = clue.length;
  let count = 0;
  const placements: Int8Array[] = [];
  const cur = new Int8Array(L);
  const minLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minLen[j] = minLen[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
  const rec = (j: number, pos: number): void => {
    if (count > cap) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      count++;
      if (count <= storeLimit) {
        const p = new Int8Array(L);
        for (let i = 0; i < L; i++) p[i] = cur[i] ? FILLED : EMPTY;
        placements.push(p);
      }
      return;
    }
    const len = clue[j];
    for (let s = pos; s + minLen[j] <= L; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (line[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (j < k - 1 && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = 1;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = 0;
      if (count > cap) return;
    }
  };
  rec(0, 0);
  return { count, placements };
}

type Move = { cells: Int32Array; values: Int8Array };

/** The branch to take from a stuck grid: moves to try, in order. Picks the
 * line with the fewest unknown cells (cheap), enumerates only that line's
 * placements, and branches on the placements while there are few of them,
 * else on one cell of that line, FILLED first. */
function chooseBranch(puzzle: Puzzle, grid: Int8Array): Move[] | null {
  const W = puzzle.width;
  const H = puzzle.height;
  let bestUnknown = Infinity;
  let bestIsRow = true;
  let bestIdx = -1;
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
    if (unknown > 0 && unknown < bestUnknown) {
      bestUnknown = unknown;
      bestIsRow = true;
      bestIdx = y;
    }
  }
  for (let x = 0; x < W; x++) {
    let unknown = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
    if (unknown > 0 && unknown < bestUnknown) {
      bestUnknown = unknown;
      bestIsRow = false;
      bestIdx = x;
    }
  }
  if (bestIdx < 0) return null;
  const len = bestIsRow ? W : H;
  const lineBuf = new Int8Array(len);
  for (let i = 0; i < len; i++) {
    lineBuf[i] = bestIsRow ? grid[bestIdx * W + i] : grid[i * W + bestIdx];
  }
  const clue = bestIsRow ? puzzle.rows[bestIdx] : puzzle.cols[bestIdx];
  const { count, placements } = enumPlacements(lineBuf, clue, PLACE_COUNT_CAP, PLACE_BRANCH_MAX);
  if (count === 0) return null;
  if (count <= PLACE_BRANCH_MAX) {
    const moves: Move[] = [];
    for (const p of placements) {
      const cells = new Int32Array(len);
      const values = new Int8Array(len);
      for (let i = 0; i < len; i++) {
        cells[i] = bestIsRow ? bestIdx * W + i : i * W + bestIdx;
        values[i] = p[i];
      }
      moves.push({ cells, values });
    }
    return moves;
  }
  // Every placement count is large: branch on one cell of the most
  // constrained line, FILLED first.
  let cell = -1;
  if (bestIsRow) {
    for (let x = 0; x < W; x++) {
      if (grid[bestIdx * W + x] === UNKNOWN) {
        cell = bestIdx * W + x;
        break;
      }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + bestIdx] === UNKNOWN) {
        cell = y * W + bestIdx;
        break;
      }
    }
  }
  if (cell < 0) return null;
  return [
    { cells: new Int32Array([cell]), values: new Int8Array([FILLED]) },
    { cells: new Int32Array([cell]), values: new Int8Array([EMPTY]) },
  ];
}

type Frame = { grid: Int8Array; moves: Move[]; next: number };

/** Solve one puzzle: propagate, probe within budget, then DFS within budget. */
function solvePuzzle(
  puzzle: Puzzle,
  probeBudget: number,
  nodeBudget: number,
): { grid: Int8Array; solved: boolean; nodes: number; probeWork: number } {
  const W = puzzle.width;
  const H = puzzle.height;
  const sc = makeScratch(puzzle);
  const root = new Int8Array(W * H);
  const pr = probe(puzzle, root, sc, probeBudget);
  if (pr.status === 'solved') return { grid: root, solved: true, nodes: 0, probeWork: pr.work };
  if (pr.status === 'contradiction') return { grid: root, solved: false, nodes: 0, probeWork: pr.work };
  const rootMoves = chooseBranch(puzzle, root);
  if (!rootMoves) return { grid: root, solved: false, nodes: 0, probeWork: pr.work };
  const stack: Frame[] = [{ grid: root, moves: rootMoves, next: 0 }];
  let nodes = 0;
  while (stack.length > 0) {
    const fr = stack[stack.length - 1];
    if (fr.next >= fr.moves.length) {
      stack.pop();
      continue;
    }
    if (nodes >= nodeBudget) break;
    nodes++;
    const move = fr.moves[fr.next];
    fr.next++;
    const child = fr.grid.slice();
    // The parent is at a fixed point, so only the branch's changed cells
    // and their lines need re-solving.
    const dirtyR = new Uint8Array(H);
    const dirtyC = new Uint8Array(W);
    for (let i = 0; i < move.cells.length; i++) {
      const cell = move.cells[i];
      if (child[cell] !== move.values[i]) {
        child[cell] = move.values[i];
        dirtyR[(cell / W) | 0] = 1;
        dirtyC[cell % W] = 1;
      }
    }
    const st = lineSolve(puzzle, child, sc, Infinity, dirtyR, dirtyC);
    if (st.status === 'solved') return { grid: child, solved: true, nodes, probeWork: pr.work };
    if (st.status === 'contradiction') continue;
    const moves = chooseBranch(puzzle, child);
    if (!moves) continue;
    stack.push({ grid: child, moves, next: 0 });
  }
  return { grid: root, solved: false, nodes, probeWork: pr.work };
}

/** Work budgets per puzzle, scaled to its size (cells). */
function probeBudgetFor(puzzle: Puzzle): number {
  return 50000 + puzzle.width * puzzle.height * 20;
}

function nodeBudgetFor(puzzle: Puzzle): number {
  return 200 + Math.floor(puzzle.width * puzzle.height * 0.8);
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle, probeBudgetFor(puzzle), nodeBudgetFor(puzzle));
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
