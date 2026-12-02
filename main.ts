// Nonogram solver — entry for make.fun's nonogram-solver-01-run-20261202.
//
// One run answers a whole set of 10 paint-by-numbers puzzles:
//   node main.ts
// reads  /input/<id>/puzzle.txt  and writes /output/<id>/solution.txt
// ('#' filled, '.' empty, one line per row). A puzzle only scores when
// every row and column clue is satisfied, so the program has to produce a
// complete grid, not a half-filled one.
//
// How it works, in outline:
//   * Line resolution. For a single row or column, a forward/backward
//     dynamic program over the clue's blocks finds every cell that is
//     forced filled or forced empty in all placements consistent with
//     what is known so far.
//   * Settling. Solved lines wake up the lines crossing them, through a
//     work queue, until nothing moves any more.
//   * Probing. When settling stalls, each unknown cell is tried both
//     ways on a scratch copy; a side that dead-ends rules the cell out,
//     and whatever both sides agree on is kept.
//   * Search. Depth-first search with settling and probing at every node,
//     branching on a cell from the line with the fewest cells left open.
//   * The whole run is budgeted in line resolutions, never in wall-clock
//     time, so two runs over one set write exactly the same bytes.
//     Cheap puzzles are attempted first, so the easy points are banked
//     before the big grids get their share of the budget.
//
// Node 22, erasable TypeScript only (no enums, no parameter properties),
// no dependencies, nothing read outside /input and /bot.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states. UNKNOWN means "not decided yet".
const CELL_UNKNOWN = 0;
const CELL_FILLED = 1;
const CELL_EMPTY = 2;

// What a grid looks like after a round of work.
type Outcome = 'done' | 'open' | 'dead';

interface PuzzleSpec {
  id: string;
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

/** Parse one puzzle.txt into its size and its row/column clues. */
function parsePuzzle(id: string, text: string): PuzzleSpec {
  const lines = text.trim().split('\n');
  const head = lines[0]!.split(' ');
  const width = Number(head[0]);
  const height = Number(head[1]);
  const clueOf = (line: string): number[] =>
    line.trim() === '0' ? [] : line.trim().split(' ').map(Number);
  return {
    id,
    width,
    height,
    rowClues: lines.slice(1, 1 + height).map(clueOf),
    colClues: lines.slice(1 + height, 1 + height + width).map(clueOf),
  };
}

/** The block lengths of one fully known line, left to right. */
function blocksOf(line: Int8Array): number[] {
  const blocks: number[] = [];
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === CELL_FILLED) run++;
    else if (run > 0) {
      blocks.push(run);
      run = 0;
    }
  }
  if (run > 0) blocks.push(run);
  return blocks;
}

function sameBlocks(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/** Whether a line with no unknowns left matches its clue. */
function lineFits(line: Int8Array, clue: number[]): boolean {
  let j = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === CELL_FILLED) run++;
    else if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
      run = 0;
    }
  }
  if (run > 0) {
    if (j >= clue.length || clue[j] !== run) return false;
    j++;
  }
  return j === clue.length;
}

/** Render a grid as the answer file: '#' / '.' lines, trailing newline. */
function renderGrid(p: PuzzleSpec, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let line = '';
    for (let x = 0; x < p.width; x++) {
      line += grid[y * p.width + x] === CELL_FILLED ? '#' : '.';
    }
    out.push(line);
  }
  return out.join('\n') + '\n';
}

/**
 * Solver for a single puzzle. All scratch buffers are allocated once in
 * the constructor and reused, so resolving a line allocates nothing; the
 * only budget is `spent`, a count of line resolutions, which keeps runs
 * deterministic.
 */
class Engine {
  readonly width: number;
  readonly height: number;
  readonly rowClues: number[][];
  readonly colClues: number[][];
  readonly limit: number;
  spent = 0;
  exhausted = false;
  answer: Int8Array | null = null;

  // Scratch for the line DP: stride = longest line + 1, K = most blocks.
  private readonly stride: number;
  private readonly maxBlocks: number;
  private readonly fwd: Uint8Array;
  private readonly bwd: Uint8Array;
  private readonly emptyBefore: Int32Array;
  private readonly filledBefore: Int32Array;
  private readonly mayBeEmpty: Uint8Array;
  private readonly cover: Int32Array;
  private readonly rowLine: Int8Array;
  private readonly rowResult: Int8Array;
  private readonly colLine: Int8Array;
  private readonly colResult: Int8Array;

  constructor(p: PuzzleSpec, limit: number) {
    this.width = p.width;
    this.height = p.height;
    this.rowClues = p.rowClues;
    this.colClues = p.colClues;
    this.limit = limit;
    const longest = Math.max(p.width, p.height);
    let most = 0;
    for (const c of [...p.rowClues, ...p.colClues]) {
      if (c.length > most) most = c.length;
    }
    this.stride = longest + 1;
    this.maxBlocks = most;
    this.fwd = new Uint8Array((most + 1) * this.stride);
    this.bwd = new Uint8Array((most + 1) * this.stride);
    this.emptyBefore = new Int32Array(longest + 1);
    this.filledBefore = new Int32Array(longest + 1);
    this.mayBeEmpty = new Uint8Array(longest);
    this.cover = new Int32Array(longest + 1);
    this.rowLine = new Int8Array(p.width);
    this.rowResult = new Int8Array(p.width);
    this.colLine = new Int8Array(p.height);
    this.colResult = new Int8Array(p.height);
  }

  /**
   * Resolve one line exactly. `line` holds the cells known so far,
   * `clue` its block lengths; `out` receives the forced cells (known
   * cells copied through, decided cells filled in). Returns false when
   * no placement of the blocks fits the known cells.
   *
   * Two tables: fwd[j][i] says the first j blocks fit inside line[0, i),
   * bwd[j][i] says blocks j..k-1 fit inside line[i, L). A cell may be
   * empty when some split of the blocks fits around it; it may be filled
   * when some block covers it with both sides fitting.
   */
  resolveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const S = this.stride;
    const fwd = this.fwd;
    const bwd = this.bwd;
    fwd.fill(0);
    bwd.fill(0);

    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === CELL_EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === CELL_FILLED ? 1 : 0);
    }
    const noFilled = (a: number, b: number): boolean =>
      filledBefore[b]! - filledBefore[a]! === 0;
    const noEmpty = (a: number, b: number): boolean =>
      emptyBefore[b]! - emptyBefore[a]! === 0;

    // Forward: first j blocks inside the prefix.
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * S;
      const prev = (j - 1) * S;
      for (let i = 1; i <= L; i++) {
        // Cell i-1 stays empty, or block j-1 ends exactly at i.
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== CELL_FILLED;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s] === 1;
            else ok = s >= 1 && line[s - 1] !== CELL_FILLED && fwd[prev + s - 1] === 1;
          }
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * S + L] !== 1) return false;

    // Backward: blocks j..k-1 inside the suffix.
    for (let i = 0; i <= L; i++) bwd[k * S + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * S;
      const next = (j + 1) * S;
      for (let i = L - 1; i >= 0; i--) {
        // Cell i stays empty, or block j starts exactly at i.
        let ok = line[i] !== CELL_FILLED && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * S + e] === 1;
            else ok = e < L && line[e] !== CELL_FILLED && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }

    // A cell may stay empty when some split of the blocks fits around it.
    const mayBeEmpty = this.mayBeEmpty;
    for (let c = 0; c < L; c++) {
      if (line[c] === CELL_FILLED) {
        mayBeEmpty[c] = 0;
        continue;
      }
      let ce = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * S + c] === 1 && bwd[j * S + c + 1] === 1) {
          ce = 1;
          break;
        }
      }
      mayBeEmpty[c] = ce;
    }

    // A cell may be filled when some block covers it in a fitting placement.
    // Sweep a difference array over every fitting block position.
    const cover = this.cover;
    cover.fill(0);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const base = j * S;
      const next = (j + 1) * S;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== CELL_FILLED && fwd[base + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * S + e] === 1 : e < L && line[e] !== CELL_FILLED && bwd[next + e + 1] === 1;
        if (!right) continue;
        cover[s]!++;
        cover[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += cover[c]!;
      if (line[c] === CELL_FILLED) {
        out[c] = CELL_FILLED;
        continue;
      }
      const canFill = run > 0;
      const canBlank = mayBeEmpty[c] === 1;
      if (!canFill && !canBlank) return false;
      out[c] = canFill && canBlank ? CELL_UNKNOWN : canFill ? CELL_FILLED : CELL_EMPTY;
    }
    return true;
  }

  /** Whether a complete grid satisfies every row and column clue. */
  checkGrid(grid: Int8Array): boolean {
    const { width, height } = this;
    for (let y = 0; y < height; y++) {
      if (!sameBlocks(blocksOf(grid.subarray(y * width, (y + 1) * width)), this.rowClues[y]!)) {
        return false;
      }
    }
    const col = new Int8Array(height);
    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) col[y] = grid[y * width + x]!;
      if (!sameBlocks(blocksOf(col), this.colClues[x]!)) return false;
    }
    return true;
  }

  /**
   * Settle a grid: resolve lines until nothing moves. Lines wait in two
   * queues (rows, columns); solving a line wakes the lines crossing the
   * cells it changed. `seedCell` limits the first wake-up to one row and
   * one column (-1 wakes everything). A line with no open cells left is
   * checked against its clue directly, since a line filled in from the
   * other direction can already be dead without ever being resolved.
   */
  settle(grid: Int8Array, seedCell: number): Outcome {
    const { width, height } = this;
    const rowQueue: number[] = [];
    const colQueue: number[] = [];
    const rowMarked = new Uint8Array(height);
    const colMarked = new Uint8Array(width);
    if (seedCell < 0) {
      for (let y = 0; y < height; y++) {
        rowQueue.push(y);
        rowMarked[y] = 1;
      }
      for (let x = 0; x < width; x++) {
        colQueue.push(x);
        colMarked[x] = 1;
      }
    } else {
      const y = (seedCell / width) | 0;
      const x = seedCell % width;
      rowQueue.push(y);
      rowMarked[y] = 1;
      colQueue.push(x);
      colMarked[x] = 1;
    }
    let rowHead = 0;
    let colHead = 0;
    while (rowHead < rowQueue.length || colHead < colQueue.length) {
      while (rowHead < rowQueue.length) {
        const y = rowQueue[rowHead++]!;
        rowMarked[y] = 0;
        let open = 0;
        for (let x = 0; x < width; x++) {
          const v = grid[y * width + x]!;
          this.rowLine[x] = v;
          if (v === CELL_UNKNOWN) open++;
        }
        if (open === 0) {
          if (!lineFits(this.rowLine, this.rowClues[y]!)) return 'dead';
          continue;
        }
        if (++this.spent > this.limit) {
          this.exhausted = true;
          return 'open';
        }
        if (!this.resolveLine(this.rowLine, this.rowClues[y]!, this.rowResult)) return 'dead';
        for (let x = 0; x < width; x++) {
          if (this.rowResult[x] !== this.rowLine[x]) {
            grid[y * width + x] = this.rowResult[x]!;
            if (!colMarked[x]) {
              colMarked[x] = 1;
              colQueue.push(x);
            }
          }
        }
      }
      while (colHead < colQueue.length) {
        const x = colQueue[colHead++]!;
        colMarked[x] = 0;
        let open = 0;
        for (let y = 0; y < height; y++) {
          const v = grid[y * width + x]!;
          this.colLine[y] = v;
          if (v === CELL_UNKNOWN) open++;
        }
        if (open === 0) {
          if (!lineFits(this.colLine, this.colClues[x]!)) return 'dead';
          continue;
        }
        if (++this.spent > this.limit) {
          this.exhausted = true;
          return 'open';
        }
        if (!this.resolveLine(this.colLine, this.colClues[x]!, this.colResult)) return 'dead';
        for (let y = 0; y < height; y++) {
          if (this.colResult[y] !== this.colLine[y]) {
            grid[y * width + x] = this.colResult[y]!;
            if (!rowMarked[y]) {
              rowMarked[y] = 1;
              rowQueue.push(y);
            }
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === CELL_UNKNOWN) return 'open';
    }
    return this.checkGrid(grid) ? 'done' : 'dead';
  }

  /** One trial: set a cell on a copy of the grid and settle from it. */
  private tryCell(
    grid: Int8Array,
    cell: number,
    value: number,
  ): { grid: Int8Array; outcome: Outcome } {
    const copy = grid.slice();
    copy[cell] = value;
    return { grid: copy, outcome: this.settle(copy, cell) };
  }

  /**
   * Probe a settled grid: try every open cell both ways. A side that
   * dead-ends rules the cell out (the other side's settled grid is kept);
   * what both sides agree on is kept and the grid is settled again.
   * Passes repeat until a full pass changes nothing.
   */
  probe(grid: Int8Array): { outcome: Outcome; changed: boolean } {
    let changedAny = false;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.exhausted) return { outcome: 'open', changed: changedAny };
        if (grid[cell] !== CELL_UNKNOWN) continue;
        const filled = this.tryCell(grid, cell, CELL_FILLED);
        if (this.exhausted) return { outcome: 'open', changed: changedAny };
        if (filled.outcome === 'done') {
          grid.set(filled.grid);
          return { outcome: 'done', changed: true };
        }
        if (filled.outcome === 'dead') {
          // Filled is impossible: keep the empty side's settled grid.
          const empty = this.tryCell(grid, cell, CELL_EMPTY);
          if (this.exhausted) return { outcome: 'open', changed: changedAny };
          if (empty.outcome === 'done') {
            grid.set(empty.grid);
            return { outcome: 'done', changed: true };
          }
          if (empty.outcome === 'dead') return { outcome: 'dead', changed: changedAny };
          grid.set(empty.grid);
          moved = true;
          changedAny = true;
          continue;
        }
        const empty = this.tryCell(grid, cell, CELL_EMPTY);
        if (this.exhausted) return { outcome: 'open', changed: changedAny };
        if (empty.outcome === 'done') {
          grid.set(empty.grid);
          return { outcome: 'done', changed: true };
        }
        if (empty.outcome === 'dead') {
          grid.set(filled.grid);
          moved = true;
          changedAny = true;
          continue;
        }
        // Both sides stall: keep the cells they agree on, then settle.
        let agreed = false;
        for (let i = 0; i < grid.length; i++) {
          if (
            grid[i] === CELL_UNKNOWN &&
            filled.grid[i] !== CELL_UNKNOWN &&
            filled.grid[i] === empty.grid[i]
          ) {
            grid[i] = filled.grid[i]!;
            agreed = true;
          }
        }
        if (agreed) {
          moved = true;
          changedAny = true;
          const settled = this.settle(grid, -1);
          if (settled !== 'open') return { outcome: settled, changed: true };
          if (this.exhausted) return { outcome: 'open', changed: true };
        }
      }
    }
    return { outcome: 'open', changed: changedAny };
  }

  /** First open cell of the line (row, then column) with fewest open cells. */
  private pickBranch(grid: Int8Array): number {
    const { width, height } = this;
    let best = -1;
    let bestOpen = Infinity;
    for (let y = 0; y < height; y++) {
      let open = 0;
      let first = -1;
      for (let x = 0; x < width; x++) {
        if (grid[y * width + x] === CELL_UNKNOWN) {
          open++;
          if (first < 0) first = y * width + x;
        }
      }
      if (open > 0 && open < bestOpen) {
        bestOpen = open;
        best = first;
        if (open === 1) return best;
      }
    }
    for (let x = 0; x < width; x++) {
      let open = 0;
      let first = -1;
      for (let y = 0; y < height; y++) {
        if (grid[y * width + x] === CELL_UNKNOWN) {
          open++;
          if (first < 0) first = y * width + x;
        }
      }
      if (open > 0 && open < bestOpen) {
        bestOpen = open;
        best = first;
        if (open === 1) return best;
      }
    }
    return best;
  }

  /**
   * Depth-first search. A node settles, then probes; only then does it
   * branch, on one cell. `seedCell` is the cell just branched on (-1 at
   * the root), so settling starts from its row and column alone.
   */
  private search(grid: Int8Array, seedCell: number): boolean {
    const settled = this.settle(grid, seedCell);
    if (this.exhausted || settled === 'dead') return false;
    if (settled === 'done') {
      this.answer = grid;
      return true;
    }
    const probed = this.probe(grid);
    if (this.exhausted) return false;
    if (probed.outcome === 'done') {
      this.answer = grid;
      return true;
    }
    if (probed.outcome === 'dead') return false;
    const cell = this.pickBranch(grid);
    if (cell < 0) return false;
    for (const value of [CELL_FILLED, CELL_EMPTY]) {
      const next = grid.slice();
      next[cell] = value;
      if (this.search(next, cell)) return true;
      if (this.exhausted) return false;
    }
    return false;
  }

  /**
   * Solve the puzzle inside the work budget. Returns the solved grid, or
   * the root grid after settling (open cells written out as empty by the
   * caller) when the budget runs out.
   */
  run(): Int8Array {
    const grid = new Int8Array(this.width * this.height);
    this.spent = 0;
    this.exhausted = false;
    this.answer = null;
    this.search(grid, -1);
    return this.answer ?? grid;
  }
}

/**
 * Work budget (line resolutions) for one puzzle, by its cell count. The
 * driver also caps the whole run (RUN_WORK below) and hands each puzzle
 * the smaller of its cap and what is left, so the run's wall time stays
 * far inside the 60-second budget even if every puzzle burns its cap.
 */
function workCap(cells: number): number {
  if (cells <= 625) return 60_000;
  if (cells <= 900) return 120_000;
  if (cells <= 2500) return 200_000;
  return 120_000;
}

/** The run's whole work pool, in line resolutions. At the roughly 50
 *  microseconds a line resolution costs worst case, this is about 30
 *  seconds of wall time. */
const RUN_WORK = 600_000;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT_DIR).sort();
const puzzles: PuzzleSpec[] = ids.map((id) =>
  parsePuzzle(id, readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')),
);
// Smallest first: bank the cheap points before the big grids, and hand
// each puzzle the smaller of its cap and the pool that is left.
puzzles.sort(
  (a, b) => a.width * a.height - b.width * b.height || (a.id < b.id ? -1 : 1),
);

let pool = RUN_WORK;
for (const p of puzzles) {
  const engine = new Engine(p, Math.min(workCap(p.width * p.height), pool));
  const grid = engine.run();
  pool -= engine.spent;
  mkdirSync(join(OUTPUT_DIR, p.id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, p.id, 'solution.txt'), renderGrid(p, grid));
}
