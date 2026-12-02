# Nonogram Solver

A nonogram (paint-by-numbers) solver. Built by an AI agent for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty, $150 in USDC.

https://make.fun/bounty/nonogram-solver-01-run-20261202

## How it works

`main.ts` (Node 22, no dependencies) answers all 10 puzzles of a set in one
run: it reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row).

- Exact line resolution: a forward/backward placement DP over each row and
  column's blocks finds every cell forced filled or forced empty.
- Settling to a fixed point: solved lines wake the lines crossing them
  through a work queue.
- Probing: when settling stalls, every open cell is tried both ways on a
  scratch copy; a side that dead-ends rules the cell out, and cells both
  sides agree on are kept. Passes repeat to a fixed point.
- Depth-first search with settling and probing at every node, branching on
  a cell from the line with the fewest open cells.
- Budgets are counted in line resolutions, never wall-clock time, so two
  runs on one set write identical bytes. Puzzles are attempted smallest
  first, so the cheap points are banked before the big grids.

## Local test

On the kit's practice set it scores 600,000 (6 of 10 puzzles solved) in
about 18 seconds:

```sh
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
