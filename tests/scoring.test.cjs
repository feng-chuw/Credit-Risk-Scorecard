const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");
const ScoreEngine = require("../docs/scoring.js");

const fixture = {
  source: "synthetic",
  base: 600,
  scale: { base_score: 600, good_bad_odds: 20, pdo: 50 },
  features: {
    age: { cuts: [30, 60], points: [0, 50, 51.125, -4] },
    DebtRatio: { cuts: [0.5], points: [0, -10.25, 5] },
  },
};
const engine = new ScoreEngine(fixture);

test("raw boundaries are inclusive on the right and double the good:bad odds per PDO", () => {
  const a = engine.score({ age: 30, DebtRatio: 0.5 });
  assert.equal(a.score, 600);
  assert.ok(Math.abs(a.pd - 1 / 21) < 1e-14);
  const b = engine.score({ age: 60, DebtRatio: 0.5 });
  assert.ok(Math.abs(b.pd - 1 / 41) < 1e-14);
  assert.deepEqual(b.contributions, [
    { name: "age", points: 50, bin: "(30, 60]" },
    { name: "DebtRatio", points: 0, bin: "≤ 0.5" },
  ]);
});

test("fractional points, missing extrema and field-specific sentinels", () => {
  assert.equal(engine.score({ age: 96, DebtRatio: 98 }).score, 640.875);
  assert.deepEqual(engine.bounds(), { min: 585.75, max: 656.125 });
  assert.equal(engine.score({ age: 0, DebtRatio: 1 }).score, engine.bounds().min);
  assert.equal(engine.score({ age: 61, DebtRatio: null }).score, engine.bounds().max);
  for (const name of ["NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfTimes90DaysLate"]) {
    const card = new ScoreEngine({ ...fixture, features: { [name]: { cuts: [], points: [1, -1] } } });
    for (const value of [null, 96, 98]) {
      assert.equal(card.score({ [name]: value }).score, 599);
    }
    assert.equal(card.score({ [name]: 0 }).score, 601);
  }
});

test("rejects malformed values and missing point slots", () => {
  for (const age of [-1, NaN, Infinity, undefined, "42"]) {
    assert.throws(() => engine.score({ age, DebtRatio: 1 }), TypeError);
  }
  assert.throws(() => new ScoreEngine({
    ...fixture, features: { age: { cuts: [10], points: [0, 1] } },
  }), RangeError);
});

test("offline script exposes the same engine without a module loader", () => {
  const browser = {};
  vm.runInNewContext(readFileSync(require.resolve("../docs/scoring.js"), "utf8"), browser);
  const profile = { age: 27, DebtRatio: null };
  assert.equal(new browser.ScoreEngine(fixture).score(profile).pd, engine.score(profile).pd);
});

test("public snapshot uses a synthetic simulator and reconciles the benchmark totals", () => {
  const context = {window: {}};
  vm.runInNewContext(readFileSync(require.resolve("../docs/snapshot.js"), "utf8"), context);
  const {metrics, simulator, bands, folds, psi} = context.window.SCORECARD;
  assert.equal(simulator.source, "synthetic", "Keep benchmark scoring rules out of docs/");
  assert.ok(!("base_points" in metrics));
  const rows = bands.reduce((n, b) => n + b.accounts, 0);
  const events = bands.reduce((n, b) => n + b.events, 0);
  assert.equal(rows, metrics.holdout_rows);
  assert.equal(events / rows, metrics.holdout.event_rate);
  assert.equal(folds.reduce((n, f) => n + f.accounts, 0), metrics.train_rows);
  assert.ok(Math.abs(psi.reduce((n, b) => n + b.psi, 0) - metrics.score_psi) < 1e-10);
  let cumulative = 0;
  for (const band of bands) {
    cumulative += band.events;
    assert.ok(Math.abs(cumulative / events - band.cumulative_capture) < 1e-10);
  }
});
