// Offline counterpart of scorecard.data.prepare and ScoreScale.
(() => {
  "use strict";

  const lateCounts = new Set([
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
  ]);

  function lookup(name, value, { cuts, points }) {
    const missing = value === null || (name === "age" && value === 0)
      || (lateCounts.has(name) && (value === 96 || value === 98));
    if (missing) return { name, points: points[cuts.length + 1], bin: "Missing" };
    if (!Number.isFinite(value) || value < 0) {
      throw new TypeError(`${name} must be a nonnegative number or null.`);
    }

    // A value equal to a cut belongs to the interval ending at that cut.
    let i = 0;
    while (i < cuts.length && value > cuts[i]) i++;
    let bin = "All observed values";
    if (cuts.length) {
      if (i === 0) bin = `≤ ${cuts[0]}`;
      else if (i === cuts.length) bin = `> ${cuts[i - 1]}`;
      else bin = `(${cuts[i - 1]}, ${cuts[i]}]`;
    }
    return { name, points: points[i], bin };
  }

  class ScoreEngine {
    constructor({ base, scale, features }) {
      const { base_score, good_bad_odds, pdo } = scale;
      if (![base, base_score, good_bad_odds, pdo].every(Number.isFinite)
          || good_bad_odds <= 0 || pdo <= 0) {
        throw new RangeError("Invalid score scale.");
      }
      this.base = base;
      this.scale = scale;
      this.rules = Object.entries(features);
      for (const [name, { cuts, points }] of this.rules) {
        if (points.length !== cuts.length + 2 || !points.every(Number.isFinite)
            || cuts.some((c, i) => !Number.isFinite(c) || (i && c <= cuts[i - 1]))) {
          throw new RangeError(`Invalid bins for ${name}.`);
        }
      }
    }

    score(profile) {
      const contributions = this.rules.map(([name, rule]) => lookup(name, profile[name], rule));
      const score = contributions.reduce((total, item) => total + item.points, this.base);
      const { base_score, good_bad_odds, pdo } = this.scale;
      const logOdds = Math.log(good_bad_odds) + (score - base_score) * Math.LN2 / pdo;
      return { score, pd: 1 / (1 + Math.exp(logOdds)), contributions };
    }

    bounds() {
      let min = this.base, max = this.base;
      for (const [, { points }] of this.rules) {
        min += Math.min(...points);
        max += Math.max(...points);
      }
      return { min, max };
    }
  }

  if (typeof module !== "undefined" && module.exports) module.exports = ScoreEngine;
  else globalThis.ScoreEngine = ScoreEngine;
})();
