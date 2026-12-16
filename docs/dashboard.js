/* The browser reads only the bundled aggregate snapshot and scoring rules. */
(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const all = selector => [...document.querySelectorAll(selector)];
  const num = n => n.toLocaleString("en-US");
  const pct = (value, digits = 1) => (100 * value).toFixed(digits) + "%";
  const signed = n => (n > 0 ? "+" : "") + n.toFixed(2);
  const paths = {
    grid: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
    adjust: "M4 7h5m4 0h7M4 17h9m4 0h3M9 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0M13 17a2 2 0 1 0 4 0 2 2 0 1 0-4 0",
    check: "M12 2 3.5 5.5v6q0 6 8.5 10.5 8.5-4.5 8.5-10.5v-6z M8 12l3 3 5-6",
    export: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
    arrow: "M4 12h16m-6-6 6 6-6 6",
    bars: "M4 21V12m7 9V4m7 17V8",
    table: "M3 4h18v16H3zM3 9h18M3 14h18M10 9v11",
    reset: "M3 5v6h6 M3 11A9 9 0 1 1 5 18",
    target: "M21 12a9 9 0 1 1-9-9M17 12a5 5 0 1 1-5-5M12 12l9-9m-4 0v4h4",
    curve: "M3 3v18h18M6 17Q7 5 20 5",
    gap: "M3 20Q7 3 21 3M3 20Q18 20 21 3 M12 7v9",
    error: "M3 3v18h18M7 14l4-4 4 2 6-8",
    share: "M21 13a9 9 0 1 1-10-10v10z M15 2v7h7a9 9 0 0 0-7-7Z"
  };
  const icon = name => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true" fill="none"
    stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
    <path d="${paths[name]}"/></svg>`;

  // UI percentages are converted back to raw ratios before scoring.
  const fields = {
    RevolvingUtilizationOfUnsecuredLines: ["Credit utilization", 150, "%"],
    DebtRatio: ["Debt ratio", 200, "%"],
    MonthlyIncome: ["Monthly income", 20000, "$"],
    "NumberOfTime30-59DaysPastDueNotWorse": ["30–59 days past due", 8],
    "NumberOfTime60-89DaysPastDueNotWorse": ["60–89 days past due", 8],
    NumberOfTimes90DaysLate: ["90+ days past due", 8],
    NumberOfDependents: ["Dependents", 10],
    age: ["Age", 100, "years", 18],
    NumberOfOpenCreditLinesAndLoans: ["Open credit lines & loans", 30],
    NumberRealEstateLoansOrLines: ["Real estate loans & lines", 10]
  };
  // Display units, matching the three rows in examples/borrowers.csv.
  const examples = [
    [18, 32, 5200, 0, 0, 0, 2, 42, 7, 1],
    [92, 32, 5200, 2, 0, 1, 2, 42, 7, 1],
    [50, 45, null, 1, 0, 0, null, 37, 4, 0]
  ];

  function init() {
    const {metrics, bands, folds, psi, features, simulator} = window.SCORECARD;
    const engine = new ScoreEngine(simulator);
    const benchmark = simulator.source === "benchmark";
    const holdout = metrics.holdout;
    const total = bands.reduce((sum, row) => sum + row.accounts, 0);
    const events = bands.reduce((sum, row) => sum + row.events, 0);
    const cumulative = [{size: 0, count: 0, x: 0, y: 0}];
    for (const row of bands) {
      const last = cumulative[cumulative.length - 1];
      const size = last.size + row.accounts, count = last.count + row.events;
      cumulative.push({size, count, x: size / total, y: count / events});
    }
    let active, result;
    const cut = $("cut");
    cut.max = bands.length;
    const buttons = all("#mode button");
    const presets = all(".presets button");

    all("[data-icon]").forEach(el => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
    all(".context").forEach(el => {
      el.textContent = `Two-year serious delinquency  ·  ${num(total)} holdout profiles`;
    });
    $("sim-context").textContent = benchmark
      ? "Private benchmark model  ·  Give Me Some Credit scoring rules"
      : "Synthetic demo model  ·  Overview and Validation use a separate benchmark model.";
    const waves = Array.from({length: 30}, (_, i) =>
      `<path d="M-5 ${25 + i * 3} C95 ${140 + i * 3},140 ${-80 + i * 6},285 ${-25 + 3 * i}"/>`
    ).join("");
    all(".highlight").forEach(el => el.insertAdjacentHTML("afterbegin",
      `<svg aria-hidden="true" viewBox="0 0 270 160" preserveAspectRatio="none" class="waves"
        fill="none" stroke="#74b5ff" stroke-width=".7">${waves}</svg>`));

    $("stats").innerHTML = [
      ["curve", "ROC AUC", holdout.roc_auc.toFixed(4), "Risk discrimination"],
      ["gap", "KS statistic", holdout.ks.toFixed(4), "Maximum separation"],
      ["error", "Brier score", holdout.brier_score.toFixed(5), "Mean squared error"],
      ["share", "Event rate", pct(holdout.event_rate, 2), num(events) + " serious delinquencies"]
    ].map(([symbol, label, value, note]) => `<div class="stat">
      <div class="stat-title">${icon(symbol)}${label}</div>
      <div class="stat-value">${value}</div><p>${note}</p></div>`).join("");

    function fill(slider) {
      const share = (slider.value - slider.min) / (slider.max - slider.min);
      slider.style.setProperty("--fill", pct(share, 2));
    }

    function updateCut() {
      const index = Number(cut.value), {size, count, x, y} = cumulative[index];
      fill(cut);
      $("capture").textContent = pct(y);
      $("capture-text").textContent = `${num(count)} of ${num(events)} events fall within the ${num(size)} highest-risk profiles.`;
      $("cut-label").textContent = pct(x, 0) + " of profiles";
      cut.setAttribute("aria-valuetext", `${index} of ${bands.length} bands, ${pct(y)} of events`);
      $("focus-stats").innerHTML = `<div><p>Event rate</p><strong>${pct(count / size, 2)}</strong></div>
        <div><p>Lift vs. overall</p><strong>${(y / x).toFixed(2)}×</strong></div>`;
      drawGains();
    }

    function frame(id, label, ymax, ticks) {
      const el = $(id), width = el.clientWidth, height = el.clientHeight;
      const left = 42, right = width - 18, bottom = height - 27;
      const x = value => left + (right - left) * value;
      const y = value => bottom - (bottom - 14) * value / ymax;
      let svg = `<svg width="${width}" height="${height}" role="img" aria-label="${label}" fill="currentColor">`;
      for (let i = 0; i <= ticks; i++) {
        const v = i * ymax / ticks;
        svg += `<path stroke="#e3e9f2" d="M${left} ${y(v)}H${right}"/>
          <text x="${left - 10}" y="${y(v) + 4}" text-anchor="end">${pct(v, 0)}</text>`;
      }
      return {el, width, bottom, x, y, svg, left, right};
    }

    function drawGains() {
      const selected = Number(cut.value), point = cumulative[selected];
      const chart = frame("gains", "Cumulative share of events by share of profiles. Use the top risk bands slider to inspect.", 1, 5);
      const {el, width, bottom, x, y, left, right} = chart;
      const ticks = width > 515 ? 10 : 5;
      let svg = chart.svg;
      for (let i = 0; i <= ticks; i++) {
        svg += `<text x="${x(i/ticks)}" y="${bottom + 21}" text-anchor="middle">${pct(i/ticks, 0)}</text>`;
      }
      const line = cumulative.map(p => x(p.x) + " " + y(p.y)).join(" L");
      const cx = x(point.x), cy = y(point.y);
      const placeAbove = cy >= 51;
      const labelX = placeAbove ? Math.max(left, cx - 61) : Math.min(right - 62, cx + 12);
      const labelY = placeAbove ? cy - 40 : cy + 14;
      svg += `<defs><linearGradient id="wash" x2="0" y2="1">
          <stop stop-color="#397bff" stop-opacity=".20"/><stop offset="1" stop-color="#397bff" stop-opacity=".015"/>
        </linearGradient></defs>
        <path d="M${line}V${bottom}Z" fill="url(#wash)"/>
        <path d="M${left} ${bottom}L${right} 14" stroke="#96a6bf" stroke-width="1.6" stroke-dasharray="5 5"/>
        <path d="M${line}" fill="none" stroke="#255fe4" stroke-width="3" stroke-linejoin="round"/>
        <path d="M${cx} ${cy}V${bottom}" stroke="#397bff" stroke-width="1.4" stroke-dasharray="4 4"/>`;
      cumulative.slice(1).forEach(p => {
        svg += `<circle cx="${x(p.x)}" cy="${y(p.y)}" r="3.8" fill="#255fe4" stroke="white" stroke-width="1.6"/>`;
      });
      el.innerHTML = svg + `<circle cx="${cx}" cy="${cy}" r="11" fill="#255fe4" opacity=".15"/>
        <circle cx="${cx}" cy="${cy}" r="6.5" fill="#255fe4" stroke="white" stroke-width="2.5"/>
        <rect x="${labelX}" y="${labelY}" width="62" height="27" rx="6" fill="#255fe4"/>
        <text x="${labelX + 31}" y="${labelY + 18}" text-anchor="middle" fill="white" font-weight="600">${pct(point.y)}</text></svg>`;
      el.onclick = event => {
        const ratio = (event.clientX - el.getBoundingClientRect().left - left) / (right - left);
        let nearest = 1;
        cumulative.forEach((p, i) => {
          if (i && Math.abs(p.x - ratio) < Math.abs(cumulative[nearest].x - ratio)) nearest = i;
        });
        cut.value = nearest;
        updateCut();
      };
    }

    function table(headers, rows) {
      return "<table><thead><tr>" + headers.map(h => `<th scope="col">${h}</th>`).join("") +
        "</tr></thead><tbody>" + rows.map(row =>
          "<tr>" + row.map(v => `<td>${v}</td>`).join("") + "</tr>").join("") + "</tbody></table>";
    }

    let bandIndex = 0;
    function drawBands() {
      const max = Math.max(...bands.flatMap(b => [b.event_rate, b.mean_pd]));
      const ceiling = Math.max(0.1, Math.ceil(max * 10) / 10);
      const chart = frame("rates", "Observed and predicted event rates by risk band. Use the table view for exact values.", ceiling, Math.min(5, Math.round(ceiling * 10)));
      const {el, x, y, left, right, bottom} = chart;
      const w = (right - left) / bands.length;
      const barWidth = Math.min(55, w * .55);
      let svg = chart.svg;
      bands.forEach((row, i) => {
        const cx = x((i + .5) / bands.length), top = y(row.event_rate);
        svg += `<rect x="${cx - barWidth / 2}" y="${top}" width="${barWidth}" height="${bottom - top}"
          rx="2" fill="${i === bandIndex ? "#255fe4" : "#85a8f7"}"/>
          <circle cx="${cx}" cy="${y(row.mean_pd)}" fill="#00786d" r="5" stroke="white" stroke-width="1.6"/>
          <text x="${cx}" y="${bottom + 21}" text-anchor="middle">${row.band}</text>`;
      });
      el.innerHTML = svg + "</svg>";
      const row = bands[bandIndex];
      $("band-detail").innerHTML = `<strong>Band ${row.band}</strong> &nbsp; · &nbsp; ${num(row.accounts)} profiles &nbsp; · &nbsp; ${num(row.events)} events &nbsp; · &nbsp; ${pct(row.event_rate, 2)} observed &nbsp; · &nbsp; ${pct(row.mean_pd, 2)} predicted`;
      el.onpointermove = el.onclick = event => {
        const i = Math.floor((event.clientX - el.getBoundingClientRect().left - left) / w);
        if (i !== bandIndex && i >= 0 && i < bands.length) {
          bandIndex = i;
          drawBands();
        }
      };
    }
    $("band-table").innerHTML = table(["Band", "Profiles", "Events", "Observed", "Predicted", "Lift", "Cumulative capture"],
      bands.map(b => [b.band, num(b.accounts), num(b.events), pct(b.event_rate, 2), pct(b.mean_pd, 2),
        b.lift.toFixed(2) + "×", pct(b.cumulative_capture, 2)]));
    cut.oninput = updateCut;
    buttons.forEach((button, i) => button.onclick = () => {
      buttons.forEach(el => el.setAttribute("aria-pressed", el === button));
      $("band-chart").hidden = i === 1;
      $("band-table").hidden = i === 0;
      if (!i) drawBands();
    });

    function rowBar(label, detail, value, proportion, divergent = false) {
      const width = Math.abs(proportion) * (divergent ? 50 : 100);
      const offset = divergent ? 50 - (proportion < 0 ? width : 0) : 0;
      const color = divergent ? "signed " + (proportion < 0 ? "negative" : "positive") : "";
      return `<div class="bar-row"><span>${label}<small>${detail}</small></span>
        <div class="track ${color}"><i style="left:${offset}%;width:${width}%"></i></div>
        <strong>${value}</strong></div>`;
    }

    function validation() {
      $("fold-tag").textContent = num(metrics.train_rows) + " development profiles";
      const measures = [
        ["ROC AUC", "roc_auc"], ["KS statistic", "ks"], ["Gini", "gini"],
        ["Average precision", "average_precision"], ["Brier score", "brier_score"], ["Log loss", "log_loss"]
      ];
      $("comparison").innerHTML = table(["Metric", "Scorecard", "Baseline"],
        measures.map(([label, key]) => [label, holdout[key].toFixed(5), metrics.constant_risk_holdout[key].toFixed(5)]));
      $("fold-summary").textContent = `${folds.length}-fold ROC AUC of ${metrics.cv_auc_mean.toFixed(4)} ± ${metrics.cv_auc_std.toFixed(4)} (mean ± SD)`;
      $("folds").innerHTML = folds.map(f => rowBar("Fold " + f.fold, num(f.accounts) + " rows", f.roc_auc.toFixed(4), f.roc_auc)).join("");
      const maxIV = Math.max(...features.map(f => f.iv), 1e-10);
      $("features").innerHTML = features.map(f => rowBar(fields[f.feature][0], f.decision, f.iv.toFixed(4), f.iv / maxIV)).join("");
      $("stability").textContent = `Population stability index (PSI) of ${metrics.score_psi.toFixed(6)}`;
      $("psi-table").innerHTML = table(["Score bin¹", "Development", "Holdout", "PSI term"],
        psi.map((b, i) => [i + 1, pct(b.reference_share, 2), pct(b.current_share, 2), b.psi.toFixed(6)])) +
        "<p>¹ Bins run from lowest to highest score.</p>";
    }

    function meter(score) {
      const {min, max} = engine.bounds();
      const progress = max > min ? 100 * (score - min) / (max - min) : 50;
      const arc = "M18 110 A92 92 0 0 1 202 110";
      return `<svg viewBox="0 0 220 140" fill="currentColor" text-anchor="middle" role="img"
          aria-label="Score ${score.toFixed(2)} points, possible range ${Math.floor(min)} to ${Math.ceil(max)}">
        <g fill="none" stroke-width="11" stroke-linecap="round">
          <path d="${arc}" stroke="#ffffff30"/>
          <path d="${arc}" stroke="#72e0d0" pathLength="100" stroke-dasharray="${progress} 100"/>
        </g>
        <text x="110" y="92" font-size="43" letter-spacing="-1" font-weight="600">${Math.round(score)}</text>
        <text x="110" y="112" font-size="13">Score</text>
        <g fill="#d3e2ff" font-size="12">
          <text x="18" y="134">${Math.floor(min)}</text><text x="202" y="134">${Math.ceil(max)}</text>
        </g></svg>`;
    }
    const controls = [];
    const profile = {};
    let selectedExample = 0;

    // Show the exact integer range that selects this bin within the UI limits.
    function binDetail(name) {
      const raw = profile[name];
      if (raw === null) return "Missing";
      const [, max, unit, min = 0] = fields[name];
      const factor = unit === "%" ? 100 : 1;
      const format = n => (unit === "$" ? "$" : "") + num(n) + (unit === "%" ? "%" : "");
      let low = min, high = max;
      for (const cut of simulator.features[name].cuts) {
        const limit = Math.floor(cut * factor + 1e-9);
        const end = limit / factor > cut ? limit - 1 : limit;
        if (raw > cut) low = Math.max(low, end + 1);
        else high = Math.min(high, end);
      }
      const value = format(Math.round(raw * factor));
      return low === high ? value : value + " · bin " + format(low) + "–" + format(high);
    }

    const cap = Math.max(1, ...Object.values(simulator.features).flatMap(rule => rule.points.map(Math.abs)));
    $("scale-note").textContent = "Bin ranges reflect the available inputs. A gain of " + simulator.scale.pdo +
      " points doubles the odds of avoiding serious delinquency. Associations do not imply causation.";

    function score() {
      for (const {name, number, missing, divisor} of controls) {
        profile[name] = missing.checked ? null : number.valueAsNumber / divisor;
      }
      result = engine.score(profile);
      const changes = result.score - simulator.base;
      $("math").textContent = `Base ${simulator.base.toFixed(2)}  ${changes < 0 ? "−" : "+"}  ${Math.abs(changes).toFixed(2)} adjustments ≈ ${result.score.toFixed(2)} points`;
      $("score-meter").innerHTML = meter(result.score);
      $("pd").textContent = pct(result.pd, 2);
      $("compact-score").innerHTML = `<span>Score <strong>${Math.round(result.score)}</strong></span>
        <span>Two-year risk <strong>${pct(result.pd, 2)}</strong></span>`;
      $("contributions").innerHTML = result.contributions.map(c => {
        return rowBar(fields[c.name][0], binDetail(c.name), signed(c.points), c.points / cap, true);
      }).join("");
    }

    function loadExample(i) {
      selectedExample = i;
      presets.forEach((btn, j) => btn.setAttribute("aria-pressed", i === j));
      for (const {index, number, slider, missing} of controls) {
        const value = examples[i][index];
        missing.checked = value === null;
        slider.disabled = number.disabled = missing.checked;
        slider.value = number.value = value ?? examples[0][index];
        fill(slider);
      }
      score();
    }

    function inputs() {
      Object.entries(fields).forEach(([name, [label, max, unit, min = 0]], index) => {
        if (!(name in simulator.features)) return;
        const id = "input-" + index;
        const caption = label + (unit ? " (" + unit + ")" : "");
        const limits = `min="${min}" max="${max}" step="1"`;
        const block = document.createElement("div");
        block.className = "field";
        block.innerHTML = `<div class="field-head"><label for="${id}">${caption}</label>
            <label class="missing"><input type="checkbox" aria-label="Missing ${label}">Missing</label></div>
          <div class="controls"><input type="range" ${limits} aria-label="Adjust ${caption}">
            <input type="number" ${limits} id="${id}" required></div>`;
        $("inputs").appendChild(block);
        const [missing, slider, number] = block.querySelectorAll("input");
        controls.push({name, index, number, slider, missing, divisor: unit === "%" ? 100 : 1});
        const refresh = () => {
          presets.forEach(btn => btn.setAttribute("aria-pressed", false));
          fill(slider);
          // Keep the last valid value while another field is mid-edit.
          if (controls.every(c => c.missing.checked || c.number.validity.valid)) score();
        };
        number.oninput = () => {
          if (number.validity.valid) {
            slider.value = number.value;
            refresh();
          }
        };
        number.onblur = () => {
          if (!number.validity.valid) number.value = slider.value;
        };
        slider.oninput = () => {
          number.value = slider.value;
          refresh();
        };
        missing.onchange = () => {
          number.disabled = slider.disabled = missing.checked;
          refresh();
        };
      });
      presets.forEach((button, i) => button.onclick = () => loadExample(i));
      $("reset").onclick = () => loadExample(selectedExample);
      loadExample(0);
    }

    function exportCSV() {
      let rows = bands, filename = "holdout-risk-bands";
      if (active === "validation") {
        rows = folds;
        filename = "cross-validation";
      } else if (active === "simulator") {
        filename = simulator.source + "-score-breakdown";
        rows = [{feature: "Base", raw_value: "", bin: "", points: simulator.base, probability: ""},
          ...result.contributions.map(c => ({
            feature: c.name, raw_value: profile[c.name] ?? "", bin: c.bin, points: c.points, probability: ""
          })),
          {feature: "Total", raw_value: "", bin: "", points: result.score, probability: result.pd}];
      }
      const keys = Object.keys(rows[0]);
      const csv = [keys, ...rows.map(r => keys.map(k => r[k]))].map(row =>
        row.map(v => '"' + String(v).replaceAll('"', '""') + '"').join(",")).join("\r\n");
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob(["\ufeff" + csv], {type: "text/csv;charset=utf-8"}));
      link.download = filename + ".csv";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }

    function draw() {
      if (active !== "overview") return;
      updateCut();
      if (!$("band-chart").hidden) drawBands();
    }

    function navigate() {
      const hash = window.location.hash.slice(1);
      active = ["simulator", "validation"].includes(hash) ? hash : "overview";
      all("main section").forEach(section => section.hidden = section.id !== active);
      all("nav a").forEach(link => {
        if (link.hash === "#" + active) link.setAttribute("aria-current", "page");
        else link.removeAttribute("aria-current");
      });
      document.title = "Credit Scorecard · " + $(active).querySelector("h1").textContent;
      $("export").title = {
        overview: "Export holdout risk bands",
        simulator: "Export the current score breakdown",
        validation: "Export cross-validation folds"
      }[active];
      draw();
      window.scrollTo(0, 0);
    }

    validation();
    inputs();
    $("export").onclick = exportCSV;
    window.addEventListener("resize", draw);
    window.addEventListener("hashchange", navigate);
    all('a[href^="#"]').forEach(link => link.onclick = event => {
      if (link.hash === window.location.hash) {
        event.preventDefault();
        window.scrollTo(0, 0);
      }
    });
    navigate();
  }

  try {
    init();
  } catch (error) {
    $("error").hidden = false;
    $("error").textContent = "Unable to load the dashboard. Check that the scoring rules and all dashboard files are present.";
    console.error(error);
  }
})();
