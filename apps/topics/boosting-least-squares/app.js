// Least-squares boosting of stumps (ISL Algorithm 8.2) on the lecture's 8 points.
// Start from f0 = 0; each tree is the least-squares stump on the current residuals, with the
// cutpoint halfway between neighbouring x values and, among equally good cuts, the leftmost
// (scikit-learn's DecisionTreeRegressor(max_depth=1) makes the same choice).

const X = [1, 2, 3, 4, 5, 6, 7, 8];
const Y = [1, 3, 2, 4, 10, 12, 11, 15];
const N = X.length;
const BMAX = 100;

const fmt3 = d3.format(".3f");
const num = v => {
  const s = fmt3(Math.abs(v) < 5e-4 ? 0 : v);
  return s.replace(/^-/, "−");
};

// Best stump on residuals r: returns { cut, left, right } (leaf means).
function fitStump(r) {
  let best = null;
  for (let k = 1; k < N; k++) {
    const L = r.slice(0, k), R = r.slice(k);
    const mL = d3.mean(L), mR = d3.mean(R);
    const sse = d3.sum(L, v => (v - mL) ** 2) + d3.sum(R, v => (v - mR) ** 2);
    if (!best || sse < best.sse - 1e-12) best = { cut: (X[k - 1] + X[k]) / 2, left: mL, right: mR, sse };
  }
  return best;
}
const stumpAt = (t, x) => (x <= t.cut ? t.left : t.right);

// The whole sequence of BMAX trees for one lambda.
let seq = null;
function build(lambda) {
  const fits = [new Array(N).fill(0)], trees = [null], rss = [d3.sum(Y, v => v * v)];
  for (let b = 1; b <= BMAX; b++) {
    const prev = fits[b - 1];
    const r = Y.map((y, i) => y - prev[i]);
    const t = fitStump(r);
    const f = prev.map((v, i) => v + lambda * stumpAt(t, X[i]));
    trees.push(t); fits.push(f);
    rss.push(d3.sum(Y, (y, i) => (y - f[i]) ** 2));
  }
  seq = { lambda, fits, trees, rss };
}

// ---------- plots ----------
const W = 720;
const M = { top: 14, right: 16, bottom: 38, left: 50 };
const xS = d3.scaleLinear().domain([0.5, 8.5]).range([M.left, W - M.right]);
function makePlot(sel, H, ylab) {
  const svg = d3.select(sel).append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("role", "img");
  const id = sel.slice(1);
  const title = svg.append("title").attr("id", `${id}-title`);
  const desc = svg.append("desc").attr("id", `${id}-desc`);
  svg.attr("aria-labelledby", `${id}-title ${id}-desc`);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - M.bottom})`)
    .call(d3.axisBottom(xS).ticks(8));
  const gy = svg.append("g").attr("class", "axis").attr("transform", `translate(${M.left},0)`);
  svg.append("text").attr("class", "axis-label").attr("x", (M.left + W - M.right) / 2).attr("y", H - 5)
    .attr("text-anchor", "middle").text("x");
  svg.append("text").attr("class", "axis-label").attr("text-anchor", "middle")
    .attr("transform", `translate(13,${(M.top + H - M.bottom) / 2}) rotate(-90)`).text(ylab);
  return { svg, title, desc, gy, H, g: svg.append("g") };
}
const fitP = makePlot("#fit", 320, "y");
const treeP = makePlot("#tree", 260, "residual before tree b");
const barP = makePlot("#bars", 240, "residual");

// A stump or model drawn as a step function over [0.5, 8.5].
const stepPath = (vals, y) => {
  // vals: value on each unit interval around x = 1..8
  const pts = [];
  vals.forEach((v, i) => { pts.push([xS(i + 0.5), y(v)], [xS(i + 1.5), y(v)]); });
  return d3.line()(pts);
};

const yFit = d3.scaleLinear().domain([-1, 17]).range([320 - M.bottom, M.top]);
fitP.gy.call(d3.axisLeft(yFit).ticks(8));
fitP.zero = fitP.g.append("line").attr("x1", M.left).attr("x2", W - M.right).attr("y1", yFit(0)).attr("y2", yFit(0)).attr("stroke", "#ddd");
fitP.sticks = fitP.g.append("g");
fitP.prev = fitP.g.append("path").attr("fill", "none").attr("stroke", "#c64600").attr("stroke-width", 1.6).attr("stroke-dasharray", "5 3");
fitP.cur = fitP.g.append("path").attr("fill", "none").attr("stroke", "#1a5fb4").attr("stroke-width", 3);
fitP.pts = fitP.g.append("g");

treeP.zero = treeP.g.append("line").attr("x1", M.left).attr("x2", W - M.right).attr("stroke", "#ccc");
treeP.cut = treeP.g.append("line").attr("stroke", "#777").attr("stroke-dasharray", "2 3");
treeP.tree = treeP.g.append("path").attr("fill", "none").attr("stroke", "#1a5fb4").attr("stroke-width", 3);
treeP.shr = treeP.g.append("path").attr("fill", "none").attr("stroke", "#c64600").attr("stroke-width", 2).attr("stroke-dasharray", "5 3");
treeP.pts = treeP.g.append("g");
treeP.labels = treeP.g.append("g");
treeP.msg = treeP.g.append("text").attr("class", "axis-label").attr("x", W / 2).attr("y", 60).attr("text-anchor", "middle");

barP.zero = barP.g.append("line").attr("x1", M.left).attr("x2", W - M.right).attr("stroke", "#999");
barP.after = barP.g.append("g");
barP.before = barP.g.append("g");
barP.labels = barP.g.append("g");

// ---------- update ----------
const lambdaEl = document.getElementById("lambda");
const bEl = document.getElementById("b");
const statsEl = document.getElementById("stats");
let liveTimer = null, liveReady = false;

function update() {
  const b = +bEl.value, lam = seq.lambda;
  const cur = seq.fits[b], prev = b > 0 ? seq.fits[b - 1] : null;
  const t = b > 0 ? seq.trees[b] : null;
  const rBefore = Y.map((y, i) => y - (prev ? prev[i] : 0));
  const rAfter = Y.map((y, i) => y - cur[i]);

  // Top: data, models, residual sticks.
  fitP.cur.attr("d", stepPath(cur, yFit));
  fitP.prev.attr("d", prev ? stepPath(prev, yFit) : null);
  fitP.sticks.selectAll("line").data(X).join("line")
    .attr("x1", x => xS(x)).attr("x2", x => xS(x)).attr("y1", (x, i) => yFit(Y[i])).attr("y2", (x, i) => yFit(cur[i]))
    .attr("stroke", "#888").attr("stroke-width", 1.4);
  fitP.pts.selectAll("circle").data(X).join("circle")
    .attr("cx", x => xS(x)).attr("cy", (x, i) => yFit(Y[i])).attr("r", 5)
    .attr("fill", "#fff").attr("stroke", "#333").attr("stroke-width", 1.4);
  fitP.title.text(`The data and the boosted model after ${b} tree${b === 1 ? "" : "s"}, lambda ${lam.toFixed(1)}`);
  fitP.desc.text(`Open circles are the 8 data points. The thick step function is the model after ${b} trees; at x = 1 to 8 it is ` +
    `${cur.map(num).join(", ")}. ` + (prev ? `The dashed step function is the model one tree earlier: ${prev.map(num).join(", ")}. ` : "") +
    `Grey sticks join each point to the model; their lengths are the residuals. Training RSS ${num(seq.rss[b])}.`);

  // Middle: residuals before tree b and the stump fitted to them.
  const ext = d3.extent([...rBefore, ...(t ? [t.left, t.right] : []), 0]);
  const pad = 0.15 * (ext[1] - ext[0] || 1);
  const yT = d3.scaleLinear().domain([ext[0] - pad, ext[1] + 2.2 * pad]).range([260 - M.bottom, M.top]).nice();
  treeP.gy.call(d3.axisLeft(yT).ticks(6));
  treeP.zero.attr("y1", yT(0)).attr("y2", yT(0));
  treeP.pts.selectAll("circle").data(X).join("circle")
    .attr("cx", x => xS(x)).attr("cy", (x, i) => yT(rBefore[i])).attr("r", 5).attr("fill", "#333");
  if (t) {
    const tv = X.map(x => stumpAt(t, x));
    treeP.tree.attr("d", stepPath(tv, yT));
    treeP.shr.attr("d", stepPath(tv.map(v => lam * v), yT));
    treeP.cut.attr("x1", xS(t.cut)).attr("x2", xS(t.cut)).attr("y1", M.top).attr("y2", 260 - M.bottom);
    treeP.labels.selectAll("text").data([[0.5, t.cut, t.left], [t.cut, 8.5, t.right]]).join("text")
      .attr("class", "axis-label")
      // keep labels of narrow edge leaves inside the plot
      .attr("text-anchor", d => xS((d[0] + d[1]) / 2) > xS(8.5) - 80 ? "end"
        : xS((d[0] + d[1]) / 2) < xS(0.5) + 80 ? "start" : "middle")
      .attr("x", d => { const c = xS((d[0] + d[1]) / 2);
        return c > xS(8.5) - 80 ? xS(8.5) - 4 : c < xS(0.5) + 80 ? xS(0.5) + 4 : c; })
      .attr("y", d => M.top + 12)
      .text(d => `T = ${num(d[2])}, λT = ${num(lam * d[2])}`);
    treeP.msg.text("");
  } else {
    treeP.tree.attr("d", null); treeP.shr.attr("d", null);
    treeP.cut.attr("x1", null).attr("x2", null);
    treeP.labels.selectAll("text").remove();
    treeP.msg.text("No tree yet. The residuals are just y, since f̂₀ = 0. Press “Add a tree”.");
  }
  treeP.title.text(t ? `Tree ${b}: a stump fitted to the residuals left by ${b - 1} tree${b === 2 ? "" : "s"}` : "Residuals before any tree");
  treeP.desc.text(t
    ? `Dots are the residuals before tree ${b}: ${rBefore.map(num).join(", ")}. The stump splits at x = ${t.cut}; ` +
      `its leaves are ${num(t.left)} on the left and ${num(t.right)} on the right, the mean residual on each side. ` +
      `The dashed step function is lambda times the stump, ${num(lam * t.left)} and ${num(lam * t.right)}, which is what is added to the model.`
    : `Dots are the residuals before any tree, which equal y: ${Y.join(", ")}.`);

  // Bottom: residual bars before (outline) and after (filled).
  const ext2 = d3.extent([...rBefore, ...rAfter, 0]);
  const yB = d3.scaleLinear().domain([ext2[0], ext2[1]]).range([240 - M.bottom, M.top + 12]).nice();
  barP.gy.call(d3.axisLeft(yB).ticks(6));
  barP.zero.attr("y1", yB(0)).attr("y2", yB(0));
  const bw = (xS(2) - xS(1)) * 0.5;
  const bar = (sel, vals, cls) => sel.selectAll("rect").data(vals).join("rect")
    .attr("x", (v, i) => xS(X[i]) - bw / 2)
    .attr("width", bw).attr("y", v => Math.min(yB(0), yB(v))).attr("height", v => Math.abs(yB(v) - yB(0)));
  bar(barP.after, rAfter, "after").attr("fill", "#1a5fb4");
  bar(barP.before, rBefore, "before").attr("fill", "none").attr("stroke", "#333").attr("stroke-width", 1.3).attr("stroke-dasharray", "4 2.5");
  barP.labels.selectAll("text").data(rAfter).join("text").attr("class", "axis-label").attr("text-anchor", "middle")
    .style("font-size", "11px").attr("x", (v, i) => xS(X[i])).attr("y", M.top + 2).text(v => num(v));
  barP.title.text(b > 0 ? `Residuals before and after tree ${b}` : "Residuals before any tree");
  barP.desc.text(`One bar per point, x = 1 to 8. ` + (b > 0
    ? `Before tree ${b} (dashed outlines): ${rBefore.map(num).join(", ")}. After (filled bars, also printed along the top): ${rAfter.map(num).join(", ")}.`
    : `The residuals are y itself: ${Y.join(", ")}.`));

  // Tables.
  d3.select("#point-rows").selectAll("tr").data(X).join("tr").html((x, i) =>
    `<th scope="row">${i + 1}</th><td>${x}</td><td>${Y[i]}</td>` +
    `<td>${prev ? num(prev[i]) : "—"}</td><td>${num(rBefore[i])}</td>` +
    `<td>${t ? num(lam * stumpAt(t, x)) : "—"}</td><td>${num(cur[i])}</td><td>${num(rAfter[i])}</td>`);
  const hist = [{ b: 0 }, ...d3.range(1, b + 1).map(k => ({ b: k, t: seq.trees[k] }))];
  const rows = d3.select("#history-rows").selectAll("tr").data(hist).join("tr")
    .attr("class", d => (d.b === b ? "current" : null))
    .html(d => d.b === 0
      ? `<th scope="row">0 (start)</th><td>—</td><td>—</td><td>—</td><td>${num(seq.rss[0])}</td>`
      : `<th scope="row">${d.b}</th><td>x ≤ ${d.t.cut}</td><td>${num(d.t.left)}</td><td>${num(d.t.right)}</td><td>${num(seq.rss[d.b])}</td>`);
  const scroller = document.getElementById("history-rows").closest(".scroll");
  scroller.scrollTop = scroller.scrollHeight;

  // Controls and live stats.
  document.getElementById("b-out").textContent = `b = ${b}`;
  bEl.setAttribute("aria-valuetext", `${b} tree${b === 1 ? "" : "s"}`);
  document.getElementById("add").disabled = b >= BMAX;
  document.getElementById("add10").disabled = b >= BMAX;
  document.getElementById("remove").disabled = b === 0;
  const parts = [`<span class="stat">b = <span class="stat-value">${b}</span></span>`];
  if (t) {
    const tt = d3.sum(X, x => stumpAt(t, x) ** 2);
    parts.push(`<span class="stat">tree ${b}: split at x = ${t.cut}, leaves ${num(t.left)} and ${num(t.right)}</span>`);
    parts.push(`<span class="stat">RSS ${num(seq.rss[b - 1])} → <span class="stat-value">${num(seq.rss[b])}</span>, a drop of (2λ − λ²) × ${num(tt)} = ${num((2 * lam - lam * lam) * tt)}</span>`);
  } else {
    parts.push(`<span class="stat">no trees yet; training RSS <span class="stat-value">${num(seq.rss[0])}</span></span>`);
  }
  clearTimeout(liveTimer);
  liveTimer = setTimeout(() => { statsEl.innerHTML = parts.join(" "); }, liveReady ? 250 : 0);
  liveReady = true;
}

function setLambda() {
  const lam = +lambdaEl.value;
  document.getElementById("lambda-out").textContent = `λ = ${lam.toFixed(1)}`;
  lambdaEl.setAttribute("aria-valuetext", `lambda ${lam.toFixed(1)}`);
  build(lam);
  update();
}
const move = k => { bEl.value = Math.max(0, Math.min(BMAX, +bEl.value + k)); update(); };
lambdaEl.addEventListener("input", setLambda);
bEl.addEventListener("input", update);
document.getElementById("add").addEventListener("click", () => move(1));
document.getElementById("add10").addEventListener("click", () => move(10));
document.getElementById("remove").addEventListener("click", () => move(-1));
document.getElementById("reset").addEventListener("click", () => { bEl.value = 0; lambdaEl.value = 1; setLambda(); });

setLambda();
