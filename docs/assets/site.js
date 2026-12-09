// Renders the tables and charts of the page from window.KF_DATA (assets/data.js, generated from the paper sources by
// build_data.mjs) and the links from window.KF_CONFIG (assets/config.js).
(function () {
  "use strict";
  const D = window.KF_DATA, CFG = window.KF_CONFIG || {};
  const $ = (s) => document.querySelector(s), $$ = (s) => Array.from(document.querySelectorAll(s));
  const C = { gemm: "#4C78A8", mem: "#F2A33A", fused: "#3FA35B", hbm: "#D64545", ink: "#2B2F36", soft: "#7C8490", bar: "#DDE0E4", fsoft: "#EEF7F0", line: "#D3D9E1" };
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const get = (p) => p.split(".").reduce((o, k) => (o == null ? o : o[k]), D);

  // ---- config: links and authors
  const repo = $("#btn-code"), paper = $("#btn-paper");
  if (CFG.repoUrl) { repo.href = CFG.repoUrl; repo.classList.remove("off"); repo.querySelector("small").textContent = "Repository"; $$("[data-repo]").forEach((a) => { a.href = CFG.repoUrl; a.hidden = false; }); }
  if (CFG.paperUrl) { paper.href = CFG.paperUrl; paper.classList.remove("off"); paper.querySelector("small").textContent = "PDF"; }
  if (CFG.authorsHtml) { $("#byline").innerHTML = CFG.authorsHtml; $("#affil").innerHTML = CFG.affiliationsHtml || ""; }

  if (!D) { document.body.insertAdjacentHTML("afterbegin", '<p style="padding:12px 24px;background:#fdecec">assets/data.js is missing.</p>'); return; }
  $$("[data-k]").forEach((e) => { const v = get(e.dataset.k); e.textContent = v == null ? "?" : v; });

  // ---- diagrams (same vocabulary as the paper figures: blue anchor, orange operator, green fused kernel, red HBM round trip)
  const defs = `<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker>
    <pattern id="hatch" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="9" height="9" fill="${C.fsoft}"/><rect width="4" height="9" fill="${C.fused}"/></pattern></defs>`;
  const opC = (x, y, t) => `<circle cx="${x}" cy="${y}" r="26" fill="${C.mem}"/><text x="${x}" y="${y + 5}" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">${t}</text>`;
  const anc = (x, y, t) => `<rect x="${x - 56}" y="${y - 26}" width="112" height="52" rx="5" fill="${C.gemm}"/><text x="${x}" y="${y + 6}" text-anchor="middle" font-size="17" font-weight="700" fill="#fff">${t}</text>`;
  const hbm = `<rect x="14" y="196" width="392" height="46" rx="6" fill="${C.bar}"/><text x="28" y="226" font-size="16" font-weight="700" fill="${C.ink}">HBM</text>`;
  const trip = (xa, xb) => { const m = (xa + xb) / 2; return `<path d="M${xa},98 C${xa},160 ${m - 7},150 ${m - 7},194 M${m + 7},194 C${m + 7},150 ${xb},160 ${xb},104" fill="none" stroke="${C.hbm}" stroke-width="2.5" marker-end="url(#ah)"/>`; };
  const io = `<path d="M40,196 V70 H${88 - 30}" fill="none" stroke="${C.soft}" stroke-width="2" marker-end="url(#ah)"/><path d="M${332 + 28},70 H384 V194" fill="none" stroke="${C.soft}" stroke-width="2" marker-end="url(#ah)"/>`;
  $("#dg-separate").innerHTML = `<svg viewBox="0 0 420 256" role="img" aria-label="Three separate kernels. The normalization, the GEMM and the residual addition each write their result to HBM, and the next kernel reads it back.">${defs}${hbm}${io}${trip(88, 210)}${trip(210, 332)}${opC(88, 70, "norm")}${anc(210, 70, "GEMM")}${opC(332, 70, "add")}</svg>`;
  const cut = (m) => `<path d="M${m - 12},116 V140 H${m + 12} V116" fill="none" stroke="${C.hbm}" stroke-width="2" stroke-dasharray="6 4"/><text x="${m}" y="147" text-anchor="middle" font-size="18" font-weight="700" fill="${C.hbm}" stroke="#fff" stroke-width="4" paint-order="stroke">×</text>`;
  $("#dg-fused").innerHTML = `<svg viewBox="0 0 420 256" role="img" aria-label="One fused kernel. The normalization runs as a prologue and the residual addition as an epilogue of the GEMM, so the two intermediate results never pass through HBM.">${defs}${hbm}${io}
    <rect x="52" y="28" width="316" height="84" rx="14" fill="${C.fsoft}" stroke="${C.fused}" stroke-width="3"/>
    <line x1="116" y1="70" x2="151" y2="70" stroke="${C.fused}" stroke-width="3" marker-end="url(#ah)"/><line x1="268" y1="70" x2="303" y2="70" stroke="${C.fused}" stroke-width="3" marker-end="url(#ah)"/>
    ${cut(134)}${cut(286)}${opC(88, 70, "norm")}${anc(210, 70, "GEMM")}${opC(332, 70, "add")}</svg>`;

  // schematic of f and c at two input shapes (lengths are illustrative, as in the overview video)
  const costSvg = (tG, ops, c, win) => { const X = 64, s = 3.1, w1 = tG * s, w2 = ops * s, w3 = tG * c * s;
    return `<svg viewBox="0 0 420 150" role="img" aria-label="${win ? "The fused kernel is shorter than the unfused path: fuse." : "The fused kernel is longer than the unfused path: keep the original path."}">${defs}
    <text x="${X - 8}" y="39" text-anchor="end" font-size="13" fill="${C.soft}">unfused</text><text x="${X - 8}" y="95" text-anchor="end" font-size="13" fill="${C.soft}">fused</text>
    <rect x="${X}" y="22" width="${w1}" height="26" rx="3" fill="${C.gemm}"/><rect x="${X + w1 + 2}" y="22" width="${w2 - 2}" height="26" rx="3" fill="${C.mem}"/>
    <text x="${X + w1 + w2 / 2}" y="16" text-anchor="middle" font-size="16" font-style="italic" font-family="Georgia,serif" fill="${C.ink}">f</text>
    <rect x="${X}" y="78" width="${w1}" height="26" rx="3" fill="${C.gemm}"/><rect x="${X + w1 + 2}" y="79" width="${w3 - 2}" height="24" rx="3" fill="url(#hatch)" stroke="${C.fused}" stroke-width="2"/>
    <text x="${X + w1 + w3 / 2}" y="124" text-anchor="middle" font-size="16" font-style="italic" font-family="Georgia,serif" fill="${C.ink}">c</text>
    <line x1="${X + w1 + w2}" y1="14" x2="${X + w1 + w2}" y2="112" stroke="${C.soft}" stroke-width="1.5" stroke-dasharray="4 4"/>
    <text x="${X}" y="143" font-size="13.5" fill="${C.ink}"><tspan font-weight="700" fill="${win ? C.fused : C.hbm}">${win ? "✓" : "×"}</tspan> ${win ? "fused is faster: fuse at this shape" : "fused is slower: keep the original path"}</text></svg>`; };
  $("#dg-cost1").innerHTML = costSvg(70, 30, 0.10, true);
  $("#dg-cost2").innerHTML = costSvg(92, 8, 0.20, false);

  // ---- production table (Table tab:prod)
  let fam = "";
  $("#prod-body").innerHTML = D.prod.kernels.map((k) => `${k.family !== fam ? `<tr class="fam"><td colspan="5">${esc(fam = k.family)}</td></tr>` : ""}
    <tr><td><b>${esc(k.name)}</b><div class="muted small">${esc(k.technique)}</div></td><td class="nw">${esc(k.backend)}</td>
    <td><span class="pill ${k.deployed ? "yes" : ""}">${k.deployed ? "in production" : "evaluated in isolation"}</span></td>
    <td class="r">${esc(k.fwd)}</td><td class="r">${esc(k.bwd)}</td></tr>`).join("");
  $("#prod-gain").textContent = ">" + D.prodGainPct + "%";

  // ---- segmented GPU selector
  const seg = (id, labels, draw) => {
    const el = $(id); if (!el || !labels.length) return;
    el.innerHTML = labels.map((g, i) => `<button type="button" data-i="${i}">${esc(g)}</button>`).join("");
    const pick = (i) => { draw(labels[i]); $$(id + " button").forEach((b, j) => b.classList.toggle("on", j === i)); };
    el.addEventListener("click", (e) => { if (e.target.dataset.i) pick(+e.target.dataset.i); });
    pick(0);
  };
  const dots = (k, n) => Array.from({ length: n }, (_, j) => `<i class="${j < k ? "" : "o"}"></i>`).join("");

  // ---- deployment matrix (Table tab:openweight), one GPU at a time
  const OW = D.ow;
  const top = Math.ceil(Math.max(...OW.rows.flatMap((r) => OW.gpus.map((g) => +r[g].decode.v))) * 10) / 10;
  const trainCell = (c) => `<span class="tcell ${c.kept ? "on" : ""}">${c.v}×</span>`;
  const drawOw = (gpu) => {
    $("#chart-ow").innerHTML = `<div class="orow head"><span class="lab">Model</span><span class="track">Decode step, deployed geometric mean</span><span class="val"></span><span class="dots">configs</span><span class="t">AdamW</span><span class="t">Muon</span></div>` +
      OW.rows.map((r) => { const c = r[gpu], d = c.decode;
        return `<div class="orow" title="${esc(r.model)} on ${esc(gpu)}: decode ${d.kept} of ${d.n} configurations kept, deployed geometric mean ${d.v}×; AdamW step ${c.adamw.v}× (${c.adamw.kept ? "kept" : "original path"}); Muon step ${c.muon.v}× (${c.muon.kept ? "kept" : "original path"})">
        <span class="lab">${esc(r.model)}</span><span class="track"><span class="fill" style="width:${((+d.v - 1) / (top - 1) * 100).toFixed(1)}%"></span></span>
        <span class="val">${d.v}×</span><span class="dots">${dots(d.kept, d.n)}</span><span class="t">${trainCell(c.adamw)}</span><span class="t">${trainCell(c.muon)}</span></div>`; }).join("") +
      `<div class="orow axis"><span class="lab"></span><span class="track"><span>1.0×</span><span>${top.toFixed(1)}×</span></span><span class="val"></span><span class="dots"></span><span class="t"></span><span class="t"></span></div>`;
    const t = OW.totals[gpu];
    $("#ow-big").innerHTML = `<b>${t.decode.replace("/", " of ")} decode configurations kept</b><span>on ${esc(gpu)} · training steps kept: AdamW ${t.adamw.replace("/", " of ")}, Muon ${t.muon.replace("/", " of ")}</span>`;
  };
  seg("#seg-ow", OW.gpus, drawOw);

  // the full table with the paper's shading (bin edges 1.10, 1.20, 1.30)
  const shade = (v) => (v >= 1.30 ? "s3" : v >= 1.20 ? "s2" : v >= 1.10 ? "s1" : v > 1.0 ? "s0" : "");
  const cellHtml = (v, kept, extra) => `<td class="r ${kept ? shade(+v) : "rej"}">${v}${extra || ""}</td>`;
  $("#ow-full").innerHTML = `<thead><tr><th rowspan="2">Model</th>${OW.gpus.map((g) => `<th colspan="3" class="c">${g}</th>`).join("")}</tr>
    <tr>${OW.gpus.map(() => `<th class="r">Decode</th><th class="r">AdamW</th><th class="r">Muon</th>`).join("")}</tr></thead><tbody>` +
    OW.rows.map((r) => `<tr><td class="nw"><b>${esc(r.model)}</b></td>${OW.gpus.map((g) => { const c = r[g];
      return cellHtml(c.decode.v, c.decode.kept > 0, ` <span class="muted">(${c.decode.kept}/${c.decode.n})</span>`) + cellHtml(c.adamw.v, c.adamw.kept) + cellHtml(c.muon.v, c.muon.kept); }).join("")}</tr>`).join("") +
    `<tr class="tot"><td>Kept / measured</td>${OW.gpus.map((g) => `<td class="r">${OW.totals[g].decode}</td><td class="r">${OW.totals[g].adamw}</td><td class="r">${OW.totals[g].muon}</td>`).join("")}</tr></tbody>`;

  // ---- attention census: one dot per configuration, grouped by batch size
  const sets = ["H200", "A800"].map((g) => ({ g, rows: D.census.filter((r) => r.gpu === g) })).filter((s) => s.rows.length);
  if (!sets.length) $("#seg-census").closest(".card").hidden = true;
  seg("#seg-census", sets.map((s) => s.g), (g) => {
    const s = sets.find((x) => x.g === g), sum = D.s.census[g.toLowerCase()];
    $("#chart-census").innerHTML = `<div class="crow head"><span class="lab"></span><span class="grp">B = 1</span><span class="grp">B = 8</span><span class="grp">B = 32</span><span class="val">kept</span></div>` +
      s.rows.map((r) => `<div class="crow" title="${esc(r.model)} on ${g}: ${r.kept} of ${r.valid} configurations kept${r.range !== "–" ? ", " + r.range + "× over the fastest unfused implementation" : ""}">
        <span class="lab">${esc(r.model)}</span>${[r.b1, r.b8, r.b32].map(([k, n]) => `<span class="grp dots">${dots(k, n)}</span>`).join("")}<span class="val">${r.kept}/${r.valid}</span></div>`).join("");
    $("#census-big").innerHTML = `<b>${sum.kept} of ${sum.total} kept</b><span>${sum.range ? sum.range + "× faster than the fastest unfused implementation · " : ""}nine models on ${g}</span>`;
  });

  // ---- rejected fusion sites
  $("#neg-body").innerHTML = D.s.rejected.sites.map((s) => `<tr><td class="nw muted">${esc(s.type)}</td><td><b>${esc(s.site)}</b></td><td>${esc(s.why)}</td></tr>`).join("");

  // ---- cost-model table (Table tab:planner)
  const P = D.planner, half = P.cols.length / 2;
  $("#planner-table").innerHTML = `<thead><tr><th></th><th colspan="${half}" class="c">vs. same anchor</th><th colspan="${half}" class="c sep">vs. fastest unfused</th></tr>
    <tr><th>Predictor</th>${P.cols.map((c, i) => `<th class="r${i === half ? " sep" : ""}">${esc(c)}</th>`).join("")}</tr></thead><tbody>` +
    P.rows.map((r, j) => `${r.group && (j === 0 || P.rows[j - 1].group !== r.group) ? `<tr class="grp"><td colspan="${P.cols.length + 1}">${esc(r.group)}</td></tr>` : ""}
      <tr><td class="nw${r.group ? " ind" : ""}">${esc(r.label)}</td>${r.cells.map((c, i) => `<td class="r${i === half ? " sep" : ""}${c.best && !c.parts ? " best" : ""}">${c.parts ? c.parts.map((p) => (p.best ? `<b class="pb">${esc(p.v)}</b>` : esc(p.v))).join(" / ") : esc(c.v)}</td>`).join("")}</tr>`).join("") + "</tbody>";

  // ---- optimization steps (Table tab:opt-steps)
  const O = D.optsteps;
  $("#opt-table").innerHTML = `<thead><tr><th></th>${O.gpus.map((g, i) => `<th colspan="2" class="c${i ? " sep" : ""}">${g}</th>`).join("")}</tr>
    <tr><th>Step</th>${O.gpus.map((g, i) => `<th class="r${i ? " sep" : ""}">Mean</th><th class="r">Range</th>`).join("")}</tr></thead><tbody>` +
    O.rows.map((r, j) => `<tr${j === O.rows.length - 1 ? ' class="tot"' : ""}><td class="nw">${esc(r.step)}</td>${r.cells.map((c, i) => `<td class="r${i === 2 ? " sep" : ""}">${esc(c)}</td>`).join("")}</tr>`).join("") + "</tbody>";

  // ---- table of contents highlight
  const links = $$(".toc a"), secs = links.map((a) => $(a.getAttribute("href")));
  const spy = () => { let k = 0; secs.forEach((s, i) => { if (s && s.getBoundingClientRect().top < 140) k = i; }); links.forEach((a, i) => a.classList.toggle("on", i === k)); };
  window.addEventListener("scroll", spy, { passive: true }); spy();
})();
