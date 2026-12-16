// Unit tests for the extended scientific & diagnostic functions in web/yield_stress_family_fit.html
const fs = require("fs"), path = require("path"), assert = require("assert");

const src = path.join(__dirname, "..", "web", "yield_stress_family_fit.html");
const html = fs.readFileSync(src, "utf8");
const a = html.indexOf("/* CORE-BEGIN */"), b = html.indexOf("/* CORE-END */");
assert(a >= 0 && b > a, "CORE markers must be present");
const YF = new Function(html.slice(a, b) + "\nreturn YF;")();

let passed = 0;
function check(name, fn) {
  fn();
  passed++;
  console.log("PASS:", name);
}

// 1. Crossovers & term shares on the paper's 5P test fluid (tau0=5, mu_p=0.1, K=1, m=0.5, n=0.2)
check("crossovers and Eq. (5) term shares & log-log slope", () => {
  const f5p = { A: Math.pow(5, 0.5), B: Math.pow(0.1, 0.5), C: 1.0, m: 0.5, n: 0.2, tau0: 5, mu_p: 0.1 };
  const cx = YF.crossovers(f5p);
  assert(Math.abs(cx.gK - Math.pow(Math.sqrt(5), 5)) < 1e-8);      // 55.901699...
  assert(Math.abs(cx.gMu - 50.0) < 1e-10);                         // tau0 / mu_p = 50
  assert(Math.abs(cx.gMuK - Math.pow(1 / Math.sqrt(0.1), 1 / 0.3)) < 1e-8); // 46.415888...

  const g0 = 12.34, eps = 1e-4;
  const sh = YF.termShares(f5p, [g0])[0];
  assert(Math.abs(sh.w1 + sh.w2 + sh.w3 - 1) < 1e-14, "term shares sum to 1");
  const lnt = g => Math.log(YF.predict(f5p, g));
  const x0 = Math.log(g0);
  const numSlope = (lnt(Math.exp(x0 + eps)) - lnt(Math.exp(x0 - eps))) / (2 * eps);
  const numCurv = (lnt(Math.exp(x0 + eps)) - 2 * lnt(g0) + lnt(Math.exp(x0 - eps))) / (eps * eps);
  assert(Math.abs(sh.slope - numSlope) < 1e-8, "analytic d ln tau / d ln gdot matches finite difference");
  assert(Math.abs(sh.curv - numCurv) < 1e-5, "analytic curvature matches finite difference");
});

// 2. Pipe radial velocity profile u(r)/U & engineering units: Newtonian parabolic limit
check("pipeVelocityProfile and pipeEngineering Newtonian analytical limit", () => {
  const mu = 0.25;
  const fNewt = { A: 0, B: mu, C: 0, m: 1.0, n: NaN, tau0: 0, mu_p: mu };
  const tw = 40.0;
  const vp = YF.pipeVelocityProfile(fNewt, tw);
  assert(vp.flowing && vp.plugRatio === 0);
  // Newtonian: 4Q/(pi R^3) = tau_w / mu = 160 1/s; u(xi)/U = 2(1 - xi^2)
  assert(Math.abs(vp.gdotApp - tw / mu) / (tw / mu) < 1e-4);
  for (let k = 0; k < vp.xi.length; k++) {
    const exact = 2 * (1 - vp.xi[k] * vp.xi[k]);
    assert(Math.abs(vp.uOverU[k] - exact) < 5e-4, `Newtonian u/U mismatch at xi=${vp.xi[k]}`);
  }
  const eng = YF.pipeEngineering(vp.gdotApp, tw, { D_mm: 20, L_m: 5, rho: 1000 });
  // R = 0.01 m -> U = (R/4)*gdotApp = 0.4 m/s -> Re = rho * U * D / mu = 1000 * 0.4 * 0.02 / 0.25 = 32
  assert(Math.abs(eng.dp_kPa - (2 * 5 * 40 / 0.01) / 1000) < 1e-9);
  assert(Math.abs(eng.Re_eff - (1000 * eng.U_m_s * 0.02 / mu)) / eng.Re_eff < 1e-4);
});

// 3. Pipe radial velocity profile: Bingham Buckingham-Reiner plug limit
check("pipeVelocityProfile Bingham Buckingham-Reiner plug velocity", () => {
  const tau0 = 15.0, mup = 0.5, tw = 50.0, c = tau0 / tw; // c = 0.3
  const fBing = { A: tau0, B: mup, C: 0, m: 1.0, n: NaN, tau0, mu_p: mup };
  const vp = YF.pipeVelocityProfile(fBing, tw);
  assert(vp.flowing);
  assert(Math.abs(vp.plugRatio - c) < 1e-12);
  const gAppExact = (tw / mup) * (1 - (4 / 3) * c + (1 / 3) * Math.pow(c, 4));
  const uPlugOverUExact = (6 * (1 - c) * (1 - c)) / (3 - 4 * c + Math.pow(c, 4));
  assert(Math.abs(vp.gdotApp - gAppExact) / gAppExact < 2e-4);
  assert(Math.abs(vp.uOverU[0] - uPlugOverUExact) / uPlugOverUExact < 2e-4);
  // Below yield stress -> no flow
  const vpStop = YF.pipeVelocityProfile(fBing, 10.0);
  assert(!vpStop.flowing && vpStop.gdotApp === 0 && vpStop.plugRatio === 1);
});

// 4. Calibrated F_{1, nu; 0.95} quantile against reference SciPy values
check("fCrit95 accuracy across degrees of freedom", () => {
  const refs = [[1, 161.4476388], [5, 6.6078910], [10, 4.9646027], [20, 4.3512435], [40, 4.0847457], [150, 3.9042016]];
  for (const [nu, exact] of refs) {
    assert(Math.abs(YF.fCrit95(nu) - exact) / exact < 1e-5, `fCrit95(${nu}) mismatch`);
  }
});

// 5. Carreau-Yasuda synthetic generator + recovery & custom solver options (keepEdge, allowCY)
check("Carreau-Yasuda synthetic preset & solver options (keepEdge, allowCY)", () => {
  const cyData = YF.synthetic({ tau0: 0, mup: 10, K: 0.01, m: -2, n: -1, gmin: 0.01, decades: 5, ppd: 8, noise: 0.005, seed: 4 });
  const rCY = YF.analyze(cyData.gd, cyData.tau);
  assert(rCY.winner.model === "T0" && rCY.winner.m < 0 && rCY.winner.cy !== null, "CY preset should select negative-m T0");
  assert(Math.abs(rCY.winner.cy.eta0 - 10) < 0.3);

  const rNoCY = YF.analyze(cyData.gd, cyData.tau, { allowCY: false });
  assert(rNoCY.fits.every(f => f.m > 0), "allowCY:false disables negative-m branch");

  // Negative control: screened vs unscreened (keepEdge: true)
  const ctrl = YF.synthetic({ tau0: 0, mup: 0.1, K: 1, m: 0.5, n: 0.03, gmin: 0.01, decades: 5, ppd: 8, noise: 0.03, seed: 1 });
  const rScr = YF.analyze(ctrl.gd, ctrl.tau);
  assert(rScr.flag === true && rScr.winner.tau0 > 0);
  const rUnscr = YF.analyze(ctrl.gd, ctrl.tau, { keepEdge: true });
  assert(rUnscr.winner.model === rScr.unscreened.model && rUnscr.winner.tau0 === 0, "keepEdge:true ranks edge fit first");
  assert(rUnscr.flag === true, "ambiguity flag remains active");
  const msg = YF.nextMeasurement(rScr, ctrl.gd, ctrl.tau);
  assert(msg.includes("diverge") || msg.includes("lower shear rates"));
});

// 6. Perturbation check, profile CI, LaTeX & Python exporters
check("perturbCheck, profileCI, formatLatexTable, formatPythonSnippet", () => {
  const hb = YF.synthetic({ tau0: 5, mup: 0, K: 2, m: 1, n: 0.4, gmin: 0.01, decades: 4, ppd: 6, noise: 0.01, seed: 2 });
  const r = YF.analyze(hb.gd, hb.tau);
  const gc = r.fits.find(f => f.model === "GC");
  const ci = YF.profileCI(gc);
  assert(ci && ci.lo <= 1.0 && ci.hi >= 1.0, "95% profile CI for m on HB data should cover m=1");

  const p = YF.perturbCheck(hb.gd, hb.tau, { copies: 6, noisePct: 0.5, seed: 7, opts: { nm: 25, ngrid: 200 } });
  assert(p.copies === 6 && isFinite(p.winStats.p50) && Math.abs(p.winStats.p50 - 5) < 0.5);

  const tex = YF.formatLatexTable(r);
  assert(tex.includes("\\toprule") && tex.includes("HB") && tex.includes("\\bottomrule"));
  const py = YF.formatPythonSnippet(hb.gd, hb.tau, "HB test");
  assert(py.includes("import yieldfamily as yf") && py.includes("yf.analyze(gdot, tau)"));
});

// 7. Exact S === 0 constant stress (tau = 1), noiseless between-grid profileCI, and decreasing-stress non-monotone flag
check("exact zero-residual AICc floor, between-grid profileCI, and decreasing-stress flag", () => {
  const gd15 = Array.from({ length: 15 }, (_, i) => Math.pow(2, i));
  const rZero = YF.analyze(gd15, gd15.map(() => 1.0));
  assert(rZero.fits.every(f => isFinite(f.AICc) && isFinite(f.dAICc)), "AICc and dAICc stay finite when S === 0");
  assert(rZero.winner.k === 3, "parsimony selects a 3-parameter member on exact constant stress");

  const g41 = Array.from({ length: 41 }, (_, i) => 0.01 * Math.pow(10, 5 * i / 40));
  const t41 = g41.map(g => YF.tau5p(g, 5, 0.1, 1, 0.5125, 0.2));
  const rExact = YF.analyze(g41, t41);
  const f5 = rExact.fits.find(f => f.model === "5P");
  const ci5 = YF.profileCI(f5);
  assert(ci5 && ci5.hi - ci5.lo < 0.01 && Math.abs(ci5.lo - 0.5125) < 1e-4 && Math.abs(ci5.hi - 0.5125) < 1e-4, "between-grid noiseless profileCI is tight around 0.5125");

  // Mid-grid missing-root boundary (prof[j] === Infinity below m = 0.375) stops CI at 0.375 rather than falling back to 0.1
  const ciGap = YF.profileCI({
    N: 41, k: 4, m: 0.38, S: 1.0,
    mGrid: [0.1, 0.2, 0.3, 0.375, 0.4, 0.5],
    prof: [Infinity, Infinity, Infinity, 1.02, 1.05, 2.5],
  });
  assert(ciGap && Math.abs(ciGap.lo - 0.375) < 1e-12 && !ciGap.loOpen, `expected lo=0.375 at root boundary, got ${ciGap && ciGap.lo}`);

  const rDec = YF.analyze(gd15, gd15.map(g => 20 * Math.pow(g, -0.3)));
  assert(rDec.winner.flags.includes("non-monotone"), "decreasing stress triggers non-monotone flag even when mu_p=0");
});

// 8. Rheometer CSV parser: 2-line header with units row, blank/NaN cells, quoted commas, and XSS escaping
check("parseTable handles 2-row units headers, blank/NaN rows, quoted commas, and escHtml", () => {
  const pStart = html.indexOf("const escHtml ="), pEnd = html.indexOf("/* ------------------------------------------------------------ presets --- */");
  const P = new Function(html.slice(pStart, pEnd) + "\nreturn { escHtml, parseTable, guessColumns, guessGroupSpec };")();
  assert.strictEqual(P.escHtml('<img src=x onerror="1">'), "&lt;img src=x onerror=&quot;1&quot;&gt;");

  const tUnits = P.parseTable("Shear Rate,Shear Stress\n[1/s],[Pa]\n0.1,5.2\n1.0,\n2.0,nan\n10.0,12.0\n");
  assert.strictEqual(tUnits.rows, 2);
  assert.deepStrictEqual(tUnits.col(0), [0.1, 10.0]);
  assert.deepStrictEqual(tUnits.col(1), [5.2, 12.0]);

  const tQuoted = P.parseTable('sample,rate,stress\n"Run 1, 20C",0.1,5.2\n"Run 1, 20C",1.0,7.0\n');
  assert.strictEqual(tQuoted.rows, 2);
  assert.strictEqual(tQuoted.rawCol(0)[0], "Run 1, 20C");
});

// 9. LaTeX special-character & Unicode escaping in formatLatexTable / escLatex
check("escLatex and formatLatexTable escape %, _, &, #, $, and Unicode symbols cleanly", () => {
  const cap = "Yield-stress fit to synthetic_run#1: τ₀=5, μₚ=0.1, η₀=10, 75 wt% & 20 °C, 1–100 s⁻¹ ($2).";
  const esc = YF.escLatex(cap);
  assert(!/(?<!\\)%/.test(esc), "no unescaped % allowed in LaTeX caption");
  assert(esc.includes("synthetic\\_run\\#1") && esc.includes("75 wt\\% \\& 20 $^\\circ$C"));
  assert(esc.includes("$\\tau_0$=5") && esc.includes("$\\mu_p$=0.1") && esc.includes("$\\eta_0$=10"));
  assert(esc.includes("1--100 s$^{-1}$") && esc.includes("(\\$2)"));

  const d = YF.synthetic({ tau0: 5, mup: 0, K: 2, m: 1, n: 0.4, gmin: 0.01, decades: 4, ppd: 5, noise: 0.02, seed: 1 });
  const r = YF.analyze(d.gd, d.tau);
  const tex = YF.formatLatexTable(r, cap);
  const capLine = tex.split("\n").find(l => l.startsWith("\\caption{"));
  assert(capLine && capLine.endsWith("}") && !/(?<!\\)%/.test(capLine), "caption line must be valid pdflatex");
});

// 10. Extreme stress scale conditioning (1e-40 and 1e40) in fitModel and detCurve
check("YF.analyze and YF.detCurve remain invariant at extreme stress scales 1e-40 and 1e40", () => {
  const base = YF.synthetic({ tau0: 5, mup: 0.1, K: 1, m: 0.5, n: 0.2, gmin: 0.01, decades: 5, ppd: 8, noise: 0.01, seed: 3 });
  const r0 = YF.analyze(base.gd, base.tau);
  for (const scale of [1e-40, 1e40]) {
    const tScaled = base.tau.map(t => t * scale);
    const rs = YF.analyze(base.gd, tScaled);
    assert.strictEqual(rs.winner.model, r0.winner.model);
    assert(Math.abs(rs.winner.tau0 / scale - r0.winner.tau0) / Math.max(1e-12, r0.winner.tau0) < 1e-7);
    assert(Math.abs(rs.winner.m - r0.winner.m) < 1e-7);
    assert(Math.abs(rs.winner.S - r0.winner.S) / r0.winner.S < 1e-7);
    const specHB = YF.MODELS.find(s => s.key === "HB");
    const F = YF.detCurve(base.gd, tScaled, specHB, 1.0, [0.1, 0.4, 0.8]);
    assert(F.every(Number.isFinite) && F.some(v => v !== 0), `detCurve must stay finite and non-zero at scale ${scale}`);
  }
});

// 11. SVG chart gap-breaking across non-finite points and staggered clustered vLine labels
check("svgChart breaks line paths across non-finite gaps and staggers clustered vLine labels", () => {
  const cStart = html.indexOf("function niceTicks"), cEnd = html.indexOf("/* ----------------------------------------------------- drawing all charts --- */");
  assert(cStart > 0 && cEnd > cStart, "svgChart section must be present");
  function makeEl(tag) {
    return {
      tag, attrs: {}, style: {}, children: [], listeners: {}, textContent: "", innerHTML: "", hidden: false,
      id: "c-test", clientWidth: 620, clientHeight: 300, offsetWidth: 80, offsetHeight: 24,
      setAttribute(k, v) { this.attrs[k] = String(v); },
      getAttribute(k) { return this.attrs[k]; },
      appendChild(ch) { this.children.push(ch); return ch; },
      addEventListener(ev, fn) { this.listeners[ev] = fn; },
    };
  }
  const fakeDoc = {
    documentElement: {},
    createElementNS(_, tag) { return makeEl(tag); },
    createElement(tag) { return makeEl(tag); },
  };
  const fakeCss = () => "#445566";
  const fmt = v => Number(v.toPrecision(4)).toString();
  const escHtml = s => String(s);
  const svgChart = new Function("document", "css", "fmt", "escHtml", html.slice(cStart, cEnd) + "\nreturn svgChart;")(fakeDoc, fakeCss, fmt, escHtml);

  const el = makeEl("div");
  svgChart(el, {
    xMin: 0, xMax: 1, yMin: 0, yMax: 10,
    vLines: [
      { x: 0.500, label: "g_muK" },
      { x: 0.505, label: "g_mu" },
      { x: 0.510, label: "g_K" },
    ],
    series: [{
      type: "line", color: "#0072B2", label: "prof",
      data: [{ x: 0.1, y: 2 }, { x: 0.2, y: 3 }, { x: 0.3, y: Infinity }, { x: 0.4, y: NaN }, { x: 0.5, y: 4 }, { x: 0.6, y: 5 }],
    }],
  });
  const svg = el.children[0];
  const gClip = svg.children.find(c => c.tag === "g" && c.attrs["clip-path"]);
  const pathEl = gClip.children.find(c => c.tag === "path");
  assert(pathEl, "line path rendered");
  const mCount = (pathEl.attrs.d.match(/M/g) || []).length;
  assert.strictEqual(mCount, 2, `expected 2 disjoint M segments across non-finite gap, got d="${pathEl.attrs.d}"`);

  const vTexts = gClip.children.filter(c => c.tag === "text");
  assert.strictEqual(vTexts.length, 3);
  const ys = vTexts.map(t => Number(t.attrs.y));
  assert.strictEqual(new Set(ys).size, 3, `clustered vLine labels must be staggered onto 3 distinct rows, got ${ys}`);
});

// 12. Boundary-face nesting invariant, smooth box-boundary profile S(m), noiseless Bingham parsimony, and K=0 flag guard
check("boundary-face nesting invariant, smooth T0/5P profile S(m), noiseless Bingham k=3 selection, and K=0 flag guard", () => {
  const syn = YF.synthetic({ tau0: 5, mup: 0.1, K: 1, m: 0.5, n: 0.2, gmin: 0.158, decades: 5, ppd: 8, noise: 0.02, seed: 1 });
  const r = YF.analyze(syn.gd, syn.tau);
  const byM = Object.fromEntries(r.fits.map(f => [f.model, f]));
  for (const [big, subs] of [["5P", ["GC", "GB", "HC", "HB", "MB", "CTS"]], ["GC", ["HC", "HB"]], ["GB", ["HB", "MB", "CTS"]]]) {
    for (const sm of subs) assert(byM[big].S <= byM[sm].S * (1 + 1e-9) + 1e-15, `${big}.S must be <= ${sm}.S`);
  }
  if (byM.T0.m > 0) assert(byM["5P"].S <= byM.T0.S * (1 + 1e-9) + 1e-15, "5P.S must be <= T0.S when T0.m > 0");
  // T0 profile at m = 0.375 (index 11) must transition smoothly into m = 0.400 (index 12), without a 300x jump
  assert(byM.T0.prof[11] / byM.T0.prof[12] < 3.0, `expected smooth T0 profile across m=0.375..0.400, got ratio ${byM.T0.prof[11] / byM.T0.prof[12]}`);

  // Exact noiseless 2-parameter Bingham fluid selects a 3-parameter member by parsimony (not k=4 GB)
  const gd = Array.from({ length: 41 }, (_, i) => 0.01 * Math.pow(10, 5 * i / 40));
  const rBing = YF.analyze(gd, gd.map(g => 5 + 0.5 * g));
  assert.strictEqual(rBing.winner.k, 3, `noiseless Bingham must select a k=3 member, got ${rBing.winner.model} (k=${rBing.winner.k})`);
  for (const f of rBing.fits) {
    if (f.flags.includes("K=0")) {
      assert(!f.flags.includes("n->0") && !f.flags.includes("n~m") && !f.flags.includes("n at bound"), `K=0 fit must not carry spurious n flags: ${f.flags}`);
    }
  }
});

console.log(`All ${passed}/${passed} feature test suites passed.`);
