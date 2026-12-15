// Compare the browser app's core (between CORE-BEGIN and CORE-END) with the Python package.
const fs = require("fs"), path = require("path");
const src = process.argv[2] || path.join(__dirname, "..", "web", "yield_stress_family_fit.html"), ref = JSON.parse(fs.readFileSync(process.argv[3] || path.join(__dirname, "app_reference.json")));
let code = fs.readFileSync(src, "utf8");
const a = code.indexOf("/* CORE-BEGIN */"), b = code.indexOf("/* CORE-END */");
if (a >= 0) code = code.slice(a, b);
const YF = new Function(code + "\nreturn YF;")();
let bad = 0, n = 0;
for (const [name, c] of Object.entries(ref)) {
  const t0 = Date.now(), r = YF.analyze(c.gd, c.tau), dt = Date.now() - t0;
  const ok = r.winner.model === c.winner && r.unscreened.model === c.unscreened && r.flag === c.flag;
  n++; if (!ok) bad++;
  console.log(`${name.padEnd(8)} ${dt} ms  winner ${r.winner.model}/${c.winner}  unscreened ${r.unscreened.model}/${c.unscreened}  flag ${r.flag}/${c.flag}  ${ok ? "OK" : "MISMATCH"}`);
  for (const f of r.fits) {
    const p = c.fits[f.model]; if (!p) { console.log("   missing in python", f.model); continue; }
    const dS = f.S / p.S - 1;
    const line = `   ${f.model.padEnd(4)} S js/py-1 ${dS.toExponential(2).padStart(10)}  tau0 ${f.tau0.toPrecision(5)}/${p.tau0.toPrecision(5)}  m ${f.m.toFixed(4)}/${p.m.toFixed(4)}  n ${(+f.n).toFixed(4)}/${(+p.n).toFixed(4)}  [${f.flags}]/[${p.flags}]`;
    n++; if (dS > 1e-6 || f.flags.replace("m at bound","").trim() !== p.flags.replace("m at bound","").trim()) { bad++; console.log(line + "  <--"); } else console.log(line);
  }
}
console.log(`${n - bad}/${n} checks agree`);
process.exit(bad ? 1 : 0);
