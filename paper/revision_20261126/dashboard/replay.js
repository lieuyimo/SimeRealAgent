const $ = (id) => document.getElementById(id);
const seedSel = $("rSeed"), armSel = $("rArm"), body = $("rBody");
const frame = $("rFrame"), meta = $("rMeta"), status = $("rStatus");
let cur = 0, timer = null;

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
for (const r of REPLAY) seedSel.add(new Option("seed " + r.seed, String(r.seed)));
for (const k of ARM_ORDER) armSel.add(new Option(ARM_LABELS[k], k));

function data() { return REPLAY.find((r) => String(r.seed) === String(seedSel.value)); }
function arm() { return data().arms[armSel.value]; }

function render() {
  const r = data(), a = arm(), t = a.trials;
  if (cur < 0) cur = t.length - 1;
  if (cur >= t.length) cur = 0;
  frame.src = r.frame;
  body.innerHTML = t.map((x, i) =>
    `<tr class="${i === cur ? "cur " : ""}${x.ok ? "ok" : "fail"}" data-i="${i}">` +
    `<td>${x.i}</td><td>${x.ok ? "✓" : "✗"}</td><td>${esc(x.stage)}</td><td>${esc(x.op)}</td>` +
    `<td>${x.grasp.toFixed(1)}</td><td>${x.grip.toFixed(1)}</td><td>${x.pre.toFixed(1)}</td></tr>`
  ).join("");
  meta.textContent = `Layout ${r.seed} · ${ARM_LABELS[armSel.value]} · ${a.success ? "solved" : "not solved"}${a.first ? " · first success trial " + a.first : ""}`;
  const x = t[cur];
  status.textContent = `Trial ${x.i}/12 · ${x.ok ? "success" : "failed" + (x.stage !== "—" ? " at " + x.stage : "")}`;
  [...body.querySelectorAll("tr")].forEach((tr) => {
    tr.onclick = () => { cur = Number(tr.dataset.i); render(); };
  });
}
function step(d) { cur += d; render(); }
$("rPrev").onclick = () => step(-1);
$("rNext").onclick = () => step(1);
$("rPlay").onclick = () => {
  if (timer) { clearInterval(timer); timer = null; $("rPlay").textContent = "Play"; return; }
  $("rPlay").textContent = "Pause";
  timer = setInterval(() => { cur = (cur + 1) % 12; render(); }, 900);
};
seedSel.onchange = () => { cur = 0; render(); };
armSel.onchange = () => { cur = 0; render(); };
render();
