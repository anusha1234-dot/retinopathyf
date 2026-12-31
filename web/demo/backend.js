// Browser-only replacement for the Python server: same two calls, answered by worker.js.
const worker = new Worker("worker.js");
let waiting = null, last = null, loaded = 0, broken = false;
worker.onmessage = ({data}) => {
  if (data.progress !== undefined) { loaded = data.progress; $("progress").textContent = loaded < 100 ? loaded + "%" : ""; return; }
  if (data.fatal) { broken = true; console.error(data.fatal); if (waiting) waiting[1]("not_ready"); waiting = null; return; }
  if (data.error) { if (data.error === "failed") console.error(data.detail); waiting?.[1](data.error); } else waiting?.[0](data.result);
  waiting = null;
};
worker.onerror = () => { broken = true; waiting?.[1]("not_ready"); waiting = null; };
const esc = s => String(s).replace(/[&<>"']/g, c => "&#" + c.charCodeAt() + ";");
const NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"];
const percent = p => p > .95 ? "&gt;95%" : p < .01 ? "&lt;1%" : Math.round(p * 100) + "%";  // never 100%
function rate([k, n]) {
  if (!n) return "no cases";
  const z = 1.96, p = k / n, mid = (p + z * z / (2 * n)) / (1 + z * z / n), half = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n);
  const f = x => Math.round(100 * Math.min(1, Math.max(0, x))) + "%";
  return `${k}/${n} (${f(p)}; 95% CI ${f(mid - half)}–${f(mid + half)})`;
}
const rows = list => "<table>" + list.map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join("") + "</table>";

async function smallPhoto(file) {
  const bitmap = await createImageBitmap(file), scale = 480 / Math.max(bitmap.width, bitmap.height), c = document.createElement("canvas");
  c.width = bitmap.width * scale; c.height = bitmap.height * scale;
  c.getContext("2d").drawImage(bitmap, 0, 0, c.width, c.height);
  return `<img src="${c.toDataURL("image/jpeg", .88)}" alt="">`;
}
const STYLE = `.report{font:16px/1.55 Anek,"Noto Sans","Nirmala UI",system-ui,sans-serif;color:#0c3a47;background:#fff;max-width:780px;margin:0 auto;padding:24px}
.report *{box-sizing:border-box}.report h1{font-size:24px;line-height:1.25;margin:0 0 4px}.report h2{font-size:19px;margin:18px 0 4px}.report p{margin:6px 0}
.report table{border-collapse:collapse;width:100%}.report td,.report th{text-align:left;padding:5px 10px 5px 0;border-bottom:1px solid #d5e3e5}.report tr.on{font-weight:700;background:#dceef1}
.report .bar{height:12px;background:#0b6e86;border-radius:3px}.report td:last-child{min-width:90px}.report .note{color:#48636b;font-size:14px}
.report header{display:flex;gap:20px;align-items:center;margin-bottom:10px}.report header img{width:130px;border-radius:50%}
.report section{border-top:4px solid var(--c);padding:2px 0 10px;break-inside:avoid}.report .found{font-size:19px;font-weight:700;color:var(--c);line-height:1.4}
.report ol{display:flex;flex-wrap:wrap;gap:4px;list-style:none;padding:0;margin:10px 0}.report ol li{flex:1 1 80px;text-align:center;font-size:13px;line-height:1.35;padding:6px 2px;background:#e4eef0;border-radius:4px}
.report li.on{background:var(--c);color:#fff;font-weight:700}@media print{*{print-color-adjust:exact;-webkit-print-color-adjust:exact}}`;

function patientReport(r, photo, o, now) {
  const order = [o.lang, ...Object.keys(TEXT).filter(l => l !== o.lang)], first = TEXT[o.lang];
  return `<header>${photo}<div>${o.name.trim() ? `<b>${esc(o.name.trim())}</b><br>` : ""}${o.eye !== "unknown" ? esc(first.eyes[o.eye]) + "<br>" : ""}${esc(first.date)}: ${now}</div></header>` +
    order.map(l => { const t = TEXT[l]; return `<section lang="${l}"><h2>${esc(t.title)}</h2><p class="found">${esc(r.unclear ? t.unclear_found : t.found[r.stage])}</p>
<ol>${t.stages.map((s, i) => `<li class="${i === r.stage ? "on" : ""}">${i}<br>${esc(s)}</li>`).join("")}</ol>
<p><b>${esc(t.todo)}:</b> ${esc(r.unclear ? t.unclear_advice : t.advice[r.stage])}</p><p>${esc(r.unsure || r.unclear ? t.unsure : t.sure)}</p><p>${esc(t.emergency)}</p><p class="note">${esc(t.disclaimer)}</p></section>`; }).join("");
}
function doctorReport(r, photo, o, now) {
  const p = r.probs, second = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0])[1][1], test = r.card.test, g = test.per_grade[r.stage];
  const certainty = r.unsure ? "Low. Treat the grade as indeterminate." : p[r.stage] - p[second] < .2 ? "Moderate. The two leading grades are close." : "Higher than average for this model, but not diagnostic.";
  return `<h1>Diabetic retinopathy: automated screening report</h1><p>Investigational software output. Not a diagnosis. Requires review by an ophthalmologist.</p>` +
    rows([["Patient", esc(o.name.trim()) || "Not stated"], ["Laterality", {right: "OD (reported by user)", left: "OS (reported by user)", unknown: "Not stated"}[o.eye]], ["Date", now], ["Image", `Colour fundus photograph, ${r.width} × ${r.height} px`]]) +
    "<h2>Model output</h2>" + rows([["Predicted grade (ICDR)", `${r.stage} – ${NAMES[r.stage]}`], ["Leading differential", `${second} – ${NAMES[second]} (${percent(p[second])})`], ["Model certainty", certainty],
      ["P(referable DR, grade ≥ 2)", percent(r.referable)], ["P(severe NPDR or PDR, grade ≥ 3)", percent(p[3] + p[4])], ["Branch agreement", `CNN branch alone: ${r.cnn}. ResNet-50 branch alone: ${r.resnet}.`]]) +
    "<h2>Probability by ICDR grade</h2><table>" + NAMES.map((n, i) => `<tr class="${i === r.stage ? "on" : ""}"><td>${i}</td><td>${n}</td><td>${percent(p[i])}</td><td><div class="bar" style="width:${Math.max(1, p[i] * 100)}%"></div></td></tr>`).join("") + "</table>" +
    `<h2>Photograph</h2>${photo.replace("<img", '<img style="width:260px;max-width:100%"')}<p class="note">The model does not identify microaneurysms, haemorrhages, exudates, IRMA, venous beading or neovascularisation. Attention heatmaps are available only in the installed version of this software.</p>
<h2>Measured performance</h2><p>Measured on ${test.n} held-out photographs (${esc(r.card.dataset)}) never used for training or tuning. Counts are photographs; several come from the same patient, so true uncertainty is somewhat wider than the intervals shown.</p>` +
    rows([[`When the model reports grade ${r.stage}, it is correct in`, rate(g.ppv)], [`Sensitivity for grade ${r.stage}`, rate(g.sensitivity)], [`Specificity for grade ${r.stage}`, rate(g.specificity)],
      ["Sensitivity for referable DR (app referral rule)", rate(test.refer_sensitivity)], ["Specificity for referable DR (app referral rule)", rate(test.refer_specificity)], ["Exact five-grade accuracy", rate(test.correct)], ["Quadratic weighted kappa", test.qwk.toFixed(3)]]) +
    `<h2>Limitations</h2><ul><li>Diabetic macular oedema was not assessed. Other pathology (glaucoma, AMD, vascular occlusion, media opacity) was not assessed.</li><li>Image quality and gradability were not formally assessed.</li><li>A single 2D photograph cannot exclude peripheral lesions.</li><li>Previous laser photocoagulation or treatment is not recognised and may change the output.</li><li>Trained on photographs from Chinese screening programmes. Not validated in Indian patients or on other cameras.</li><li>No regulatory clearance and no prospective clinical validation.</li></ul>
<h2>Suggested correlation</h2><p>Dilated fundus examination; OCT if macular oedema is suspected; HbA1c, blood pressure, lipid and renal status, at the clinician's discretion.</p>`;
}

let saver = null;
if (window.claude?.use) window.claude.use("downloads").then(d => { saver = d; $("save").hidden = !d; }).catch(() => {});
else {  // an ordinary website, such as GitHub Pages
  saver = {save: async ({filename, data}) => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([data], {type: "text/html"})); link.download = filename; link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
  }};
  $("save").hidden = false;
}
const backend = {
  check: file => new Promise((yes, no) => { if (broken) return no("not_ready"); waiting = [r => { last = r; r.color = r.unclear ? COLORS[2] : COLORS[r.stage]; yes(r); }, no]; worker.postMessage(file); }),
  async report(kind, file, options) {
    const d = new Date(), two = n => String(n).padStart(2, "0"), now = `${two(d.getDate())}-${two(d.getMonth() + 1)}-${d.getFullYear()} ${two(d.getHours())}:${two(d.getMinutes())}`;
    const body = (kind === "me" ? patientReport : doctorReport)(last, await smallPhoto(file), options, now);
    const html = `<style>${STYLE}</style><div class="report" style="--c:${last.color}">${body}</div>`;
    const root = $("paper").shadowRoot || $("paper").attachShadow({mode: "open"});
    root.innerHTML = html;  // everything typed by a person went through esc()
    $("result").hidden = true; $("reportview").hidden = false; scrollTo(0, 0);
    $("save").onclick = () => saver.save({filename: kind === "me" ? "eye-check-report.html" : "eye-check-doctor-report.html",
      data: `<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>${kind === "me" ? esc(TEXT[options.lang].title) : "DR screening report"}</title></head><body>${html}</body></html>`}).catch(() => {});
  }
};
$("back").onclick = () => { $("reportview").hidden = true; $("result").hidden = false; };

// Sample photos, for people who only want to see how it works
const SAMPLES = {en: "No photo? Try a sample", kn: "ಫೋಟೋ ಇಲ್ಲವೇ? ಮಾದರಿ ಫೋಟೋ ಬಳಸಿ ನೋಡಿ", hi: "फ़ोटो नहीं है? नमूना फ़ोटो आज़माएँ"};
for (const l in SAMPLES) TEXT[l].samples = SAMPLES[l];
const samples = document.createElement("div");
samples.innerHTML = '<p class="label" data-t="samples"></p><div class="row" style="margin-top:10px"></div>';
for (let i = 0; i < 5; i++) {
  const b = document.createElement("button"), url = `samples/doctor_grade_${i}.jpg`;
  b.setAttribute("aria-label", "Sample " + (i + 1));
  b.style.cssText = `width:72px;height:72px;border-radius:50%;border:3px solid var(--teal);background:#000 url(${url}) center/cover`;
  b.onclick = async () => check(new File([await (await fetch(url)).blob()], "sample.jpg", {type: "image/jpeg"}));
  samples.lastChild.append(b);
}
$("intro").append(samples);
const credit = document.createElement("p");
credit.textContent = "Sample photos: DeepDRiD (Liu et al., Patterns, 2022), CC BY-SA 4.0";
document.querySelector("footer").append(credit);
const DEMO = {en: "This is a student demo, not an approved medical device.", kn: "ಇದು ವಿದ್ಯಾರ್ಥಿಗಳ ಪ್ರಾಯೋಗಿಕ ಯೋಜನೆ. ಅನುಮೋದಿತ ವೈದ್ಯಕೀಯ ಸಾಧನವಲ್ಲ.", hi: "यह छात्रों का डेमो है, स्वीकृत चिकित्सा उपकरण नहीं।"};
for (const l in DEMO) TEXT[l].demo = DEMO[l];
const demo = document.createElement("p");
demo.dataset.t = "demo"; demo.style.cssText = "font-weight:700;color:var(--deep)";
document.querySelector("footer").prepend(demo);
