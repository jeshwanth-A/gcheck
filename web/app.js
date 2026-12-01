const $ = id => document.getElementById(id);
const form = $("form"), field = $("answer"), status = $("status");
const initial = $("results").firstElementChild.cloneNode(true);
const buttons = [...document.querySelectorAll("[data-i]")];
let handbook, encoder;

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function reset() {
  $("results").replaceChildren(initial.cloneNode(true));
  $("evidence").hidden = true;
  status.textContent = "";
  for (const b of buttons) b.setAttribute("aria-pressed", String(field.value === handbook.examples[Number(b.dataset.i)]));
}
for (const b of buttons) b.onclick = () => {
  field.value = handbook.examples[Number(b.dataset.i)];
  reset();
};
field.oninput = reset;
$("rag").onchange = reset;

async function retrieve(answer) {
  const index = handbook.examples.indexOf(answer);
  if (index !== -1) return handbook.examplePassages[index];
  status.textContent = "Finding the three closest passages. The first search downloads the language model…";
  if (!encoder) {
    const {env, pipeline} = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2/dist/transformers.min.js");
    env.allowLocalModels = false;
    env.backends.onnx.wasm.numThreads = 1;
    encoder = await pipeline("feature-extraction", handbook.model, {dtype:"q8", device:"wasm", revision:handbook.revision});
  }
  const vector = (await encoder(answer, {pooling:"mean", normalize:true, truncation:true, max_length:256})).data;
  return handbook.vectors.map((v,id) => ({id, score:v.reduce((n,x,i) => n+x*vector[i],0)}))
    .sort((a,b) => b.score-a.score).slice(0,3).map(x => x.id);
}
const pct = n => n === null ? "—" : n.toLocaleString(undefined,{maximumFractionDigits:2}) + "%";
function metric(label, report) {
  const box = el("div",undefined,"measure"), row = el("div");
  row.append(el("span",label), el("strong",pct(report.score_percent)));
  const bar = el("progress"); bar.max = 100; bar.value = report.score_percent || 0; bar.setAttribute("aria-label",label);
  const count = report.claims.filter(c => c.verdict === "supported").length;
  box.append(row,bar,el("p",count + " of " + report.claims.length + " claims supported","note"));
  return box;
}
function render(data) {
  const results = $("results"), claims = $("claims");
  results.replaceChildren(el("div",pct(data.score_percent),"score-value"),el("span",data.grade || "No factual claims","grade"),
    el("p",data.rag ? "Mean of both checks" : "Full-policy score","note"),metric("Full policy",data.full));
  if (data.rag) results.append(metric("Top 3 passages · RAG",data.rag));
  claims.replaceChildren();
  data.full.claims.forEach((claim,i) => {
    const card = el("article",undefined,"claim");
    const verdicts = [claim, ...(data.rag ? [data.rag.claims[i]] : [])];
    const supported = verdicts.filter(c => c.verdict === "supported").length;
    const heading = el("div",undefined,"claim-heading");
    heading.append(el("h3",claim.claim), el("strong",pct(100 * supported / verdicts.length),"claim-score"));
    card.append(heading);
    for (const [label, row] of [["Full policy",claim],["RAG",data.rag?.claims[i]]]) {
      if (!row) continue;
      card.append(el("p",label + " · " + row.verdict));
      if (row.evidence) card.append(el("blockquote",row.evidence));
    }
    claims.append(card);
  });
  $("evidence").hidden = !data.full.claims.length;
  $("retrieved").hidden = !data.rag;
  $("passages").replaceChildren(...data.passages.map(p => el("p",p)));
  status.textContent = "Check complete.";
}
form.onsubmit = async event => {
  event.preventDefault();
  const answer = field.value.trim();
  if (!answer) { status.textContent = "Enter an answer first."; field.focus(); return; }
  $("controls").disabled = true;
  try {
    const includeRag = $("rag").checked;
    const ids = includeRag ? await retrieve(answer) : [];
    status.textContent = includeRag ? "Checking the full policy and retrieved passages…" : "Checking the full policy…";
    const response = await fetch("/api/check",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({answer,includeRag,ids})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Check failed. Please retry.");
    render(data);
  } catch(error) {
    status.textContent = error.message;
  } finally { $("controls").disabled = false; }
};
try {
  const response = await fetch("/api/handbook");
  if (!response.ok) throw new Error();
  handbook = await response.json();
  $("policy").textContent = handbook.policy;
  $("controls").disabled = false;
} catch { status.textContent = "The handbook could not load. Refresh to retry."; }
