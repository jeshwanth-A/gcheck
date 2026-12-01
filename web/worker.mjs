const json = (data, status = 200) => Response.json(data, {status});

async function judge(env, prompt, input, schema) {
  const options = {
    method: "POST",
    headers: {"Content-Type": "application/json", Authorization: "Bearer " + env.GROQ_API_KEY},
    body: JSON.stringify({
      model: env.GROQ_MODEL || "qwen/qwen3.8-27b", temperature: 0, reasoning_effort: "none", max_completion_tokens: 3200,
      messages: [{role: "system", content: prompt}, {role: "user", content: JSON.stringify(input)}],
      response_format: {type: "json_schema", json_schema: {name: "report", strict: true, schema}}
    }),
  };
  const send = () => fetch("https://api.groq.com/openai/v1/chat/completions", {
    ...options, signal: AbortSignal.timeout(45000)
  });
  let response = await send();
  if (response.status === 429) {
    const delay = Number(response.headers.get("retry-after") || 5);
    if (Number.isFinite(delay) && delay >= 0 && delay <= 45) {
      await new Promise(resolve => setTimeout(resolve, (delay + 1) * 1000));
      response = await send();
    }
  }
  if (!response.ok) throw new Error(response.status === 429 ? "Groq is busy. Try again shortly." : "Groq could not complete the check.");
  return JSON.parse((await response.json()).choices[0].message.content);
}

function summary(claims, sources) {
  for (const c of claims) {
    if (c.verdict === "unsupported") {
      c.evidence = "";
      continue;
    }
    const valid = c.evidence.trim() && sources.some(p => p.includes(c.evidence));
    if (!valid) throw new Error("A policy quote could not be verified. Please try again.");
  }
  const supported = claims.filter(c => c.verdict === "supported").length;
  return {claims, score_percent: claims.length ? 100 * supported / claims.length : null};
}

async function check(request, env) {
  if (!request.headers.get("content-type")?.startsWith("application/json")) return json({error:"Expected JSON."}, 415);
  const body = await request.text();
  if (body.length > 15000) return json({error:"Answer is too long."}, 413);
  let input;
  try { input = JSON.parse(body); } catch { return json({error:"Invalid JSON."}, 400); }
  if (typeof input?.answer !== "string" || !input.answer.trim() || input.answer.length > 2500 ||
      typeof input.includeRag !== "boolean") return json({error:"Enter an answer of 1–2,500 characters."}, 400);
  const ids = input.ids;
  if (input.includeRag && (!Array.isArray(ids) || ids.length !== 3 || new Set(ids).size !== 3 ||
      !ids.every(i => Number.isInteger(i) && i >= 0 && i < config.data.passages.length))) return json({error:"Choose three valid passages."}, 400);
  const {policy} = config.data;
  const result = await judge(env, config.fullPrompt, {reference:policy, answer:input.answer}, config.fullSchema);
  const full = summary(result.claims, [policy]);
  const passages = input.includeRag ? ids.map(i => config.data.passages[i]) : [];
  let rag = null;
  if (input.includeRag) {
    const claims = full.claims.map((c, id) => ({id, claim:c.claim}));
    const rows = claims.length ? (await judge(env, config.ragPrompt, {passages, claims}, config.ragSchema)).judgments : [];
    rows.sort((a,b) => a.id-b.id);
    if (rows.length !== claims.length || rows.some((row,i) => row.id !== i)) throw new Error("The two checks returned different claim lists. Please retry.");
    rag = summary(rows.map((row,i) => ({...row, claim:claims[i].claim})), passages);
  }
  const score = !full.claims.length ? null : rag ? (full.score_percent + rag.score_percent)/2 : full.score_percent;
  return json({full, rag, passages, score_percent:score, grade:score === null ? null : score <= 25 ? "bad" : score < 75 ? "average" : "good"});
}

export default {
  async fetch(request, env) {
    const path = new URL(request.url).pathname;
    if (path === "/api/check" && request.method === "POST") {
      try { return await check(request, env); }
      catch (error) {
        const message = /^(Groq |A policy quote |The two checks )/.test(error.message) ? error.message : "The check could not finish. Please try again.";
        return json({error: message}, 502);
      }
    }
    if (request.method !== "GET" && request.method !== "HEAD") return new Response("Method not allowed", {status:405});
    if (path === "/api/handbook") return json(config.data);
    const file = path === "/" ? "index.html" : path.slice(1);
    const types = {"index.html":"text/html", "style.css":"text/css", "app.js":"text/javascript"};
    if (!Object.hasOwn(types, file)) return new Response("Page not found", {status:404});
    return new Response(config.assets[file], {headers:{"content-type":types[file]+"; charset=utf-8"}});
  }
};
