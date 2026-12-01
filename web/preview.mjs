// Run the built Worker locally with Node 22+ and the project's .env file.
import http from "node:http";
import worker from "../dist/server/index.js";
const server = http.createServer(async (req, res) => {
  try {
    const parts = [];
    for await (const part of req) parts.push(part);
    const request = new Request("http://localhost" + req.url, {
      method:req.method, headers:req.headers, body:parts.length ? Buffer.concat(parts) : undefined
    });
    const reply = await worker.fetch(request, process.env);
    res.writeHead(reply.status, Object.fromEntries(reply.headers));
    res.end(Buffer.from(await reply.arrayBuffer()));
  } catch { res.writeHead(500).end(); }
});
server.listen(0, "127.0.0.1", () => console.log("http://127.0.0.1:" + server.address().port));
