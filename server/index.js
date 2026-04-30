require('dotenv').config();
const http = require('node:http');
const { handleChat } = require('./routes/chat');
const { handleWhatsapp } = require('./routes/whatsapp');

const PORT = process.env.PORT || 3000;

// ── Minimal body parser ────────────────────────────────────────────────────
function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', chunk => chunks.push(chunk));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString();
      const ct = req.headers['content-type'] || '';
      if (ct.includes('application/json')) {
        try { resolve(JSON.parse(raw)); } catch { resolve({}); }
      } else if (ct.includes('application/x-www-form-urlencoded')) {
        resolve(Object.fromEntries(new URLSearchParams(raw)));
      } else {
        resolve(raw);
      }
    });
    req.on('error', reject);
  });
}

// ── CORS headers ───────────────────────────────────────────────────────────
function setCors(res) {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
}

// ── JSON helper ────────────────────────────────────────────────────────────
function json(res, status, data) {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(data));
}

// ── Router ─────────────────────────────────────────────────────────────────
const server = http.createServer(async (req, res) => {
  setCors(res);

  // Handle preflight
  if (req.method === 'OPTIONS') {
    res.writeHead(204);
    res.end();
    return;
  }

  try {
    const body = await readBody(req);

    if (req.method === 'GET' && req.url === '/health') {
      return json(res, 200, { status: 'ok' });
    }

    if (req.method === 'POST' && req.url === '/chat') {
      return await handleChat(req, res, body, json);
    }

    if (req.method === 'POST' && req.url === '/whatsapp/incoming') {
      return await handleWhatsapp(req, res, body);
    }

    json(res, 404, { error: 'Not found' });
  } catch (err) {
    console.error('Server error:', err);
    json(res, 500, { error: 'Internal server error' });
  }
});

server.listen(PORT, () => console.log(`Node server running on :${PORT}`));