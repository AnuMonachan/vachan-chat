const AGENT_URL = process.env.AGENT_SERVICE_URL || 'http://localhost:8001';

async function callAgent(message) {
  const response = await fetch(`${AGENT_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message }),
    signal: AbortSignal.timeout(30000),
  });

  if (!response.ok) {
    throw new Error(`Agent responded with HTTP ${response.status}`);
  }

  return response.json(); // { type: "text"|"audio", content: "..." }
}

module.exports = { callAgent };