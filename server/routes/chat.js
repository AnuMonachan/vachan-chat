const { callAgent } = require('../services/agent');

async function handleChat(req, res, body, json) {
  const message = (body.message || '').trim();

  if (!message) {
    return json(res, 400, { error: 'Message is required' });
  }

  try {
    const result = await callAgent(message);
    return json(res, 200, result);
  } catch (err) {
    console.error('Agent error:', err.message);
    return json(res, 500, { type: 'error', content: 'Something went wrong. Please try again.' });
  }
}

module.exports = { handleChat };