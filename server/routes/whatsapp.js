const twilio = require('twilio');
const { callAgent } = require('../services/agent');

const twilioClient = twilio(
  process.env.TWILIO_ACCOUNT_SID,
  process.env.TWILIO_AUTH_TOKEN
);

// Split long messages to avoid Twilio's 1600 char limit
function splitMessage(text, limit = 1500) {
  const chunks = [];
  let current = text;
  while (current.length > limit) {
    let i = current.lastIndexOf('\n', limit);
    if (i === -1) i = current.lastIndexOf(' ', limit);
    if (i === -1) i = limit;
    chunks.push(current.substring(0, i).trim());
    current = current.substring(i).trim();
  }
  if (current) chunks.push(current);
  return chunks;
}

async function handleWhatsapp(req, res, body) {
  const incomingMessage = (body.Body || '').trim();
  const mediaUrl = body.MediaUrl0 || null;
  const from = body.From || '';
  const to = body.To || '';

  console.log(`[WhatsApp] From: ${from} | Message: "${incomingMessage}" | Media: ${mediaUrl}`);

  // Acknowledge Twilio immediately to avoid 15s timeout
  res.writeHead(200, { 'Content-Type': 'text/xml' });
  res.end('<Response></Response>');

  // Process in background
  try {
    let agentInput = incomingMessage;

    if (mediaUrl) {
      agentInput = /\.(ogg|mp3|wav)$/i.test(mediaUrl)
        ? `Transcribe this audio file: ${mediaUrl}`
        : incomingMessage || 'What is in this media file?';
    }

    if (!agentInput) {
      await twilioClient.messages.create({
        from: to,
        to: from,
        body: '👋 Welcome to Vachan Chat!\n\nTry:\n• "Translate hello to Hindi"\n• "Generate Malayalam speech for welcome"\n• Send an audio file to transcribe it',
      });
      return;
    }

    console.log(`[WhatsApp] Calling agent for "${agentInput}"...`);
    const start = Date.now();
    const result = await callAgent(agentInput);
    console.log(`[WhatsApp] Agent responded in ${((Date.now() - start) / 1000).toFixed(2)}s:`, result);

    if (result.type === 'audio' || result.type === 'local_audio') {
      const audioUrl = result.type === 'local_audio'
        ? `https://${req.headers.host}/assets/${result.filename}`
        : result.content;

      console.log(`[WhatsApp] Sending audio: ${audioUrl}`);
      await twilioClient.messages.create({
        from: to,
        to: from,
        body: '🔊 Here is your audio:',
        mediaUrl: [audioUrl],
      });
    } else {
      for (const chunk of splitMessage(result.content)) {
        if (chunk.trim()) {
          await twilioClient.messages.create({ from: to, to: from, body: chunk });
        }
      }
    }

    console.log('[WhatsApp] Successfully sent response.');
  } catch (err) {
    console.error('[WhatsApp] Async error:', err.message);
    try {
      await twilioClient.messages.create({
        from: to,
        to: from,
        body: '⚠️ Sorry, your request failed. Please try again.',
      });
    } catch (twErr) {
      console.error('[WhatsApp] Failed to send error message:', twErr.message);
    }
  }
}

module.exports = { handleWhatsapp };