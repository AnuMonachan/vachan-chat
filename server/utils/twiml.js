const twilio = require('twilio');

function buildTwimlText(text) {
  const twiml = new twilio.twiml.MessagingResponse();
  twiml.message(text);
  return twiml.toString();
}

function buildTwimlAudio(text, audioUrl) {
  const twiml = new twilio.twiml.MessagingResponse();
  const msg = twiml.message(text || '🔊 Audio response');
  msg.media(audioUrl);
  return twiml.toString();
}

module.exports = { buildTwimlText, buildTwimlAudio };