import assert from 'node:assert/strict';
import { test } from 'node:test';

const base = process.env.THOR_CHAT_TEST_URL || 'http://127.0.0.1:18780';

test('browser entry and deep conversation URLs serve the same application', async () => {
  const entry = await fetch(base);
  assert.equal(entry.status, 200);
  assert.match(entry.headers.get('content-type'), /text\/html/);
  const html = await entry.text();
  assert.match(html, /<html/);
  const deep = await fetch(`${base}/chat/browser-route-check`);
  assert.equal(deep.status, 200);
  assert.equal(await deep.text(), html);
});

test('model API routes return Qwen metadata rather than the HTML fallback', async () => {
  const models = await fetch(`${base}/v1/models`).then(r => r.json());
  assert.ok(models.data.some(model => model.id === 'qwen'));
  const props = await fetch(`${base}/props`).then(r => r.json());
  assert.equal(props.default_generation_settings.n_ctx, 16384);
});

test('chat proxy preserves streaming events and the actual model response', async () => {
  const response = await fetch(`${base}/v1/chat/completions`, {
    method: 'POST', headers: { 'Content-Type': 'application/json', 'Origin': new URL(base).origin },
    body: JSON.stringify({model: 'qwen', messages: [{role: 'user', content: 'Reply with exactly BROWSER_PROXY_OK.'}],
      max_tokens: 32, temperature: 0, stream: true, chat_template_kwargs: {enable_thinking: false}})
  });
  assert.equal(response.status, 200);
  assert.match(response.headers.get('content-type'), /text\/event-stream/);
  const body = await response.text();
  const events = body.split('\n').filter(line => line.startsWith('data: ') && !line.includes('[DONE]'));
  const content = events.map(line => JSON.parse(line.slice(6)).choices?.[0]?.delta?.content ?? '').join('');
  assert.match(content, /BROWSER_PROXY_OK/);
  assert.match(body, /\[DONE\]/);
});
