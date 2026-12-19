import base from './browser-chat.config.mjs';

const port = Number(process.env.THOR_CHAT_PORT || 18780);
if (!Number.isInteger(port) || port < 1024 || port > 65535) {
  throw new Error('Invalid THOR_CHAT_PORT');
}
const proxy = Object.fromEntries(['/v1', '/props', '/slots', '/comfy'].map(path => [
  path, {target: 'http://127.0.0.1:18781', changeOrigin: false, timeout: 240000, proxyTimeout: 240000}
]));

export default {...base, preview: {...base.preview, port, proxy}};
