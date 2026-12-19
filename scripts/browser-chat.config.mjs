import { homedir } from 'node:os';
import { join } from 'node:path';

// Official prebuilt llama-ui, verified against its published SHA256 receipt.
const assetHash = '75ee8d2f0b70c2338af2cfced9587e41357aaec78f2aa0452d5ad688edf96382';
const backend = 'http://127.0.0.1:18080';

export default {
  appType: 'spa',
  build: { outDir: join(homedir(), '.cache/thorbench/browser-chat', assetHash) },
  preview: {
    host: '127.0.0.1', port: 18780, strictPort: true,
    proxy: { '/v1': backend, '/props': backend, '/slots': backend },
  },
};
