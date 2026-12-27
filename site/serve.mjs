import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = new URL('../dist/site/', import.meta.url);
const types = {
  '.html':'text/html; charset=utf-8', '.css':'text/css', '.mjs':'text/javascript', '.wasm':'application/wasm',
  '.json':'application/json', '.png':'image/png', '.svg':'image/svg+xml', '.woff2':'font/woff2',
  '.aim':'text/plain; charset=utf-8', '.txt':'text/plain; charset=utf-8',
  '.js':'text/javascript', '.webmanifest':'application/manifest+json'
};

export async function serve(port = 0, override = undefined) {
  const prefix = '/aim-language/';
  const server = createServer(async (req, res) => {
    try {
      const url = new URL(req.url, 'http://localhost');
      if (url.pathname === '/' || url.pathname === prefix.slice(0, -1)) {
        return res.writeHead(302, {location: prefix}).end();
      }
      const file = url.pathname.slice(prefix.length) || 'index.html';
      if (!url.pathname.startsWith(prefix) || !/^(?:(?:examples|fonts|vendor)\/)?[\w.-]+$/.test(file)) {
        return res.writeHead(404).end();
      }
      const source = await readFile(new URL(file, root));
      const data = override ? await override(file, source) : source;
      if (data === null) return res.destroy();
      res.writeHead(200, {'Content-Type': types[extname(file)] || 'application/octet-stream',
                          'Content-Length': data.length, 'Cache-Control':'no-cache'});
      res.end(data);
    } catch { res.writeHead(404).end(); }
  });
  await new Promise((resolve, reject) => server.once('error', reject).listen(port, '127.0.0.1', resolve));
  return {server, url: 'http://127.0.0.1:' + server.address().port + prefix};
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const app = await serve(Number(process.env.PORT || 4177));
  console.log(app.url);
}
