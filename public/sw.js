const CACHE_NAME = 'rex-player-memc-v4-offline-rife';
const ASSETS_TO_CACHE = [
  '/',
  '/index.html',
  '/manifest.json',
  '/icon.svg',
  '/pwa-192x192.png',
  '/pwa-512x512.png',
  '/pwa-maskable-512x512.png',
  '/apple-touch-icon.png'
];

self.addEventListener('install', (event) => {
  self.skipWaiting();
  event.waitUntil(
    caches.open(CACHE_NAME).then(async (cache) => {
      await cache.addAll(ASSETS_TO_CACHE).catch(() => {});
      // The WebAssembly runtime is large but required for offline RIFE inference.
      await cache.add('/ort-wasm/ort-wasm-simd-threaded.jsep.wasm').catch(() => {});
    })
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.map((k) => (k !== CACHE_NAME ? caches.delete(k) : Promise.resolve())))
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);
  if (
    event.request.method === 'HEAD' &&
    url.origin === self.location.origin &&
    url.pathname === '/ort-wasm/ort-wasm-simd-threaded.jsep.wasm'
  ) {
    event.respondWith(
      caches.open(CACHE_NAME).then(async (cache) => {
        const cached = await cache.match(
          new Request(url.href, { method: 'GET' })
        );
        if (!cached) return fetch(event.request);
        return new Response(null, {
          status: cached.status,
          statusText: cached.statusText,
          headers: cached.headers
        });
      })
    );
    return;
  }
  if (event.request.method !== 'GET') return;

  if (
    (url.protocol !== 'http:' && url.protocol !== 'https:') ||
    url.origin !== self.location.origin ||
    (url.pathname.startsWith('/api/') && url.pathname !== '/api/models/rife') ||
    url.pathname.startsWith('/__vite') ||
    event.request.headers.get('range')
  ) {
    return;
  }

  event.respondWith(
    (async () => {
      try {
        const response = await fetch(event.request);
        if (response && response.status === 200 && response.type === 'basic') {
          const clone = response.clone();
          event.waitUntil(
            caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone)).catch(() => {})
          );
        }
        return response;
      } catch {
        const cached = await caches.match(event.request);
        if (cached) return cached;
        if (event.request.mode === 'navigate') {
          const appShell = await caches.match('/');
          if (appShell) return appShell;
        }
        throw new Error('Offline resource is not cached');
      }
    })()
  );
});
