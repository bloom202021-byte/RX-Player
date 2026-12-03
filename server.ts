import express from 'express';
import fs from 'fs';
import http from 'http';
import path from 'path';
import zlib from 'zlib';
import { createServer as createViteServer } from 'vite';
import {
  assertSafePublicUrl,
  safeExternalFetch,
  sanitizeProxyResponseHeaders,
  sanitizeRefererHeader,
  UrlValidationError,
  validateExternalUrlSyntax
} from './serverUrlGuard';

const ANIXART_UA =
  'AnixartApp/9.0 BETA 5-25062213 (Android 13; SDK 33; arm64-v8a; Xiaomi M2102J20SG; ru)';
const BROWSER_UA =
  'Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36';
const DEFAULT_RIFE_MODEL_URL =
  'https://huggingface.co/walterlow/RIFE_fp32_timestep/resolve/ee09066f9822f8b28b8477a1b4cc30f19d607590/RIFE_fp32_timestep.onnx';

const ANIXART_API_BASES = [
  'https://api.anixart.tv',
  'https://api.anixart.app',
  'https://api-s.anixsekai.com'
];

async function fetchAnixartJson(endpointPath: string): Promise<any> {
  let lastErr: unknown = null;
  for (const base of ANIXART_API_BASES) {
    try {
      const res = await fetch(`${base}${endpointPath}`, {
        headers: {
          'User-Agent': ANIXART_UA,
          Accept: 'application/json'
        },
        signal: AbortSignal.timeout(9000)
      });
      if (res.ok) {
        return await res.json();
      }
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error(`Failed to fetch Anixart path: ${endpointPath}`);
}

function decodeKodikSrc(encoded: string): string {
  if (!encoded) return '';
  if (encoded.includes('//')) {
    return encoded.startsWith('//') ? `https:${encoded}` : encoded;
  }
  const rotated = encoded.replace(/[a-zA-Z]/g, (ch) => {
    const code = ch.charCodeAt(0) + 18;
    const limit = ch <= 'Z' ? 90 : 122;
    return String.fromCharCode(limit >= code ? code : code - 26);
  });
  let decoded = '';
  try {
    decoded = Buffer.from(rotated, 'base64').toString('utf8');
  } catch {
    decoded = encoded;
  }
  if (decoded.startsWith('//')) {
    return `https:${decoded}`;
  }
  if (!decoded.startsWith('http://') && !decoded.startsWith('https://') && decoded.includes('.')) {
    return `https://${decoded.replace(/^\/+/, '')}`;
  }
  return decoded;
}

function parseKodikSkipTimings(skipStr: string): Array<{ start: number; end: number; label: string }> {
  if (!skipStr) return [];
  const toSec = (t: string) => {
    const parts = t.trim().split(':').map((n) => parseInt(n, 10) || 0);
    if (parts.length === 1) return parts[0];
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    return parts[0] * 3600 + parts[1] * 60 + parts[2];
  };
  const segments = skipStr.split(',').map((s) => s.trim()).filter(Boolean);
  const result: Array<{ start: number; end: number; label: string }> = [];
  segments.forEach((seg, idx) => {
    const m = seg.match(/^([0-9:]+)-([0-9:]+)$/);
    if (m) {
      const start = toSec(m[1]);
      const end = toSec(m[2]);
      if (end > start) {
        result.push({
          start,
          end,
          label: idx === 0 ? 'Пропустить опенинг' : 'Пропустить эндинг'
        });
      }
    }
  });
  return result;
}

export async function resolveKodikIframeUrl(rawIframeUrl: string): Promise<{
  streamUrl: string;
  streamType: 'hls' | 'mp4';
  qualities: Record<string, string>;
  thumbnails: string[];
  skipTimings: Array<{ start: number; end: number; label: string }>;
  translationTitle?: string;
}> {
  const parsedUrl = await assertSafePublicUrl(rawIframeUrl, { allowProtocolRelative: true });
  // Strip IP-bound temporary query parameters (?d=...&s=...&ip=...) that cause 500 ds error on Kodik
  const baseEmbedUrl = `${parsedUrl.origin}${parsedUrl.pathname}`;

  const pageRes = await safeExternalFetch(baseEmbedUrl, {
    headers: {
      'User-Agent': BROWSER_UA,
      Referer: `${parsedUrl.origin}/`,
      Accept: 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8'
    }
  });

  if (!pageRes.ok) {
    throw new Error(`Kodik embed page returned HTTP ${pageRes.status}`);
  }

  const html = await pageRes.text();

  const domain = html.match(/var\s+domain\s*=\s*"([^"]+)"/)?.[1] || parsedUrl.hostname;
  const d_sign = html.match(/var\s+d_sign\s*=\s*"([^"]+)"/)?.[1] || '';
  const pd = html.match(/var\s+pd\s*=\s*"([^"]+)"/)?.[1] || domain;
  const pd_sign = html.match(/var\s+pd_sign\s*=\s*"([^"]+)"/)?.[1] || d_sign;
  const ref = html.match(/var\s+ref\s*=\s*"([^"]*)"/)?.[1] || `${parsedUrl.origin}/`;
  const ref_sign = html.match(/var\s+ref_sign\s*=\s*"([^"]+)"/)?.[1] || '';

  const vType =
    html.match(/vInfo\.type\s*=\s*['"]([^'"]+)['"]/)?.[1] ||
    html.match(/var\s+type\s*=\s*['"]([^'"]+)['"]/)?.[1] ||
    'seria';
  const vId =
    html.match(/vInfo\.id\s*=\s*['"]([^'"]+)['"]/)?.[1] ||
    html.match(/var\s+videoId\s*=\s*['"]([^'"]+)['"]/)?.[1] ||
    '';
  const vHash =
    html.match(/vInfo\.hash\s*=\s*['"]([^'"]+)['"]/)?.[1] ||
    parsedUrl.pathname.split('/').filter(Boolean)[2] ||
    '';

  const translationTitle = html.match(/var\s+translationTitle\s*=\s*"([^"]+)"/)?.[1];

  const thumbMatches = html.match(/var\s+thumbnails\s*=\s*\[([\s\S]*?)\];/);
  const thumbnails: string[] = [];
  if (thumbMatches && thumbMatches[1]) {
    for (const m of thumbMatches[1].matchAll(/"(https?:\/\/[^"]+)"/g)) {
      thumbnails.push(m[1]);
    }
  }

  const skipRaw = html.match(/parseSkipButton\("([^"]+)"/)?.[1] || '';
  const skipTimings = parseKodikSkipTimings(skipRaw);

  const ftorBody = new URLSearchParams({
    d: domain,
    d_sign,
    pd,
    pd_sign,
    ref,
    ref_sign,
    bad_user: 'false',
    cdn_is_working: 'true',
    type: vType,
    id: vId,
    hash: vHash,
    info: '{}'
  });

  const ftorRes = await safeExternalFetch(`${parsedUrl.origin}/ftor`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
      'X-Requested-With': 'XMLHttpRequest',
      Origin: parsedUrl.origin,
      Referer: baseEmbedUrl,
      'User-Agent': BROWSER_UA
    },
    body: ftorBody.toString()
  });

  if (!ftorRes.ok) {
    throw new Error(`Kodik /ftor endpoint returned HTTP ${ftorRes.status}`);
  }

  const ftorData: any = await ftorRes.json();
  const qualities: Record<string, string> = {};

  if (ftorData.links && typeof ftorData.links === 'object') {
    for (const [qKey, linkArr] of Object.entries(ftorData.links)) {
      if (Array.isArray(linkArr) && linkArr.length > 0 && linkArr[0]?.src) {
        const decodedUrl = decodeKodikSrc(String(linkArr[0].src));
        if (decodedUrl) {
          const label = qKey.endsWith('p') ? qKey : `${qKey}p`;
          qualities[label] = decodedUrl;
        }
      }
    }
  }

  const preferredOrder = ['1080p', '720p', '480p', '360p', '240p'];
  let bestStream = '';
  for (const q of preferredOrder) {
    if (qualities[q]) {
      bestStream = qualities[q];
      break;
    }
  }
  if (!bestStream) {
    const allVals = Object.values(qualities);
    if (allVals.length > 0) bestStream = allVals[allVals.length - 1];
  }

  if (!bestStream && ftorData.link) {
    bestStream = decodeKodikSrc(String(ftorData.link));
    if (bestStream) qualities['Auto'] = bestStream;
  }

  if (!bestStream) {
    throw new Error('Не удалось извлечь прямую ссылку потока из Kodik');
  }

  const isHls = bestStream.includes('.m3u8') || bestStream.includes(':hls:');
  return {
    streamUrl: bestStream,
    streamType: isHls ? 'hls' : 'mp4',
    qualities,
    thumbnails,
    skipTimings,
    translationTitle
  };
}

async function resolveSibnetUrl(sibnetUrl: string): Promise<{
  streamUrl: string;
  streamType: 'mp4';
  qualities: Record<string, string>;
}> {
  const parsedSibnet = await assertSafePublicUrl(sibnetUrl);
  const res = await safeExternalFetch(parsedSibnet.toString(), {
    headers: {
      'User-Agent': BROWSER_UA,
      Referer: 'https://video.sibnet.ru/'
    }
  });
  const html = await res.text();
  const relMatch = html.match(/player\.src\(\[\{src:\s*["']([^"']+\.mp4[^"']*)["']/i);
  if (!relMatch) {
    throw new Error('Не удалось извлечь MP4 поток из Sibnet');
  }
  const directPath = relMatch[1].startsWith('http')
    ? relMatch[1]
    : `https://video.sibnet.ru${relMatch[1]}`;
  const validDirect = await assertSafePublicUrl(directPath);
  const headRes = await safeExternalFetch(validDirect.toString(), {
    method: 'HEAD',
    headers: {
      'User-Agent': BROWSER_UA,
      Referer: parsedSibnet.toString()
    }
  });
  await headRes.body?.cancel().catch(() => {});
  const finalUrl = headRes.url || validDirect.toString();
  const proxiedUrl = `/api/proxy-media?url=${encodeURIComponent(finalUrl)}&referer=${encodeURIComponent('https://video.sibnet.ru/')}`;
  return {
    streamUrl: proxiedUrl,
    streamType: 'mp4',
    qualities: { '720p': proxiedUrl }
  };
}

function isKodikHostname(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return /(?:^|\.)kodik(?:player|info|biz)?\.[a-z]{2,}$/i.test(h) || h === 'aniqit.com' || h.endsWith('.aniqit.com');
}

function isSibnetHostname(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return h === 'sibnet.ru' || h.endsWith('.sibnet.ru');
}

function extractAnixartReleaseId(inputUrl: string): string | null {
  try {
    const parsed = validateExternalUrlSyntax(inputUrl);
    if (!/(?:^|\.)anixart(?:-app)?\.(?:com|tv)$/i.test(parsed.hostname)) {
      return null;
    }
    const m = parsed.pathname.match(/\/release\/(\d+)/i);
    return m ? m[1] : null;
  } catch {
    return null;
  }
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json());

  // 0. Serve exact version-matched ONNX Runtime Web WASM & WebGPU JSEP binaries from node_modules
  const ortDistPath = path.resolve(process.cwd(), 'node_modules', 'onnxruntime-web', 'dist');
  const ortGzipCache = new Map<string, Buffer>();
  app.use('/ort-wasm', (req, res, next) => {
    if (
      req.method !== 'GET' ||
      req.headers.range ||
      !/\bgzip\b/i.test(String(req.headers['accept-encoding'] || ''))
    ) {
      next();
      return;
    }
    const cleanRel = req.path.replace(/^\/+/, '');
    if (!cleanRel || cleanRel.includes('/') || cleanRel.includes('\\') || cleanRel.includes('..')) {
      next();
      return;
    }
    if (!cleanRel.endsWith('.wasm') && !cleanRel.endsWith('.mjs') && !cleanRel.endsWith('.js')) {
      next();
      return;
    }
    const resolvedFile = path.resolve(ortDistPath, cleanRel);
    if (!resolvedFile.startsWith(ortDistPath + path.sep)) {
      next();
      return;
    }
    try {
      let gz = ortGzipCache.get(resolvedFile);
      if (!gz) {
        if (!fs.existsSync(resolvedFile)) {
          next();
          return;
        }
        const raw = fs.readFileSync(resolvedFile);
        gz = zlib.gzipSync(raw, { level: 6 });
        ortGzipCache.set(resolvedFile, gz);
      }
      res.setHeader('Access-Control-Allow-Origin', '*');
      res.setHeader('Cache-Control', 'public, max-age=3600');
      res.setHeader('Vary', 'Accept-Encoding');
      res.setHeader('Content-Encoding', 'gzip');
      res.setHeader(
        'Content-Type',
        cleanRel.endsWith('.wasm') ? 'application/wasm' : 'text/javascript; charset=utf-8'
      );
      res.setHeader('Content-Length', String(gz.length));
      res.status(200).send(gz);
    } catch {
      next();
    }
  });
  app.use(
    '/ort-wasm',
    express.static(ortDistPath, {
      setHeaders: (res, filePath) => {
        res.setHeader('Access-Control-Allow-Origin', '*');
        res.setHeader('Cache-Control', 'public, max-age=3600');
        if (filePath.endsWith('.wasm')) {
          res.setHeader('Content-Type', 'application/wasm');
        } else if (filePath.endsWith('.mjs') || filePath.endsWith('.js')) {
          res.setHeader('Content-Type', 'text/javascript; charset=utf-8');
        }
      }
    })
  );

  // Serve the pinned RIFE model same-origin so phone browsers do not depend on
  // cross-origin access to Hugging Face's signed Xet redirect.
  app.get('/api/models/rife', async (_req, res) => {
    try {
      const upstream = await safeExternalFetch(DEFAULT_RIFE_MODEL_URL, {
        headers: { 'User-Agent': BROWSER_UA },
        timeoutMs: 120000
      });
      if (!upstream.ok || !upstream.body) {
        await upstream.body?.cancel().catch(() => {});
        res.status(502).send(`RIFE model download failed (HTTP ${upstream.status})`);
        return;
      }

      const contentLength = Number(upstream.headers.get('content-length') || 0);
      if (contentLength > 64 * 1024 * 1024) {
        await upstream.body.cancel().catch(() => {});
        res.status(502).send('RIFE model exceeds the 64 MB limit');
        return;
      }

      res.status(200);
      res.setHeader('Content-Type', 'application/octet-stream');
      res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
      if (contentLength > 0) res.setHeader('Content-Length', String(contentLength));

      const reader = upstream.body.getReader();
      let transferredBytes = 0;
      let clientAborted = false;
      res.on('close', () => {
        if (!res.writableEnded) {
          clientAborted = true;
          void reader.cancel();
        }
      });
      while (!clientAborted && !res.writableEnded) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value) continue;
        transferredBytes += value.byteLength;
        if (transferredBytes > 64 * 1024 * 1024) {
          await reader.cancel();
          if (!res.headersSent) res.status(502).send('RIFE model exceeds the 64 MB limit');
          else res.destroy();
          return;
        }
        if (!res.write(Buffer.from(value))) {
          await new Promise<void>((resolve) => res.once('drain', resolve));
        }
      }
      if (!clientAborted && !res.writableEnded) res.end();
    } catch (err) {
      if (!res.headersSent) {
        res.status(502).send(err instanceof Error ? err.message : 'RIFE model download failed');
      }
    }
  });

  // 1. Anixart Release & Episode Directory Endpoint
  app.get('/api/anixart/release/:releaseId', async (req, res) => {
    try {
      const { releaseId } = req.params;
      if (!/^\d+$/.test(releaseId)) {
        res.status(400).json({ error: 'Некорректный идентификатор релиза Anixart' });
        return;
      }
      const requestedTypeId = req.query.typeId ? Number(req.query.typeId) : undefined;
      const requestedSourceId = req.query.sourceId ? Number(req.query.sourceId) : undefined;

      const [relData, typesData] = await Promise.all([
        fetchAnixartJson(`/release/${releaseId}`),
        fetchAnixartJson(`/episode/${releaseId}`)
      ]);

      const rel = relData?.release;
      if (!rel) {
        res.status(404).json({ error: 'Релиз Anixart не найден' });
        return;
      }

      const types = Array.isArray(typesData?.types)
        ? typesData.types.map((t: any) => ({
            id: t.id,
            name: t.name,
            icon: t.icon || null,
            episodesCount: t.episodes_count || 0,
            viewCount: t.view_count || 0,
            isSub: Boolean(t.is_sub)
          }))
        : [];

      let selectedTypeId = requestedTypeId;
      if (!selectedTypeId || !types.some((t: any) => t.id === selectedTypeId)) {
        selectedTypeId = types[0]?.id;
      }

      let sources: Array<{ id: number; name: string; episodesCount: number }> = [];
      let selectedSourceId = requestedSourceId;
      let episodes: Array<{
        position: number;
        name: string;
        url: string;
        iframe: boolean;
        isFiller: boolean;
      }> = [];

      if (selectedTypeId !== undefined) {
        const srcData = await fetchAnixartJson(`/episode/${releaseId}/${selectedTypeId}`);
        sources = Array.isArray(srcData?.sources)
          ? srcData.sources.map((s: any) => ({
              id: s.id,
              name: s.name,
              episodesCount: s.episodes_count || 0
            }))
          : [];

        if (!selectedSourceId || !sources.some((s) => s.id === selectedSourceId)) {
          // Prefer Kodik or direct sources first
          const preferred = sources.find((s) => /kodik|anilibria|direct/i.test(s.name)) || sources[0];
          selectedSourceId = preferred?.id;
        }

        if (selectedSourceId !== undefined) {
          const epData = await fetchAnixartJson(
            `/episode/${releaseId}/${selectedTypeId}/${selectedSourceId}`
          );
          episodes = Array.isArray(epData?.episodes)
            ? epData.episodes.map((ep: any) => ({
                position: ep.position,
                name: ep.name || `${ep.position} серия`,
                url: ep.url,
                iframe: Boolean(ep.iframe),
                isFiller: Boolean(ep.is_filler)
              }))
            : [];
        }
      }

      res.json({
        release: {
          id: rel.id,
          titleRu: rel.title_ru || rel.title_original || `Релиз #${rel.id}`,
          titleOriginal: rel.title_original || '',
          poster: rel.image || rel.poster || '',
          year: rel.year || '',
          studio: rel.studio || '',
          genres: rel.genres || '',
          description: rel.description || '',
          episodesReleased: rel.episodes_released || episodes.length,
          episodesTotal: rel.episodes_total || episodes.length,
          grade: rel.grade || 0
        },
        types,
        selectedTypeId: selectedTypeId ?? null,
        sources,
        selectedSourceId: selectedSourceId ?? null,
        episodes
      });
    } catch (err: any) {
      res.status(500).json({
        error: err?.message || 'Ошибка при получении данных релиза Anixart'
      });
    }
  });

  // 2. Universal Stream Resolver Endpoint (Anixart Release, Kodik, Sibnet, Direct HLS/MP4, or Webpage)
  app.post('/api/resolve-stream', async (req, res) => {
    try {
      const rawUrl = String(req.body?.url || '').trim();
      const reqTypeId = req.body?.typeId ? Number(req.body.typeId) : undefined;
      const reqSourceId = req.body?.sourceId ? Number(req.body.sourceId) : undefined;
      const reqEpisodePos = req.body?.episodePosition ? Number(req.body.episodePosition) : undefined;

      if (!rawUrl) {
        res.status(400).json({ error: 'URL не указан' });
        return;
      }

      // Case A: Anixart Release URL (e.g. https://anixart-app.com/release/20398)
      const releaseId = extractAnixartReleaseId(rawUrl);
      if (releaseId) {
        const [relData, typesData] = await Promise.all([
          fetchAnixartJson(`/release/${releaseId}`),
          fetchAnixartJson(`/episode/${releaseId}`)
        ]);

        const rel = relData?.release;
        if (!rel) {
          res.status(404).json({ error: `Релиз Anixart #${releaseId} не найден` });
          return;
        }

        const types = Array.isArray(typesData?.types)
          ? typesData.types.map((t: any) => ({
              id: t.id,
              name: t.name,
              icon: t.icon || null,
              episodesCount: t.episodes_count || 0,
              viewCount: t.view_count || 0,
              isSub: Boolean(t.is_sub)
            }))
          : [];

        if (types.length === 0) {
          res.status(404).json({ error: 'Для данного релиза еще нет доступных озвучек или серий' });
          return;
        }

        const chosenType =
          (reqTypeId ? types.find((t: any) => t.id === reqTypeId) : undefined) || types[0];
        const srcData = await fetchAnixartJson(`/episode/${releaseId}/${chosenType.id}`);
        const sources = Array.isArray(srcData?.sources)
          ? srcData.sources.map((s: any) => ({
              id: s.id,
              name: s.name,
              episodesCount: s.episodes_count || 0
            }))
          : [];

        if (sources.length === 0) {
          res.status(404).json({ error: 'Для выбранной озвучки не найдены источники видео' });
          return;
        }

        const orderedSources = [
          ...(reqSourceId ? sources.filter((s: any) => s.id === reqSourceId) : []),
          ...sources.filter((s: any) => /kodik|anilibria|direct/i.test(s.name) && s.id !== reqSourceId),
          ...sources.filter((s: any) => !/kodik|anilibria|direct/i.test(s.name) && s.id !== reqSourceId)
        ];

        let chosenSource = orderedSources[0] || sources[0];
        let episodes: Array<{
          position: number;
          name: string;
          url: string;
          iframe: boolean;
          isFiller: boolean;
        }> = [];
        let chosenEp: {
          position: number;
          name: string;
          url: string;
          iframe: boolean;
          isFiller: boolean;
        } | null = null;
        let resolvedStream: {
          streamUrl: string;
          streamType: 'hls' | 'mp4';
          qualities: Record<string, string>;
          thumbnails?: string[];
          skipTimings?: Array<{ start: number; end: number; label: string }>;
        } | null = null;
        let lastSourceErr: unknown = null;

        for (const candidateSource of orderedSources) {
          try {
            const epData = await fetchAnixartJson(
              `/episode/${releaseId}/${chosenType.id}/${candidateSource.id}`
            );
            const candidateEpisodes = Array.isArray(epData?.episodes)
              ? epData.episodes.map((ep: any) => ({
                  position: ep.position,
                  name: ep.name || `${ep.position} серия`,
                  url: ep.url,
                  iframe: Boolean(ep.iframe),
                  isFiller: Boolean(ep.is_filler)
                }))
              : [];

            if (candidateEpisodes.length === 0) continue;

            const candidateEp =
              (reqEpisodePos !== undefined
                ? candidateEpisodes.find((e: any) => e.position === reqEpisodePos)
                : undefined) || candidateEpisodes[0];

            let targetUrl = candidateEp.url;
            if (!targetUrl) {
              const targetData = await fetchAnixartJson(
                `/episode/target/${releaseId}/${candidateSource.id}/${candidateEp.position}`
              );
              targetUrl = targetData?.episode?.url || '';
            }
            if (!targetUrl) continue;

            let targetHost = '';
            try {
              targetHost = validateExternalUrlSyntax(targetUrl, { allowProtocolRelative: true }).hostname;
            } catch {
              targetHost = '';
            }

            if (targetHost && isKodikHostname(targetHost)) {
              resolvedStream = await resolveKodikIframeUrl(targetUrl);
            } else if (targetHost && isSibnetHostname(targetHost)) {
              resolvedStream = await resolveSibnetUrl(targetUrl);
            } else {
              const safeDirect = validateExternalUrlSyntax(targetUrl).toString();
              const isHls = safeDirect.includes('.m3u8') || safeDirect.includes(':hls:');
              resolvedStream = {
                streamUrl: safeDirect,
                streamType: isHls ? 'hls' : 'mp4',
                qualities: { Auto: safeDirect }
              };
            }

            chosenSource = candidateSource;
            episodes = candidateEpisodes;
            chosenEp = candidateEp;
            break;
          } catch (err) {
            lastSourceErr = err;
          }
        }

        if (!resolvedStream || !chosenEp) {
          res.status(502).json({
            error:
              (lastSourceErr as any)?.message ||
              'Не удалось извлечь видеопоток ни из одного источника для выбранной озвучки'
          });
          return;
        }

        const releaseTitle = rel.title_ru || rel.title_original || `Release ${releaseId}`;
        const fullTitle = `${releaseTitle} — ${chosenEp.name} (${chosenType.name})`;

        res.json({
          streamUrl: resolvedStream.streamUrl,
          streamType: resolvedStream.streamType,
          qualities: resolvedStream.qualities,
          title: fullTitle,
          sourceLabel: `Anixart • ${chosenType.name}`,
          poster: rel.image || rel.poster || resolvedStream.thumbnails?.[0] || '',
          thumbnails: resolvedStream.thumbnails || [],
          skipTimings: resolvedStream.skipTimings || [],
          anixart: {
            release: {
              id: rel.id,
              titleRu: releaseTitle,
              titleOriginal: rel.title_original || '',
              poster: rel.image || rel.poster || '',
              year: rel.year || '',
              studio: rel.studio || '',
              genres: rel.genres || '',
              description: rel.description || '',
              episodesReleased: rel.episodes_released || episodes.length,
              episodesTotal: rel.episodes_total || episodes.length,
              grade: rel.grade || 0
            },
            types,
            selectedTypeId: chosenType.id,
            sources,
            selectedSourceId: chosenSource.id,
            episodes,
            selectedEpisodePosition: chosenEp.position
          }
        });
        return;
      }

      const validatedInput = await assertSafePublicUrl(rawUrl, { allowProtocolRelative: true });
      const normalizedUrl = validatedInput.toString();

      // Case B: Direct Kodik / Aniqit Player Link
      if (isKodikHostname(validatedInput.hostname)) {
        const resolved = await resolveKodikIframeUrl(normalizedUrl);
        res.json({
          streamUrl: resolved.streamUrl,
          streamType: resolved.streamType,
          qualities: resolved.qualities,
          title: resolved.translationTitle
            ? `Kodik Stream (${resolved.translationTitle})`
            : 'Kodik HLS Stream',
          sourceLabel: 'Kodik • HLS Stream',
          poster: resolved.thumbnails?.[0] || '',
          thumbnails: resolved.thumbnails || [],
          skipTimings: resolved.skipTimings || []
        });
        return;
      }

      // Case C: Sibnet Link
      if (isSibnetHostname(validatedInput.hostname)) {
        const resolved = await resolveSibnetUrl(normalizedUrl);
        res.json({
          streamUrl: resolved.streamUrl,
          streamType: resolved.streamType,
          qualities: resolved.qualities,
          title: 'Sibnet Video Stream',
          sourceLabel: 'Sibnet • MP4 Stream'
        });
        return;
      }

      // Case D: Direct .m3u8 or .mp4/.webm URL, or HTML page containing embedded video/iframe
      if (/\.(m3u8)(\?|$)/i.test(normalizedUrl) || normalizedUrl.includes(':hls:manifest')) {
        res.json({
          streamUrl: normalizedUrl,
          streamType: 'hls',
          qualities: { Auto: normalizedUrl },
          title: normalizedUrl.split('/').pop()?.split('?')[0] || 'HLS_Stream.m3u8',
          sourceLabel: 'Сеть • HLS Stream'
        });
        return;
      }

      if (/\.(mp4|webm|mkv|mov|m4v|ogv)(\?|$)/i.test(normalizedUrl)) {
        res.json({
          streamUrl: normalizedUrl,
          streamType: 'mp4',
          qualities: { Auto: normalizedUrl },
          title: normalizedUrl.split('/').pop()?.split('?')[0] || 'Video_Stream.mp4',
          sourceLabel: 'Сеть • Direct Stream'
        });
        return;
      }

      // Probe URL headers to see if it's a direct media stream or an HTML page with embedded player
      const probeRes = await safeExternalFetch(normalizedUrl, {
        method: 'GET',
        headers: {
          'User-Agent': BROWSER_UA,
          Range: 'bytes=0-32768'
        },
        timeoutMs: 12000
      });
      const contentType = (probeRes.headers.get('content-type') || '').toLowerCase();

      if (
        contentType.includes('mpegurl') ||
        contentType.includes('vnd.apple.mpegurl') ||
        contentType.includes('x-mpegurl')
      ) {
        await probeRes.body?.cancel().catch(() => {});
        res.json({
          streamUrl: normalizedUrl,
          streamType: 'hls',
          qualities: { Auto: normalizedUrl },
          title: normalizedUrl.split('/').pop()?.split('?')[0] || 'HLS_Stream.m3u8',
          sourceLabel: 'Сеть • HLS Stream'
        });
        return;
      }

      if (contentType.startsWith('video/') || contentType.includes('octet-stream')) {
        const corsHeader = probeRes.headers.get('access-control-allow-origin');
        await probeRes.body?.cancel().catch(() => {});
        const finalUrl = corsHeader
          ? normalizedUrl
          : `/api/proxy-media?url=${encodeURIComponent(normalizedUrl)}`;
        res.json({
          streamUrl: finalUrl,
          streamType: 'mp4',
          qualities: { Auto: finalUrl },
          title: normalizedUrl.split('/').pop()?.split('?')[0] || 'Video_Stream.mp4',
          sourceLabel: 'Сеть • Direct Stream'
        });
        return;
      }

      if (contentType.includes('text/html')) {
        const htmlText = await probeRes.text();
        const pageTitle =
          htmlText.match(/<meta[^>]+property=["']og:title["'][^>]+content=["']([^"']+)["']/i)?.[1] ||
          htmlText.match(/<title>([^<]+)<\/title>/i)?.[1]?.trim() ||
          'Web Video Stream';
        const ogImage =
          htmlText.match(/<meta[^>]+property=["']og:image["'][^>]+content=["']([^"']+)["']/i)?.[1] ||
          '';

        // Check if page embeds a Kodik iframe
        const kodikIframe = htmlText.match(
          /(?:https?:)?\/\/(?:kodikplayer\.com|kodik\.info|kodik\.biz|aniqit\.com)\/(?:seria|video|season|episode)\/[^"'\s<>]+/i
        )?.[0];
        if (kodikIframe) {
          const resolved = await resolveKodikIframeUrl(kodikIframe);
          res.json({
            streamUrl: resolved.streamUrl,
            streamType: resolved.streamType,
            qualities: resolved.qualities,
            title: pageTitle,
            sourceLabel: 'Web • Kodik HLS',
            poster: ogImage || resolved.thumbnails?.[0] || '',
            thumbnails: resolved.thumbnails || [],
            skipTimings: resolved.skipTimings || []
          });
          return;
        }

        // Check if page contains a direct .m3u8 or .mp4 URL
        const m3u8Match = htmlText.match(/https?:\/\/[^"'\s<>]+\.m3u8(?:\?[^"'\s<>]*)?/i)?.[0];
        if (m3u8Match) {
          const safeM3u8 = (await assertSafePublicUrl(m3u8Match)).toString();
          res.json({
            streamUrl: safeM3u8,
            streamType: 'hls',
            qualities: { Auto: safeM3u8 },
            title: pageTitle,
            sourceLabel: 'Web • HLS Stream',
            poster: ogImage
          });
          return;
        }

        const mp4Match = htmlText.match(/https?:\/\/[^"'\s<>]+\.mp4(?:\?[^"'\s<>]*)?/i)?.[0];
        if (mp4Match) {
          const safeMp4 = (await assertSafePublicUrl(mp4Match)).toString();
          res.json({
            streamUrl: safeMp4,
            streamType: 'mp4',
            qualities: { Auto: safeMp4 },
            title: pageTitle,
            sourceLabel: 'Web • MP4 Stream',
            poster: ogImage
          });
          return;
        }
      } else {
        await probeRes.body?.cancel().catch(() => {});
      }

      res.json({
        streamUrl: normalizedUrl,
        streamType: 'mp4',
        qualities: { Auto: normalizedUrl },
        title: normalizedUrl.split('/').pop()?.split('?')[0] || 'Network_Stream',
        sourceLabel: 'Сеть • Direct Stream'
      });
    } catch (err: any) {
      const status = err instanceof UrlValidationError ? err.statusCode : 500;
      res.status(status).json({
        error: err?.message || 'Не удалось извлечь видеопоток по указанной ссылке'
      });
    }
  });

  // 3. CORS & Range Media Proxy for external streams or posters without Access-Control-Allow-Origin
  app.get('/api/proxy-media', async (req, res) => {
    try {
      const targetUrl = String(req.query.url || '').trim();
      const rawReferer = String(req.query.referer || '').trim();
      const validatedTarget = await assertSafePublicUrl(targetUrl);
      const safeReferer = rawReferer ? sanitizeRefererHeader(rawReferer) : null;

      const headers: Record<string, string> = {
        'User-Agent': BROWSER_UA
      };
      if (safeReferer) {
        headers['Referer'] = safeReferer;
      }
      if (req.headers.range) {
        headers['Range'] = String(req.headers.range);
      }

      const upstream = await safeExternalFetch(validatedTarget.toString(), {
        method: 'GET',
        headers,
        timeoutMs: 20000
      });

      res.status(upstream.status);
      res.setHeader('Access-Control-Allow-Origin', '*');
      const contentType = (upstream.headers.get('content-type') || '').toLowerCase();
      const isM3u8 =
        /\.m3u8(\?|$)/i.test(validatedTarget.pathname) ||
        contentType.includes('mpegurl') ||
        contentType.includes('x-mpegurl');

      if (isM3u8 && upstream.ok) {
        const rawText = await upstream.text();
        const refParam = safeReferer ? `&referer=${encodeURIComponent(safeReferer)}` : '';
        const baseForM3u8 = upstream.url || validatedTarget.toString();
        const rewritten = rawText
          .split(/\r?\n/)
          .map((line) => {
            const trimmed = line.trim();
            if (!trimmed) return line;
            if (trimmed.startsWith('#')) {
              return line.replace(/URI="([^"]+)"/gi, (_m, uriVal) => {
                try {
                  const absUri = new URL(uriVal, baseForM3u8).toString();
                  const checked = validateExternalUrlSyntax(absUri).toString();
                  return `URI="/api/proxy-media?url=${encodeURIComponent(checked)}${refParam}"`;
                } catch {
                  return _m;
                }
              });
            }
            try {
              const absSeg = new URL(trimmed, baseForM3u8).toString();
              const checked = validateExternalUrlSyntax(absSeg).toString();
              return `/api/proxy-media?url=${encodeURIComponent(checked)}${refParam}`;
            } catch {
              return line;
            }
          })
          .join('\n');

        res.setHeader('Content-Type', 'application/vnd.apple.mpegurl; charset=utf-8');
        res.send(rewritten);
        return;
      }

      const safeForwardHeaders = sanitizeProxyResponseHeaders(upstream.headers);
      for (const [h, val] of Object.entries(safeForwardHeaders)) {
        res.setHeader(h, val);
      }

      if (!upstream.body) {
        res.end();
        return;
      }

      let clientAborted = false;
      const reader = upstream.body.getReader();
      req.on('close', () => {
        clientAborted = true;
        reader.cancel().catch(() => {});
      });

      while (!clientAborted && !res.writableEnded) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!clientAborted && !res.writableEnded && value) {
          res.write(Buffer.from(value));
        }
      }
      if (!res.writableEnded) {
        res.end();
      }
    } catch (err: any) {
      if (!res.headersSent) {
        const status = err instanceof UrlValidationError ? err.statusCode : 502;
        res.status(status).send(err instanceof UrlValidationError ? err.message : 'Upstream media proxy error');
      } else if (!res.writableEnded) {
        res.end();
      }
    }
  });

  const httpServer = http.createServer(app);

  if (process.env.NODE_ENV !== 'production') {
    const disableHmr = process.env.DISABLE_HMR === 'true';
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: disableHmr ? false : true,
        ws: disableHmr ? false : { server: httpServer },
        watch: disableHmr ? null : {}
      },
      appType: 'spa'
    });
    if (disableHmr) {
      app.get('/@vite/client', async (_req, res, next) => {
        try {
          const transformed = await vite.transformRequest('/@vite/client');
          if (transformed?.code) {
            const patched = transformed.code.replace(
              /await wsTransport\.connect\(handlers\);/g,
              'return;'
            );
            res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
            res.send(patched);
            return;
          }
        } catch {
          // Fall through to default Vite middleware
        }
        next();
      });
    }
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`REX Player Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
