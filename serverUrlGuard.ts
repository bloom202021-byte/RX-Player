import dns from 'node:dns/promises';
import net from 'node:net';

export class UrlValidationError extends Error {
  statusCode: number;
  constructor(message: string, statusCode = 400) {
    super(message);
    this.name = 'UrlValidationError';
    this.statusCode = statusCode;
  }
}

const BLOCKED_HOST_SUFFIXES = ['.localhost', '.local', '.internal'];
const BLOCKED_EXACT_HOSTS = new Set([
  'localhost',
  'ip6-localhost',
  'ip6-loopback',
  'metadata.google.internal'
]);

function ipv4PartsToInt(parts: number[]): number {
  return (
    ((parts[0] & 0xff) << 24) |
    ((parts[1] & 0xff) << 16) |
    ((parts[2] & 0xff) << 8) |
    (parts[3] & 0xff)
  ) >>> 0;
}

function isBlockedIpv4Parts(parts: number[]): boolean {
  if (parts.length !== 4 || parts.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) {
    return true;
  }
  const [a, b, c] = parts;
  if (a === 0) return true; // 0.0.0.0/8 unspecified
  if (a === 10) return true; // 10.0.0.0/8 private
  if (a === 100 && b >= 64 && b <= 127) return true; // 100.64.0.0/10 CGNAT
  if (a === 127) return true; // 127.0.0.0/8 loopback
  if (a === 169 && b === 254) return true; // 169.254.0.0/16 link-local & cloud metadata
  if (a === 172 && b >= 16 && b <= 31) return true; // 172.16.0.0/12 private
  if (a === 192 && b === 0 && c === 0) return true; // 192.0.0.0/24
  if (a === 192 && b === 168) return true; // 192.168.0.0/16 private
  if (a === 198 && (b === 18 || b === 19)) return true; // 198.18.0.0/15 benchmarking
  if (a >= 224) return true; // 224.0.0.0/4 multicast & 240.0.0.0/4 reserved
  void ipv4PartsToInt;
  return false;
}

function expandIpv6Groups(rawIp: string): number[] | null {
  const noZone = rawIp.split('%')[0].toLowerCase();
  // Handle trailing dotted IPv4 inside IPv6 (e.g., ::ffff:127.0.0.1)
  let work = noZone;
  const lastColon = work.lastIndexOf(':');
  if (lastColon !== -1 && work.slice(lastColon + 1).includes('.')) {
    const v4Str = work.slice(lastColon + 1);
    const v4Parts = v4Str.split('.').map((p) => Number(p));
    if (v4Parts.length !== 4 || v4Parts.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) {
      return null;
    }
    const hi = ((v4Parts[0] << 8) | v4Parts[1]).toString(16);
    const lo = ((v4Parts[2] << 8) | v4Parts[3]).toString(16);
    work = `${work.slice(0, lastColon)}:${hi}:${lo}`;
  }

  const doubleColonParts = work.split('::');
  if (doubleColonParts.length > 2) return null;

  const parseSide = (side: string): number[] | null => {
    if (!side) return [];
    const tokens = side.split(':');
    const out: number[] = [];
    for (const tok of tokens) {
      if (!/^[0-9a-f]{1,4}$/i.test(tok)) return null;
      out.push(parseInt(tok, 16));
    }
    return out;
  };

  const left = parseSide(doubleColonParts[0]);
  if (!left) return null;

  if (doubleColonParts.length === 1) {
    return left.length === 8 ? left : null;
  }

  const right = parseSide(doubleColonParts[1]);
  if (!right) return null;

  const missing = 8 - (left.length + right.length);
  if (missing < 1) return null;

  return [...left, ...new Array(missing).fill(0), ...right];
}

export function isBlockedIpAddress(rawIp: string): boolean {
  const stripped = rawIp.trim().replace(/^\[|\]$/g, '').split('%')[0];
  const ipVersion = net.isIP(stripped);
  if (ipVersion === 4) {
    const parts = stripped.split('.').map((p) => Number(p));
    return isBlockedIpv4Parts(parts);
  }
  if (ipVersion === 6) {
    const groups = expandIpv6Groups(stripped);
    if (!groups) return true;
    const isAllZero = groups.every((g) => g === 0);
    if (isAllZero) return true; // :: unspecified

    const isLoopback = groups.slice(0, 7).every((g) => g === 0) && groups[7] === 1;
    if (isLoopback) return true; // ::1 loopback

    // IPv4-mapped IPv6 ::ffff:a.b.c.d or ::ffff:xxxx:yyyy
    const isV4Mapped =
      groups.slice(0, 5).every((g) => g === 0) && groups[5] === 0xffff;
    if (isV4Mapped) {
      const v4 = [
        (groups[6] >> 8) & 0xff,
        groups[6] & 0xff,
        (groups[7] >> 8) & 0xff,
        groups[7] & 0xff
      ];
      return isBlockedIpv4Parts(v4);
    }

    // IPv4-compatible IPv6 ::a.b.c.d
    const isV4Compat = groups.slice(0, 6).every((g) => g === 0);
    if (isV4Compat) {
      const v4 = [
        (groups[6] >> 8) & 0xff,
        groups[6] & 0xff,
        (groups[7] >> 8) & 0xff,
        groups[7] & 0xff
      ];
      return isBlockedIpv4Parts(v4);
    }

    // fc00::/7 Unique Local Addresses
    if ((groups[0] & 0xfe00) === 0xfc00) return true;
    // fe80::/10 Link-Local
    if ((groups[0] & 0xffc0) === 0xfe80) return true;
    // ff00::/8 Multicast
    if ((groups[0] & 0xff00) === 0xff00) return true;

    return false;
  }
  return true;
}

export function validateExternalUrlSyntax(
  rawUrl: string,
  options?: { allowProtocolRelative?: boolean }
): URL {
  let candidate = String(rawUrl || '').trim();
  if (!candidate) {
    throw new UrlValidationError('URL не указан', 400);
  }
  if (options?.allowProtocolRelative && candidate.startsWith('//')) {
    candidate = `https:${candidate}`;
  }
  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    throw new UrlValidationError('Некорректный формат URL', 400);
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new UrlValidationError('Разрешены только протоколы HTTP и HTTPS', 400);
  }
  if (parsed.username || parsed.password) {
    throw new UrlValidationError('Учётные данные в URL не допускаются', 400);
  }

  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, '');
  if (!host) {
    throw new UrlValidationError('Имя хоста отсутствует', 400);
  }
  if (
    BLOCKED_EXACT_HOSTS.has(host) ||
    BLOCKED_HOST_SUFFIXES.some((suffix) => host.endsWith(suffix))
  ) {
    throw new UrlValidationError('Доступ к локальным и внутренним адресам запрещён', 403);
  }
  if (net.isIP(host) !== 0 && isBlockedIpAddress(host)) {
    throw new UrlValidationError('Доступ к частным и локальным IP-адресам запрещён', 403);
  }

  return parsed;
}

export async function assertSafePublicUrl(
  rawUrl: string,
  options?: { allowProtocolRelative?: boolean }
): Promise<URL> {
  const parsed = validateExternalUrlSyntax(rawUrl, options);
  const host = parsed.hostname.replace(/^\[|\]$/g, '');

  if (net.isIP(host) !== 0) {
    if (isBlockedIpAddress(host)) {
      throw new UrlValidationError('Доступ к частным и локальным IP-адресам запрещён', 403);
    }
    return parsed;
  }

  let records: Array<{ address: string; family: number }>;
  try {
    records = await dns.lookup(host, { all: true });
  } catch {
    throw new UrlValidationError(`Не удалось разрешить DNS для хоста: ${host}`, 502);
  }

  if (!records || records.length === 0) {
    throw new UrlValidationError(`DNS не вернул адресов для хоста: ${host}`, 502);
  }

  for (const rec of records) {
    if (isBlockedIpAddress(rec.address)) {
      throw new UrlValidationError('Целевой домен ведёт на локальный или приватный IP-адрес', 403);
    }
  }

  return parsed;
}

export function sanitizeRefererHeader(rawReferer: string): string | null {
  const trimmed = String(rawReferer || '').trim();
  if (!trimmed) return null;
  if (/[\r\n]/.test(trimmed)) {
    throw new UrlValidationError('Некорректный заголовок Referer', 400);
  }
  const parsed = validateExternalUrlSyntax(trimmed);
  return parsed.toString();
}

export interface SafeFetchOptions extends RequestInit {
  timeoutMs?: number;
  maxRedirects?: number;
  allowProtocolRelative?: boolean;
}

export async function safeExternalFetch(
  rawUrl: string,
  options: SafeFetchOptions = {}
): Promise<Response> {
  const {
    timeoutMs = 15000,
    maxRedirects = 5,
    allowProtocolRelative = false,
    headers: rawHeaders,
    method: rawMethod = 'GET',
    body: rawBody,
    ...restInit
  } = options;

  let currentUrl = (await assertSafePublicUrl(rawUrl, { allowProtocolRelative })).toString();
  let method = rawMethod;
  let body = rawBody;
  const headers = new Headers(rawHeaders);

  for (let hop = 0; hop <= maxRedirects; hop++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    if (options.signal) {
      if (options.signal.aborted) {
        clearTimeout(timer);
        controller.abort();
      } else {
        options.signal.addEventListener('abort', () => controller.abort(), { once: true });
      }
    }

    let response: Response;
    try {
      response = await fetch(currentUrl, {
        ...restInit,
        method,
        headers,
        body,
        redirect: 'manual',
        signal: controller.signal
      });
    } finally {
      clearTimeout(timer);
    }

    const isRedirect =
      response.status === 301 ||
      response.status === 302 ||
      response.status === 303 ||
      response.status === 307 ||
      response.status === 308;

    if (!isRedirect) {
      return response;
    }

    const location = response.headers.get('location');
    if (response.body) {
      await response.body.cancel().catch(() => {});
    }
    if (!location) {
      return response;
    }
    if (hop >= maxRedirects) {
      throw new UrlValidationError('Превышено максимальное число HTTP-перенаправлений', 502);
    }

    const nextResolved = new URL(location, currentUrl);
    await assertSafePublicUrl(nextResolved.toString());

    if (nextResolved.origin !== new URL(currentUrl).origin) {
      headers.delete('authorization');
      headers.delete('cookie');
    }

    if (
      response.status === 303 ||
      ((response.status === 301 || response.status === 302) && method !== 'GET' && method !== 'HEAD')
    ) {
      method = 'GET';
      body = undefined;
    }

    currentUrl = nextResolved.toString();
  }

  throw new UrlValidationError('Превышено максимальное число HTTP-перенаправлений', 502);
}

export function sanitizeProxyResponseHeaders(
  upstreamHeaders: Pick<Headers, 'get' | 'has'>
): Record<string, string> {
  const result: Record<string, string> = {};
  const isCompressed = Boolean(upstreamHeaders.get('content-encoding') || upstreamHeaders.has('content-encoding'));
  const forwardHeaders = isCompressed
    ? ['content-type', 'content-range', 'accept-ranges', 'cache-control']
    : ['content-type', 'content-length', 'content-range', 'accept-ranges', 'cache-control'];
  for (const h of forwardHeaders) {
    const val = upstreamHeaders.get(h);
    if (val) result[h] = val;
  }
  return result;
}
