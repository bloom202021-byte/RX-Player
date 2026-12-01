import test from 'node:test';
import assert from 'node:assert/strict';
import {
  isBlockedIpAddress,
  sanitizeRefererHeader,
  UrlValidationError,
  validateExternalUrlSyntax
} from '../serverUrlGuard';
import {
  DEFAULT_APP_SETTINGS,
  loadPersistedSettings,
  loadUserPresets,
  resetPersistedSettings,
  sanitizeDebandStrength,
  sanitizeLutStrength
} from '../src/persistence';
import {
  AdrenoPerformanceGovernor,
  computeGpuVramEstimateMb,
  computeSmoothedRenderFps,
  resolveCanonicalTargetFps,
  resolveGovernorEffectiveTargetFps,
  resolveProcessingDimensions,
  shouldUseOnnxSynthTexture
} from '../src/ai/webCodecsPipeline';
import { buildEmbeddedRifeOnnxModel, parseOnnxModelProto } from '../src/ai/rifeOnnxEngine';

test('serverUrlGuard blocks loopback, private, link-local, metadata, and IPv4-mapped IPv6 addresses', () => {
  const blocked = [
    '127.0.0.1',
    '127.0.1.1',
    '0.0.0.0',
    '10.0.0.1',
    '172.16.0.1',
    '172.31.255.254',
    '192.168.1.10',
    '169.254.169.254',
    '100.64.0.5',
    '::1',
    '::',
    'fe80::1',
    'fc00::1',
    'fd12:3456::1',
    '::ffff:127.0.0.1',
    '::ffff:7f00:1',
    '::ffff:169.254.169.254'
  ];
  for (const ip of blocked) {
    assert.equal(isBlockedIpAddress(ip), true, `Expected IP ${ip} to be blocked`);
  }

  const allowed = ['1.1.1.1', '8.8.8.8', '93.184.216.34', '2606:4700:4700::1111'];
  for (const ip of allowed) {
    assert.equal(isBlockedIpAddress(ip), false, `Expected public IP ${ip} to be allowed`);
  }
});

test('validateExternalUrlSyntax rejects unsafe protocols, internal hosts, credentials, and loopback tricks', () => {
  const badUrls = [
    '',
    'file:///etc/passwd',
    'javascript:alert(1)',
    'ftp://example.com/video.mp4',
    'http://localhost:3000/api/health',
    'http://api.internal/secret',
    'http://metadata.google.internal/computeMetadata/v1/',
    'http://user:pass@example.com/video.mp4',
    'http://0177.0.0.1/',
    'http://[::ffff:127.0.0.1]:3000/'
  ];
  for (const u of badUrls) {
    assert.throws(
      () => validateExternalUrlSyntax(u),
      (err: unknown) => err instanceof UrlValidationError,
      `Expected URL ${u} to throw UrlValidationError`
    );
  }

  const parsedHttps = validateExternalUrlSyntax('https://cdn.example.com/video.mp4');
  assert.equal(parsedHttps.hostname, 'cdn.example.com');

  const protoRel = validateExternalUrlSyntax('//cdn.example.com/embed/1', {
    allowProtocolRelative: true
  });
  assert.equal(protoRel.protocol, 'https:');
  assert.equal(protoRel.hostname, 'cdn.example.com');
});

test('sanitizeRefererHeader blocks CRLF injection and private hosts', () => {
  assert.equal(sanitizeRefererHeader(''), null);
  assert.equal(sanitizeRefererHeader('https://video.sibnet.ru/'), 'https://video.sibnet.ru/');
  assert.throws(() => sanitizeRefererHeader('https://example.com/\r\nX-Evil: 1'), UrlValidationError);
  assert.throws(() => sanitizeRefererHeader('http://127.0.0.1:3000/'), UrlValidationError);
});

test('persistence defaults and legacy deband/lut percentage migration work cleanly', () => {
  assert.equal(DEFAULT_APP_SETTINGS.debandStrength, 65);
  assert.equal(DEFAULT_APP_SETTINGS.lutStrength, 85);

  assert.equal(sanitizeDebandStrength(0.65), 65);
  assert.equal(sanitizeDebandStrength(65), 65);
  assert.equal(sanitizeDebandStrength(4), 10);
  assert.equal(sanitizeDebandStrength(0.05), 10);
  assert.equal(sanitizeDebandStrength(140), 100);
  assert.equal(sanitizeDebandStrength('bad'), 65);

  assert.equal(sanitizeLutStrength(0.85), 85);
  assert.equal(sanitizeLutStrength(85), 85);
  assert.equal(sanitizeLutStrength(0), 0);
  assert.equal(sanitizeLutStrength(130), 100);
  assert.equal(sanitizeLutStrength(undefined), 85);

  const store = new Map<string, string>();
  const mockLocalStorage = {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => {
      store.set(k, String(v));
    },
    removeItem: (k: string) => {
      store.delete(k);
    }
  };
  Object.defineProperty(globalThis, 'localStorage', {
    value: mockLocalStorage,
    configurable: true
  });

  store.set(
    'rex_player_settings_v2',
    JSON.stringify({
      debandStrength: 0.65,
      lutStrength: 0.85,
      darkTheme: false,
      amoledThemeMigrated: true,
      rifeV4Migrated: true
    })
  );
  const loaded = loadPersistedSettings();
  assert.equal(loaded.debandStrength, 65);
  assert.equal(loaded.lutStrength, 85);
  assert.equal(loaded.darkTheme, false);

  store.set(
    'rex_user_presets_v2',
    JSON.stringify([
      {
        id: 'p1',
        name: 'Legacy Preset',
        createdAt: 1000,
        settings: {
          ...DEFAULT_APP_SETTINGS,
          debandStrength: 0.4,
          lutStrength: 0.9
        }
      }
    ])
  );
  const presets = loadUserPresets();
  assert.equal(presets.length, 1);
  assert.equal(presets[0].settings.debandStrength, 40);
  assert.equal(presets[0].settings.lutStrength, 90);

  const resetCfg = resetPersistedSettings();
  assert.equal(resetCfg.debandStrength, 65);
  assert.equal(resetCfg.lutStrength, 85);
  assert.equal(store.has('rex_player_settings_v2'), false);
});

test('webCodecsPipeline resolves canonical FPS, dimensions, and Adreno governor hysteresis', () => {
  const fpsPlan = resolveCanonicalTargetFps(23.976, 'auto', 120, 'quality', true, 0);
  assert.equal(fpsPlan.canonicalSourceFps, 24);
  assert.equal(fpsPlan.multiplier, 4);
  assert.equal(fpsPlan.targetFps, 96);

  const degradedPlan = resolveCanonicalTargetFps(59.94, 4, 144, 'quality', true, 3);
  assert.equal(degradedPlan.canonicalSourceFps, 60);
  assert.equal(degradedPlan.multiplier, 1);
  assert.equal(degradedPlan.targetFps, 60);

  const dims = resolveProcessingDimensions(1920, 1080, 'auto', 'quality', true, 1, false);
  assert.equal(dims.procHeight, 720);
  assert.equal(dims.procWidth % 8, 0);
  assert.equal(dims.flowCols % 8, 0);
  assert.equal(dims.flowRows % 8, 0);

  const gov = new AdrenoPerformanceGovernor();
  let last = gov.updateMetrics(2.0, 5.0, 60, 0, true);
  assert.equal(last.degradationLevel, 0);

  for (let i = 0; i < 40; i++) {
    last = gov.updateMetrics(28.0, 32.0, 60, 0, true);
  }
  assert.ok(last.degradationLevel >= 1);

  gov.reset();
  const afterReset = gov.updateMetrics(2.0, 5.0, 60, 0, true);
  assert.equal(afterReset.degradationLevel, 0);
});

test('embedded RIFE ONNX protobuf model builds and parses cleanly', () => {
  const bytes = buildEmbeddedRifeOnnxModel();
  const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const inspection = parseOnnxModelProto(buf);
  assert.equal(inspection.validBinary, true);
  assert.equal(inspection.isHtmlResponse, false);
  assert.ok(inspection.totalNodes > 0);
  assert.ok(inspection.inputs.length >= 1);
  assert.ok(inspection.outputs.length >= 1);
});

test('render FPS smoothing, governor throttling, ONNX render gate, and VRAM accounting behave accurately', () => {
  const fps1 = computeSmoothedRenderFps(0, 16.6667);
  assert.equal(fps1, 60);
  const fps2 = computeSmoothedRenderFps(60, 33.3333);
  assert.ok(fps2 < 60 && fps2 >= 50);
  assert.equal(computeSmoothedRenderFps(58, 900), 58);

  assert.deepEqual(resolveGovernorEffectiveTargetFps(120, 24, 0, true), {
    effectiveFps: 120,
    bypassInterpolation: false
  });
  assert.deepEqual(resolveGovernorEffectiveTargetFps(120, 24, 2, true), {
    effectiveFps: 48,
    bypassInterpolation: false
  });
  assert.deepEqual(resolveGovernorEffectiveTargetFps(120, 24, 3, true), {
    effectiveFps: 24,
    bypassInterpolation: true
  });
  assert.deepEqual(resolveGovernorEffectiveTargetFps(120, 24, 3, false), {
    effectiveFps: 120,
    bypassInterpolation: false
  });

  assert.equal(
    shouldUseOnnxSynthTexture({
      rifeEngineMode: 'onnx_runtime_rife',
      gpuBackendMode: 'auto',
      shaderMode: 3,
      alpha: 0.5,
      onnxReady: true,
      onnxPairKey: 'demo:12:0.50',
      activePairKey: 'demo:12:0.50'
    }),
    true
  );
  // Endpoints and mismatched pair keys must never render stale ONNX frames
  assert.equal(
    shouldUseOnnxSynthTexture({
      rifeEngineMode: 'onnx_runtime_rife',
      gpuBackendMode: 'auto',
      shaderMode: 3,
      alpha: 0.0,
      onnxReady: true,
      onnxPairKey: 'demo:12:0.50',
      activePairKey: 'demo:12:0.50'
    }),
    false
  );
  assert.equal(
    shouldUseOnnxSynthTexture({
      rifeEngineMode: 'onnx_runtime_rife',
      gpuBackendMode: 'auto',
      shaderMode: 3,
      alpha: 0.5,
      onnxReady: true,
      onnxPairKey: 'demo:11:0.50',
      activePairKey: 'demo:12:0.50'
    }),
    false
  );

  const vramBase = computeGpuVramEstimateMb({
    keyframeW: 960,
    keyframeH: 540,
    flowCols: 256,
    flowRows: 144,
    stageAW: 960,
    stageAH: 540,
    needStageAPostPass: false,
    isFp16: true,
    hasOnnxUploadTex: false
  });
  assert.ok(vramBase > 4 && vramBase < 12);
});

