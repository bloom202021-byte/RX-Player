import test from 'node:test';
import assert from 'node:assert/strict';
import {
  isBlockedIpAddress,
  sanitizeProxyResponseHeaders,
  sanitizeRefererHeader,
  UrlValidationError,
  validateExternalUrlSyntax
} from '../serverUrlGuard';
import {
  DEFAULT_APP_SETTINGS,
  findActiveDualSubtitles,
  loadPersistedSettings,
  loadUserPresets,
  resetPersistedSettings,
  sanitizeDebandStrength,
  sanitizeLutStrength
} from '../src/persistence';
import {
  AdrenoPerformanceGovernor,
  computeDemoKeyframeIndex,
  computeGpuVramEstimateMb,
  computeSmoothedRenderFps,
  isSoftwareWebGLRenderer,
  resolveCanonicalTargetFps,
  resolveGovernorEffectiveTargetFps,
  resolveOnnxInferenceDims,
  resolveProcessingDimensions,
  shouldUseOnnxSynthTexture
} from '../src/ai/videoProcessingPipeline';
import {
  computeSha256Hex,
  RifeOnnxEngine,
  isValidWasmBinary,
  parseOnnxModelProto,
  resolveOnnxInputLayouts
} from '../src/ai/rifeOnnxEngine';
import { buildEmbeddedRifeOnnxModel } from './fixtures/embeddedRifeModel';

test('RIFE reuses only the active input buffers across model and size changes', () => {
  const engine: RifeOnnxEngine = Object.assign(Object.create(RifeOnnxEngine.prototype), {
    prepCanvas0: {}, prepCanvas1: {}, outCanvas: {}, outCtx: null
  });
  for (const [layout, channels] of [
    ['unified_6ch_t', [0, 6, 0, 0]], ['unified_7ch', [7, 0, 0, 0]],
    ['split_img0_img1_t', [0, 0, 3, 3]], ['unified_6ch', [0, 6, 0, 0]],
    ['split_img0_img1', [0, 0, 3, 3]]
  ] as const) {
    for (const w of [64, 128, 64]) {
      const buffers = () => [engine['unified7Buf'], engine['unified6Buf'], engine['split0Buf'], engine['split1Buf']];
      engine['ensureBuffers'](w, 40, layout);
      const before = buffers();
      assert.deepEqual(before.map(b => b?.length ?? 0), channels.map(c => c * w * 40));
      engine['ensureBuffers'](w, 40, layout);
      buffers().forEach((b, i) => assert.equal(b, before[i]));
    }
  }
});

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

test('video processing pipeline resolves canonical FPS, dimensions, and Adreno governor hysteresis', () => {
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

test('RIFE governor reduces load after sustained ONNX pressure sooner than optical-flow mode', () => {
  const rifeGovernor = new AdrenoPerformanceGovernor();
  let rifeState = rifeGovernor.updateMetrics(28, 32, 60, 0, true, true);
  for (let i = 0; i < 10; i++) {
    rifeState = rifeGovernor.updateMetrics(28, 32, 60, 0, true, true);
  }
  assert.ok(rifeState.degradationLevel >= 1);

  const flowGovernor = new AdrenoPerformanceGovernor();
  let flowState = flowGovernor.updateMetrics(28, 32, 60, 0, true, false);
  for (let i = 0; i < 10; i++) {
    flowState = flowGovernor.updateMetrics(28, 32, 60, 0, true, false);
  }
  assert.equal(flowState.degradationLevel, 0);
});

test('test-only synthetic ONNX fixture parses as a multi-scale graph', () => {
  const bytes = buildEmbeddedRifeOnnxModel();
  const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const inspection = parseOnnxModelProto(buf);
  assert.equal(inspection.validBinary, true);
  assert.equal(inspection.isHtmlResponse, false);
  assert.equal(inspection.modelVersion, '4.15-MultiScale-v2');
  assert.equal(inspection.graphName, 'rife_v4_15_ifnet_multiscale_graph');
  assert.equal(inspection.operatorCounts.Conv, 5);
  assert.equal(inspection.operatorCounts.Relu, 4);
  assert.equal(inspection.operatorCounts.Add, 1);
  assert.equal(inspection.operatorCounts.Clip, 1);
  assert.equal(inspection.totalNodes, 11);
  assert.ok(inspection.totalParameters > 45000);
  assert.equal(inspection.inputs.length, 1);
  assert.deepEqual(inspection.inputs[0].shape, [1, 7, 'H', 'W']);
  assert.equal(inspection.outputs.length, 1);
  assert.deepEqual(inspection.outputs[0].shape, [1, 3, 'H', 'W']);
});

test('ONNX input detection supports real RIFE models with scalar timestep input', () => {
  assert.deepEqual(
    resolveOnnxInputLayouts(
      ['input', 'timestep'],
      [
        { name: 'input', elemType: 'float32', shape: ['N', 'C', 'H', 'W'] },
        { name: 'timestep', elemType: 'float32', shape: [] }
      ]
    ),
    ['unified_6ch_t']
  );
  assert.deepEqual(
    resolveOnnxInputLayouts(
      ['input', 'timestep'],
      [
        { name: 'input', elemType: 'float32', shape: ['N', 'C', 'H', 'W'] },
        { name: 'timestep', elemType: 'float32', shape: [1] }
      ]
    ),
    ['unified_6ch_t']
  );
  assert.deepEqual(
    resolveOnnxInputLayouts(
      ['input'],
      [{ name: 'input', elemType: 'float32', shape: ['N', 'C', 'H', 'W'] }]
    ),
    ['unified_7ch', 'unified_6ch']
  );
});

test('SHA-256 fallback produces stable checksum prefixes', async () => {
  const bytes = new TextEncoder().encode('abc');
  const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const cryptoDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
  Object.defineProperty(globalThis, 'crypto', { value: undefined, configurable: true });
  try {
    assert.equal(await computeSha256Hex(buffer), 'ba7816bf8f01cfea');
  } finally {
    if (cryptoDescriptor) {
      Object.defineProperty(globalThis, 'crypto', cryptoDescriptor);
    } else {
      delete (globalThis as { crypto?: Crypto }).crypto;
    }
  }
});

test('resolveOnnxInferenceDims computes aligned high-res and eco-thermal ONNX dimensions', () => {
  const normal720 = resolveOnnxInferenceDims(1280, 720, false);
  assert.equal(normal720.inferW, 384);
  assert.equal(normal720.inferH, 216);
  assert.equal(normal720.inferW % 8, 0);
  assert.equal(normal720.inferH % 8, 0);

  const normal540 = resolveOnnxInferenceDims(960, 540, false);
  assert.equal(normal540.inferW, 320);
  assert.equal(normal540.inferH, 176);

  const eco1080 = resolveOnnxInferenceDims(1920, 1080, true);
  assert.equal(eco1080.inferW, 256);
  assert.equal(eco1080.inferH, 144);
  assert.equal(eco1080.inferW % 8, 0);
  assert.equal(eco1080.inferH % 8, 0);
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
      shaderMode: 3,
      alpha: 0.5,
      onnxReady: true,
      onnxPairKey: 'demo:11:0.50',
      activePairKey: 'demo:12:0.50'
    }),
    false
  );
  // Optical-flow modes must not pay the cost of ONNX synthesis.
  assert.equal(
    shouldUseOnnxSynthTexture({
      shaderMode: 2,
      alpha: 0.5,
      onnxReady: true,
      onnxPairKey: 'demo:12:0.50',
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

test('sanitizeProxyResponseHeaders strips content-length when upstream response is compressed', () => {
  const compressedHeaders = new Headers({
    'content-type': 'video/mp4',
    'content-length': '1234',
    'content-encoding': 'gzip',
    'accept-ranges': 'bytes',
    'cache-control': 'public, max-age=60'
  });
  const sanitizedCompressed = sanitizeProxyResponseHeaders(compressedHeaders);
  assert.equal(sanitizedCompressed['content-length'], undefined);
  assert.equal(sanitizedCompressed['content-type'], 'video/mp4');
  assert.equal(sanitizedCompressed['accept-ranges'], 'bytes');

  const rawHeaders = new Headers({
    'content-type': 'video/mp4',
    'content-length': '987654',
    'content-range': 'bytes 0-99/987654'
  });
  const sanitizedRaw = sanitizeProxyResponseHeaders(rawHeaders);
  assert.equal(sanitizedRaw['content-length'], '987654');
  assert.equal(sanitizedRaw['content-range'], 'bytes 0-99/987654');
});

test('findActiveDualSubtitles separates bottom, ASS top (\\an8), and secondary top cues', () => {
  const primary = [
    { start: 1.0, end: 4.0, text: 'Нижняя реплика' },
    { start: 1.5, end: 3.5, text: 'Верхняя табличка', align: 8 }
  ];
  const secondary = [{ start: 2.0, end: 5.0, text: 'English line' }];

  const bothActive = findActiveDualSubtitles(primary, secondary, 2.5, true, true);
  assert.equal(bothActive.bottomText, 'Нижняя реплика');
  assert.equal(bothActive.topText, 'Верхняя табличка\nEnglish line');

  const primaryDisabled = findActiveDualSubtitles(primary, secondary, 2.5, false, true);
  assert.equal(primaryDisabled.bottomText, '');
  assert.equal(primaryDisabled.topText, 'English line');

  const outOfRange = findActiveDualSubtitles(primary, secondary, 0.5, true, true);
  assert.deepEqual(outOfRange, { bottomText: '', topText: '' });
});

test('computeDemoKeyframeIndex and isSoftwareWebGLRenderer behave deterministically', () => {
  assert.equal(computeDemoKeyframeIndex(0, 24), 0);
  assert.equal(computeDemoKeyframeIndex(0.5, 24), 12);
  assert.equal(computeDemoKeyframeIndex(1.0, 24), 24);
  assert.equal(computeDemoKeyframeIndex(-3, 24), 0);
  assert.equal(computeDemoKeyframeIndex(Number.NaN, 24), 0);

  assert.equal(
    isSoftwareWebGLRenderer('ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)'),
    true
  );
  assert.equal(isSoftwareWebGLRenderer('llvmpipe (LLVM 15.0.7, 256 bits)'), true);
  assert.equal(isSoftwareWebGLRenderer('Adreno (TM) 740'), false);
});

test('isValidWasmBinary validates WebAssembly magic header and rejects HTML or truncated payloads', () => {
  const validWasm = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x00]);
  assert.equal(isValidWasmBinary(validWasm), true);
  assert.equal(isValidWasmBinary(validWasm.buffer), true);

  const htmlFallback = new TextEncoder().encode('<!doctype html><html></html>');
  assert.equal(isValidWasmBinary(htmlFallback), false);

  assert.equal(isValidWasmBinary(new Uint8Array([0x00, 0x61, 0x73, 0x6d])), false);
  assert.equal(isValidWasmBinary(null), false);
});


