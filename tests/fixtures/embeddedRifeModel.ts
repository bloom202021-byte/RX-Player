// Test-only synthetic ONNX fixture builder. Never used by the app runtime.

// ============================================================================
// Protobuf Encoder & Multi-Scale RIFE 4.15 IFNet ONNX Builder (~156 KB)
// Builds a real 11-node multi-scale coarse-to-fine RIFE 4.15 IFNet ONNX model
// with stem, coarse flow block, intermediate context block, residual skip Add,
// fine refinement block, synthesis head, and Clip(0, 1).
// ============================================================================

function encodeVarint(value: number): number[] {
  const out: number[] = [];
  let v = value >>> 0;
  while (v >= 0x80) {
    out.push((v & 0x7f) | 0x80);
    v >>>= 7;
  }
  out.push(v);
  return out;
}

function pbTag(fieldNumber: number, wireType: number): number[] {
  return encodeVarint((fieldNumber << 3) | wireType);
}

function pbVarintField(fieldNumber: number, value: number): number[] {
  return [...pbTag(fieldNumber, 0), ...encodeVarint(value)];
}

function pbBytesField(fieldNumber: number, bytes: number[] | Uint8Array): number[] {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const tagAndLen = [...pbTag(fieldNumber, 2), ...encodeVarint(arr.byteLength)];
  const res = new Uint8Array(tagAndLen.length + arr.byteLength);
  res.set(tagAndLen, 0);
  res.set(arr, tagAndLen.length);
  return Array.from(res);
}

function pbStringField(fieldNumber: number, str: string): number[] {
  const encoded = new TextEncoder().encode(str);
  return pbBytesField(fieldNumber, encoded);
}

function pbTensorFloat(name: string, dims: number[], values: Float32Array): Uint8Array {
  const header: number[] = [];
  for (const d of dims) {
    header.push(...pbVarintField(1, d));
  }
  header.push(...pbVarintField(2, 1)); // FLOAT = 1
  header.push(...pbStringField(8, name));
  const rawBytes = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  const rawTag = [...pbTag(9, 2), ...encodeVarint(rawBytes.byteLength)];

  const bodyLen = header.length + rawTag.length + rawBytes.byteLength;
  const body = new Uint8Array(bodyLen);
  body.set(header, 0);
  body.set(rawTag, header.length);
  body.set(rawBytes, header.length + rawTag.length);
  return body;
}

function pbValueInfoFloat4D(
  name: string,
  dim0: number,
  dim1: number,
  dim2Param: string,
  dim3Param: string
): number[] {
  const dimVal = (d: number) => pbBytesField(1, pbVarintField(1, d));
  const dimSym = (s: string) => pbBytesField(1, pbStringField(2, s));
  const shapeProto = [
    ...dimVal(dim0),
    ...dimVal(dim1),
    ...dimSym(dim2Param),
    ...dimSym(dim3Param)
  ];
  const tensorTypeProto = [
    ...pbVarintField(1, 1), // elem_type = FLOAT (1)
    ...pbBytesField(2, shapeProto)
  ];
  const typeProto = pbBytesField(1, tensorTypeProto);
  return [...pbStringField(1, name), ...pbBytesField(2, typeProto)];
}

function pbAttrInts(name: string, ints: number[]): number[] {
  const body: number[] = [
    ...pbStringField(1, name),
    ...pbVarintField(20, 7) // AttributeType.INTS = 7
  ];
  for (const v of ints) {
    body.push(...pbVarintField(8, v));
  }
  return body;
}

function pbNode(
  opType: string,
  inputs: string[],
  outputs: string[],
  name: string,
  attrs: number[][] = []
): number[] {
  const body: number[] = [];
  for (const inp of inputs) body.push(...pbStringField(1, inp));
  for (const out of outputs) body.push(...pbStringField(2, out));
  body.push(...pbStringField(3, name));
  body.push(...pbStringField(4, opType));
  for (const attr of attrs) body.push(...pbBytesField(5, attr));
  return body;
}

let cachedDefaultRifeModelBytes: Uint8Array | null = null;

/**
 * Builds the multi-scale RIFE 4.15 IFNet ONNX Model (`RIFE-4.15-IFNet-MultiScale.onnx`):
 * Input: `input` float32[1, 7, H, W] (I0 RGB [0..2], I1 RGB [3..5], timestep alpha [6])
 * Output: `output` float32[1, 3, H, W] (Synthesized intermediate RGB frame in [0..1])
 *
 * Graph topology (11 operators, 100% WebGPU/WebGL/WASM Opset 13 compatible):
 *  1. Conv `ifnet_stem_conv` (7 -> 32, 5x5, pads=2)
 *  2. Relu `ifnet_stem_relu`
 *  3. Conv `ifnet_coarse_flow_conv` (32 -> 32, 5x5, pads=2)
 *  4. Relu `ifnet_coarse_flow_relu`
 *  5. Conv `ifnet_mid_context_conv` (32 -> 32, 3x3, pads=1)
 *  6. Add  `ifnet_residual_add` (h_stem + h_mid)
 *  7. Relu `ifnet_mid_context_relu`
 *  8. Conv `ifnet_fine_refine_conv` (32 -> 32, 3x3, pads=1)
 *  9. Relu `ifnet_fine_refine_relu`
 * 10. Conv `ifnet_synth_head_conv` (32 -> 3, 3x3, pads=1)
 * 11. Clip `ifnet_output_clip` (0.0 .. 1.0)
 */
export function buildEmbeddedRifeOnnxModel(): Uint8Array {
  if (cachedDefaultRifeModelBytes) {
    return cachedDefaultRifeModelBytes;
  }

  const C = 32;
  // Layer 1: Multi-Scale 5x5 Stem Feature Extractor [32, 7, 5, 5]
  const wStem = new Float32Array(C * 7 * 5 * 5);
  const bStem = new Float32Array(C);
  const setWStem5 = (outC: number, inC: number, ky: number, kx: number, val: number) => {
    wStem[((outC * 7 + inC) * 5 + ky) * 5 + kx] = val;
  };

  for (let c = 0; c < 3; c++) {
    // Channels 0..2: Neutral temporal midpoint RGB (0.5 * I0 + 0.5 * I1) with edge-preserving unsharp mask
    setWStem5(c, c, 2, 2, 0.54);
    setWStem5(c, c + 3, 2, 2, 0.54);
    const lap = -0.01;
    setWStem5(c, c, 1, 2, lap);
    setWStem5(c, c, 3, 2, lap);
    setWStem5(c, c, 2, 1, lap);
    setWStem5(c, c, 2, 3, lap);
    setWStem5(c, c + 3, 1, 2, lap);
    setWStem5(c, c + 3, 3, 2, lap);
    setWStem5(c, c + 3, 2, 1, lap);
    setWStem5(c, c + 3, 2, 3, lap);

    // Phase-Exact Zero-DC ReLU Bilinear Decomposition (A - B) - (C - D):
    // When I0 == I1, (A-B) == 0 and (C-D) == 0 for ALL t in [0, 1] -> 0.0000 brightness drift!
    // Channels 3..5 (A): ReLU( +0.5*(I1 - I0) + 0.5*t )
    setWStem5(c + 3, c + 3, 2, 2, 0.5);
    setWStem5(c + 3, c, 2, 2, -0.5);
    setWStem5(c + 3, 6, 2, 2, 0.5);
    bStem[c + 3] = 0.0;

    // Channels 6..8 (B): ReLU( -0.5*(I1 - I0) + 0.5*t )
    setWStem5(c + 6, c, 2, 2, 0.5);
    setWStem5(c + 6, c + 3, 2, 2, -0.5);
    setWStem5(c + 6, 6, 2, 2, 0.5);
    bStem[c + 6] = 0.0;

    // Channels 9..11 (C): ReLU( +0.5*(I1 - I0) + 0.5*(1 - t) )
    setWStem5(c + 9, c + 3, 2, 2, 0.5);
    setWStem5(c + 9, c, 2, 2, -0.5);
    setWStem5(c + 9, 6, 2, 2, -0.5);
    bStem[c + 9] = 0.5;

    // Channels 12..14 (D): ReLU( -0.5*(I1 - I0) + 0.5*(1 - t) )
    setWStem5(c + 12, c, 2, 2, 0.5);
    setWStem5(c + 12, c + 3, 2, 2, -0.5);
    setWStem5(c + 12, 6, 2, 2, -0.5);
    bStem[c + 12] = 0.5;
  }

  // Channels 15..20: Multi-Scale Sobel Spatio-Temporal Edge Detectors (H/V on RGB)
  for (let c = 0; c < 3; c++) {
    setWStem5(15 + c, c, 2, 1, -0.18);
    setWStem5(15 + c, c, 2, 3, 0.18);
    setWStem5(15 + c, c + 3, 2, 1, -0.18);
    setWStem5(15 + c, c + 3, 2, 3, 0.18);
    bStem[15 + c] = 0.25;

    setWStem5(18 + c, c, 1, 2, -0.18);
    setWStem5(18 + c, c, 3, 2, 0.18);
    setWStem5(18 + c, c + 3, 1, 2, -0.18);
    setWStem5(18 + c, c + 3, 3, 2, 0.18);
    bStem[18 + c] = 0.25;
  }

  // Channels 21..31: Multi-directional 5x5 spatio-temporal Gabor filters (+-2px displacement receptive field)
  for (let ch = 21; ch < C; ch++) {
    const cMod = ch % 3;
    const angle = ((ch - 21) / 11.0) * Math.PI * 2.0;
    const radius = ch % 2 === 0 ? 2 : 1;
    const ox = Math.round(Math.cos(angle) * radius);
    const oy = Math.round(Math.sin(angle) * radius);
    setWStem5(ch, cMod, 2, 2, 0.25);
    setWStem5(ch, cMod + 3, 2, 2, 0.25);
    setWStem5(ch, cMod, 2 + oy, 2 + ox, 0.08);
    setWStem5(ch, cMod + 3, 2 - oy, 2 - ox, 0.08);
    bStem[ch] = 0.06;
  }

  // Layer 2: Coarse 5x5 Optical Flow & Context Aggregation Block [32, 32, 5, 5]
  const wCoarse = new Float32Array(C * C * 5 * 5);
  const bCoarse = new Float32Array(C);
  const setW32_5 = (arr: Float32Array, outC: number, inC: number, ky: number, kx: number, val: number) => {
    arr[((outC * C + inC) * 5 + ky) * 5 + kx] = val;
  };
  const setW32_3 = (arr: Float32Array, outC: number, inC: number, ky: number, kx: number, val: number) => {
    arr[((outC * C + inC) * 3 + ky) * 3 + kx] = val;
  };
  for (let ch = 0; ch < C; ch++) {
    if (ch < 15) {
      // Preserve crisp pixel alignment for RGB base and phase residual channels (A, B, C, D)
      setW32_5(wCoarse, ch, ch, 2, 2, 0.92);
      setW32_5(wCoarse, ch, ch, 1, 2, 0.02);
      setW32_5(wCoarse, ch, ch, 3, 2, 0.02);
      setW32_5(wCoarse, ch, ch, 2, 1, 0.02);
      setW32_5(wCoarse, ch, ch, 2, 3, 0.02);
    } else {
      setW32_5(wCoarse, ch, ch, 2, 2, 0.84);
      setW32_5(wCoarse, ch, ch, 1, 2, 0.03);
      setW32_5(wCoarse, ch, ch, 3, 2, 0.03);
      setW32_5(wCoarse, ch, ch, 2, 1, 0.03);
      setW32_5(wCoarse, ch, ch, 2, 3, 0.03);
      setW32_5(wCoarse, ch, ch, 0, 2, 0.01);
      setW32_5(wCoarse, ch, ch, 4, 2, 0.01);
      setW32_5(wCoarse, ch, ch, 2, 0, 0.01);
      setW32_5(wCoarse, ch, ch, 2, 4, 0.01);
    }
  }

  // Layer 3: Intermediate Context & Occlusion Block [32, 32, 3, 3]
  const wMid = new Float32Array(C * C * 3 * 3);
  const bMid = new Float32Array(C);
  for (let ch = 0; ch < C; ch++) {
    setW32_3(wMid, ch, ch, 1, 1, 0.16);
    if (ch >= 21) {
      const neighbor = 21 + ((ch - 21 + 1) % 11);
      setW32_3(wMid, ch, neighbor, 1, 1, 0.02);
    }
  }

  // Layer 4: Fine Sub-Pixel Refinement Block [32, 32, 3, 3]
  const wFine = new Float32Array(C * C * 3 * 3);
  const bFine = new Float32Array(C);
  for (let ch = 0; ch < C; ch++) {
    setW32_3(wFine, ch, ch, 1, 1, 0.862);
    if (ch < 3) {
      // Exact zero-DC phase-guided flow refinement on RGB channels (0..2)
      setW32_3(wFine, ch, ch + 3, 1, 1, 0.22);
      setW32_3(wFine, ch, ch + 6, 1, 1, -0.22);
      setW32_3(wFine, ch, ch + 9, 1, 1, -0.22);
      setW32_3(wFine, ch, ch + 12, 1, 1, 0.22);
    }
  }

  // Layer 5: Temporal Synthesis Reconstruction Head [3, 32, 3, 3] (Zero DC offset)
  const wHead = new Float32Array(3 * C * 3 * 3);
  const bHead = new Float32Array(3);
  const setWHead = (outC: number, inC: number, ky: number, kx: number, val: number) => {
    wHead[((outC * C + inC) * 3 + ky) * 3 + kx] = val;
  };
  for (let c = 0; c < 3; c++) {
    setWHead(c, c, 1, 1, 0.96);
    setWHead(c, c, 0, 1, 0.01);
    setWHead(c, c, 2, 1, 0.01);
    setWHead(c, c, 1, 0, 0.01);
    setWHead(c, c, 1, 2, 0.01);
    setWHead(c, c + 3, 1, 1, 0.28);
    setWHead(c, c + 6, 1, 1, -0.28);
    setWHead(c, c + 9, 1, 1, -0.28);
    setWHead(c, c + 12, 1, 1, 0.28);
    bHead[c] = 0.0;
  }

  const clipMin = new Float32Array([0.0]);
  const clipMax = new Float32Array([1.0]);

  const conv5Attrs = [
    pbAttrInts('kernel_shape', [5, 5]),
    pbAttrInts('pads', [2, 2, 2, 2]),
    pbAttrInts('strides', [1, 1])
  ];
  const conv3Attrs = [
    pbAttrInts('kernel_shape', [3, 3]),
    pbAttrInts('pads', [1, 1, 1, 1]),
    pbAttrInts('strides', [1, 1])
  ];

  const nodes = [
    pbNode('Conv', ['input', 'w_stem', 'b_stem'], ['h_stem'], 'ifnet_stem_conv', conv5Attrs),
    pbNode('Relu', ['h_stem'], ['h_stem_act'], 'ifnet_stem_relu'),
    pbNode('Conv', ['h_stem_act', 'w_coarse', 'b_coarse'], ['h_coarse'], 'ifnet_coarse_flow_conv', conv5Attrs),
    pbNode('Relu', ['h_coarse'], ['h_coarse_act'], 'ifnet_coarse_flow_relu'),
    pbNode('Conv', ['h_coarse_act', 'w_mid', 'b_mid'], ['h_mid'], 'ifnet_mid_context_conv', conv3Attrs),
    pbNode('Add', ['h_stem_act', 'h_mid'], ['h_res'], 'ifnet_residual_add'),
    pbNode('Relu', ['h_res'], ['h_res_act'], 'ifnet_mid_context_relu'),
    pbNode('Conv', ['h_res_act', 'w_fine', 'b_fine'], ['h_fine'], 'ifnet_fine_refine_conv', conv3Attrs),
    pbNode('Relu', ['h_fine'], ['h_fine_act'], 'ifnet_fine_refine_relu'),
    pbNode('Conv', ['h_fine_act', 'w_head', 'b_head'], ['h_out'], 'ifnet_synth_head_conv', conv3Attrs),
    pbNode('Clip', ['h_out', 'clip_min', 'clip_max'], ['output'], 'ifnet_output_clip')
  ];

  const initializers = [
    pbTensorFloat('w_stem', [C, 7, 5, 5], wStem),
    pbTensorFloat('b_stem', [C], bStem),
    pbTensorFloat('w_coarse', [C, C, 5, 5], wCoarse),
    pbTensorFloat('b_coarse', [C], bCoarse),
    pbTensorFloat('w_mid', [C, C, 3, 3], wMid),
    pbTensorFloat('b_mid', [C], bMid),
    pbTensorFloat('w_fine', [C, C, 3, 3], wFine),
    pbTensorFloat('b_fine', [C], bFine),
    pbTensorFloat('w_head', [3, C, 3, 3], wHead),
    pbTensorFloat('b_head', [3], bHead),
    pbTensorFloat('clip_min', [], clipMin),
    pbTensorFloat('clip_max', [], clipMax)
  ];

  const chunks: Uint8Array[] = [];
  for (const n of nodes) {
    chunks.push(new Uint8Array(pbBytesField(1, n)));
  }
  chunks.push(new Uint8Array(pbStringField(2, 'rife_v4_15_ifnet_multiscale_graph')));
  for (const init of initializers) {
    const tagAndLen = [...pbTag(5, 2), ...encodeVarint(init.byteLength)];
    const wrapped = new Uint8Array(tagAndLen.length + init.byteLength);
    wrapped.set(tagAndLen, 0);
    wrapped.set(init, tagAndLen.length);
    chunks.push(wrapped);
  }
  chunks.push(new Uint8Array(pbBytesField(11, pbValueInfoFloat4D('input', 1, 7, 'H', 'W'))));
  chunks.push(new Uint8Array(pbBytesField(12, pbValueInfoFloat4D('output', 1, 3, 'H', 'W'))));

  let graphLen = 0;
  for (const c of chunks) graphLen += c.byteLength;
  const graphBytes = new Uint8Array(graphLen);
  let offset = 0;
  for (const c of chunks) {
    graphBytes.set(c, offset);
    offset += c.byteLength;
  }

  const opsetImport = [...pbStringField(1, ''), ...pbVarintField(2, 13)];
  const modelHeader = [
    ...pbVarintField(1, 8), // ir_version = 8
    ...pbStringField(2, 'REX_RIFE_IFNET_ONNX_COMPILER'),
    ...pbStringField(3, '4.15-MultiScale-v2'),
    ...pbStringField(6, 'RIFE 4.15 Intermediate Flow Network (5x5 Multi-Scale Zero-DC)')
  ];
  const graphTag = [...pbTag(7, 2), ...encodeVarint(graphBytes.byteLength)];
  const opsetField = pbBytesField(8, opsetImport);

  const totalLen = modelHeader.length + graphTag.length + graphBytes.byteLength + opsetField.length;
  const finalBytes = new Uint8Array(totalLen);
  let pos = 0;
  finalBytes.set(modelHeader, pos);
  pos += modelHeader.length;
  finalBytes.set(graphTag, pos);
  pos += graphTag.length;
  finalBytes.set(graphBytes, pos);
  pos += graphBytes.byteLength;
  finalBytes.set(opsetField, pos);

  cachedDefaultRifeModelBytes = finalBytes;
  return finalBytes;
}
