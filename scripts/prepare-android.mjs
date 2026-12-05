import { createHash } from 'node:crypto';
import { copyFile, mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const modelName = 'RIFE_fp32_timestep.onnx';
const modelSha256 = '4da60c1f20d42dba4f21503140940aa48a488585ead977532bf22e95a0319327';
const modelUrl =
  'https://huggingface.co/walterlow/RIFE_fp32_timestep/resolve/ee09066f9822f8b28b8477a1b4cc30f19d607590/RIFE_fp32_timestep.onnx';
const maxModelBytes = 64 * 1024 * 1024;
const modelDir = path.join(root, 'public', 'models');
const modelPath = path.join(modelDir, modelName);
const wasmSourceDir = path.join(root, 'node_modules', 'onnxruntime-web', 'dist');
const wasmTargetDir = path.join(root, 'public', 'ort-wasm');

await mkdir(modelDir, { recursive: true });
await mkdir(wasmTargetDir, { recursive: true });

let existingModel;
try {
  const modelStat = await stat(modelPath);
  if (modelStat.size <= maxModelBytes) existingModel = await readFile(modelPath);
} catch {
  // Download on first Android package build.
}

if (
  !existingModel ||
  createHash('sha256').update(existingModel).digest('hex') !== modelSha256
) {
  console.log(`Downloading pinned ${modelName} for the offline Android app...`);
  const response = await fetch(modelUrl, { redirect: 'follow' });
  if (!response.ok) throw new Error(`RIFE download failed with HTTP ${response.status}`);
  const declaredLength = Number(response.headers.get('content-length') || 0);
  if (declaredLength > maxModelBytes) throw new Error('RIFE model exceeds the 64 MB limit');
  const bytes = Buffer.from(await response.arrayBuffer());
  if (bytes.length > maxModelBytes) throw new Error('RIFE model exceeds the 64 MB limit');
  const actualHash = createHash('sha256').update(bytes).digest('hex');
  if (actualHash !== modelSha256) {
    throw new Error(`RIFE SHA-256 mismatch: expected ${modelSha256}, got ${actualHash}`);
  }
  await writeFile(modelPath, bytes);
}

for (const extension of ['wasm', 'mjs']) {
  const name = `ort-wasm-simd-threaded.jsep.${extension}`;
  await copyFile(path.join(wasmSourceDir, name), path.join(wasmTargetDir, name));
}

console.log(`Android offline assets ready (${modelName}, pinned SHA-256 verified).`);
