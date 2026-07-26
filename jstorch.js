/**
 * Shared JsTorch loader — reads JSTORCH_PATH from test/.env
 * Usage in bench files: import { Tensor, GradTensor, nn, optim, ... } from '../jstorch.js'
 *                    or import { Tensor, ... } from '../../jstorch.js'
 */
import { readFileSync } from 'fs';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));

// Minimal .env parser (no dependency on dotenv)
try {
    const text = readFileSync(join(__dirname, '.env'), 'utf8');
    for (const line of text.split('\n')) {
        const m = line.trim().match(/^([A-Z_][A-Z0-9_]*)\s*=\s*(.+)$/);
        if (m) process.env[m[1]] = m[2];
    }
} catch { /* no .env, fall back to defaults */ }

const JSTORCH_PATH = process.env.JSTORCH_PATH || '@alex000291/jstorch';

// Derive native.js path: replace /index.js suffix, or append /src/native.js
const JSTORCH_NATIVE_PATH = JSTORCH_PATH.endsWith('/index.js')
    ? JSTORCH_PATH.replace('/index.js', '/native.js')
    : JSTORCH_PATH + '/src/native.js';

const mod = await import(JSTORCH_PATH);
const nativeMod = await import(JSTORCH_NATIVE_PATH);

export const Tensor        = mod.Tensor;
export const GradTensor    = mod.GradTensor;
export const nn            = mod.nn;
export const optim         = mod.optim;
export const cat           = mod.cat;
export const where         = mod.where;
export const no_grad       = mod.no_grad;
export const enable_grad   = mod.enable_grad;
export const loadModel     = mod.loadModel;
export const saveModel     = mod.saveModel;
export const CompiledGraph = mod.CompiledGraph;
// native: default-export from native.js (used by bench_compile files)
export const native        = nativeMod.default ?? nativeMod;
