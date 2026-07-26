#!/usr/bin/env node
/**
 * Run all classic_nns benchmarks: 11 models × (eager + compile) × (JS + PY)
 * Usage:  node run_all_benchmarks.js [--py-only] [--js-only] [model...]
 *
 * Python interpreter: set env var PYTHON_BIN, or falls back to the venv at
 *   test/.venv/Scripts/python.exe (Windows) / test/.venv/bin/python (Unix)
 */
import { spawnSync } from 'node:child_process';
import { existsSync, writeFileSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { platform } from 'node:os';

const __dirname = dirname(fileURLToPath(import.meta.url));

const ALL_MODELS = ['lenet', 'alexnet', 'vgg', 'nin', 'resnet', 'densenet',
                    'googlenet', 'rnn', 'gru', 'lstm', 'seq2seq'];

// ── CLI args ─────────────────────────────────────────────────────────────────
const args = process.argv.slice(2);
const jsOnly  = args.includes('--js-only');
const pyOnly  = args.includes('--py-only');
const filter  = args.filter(a => !a.startsWith('--'));
const models  = filter.length ? filter : ALL_MODELS;

// ── Python binary ─────────────────────────────────────────────────────────────
const isWin = platform() === 'win32';
const venvPy = resolve(__dirname, '..', '.venv', 'Scripts', 'python.exe');
const venvPyUnix = resolve(__dirname, '..', '.venv', 'bin', 'python');
const PYTHON = process.env.PYTHON_BIN
    || (existsSync(venvPy) ? venvPy : null)
    || (existsSync(venvPyUnix) ? venvPyUnix : 'python');

// ── Helpers ───────────────────────────────────────────────────────────────────
const RESET = '\x1b[0m', CYAN = '\x1b[36m', GREEN = '\x1b[32m',
      RED = '\x1b[31m', YELLOW = '\x1b[33m', DIM = '\x1b[2m';

// Per-benchmark timeout (ms). Large models need more time for cuDNN init + warmup.
const TIMEOUT_MS = 3 * 60 * 1000; // 3 minutes

function run(label, cmd, cmdArgs, cwd) {
    console.log(`\n${CYAN}>>> [${label}] running...${RESET}`);
    const t0 = Date.now();
    const r = spawnSync(cmd, cmdArgs, { cwd, stdio: 'inherit', shell: false, timeout: TIMEOUT_MS });
    const sec = ((Date.now() - t0) / 1000).toFixed(1);
    const timedOut = r.signal === 'SIGTERM' || r.status === null;
    const ok = r.status === 0 && !timedOut;
    const color = ok ? GREEN : timedOut ? YELLOW : RED;
    const note = timedOut ? ' [TIMEOUT]' : '';
    console.log(`${color}    done in ${sec}s (ok=${ok})${note}${RESET}`);
    return { ok, sec: parseFloat(sec) };
}

// ── Main ──────────────────────────────────────────────────────────────────────
const summary = [];

for (const model of models) {
    const dir = join(__dirname, model);
    if (!existsSync(dir)) {
        console.log(`${DIM}    skip ${model} (directory not found)${RESET}`);
        continue;
    }

    for (const mode of ['eager', 'compile']) {
        // JS
        if (!pyOnly) {
            const jsFile = join(dir, `bench_${mode}.js`);
            if (existsSync(jsFile)) {
                const { ok, sec } = run(`${model}/js/${mode}`, process.execPath, [`bench_${mode}.js`], dir);
                summary.push({ model, lang: 'js', mode, ok, sec });
            }
        }

        // PY
        if (!jsOnly) {
            const pyFile = join(dir, `bench_${mode}.py`);
            if (existsSync(pyFile)) {
                const { ok, sec } = run(`${model}/py/${mode}`, PYTHON, [`bench_${mode}.py`], dir);
                summary.push({ model, lang: 'py', mode, ok, sec });
            }
        }
    }
}

// ── Summary ───────────────────────────────────────────────────────────────────
console.log(`\n\n${YELLOW}===== SUMMARY =====${RESET}`);
const colW = { model: 10, lang: 5, mode: 8, ok: 6, sec: 6 };
const header = ['model','lang','mode','ok','sec'].map(k => k.padEnd(colW[k])).join(' ');
console.log(`${DIM}${header}${RESET}`);
console.log(`${DIM}${'-'.repeat(header.length)}${RESET}`);
for (const r of summary) {
    const color = r.ok ? GREEN : RED;
    const row = [
        r.model.padEnd(colW.model),
        r.lang.padEnd(colW.lang),
        r.mode.padEnd(colW.mode),
        String(r.ok).padEnd(colW.ok),
        String(r.sec).padEnd(colW.sec),
    ].join(' ');
    console.log(color + row + RESET);
}

const summaryPath = join(__dirname, 'run_summary.json');
writeFileSync(summaryPath, JSON.stringify(summary, null, 2));
console.log(`\nWrote ${summaryPath}`);
