/**
 * Serves classic_nns benchmark dashboard at http://localhost:7890
 * GET /            -> index.html
 * GET /data.json   -> aggregated results from all model dirs (results_*.json)
 */
import express from 'express';
import { readFileSync, statSync, writeFileSync } from 'fs';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const app = express();
const PORT = 7890;

const MODEL_ORDER = ['lenet', 'alexnet', 'vgg', 'nin', 'resnet', 'densenet',
                     'googlenet', 'rnn', 'gru', 'lstm', 'seq2seq'];
const VARIANTS = ['js_eager', 'js_compile', 'py_eager', 'py_compile'];

function loadResults() {
    const out = {};
    for (const model of MODEL_ORDER) {
        const dir = join(__dirname, model);
        try { if (!statSync(dir).isDirectory()) continue; } catch { continue; }
        out[model] = {};
        for (const v of VARIANTS) {
            const f = join(dir, `results_${v}.json`);
            try {
                const raw = readFileSync(f, 'utf8');
                const j = JSON.parse(raw);
                if (Array.isArray(j.results) && j.results.length > 0
                    && j.results.every(r => typeof r.us === 'number' && isFinite(r.us) && r.us > 0)) {
                    out[model][v] = j;
                }
            } catch { /* missing or corrupt -> skip */ }
        }
    }
    return out;
}

app.get('/data.json', (_, res) => res.json(loadResults()));
app.get('/', (_, res) => res.sendFile(join(__dirname, 'index.html')));

// On startup: dump aggregated data to data.json
const dataPath = join(__dirname, 'data.json');
const data = loadResults();
writeFileSync(dataPath, JSON.stringify(data, null, 2));
console.log(`Wrote ${dataPath}`);

app.listen(PORT, () => {
    console.log(`classic_nns dashboard -> http://localhost:${PORT}`);
});
