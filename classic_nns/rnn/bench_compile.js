/**
 * Vanilla RNN Benchmark (JsTorch)
 * Compares: JS manual loop vs cuDNN CompiledGraph
 * Config: input_size=128, hidden_size=256, seq_len=32, output_size=10
 */
import { writeFileSync } from 'fs';
import { Tensor, GradTensor, nn, optim } from '../../jstorch.js';
import { native } from '../../jstorch.js';

const _sync = Tensor.randn([1]);
function sync() { _sync.toArray(); }

function bench(fn, iters = 30) {
    for (let i = 0; i < 5; i++) fn();
    sync();
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) fn();
    sync();
    return (performance.now() - t0) / iters * 1000; // us
}

const results = [];
function add(label, us) {
    results.push({ label, us: +us.toFixed(1) });
    console.error(`  ${label}: ${us.toFixed(1)} us`);
}

const input_size = 128, hidden_size = 256, seq_len = 32, output_size = 10;

// ==================== cuDNN CompiledGraph RNN ====================
console.error('=== Vanilla RNN (JsTorch cuDNN CG) ===\n');

console.error('--- Training (cuDNN CG) ---');
for (const B of [1, 8, 32, 64]) {
    const g = new native.CompiledGraph();
    const xi = g.input(), ti = g.target();
    const wih = g.param(), whh = g.param(), bih = g.param(), bhh = g.param();
    const wfc = g.param(), bfc = g.param();

    const [y_slot, hy_slot, cy_slot] = g.rnn_cudnn(xi, null, null, [wih], [whh], [bih], [bhh], 1, hidden_size, 1, 0);
    const h_flat = g.reshape(hy_slot, [-1, hidden_size]);
    const out = g.add(g.matmul(h_flat, g.transpose(wfc)), bfc);
    g.setOutput(g.sum(g.mean(g.pow_scalar(g.sub(out, ti), 2), 1, false), -1, false));

    const params = [
        Tensor.randn([hidden_size, input_size]), Tensor.randn([hidden_size, hidden_size]),
        Tensor.zeros([hidden_size]), Tensor.zeros([hidden_size]),
        Tensor.randn([output_size, hidden_size]), Tensor.randn([output_size]),
    ];
    const mkz = p => native.Tensor.fromBuffer(new Float32Array(p.shape.reduce((a,b)=>a*b,1)), [...p.shape]);
    const ms = params.map(mkz), vs = params.map(mkz);
    const inp = Tensor.randn([B, seq_len, input_size]), tgt = Tensor.randn([B, output_size]);
    let step = 0;
    const iters = B >= 64 ? 5 : (B >= 32 ? 10 : 20);
    add(`train B=${B}`, bench(() => {
        step++;
        g.run(inp, tgt, params, ms, vs, 0.001, 0.9, 0.999, 1e-8, 1-Math.pow(0.9,step), 1-Math.pow(0.999,step), 0);
    }, iters));
}

writeFileSync('results_js_compile.json', JSON.stringify({ model: 'Vanilla RNN (cuDNN CG)', framework: 'JsTorch', results }, null, 2));
console.error('\nWrote results_js_compile.json');
