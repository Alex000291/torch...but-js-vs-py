/**
 * JsTorch Benchmark — outputs JSON for visualization
 * Run: node bench.js 2>results_js.json   (stderr) or redirect stdout
 */
import { writeFileSync } from 'fs';
import { Tensor, GradTensor, nn, optim, CompiledGraph } from './jstorch.js';

// For accurate micro-benchmarks run with:  node --expose-gc bench.js
// Without --expose-gc: GC is non-deterministic; large-tensor results may be noisy.
const _sync = Tensor.randn([1]);
function sync() { _sync.toArray(); }

const hasGC = typeof globalThis.gc === 'function';
const yieldGC = () => new Promise(r => setImmediate(r));

// Warmup: 5 iters with GC after each (deterministic with --expose-gc, probabilistic without).
// 5 warmup fills bins_ with 5 entries per output-tensor-size.
// Timing: iters 1-5 reuse bins_ (zero bump alloc); iters 6+ bump alloc from existing segment.
// Keep iters small for large tensors so bump usage stays within segment capacity.
async function bench(fn, iters = 100) {
    for (let i = 0; i < 5; i++) {
        fn();
        if (hasGC) globalThis.gc();
        else await yieldGC();
    }
    sync();
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) fn();
    sync();
    const us = (performance.now() - t0) / iters * 1000;
    if (hasGC) globalThis.gc();
    else for (let i = 0; i < 8; i++) await yieldGC();
    return us;
}

const results = [];
function add(section, label, us) {
    results.push({ section, label, us: +us.toFixed(1) });
    console.error(`  ${section} | ${label}: ${us.toFixed(1)} us`);
}

async function main() {

// === Unary scaling ===
console.error('--- Unary exp ---');
for (const N of [256, 1024, 2048, 4096]) {
    const x = Tensor.randn([N, N]);
    const iters = N >= 2048 ? 5 : N >= 1024 ? 30 : 100;
    add('unary.exp', `${N}x${N}`, await bench(() => x.exp(), iters));
}

// === Binary scaling ===
console.error('--- Binary add ---');
for (const N of [256, 1024, 2048, 4096]) {
    const a = Tensor.randn([N, N]), b = Tensor.randn([N, N]);
    const iters = N >= 2048 ? 5 : N >= 1024 ? 30 : 100;
    add('binary.add', `${N}x${N}`, await bench(() => a.add(b), iters));
}

// === Matmul scaling ===
console.error('--- Matmul ---');
for (const N of [256, 512, 1024, 2048, 4096]) {
    const a = Tensor.randn([N, N]), b = Tensor.randn([N, N]);
    add('matmul', `${N}x${N}`, await bench(() => a.matmul(b), N >= 4096 ? 5 : N >= 2048 ? 10 : 30));
}

// === Reduce scaling ===
console.error('--- Reduce sum ---');
for (const N of [256, 1024, 2048, 4096]) {
    const x = Tensor.randn([N, N]);
    const iters = N >= 2048 ? 5 : N >= 1024 ? 30 : 100;
    add('reduce.sum', `${N}x${N}`, await bench(() => x.sum(1), iters));
}

// === Conv2d scaling ===
console.error('--- Conv2d ---');
for (const [B, Ci, H, Co] of [[1,3,224,64], [1,64,56,128], [4,128,28,256], [8,256,14,512]]) {
    const x = Tensor.randn([B, Ci, H, H]);
    const w = Tensor.randn([Co, Ci, 3, 3]);
    const b = Tensor.randn([Co]);
    add('conv2d k=3', `[${B},${Ci},${H}x${H}]`, await bench(() => x.conv2d(w, b, 1, 1, 1, 1, 1, 1, 1), 10));
}

// === Model forward (JS GradTensor — through nn.Module) ===
console.error('--- Model forward (JS autograd) ---');
{
    const fc1 = new nn.Linear(784, 512);
    const fc2 = new nn.Linear(512, 256);
    const fc3 = new nn.Linear(256, 10);
    for (const B of [1, 32, 128, 512]) {
        const x = new GradTensor(Tensor.randn([B, 784]), false);
        add('MLP fwd (JS)', `B=${B}`, await bench(() => {
            let h = fc1.forward(x).relu();
            h = fc2.forward(h).relu();
            fc3.forward(h);
        }, B >= 512 ? 10 : 30));
    }
}

// === Model forward (raw Tensor, no autograd) ===
// Uses fused linear(w, b) = GEMM + bias in one N-API call (vs matmul+add = 2 calls).
// 5 N-API calls per forward instead of 8, eliminating ~3 TensorWrap allocations.
console.error('--- Model forward (raw Tensor) ---');
{
    const w1 = Tensor.randn([512, 784]), b1 = Tensor.randn([512]);
    const w2 = Tensor.randn([256, 512]), b2 = Tensor.randn([256]);
    const w3 = Tensor.randn([10, 256]),  b3 = Tensor.randn([10]);
    for (const B of [1, 32, 128, 512]) {
        const x = Tensor.randn([B, 784]);
        add('MLP fwd (raw)', `B=${B}`, await bench(() => {
            let h = x.linear(w1, b1).relu();   // 2 calls (was 3)
            h = h.linear(w2, b2).relu();        // 2 calls (was 3)
            h.linear(w3, b3);                   // 1 call  (was 2)
        }, B >= 512 ? 10 : 30));
    }
}

// === Training step (JS autograd + JS Adam) ===
console.error('--- Training step (JS autograd) ---');
{
    const fc1 = new nn.Linear(784, 512);
    const fc2 = new nn.Linear(512, 256);
    const fc3 = new nn.Linear(256, 10);
    class MLP extends nn.Module {
        constructor() { super(); this._modules.fc1 = fc1; this._modules.fc2 = fc2; this._modules.fc3 = fc3; }
        forward(x) { return this._modules.fc3.forward(this._modules.fc2.forward(this._modules.fc1.forward(x).relu()).relu()); }
    }
    const model = new MLP(); model._init_grad();
    const opt = new optim.Adam(model.parameters(), { lr: 0.001 });
    for (const B of [1, 32, 128, 512]) {
        const x = GradTensor.randn([B, 784]); x.requires_grad = true;
        const target = GradTensor.randn([B, 10]);
        add('MLP train (JS)', `B=${B}`, await bench(() => {
            opt.zero_grad();
            model.forward(x).sub(target).pow(2).mean(1).sum().backward();
            opt.step();
        }, B >= 512 ? 5 : 15));
    }
}

// === Training step (C++ GradTensor, backward in C++) ===
console.error('--- Training step (C++ GradTensor) ---');
{
    const w1 = GradTensor.randn([512, 784]); w1.requires_grad = true;
    const w2 = GradTensor.randn([256, 512]); w2.requires_grad = true;
    const w3 = GradTensor.randn([10, 256]);  w3.requires_grad = true;
    const b1 = GradTensor.randn([512]); b1.requires_grad = true;
    const b2 = GradTensor.randn([256]); b2.requires_grad = true;
    const b3 = GradTensor.randn([10]);  b3.requires_grad = true;
    for (const B of [1, 32, 128, 512]) {
        const x = GradTensor.randn([B, 784]);
        const t = GradTensor.randn([B, 10]);
        add('MLP train (C++)', `B=${B}`, await bench(() => {
            let h = x.matmul(w1.transpose()).add(b1).relu();
            h = h.matmul(w2.transpose()).add(b2).relu();
            h.matmul(w3.transpose()).add(b3).sub(t).pow(2).mean(1, false).sum(-1, false).backward();
            w1.clearGrad(); w2.clearGrad(); w3.clearGrad();
            b1.clearGrad(); b2.clearGrad(); b3.clearGrad();
        }, B >= 512 ? 5 : 15));
    }
}

// === Training step (CompiledGraph: forward+backward+Adam, 1 N-API call) ===
console.error('--- Training step (CompiledGraph) ---');
{
    const g = new CompiledGraph();
    const xi = g.input(), ti = g.target();
    const pw1 = g.param(), pb1 = g.param();
    let h = g.relu(g.add(g.matmul(xi, g.transpose(pw1)), pb1));
    const pw2 = g.param(), pb2 = g.param();
    h = g.relu(g.add(g.matmul(h, g.transpose(pw2)), pb2));
    const pw3 = g.param(), pb3 = g.param();
    h = g.add(g.matmul(h, g.transpose(pw3)), pb3);
    g.setOutput(g.sum(g.mean(g.pow_scalar(g.sub(h, ti), 2), 1, false), -1, false));

    const params = [
        Tensor.randn([512, 784]), Tensor.randn([512]),
        Tensor.randn([256, 512]), Tensor.randn([256]),
        Tensor.randn([10, 256]),  Tensor.randn([10]),
    ];
    const mkz = s => Tensor.fromBuffer(new Float32Array(s.reduce((a,b)=>a*b,1)), [...s]);
    const ms = params.map(p => mkz(p.shape));
    const vs = params.map(p => mkz(p.shape));

    for (const B of [1, 32, 128, 512]) {
        const inp = Tensor.randn([B, 784]), tgt = Tensor.randn([B, 10]);
        let step = 0;
        add('MLP train (CG)', `B=${B}`, await bench(() => {
            step++;
            const bc1 = 1 - Math.pow(0.9, step), bc2 = 1 - Math.pow(0.999, step);
            g.run(inp, tgt, params, ms, vs, 0.001, 0.9, 0.999, 1e-8, bc1, bc2, 0);
        }, B >= 512 ? 5 : 15));
    }
}

writeFileSync('results_js.json', JSON.stringify(results, null, 2));
console.error('\nWrote results_js.json');

} // main

main().catch(e => { console.error(e); process.exit(1); });
