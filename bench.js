/**
 * JsTorch Benchmark — outputs JSON for visualization
 * Run: node bench.js > results_js.json
 */
import { writeFileSync } from 'fs';
import { Tensor, GradTensor, nn, optim } from './node_modules/@alex000291/jstorch/src/index.js';
import native from './node_modules/@alex000291/jstorch/src/native.js';

const _sync = Tensor.randn([1]);
function sync() { _sync.toArray(); }

// Force V8 GC + yield to event loop so weak ref callbacks fire
async function tryGC() {
    if (typeof globalThis.gc === 'function') {
        globalThis.gc();
        await new Promise(r => setTimeout(r, 100));
        globalThis.gc();
        await new Promise(r => setTimeout(r, 100));
    }
}

function bench(fn, iters = 100) {
    for (let i = 0; i < 5; i++) fn();
    tryGC(); sync();
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) fn();
    sync();
    return (performance.now() - t0) / iters * 1000; // us
}

const results = [];
function add(section, label, us) {
    results.push({ section, label, us: +us.toFixed(1) });
    console.error(`  ${section} | ${label}: ${us.toFixed(1)} us`);
}

// === Unary scaling ===
console.error('--- Unary exp ---');
for (const N of [256, 1024, 2048, 4096]) {
    const x = Tensor.randn([N, N]);
    add('unary.exp', `${N}x${N}`, bench(() => x.exp(), N > 2048 ? 30 : 100));
}

// === Binary scaling ===
console.error('--- Binary add ---');
for (const N of [256, 1024, 2048, 4096]) {
    const a = Tensor.randn([N, N]), b = Tensor.randn([N, N]);
    add('binary.add', `${N}x${N}`, bench(() => a.add(b), N > 2048 ? 30 : 100));
}

// === Matmul scaling ===
console.error('--- Matmul ---');
for (const N of [256, 512, 1024, 2048, 4096]) {
    const a = Tensor.randn([N, N]), b = Tensor.randn([N, N]);
    add('matmul', `${N}x${N}`, bench(() => a.matmul(b), N >= 4096 ? 5 : N >= 2048 ? 10 : 30));
}

// === Reduce scaling ===
console.error('--- Reduce sum ---');
for (const N of [256, 1024, 2048, 4096]) {
    const x = Tensor.randn([N, N]);
    add('reduce.sum', `${N}x${N}`, bench(() => x.sum(1), 100));
}

// === Conv2d scaling ===
console.error('--- Conv2d ---');
for (const [B, Ci, H, Co] of [[1,3,224,64], [1,64,56,128], [4,128,28,256], [8,256,14,512]]) {
    const x = Tensor.randn([B, Ci, H, H]);
    const w = Tensor.randn([Co, Ci, 3, 3]);
    const b = Tensor.randn([Co]);
    add('conv2d k=3', `[${B},${Ci},${H}x${H}]`, bench(() => x.conv2d(w, b, 1, 1, 1, 1, 1, 1, 1), 10));
}

await tryGC(); sync();

// === Model forward (JS GradTensor — through nn.Module) ===
console.error('--- Model forward (JS autograd) ---');
{
    const fc1 = new nn.Linear(784, 512);
    const fc2 = new nn.Linear(512, 256);
    const fc3 = new nn.Linear(256, 10);
    for (const B of [1, 32, 128, 512]) {
        const x = new GradTensor(Tensor.randn([B, 784]), false);
        add('MLP fwd (JS)', `B=${B}`, bench(() => {
            let h = fc1.forward(x).relu();
            h = fc2.forward(h).relu();
            fc3.forward(h);
        }, B >= 512 ? 10 : 30));
    }
}

await tryGC(); sync();

// === Model forward (raw Tensor, no autograd) ===
console.error('--- Model forward (raw Tensor) ---');
{
    const w1 = Tensor.randn([512, 784]), b1 = Tensor.randn([512]);
    const w2 = Tensor.randn([256, 512]), b2 = Tensor.randn([256]);
    const w3 = Tensor.randn([10, 256]),  b3 = Tensor.randn([10]);
    const w1t = w1.transpose(), w2t = w2.transpose(), w3t = w3.transpose();
    for (const B of [1, 32, 128, 512]) {
        const x = Tensor.randn([B, 784]);
        add('MLP fwd (raw)', `B=${B}`, bench(() => {
            let h = x.matmul(w1t).add(b1).relu();
            h = h.matmul(w2t).add(b2).relu();
            h.matmul(w3t).add(b3);
        }, B >= 512 ? 10 : 30));
    }
}

await tryGC(); sync();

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
        const x = GradTensor.randn([B, 784]); x.requires_grad_(true);
        const target = GradTensor.randn([B, 10]);
        add('MLP train (JS)', `B=${B}`, bench(() => {
            opt.zero_grad();
            model.forward(x).sub(target).pow(2).mean(1).sum().backward();
            opt.step();
        }, B >= 512 ? 5 : 15));
    }
}

await tryGC(); sync();

// === Training step (C++ GradTensor, backward in C++) ===
console.error('--- Training step (C++ GradTensor) ---');
{
    const GT = native.GradTensor;
    const w1 = GT.randn([512, 784]); w1.requires_grad = true;
    const w2 = GT.randn([256, 512]); w2.requires_grad = true;
    const w3 = GT.randn([10, 256]);  w3.requires_grad = true;
    const b1 = GT.randn([512]); b1.requires_grad = true;
    const b2 = GT.randn([256]); b2.requires_grad = true;
    const b3 = GT.randn([10]);  b3.requires_grad = true;
    for (const B of [1, 32, 128, 512]) {
        const x = GT.randn([B, 784]);
        const t = GT.randn([B, 10]);
        add('MLP train (C++)', `B=${B}`, bench(() => {
            let h = x.matmul(w1.transpose()).add(b1).relu();
            h = h.matmul(w2.transpose()).add(b2).relu();
            h.matmul(w3.transpose()).add(b3).sub(t).pow(2).mean(1, false).sum(-1, false).backward();
            w1.clearGrad(); w2.clearGrad(); w3.clearGrad();
            b1.clearGrad(); b2.clearGrad(); b3.clearGrad();
        }, B >= 512 ? 5 : 15));
    }
}

await tryGC(); sync();

// === Training step (CompiledGraph: forward+backward+Adam, 1 N-API call) ===
console.error('--- Training step (CompiledGraph) ---');
{
    const g = new native.CompiledGraph();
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
    const mkz = s => native.Tensor.fromBuffer(new Float32Array(s.reduce((a,b)=>a*b,1)), [...s]);
    const ms = params.map(p => mkz(p.shape));
    const vs = params.map(p => mkz(p.shape));

    for (const B of [1, 32, 128, 512]) {
        const inp = Tensor.randn([B, 784]), tgt = Tensor.randn([B, 10]);
        let step = 0;
        add('MLP train (CG)', `B=${B}`, bench(() => {
            step++;
            const bc1 = 1 - Math.pow(0.9, step), bc2 = 1 - Math.pow(0.999, step);
            g.run(inp, tgt, params, ms, vs, 0.001, 0.9, 0.999, 1e-8, bc1, bc2, 0);
        }, B >= 512 ? 5 : 15));
    }
}

writeFileSync('results_js.json', JSON.stringify(results, null, 2));
console.error('\nWrote results_js.json');
