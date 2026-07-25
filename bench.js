/**
 * JsTorch Benchmark — outputs JSON for visualization
 * Run: node bench.js > results_js.json
 */
import { writeFileSync } from 'fs';
import { Tensor, GradTensor, nn, optim } from '@alex000291/jstorch';

const _sync = Tensor.randn([1]); // tiny tensor for sync
function sync() { _sync.toArray(); } // toArray() calls cudaDeviceSynchronize

function bench(fn, iters = 100) {
    for (let i = 0; i < 5; i++) fn(); // warmup
    sync();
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

// === Model forward ===
console.error('--- Model forward ---');
{
    const fc1 = new nn.Linear(784, 512);
    const fc2 = new nn.Linear(512, 256);
    const fc3 = new nn.Linear(256, 10);
    for (const B of [1, 32, 128, 512]) {
        const x = new GradTensor(Tensor.randn([B, 784]), false);
        add('MLP fwd', `B=${B}`, bench(() => {
            let h = fc1.forward(x).relu();
            h = fc2.forward(h).relu();
            fc3.forward(h);
        }, B >= 512 ? 10 : 30));
    }
}

// === Training step ===
console.error('--- Training step ---');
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
        add('MLP train', `B=${B}`, bench(() => {
            opt.zero_grad();
            model.forward(x).sub(target).pow(2).mean(1).sum().backward();
            opt.step();
        }, B >= 512 ? 5 : 15));
    }
}

writeFileSync('results_js.json', JSON.stringify(results, null, 2));
console.error('\nWrote results_js.json');
