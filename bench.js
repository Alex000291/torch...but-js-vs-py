/**
 * JsTorch Benchmark — operator-level + model-level perf comparison with PyTorch
 * Run: node bench.js
 * Compare with: python bench.py
 */
import { Tensor, GradTensor, nn, optim, no_grad } from '@alex000291/jstorch';

// ===================== Helpers =====================

function warmup(fn, n = 3) { for (let i = 0; i < n; i++) fn(); }

function bench(name, fn, iters = 100) {
    warmup(fn, 5);
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) fn();
    const elapsed = performance.now() - t0;
    const avg = elapsed / iters;
    return { name, avg_ms: avg, total_ms: elapsed, iters };
}

function benchAsync(name, fn, iters = 100) {
    // For ops that need explicit sync (they already sync internally)
    return bench(name, fn, iters);
}

function fmt(ms) {
    if (ms < 1) return `${(ms * 1000).toFixed(1)} us`;
    if (ms < 1000) return `${ms.toFixed(2)} ms`;
    return `${(ms / 1000).toFixed(2)} s`;
}

function printResult(r) {
    console.log(`  ${r.name.padEnd(40)} ${fmt(r.avg_ms).padStart(12)}  (${r.iters} iters, total ${fmt(r.total_ms)})`);
}

function section(title) {
    console.log(`\n${'='.repeat(60)}`);
    console.log(`  ${title}`);
    console.log('='.repeat(60));
}

// ===================== Op Benchmarks =====================

function benchOps() {
    section('Operator Benchmarks');
    const results = [];

    // --- Unary ops ---
    console.log('\n--- Unary Ops (1M elements) ---');
    const x1m = Tensor.randn([1024, 1024]);
    for (const op of ['exp', 'log', 'sqrt', 'sin', 'cos', 'sigmoid', 'tanh', 'relu', 'silu', 'gelu']) {
        results.push(bench(`unary.${op} [1024x1024]`, () => x1m[op]()));
    }
    results.forEach(printResult);

    // --- Binary ops ---
    console.log('\n--- Binary Ops (1M elements) ---');
    results.length = 0;
    const a1m = Tensor.randn([1024, 1024]);
    const b1m = Tensor.randn([1024, 1024]);
    for (const op of ['add', 'sub', 'mul', 'div', 'pow']) {
        results.push(bench(`binary.${op} [1024x1024]`, () => a1m[op](b1m)));
    }
    results.forEach(printResult);

    // --- Reduce ops ---
    console.log('\n--- Reduce Ops ---');
    results.length = 0;
    results.push(bench('sum [1024x1024] dim=1', () => x1m.sum(1)));
    results.push(bench('mean [1024x1024] dim=1', () => x1m.mean(1)));
    results.push(bench('max [1024x1024] dim=1', () => x1m.max(1)));
    results.push(bench('min [1024x1024] dim=1', () => x1m.min(1)));
    results.forEach(printResult);

    // --- Matmul ---
    console.log('\n--- Matmul ---');
    results.length = 0;
    for (const [M, K, N] of [[256,256,256], [512,512,512], [1024,1024,1024]]) {
        const am = Tensor.randn([M, K]);
        const bm = Tensor.randn([K, N]);
        results.push(bench(`matmul [${M}x${K}] @ [${K}x${N}]`, () => am.matmul(bm), M >= 1024 ? 20 : 50));
    }
    // BMM
    const abmm = Tensor.randn([16, 64, 64]);
    const bbmm = Tensor.randn([16, 64, 64]);
    results.push(bench('bmm [16x64x64]', () => abmm.matmul(bbmm), 50));
    results.forEach(printResult);

    // --- Conv1d ---
    console.log('\n--- Conv1d ---');
    results.length = 0;
    for (const [B, Ci, L, Co, K] of [[1,64,1024,128,3], [4,128,512,256,5], [16,32,4096,64,3]]) {
        const xi = Tensor.randn([B, Ci, L]);
        const wi = Tensor.randn([Co, Ci, K]);
        const bi = Tensor.randn([Co]);
        results.push(bench(`conv1d [${B},${Ci},${L}] k=${K} -> ${Co}`, () => xi.conv1d(wi, bi, 1, K>>1, 1, 1), 30));
    }
    results.forEach(printResult);

    // --- Conv2d ---
    console.log('\n--- Conv2d ---');
    results.length = 0;
    for (const [B, Ci, H, W, Co, K] of [[1,3,224,224,64,3], [1,64,56,56,128,3], [4,128,28,28,256,3]]) {
        const xi = Tensor.randn([B, Ci, H, W]);
        const wi = Tensor.randn([Co, Ci, K, K]);
        const bi = Tensor.randn([Co]);
        results.push(bench(`conv2d [${B},${Ci},${H}x${W}] k=${K} -> ${Co}`, () => xi.conv2d(wi, bi, 1, 1, 1, 1, 1, 1, 1), 10));
    }
    results.forEach(printResult);

    // --- Embedding ---
    console.log('\n--- Embedding ---');
    results.length = 0;
    const embW = Tensor.randn([10000, 256]);
    const embIdx = Tensor.fromIntArray(Array.from({length: 512}, () => Math.floor(Math.random() * 10000)), [512]);
    results.push(bench('embedding [10000x256] idx=512', () => embW.embedding(embIdx), 50));
    results.forEach(printResult);

    // --- AvgPool2d ---
    console.log('\n--- Pool ---');
    results.length = 0;
    const px = Tensor.randn([1, 64, 56, 56]);
    results.push(bench('avgpool2d [1,64,56,56] k=2', () => px.avg_pool2d(2, 2, 2, 2, 0, 0), 30));
    results.forEach(printResult);

    // --- Interpolate ---
    console.log('\n--- Interpolate ---');
    results.length = 0;
    const intx = Tensor.randn([1, 64, 256]);
    results.push(bench('interp1d nearest 256->512', () => intx.interpolate(512, 0), 50));
    results.push(bench('interp1d linear 256->512', () => intx.interpolate(512, 1), 50));
    results.forEach(printResult);
}

// ===================== Backward Benchmarks =====================

function benchBackward() {
    section('Backward Pass Benchmarks');
    const results = [];

    // Matmul backward
    console.log('\n--- Matmul backward ---');
    for (const [M, K, N] of [[256,256,256], [512,512,512]]) {
        const a = GradTensor.randn([M, K]); a.requires_grad_(true);
        const b = GradTensor.randn([K, N]); b.requires_grad_(true);
        results.push(bench(`matmul bwd [${M}x${K}]@[${K}x${N}]`, () => {
            const c = a.matmul(b);
            c.sum().backward();
            a.grad = null; b.grad = null;
        }, 20));
    }
    results.forEach(printResult);

    // Conv1d backward
    console.log('\n--- Conv1d backward ---');
    results.length = 0;
    {
        const conv = new nn.Conv1d(64, 128, 3, { padding: 1 });
        conv._init_grad();
        const x = GradTensor.randn([4, 64, 256]); x.requires_grad_(true);
        results.push(bench('conv1d bwd [4,64,256]->128 k=3', () => {
            const opt = new optim.SGD(conv.parameters(), { lr: 0 });
            opt.zero_grad();
            conv.forward(x).sum().backward();
        }, 10));
    }
    results.forEach(printResult);

    // Conv2d backward
    console.log('\n--- Conv2d backward ---');
    results.length = 0;
    {
        const conv = new nn.Conv2d(32, 64, 3, { padding: 1 });
        conv._init_grad();
        const x = GradTensor.randn([2, 32, 28, 28]); x.requires_grad_(true);
        results.push(bench('conv2d bwd [2,32,28x28]->64 k=3', () => {
            const opt = new optim.SGD(conv.parameters(), { lr: 0 });
            opt.zero_grad();
            conv.forward(x).sum().backward();
        }, 10));
    }
    results.forEach(printResult);

    // Linear backward
    console.log('\n--- Linear backward ---');
    results.length = 0;
    {
        const fc = new nn.Linear(512, 256);
        fc._init_grad();
        const x = GradTensor.randn([32, 512]); x.requires_grad_(true);
        results.push(bench('linear bwd [32,512]->256', () => {
            const opt = new optim.SGD(fc.parameters(), { lr: 0 });
            opt.zero_grad();
            fc.forward(x).sum().backward();
        }, 20));
    }
    results.forEach(printResult);
}

// ===================== Model Benchmarks =====================

class SimpleCNN extends nn.Module {
    constructor() {
        super();
        this._modules.conv1 = new nn.Conv2d(1, 16, 3, { padding: 1 });
        this._modules.conv2 = new nn.Conv2d(16, 32, 3, { padding: 1 });
        this._modules.fc1 = new nn.Linear(32 * 7 * 7, 128);
        this._modules.fc2 = new nn.Linear(128, 10);
    }
    forward(x) {
        // [B,1,28,28] -> conv1 -> relu -> avgpool -> conv2 -> relu -> avgpool -> flatten -> fc1 -> relu -> fc2
        x = this._modules.conv1.forward(x).relu();
        x = x.avg_pool2d(2, 2, 2, 2, 0, 0); // 28->14
        x = this._modules.conv2.forward(x).relu();
        x = x.avg_pool2d(2, 2, 2, 2, 0, 0); // 14->7
        x = x.reshape([x.shape[0], 32 * 7 * 7]);
        x = this._modules.fc1.forward(x).relu();
        x = this._modules.fc2.forward(x);
        return x;
    }
}

class MLP extends nn.Module {
    constructor() {
        super();
        this._modules.fc1 = new nn.Linear(784, 512);
        this._modules.fc2 = new nn.Linear(512, 256);
        this._modules.fc3 = new nn.Linear(256, 10);
    }
    forward(x) {
        x = this._modules.fc1.forward(x).relu();
        x = this._modules.fc2.forward(x).relu();
        x = this._modules.fc3.forward(x);
        return x;
    }
}

function benchModels() {
    section('Model Benchmarks (forward only, no_grad)');
    const results = [];

    // MLP
    console.log('\n--- MLP (784->512->256->10) ---');
    {
        const model = new MLP();
        const x = Tensor.randn([32, 784]);
        const xg = new GradTensor(x, false);
        results.push(bench('MLP forward B=32', () => model.forward(xg), 50));
    }
    {
        const model = new MLP();
        const x = Tensor.randn([128, 784]);
        const xg = new GradTensor(x, false);
        results.push(bench('MLP forward B=128', () => model.forward(xg), 20));
    }
    results.forEach(printResult);

    // CNN
    console.log('\n--- SimpleCNN (MNIST) ---');
    results.length = 0;
    {
        const model = new SimpleCNN();
        const x = Tensor.randn([1, 1, 28, 28]);
        const xg = new GradTensor(x, false);
        results.push(bench('CNN forward B=1', () => model.forward(xg), 50));
    }
    {
        const model = new SimpleCNN();
        const x = Tensor.randn([16, 1, 28, 28]);
        const xg = new GradTensor(x, false);
        results.push(bench('CNN forward B=16', () => model.forward(xg), 20));
    }
    results.forEach(printResult);

    // Training step
    section('Model Training Step (forward + backward + optimizer)');
    results.length = 0;
    console.log('\n--- MLP training step ---');
    {
        const model = new MLP(); model._init_grad();
        const opt = new optim.Adam(model.parameters(), { lr: 0.001 });
        const x = GradTensor.randn([32, 784]); x.requires_grad_(true);
        const target = GradTensor.randn([32, 10]);
        results.push(bench('MLP train step B=32', () => {
            opt.zero_grad();
            const out = model.forward(x);
            const loss = out.sub(target).pow(2).mean(1).sum();
            loss.backward();
            opt.step();
        }, 20));
    }
    results.forEach(printResult);

    console.log('\n--- CNN training step ---');
    results.length = 0;
    {
        const model = new SimpleCNN(); model._init_grad();
        const opt = new optim.Adam(model.parameters(), { lr: 0.001 });
        const x = GradTensor.randn([4, 1, 28, 28]); x.requires_grad_(true);
        const target = GradTensor.randn([4, 10]);
        results.push(bench('CNN train step B=4', () => {
            opt.zero_grad();
            const out = model.forward(x);
            const loss = out.sub(target).pow(2).mean(1).sum();
            loss.backward();
            opt.step();
        }, 10));
    }
    results.forEach(printResult);
}

// ===================== Memory Transfer =====================

function benchTransfer() {
    section('Host <-> Device Transfer');
    const results = [];
    
    for (const size of [1024, 1024*1024, 4*1024*1024]) {
        const label = size >= 1024*1024 ? `${size/1024/1024}M` : `${size/1024}K`;
        const data = new Float32Array(size);
        for (let i = 0; i < size; i++) data[i] = Math.random();
        results.push(bench(`H->D ${label} floats`, () => Tensor.fromBuffer(data, [size]), 50));
    }
    for (const size of [1024, 1024*1024, 4*1024*1024]) {
        const label = size >= 1024*1024 ? `${size/1024/1024}M` : `${size/1024}K`;
        const t = Tensor.randn([size]);
        results.push(bench(`D->H ${label} floats`, () => t.toArray(), 50));
    }
    results.forEach(printResult);
}

// ===================== Main =====================

function main() {
    console.log('JsTorch Benchmark');
    console.log(`GPU: CUDA (RTX 4070)`);
    console.log(`Node.js: ${process.version}`);
    console.log(`Date: ${new Date().toISOString().slice(0,10)}`);
    
    benchOps();
    benchBackward();
    benchModels();
    benchTransfer();
    
    console.log('\n' + '='.repeat(60));
    console.log('  Benchmark complete!');
    console.log('='.repeat(60));
}

main();
