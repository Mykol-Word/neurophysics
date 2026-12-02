import { defineConfig } from 'vite';

// onnxruntime-web loads its wasm files from next to itself, which breaks if vite pre-bundles it
export default defineConfig({
    optimizeDeps: {
        exclude: ['onnxruntime-web'],
    },
});
