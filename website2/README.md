
# learn it up website

This subdirectory contains the main website build for the project.

## development

We use vite with svelte and typescript. This build runs entirely in the browser. You can run the development server with `npm run dev` and testing with `npm run test`

## building

- Run `npx vite build --base=/`
- Remove onnxruntime's wasm blob (we fetch it from jsdelivr): `rm dist/assets/ort-wasm-simd-threaded.*.wasm`
