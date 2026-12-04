import { svelte } from '@sveltejs/vite-plugin-svelte'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  // devtools: {
    // Remove this `apply` property to enable devtools for build as well
    // apply: 'serve',
  // },
  plugins: [
    svelte(),

    // https://github.com/vitejs/vite/issues/3909
    {
      name: 'configure-response-headers',
      configureServer: server => {
        server.middlewares.use((_req, res, next) => {
          res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
          res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
          next();
        })
      }
    }
  ],
})
