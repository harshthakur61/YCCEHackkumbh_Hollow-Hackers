import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import basicSsl from '@vitejs/plugin-basic-ssl';

// HTTPS is enabled by default so getUserMedia() works on LAN IPs (2-machine WebRTC).
// WebSocket and /health are proxied to FastAPI on 127.0.0.1:8000 to avoid mixed-content blocks.
export default defineConfig({
  plugins: [react(), basicSsl()],
  server: {
    host: true,
    port: 5173,
    proxy: {
      '/ws': {
        target: 'ws://127.0.0.1:8000',
        ws: true,
        changeOrigin: true,
      },
      '/health': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/isl_videos': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/dataset': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
});
