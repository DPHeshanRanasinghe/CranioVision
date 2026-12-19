const { copyFileSync, mkdirSync } = require('node:fs');
const { join } = require('node:path');

const directory = join(__dirname, '..', 'public');
mkdirSync(directory, { recursive: true });
copyFileSync(require.resolve('pdfjs-dist/build/pdf.worker.min.mjs'), join(directory, 'pdf.worker.min.mjs'));
