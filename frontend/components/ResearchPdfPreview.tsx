'use client';

import { useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Download, Eye, X } from 'lucide-react';
import type { PDFDocumentProxy, RenderTask } from 'pdfjs-dist';

export default function ResearchPdfPreview({
  reportUrl,
  model,
  buttonLabel = 'Preview PDF',
  buttonClassName,
}: {
  reportUrl: string;
  model: string;
  buttonLabel?: string;
  buttonClassName?: string;
}) {
  const [open, setOpen] = useState(false);
  return <>
    <button type="button"
      className={
        buttonClassName ??
        'inline-flex items-center justify-center gap-1.5 bg-white/15 hover:bg-white/25 border border-white/30 text-white rounded-lg px-3 py-2.5 text-sm font-medium transition-colors'
      }
      onClick={() => setOpen(true)}>
      <Eye className="w-4 h-4 shrink-0" /> {buttonLabel}
    </button>
    {open && <ReportDialog reportUrl={reportUrl} model={model} onClose={() => setOpen(false)} />}
  </>;
}

function ReportDialog({ reportUrl, model, onClose }: {
  reportUrl: string; model: string; onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [pdf, setPdf] = useState<PDFDocumentProxy>();
  const [page, setPage] = useState(1);
  const [readyPage, setReadyPage] = useState(0);
  const [error, setError] = useState(false);
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [reportTitle, setReportTitle] = useState(model);

  useEffect(() => {
    dialog.current?.showModal();
  }, []);

  useEffect(() => {
    let active = true;
    let destroy: (() => Promise<void>) | undefined;
    setPdf(undefined);
    setPage(1);
    setReadyPage(0);
    setError(false);
    // Keep the coverage label tied to this report load while other models finish.
    setReportTitle(model);
    async function loadReport() {
      try {
        const renderer = await import('pdfjs-dist');
        if (!active) return;
        renderer.GlobalWorkerOptions.workerSrc = '/pdf.worker.min.mjs';
        const task = renderer.getDocument({
          url: reportUrl,
          isEvalSupported: false,
          disableRange: true,
          disableStream: true,
        });
        destroy = () => task.destroy();
        const document = await task.promise;
        if (active) setPdf(document);
      } catch (cause) {
        if (active) {
          console.error('Could not load PDF preview', cause instanceof Error ? cause.message : String(cause));
          setError(true);
        }
      }
    }
    void loadReport();
    return () => { active = false; void destroy?.().catch(() => {}); };
  }, [reportUrl, loadAttempt]);

  useEffect(() => {
    if (!pdf) return;
    let active = true;
    let rendering: RenderTask | undefined;
    async function draw(document: PDFDocumentProxy) {
      try {
        const sheet = await document.getPage(page);
        const target = canvas.current;
        if (!active || !target) return;
        const context = target.getContext('2d');
        if (!context) throw new Error('Canvas unavailable');
        const viewport = sheet.getViewport({ scale: 1.65 });
        target.width = Math.ceil(viewport.width);
        target.height = Math.ceil(viewport.height);
        rendering = sheet.render({ canvasContext: context, viewport });
        await rendering.promise;
        if (active) setReadyPage(page);
      } catch (cause) {
        if (active) {
          console.error('Could not render PDF preview page', cause instanceof Error ? cause.message : String(cause));
          setError(true);
        }
      }
    }
    void draw(pdf);
    return () => { active = false; rendering?.cancel(); };
  }, [pdf, page]);

  return <dialog ref={dialog} onClose={onClose} aria-label="Research PDF preview"
    className="w-[calc(100%-1rem)] max-w-4xl max-h-[94dvh] rounded-xl bg-slate-100 p-0 text-slate-900 shadow-xl backdrop:bg-slate-950/70">
    <div className="sticky top-0 z-10 flex flex-wrap items-center justify-between gap-3 border-b bg-white px-4 py-3">
      <div>
        <h2 className="font-semibold">Research PDF preview</h2>
        <p className="text-xs text-slate-600">{reportTitle}</p>
      </div>
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <button type="button" aria-label="Previous PDF page" disabled={page <= 1 || readyPage !== page}
          onClick={() => setPage(page - 1)} className="rounded border p-1 disabled:opacity-40"><ChevronLeft size={16} /></button>
        <span aria-live="polite">{pdf ? `Page ${page} of ${pdf.numPages}` : 'Page —'}</span>
        <button type="button" aria-label="Next PDF page" disabled={!pdf || page >= pdf.numPages || readyPage !== page}
          onClick={() => setPage(page + 1)} className="rounded border p-1 disabled:opacity-40"><ChevronRight size={16} /></button>
        <a href={reportUrl} className="inline-flex items-center gap-1 font-medium text-blue-800">
          <Download size={16} /> Download PDF
        </a>
        <button type="button" aria-label="Close PDF preview" onClick={() => dialog.current?.close()}
          className="rounded border p-1"><X size={18} /></button>
      </div>
    </div>
    <div className="p-3 sm:p-5">
      {error ? <div role="alert" className="rounded border border-red-200 bg-red-50 p-3 text-sm text-red-900">
        <p>The report could not be previewed. Retry loading it or use Download PDF to open it separately.</p>
        <button type="button" onClick={() => setLoadAttempt(attempt => attempt + 1)}
          className="mt-3 rounded border border-red-300 bg-white px-3 py-2 font-medium">
          Retry PDF preview
        </button>
      </div> : readyPage !== page && <p role="status" className="p-4 text-center text-sm">{pdf ? 'Rendering report page…' : 'Loading report…'}</p>}
      <canvas ref={canvas} role="img" aria-label={`Research report page ${page}`}
        className={readyPage === page && !error ? 'mx-auto block h-auto w-full max-w-[680px] bg-white shadow-sm' : 'hidden'} />
    </div>
  </dialog>;
}
