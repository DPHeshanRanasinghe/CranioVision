'use client';

import { useEffect, useState } from 'react';
import {
  Activity, AlertCircle, BookOpen, Brain, CheckCircle2, ChevronDown,
  ChevronLeft, ChevronRight, ChevronUp, Download, Eye, EyeOff, FileText,
  FolderOpen, Info, Layers, Loader2, Play, RotateCcw, ScanLine, ShieldAlert,
  Upload,
} from 'lucide-react';
import dynamic from 'next/dynamic';
import ResearchPdfPreview from '@/components/ResearchPdfPreview';
import { uploadFormWithProgress } from '@/lib/api';
import {
  ATOMIC_EXTRA_ORDER,
  CLINICAL_REGIONS,
  COMPARTMENT_ORDER,
  COMPARTMENT_VIEWER_LABELS,
  COMPOSITE_ORDER,
  MACRO4_ORDER,
  classifyRegionStatus,
  computeCompositeVolumes,
  planeNameForAxis,
  type CompartmentCode,
  type RegionCode,
} from '@/lib/clinical';
import type { JobProgressEvent, ModelName } from '@/lib/types';

const Brain3DViewer = dynamic(
  () => import('@/components/PlotlyBrainViewer').then(module => module.PlotlyBrainViewer),
  { ssr: false },
);

const STAGE_ORDER = ['queued', 'running', 'done'];
type CorrectedModel = Exclude<ModelName, 'ensemble'>;
type Model = { id: CorrectedModel; name: string; checkpoint: string; available: boolean };
type Label = { value: number; code: string; name: string; color: string; volume_ml: number };
type Result = {
  shape: number[];
  orientation: string[];
  classes: Label[];
  device: string;
  spacing_mm?: number[];
  checkpoint_sha256?: string;
  reference_dice?: Record<string, number>;
  macro4_dice?: number;
  reference_error?: string;
  reference_regions?: Record<string, { hd95_mm: number | null; pred_present: boolean; ref_present: boolean }>;
};
type Guide = { regions: Record<string, [string, string]>; terms: Record<string, string> };
type Job = {
  status: 'queued' | 'running' | 'completed' | 'failed';
  case_id: string;
  model: CorrectedModel;
  error?: string;
  result?: Result;
};
type Batch = { id: string; jobs: { id: string; model: CorrectedModel }[] };
type UploadState = 'idle' | 'reading' | 'uploading' | 'starting' | 'running' | 'done' | 'failed';
type Agreement = { model: CorrectedModel; foreground_agreement: number | null };
type RunAgreement = { model_count: number; whole_volume_agreement: number; foreground_agreement: number | null };

const CARD = 'bg-surface-card rounded-card border border-border-subtle shadow-sm';
const MODALITIES = /-(?:t1n|t1c|t2w|t2f|seg)\.nii(?:\.gz)?$/i;

async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch('/api' + path, { ...options, cache: 'no-store' });
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(typeof body?.detail === 'string' ? body.detail : 'Request failed (' + response.status + ').');
  }
  return body as T;
}

async function folderFiles(entry: FileSystemEntry): Promise<File[]> {
  if (entry.isFile) {
    const file = await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject));
    return [file];
  }
  const reader = (entry as FileSystemDirectoryEntry).createReader();
  const files: File[] = [];
  for (;;) {
    const entries = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
    if (!entries.length) return files;
    files.push(...(await Promise.all(entries.map(folderFiles))).flat());
  }
}

export default function HomePage() {
  const [models, setModels] = useState<Model[]>([]);
  const [guide, setGuide] = useState<Guide>();
  const [demoCases, setDemoCases] = useState<string[]>([]);
  const [compare, setCompare] = useState(true);
  const [batch, setBatch] = useState<Batch | null>(null);
  const [jobs, setJobs] = useState<Record<string, Job>>({});
  const [selected, setSelected] = useState<CorrectedModel | ''>('');
  const [adding, setAdding] = useState<CorrectedModel[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [uploadState, setUploadState] = useState<UploadState>('idle');
  const [fileCount, setFileCount] = useState(0);
  const [bytes, setBytes] = useState({ loaded: 0, total: 0 });
  const [showInputDrawer, setShowInputDrawer] = useState(true);

  useEffect(() => {
    let active = true;
    api<Guide>('/measurement-guide')
      .then(value => { if (active) setGuide(value); })
      .catch(() => { /* Built-in clinical descriptors remain available if request fails. */ });
    Promise.all([api<Model[]>('/models'), api<string[]>('/demo-cases')])
      .then(([inventory, cases]) => {
        if (!active) return;
        setModels(inventory);
        setDemoCases(cases);
      })
      .catch((failure: Error) => { if (active) setError(failure.message); });

    const run = new URLSearchParams(window.location.search).get('run');
    if (run && /^[a-f0-9]{32}$/.test(run)) {
      setUploadState('starting');
      api<Batch>('/runs/' + run)
        .then(queued => { if (active) setBatch(queued); })
        .catch((failure: Error) => {
          if (!active) return;
          setError(failure.message);
          setUploadState('failed');
        });
    }
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!batch) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function poll(request: Batch) {
      try {
        const entries = await Promise.all(
          request.jobs.map(async ({ id }) => [id, await api<Job>('/jobs/' + id)] as const),
        );
        if (!active) return;
        setJobs(Object.fromEntries(entries));
        const succeeded = entries.find(([, job]) => job.status === 'completed');
        if (succeeded) setSelected(current => current || succeeded[1].model);
        if (entries.some(([, job]) => job.status === 'queued' || job.status === 'running')) {
          setUploadState('running');
          timer = setTimeout(() => void poll(request), 2000);
        } else if (succeeded) {
          setUploadState('done');
        } else {
          setError(entries[0]?.[1].error || 'Inference failed.');
          setUploadState('failed');
        }
      } catch (failure) {
        if (!active) return;
        setError((failure as Error).message);
        setUploadState('failed');
      }
    }
    void poll(batch);
    return () => { active = false; clearTimeout(timer); };
  }, [batch]);

  // Once a scan finishes and results are ready, compact the upload/progress drawer
  // so the dark 3D viewer, model switcher, and volume measurements take priority above the fold.
  useEffect(() => {
    if (uploadState === 'done') {
      setShowInputDrawer(false);
    } else if (uploadState === 'idle' || uploadState === 'failed' || uploadState === 'uploading') {
      setShowInputDrawer(true);
    }
  }, [uploadState]);

  const available = models.filter(item => item.available);
  const jobsList = batch?.jobs ?? [];
  const completed = jobsList.filter(({ id }) => jobs[id]?.status === 'completed').length;
  const busy = adding.length > 0 || ['reading', 'uploading', 'starting', 'running'].includes(uploadState);
  const currentId = jobsList.find(item => item.model === selected)?.id;
  const current = currentId ? jobs[currentId] : undefined;
  const currentModel = models.find(item => item.id === selected);
  const activeCaseId = current?.case_id ?? Object.values(jobs)[0]?.case_id ?? null;
  const settled = jobsList.filter(({ id }) => ['completed', 'failed'].includes(jobs[id]?.status)).length;
  const running = jobsList.find(({ id }) => jobs[id]?.status === 'running');
  const progress: JobProgressEvent | null = jobsList.length && Object.keys(jobs).length ? {
    stage: settled === jobsList.length ? 'done' : running ? 'running' : 'queued',
    percent: Math.round((settled * 100) / jobsList.length),
    message: running
      ? `Running ${models.find(item => item.id === running.model)?.name ?? running.model}`
      : settled === jobsList.length
      ? `${settled} of ${jobsList.length} model runs finished`
      : 'Waiting for inference worker',
    timestamp: 0,
  } : null;

  async function start(caseId?: string, files?: File[]) {
    if (!available.length) return;
    setError(null);
    setBatch(null);
    setJobs({});
    setSelected('');
    setShowInputDrawer(true);
    const url = new URL(window.location.href);
    url.searchParams.delete('run');
    window.history.replaceState(null, '', url);
    const form = new FormData();
    const first = compare ? available[0] : available.find(item => item.id === 'nnunet') ?? available[0];
    form.set('model', first.id);
    if (compare) {
      available.filter(item => item.id !== first.id).forEach(item => form.append('additional_models', item.id));
    }
    try {
      let queued: Batch;
      if (files) {
        const volumes = files.filter(file => MODALITIES.test(file.name));
        if (volumes.length < 4 || volumes.length > 5) {
          throw new Error('Choose T1n, T1c, T2w and T2-FLAIR volumes from one case. A reference annotation mask is optional.');
        }
        setFileCount(volumes.length);
        setBytes({ loaded: 0, total: 0 });
        setUploadState('uploading');
        volumes.forEach(file => form.append('files', file));
        queued = await uploadFormWithProgress<Batch>(form, (loaded, total) => setBytes({ loaded, total }));
      } else {
        setUploadState('starting');
        queued = await api<Batch>('/demo-cases/' + encodeURIComponent(caseId ?? ''), { method: 'POST', body: form });
      }
      setUploadState('starting');
      setBatch(queued);
      url.searchParams.set('run', queued.id);
      window.history.replaceState(null, '', url);
    } catch (failure) {
      setError((failure as Error).message);
      setUploadState('failed');
    }
  }

  async function choose(model: CorrectedModel) {
    if (!batch) return;
    setSelected(model);
    const entry = batch.jobs.find(item => item.model === model);
    if (adding.includes(model) || (entry && jobs[entry.id]?.status !== 'failed')) return;
    setError(null);
    setAdding(previous => [...previous, model]);
    try {
      const next = await api<Batch['jobs'][number]>(`/runs/${batch.id}/models/${model}`, { method: 'POST' });
      setJobs(previous => {
        const updated = { ...previous };
        delete updated[next.id];
        return updated;
      });
      setBatch(previous => (previous?.id === batch.id
        ? { ...previous, jobs: [...previous.jobs.filter(item => item.model !== model), next] }
        : previous));
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setAdding(previous => previous.filter(item => item !== model));
    }
  }

  async function drop(event: React.DragEvent) {
    event.preventDefault();
    const fallback = Array.from(event.dataTransfer.files);
    const entries = Array.from(event.dataTransfer.items)
      .map(item => item.webkitGetAsEntry())
      .filter((item): item is FileSystemEntry => item !== null);
    if (!entries.length) {
      void start(undefined, fallback);
      return;
    }
    setUploadState('reading');
    setError(null);
    try {
      void start(undefined, (await Promise.all(entries.map(folderFiles))).flat());
    } catch (failure) {
      setError((failure as Error).message);
      setUploadState('failed');
    }
  }

  const hasActiveResult = Boolean(current?.result && currentModel && batch && currentId);

  return (
    <main className="min-h-screen bg-surface-page text-text-primary">
      {/* Workstation Header */}
      <header className="border-b border-border-subtle bg-surface-card/90 backdrop-blur-md sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <div
              className="w-9 h-9 rounded-lg flex items-center justify-center shadow-sm shrink-0"
              style={{ background: 'linear-gradient(135deg, #1D4ED8 0%, #003366 100%)' }}
            >
              <Brain className="w-5 h-5 text-white" strokeWidth={2.2} />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <h1 className="text-base sm:text-lg font-bold text-text-primary tracking-tight leading-tight">
                  CranioVision
                </h1>
                <span className="hidden md:inline-flex items-center text-[11px] font-medium text-brand-700 bg-brand-50 border border-brand-200 px-2 py-0.5 rounded-full">
                  Radiology Research Workstation
                </span>
              </div>
              <p className="text-xs text-text-tertiary leading-tight truncate">
                Post-treatment glioma MRI · 5-label segmentation review
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 sm:gap-3 shrink-0">
            <a
              href="#measurement-glossary"
              className="hidden sm:inline-flex items-center gap-1.5 text-xs font-medium text-text-secondary hover:text-brand-700 px-2.5 py-1.5 rounded-lg border border-border-subtle hover:border-brand-300 bg-surface-card transition-colors"
            >
              <BookOpen className="w-3.5 h-3.5" />
              Glossary
            </a>
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-amber-900 px-2.5 py-1 rounded-full bg-amber-50 border border-amber-200">
              <ShieldAlert className="w-3.5 h-3.5 text-amber-700 shrink-0" />
              <span>Research use only</span>
            </span>
            <span className="hidden sm:inline text-xs font-mono text-text-tertiary tabular-nums">v2.1.0</span>
          </div>
        </div>

        {/* Active Study & Selected Model Context Strip — makes scan + model obvious at a glance */}
        {activeCaseId && (
          <div className="border-t border-border-subtle bg-slate-900 text-slate-100">
            <div className="max-w-7xl mx-auto px-4 sm:px-6 py-2 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 text-xs">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 min-w-0">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                    Scan
                  </span>
                  <span className="font-mono font-semibold text-white truncate">{activeCaseId}</span>
                  {current?.result && (
                    <span className={`inline-flex items-center gap-1 text-[10px] font-medium px-2 py-0.5 rounded-full border ${
                      current.result.reference_dice
                        ? 'bg-emerald-950/70 text-emerald-200 border-emerald-700/60'
                        : 'bg-slate-800 text-slate-300 border-slate-700'
                    }`}>
                      {current.result.reference_dice ? 'Reference mask attached' : 'No reference mask'}
                    </span>
                  )}
                </div>
                {currentModel && (
                  <div className="flex items-center gap-2">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                      Viewing model
                    </span>
                    <span className="inline-flex items-center gap-1.5 font-semibold text-blue-100 bg-brand-700/70 border border-brand-500/60 px-2 py-0.5 rounded-md">
                      <Layers className="w-3 h-3" />
                      {currentModel.name}
                    </span>
                    <span className="hidden lg:inline text-slate-300">
                      {currentModel.checkpoint}
                    </span>
                  </div>
                )}
              </div>

              <div className="flex items-center gap-2 shrink-0">
                {hasActiveResult && currentId && currentModel && (
                  <>
                    <a
                      href={`/api/jobs/${currentId}/prediction`}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 border border-slate-600 text-slate-100 font-medium transition-colors"
                      title={`Download native-grid NIfTI segmentation predicted by ${currentModel.name}`}
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span className="hidden sm:inline">NIfTI</span>
                    </a>
                    <a
                      href={`/api/jobs/${currentId}/report`}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-brand-600 hover:bg-brand-500 text-white font-semibold transition-colors"
                      title={`Download standalone Research PDF for ${currentModel.name}`}
                    >
                      <FileText className="w-3.5 h-3.5" />
                      <span>Research PDF</span>
                    </a>
                  </>
                )}
                <button
                  type="button"
                  onClick={() => setShowInputDrawer(open => !open)}
                  aria-expanded={showInputDrawer}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 border border-slate-600 text-slate-200 font-medium transition-colors"
                >
                  <FolderOpen className="w-3.5 h-3.5" />
                  <span>{showInputDrawer ? 'Hide input' : 'Load case'}</span>
                  {showInputDrawer ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                </button>
              </div>
            </div>
          </div>
        )}
      </header>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-5 sm:py-6 space-y-6">
        {/* Case Upload / Demo Picker + Progress Drawer (collapses cleanly once study finishes so viewer leads) */}
        {showInputDrawer ? (
          <section aria-label="Case input and analysis progress" className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="space-y-4">
              <UploadCard
                onDrop={drop}
                onFileSelect={event => {
                  const files = Array.from(event.target.files ?? []);
                  event.target.value = '';
                  if (files.length) void start(undefined, files);
                }}
                onDemoSelect={caseId => void start(caseId)}
                demoCases={demoCases}
                disabled={busy || !available.length}
                uploadState={uploadState}
                fileCount={fileCount}
                bytes={bytes}
              />
              <div className={CARD + ' px-5 py-3.5 flex flex-wrap items-center justify-between gap-3'}>
                <label className="text-sm font-medium text-text-primary flex items-center gap-2.5 cursor-pointer">
                  <input
                    className="accent-brand-600 w-4 h-4"
                    type="checkbox"
                    checked={compare}
                    disabled={busy || available.length < 2}
                    onChange={event => setCompare(event.target.checked)}
                  />
                  Compare all {available.length || 3} corrected models on this scan
                </label>
                {!compare && available.length > 0 && (
                  <span className="text-xs text-text-tertiary">
                    Starts with {available.find(item => item.id === 'nnunet')?.name ?? available[0].name} (others can be added after).
                  </span>
                )}
                {!available.length && models.length > 0 && (
                  <p className="text-xs text-amber-800">
                    Configure a frozen Fold 0 checkpoint to enable inference.
                  </p>
                )}
              </div>
            </div>
            <ProgressCard
              progress={progress}
              caseId={activeCaseId}
              isDone={uploadState === 'done'}
              error={error}
              uploadState={uploadState}
            />
          </section>
        ) : (
          <div className={CARD + ' px-4 sm:px-5 py-3 flex flex-wrap items-center justify-between gap-3 bg-surface-card'}>
            <div className="flex flex-wrap items-center gap-2.5 text-xs text-text-secondary">
              <CheckCircle2 className="w-4 h-4 text-risk-minimal shrink-0" />
              <span>
                <strong className="text-text-primary">{completed} of {jobsList.length}</strong> model predictions ready for{' '}
                <span className="font-mono font-semibold text-text-primary">{activeCaseId}</span>
              </span>
              {error && (
                <span className="text-red-700 font-medium">· {error}</span>
              )}
            </div>
            <button
              type="button"
              onClick={() => setShowInputDrawer(true)}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-brand-700 hover:text-brand-900 px-3 py-1.5 rounded-lg bg-brand-50 hover:bg-brand-100 border border-brand-200 transition-colors"
            >
              <Upload className="w-3.5 h-3.5" />
              Load another scan or demo
            </button>
          </div>
        )}

        {/* Model Switcher — always prominent above the viewer once a run starts */}
        {jobsList.length > 0 && (
          <ModelSwitcher
            batch={jobsList}
            jobs={jobs}
            models={models}
            adding={adding}
            selected={selected}
            onSelect={choose}
          />
        )}

        {/* Pending / Running placeholder for a selected model that hasn't finished yet */}
        {currentModel && !current?.result && batch && (
          <div className={CARD + ' p-6 flex items-start gap-3'} role="status">
            {current?.status === 'failed' ? (
              <AlertCircle className="w-5 h-5 text-risk-high shrink-0 mt-0.5" />
            ) : (
              <Loader2 className="w-5 h-5 text-brand-600 animate-spin shrink-0 mt-0.5" />
            )}
            <div>
              <h2 className="text-sm font-semibold text-text-primary">
                {currentModel.name} · <span className="font-normal text-text-tertiary">{currentModel.checkpoint}</span>
              </h2>
              <p className="mt-1 text-sm text-text-secondary">
                {current?.error ?? (
                  current?.status === 'running'
                    ? `Segmenting ${activeCaseId ?? 'this case'} in native MRI space…`
                    : 'Queued — waiting for the local inference worker.'
                )}
              </p>
            </div>
          </div>
        )}

        {/* PRIMARY WORKSTATION STAGE: Dark Viewer (priority) + Key Volume Breakdown */}
        {hasActiveResult && current?.result && currentModel && batch && currentId && (
          <>
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
              <div className="xl:col-span-8">
                <ViewerPanel
                  jobId={currentId}
                  caseKey={batch.id}
                  caseId={current.case_id}
                  model={currentModel}
                  result={current.result}
                  completed={completed}
                />
              </div>
              <div className="xl:col-span-4">
                <MetricsPanel
                  result={current.result}
                  model={currentModel}
                  caseId={current.case_id}
                  guide={guide}
                />
              </div>
            </div>

            {/* Prominent Navy Model-Agreement & Export Banner (brought forward from 56d27868) */}
            <ModelAgreementBanner
              key={currentId}
              jobId={currentId}
              runId={batch.id}
              caseId={current.case_id}
              activeModel={currentModel}
              completed={completed}
              models={models}
            />

            {/* DETAILED SCORES (below primary viewer + volumes): Reference Evaluation & Cross-Model Table */}
            <div className="space-y-6">
              <ReferencePanel result={current.result} model={currentModel} guide={guide} />
              <CrossModelComparisonTable
                batch={jobsList}
                jobs={jobs}
                models={models}
                selected={selected}
                onSelect={choose}
              />
            </div>
          </>
        )}

        {/* Plain-Language Glossary — available further down for first-time readers & researchers */}
        <MeasurementGlossary guide={guide} />
      </div>

      <footer className="border-t border-border-subtle mt-14 py-7 bg-surface-card">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-text-tertiary">
          <div>
            CranioVision · <span className="font-semibold text-text-secondary">Research use only</span> — not cleared for clinical diagnosis or surgical planning
          </div>
          <div className="font-mono">Fold 0 Corrected 5-Label Prototype · University of Moratuwa · 2026</div>
        </div>
      </footer>
    </main>
  );
}

// ============================================================================
// MODEL SWITCHER
// ============================================================================

function ModelSwitcher({
  batch, jobs, models, selected, adding, onSelect,
}: {
  batch: Batch['jobs'];
  jobs: Record<string, Job>;
  models: Model[];
  selected: string;
  adding: CorrectedModel[];
  onSelect: (model: CorrectedModel) => void;
}) {
  const results = models.map(model => ({
    model,
    job: jobs[batch.find(entry => entry.model === model.id)?.id ?? ''],
    submitted: batch.some(entry => entry.model === model.id) || adding.includes(model.id),
  }));

  return (
    <section className={CARD + ' p-4 sm:p-5'} aria-label="Choose model prediction">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h2 className="text-sm sm:text-base font-semibold text-text-primary tracking-tight">
            Model Predictions for This Scan
          </h2>
          <p className="text-xs text-text-tertiary">
            Click a model to synchronize the 3D surface, MRI slice overlay, volumes, reference scores, and NIfTI/PDF downloads.
          </p>
        </div>
        <span className="text-[11px] font-medium text-text-tertiary bg-surface-muted border border-border-subtle px-2.5 py-1 rounded-full">
          Fold 0 development checkpoints
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        {results.map(({ model, job, submitted }) => {
          const isSelected = model.id === selected;
          const isReady = job?.status === 'completed' && Boolean(job.result);
          const vols = job?.result ? computeCompositeVolumes(job.result.classes) : null;
          return (
            <button
              key={model.id}
              type="button"
              disabled={!model.available && job?.status !== 'completed'}
              aria-pressed={isSelected}
              onClick={() => onSelect(model.id)}
              title={job?.error || `View ${model.name} (${model.checkpoint})`}
              className={`rounded-card p-4 border text-left transition-all duration-150 ${
                isSelected
                  ? 'border-brand-600 bg-brand-50/90 ring-2 ring-brand-200 shadow-sm'
                  : 'border-border-subtle bg-surface-card hover:border-brand-300 hover:bg-surface-card-hover'
              } disabled:opacity-60 disabled:cursor-not-allowed`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <span className={`block text-sm font-semibold truncate ${isSelected ? 'text-brand-900' : 'text-text-primary'}`}>
                    {model.name}
                  </span>
                  <span className="block text-[11px] text-text-tertiary truncate mt-0.5">
                    {model.checkpoint}
                  </span>
                </div>
                {isSelected ? (
                  <span className="shrink-0 inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider bg-brand-600 text-white px-2 py-0.5 rounded-full">
                    <Eye className="w-3 h-3" />
                    Viewing
                  </span>
                ) : isReady ? (
                  <span className="shrink-0 inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider bg-emerald-50 text-emerald-800 border border-emerald-200 px-2 py-0.5 rounded-full">
                    <CheckCircle2 className="w-3 h-3" />
                    Ready
                  </span>
                ) : job?.status === 'running' ? (
                  <span className="shrink-0 inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider bg-brand-50 text-brand-700 border border-brand-200 px-2 py-0.5 rounded-full">
                    <Loader2 className="w-3 h-3 animate-spin" />
                    Running
                  </span>
                ) : job?.status === 'failed' ? (
                  <span className="shrink-0 text-[10px] font-semibold uppercase tracking-wider bg-red-50 text-red-800 border border-red-200 px-2 py-0.5 rounded-full">
                    Retry
                  </span>
                ) : submitted ? (
                  <span className="shrink-0 text-[10px] font-medium uppercase tracking-wider bg-surface-muted text-text-secondary px-2 py-0.5 rounded-full">
                    Queued
                  </span>
                ) : (
                  <span className="shrink-0 text-[10px] font-medium bg-surface-muted text-text-secondary border border-border-subtle px-2 py-0.5 rounded-full">
                    {model.available ? 'Run model' : 'Unavailable'}
                  </span>
                )}
              </div>

              {vols ? (
                <div className="mt-3 pt-2.5 border-t border-border-subtle/80 grid grid-cols-3 gap-2 text-xs">
                  <div>
                    <span className="block text-[10px] uppercase tracking-wider text-text-tertiary">WT</span>
                    <span className="font-mono font-semibold text-text-primary tabular-nums">
                      {vols.wt.toFixed(1)} mL
                    </span>
                  </div>
                  <div>
                    <span className="block text-[10px] uppercase tracking-wider text-text-tertiary">RC</span>
                    <span className="font-mono font-semibold text-text-primary tabular-nums">
                      {vols.rc.toFixed(1)} mL
                    </span>
                  </div>
                  <div title="Single-scan Macro-4 All-State Dice against the supplied reference annotation">
                    <span className="block text-[10px] uppercase tracking-wider text-text-tertiary">
                      {job.result?.macro4_dice !== undefined ? 'Dice (Ref)' : 'Ref Dice'}
                    </span>
                    <span className="font-mono font-semibold text-brand-700 tabular-nums">
                      {job.result?.macro4_dice !== undefined ? job.result.macro4_dice.toFixed(3) : '—'}
                    </span>
                  </div>
                </div>
              ) : (
                <p className="mt-2.5 text-xs text-text-tertiary">
                  {job?.error
                    ? <span className="text-red-700">{job.error}</span>
                    : job?.status === 'running'
                    ? 'Generating native-space mask…'
                    : submitted
                    ? 'Waiting in local queue…'
                    : model.available
                    ? 'Click to run on this saved scan'
                    : 'Checkpoint not configured'}
                </p>
              )}
            </button>
          );
        })}
      </div>
    </section>
  );
}

// ============================================================================
// DARK RADIOLOGY VIEWER (3D + NATIVE MRI SLICES + MODEL DIFFERENCES)
// ============================================================================

function ViewerPanel({
  jobId, caseKey, caseId, model, result, completed,
}: {
  jobId: string;
  caseKey: string;
  caseId: string;
  model: Model;
  result: Result;
  completed: number;
}) {
  const [view, setView] = useState<'3d' | 'slice' | 'difference'>('3d');
  const [show, setShow] = useState(true);
  const [opacity, setOpacity] = useState(0.65);
  const [axis, setAxis] = useState(2);
  const [slice, setSlice] = useState<number | null>(null);
  const [viewMode, setViewMode] = useState<'radiological' | 'anatomical'>('radiological');
  const [hiddenClasses, setHiddenClasses] = useState<Record<string, boolean>>({});

  // Reset per-compartment visibility & slice when switching to a brand-new case
  useEffect(() => {
    setHiddenClasses({});
    setSlice(null);
  }, [caseKey]);

  // If fewer than 2 models are ready while viewing differences, fall back to slices cleanly
  useEffect(() => {
    if (view === 'difference' && completed < 2) setView('slice');
  }, [view, completed]);

  const maxSlice = Math.max(0, (result.shape[axis] ?? 1) - 1);
  const index = Math.min(Math.max(0, slice ?? Math.floor(result.shape[axis] / 2)), maxSlice);
  const anyHidden = Object.values(hiddenClasses).some(Boolean);

  function toggleClassVisibility(code: string) {
    setHiddenClasses(prev => ({ ...prev, [code]: !prev[code] }));
  }

  // Order legend items consistently (ET, NETC, SNFH, RC)
  const orderedClasses = COMPARTMENT_ORDER
    .map(code => result.classes.find(item => item.code === code))
    .filter((item): item is Label => Boolean(item));
  const displayClasses = orderedClasses.length ? orderedClasses : result.classes;

  return (
    <section className={CARD + ' overflow-hidden'} aria-label="Native MRI and 3D segmentation viewer">
      {/* Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 sm:px-5 py-3 border-b border-border-subtle bg-surface-card">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-8 h-8 rounded-lg bg-brand-50 border border-brand-100 grid place-items-center shrink-0">
            <Brain className="w-4 h-4 text-brand-700" />
          </div>
          <div className="min-w-0">
            <h2 className="text-sm sm:text-base font-semibold tracking-tight text-text-primary truncate">
              {view === '3d' ? '3D Anatomical Viewer' : view === 'slice' ? 'Native T1c MRI Slices' : 'Cross-Model Disagreement View'}
            </h2>
            <p className="text-xs text-text-tertiary truncate">
              <span className="font-semibold text-brand-700">{model.name}</span> · <span className="font-mono">{caseId}</span> · Native MRI space
            </p>
          </div>
        </div>

        {/* Mode Segmented Control + Viewer Toggles */}
        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="Viewer display mode"
            className="inline-flex rounded-lg bg-surface-muted p-0.5 border border-border-subtle"
          >
            <button
              type="button"
              aria-pressed={view === '3d'}
              onClick={() => setView('3d')}
              className={`px-2.5 py-1 text-xs font-semibold rounded-md transition-colors ${
                view === '3d'
                  ? 'bg-surface-card text-brand-700 shadow-sm'
                  : 'text-text-secondary hover:text-text-primary'
              }`}
            >
              Patient 3D
            </button>
            <button
              type="button"
              aria-pressed={view === 'slice'}
              onClick={() => setView('slice')}
              className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-semibold rounded-md transition-colors ${
                view === 'slice'
                  ? 'bg-surface-card text-brand-700 shadow-sm'
                  : 'text-text-secondary hover:text-text-primary'
              }`}
            >
              <ScanLine className="w-3.5 h-3.5" />
              MRI Slices
            </button>
            {completed >= 2 && (
              <button
                type="button"
                aria-pressed={view === 'difference'}
                onClick={() => setView('difference')}
                className={`px-2.5 py-1 text-xs font-semibold rounded-md transition-colors ${
                  view === 'difference'
                    ? 'bg-pink-600 text-white shadow-sm'
                    : 'text-text-secondary hover:text-pink-800'
                }`}
              >
                Model differences
              </button>
            )}
          </div>

          {view === '3d' && (
            <button
              type="button"
              onClick={() => setViewMode(viewMode === 'radiological' ? 'anatomical' : 'radiological')}
              title="Toggle between standard clinical Radiological convention (patient R on viewer left) and Anatomical mirror view."
              className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1.5 rounded-lg border border-border-default bg-surface-card text-text-secondary hover:border-brand-300 hover:text-text-primary capitalize transition-colors"
            >
              <Eye className="w-3.5 h-3.5" />
              {viewMode}
            </button>
          )}

          {view !== 'difference' && (
            <label
              className={`inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1.5 rounded-lg border cursor-pointer transition-colors ${
                show
                  ? 'bg-brand-50 text-brand-800 border-brand-200'
                  : 'bg-surface-card text-text-tertiary border-border-default hover:border-border-strong'
              }`}
            >
              <input
                type="checkbox"
                className="accent-brand-600"
                checked={show}
                onChange={event => setShow(event.target.checked)}
              />
              Segmentation
            </label>
          )}
        </div>
      </div>

      {/* Dark Radiology Canvas Stage */}
      <div
        className="h-[420px] sm:h-[510px] relative"
        style={{ background: 'radial-gradient(ellipse at center, #141d2e 0%, #090e17 100%)' }}
      >
        {view === '3d' ? (
          <Brain3DViewer
            jobId={jobId}
            correctedCaseKey={caseKey}
            modelName={model.id}
            showSegmentation={show}
            showHeatmap={false}
            segmentationOpacity={opacity}
            heatmapOpacity={0}
            viewMode={viewMode}
            viewSpace="native"
            classLabels={COMPARTMENT_VIEWER_LABELS}
            hiddenClasses={hiddenClasses}
          />
        ) : (
          <div className="w-full h-full flex items-center justify-center p-2">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              className="w-full h-full object-contain"
              src={`/api/jobs/${jobId}/slice?axis=${axis}&index=${index}&overlay=${show}&opacity=${opacity}&disagreement=${view === 'difference'}&models=${completed}`}
              alt={
                view === 'difference'
                  ? `Native T1c MRI slice highlighting disagreement across ${completed} completed models`
                  : `Native T1c MRI slice ${index + 1} of ${result.shape[axis]} with ${model.name} segmentation overlay`
              }
            />
            <div className="absolute top-3 left-3 bg-slate-950/75 backdrop-blur-sm border border-white/15 rounded-md px-2.5 py-1 text-[11px] font-mono text-slate-100">
              {planeNameForAxis(result.orientation, axis)} · Slice {index + 1}/{result.shape[axis]}
            </div>
            <div className="absolute top-3 right-3 bg-slate-950/75 backdrop-blur-sm border border-white/15 rounded-md px-2.5 py-1 text-[11px] text-slate-200">
              {view === 'difference' ? `${completed} models compared` : `T1c · ${model.name}`}
            </div>
          </div>
        )}
      </div>

      {/* Consistent Segmentation Legend Strip (interactive compartment visibility in 3D mode) */}
      <div className="px-4 sm:px-5 py-2.5 border-b border-border-subtle bg-surface-card-hover flex flex-wrap items-center justify-between gap-2.5">
        {view === 'difference' ? (
          <div className="flex items-center gap-2 text-xs text-pink-900">
            <span className="w-3 h-3 rounded-sm bg-pink-400 ring-1 ring-pink-700/30 shrink-0" />
            <span>
              <strong>Pink highlight</strong> marks voxels where the {completed} completed models assign different tissue labels.
            </span>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-[11px] font-semibold text-text-tertiary uppercase tracking-wider mr-0.5">
              4 Colored Compartments:
            </span>
            {displayClasses.map(label => {
              const desc = CLINICAL_REGIONS[label.code as CompartmentCode];
              const isHidden = Boolean(hiddenClasses[label.code]);
              const isInteractive = view === '3d' && show;
              const chipBody = (
                <>
                  <span
                    className="w-2.5 h-2.5 rounded-sm ring-1 ring-slate-900/25 shrink-0"
                    style={{ backgroundColor: label.color }}
                  />
                  <span className="font-medium text-text-primary">{desc?.shortName ?? label.name}</span>
                  <span className="font-mono text-[10px] font-semibold text-text-secondary bg-surface-muted px-1 py-0.2 rounded">
                    {label.code}
                  </span>
                  {isInteractive && (
                    isHidden
                      ? <EyeOff className="w-3 h-3 text-text-muted" />
                      : <Eye className="w-3 h-3 text-text-tertiary" />
                  )}
                </>
              );
              return isInteractive ? (
                <button
                  key={label.code}
                  type="button"
                  aria-pressed={!isHidden}
                  onClick={() => toggleClassVisibility(label.code)}
                  title={`Click to ${isHidden ? 'show' : 'hide'} ${desc?.clinicalName ?? label.name} (${label.code}) in the 3D viewer`}
                  className={`inline-flex items-center gap-1.5 px-2 py-1 rounded-md border transition-colors ${
                    isHidden
                      ? 'bg-surface-muted/70 border-border-subtle opacity-55 line-through'
                      : 'bg-surface-card border-border-subtle hover:border-brand-300'
                  }`}
                >
                  {chipBody}
                </button>
              ) : (
                <span
                  key={label.code}
                  className="inline-flex items-center gap-1.5 px-2 py-1 rounded-md bg-surface-card border border-border-subtle"
                >
                  {chipBody}
                </span>
              );
            })}
            {view === '3d' && anyHidden && (
              <button
                type="button"
                onClick={() => setHiddenClasses({})}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-brand-700 hover:underline ml-1"
              >
                <RotateCcw className="w-3 h-3" /> Show all
              </button>
            )}
          </div>
        )}
      </div>

      {/* Persistent Orientation Caption (3D mode, brought forward from 56d27868) */}
      {view === '3d' && (
        <div className="px-4 sm:px-5 py-2 border-b border-border-subtle bg-surface-card flex flex-wrap items-center justify-between gap-2 text-xs text-text-secondary">
          <div className="flex items-center gap-2 flex-wrap">
            <span
              className="inline-flex items-center justify-center w-5 h-5 rounded font-bold text-white text-[11px]"
              style={{ backgroundColor: '#EF4444' }}
              aria-hidden="true"
            >
              R
            </span>
            <span
              className="inline-flex items-center justify-center w-5 h-5 rounded font-bold text-white text-[11px]"
              style={{ backgroundColor: '#3B82F6' }}
              aria-hidden="true"
            >
              L
            </span>
            {viewMode === 'radiological' ? (
              <span>
                <strong className="font-semibold text-text-primary">Radiological convention</strong> — patient&apos;s right (R) appears on viewer&apos;s left in a frontal view.
              </span>
            ) : (
              <span>
                <strong className="font-semibold text-text-primary">Anatomical view</strong> — patient&apos;s right (R) appears on viewer&apos;s right.
              </span>
            )}
          </div>
          <span className="text-[11px] text-text-tertiary">Click any compartment chip above to isolate in 3D</span>
        </div>
      )}

      {/* Footer Controls: Opacity with live %, plus Plane + Stepper + Slice slider in 2D modes */}
      <div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-3 px-4 sm:px-5 py-3 bg-surface-card">
        <label className={`flex items-center gap-2.5 text-xs font-medium text-text-secondary ${view !== 'difference' && !show ? 'opacity-50' : ''}`}>
          <span>{view === 'difference' ? 'Highlight opacity' : 'Overlay opacity'}</span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={opacity}
            disabled={view !== 'difference' && !show}
            className="accent-brand-600 w-24 sm:w-28"
            onChange={event => setOpacity(Number(event.target.value))}
          />
          <span className="font-mono tabular-nums text-text-primary w-9 text-right">
            {Math.round(opacity * 100)}%
          </span>
        </label>

        {view !== '3d' && (
          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-2 text-xs font-medium text-text-secondary">
              <span>Plane</span>
              <select
                className="border border-border-default rounded-lg px-2.5 py-1 text-xs bg-surface-card text-text-primary font-medium"
                value={axis}
                onChange={event => { setAxis(Number(event.target.value)); setSlice(null); }}
              >
                {result.orientation.map((_, dimension) => (
                  <option key={dimension} value={dimension}>
                    {planeNameForAxis(result.orientation, dimension)}
                  </option>
                ))}
              </select>
            </label>

            <div className="flex items-center gap-1.5 text-xs font-medium text-text-secondary">
              <button
                type="button"
                aria-label="Previous slice"
                disabled={index <= 0}
                onClick={() => setSlice(Math.max(0, index - 1))}
                className="p-1 rounded-md border border-border-default hover:bg-surface-muted disabled:opacity-40"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <label className="flex items-center gap-2">
                <span className="sr-only">Slice index</span>
                <input
                  type="range"
                  min={0}
                  max={maxSlice}
                  value={index}
                  className="accent-brand-600 w-24 sm:w-32"
                  onChange={event => setSlice(Number(event.target.value))}
                />
                <span className="font-mono tabular-nums text-text-primary whitespace-nowrap">
                  {index + 1} / {result.shape[axis]}
                </span>
              </label>
              <button
                type="button"
                aria-label="Next slice"
                disabled={index >= maxSlice}
                onClick={() => setSlice(Math.min(maxSlice, index + 1))}
                className="p-1 rounded-md border border-border-default hover:bg-surface-muted disabled:opacity-40"
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

// ============================================================================
// COMPACT VOLUME BREAKDOWN (4 COLORED COMPARTMENTS DISTINCT FROM TC & WT)
// ============================================================================

function MetricsPanel({
  result, model, caseId, guide,
}: {
  result: Result;
  model: Model;
  caseId: string;
  guide?: Guide;
}) {
  const vols = computeCompositeVolumes(result.classes);
  const orderedCompartments = COMPARTMENT_ORDER
    .map(code => result.classes.find(item => item.code === code))
    .filter((item): item is Label => Boolean(item));
  const displayCompartments = orderedCompartments.length ? orderedCompartments : result.classes;

  return (
    <section className={CARD + ' p-5 space-y-5'} aria-label="Predicted volume breakdown">
      {/* Header */}
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-8 h-8 rounded-lg bg-brand-50 border border-brand-100 grid place-items-center shrink-0">
            <Activity className="w-4 h-4 text-brand-700" />
          </div>
          <div className="min-w-0">
            <h2 className="font-semibold text-base tracking-tight text-text-primary">
              Volume Breakdown
            </h2>
            <p className="text-xs text-text-tertiary truncate">
              <strong className="text-brand-700">{model.name}</strong> · {result.device.toUpperCase()}
            </p>
          </div>
        </div>
        <span className="shrink-0 text-[11px] font-mono text-text-secondary bg-surface-muted border border-border-subtle px-2 py-0.5 rounded-md">
          mL (1 mL = 1 cm³)
        </span>
      </div>

      {/* SECTION 1: Four Colored Compartments (mutually exclusive) */}
      <div>
        <div className="flex items-center justify-between gap-2 mb-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-text-secondary">
            4 Colored Compartments
          </h3>
          <span className="text-[11px] text-text-tertiary">Non-overlapping · shown in viewer</span>
        </div>
        <dl className="divide-y divide-border-subtle border border-border-subtle rounded-lg px-3.5 bg-surface-card">
          {displayCompartments.map(label => {
            const desc = CLINICAL_REGIONS[label.code as CompartmentCode];
            const plain = guide?.regions[label.code]?.[1] ?? desc?.plainDescription ?? '';
            const barPct = label.volume_ml > 0
              ? Math.max(4, Math.min(100, (label.volume_ml / vols.maxCompartment) * 100))
              : 0;
            return (
              <div key={label.code} className="py-3 space-y-1.5">
                <div className="flex items-start justify-between gap-2">
                  <dt className="min-w-0">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span
                        className="w-3 h-3 rounded-sm ring-1 ring-slate-900/25 shrink-0"
                        style={{ backgroundColor: label.color }}
                        aria-hidden="true"
                      />
                      <span className="text-xs font-semibold text-text-primary">
                        {desc?.clinicalName ?? label.name} ({label.code})
                      </span>
                    </div>
                    {plain && (
                      <p className="mt-1 text-[11px] leading-snug text-text-tertiary">
                        {plain}
                      </p>
                    )}
                  </dt>
                  <dd className="text-sm font-mono font-semibold tabular-nums text-text-primary whitespace-nowrap">
                    {label.volume_ml.toFixed(2)} mL
                  </dd>
                </div>
                <div className="h-1.5 w-full rounded-full bg-surface-muted overflow-hidden">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${barPct}%`,
                      backgroundColor: label.color,
                    }}
                  />
                </div>
              </div>
            );
          })}
        </dl>
      </div>

      {/* SECTION 2: Combined Tumor Regions (visually distinct derived sums — NOT colored separately) */}
      <div className="rounded-lg border border-dashed border-brand-300 bg-brand-50/50 p-3.5 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-brand-900">
            Combined Tumor Regions
          </h3>
          <span className="text-[10px] font-medium text-brand-700 bg-white border border-brand-200 px-1.5 py-0.5 rounded">
            Derived sums · exclude RC
          </span>
        </div>
        <dl className="space-y-2.5">
          {COMPOSITE_ORDER.map(code => {
            const desc = CLINICAL_REGIONS[code];
            const ml = code === 'TC' ? vols.tc : vols.wt;
            const plain = guide?.regions[code]?.[1] ?? desc.plainDescription;
            return (
              <div key={code} className="rounded-md bg-white/90 border border-brand-100 px-3 py-2">
                <div className="flex items-baseline justify-between gap-2">
                  <dt className="text-xs font-semibold text-text-primary">
                    {desc.clinicalName} ({code})
                  </dt>
                  <dd className="text-sm font-mono font-bold tabular-nums text-brand-900 whitespace-nowrap">
                    {ml.toFixed(2)} mL
                  </dd>
                </div>
                <div className="mt-1 flex flex-wrap items-center gap-1">
                  {desc.components?.map((comp, idx) => (
                    <span key={comp} className="inline-flex items-center gap-1 text-[10px] font-mono text-text-secondary">
                      {idx > 0 && <span className="text-text-muted">+</span>}
                      <span
                        className="w-2 h-2 rounded-full ring-1 ring-slate-900/20"
                        style={{ backgroundColor: CLINICAL_REGIONS[comp].color }}
                      />
                      {comp}
                    </span>
                  ))}
                </div>
                <p className="mt-1 text-[11px] leading-snug text-text-tertiary">{plain}</p>
              </div>
            );
          })}
        </dl>
        <p className="text-[11px] text-text-tertiary leading-snug">
          Combined regions overlap their colored compartments — do not add them together.
        </p>
      </div>

      {/* Compact Native Scan Metadata */}
      <div className="pt-3 border-t border-border-subtle text-[11px] text-text-tertiary space-y-1">
        <div className="flex justify-between gap-2">
          <span>Case ID</span>
          <span className="font-mono text-text-secondary truncate">{caseId}</span>
        </div>
        <div className="flex justify-between gap-2">
          <span>Native grid</span>
          <span className="font-mono tabular-nums text-text-secondary">
            {result.shape.join(' × ')} voxels ({result.orientation.join('')})
          </span>
        </div>
        {result.spacing_mm && (
          <div className="flex justify-between gap-2">
            <span>Voxel spacing</span>
            <span className="font-mono tabular-nums text-text-secondary">
              {result.spacing_mm.map(value => value.toFixed(2)).join(' × ')} mm
            </span>
          </div>
        )}
      </div>
    </section>
  );
}

// ============================================================================
// PROMINENT MODEL-AGREEMENT BANNER + SYNCHRONIZED DOWNLOADS (FROM 56d27868)
// ============================================================================

function ModelAgreementBanner({
  jobId, runId, caseId, activeModel, completed, models,
}: {
  jobId: string;
  runId: string;
  caseId: string;
  activeModel: Model;
  completed: number;
  models: Model[];
}) {
  const [rows, setRows] = useState<Agreement[]>([]);
  const [summary, setSummary] = useState<RunAgreement>();
  const [agreementError, setAgreementError] = useState(false);

  useEffect(() => {
    let active = true;
    if (completed < 2) {
      setRows([]);
      setSummary(undefined);
      return;
    }
    setAgreementError(false);
    Promise.all([
      api<Agreement[]>('/jobs/' + jobId + '/agreement'),
      api<RunAgreement>('/runs/' + runId + '/agreement'),
    ])
      .then(([pairs, agreement]) => {
        if (active) {
          setRows(pairs);
          setSummary(agreement);
        }
      })
      .catch(() => {
        if (active) {
          setRows([]);
          setSummary(undefined);
          setAgreementError(true);
        }
      });
    return () => { active = false; };
  }, [jobId, runId, completed]);

  return (
    <section
      aria-label="Cross-model agreement and exports"
      className="relative rounded-card p-5 sm:p-7 text-white overflow-hidden shadow-lg"
      style={{ background: 'linear-gradient(135deg, #0b2545 0%, #163a70 55%, #1d4ed8 100%)' }}
    >
      <div
        className="absolute -top-24 -right-24 w-64 h-64 rounded-full opacity-20 pointer-events-none"
        style={{ background: 'radial-gradient(circle, #60A5FA 0%, transparent 70%)' }}
      />

      <div className="relative grid gap-6 lg:grid-cols-[minmax(200px,0.9fr)_minmax(0,1.5fr)_auto] items-center">
        {/* Left: Primary Predicted-Region Consensus + Secondary Whole-Scan */}
        <div>
          <span className="inline-block text-[10px] font-semibold uppercase tracking-wider text-blue-200 bg-white/10 border border-white/15 px-2 py-0.5 rounded-full">
            Cross-Model Agreement
          </span>
          {summary ? (
            <dl className="mt-3 space-y-3">
              <div>
                <dt className="text-xs text-blue-100">Predicted regions (foreground consensus)</dt>
                <dd className="text-3xl sm:text-4xl font-bold tabular-nums tracking-tight leading-none mt-1">
                  {summary.foreground_agreement === null
                    ? 'All masks empty'
                    : `${(summary.foreground_agreement * 100).toFixed(1)}%`}
                </dd>
              </div>
              <div className="border-t border-white/20 pt-2.5">
                <dt className="text-xs text-blue-200/90">Whole scan (mostly background)</dt>
                <dd className="text-lg font-semibold tabular-nums text-white/90">
                  {(summary.whole_volume_agreement * 100).toFixed(2)}%
                </dd>
              </div>
            </dl>
          ) : (
            <p className="mt-3 text-sm text-blue-100">
              {completed < 2
                ? 'Run at least two models on this scan to measure cross-model consensus.'
                : agreementError
                ? 'Model agreement could not be loaded.'
                : 'Calculating agreement across completed models…'}
            </p>
          )}
        </div>

        {/* Center: Pairwise Agreement for Selected Model + Clinical Caveat */}
        <div className="space-y-3 text-sm">
          {summary && (
            <p className="text-blue-50 leading-relaxed">
              Share of voxels given the exact same label by all{' '}
              <strong className="text-white">{summary.model_count} completed models</strong> on{' '}
              <span className="font-mono text-white">{caseId}</span>. Switch to{' '}
              <strong className="text-white">Model differences</strong> in the viewer above to inspect boundary disagreements in pink.
            </p>
          )}
          {rows.length > 0 && (
            <div className="rounded-lg bg-slate-950/25 border border-white/15 px-3.5 py-2.5 space-y-1.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-blue-200">
                Pairwise foreground agreement with {activeModel.name}
              </div>
              <dl className="space-y-1">
                {rows.map(row => (
                  <div key={row.model} className="flex items-center justify-between gap-3 text-xs sm:text-sm">
                    <dt className="text-blue-100">
                      vs. {models.find(item => item.id === row.model)?.name ?? row.model}
                    </dt>
                    <dd className="font-mono font-semibold tabular-nums text-white">
                      {row.foreground_agreement === null
                        ? 'Both masks empty'
                        : `${(100 * row.foreground_agreement).toFixed(1)}%`}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          )}
          <div className="space-y-1 text-xs text-blue-100/90">
            <p className="flex items-start gap-1.5">
              <Info className="w-3.5 h-3.5 shrink-0 mt-0.5 text-blue-200" />
              <span>
                Agreement measures whether models <em>agree</em>, not whether they are <em>correct</em> — it is not an accuracy score.
              </span>
            </p>
            <p className="flex items-start gap-1.5 text-blue-200/80">
              <Info className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span>
                Research use only. Grad-CAM/XAI, ensembling, and atlas-based risk assessment are not included for these checkpoints.
              </span>
            </p>
          </div>
        </div>

        {/* Right: Synchronized Downloads clearly labeled with Active Model */}
        <div className="flex flex-col gap-2.5 lg:items-end">
          <div className="text-[11px] text-blue-100 lg:text-right">
            Export active prediction: <strong className="text-white">{activeModel.name}</strong>
          </div>
          <div className="flex flex-wrap gap-2 lg:justify-end">
            <a
              className="inline-flex items-center justify-center gap-2 bg-white text-brand-navy hover:bg-brand-50 rounded-lg px-4 py-2.5 text-sm font-semibold shadow-md transition-colors"
              href={`/api/jobs/${jobId}/report`}
            >
              <FileText className="w-4 h-4 shrink-0" />
              Download Research PDF
            </a>
            <ResearchPdfPreview key={jobId} reportUrl={`/api/jobs/${jobId}/report`} model={activeModel.name} />
          </div>
          <a
            className="inline-flex items-center justify-center gap-2 bg-white/10 hover:bg-white/20 border border-white/30 text-white rounded-lg px-4 py-2 text-sm font-medium transition-colors"
            href={`/api/jobs/${jobId}/prediction`}
          >
            <Download className="w-4 h-4 shrink-0" />
            Download NIfTI Mask (.nii.gz)
          </a>
        </div>
      </div>
    </section>
  );
}

// ============================================================================
// DETAILED REFERENCE ANNOTATION COMPARISON (REQUIRES REFERENCE MASK)
// ============================================================================

function ReferencePanel({
  result, model, guide,
}: {
  result: Result;
  model: Model;
  guide?: Guide;
}) {
  const hasRef = Boolean(result.reference_dice);

  function renderRows(codes: RegionCode[]) {
    return codes
      .filter(code => result.reference_dice && code in result.reference_dice)
      .map(code => {
        const dice = result.reference_dice![code];
        const detail = result.reference_regions?.[code];
        const status = classifyRegionStatus(detail);
        const desc = CLINICAL_REGIONS[code];
        const labelText = guide?.regions[code]?.[0] ?? desc.clinicalName;
        return (
          <tr key={code} className="border-b border-border-subtle last:border-b-0 hover:bg-surface-card-hover/60">
            <th scope="row" className="py-2.5 px-3 font-medium text-text-primary text-left">
              <div className="flex items-center gap-2 flex-wrap">
                {desc.kind === 'compartment' ? (
                  <span
                    className="w-2.5 h-2.5 rounded-sm ring-1 ring-slate-900/25 shrink-0"
                    style={{ backgroundColor: desc.color }}
                    aria-hidden="true"
                  />
                ) : (
                  <span className="text-[10px] font-mono font-semibold text-brand-700 bg-brand-50 border border-brand-200 px-1.5 py-0.5 rounded">
                    {desc.components?.join('+')}
                  </span>
                )}
                <span>{labelText} ({code})</span>
              </div>
            </th>
            <td className="py-2.5 px-3 font-mono font-semibold tabular-nums text-text-primary whitespace-nowrap">
              {dice.toFixed(3)}
            </td>
            <td className="py-2.5 px-3 font-mono tabular-nums text-text-secondary whitespace-nowrap">
              {detail?.hd95_mm !== null && detail?.hd95_mm !== undefined
                ? `${detail.hd95_mm.toFixed(2)} mm`
                : '—'}
            </td>
            <td className="py-2.5 px-3">
              <span
                title={status.explanation}
                className={`inline-flex items-center text-[11px] font-medium px-2 py-0.5 rounded-full border whitespace-nowrap ${status.badgeClass}`}
              >
                {status.label}
              </span>
            </td>
          </tr>
        );
      });
  }

  return (
    <section className={CARD + ' p-5 space-y-4'} aria-label="Reference annotation comparison">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <h2 className="text-base font-semibold tracking-tight text-text-primary">
              Reference Annotation Comparison
            </h2>
            <span className="inline-flex items-center text-[11px] font-semibold text-brand-800 bg-brand-50 border border-brand-200 px-2 py-0.5 rounded-full">
              Requires reference annotation
            </span>
          </div>
          <p className="text-xs text-text-tertiary mt-1">
            Single-scan overlap (Dice) and 95th-percentile boundary distance (HD95 in mm) for{' '}
            <strong className="text-text-secondary">{model.name}</strong> against the case&apos;s supplied reference mask.
          </p>
        </div>

        {hasRef && result.macro4_dice !== undefined && (
          <div className="rounded-lg bg-brand-50 border border-brand-200 px-3.5 py-2 text-right">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-brand-700">
              Macro-4 All-State Dice (this scan)
            </div>
            <div className="text-xl font-mono font-bold tabular-nums text-brand-900">
              {result.macro4_dice.toFixed(3)}
            </div>
          </div>
        )}
      </div>

      {!hasRef ? (
        <div className="rounded-lg bg-surface-muted/70 border border-border-subtle p-4 text-sm text-text-secondary">
          {result.reference_error || (
            <>
              <strong>No reference annotation was supplied for this scan.</strong> Upload an optional{' '}
              <span className="font-mono text-xs">*-seg.nii.gz</span> reference mask (or run a Fold 0 demo case) to compute Dice overlap and HD95 boundary distance (mm).
            </>
          )}
        </div>
      ) : (
        <>
          <div className="overflow-x-auto rounded-lg border border-border-subtle">
            <table className="w-full text-xs sm:text-sm text-left">
              <thead className="bg-surface-muted text-text-secondary text-xs">
                <tr className="border-b border-border-subtle">
                  <th scope="col" className="py-2.5 px-3 font-semibold">Region</th>
                  <th scope="col" className="py-2.5 px-3 font-semibold whitespace-nowrap">Dice overlap</th>
                  <th scope="col" className="py-2.5 px-3 font-semibold whitespace-nowrap">HD95 boundary distance (mm)</th>
                  <th scope="col" className="py-2.5 px-3 font-semibold">Region status</th>
                </tr>
              </thead>
              <tbody>
                <tr className="bg-surface-card-hover border-b border-border-subtle">
                  <td colSpan={4} className="py-1.5 px-3 text-[11px] font-semibold uppercase tracking-wider text-text-tertiary">
                    Primary Macro-4 Regions (averaged into Macro-4 All-State Dice)
                  </td>
                </tr>
                {renderRows(MACRO4_ORDER)}
                <tr className="bg-surface-card-hover border-y border-border-subtle">
                  <td colSpan={4} className="py-1.5 px-3 text-[11px] font-semibold uppercase tracking-wider text-text-tertiary">
                    Atomic Component Subregions (reported separately)
                  </td>
                </tr>
                {renderRows(ATOMIC_EXTRA_ORDER)}
              </tbody>
            </table>
          </div>

          <div className="rounded-lg bg-sky-50/70 border border-sky-200 px-3.5 py-2.5 flex items-start gap-2.5 text-xs text-sky-950">
            <Info className="w-4 h-4 text-sky-700 shrink-0 mt-0.5" />
            <div className="space-y-1 leading-relaxed">
              <p>
                <strong>Why can an empty region score Dice 1.000?</strong> Under BraTS All-State scoring, if neither the reference annotation nor the model marks a region (<em>Both empty</em>), correctly predicting absence earns <strong>Dice 1.000</strong>.
              </p>
              <p className="text-sky-900">
                <strong>HD95 boundary distance (mm)</strong> requires surfaces in both masks and is unavailable (<strong>—</strong>) whenever either mask is empty. Scores here describe <strong>this single scan only</strong>, not expected accuracy on unseen patients.
              </p>
            </div>
          </div>
        </>
      )}
    </section>
  );
}

// ============================================================================
// SAME-CASE CROSS-MODEL COMPARISON TABLE (DETAILED VIEW BELOW WORKSPACE)
// ============================================================================

function CrossModelComparisonTable({
  batch, jobs, models, selected, onSelect,
}: {
  batch: Batch['jobs'];
  jobs: Record<string, Job>;
  models: Model[];
  selected: string;
  onSelect: (model: CorrectedModel) => void;
}) {
  const completed = models
    .map(model => ({
      model,
      job: jobs[batch.find(entry => entry.model === model.id)?.id ?? ''],
    }))
    .filter(item => item.job?.status === 'completed' && Boolean(item.job.result));

  if (completed.length < 2) return null;

  const hasRef = completed.some(item => item.job?.result?.macro4_dice !== undefined);

  return (
    <section className={CARD + ' p-5'} aria-label="Same-case cross-model comparison">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h2 className="text-base font-semibold tracking-tight text-text-primary">
            Same-Case Model Comparison
          </h2>
          <p className="text-xs text-text-tertiary">
            Side-by-side volumes (mL) and reference overlap across completed models. Click any model header to switch the active view.
          </p>
        </div>
      </div>

      <div className="overflow-x-auto rounded-lg border border-border-subtle">
        <table className="w-full text-left text-xs sm:text-sm whitespace-nowrap">
          <thead className="bg-surface-muted border-b border-border-subtle">
            <tr>
              <th scope="col" className="py-2.5 px-3 font-semibold text-text-secondary">Measurement</th>
              {completed.map(({ model }) => (
                <th
                  key={model.id}
                  scope="col"
                  className={`py-2.5 px-3 font-semibold ${
                    model.id === selected ? 'bg-brand-50 text-brand-800' : 'text-text-primary'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelect(model.id)}
                    className="hover:underline text-left"
                  >
                    {model.name} {model.id === selected && '· Viewing'}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-border-subtle">
            {hasRef && (
              <tr className="bg-brand-50/30">
                <th scope="row" className="py-2.5 px-3 font-semibold text-text-primary">
                  Macro-4 All-State Dice <span className="text-[11px] font-normal text-text-tertiary">(requires reference)</span>
                </th>
                {completed.map(({ model, job }) => (
                  <td
                    key={model.id}
                    className={`py-2.5 px-3 font-mono font-semibold tabular-nums ${
                      model.id === selected ? 'bg-brand-50 text-brand-900' : 'text-text-primary'
                    }`}
                  >
                    {job?.result?.macro4_dice !== undefined ? job.result.macro4_dice.toFixed(3) : '—'}
                  </td>
                ))}
              </tr>
            )}
            {COMPOSITE_ORDER.map(code => (
              <tr key={code}>
                <th scope="row" className="py-2 px-3 font-medium text-text-primary">
                  {CLINICAL_REGIONS[code].clinicalName} ({code}) · derived (mL)
                </th>
                {completed.map(({ model, job }) => {
                  const vols = job?.result ? computeCompositeVolumes(job.result.classes) : null;
                  const val = vols ? (code === 'TC' ? vols.tc : vols.wt) : null;
                  return (
                    <td
                      key={model.id}
                      className={`py-2 px-3 font-mono tabular-nums ${
                        model.id === selected ? 'bg-brand-50 font-semibold text-brand-900' : 'text-text-secondary'
                      }`}
                    >
                      {val !== null ? `${val.toFixed(2)} mL` : '—'}
                    </td>
                  );
                })}
              </tr>
            ))}
            {COMPARTMENT_ORDER.map(code => {
              const desc = CLINICAL_REGIONS[code];
              return (
                <tr key={code}>
                  <th scope="row" className="py-2 px-3 font-medium text-text-secondary">
                    <span className="inline-flex items-center gap-2">
                      <span
                        className="w-2.5 h-2.5 rounded-sm ring-1 ring-slate-900/25 shrink-0"
                        style={{ backgroundColor: desc.color }}
                      />
                      <span>{desc.clinicalName} ({code}) · mL</span>
                    </span>
                  </th>
                  {completed.map(({ model, job }) => {
                    const entry = job?.result?.classes.find(label => label.code === code);
                    return (
                      <td
                        key={model.id}
                        className={`py-2 px-3 font-mono tabular-nums ${
                          model.id === selected ? 'bg-brand-50 font-semibold text-brand-900' : 'text-text-secondary'
                        }`}
                      >
                        {entry !== undefined ? `${entry.volume_ml.toFixed(2)} mL` : '—'}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

// ============================================================================
// PLAIN-LANGUAGE GLOSSARY (AVAILABLE FURTHER DOWN)
// ============================================================================

function MeasurementGlossary({ guide }: { guide?: Guide }) {
  const terms = guide?.terms ?? {};
  return (
    <section className={CARD + ' p-5 sm:p-6 space-y-5'} id="measurement-glossary" aria-label="Measurement and MRI glossary">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-brand-50 border border-brand-100 grid place-items-center">
            <BookOpen className="w-4 h-4 text-brand-700" />
          </div>
          <div>
            <h2 className="text-base font-semibold tracking-tight text-text-primary">
              Measurement &amp; MRI Glossary
            </h2>
            <p className="text-xs text-text-tertiary">
              Plain-language guide to post-treatment glioma MRI compartments, combined regions, and evaluation metrics.
            </p>
          </div>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Left: Colored Compartments + Combined Regions */}
        <div className="space-y-4">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-text-tertiary mb-2.5">
              Four Colored Compartments (Mutually Exclusive)
            </h3>
            <dl className="space-y-2.5">
              {COMPARTMENT_ORDER.map(code => {
                const desc = CLINICAL_REGIONS[code];
                const meaning = guide?.regions[code]?.[1] ?? desc.plainDescription;
                return (
                  <div key={code} className="rounded-lg border border-border-subtle bg-surface-card-hover/60 px-3.5 py-2.5">
                    <dt className="text-sm font-semibold text-text-primary flex items-center gap-2">
                      <span
                        className="w-3 h-3 rounded-sm ring-1 ring-slate-900/25 shrink-0"
                        style={{ backgroundColor: desc.color }}
                      />
                      <span>{desc.clinicalName} ({code})</span>
                    </dt>
                    <dd className="mt-1 text-xs sm:text-sm text-text-secondary leading-relaxed">{meaning}</dd>
                  </div>
                );
              })}
            </dl>
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-text-tertiary mb-2.5">
              Two Combined Tumor Regions (Derived Sums — Exclude RC)
            </h3>
            <dl className="space-y-2.5">
              {COMPOSITE_ORDER.map(code => {
                const desc = CLINICAL_REGIONS[code];
                const meaning = guide?.regions[code]?.[1] ?? desc.plainDescription;
                return (
                  <div key={code} className="rounded-lg border border-dashed border-brand-300 bg-brand-50/40 px-3.5 py-2.5">
                    <dt className="text-sm font-semibold text-text-primary flex items-center gap-2 flex-wrap">
                      <span>{desc.clinicalName} ({code})</span>
                      <span className="text-[11px] font-mono font-medium text-brand-700 bg-white border border-brand-200 px-1.5 py-0.5 rounded">
                        {desc.components?.join(' + ')}
                      </span>
                    </dt>
                    <dd className="mt-1 text-xs sm:text-sm text-text-secondary leading-relaxed">{meaning}</dd>
                  </div>
                );
              })}
            </dl>
          </div>
        </div>

        {/* Right: MRI Sequences & Metric Definitions */}
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-text-tertiary mb-2.5">
            MRI Sequences &amp; Evaluation Terms
          </h3>
          <dl className="divide-y divide-border-subtle border border-border-subtle rounded-lg px-4 bg-surface-card">
            {Object.entries(terms).map(([term, meaning]) => (
              <div key={term} className="py-2.5">
                <dt className="text-xs sm:text-sm font-semibold text-text-primary">{term}</dt>
                <dd className="mt-0.5 text-xs sm:text-sm text-text-secondary leading-relaxed">{meaning}</dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
    </section>
  );
}

// ============================================================================
// UPLOAD & PROGRESS CARDS (PRESERVED CLEAN WORKFLOWS)
// ============================================================================

function UploadCard({
  onDrop, onFileSelect, onDemoSelect, demoCases, disabled,
  uploadState, fileCount, bytes,
}: {
  onDrop: (e: React.DragEvent) => void;
  onFileSelect: (e: React.ChangeEvent<HTMLInputElement>) => void;
  onDemoSelect: (caseName: string) => void;
  demoCases: string[];
  disabled: boolean;
  uploadState:
    | 'idle' | 'reading' | 'uploading' | 'uploaded'
    | 'starting' | 'running' | 'done' | 'failed';
  fileCount: number;
  bytes: { loaded: number; total: number };
}) {
  const [isDragging, setIsDragging] = useState(false);
  const [demoChoice, setDemoChoice] = useState<string>('');
  const showOverlay =
    uploadState === 'reading' ||
    uploadState === 'uploading' ||
    uploadState === 'uploaded';
  const totalMB = (bytes.total / (1024 * 1024)).toFixed(1);
  const loadedMB = (bytes.loaded / (1024 * 1024)).toFixed(1);
  const pct = bytes.total > 0
    ? Math.min(100, Math.round((bytes.loaded / bytes.total) * 100))
    : 0;

  return (
    <div className={CARD + ' hover:shadow-md transition-shadow p-5 sm:p-6'}>
      <div className="flex items-center gap-2.5 mb-4">
        <div className="w-8 h-8 rounded-lg bg-brand-50 border border-brand-100 flex items-center justify-center">
          <Upload className="w-4 h-4 text-brand-700" />
        </div>
        <div>
          <h2 className="text-base font-semibold text-text-primary tracking-tight">
            Load MRI Case
          </h2>
          <p className="text-xs text-text-tertiary">
            Upload a local NIfTI folder or choose a Fold 0 inner-validation demo
          </p>
        </div>
      </div>

      <label
        onDragOver={(e) => { e.preventDefault(); if (!disabled) setIsDragging(true); }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => { setIsDragging(false); if (!disabled) onDrop(e); }}
        className={`
          group relative block border-2 border-dashed rounded-card px-5 py-8
          text-center cursor-pointer transition-all duration-200
          ${isDragging
            ? 'border-brand-500 bg-brand-50 scale-[1.01]'
            : 'border-brand-200 bg-surface-card-hover hover:border-brand-500 hover:bg-brand-50'}
          ${disabled ? 'opacity-60 pointer-events-none' : ''}
        `}
      >
        <input
          type="file"
          aria-label="Upload MRI volumes"
          multiple
          accept=".nii,.gz"
          onChange={onFileSelect}
          className="sr-only"
          disabled={disabled}
        />
        <Upload
          className={`w-10 h-10 mx-auto mb-3 text-brand-500 transition-transform duration-200 ${
            isDragging ? 'scale-110' : 'group-hover:scale-105'
          }`}
          strokeWidth={1.5}
        />
        <p className="text-sm font-semibold text-text-primary">
          Drop a BraTS case folder here
        </p>
        <p className="text-xs text-text-tertiary mt-1">
          T1n, T1c, T2w, T2-FLAIR + optional reference mask (<span className="font-mono">.nii / .nii.gz</span>)
        </p>
        <p className="mt-3 inline-flex items-center gap-1.5 text-xs font-semibold text-brand-700 group-hover:text-brand-900">
          or click to browse files
        </p>

        {showOverlay && (
          <div className="absolute inset-0 flex items-center justify-center bg-surface-card/95 backdrop-blur-sm rounded-card">
            <div className="w-full px-6">
              {uploadState === 'reading' && (
                <div className="flex flex-col items-center gap-2.5">
                  <Loader2 className="w-7 h-7 animate-spin text-brand-600" />
                  <p className="text-sm font-semibold text-text-primary">
                    Reading {fileCount > 0 ? `${fileCount} files…` : 'files…'}
                  </p>
                </div>
              )}
              {uploadState === 'uploading' && (
                <div className="flex flex-col items-center gap-2.5">
                  <Loader2 className="w-7 h-7 animate-spin text-brand-600" />
                  <p className="text-sm font-semibold text-text-primary">
                    Uploading {fileCount} file{fileCount === 1 ? '' : 's'}…
                  </p>
                  <p className="text-xs font-mono text-text-tertiary tabular-nums">
                    {bytes.total > 0 ? `${loadedMB} / ${totalMB} MB · ${pct}%` : 'Sending…'}
                  </p>
                  <div className="w-full max-w-xs h-1.5 bg-surface-muted rounded-full overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-brand-500 to-brand-700 rounded-full transition-all duration-200"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              )}
              {uploadState === 'uploaded' && (
                <div className="flex flex-col items-center gap-2">
                  <CheckCircle2 className="w-6 h-6 text-risk-minimal" />
                  <p className="text-sm font-semibold text-text-primary">
                    Uploaded {fileCount} file{fileCount === 1 ? '' : 's'}
                  </p>
                </div>
              )}
            </div>
          </div>
        )}
      </label>

      <div className="mt-4 pt-4 border-t border-border-subtle">
        <p className="text-[11px] font-semibold text-text-tertiary uppercase tracking-wider mb-2">
          Or run a Fold 0 inner-validation demo (reference mask included)
        </p>
        <div className="flex items-center gap-2">
          <div className="relative flex-1">
            <select
              aria-label="Demo case"
              value={demoChoice}
              onChange={(e) => setDemoChoice(e.target.value)}
              className="appearance-none w-full text-sm bg-surface-card border border-border-default rounded-lg pl-3 pr-9 py-2 text-text-primary focus:outline-none focus:border-brand-500 focus:ring-2 focus:ring-brand-100 transition-colors"
              disabled={disabled || demoCases.length === 0}
            >
              <option value="" disabled>
                {demoCases.length === 0 ? 'No demo cases found' : 'Select a saved demo case…'}
              </option>
              {demoCases.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
            <ChevronDown className="absolute right-2.5 top-1/2 -translate-y-1/2 w-4 h-4 text-text-tertiary pointer-events-none" />
          </div>
          <button
            type="button"
            onClick={() => demoChoice && onDemoSelect(demoChoice)}
            disabled={disabled || !demoChoice}
            className="inline-flex items-center gap-1.5 text-sm font-semibold px-3.5 py-2 rounded-lg bg-brand-600 text-white hover:bg-brand-700 transition-colors disabled:bg-surface-muted disabled:text-text-muted disabled:cursor-not-allowed"
          >
            <Play className="w-3.5 h-3.5" fill="currentColor" />
            Run
          </button>
        </div>
      </div>
    </div>
  );
}

function ProgressCard({
  progress, caseId, isDone, error, uploadState,
}: {
  progress: JobProgressEvent | null;
  caseId: string | null;
  isDone: boolean;
  error: string | null;
  uploadState:
    | 'idle' | 'reading' | 'uploading' | 'uploaded'
    | 'starting' | 'running' | 'done' | 'failed';
}) {
  const showStarting =
    !error && !progress && (uploadState === 'starting' || uploadState === 'uploaded');
  const showIdle =
    !error && !progress && !showStarting &&
    uploadState !== 'reading' && uploadState !== 'uploading';
  const showUploadingPlaceholder =
    !error && !progress && (uploadState === 'reading' || uploadState === 'uploading');

  return (
    <div className={CARD + ' hover:shadow-md transition-shadow p-5 sm:p-6 flex flex-col justify-between'}>
      <div>
        <div className="flex items-center gap-2.5 mb-4">
          <div className="w-8 h-8 rounded-lg bg-brand-50 border border-brand-100 flex items-center justify-center">
            <Activity className="w-4 h-4 text-brand-700" />
          </div>
          <h2 className="text-base font-semibold text-text-primary tracking-tight">
            Analysis Progress
          </h2>
          {isDone && !error && (
            <span className="ml-auto inline-flex items-center gap-1 text-xs font-semibold text-emerald-800 bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 rounded-full">
              <CheckCircle2 className="w-3.5 h-3.5" />
              Complete
            </span>
          )}
        </div>

        {showIdle && (
          <div className="text-center py-8 space-y-2">
            <div className="w-10 h-10 mx-auto rounded-full bg-surface-muted flex items-center justify-center">
              <ScanLine className="w-4 h-4 text-text-tertiary" />
            </div>
            <p className="text-sm font-medium text-text-secondary">Ready for a post-treatment glioma MRI</p>
            <p className="text-xs text-text-tertiary max-w-sm mx-auto leading-relaxed">
              Select a Fold 0 inner-validation demo or drop four co-registered NIfTI sequences to inspect 3D surfaces, slice overlays, volumes (mL), and cross-model agreement.
            </p>
          </div>
        )}

        {showUploadingPlaceholder && (
          <div className="text-center py-10">
            <div className="w-10 h-10 mx-auto rounded-full bg-brand-50 flex items-center justify-center mb-3">
              <Loader2 className="w-4 h-4 text-brand-600 animate-spin" />
            </div>
            <p className="text-sm text-text-tertiary">Receiving MRI volumes…</p>
          </div>
        )}

        {showStarting && (
          <div className="text-center py-8">
            <div className="w-10 h-10 mx-auto rounded-full bg-brand-50 flex items-center justify-center mb-3">
              <Loader2 className="w-4 h-4 text-brand-600 animate-spin" />
            </div>
            <p className="text-sm font-semibold text-text-primary">Analysis starting…</p>
            <p className="text-xs text-text-tertiary mt-1">Verifying checkpoint SHA-256 and staging native scan</p>
            <div className="mt-5 w-full h-2 bg-surface-muted rounded-full overflow-hidden relative">
              <div
                className="absolute inset-y-0 w-1/3 bg-gradient-to-r from-brand-500 to-brand-700 rounded-full"
                style={{ animation: 'cv-indeterminate 1.4s ease-in-out infinite' }}
              />
            </div>
          </div>
        )}

        {error && (
          <div className="bg-red-50 border border-red-200 rounded-lg p-3.5 flex items-start gap-2.5">
            <AlertCircle className="w-4 h-4 text-risk-high shrink-0 mt-0.5" />
            <div className="text-xs text-red-900 leading-relaxed">{error}</div>
          </div>
        )}

        {progress && !error && (
          <>
            <div className="flex items-center justify-between mb-2">
              <div className="flex flex-col min-w-0">
                {caseId && (
                  <span className="text-xs font-mono font-medium text-text-tertiary truncate">
                    {caseId}
                  </span>
                )}
                <span className="text-sm font-medium text-text-primary truncate">
                  {progress.message}
                </span>
              </div>
              <span className="text-sm font-mono font-semibold text-brand-700 tabular-nums ml-3">
                {progress.percent}%
              </span>
            </div>
            <div className="w-full h-2 bg-surface-muted rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-brand-500 to-brand-700 rounded-full transition-all duration-300 ease-out"
                style={{ width: `${progress.percent}%` }}
              />
            </div>

            <div className="mt-5 grid grid-cols-3 gap-3 text-xs">
              {STAGE_ORDER.map((stage) => {
                const reached = STAGE_ORDER.indexOf(progress.stage) >= STAGE_ORDER.indexOf(stage);
                const active = progress.stage === stage;
                return (
                  <div key={stage} className="flex items-center gap-1.5">
                    {reached && (!active || stage === 'done') ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-risk-minimal shrink-0" />
                    ) : active ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-brand-600 shrink-0" />
                    ) : (
                      <div className="w-3.5 h-3.5 border-2 border-border-default rounded-full shrink-0" />
                    )}
                    <span className={`capitalize ${active ? 'text-brand-700 font-semibold' : reached ? 'text-text-secondary' : 'text-text-muted'}`}>
                      {stage}
                    </span>
                  </div>
                );
              })}
            </div>
          </>
        )}
      </div>

      <div className="mt-4 pt-3 border-t border-border-subtle text-[11px] text-text-tertiary flex items-start gap-1.5">
        <Info className="w-3.5 h-3.5 shrink-0 mt-0.5 text-text-muted" />
        <span>
          Outer test cases remain strictly locked. All predictions run in native MRI geometry using frozen Fold 0 checkpoints.
        </span>
      </div>
    </div>
  );
}
