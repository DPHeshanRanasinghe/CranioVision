'use client';

import { useEffect, useState } from 'react';
import {
  Activity, AlertCircle, Brain, CheckCircle2, ChevronDown, Download,
  Eye, FileText, Info, Loader2, Play, ScanLine, Upload,
} from 'lucide-react';
import dynamic from 'next/dynamic';
import { uploadFormWithProgress } from '@/lib/api';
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
  shape: number[]; orientation: string[]; classes: Label[]; device: string;
  spacing_mm?: number[];
  reference_dice?: Record<string, number>; macro4_dice?: number; reference_error?: string;
  reference_regions?: Record<string, { hd95_mm: number | null; pred_present: boolean; ref_present: boolean }>;
};
type Guide = { regions: Record<string, [string, string]>; terms: Record<string, string> };
type Job = {
  status: 'queued' | 'running' | 'completed' | 'failed';
  case_id: string; model: CorrectedModel; error?: string; result?: Result;
};
type Batch = { id: string; jobs: { id: string; model: CorrectedModel }[] };
type UploadState = 'idle' | 'reading' | 'uploading' | 'starting' | 'running' | 'done' | 'failed';
type Agreement = { model: CorrectedModel; foreground_agreement: number | null };
type RunAgreement = { model_count: number; whole_volume_agreement: number; foreground_agreement: number | null };

const CARD = 'bg-surface-card rounded-card border border-border-subtle shadow-sm';
const CONTROL = 'border border-border-default rounded-lg px-2.5 py-1.5 text-sm bg-surface-card text-text-secondary';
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

  useEffect(() => {
    let active = true;
    api<Guide>('/measurement-guide').then(value => { if (active) setGuide(value); })
      .catch(() => { /* Measurements remain available if the guide request fails. */ });
    Promise.all([api<Model[]>('/models'), api<string[]>('/demo-cases')]).then(([inventory, cases]) => {
      if (!active) return;
      setModels(inventory);
      setDemoCases(cases);
    }).catch((failure: Error) => { if (active) setError(failure.message); });
    const run = new URLSearchParams(window.location.search).get('run');
    if (run && /^[a-f0-9]{32}$/.test(run)) {
      setUploadState('starting');
      api<Batch>('/runs/' + run).then(queued => { if (active) setBatch(queued); })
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
        const entries = await Promise.all(request.jobs.map(async ({ id }) =>
          [id, await api<Job>('/jobs/' + id)] as const));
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

  const available = models.filter(item => item.available);
  const jobsList = batch?.jobs ?? [];
  const completed = jobsList.filter(({ id }) => jobs[id]?.status === 'completed').length;
  const busy = adding.length > 0 || ['reading', 'uploading', 'starting', 'running'].includes(uploadState);
  const currentId = jobsList.find(item => item.model === selected)?.id;
  const current = currentId ? jobs[currentId] : undefined;
  const currentModel = models.find(item => item.id === selected);
  const settled = jobsList.filter(({ id }) => ['completed', 'failed'].includes(jobs[id]?.status)).length;
  const running = jobsList.find(({ id }) => jobs[id]?.status === 'running');
  const progress: JobProgressEvent | null = jobsList.length && Object.keys(jobs).length ? {
    stage: settled === jobsList.length ? 'done' : running ? 'running' : 'queued',
    percent: Math.round(settled * 100 / jobsList.length),
    message: running ? `Running ${models.find(item => item.id === running.model)?.name ?? running.model}`
      : settled === jobsList.length ? `${settled} of ${jobsList.length} runs finished` : 'Waiting for inference worker',
    timestamp: 0,
  } : null;

  async function start(caseId?: string, files?: File[]) {
    if (!available.length) return;
    setError(null);
    setBatch(null);
    setJobs({});
    setSelected('');
    const url = new URL(window.location.href);
    url.searchParams.delete('run');
    window.history.replaceState(null, '', url);
    const form = new FormData();
    const first = compare ? available[0] : available.find(item => item.id === 'nnunet') ?? available[0];
    form.set('model', first.id);
    if (compare) available.filter(item => item.id !== first.id).forEach(item => form.append('additional_models', item.id));
    try {
      let queued: Batch;
      if (files) {
        const volumes = files.filter(file => MODALITIES.test(file.name));
        if (volumes.length < 4 || volumes.length > 5) {
          throw new Error('Choose T1n, T1c, T2w and T2-FLAIR volumes from one case. A reference mask is optional.');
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
      setBatch(previous => previous?.id === batch.id ? {
        ...previous, jobs: [...previous.jobs.filter(item => item.model !== model), next],
      } : previous);
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setAdding(previous => previous.filter(item => item !== model));
    }
  }

  async function drop(event: React.DragEvent) {
    event.preventDefault();
    const fallback = Array.from(event.dataTransfer.files);
    const entries = Array.from(event.dataTransfer.items).map(item => item.webkitGetAsEntry())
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

  return (
    <main className="min-h-screen bg-surface-page">
      <header className="border-b border-border-subtle bg-surface-card/80 backdrop-blur-md sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-6 py-3.5 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div
              className="w-9 h-9 rounded-lg flex items-center justify-center shadow-sm"
              style={{
                background:
                  'linear-gradient(135deg, #1D4ED8 0%, #003366 100%)',
              }}
            >
              <Brain className="w-5 h-5 text-white" strokeWidth={2.2} />
            </div>
            <div>
              <h1 className="text-lg font-bold text-text-primary tracking-tight leading-tight">
                CranioVision
              </h1>
              <p className="text-xs text-text-tertiary leading-tight">
                Post-treatment glioma MRI segmentation
              </p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <span className="hidden sm:inline-flex items-center gap-1.5 text-[11px] font-medium text-text-tertiary px-2 py-1 rounded-full bg-surface-muted border border-border-subtle">
              <span className="w-1.5 h-1.5 rounded-full bg-risk-minimal animate-pulse" />
              Research use only
            </span>
            <div className="text-xs font-mono text-text-tertiary tabular-nums">v2.1.0</div>
          </div>
        </div>
      </header>

      <div className="max-w-7xl mx-auto px-6 py-6 space-y-6">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div>
            <UploadCard onDrop={drop} onFileSelect={event => {
              const files = Array.from(event.target.files ?? []);
              event.target.value = '';
              if (files.length) void start(undefined, files);
            }} onDemoSelect={caseId => void start(caseId)} demoCases={demoCases}
              disabled={busy || !available.length} uploadState={uploadState} fileCount={fileCount} bytes={bytes} />
            <div className={CARD + ' mt-4 px-5 py-4 flex flex-wrap items-center gap-x-5 gap-y-3'}>
              <label className="text-sm flex items-center gap-2">
                <input className="accent-brand-600" type="checkbox" checked={compare}
                  disabled={busy || available.length < 2} onChange={event => setCompare(event.target.checked)} />
                Compare all available models
              </label>
              {!compare && available.length > 0 && <span className="text-xs text-text-tertiary">
                Starts with {available.find(item => item.id === 'nnunet')?.name ?? available[0].name}.
              </span>}
              {!available.length && models.length > 0 && <p className="text-xs text-text-tertiary">Configure a frozen checkpoint to enable analysis.</p>}
            </div>
          </div>
          <div className="space-y-4">
            <ProgressCard progress={progress} caseId={current?.case_id ?? Object.values(jobs)[0]?.case_id ?? null}
              isDone={uploadState === 'done'} error={error} uploadState={uploadState} />
          </div>
        </div>

        {jobsList.length > 0 && <PredictionPicker batch={jobsList} jobs={jobs} models={models} adding={adding}
          selected={selected} onSelect={choose} />}
        {currentModel && !current?.result && batch && <div className={CARD + ' p-5'} role="status">
          <strong>{currentModel.name}</strong>
          <p className="mt-1 text-sm text-text-tertiary">{current?.error ??
            (current?.status === 'running' ? 'Segmenting this case…' : 'Waiting for the prediction.')}</p>
        </div>}
        {current?.result && currentModel && batch && currentId && <>
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2">
              <ViewerPanel jobId={currentId} caseKey={batch.id} model={currentModel} result={current.result} completed={completed} />
            </div>
            <MetricsPanel result={current.result} model={currentModel} caseId={current.case_id} guide={guide} />
          </div>
          <ReferencePanel result={current.result} guide={guide} />
          <ResearchActions key={currentId} jobId={currentId} runId={batch.id} completed={completed}
            models={models} />
        </>}
        {guide && <MeasurementGuide guide={guide} />}
      </div>
      <footer className="border-t border-border-subtle mt-16 py-8">
        <div className="max-w-7xl mx-auto px-6 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-text-tertiary">
          <div>
            CranioVision · <span className="font-medium text-text-secondary">Research use only</span> — not for clinical diagnosis
          </div>
          <div className="font-mono">University of Moratuwa · 2026</div>
        </div>
      </footer>
    </main>
  );
}

function PredictionPicker({ batch, jobs, models, selected, adding, onSelect }: {
  batch: Batch['jobs']; jobs: Record<string, Job>; models: Model[]; selected: string;
  adding: CorrectedModel[]; onSelect: (model: CorrectedModel) => void;
}) {
  const results = models.map(model => ({
    model, job: jobs[batch.find(entry => entry.model === model.id)?.id ?? ''],
    submitted: batch.some(entry => entry.model === model.id) || adding.includes(model.id),
  }));
  const completed = results.filter(item => item.job?.result);
  return <section className={CARD + ' p-5'} aria-label="Choose prediction">
    <h2 className="text-base font-semibold tracking-tight mb-3">Choose Prediction</h2>
    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
      {results.map(({ model, job, submitted }) => {
        return <button key={model.id} type="button" disabled={!model.available && job?.status !== 'completed'}
          aria-pressed={model.id === selected} onClick={() => onSelect(model.id)} title={job?.error}
          className={`rounded-card p-4 border text-left transition-colors ${model.id === selected ?
            'border-brand-500 bg-brand-50 ring-2 ring-brand-100' :
            'border-border-subtle hover:border-brand-300 hover:bg-surface-card-hover'} disabled:opacity-60 disabled:cursor-default`}>
          <span className="block text-sm font-semibold">{model.name}</span>
          <span className="block mt-1 text-xs text-text-tertiary">
            {job?.result?.macro4_dice !== undefined ? `Case Dice ${job.result.macro4_dice.toFixed(3)}`
              : job?.status === 'completed' ? 'Ready' : job?.status === 'failed' ? 'Failed · click to retry' :
                job?.status === 'running' ? 'Running' : submitted ? 'Queued' :
                  model.available ? 'Run on this case' : 'Unavailable'}
          </span>
          {job?.error && <span className="block mt-1 text-xs text-red-700">{job.error}</span>}
        </button>;
      })}
    </div>
    {completed.length > 1 && <div className="mt-4 overflow-x-auto">
      <table className="w-full text-left text-xs whitespace-nowrap">
        <caption className="text-left text-sm font-semibold mb-2">Same-case segmentation comparison</caption>
        <thead><tr className="border-b border-border-subtle">
          <th scope="col" className="p-2">Metric</th>
          {completed.map(({ model }) => <th key={model.id} scope="col"
            className={`p-2 ${model.id === selected ? 'bg-brand-50 text-brand-700' : ''}`}>{model.name}</th>)}
        </tr></thead>
        <tbody>
          {completed.some(item => item.job?.result?.macro4_dice !== undefined) && <tr className="border-b border-border-subtle">
            <th scope="row" className="p-2 font-medium">Macro-4 reference Dice</th>
            {completed.map(({ model, job }) => <td key={model.id}
              className={`p-2 font-mono ${model.id === selected ? 'bg-brand-50' : ''}`}>
              {job?.result?.macro4_dice?.toFixed(3) ?? '—'}
            </td>)}
          </tr>}
          {completed[0].job?.result?.classes.map(({ code }) => <tr key={code} className="border-b border-border-subtle">
            <th scope="row" className="p-2 font-medium">{code} (mL)</th>
            {completed.map(({ model, job }) => <td key={model.id}
              className={`p-2 font-mono ${model.id === selected ? 'bg-brand-50' : ''}`}>
              {job?.result?.classes.find(label => label.code === code)?.volume_ml.toFixed(2) ?? '—'}
            </td>)}
          </tr>)}
        </tbody>
      </table>
    </div>}
  </section>;
}

function ViewerPanel({ jobId, caseKey, model, result, completed }: {
  jobId: string; caseKey: string; model: Model; result: Result; completed: number;
}) {
  const [view, setView] = useState<'3d' | 'slice' | 'difference'>('3d');
  const [show, setShow] = useState(true);
  const [opacity, setOpacity] = useState(0.65);
  const [axis, setAxis] = useState(2);
  const [slice, setSlice] = useState<number | null>(null);
  const [viewMode, setViewMode] = useState<'radiological' | 'anatomical'>('radiological');
  const index = Math.min(slice ?? Math.floor(result.shape[axis] / 2), result.shape[axis] - 1);
  return <section className={CARD + ' overflow-hidden'} aria-label="Native MRI viewer">
    <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 border-b border-border-subtle">
      <div className="flex items-center gap-2.5">
        <div className="w-8 h-8 rounded-lg bg-brand-50 grid place-items-center">
          <Brain className="w-4 h-4 text-brand-600" />
        </div>
        <div>
          <h2 className="text-base font-semibold tracking-tight">3D Anatomical Viewer</h2>
          <p className="text-xs text-text-tertiary">{model.name} prediction</p>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        <button type="button" className={CONTROL + (view === '3d' ? ' ring-2 ring-brand-100' : '')}
          aria-pressed={view === '3d'} onClick={() => setView('3d')}>Patient 3D</button>
        <button type="button" className={CONTROL + ' inline-flex items-center gap-1.5'} aria-pressed={view === 'slice'}
          onClick={() => setView('slice')}><ScanLine className="w-3.5 h-3.5" /> MRI slices</button>
        {completed >= 2 && <button type="button"
          className={CONTROL + (view === 'difference' ? ' bg-pink-50 border-pink-300 text-pink-800' : '')}
          aria-pressed={view === 'difference'} onClick={() => setView('difference')}>Model differences</button>}
        {view === '3d' && <button type="button" className={CONTROL + ' inline-flex items-center gap-1.5 capitalize'}
          onClick={() => setViewMode(viewMode === 'radiological' ? 'anatomical' : 'radiological')}>
          <Eye className="w-3.5 h-3.5" /> {viewMode}
        </button>}
        {view !== 'difference' && <label className={CONTROL + ' inline-flex items-center gap-1.5'}>
          <input type="checkbox" className="accent-brand-600" checked={show} onChange={event => setShow(event.target.checked)} />
          Segmentation
        </label>}
      </div>
    </div>
    <div className="h-[440px] sm:h-[500px] relative bg-slate-800">
      {view === '3d' ? <Brain3DViewer jobId={jobId} correctedCaseKey={caseKey} modelName={model.id}
        showSegmentation={show} showHeatmap={false} segmentationOpacity={opacity} heatmapOpacity={0}
        viewMode={viewMode} viewSpace="native" /> :
        // eslint-disable-next-line @next/next/no-img-element
        <img className="w-full h-full object-contain" src={`/api/jobs/${jobId}/slice?axis=${axis}&index=${index}&overlay=${show}&opacity=${opacity}&disagreement=${view === 'difference'}&models=${completed}`}
          alt={view === 'difference' ? 'Native MRI slice highlighting disagreement between models' : 'Native T1c MRI slice with optional segmentation overlay'} />}
    </div>
    <div className="px-5 py-2.5 border-b border-border-subtle bg-surface-card-hover flex flex-wrap items-center justify-between gap-3">
      <div className="flex flex-wrap items-center gap-3 text-xs text-text-secondary">
        {view === 'difference' ? <span className="flex items-center gap-2 text-pink-900">
          <i className="w-3 h-3 rounded-sm bg-pink-400" /> Pink shows where the {completed} completed models assign different labels.
        </span> : result.classes.map(label => <span key={label.code} className="flex items-center gap-1.5">
          <i className="w-2.5 h-2.5 rounded-sm" style={{ backgroundColor: label.color }} />{label.name} ({label.code})
        </span>)}
      </div>
      <span className="text-xs text-text-tertiary">Native MRI space</span>
    </div>
    <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3">
      <label className="flex items-center gap-2 text-xs font-medium">{view === 'difference' ? 'Highlight opacity' : 'Segmentation opacity'}
        <input type="range" min={0} max={1} step={0.05} value={opacity} disabled={view !== 'difference' && !show}
          className="accent-brand-600 w-24" onChange={event => setOpacity(Number(event.target.value))} />
      </label>
      {view !== '3d' && <>
        <label className="flex items-center gap-2 text-xs font-medium">Voxel axis
          <select className={CONTROL} value={axis} onChange={event => { setAxis(Number(event.target.value)); setSlice(null); }}>
            {result.orientation.map((direction, dimension) => <option key={dimension} value={dimension}>{dimension + 1} · {direction}</option>)}
          </select>
        </label>
        <label className="flex items-center gap-2 text-xs font-medium">Slice {index + 1} / {result.shape[axis]}
          <input type="range" min={0} max={result.shape[axis] - 1} value={index}
            className="accent-brand-600 w-24" onChange={event => setSlice(Number(event.target.value))} />
        </label>
      </>}
    </div>
  </section>;
}

function MetricsPanel({ result, model, caseId, guide }: { result: Result; model: Model; caseId: string; guide?: Guide }) {
  const volume = (code: string) => result.classes.find(label => label.code === code)?.volume_ml ?? 0;
  const core = volume('ET') + volume('NETC');
  return <section className={CARD + ' p-5 space-y-4'} aria-label="Segmentation metrics">
    <div className="flex items-center gap-2.5">
      <div className="w-8 h-8 rounded-lg bg-brand-50 grid place-items-center">
        <Activity className="w-4 h-4 text-brand-600" />
      </div>
      <h2 className="font-semibold text-base tracking-tight">Volume Breakdown</h2>
    </div>
    <div className="text-sm"><strong>{model.name}</strong>
      <p className="mt-1 text-xs text-text-tertiary break-words">{caseId} · {model.checkpoint} · {result.device.toUpperCase()}</p>
    </div>
    <dl className="rounded-lg bg-brand-50 px-3 py-2 space-y-2">
      {[['Whole tumor region (WT)', core + volume('SNFH')], ['Tumor core (TC)', core]].map(([label, ml]) =>
        <div key={label} className="flex justify-between gap-2 text-sm">
          <dt className="font-semibold">{label}</dt>
          <dd className="font-mono whitespace-nowrap">{Number(ml).toFixed(2)} mL</dd>
        </div>)}
    </dl>
    <p className="text-xs text-text-tertiary">Combined regions exclude the resection cavity. 1 mL equals 1 cm³.</p>
    <dl className="divide-y divide-border-subtle">
      {result.classes.map(label => <div key={label.code} className="flex items-start justify-between gap-2 py-2.5">
        <dt className="text-xs"><span className="font-semibold flex items-start gap-2">
          <i className="w-2.5 h-2.5 mt-0.5 shrink-0 rounded-full" style={{ backgroundColor: label.color }} />
          {label.name} ({label.code})</span>
          {guide?.regions[label.code] && <span className="block mt-1 text-text-tertiary">{guide.regions[label.code][1]}</span>}
        </dt>
        <dd className="text-sm font-mono tabular-nums whitespace-nowrap">{label.volume_ml.toFixed(2)} mL</dd>
      </div>)}
    </dl>
    {result.spacing_mm && <p className="text-xs text-text-tertiary">Voxel spacing (size of each 3D pixel) · {result.spacing_mm.map(value => value.toFixed(2)).join(' × ')} mm</p>}
  </section>;
}

function ReferencePanel({ result, guide }: { result: Result; guide?: Guide }) {
  return <section className={CARD + ' p-5'} aria-label="Reference comparison">
    <h2 className="font-semibold">Reference Comparison</h2>
    {!result.reference_dice ? <p className="text-sm text-text-tertiary mt-2">
      {result.reference_error || 'Supply a reference mask (a labeled annotation) to measure overlap and boundary distance.'}
    </p> : <>
      <p className="text-sm text-text-secondary mt-1">Macro-4 All-State Dice · <strong>{result.macro4_dice?.toFixed(3)}</strong> · Mean overlap across ET, TC, WT and RC for this scan.</p>
      <div className="overflow-x-auto mt-3"><table className="w-full text-sm text-left">
        <thead className="bg-surface-muted"><tr>
          <th scope="col" className="p-2">Region</th><th scope="col" className="p-2 whitespace-nowrap">Dice overlap</th>
          <th scope="col" className="p-2 whitespace-nowrap">HD95 (mm)</th><th scope="col" className="p-2">Region status</th>
        </tr></thead>
        <tbody>{Object.entries(result.reference_dice).map(([code, dice]) => {
          const detail = result.reference_regions?.[code];
          const status = !detail ? '—' : detail.pred_present
            ? detail.ref_present ? 'Both present' : 'Reference empty'
            : detail.ref_present ? 'Prediction empty' : 'Both empty';
          return <tr key={code} className="border-b border-border-subtle">
            <th scope="row" className="p-2 font-medium">{guide?.regions[code]?.[0] ?? code} {guide?.regions[code] && `(${code})`}</th>
            <td className="p-2 font-mono">{dice.toFixed(3)}</td>
            <td className="p-2 font-mono">{detail?.hd95_mm?.toFixed(2) ?? '—'}</td>
            <td className="p-2 text-text-secondary">{status}</td>
          </tr>;
        })}</tbody>
      </table></div>
      <p className="mt-2 text-xs text-text-tertiary">Both-empty regions count as Dice 1.000. HD95 is a boundary distance in millimetres and is unavailable when either region is empty.</p>
    </>}
  </section>;
}

function MeasurementGuide({ guide }: { guide: Guide }) {
  return <section className={CARD + ' p-5'} id="measurement-guide">
    <h2 className="font-semibold">Measurement &amp; MRI Terms</h2>
    <div className="grid gap-6 md:grid-cols-2 mt-3">
      <dl className="space-y-3">{Object.entries(guide.regions).map(([code, [name, meaning]]) =>
        <div key={code}><dt className="text-sm font-semibold">{name} ({code})</dt><dd className="text-sm text-text-secondary">{meaning}</dd></div>)}</dl>
      <dl className="space-y-3">{Object.entries(guide.terms).map(([term, meaning]) =>
        <div key={term}><dt className="text-sm font-semibold">{term}</dt><dd className="text-sm text-text-secondary">{meaning}</dd></div>)}</dl>
    </div>
  </section>;
}

function ResearchActions({ jobId, runId, completed, models }: { jobId: string; runId: string; completed: number; models: Model[] }) {
  const [rows, setRows] = useState<Agreement[]>([]);
  const [summary, setSummary] = useState<RunAgreement>();
  const [agreementError, setAgreementError] = useState(false);
  useEffect(() => {
    let active = true;
    if (completed < 2) {
      setRows([]);
      return;
    }
    Promise.all([api<Agreement[]>('/jobs/' + jobId + '/agreement'),
      api<RunAgreement>('/runs/' + runId + '/agreement')]).then(([pairs, agreement]) => {
      if (active) { setRows(pairs); setSummary(agreement); }
    }).catch(() => { if (active) { setRows([]); setSummary(undefined); setAgreementError(true); } });
    return () => { active = false; };
  }, [jobId, runId, completed]);
  return <section className="rounded-card p-5 sm:p-7 text-white grid gap-6 lg:grid-cols-[minmax(180px,1fr)_minmax(0,1.6fr)_auto]"
    style={{ background: 'linear-gradient(135deg, #003366 0%, #1E3A8A 60%, #1D4ED8 100%)' }}>
    <div>
      <h2 className="font-semibold text-base">Model Agreement</h2>
      {summary && <dl className="mt-3 space-y-3">
        <div><dt className="text-sm text-blue-100">Predicted regions</dt>
          <dd className="text-3xl font-bold tabular-nums">{summary.foreground_agreement === null ? 'All masks empty' : `${(summary.foreground_agreement * 100).toFixed(1)}%`}</dd></div>
        <div className="border-t border-white/20 pt-2"><dt className="text-sm text-blue-100">Whole scan (includes background)</dt>
          <dd className="text-xl font-semibold tabular-nums">{(summary.whole_volume_agreement * 100).toFixed(2)}%</dd></div>
      </dl>}
    </div>
    <div>
      {summary && <p className="text-sm text-blue-50">Share of voxels assigned the same label by all {summary.model_count} completed models. Use <strong>Model differences</strong> in the viewer to locate disagreements on the MRI.</p>}
      {rows.length > 0 ? <dl className="mt-2 space-y-1">
        {rows.map(row => <div key={row.model} className="flex flex-wrap gap-2 text-sm">
          <dt>{models.find(item => item.id === row.model)?.name ?? row.model} · foreground label agreement</dt>
          <dd className="font-mono">{row.foreground_agreement === null ? 'Both masks empty' : `${(100 * row.foreground_agreement).toFixed(1)}%`}</dd>
        </div>)}
      </dl> : <p className="mt-2 text-sm text-white/90">{completed < 2 ? 'Run multiple models to compare their predictions.' :
        agreementError ? 'Model agreement is unavailable.' : 'Loading model agreement…'}</p>}
      <p className="mt-3 text-xs text-white/90 flex items-center gap-1.5">
        <Info className="w-3.5 h-3.5 shrink-0" /> Atlas risk maps and Grad-CAM are unavailable for these checkpoints.
      </p>
    </div>
    <div className="flex flex-wrap items-center gap-2">
      <a className="bg-white text-brand-navy rounded-lg px-3 py-2 flex items-center gap-1.5 text-sm font-semibold"
        href={`/api/jobs/${jobId}/prediction`}><Download className="w-4 h-4" /> Download NIfTI mask</a>
      <a className="bg-white text-brand-navy rounded-lg px-3 py-2 flex items-center gap-1.5 text-sm font-semibold"
        href={`/api/jobs/${jobId}/report`}><FileText className="w-4 h-4" /> Download Research PDF</a>
    </div>
  </section>;
}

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
    <div className="bg-surface-card rounded-card border border-border-subtle shadow-sm hover:shadow-md transition-shadow p-6">
      <div className="flex items-center gap-2 mb-4">
        <div className="w-8 h-8 rounded-lg bg-brand-50 flex items-center justify-center">
          <Upload className="w-4 h-4 text-brand-600" />
        </div>
        <h2 className="text-base font-semibold text-text-primary tracking-tight">
          Upload MRI Case
        </h2>
      </div>

      <label
        onDragOver={(e) => { e.preventDefault(); if (!disabled) setIsDragging(true); }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => { setIsDragging(false); if (!disabled) onDrop(e); }}
        className={`
          group relative block border-2 border-dashed rounded-card px-6 py-10
          text-center cursor-pointer transition-all duration-200
          ${isDragging
            ? 'border-brand-500 bg-brand-50 scale-[1.01]'
            : 'border-brand-200 bg-surface-card-hover hover:border-brand-500 hover:bg-brand-50'}
          ${disabled ? 'opacity-60 pointer-events-none' : ''}
        `}
      >
        <input
          type="file" aria-label="Upload MRI volumes"
          multiple
          accept=".nii,.gz"
          onChange={onFileSelect}
          className="sr-only"
          disabled={disabled}
        />
        <Upload
          className={`w-12 h-12 mx-auto mb-4 text-brand-500 transition-transform duration-200
            ${isDragging ? 'scale-110' : 'group-hover:scale-105'}
          `}
          strokeWidth={1.5}
        />
        <p className="text-sm font-semibold text-text-primary">
          Drop a BraTS case folder here
        </p>
        <p className="text-xs text-text-tertiary mt-1">
          Four MRI sequences + optional reference annotation · .nii or .nii.gz
        </p>
        <p className="mt-4 inline-flex items-center gap-1.5 text-xs font-medium text-brand-600 group-hover:text-brand-700">
          or click to browse files
        </p>

        {/* Live overlay — covers the dropzone during reading / uploading
            / uploaded so the user always sees something change after drop.
            Cross-fades via the parent transition class on the label. */}
        {showOverlay && (
          <div className="absolute inset-0 flex items-center justify-center bg-surface-card/95 backdrop-blur-sm rounded-card transition-opacity duration-300">
            <div className="w-full px-6">
              {uploadState === 'reading' && (
                <div className="flex flex-col items-center gap-3">
                  <Loader2 className="w-7 h-7 animate-spin text-brand-600" />
                  <p className="text-sm font-semibold text-text-primary">
                    Reading {fileCount > 0 ? `${fileCount} files…` : 'files…'}
                  </p>
                  <p className="text-xs text-text-tertiary">
                    Scanning the dropped folder
                  </p>
                </div>
              )}
              {uploadState === 'uploading' && (
                <div className="flex flex-col items-center gap-3">
                  <Loader2 className="w-7 h-7 animate-spin text-brand-600" />
                  <p className="text-sm font-semibold text-text-primary">
                    Uploading {fileCount} file{fileCount === 1 ? '' : 's'}…
                  </p>
                  <p className="text-xs font-mono text-text-tertiary tabular-nums">
                    {bytes.total > 0
                      ? `${loadedMB} / ${totalMB} MB · ${pct}%`
                      : 'Sending…'}
                  </p>
                  <div className="w-full max-w-xs h-1.5 bg-surface-muted rounded-full overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-brand-500 to-brand-700 rounded-full transition-all duration-200 ease-out"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              )}
              {uploadState === 'uploaded' && (
                <div className="flex flex-col items-center gap-2">
                  <div className="w-10 h-10 rounded-full bg-emerald-50 flex items-center justify-center">
                    <CheckCircle2 className="w-6 h-6 text-risk-minimal" />
                  </div>
                  <p className="text-sm font-semibold text-text-primary">
                    Uploaded {fileCount} file{fileCount === 1 ? '' : 's'}
                    {bytes.total > 0 ? ` · ${totalMB} MB` : ''}
                  </p>
                  <p className="text-xs text-text-tertiary">
                    Handing off to the analysis pipeline…
                  </p>
                </div>
              )}
            </div>
          </div>
        )}
      </label>

      <div className="mt-5 pt-5 border-t border-border-subtle">
        <p className="text-xs font-medium text-text-tertiary uppercase tracking-wider mb-2">
          Or run a Fold 0 inner-validation demo
        </p>
        <div className="flex items-center gap-2">
          <div className="relative flex-1">
            <select
              aria-label="Demo case" value={demoChoice}
              onChange={(e) => setDemoChoice(e.target.value)}
              className="appearance-none w-full text-sm bg-surface-card border border-border-default rounded-lg pl-3 pr-9 py-2 text-text-primary
                focus:outline-none focus:border-brand-500 focus:ring-2 focus:ring-brand-100 transition-colors"
              disabled={disabled || demoCases.length === 0}
            >
              <option value="" disabled>
                {demoCases.length === 0 ? 'No demo cases found' : 'Select a case…'}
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
            className="inline-flex items-center gap-1.5 text-sm font-medium px-3 py-2 rounded-lg
              bg-brand-600 text-white hover:bg-brand-700 transition-colors
              disabled:bg-surface-muted disabled:text-text-muted disabled:cursor-not-allowed"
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
  // 'starting' = backend has the job but no progress event yet. We show
  // an indeterminate shimmer bar so the user keeps seeing motion.
  const showStarting =
    !error && !progress && (uploadState === 'starting' || uploadState === 'uploaded');
  // Idle = no upload in flight, no result yet, no error.
  const showIdle =
    !error && !progress && !showStarting &&
    uploadState !== 'reading' && uploadState !== 'uploading';
  // While the user is still uploading (no job yet), keep the card quiet —
  // the UploadCard owns the visuals during that phase.
  const showUploadingPlaceholder =
    !error && !progress && (uploadState === 'reading' || uploadState === 'uploading');

  return (
    <div className="bg-surface-card rounded-card border border-border-subtle shadow-sm hover:shadow-md transition-shadow p-6">
      <div className="flex items-center gap-2 mb-4">
        <div className="w-8 h-8 rounded-lg bg-brand-50 flex items-center justify-center">
          <Activity className="w-4 h-4 text-brand-600" />
        </div>
        <h2 className="text-base font-semibold text-text-primary tracking-tight">
          Analysis Progress
        </h2>
        {isDone && !error && (
          <span className="ml-auto inline-flex items-center gap-1 text-xs font-medium text-risk-minimal bg-emerald-50 px-2 py-0.5 rounded-full">
            <CheckCircle2 className="w-3 h-3" />
            Complete
          </span>
        )}
      </div>

      {showIdle && (
        <div className="text-center py-10">
          <div className="w-10 h-10 mx-auto rounded-full bg-surface-muted flex items-center justify-center mb-3">
            <Loader2 className="w-4 h-4 text-text-muted" />
          </div>
          <p className="text-sm text-text-tertiary">Awaiting upload</p>
        </div>
      )}

      {showUploadingPlaceholder && (
        <div className="text-center py-10">
          <div className="w-10 h-10 mx-auto rounded-full bg-brand-50 flex items-center justify-center mb-3">
            <Loader2 className="w-4 h-4 text-brand-600 animate-spin" />
          </div>
          <p className="text-sm text-text-tertiary">
            Receiving files…
          </p>
        </div>
      )}

      {showStarting && (
        <div className="text-center py-8">
          <div className="w-10 h-10 mx-auto rounded-full bg-brand-50 flex items-center justify-center mb-3">
            <Loader2 className="w-4 h-4 text-brand-600 animate-spin" />
          </div>
          <p className="text-sm font-semibold text-text-primary">
            Analysis starting…
          </p>
          <p className="text-xs text-text-tertiary mt-1">
            Loading the selected checkpoint
          </p>
          <div className="mt-5 w-full h-2 bg-surface-muted rounded-full overflow-hidden relative">
            {/* Indeterminate shimmer */}
            <div
              className="absolute inset-y-0 w-1/3 bg-gradient-to-r from-brand-500 to-brand-700 rounded-full"
              style={{ animation: 'cv-indeterminate 1.4s ease-in-out infinite' }}
            />
          </div>
        </div>
      )}

      {error && (
        <div className="bg-red-50 border border-red-200 rounded-lg p-3 flex items-start gap-2">
          <AlertCircle className="w-4 h-4 text-risk-high flex-shrink-0 mt-0.5" />
          <div className="text-xs text-red-800 leading-relaxed">{error}</div>
        </div>
      )}

      {progress && !error && (
        <>
          <div className="flex items-center justify-between mb-2">
            <div className="flex flex-col min-w-0">
              {caseId && (
                <span className="text-xs font-medium text-text-tertiary truncate">
                  {caseId}
                </span>
              )}
              <span className="text-sm text-text-primary truncate">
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

          <div className="mt-5 grid grid-cols-2 sm:grid-cols-4 gap-x-3 gap-y-2 text-xs">
            {STAGE_ORDER.map((stage) => {
              const reached = STAGE_ORDER.indexOf(progress.stage) >= STAGE_ORDER.indexOf(stage);
              const active = progress.stage === stage;
              return (
                <div key={stage} className="flex items-center gap-1.5">
                  {reached && (!active || stage === 'done') ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-risk-minimal flex-shrink-0" />
                  ) : active ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-brand-600 flex-shrink-0" />
                  ) : (
                    <div className="w-3.5 h-3.5 border-2 border-border-default rounded-full flex-shrink-0" />
                  )}
                  <span className={`capitalize ${active ? 'text-brand-700 font-medium' : reached ? 'text-text-secondary' : 'text-text-muted'}`}>
                    {stage}
                  </span>
                </div>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
