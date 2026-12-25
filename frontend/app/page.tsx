'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity, AlertCircle, BookOpen, Brain, CheckCircle2, ChevronDown,
  ChevronLeft, ChevronRight, ChevronUp, Compass, Crosshair, Download, Eye, EyeOff, FileText,
  Flame, FolderOpen, Globe, Info, Layers, Loader2, Play, RotateCcw, ScanLine, ShieldAlert,
  SlidersHorizontal, Upload,
} from 'lucide-react';
import dynamic from 'next/dynamic';
import type { Gradcam3dSurface } from '@/components/PlotlyBrainViewer';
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
type Model = {
  id: CorrectedModel;
  name: string;
  checkpoint: string;
  available: boolean;
  gradcam_supported?: boolean;
  gradcam_target_layer?: string | null;
  gradcam_approx_cpu_seconds?: number | null;
};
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
type GradcamResult = {
  model: string;
  checkpoint_sha256: string;
  target_layer: string;
  target_class: number;
  target_class_code: string;
  target_class_name: string;
  status: 'ok' | 'target_absent' | 'uninformative';
  status_reason: string;
  n_support_voxels: number;
  n_active_windows: number;
  raw_max: number;
  runtime_seconds: number;
  device: string;
  experimental_notice: string;
};
type GradcamEntry = {
  state: 'idle' | 'queued' | 'running' | 'completed' | 'failed';
  target_class: number;
  result?: GradcamResult;
  error?: string;
};
type Gradcam3dPayload = {
  model: string;
  model_name: string;
  target_class: number;
  target_class_code: string;
  target_class_name: string;
  target_layer: string;
  status: 'ok' | 'target_absent' | 'uninformative' | 'empty_above_threshold';
  status_reason: string;
  threshold: number;
  shell_levels: number[];
  surfaces: Gradcam3dSurface[];
  peak_voxel: [number, number, number] | null;
  peak_world_mm: [number, number, number] | null;
  peak_value: number;
  voxels_above_threshold: number;
  total_vertices: number;
  total_faces: number;
  extraction_seconds: number;
  payload_bytes_estimate: number;
  normalization_note: string;
  experimental_notice: string;
};
type AtlasRunStatus = {
  state: 'idle' | 'queued' | 'running' | 'completed' | 'failed';
  method?: string;
  case_id?: string;
  from_cache?: boolean;
  elapsed_seconds?: number;
  qc_passed?: boolean;
  suppress_atlas_interpretation?: boolean;
  template_shape?: [number, number, number];
  template_orientation?: string[];
  template_edition?: string;
  atlas_edition?: string;
  probability_threshold_pct?: number;
  atlas_license?: string;
  disclaimer?: string;
  error?: string;
  qc?: {
    qc_passed: boolean;
    status: string;
    failure_reasons: string[];
    metrics: {
      whole_brain_dice?: number | null;
      healthy_brain_dice?: number | null;
      healthy_ncc?: number | null;
      brain_centroid_shift_mm?: number | null;
      lr_hemisphere_agreement_pct?: number | null;
      discrete_labels_preserved?: boolean;
      jacobian?: {
        pct_nonpositive_healthy?: number | null;
        min_det_j_healthy?: number | null;
      } | null;
    };
  };
};
type AtlasRegionHit = {
  label_id: number;
  region_name: string;
  lobe?: string;
  voxels: number;
  pct_of_compartment: number;
};
type AtlasCompartmentContext = {
  present: boolean;
  native_voxels: number;
  native_volume_ml: number;
  hemisphere: {
    left_pct: number;
    right_pct: number;
    midline_pct: number;
    lateralization: string;
  };
  top_cortical_regions: AtlasRegionHit[];
  top_subcortical_regions: AtlasRegionHit[];
  unlabeled_atlas_pct: number;
};
type AtlasContextPayload = {
  case_id: string;
  model: string;
  model_name: string;
  atlas_available: boolean;
  status: string;
  qc_passed: boolean;
  atlas_edition: string;
  template_edition: string;
  probability_threshold_pct: number;
  atlas_license: string;
  disclaimer: string;
  suppression_reasons: string[];
  compartments: Record<string, AtlasCompartmentContext>;
};
type CoordSpace = 'patient' | 'template';
type ViewerContextSummary = {
  presentation: '3d' | 'slice';
  overlay: 'segmentation' | 'difference' | 'gradcam';
  gradcamClassCode?: string;
  gradcamLayer?: string;
  gradcamActive?: boolean;
};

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
  const [coordSpace, setCoordSpace] = useState<CoordSpace>('patient');
  const [atlasStatus, setAtlasStatus] = useState<AtlasRunStatus>({ state: 'idle' });
  const [atlasSubmitting, setAtlasSubmitting] = useState(false);
  const [viewerContext, setViewerContext] = useState<ViewerContextSummary>({
    presentation: '3d',
    overlay: 'segmentation',
  });

  const handleViewerContextChange = useCallback((next: ViewerContextSummary) => {
    setViewerContext(prev => (
      prev.presentation === next.presentation &&
      prev.overlay === next.overlay &&
      prev.gradcamClassCode === next.gradcamClassCode &&
      prev.gradcamLayer === next.gradcamLayer &&
      prev.gradcamActive === next.gradcamActive
        ? prev
        : next
    ));
  }, []);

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

  // Reset coordinate space & atlas status on new batch
  useEffect(() => {
    setCoordSpace('patient');
    setAtlasStatus({ state: 'idle' });
    setAtlasSubmitting(false);
  }, [batch?.id]);

  // Passive sync + active polling for opt-in standard-brain registration
  const isAtlasPolling = atlasStatus.state === 'queued' || atlasStatus.state === 'running';
  useEffect(() => {
    if (!batch?.id) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const runId = batch.id;
    async function syncAtlas() {
      try {
        const res = await api<AtlasRunStatus>(`/runs/${runId}/atlas`);
        if (!alive) return;
        setAtlasStatus(res);
        if (res.state === 'completed' && !res.qc_passed) {
          setCoordSpace('patient');
        }
        if (res.state === 'queued' || res.state === 'running') {
          timer = setTimeout(() => void syncAtlas(), 2500);
        }
      } catch {
        // Keep polling on transient proxy timeouts while registration is in flight.
        if (alive && isAtlasPolling) {
          timer = setTimeout(() => void syncAtlas(), 3000);
        }
      }
    }
    void syncAtlas();
    return () => {
      alive = false;
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [batch?.id, isAtlasPolling]);

  async function requestAtlasRegistration() {
    if (!batch?.id) return;
    setAtlasSubmitting(true);
    try {
      const res = await api<AtlasRunStatus>(`/runs/${batch.id}/atlas`, { method: 'POST' });
      setAtlasStatus(res);
      if (res.state === 'completed' && res.qc_passed) {
        setCoordSpace('template');
      }
    } catch (failure) {
      setAtlasStatus({
        state: 'failed',
        error: (failure as Error).message,
      });
    } finally {
      setAtlasSubmitting(false);
    }
  }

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
  const totalModelsCount = Math.max(models.length, 3);
  const pdfCoverageLabel =
    completed >= totalModelsCount
      ? `All ${totalModelsCount} models`
      : `Partial (${completed}/${totalModelsCount})`;
  const activeOverlaySummary =
    viewerContext.overlay === 'gradcam'
      ? `Exp. Grad-CAM · ${viewerContext.gradcamClassCode ?? 'Class'}${viewerContext.gradcamLayer ? ` (${viewerContext.gradcamLayer})` : ''}`
      : viewerContext.overlay === 'difference'
      ? `Model Differences (${completed} models)`
      : '5-Label Segmentation';
  const activePresentationLabel = viewerContext.presentation === '3d' ? '3D' : 'MRI Slices';

  return (
    <main className="min-h-screen bg-surface-page text-text-primary">
      {/* Workstation Header */}
      <header className="border-b border-border-subtle bg-surface-card/95 backdrop-blur-md sticky top-0 z-20 shadow-sm">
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
                Post-treatment glioma MRI · 5-label segmentation &amp; anatomical review
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 sm:gap-3 shrink-0">
            <a
              href="#measurement-glossary"
              className="hidden sm:inline-flex items-center gap-1.5 text-xs font-medium text-text-secondary hover:text-brand-700 px-2.5 py-1.5 rounded-lg border border-border-default hover:border-brand-300 bg-surface-card transition-colors min-h-[32px]"
            >
              <BookOpen className="w-3.5 h-3.5" />
              Glossary
            </a>
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-amber-900 px-2.5 py-1 rounded-full bg-amber-50 border border-amber-300">
              <ShieldAlert className="w-3.5 h-3.5 text-amber-700 shrink-0" />
              <span>Research use only</span>
            </span>
            <span className="hidden sm:inline text-xs font-mono text-text-tertiary tabular-nums">v2.2.0</span>
          </div>
        </div>

        {/* Coordinated Light-Toned Clinical Study / Model / Space / Overlay Context Bar */}
        {activeCaseId && (
          <div
            aria-label="Active study, model, coordinate space, and overlay status"
            className="border-t border-slate-200 bg-slate-50/95 text-slate-900"
          >
            <div className="max-w-7xl mx-auto px-4 sm:px-6 py-2 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 text-xs">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 min-w-0">
                {/* 1. Active Scan */}
                <div className="inline-flex items-center gap-1.5 min-w-0">
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                    Scan
                  </span>
                  <span className="font-mono font-semibold text-slate-900 bg-white border border-slate-200 px-2 py-0.5 rounded-md truncate max-w-[200px] sm:max-w-none">
                    {activeCaseId}
                  </span>
                  {current?.result && (
                    <span className={`hidden sm:inline-flex items-center gap-1 text-[10px] font-semibold px-2 py-0.5 rounded-full border ${
                      current.result.reference_dice
                        ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                        : 'bg-slate-100 text-slate-700 border-slate-200'
                    }`}>
                      {current.result.reference_dice ? 'Ref mask' : 'No ref'}
                    </span>
                  )}
                </div>

                {/* 2. Active Model */}
                {currentModel && (
                  <div className="inline-flex items-center gap-1.5">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                      Model
                    </span>
                    <span className="inline-flex items-center gap-1.5 font-semibold text-brand-900 bg-brand-50 border border-brand-200 px-2 py-0.5 rounded-md">
                      <Layers className="w-3 h-3 text-brand-700 shrink-0" />
                      {currentModel.name}
                    </span>
                  </div>
                )}

                {/* 3. Active Coordinate Space */}
                <div className="inline-flex items-center gap-1.5">
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                    Space
                  </span>
                  <span className={`inline-flex items-center gap-1 font-semibold px-2 py-0.5 rounded-md border ${
                    coordSpace === 'template'
                      ? 'bg-teal-50 text-teal-900 border-teal-200'
                      : 'bg-white text-slate-800 border-slate-200'
                  }`}>
                    {coordSpace === 'template' ? (
                      <>
                        <Globe className="w-3 h-3 text-teal-700 shrink-0" />
                        Standard Brain (MNI)
                      </>
                    ) : (
                      <>
                        <Compass className="w-3 h-3 text-slate-600 shrink-0" />
                        Patient Native
                      </>
                    )}
                  </span>
                </div>

                {/* 4. Active Overlay & Presentation */}
                {hasActiveResult && (
                  <div className="inline-flex items-center gap-1.5">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                      View
                    </span>
                    <span className={`inline-flex items-center gap-1 font-medium px-2 py-0.5 rounded-md border ${
                      viewerContext.overlay === 'gradcam'
                        ? 'bg-amber-50 text-amber-950 border-amber-300'
                        : viewerContext.overlay === 'difference'
                        ? 'bg-pink-50 text-pink-900 border-pink-200'
                        : 'bg-white text-slate-800 border-slate-200'
                    }`}>
                      <span>{activePresentationLabel}</span>
                      <span className="text-slate-400">·</span>
                      <span>{activeOverlaySummary}</span>
                    </span>
                  </div>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2 shrink-0">
                {hasActiveResult && currentId && currentModel && batch && (
                  <>
                    <a
                      href={`/api/jobs/${currentId}/prediction`}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-white hover:bg-slate-100 border border-slate-300 text-slate-800 font-medium transition-colors min-h-[30px]"
                      title={`Download native-grid NIfTI segmentation predicted by ${currentModel.name}`}
                    >
                      <Download className="w-3.5 h-3.5 text-slate-600" />
                      <span className="hidden sm:inline">NIfTI</span>
                    </a>
                    <a
                      href={`/api/runs/${batch.id}/report`}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-brand-700 hover:bg-brand-800 text-white font-semibold shadow-sm transition-colors min-h-[30px]"
                      title={`Download unified Case Comparison Research PDF (${pdfCoverageLabel})`}
                    >
                      <FileText className="w-3.5 h-3.5" />
                      <span>Case PDF</span>
                      <span className="hidden md:inline text-[10px] font-medium bg-white/15 px-1.5 py-0.2 rounded">
                        {pdfCoverageLabel}
                      </span>
                    </a>
                  </>
                )}
                <button
                  type="button"
                  onClick={() => setShowInputDrawer(open => !open)}
                  aria-expanded={showInputDrawer}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-white hover:bg-slate-100 border border-slate-300 text-slate-800 font-medium transition-colors min-h-[30px]"
                >
                  <FolderOpen className="w-3.5 h-3.5 text-slate-600" />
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
                  coordSpace={coordSpace}
                  onCoordSpaceChange={setCoordSpace}
                  atlasStatus={atlasStatus}
                  atlasSubmitting={atlasSubmitting}
                  onRequestAtlas={requestAtlasRegistration}
                  onContextChange={handleViewerContextChange}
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

            {/* Prominent Navy Model-Agreement & Unified Case-Report Export Banner */}
            <ModelAgreementBanner
              key={currentId}
              jobId={currentId}
              runId={batch.id}
              caseId={current.case_id}
              activeModel={currentModel}
              completed={completed}
              totalModels={totalModelsCount}
              models={models}
            />

            {/* Exploratory Standard-Brain Atlas Context (QC-Gated Harvard-Oxford) */}
            <AtlasContextPanel
              jobId={currentId}
              activeModel={currentModel}
              atlasStatus={atlasStatus}
              atlasSubmitting={atlasSubmitting}
              coordSpace={coordSpace}
              onRequestAtlas={requestAtlasRegistration}
              onSwitchToTemplate={() => setCoordSpace('template')}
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

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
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
                    <span className="font-mono font-semibold text-text-primary tabular-nums whitespace-nowrap">
                      {vols.wt.toFixed(1)} mL
                    </span>
                  </div>
                  <div>
                    <span className="block text-[10px] uppercase tracking-wider text-text-tertiary">RC</span>
                    <span className="font-mono font-semibold text-text-primary tabular-nums whitespace-nowrap">
                      {vols.rc.toFixed(1)} mL
                    </span>
                  </div>
                  <div title="Single-scan Macro-4 All-State Dice against the supplied reference annotation">
                    <span className="block text-[10px] uppercase tracking-wider text-text-tertiary whitespace-nowrap">
                      {job.result?.macro4_dice !== undefined ? 'Dice (Ref)' : 'Ref Dice'}
                    </span>
                    <span className="font-mono font-semibold text-brand-700 tabular-nums whitespace-nowrap">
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
// DARK RADIOLOGY VIEWER (PATIENT NATIVE & MNI TEMPLATE · 3D + SLICES + 3D/2D GRAD-CAM)
// ============================================================================

function ViewerPanel({
  jobId,
  caseKey,
  caseId,
  model,
  result,
  completed,
  coordSpace,
  onCoordSpaceChange,
  atlasStatus,
  atlasSubmitting,
  onRequestAtlas,
  onContextChange,
}: {
  jobId: string;
  caseKey: string;
  caseId: string;
  model: Model;
  result: Result;
  completed: number;
  coordSpace: CoordSpace;
  onCoordSpaceChange: (space: CoordSpace) => void;
  atlasStatus: AtlasRunStatus;
  atlasSubmitting: boolean;
  onRequestAtlas: () => Promise<void>;
  onContextChange: (summary: ViewerContextSummary) => void;
}) {
  const [presentation, setPresentation] = useState<'3d' | 'slice'>('3d');
  const [overlayMode, setOverlayMode] = useState<'segmentation' | 'difference' | 'gradcam'>('segmentation');
  const [show, setShow] = useState(true);
  const [opacity, setOpacity] = useState(0.65);
  const [axis, setAxis] = useState(2);
  const [slice, setSlice] = useState<number | null>(null);
  const [viewMode, setViewMode] = useState<'radiological' | 'anatomical'>('radiological');
  const [hiddenClasses, setHiddenClasses] = useState<Record<string, boolean>>({});
  const [gcClass, setGcClass] = useState<number>(3);
  const [gcEntries, setGcEntries] = useState<Record<number, GradcamEntry>>({});
  const [gcSubmitting, setGcSubmitting] = useState(false);

  // Feature 3: Patient-native 3D scalar Grad-CAM controls & cached surface payload
  const [gcThreshold, setGcThreshold] = useState<number>(0.35);
  const [gc3dOpacity, setGc3dOpacity] = useState<number>(0.85);
  const [gcVisible, setGcVisible] = useState<boolean>(true);
  const [gcShowBackdrop, setGcShowBackdrop] = useState<boolean>(true);
  const [gc3dData, setGc3dData] = useState<Gradcam3dPayload | null>(null);
  const [gc3dLoading, setGc3dLoading] = useState<boolean>(false);
  const [gc3dError, setGc3dError] = useState<string | null>(null);

  const supportsGradcam = model.gradcam_supported ?? (model.id === 'attention_unet' || model.id === 'nnunet');
  const gradcamLayerLabel =
    model.gradcam_target_layer ??
    (model.id === 'attention_unet' ? 'model.1.merge' : model.id === 'nnunet' ? 'decoder.stages.4' : '');
  const gradcamApproxSeconds =
    model.gradcam_approx_cpu_seconds ?? (model.id === 'nnunet' ? 70 : 55);
  const atlasVerified = atlasStatus.state === 'completed' && Boolean(atlasStatus.qc_passed);
  const activeJobRef = useRef(jobId);
  activeJobRef.current = jobId;
  const resultClassesRef = useRef(result.classes);
  resultClassesRef.current = result.classes;

  // Reset per-compartment visibility & slice when switching to a brand-new case
  useEffect(() => {
    setHiddenClasses({});
    setSlice(null);
  }, [caseKey]);

  // Reset slice index cleanly only when toggling coordinate spaces so bounds stay valid
  useEffect(() => {
    setSlice(null);
  }, [coordSpace]);

  // Leave Patient-Native-only overlay modes when switching into Standard Brain (MNI) space
  useEffect(() => {
    if (coordSpace === 'template' && overlayMode !== 'segmentation') {
      setOverlayMode('segmentation');
    }
  }, [coordSpace, overlayMode]);

  // Strictly clear previous model's attribution whenever active prediction job or model changes
  // (keyed strictly on [jobId, model.id] so 2s sibling-model batch polling never resets active Grad-CAM)
  useEffect(() => {
    setGcEntries({});
    setGcSubmitting(false);
    setGc3dData(null);
    setGc3dError(null);
    setGc3dLoading(false);
    setOverlayMode(current => (current === 'gradcam' ? 'segmentation' : current));
    const preferred = COMPARTMENT_ORDER
      .map(code => resultClassesRef.current.find(item => item.code === code))
      .find(item => item && item.volume_ml > 0);
    if (preferred) setGcClass(preferred.value);
  }, [jobId, model.id]);

  // Clear stale 3D Grad-CAM payload immediately on target-class change
  useEffect(() => {
    setGc3dData(null);
    setGc3dError(null);
  }, [gcClass]);

  // Leave model-specific modes cleanly when switching models or when peers are unavailable
  useEffect(() => {
    if (overlayMode === 'difference' && (completed < 2 || coordSpace === 'template')) {
      setOverlayMode('segmentation');
    }
    if (overlayMode === 'gradcam' && (!supportsGradcam || coordSpace === 'template')) {
      setOverlayMode('segmentation');
    }
  }, [overlayMode, completed, supportsGradcam, coordSpace]);

  // Passive status lookup + cleanup-safe async polling only for Grad-CAM-supported models
  const activeGcEntry: GradcamEntry = gcEntries[gcClass] ?? { state: 'idle', target_class: gcClass };
  const isGcPolling = activeGcEntry.state === 'queued' || activeGcEntry.state === 'running';

  useEffect(() => {
    if (!supportsGradcam || overlayMode !== 'gradcam' || coordSpace !== 'patient') return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const reqJobId = jobId;
    const reqClass = gcClass;
    async function syncStatus() {
      try {
        const entry = await api<GradcamEntry>(`/jobs/${reqJobId}/gradcam/${reqClass}`);
        if (!alive || activeJobRef.current !== reqJobId) return;
        setGcEntries(prev => ({ ...prev, [reqClass]: entry }));
        if (entry.state === 'queued' || entry.state === 'running') {
          timer = setTimeout(() => void syncStatus(), 2000);
        }
      } catch {
        // Keep polling on transient proxy timeouts while Grad-CAM is in flight.
        if (alive && isGcPolling && activeJobRef.current === reqJobId) {
          timer = setTimeout(() => void syncStatus(), 3000);
        }
      }
    }
    void syncStatus();
    return () => {
      alive = false;
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [supportsGradcam, overlayMode, coordSpace, jobId, gcClass, isGcPolling]);

  const gcMatchesActiveModel = activeGcEntry.result?.model === model.id;
  const gcReadyOk =
    coordSpace === 'patient' &&
    overlayMode === 'gradcam' &&
    activeGcEntry.state === 'completed' &&
    gcMatchesActiveModel &&
    activeGcEntry.result?.status === 'ok';
  const gcSuppressed =
    coordSpace === 'patient' &&
    overlayMode === 'gradcam' &&
    activeGcEntry.state === 'completed' &&
    gcMatchesActiveModel &&
    activeGcEntry.result?.status !== 'ok';

  // Fetch true native-space 3D scalar Grad-CAM isosurfaces whenever Grad-CAM is ready in Patient Native space
  useEffect(() => {
    if (!gcReadyOk || !supportsGradcam) {
      setGc3dData(null);
      setGc3dLoading(false);
      setGc3dError(null);
      return;
    }
    let alive = true;
    const reqJobId = jobId;
    const reqClass = gcClass;
    const timer = setTimeout(async () => {
      setGc3dLoading(true);
      setGc3dError(null);
      try {
        const payload = await api<Gradcam3dPayload>(
          `/jobs/${reqJobId}/gradcam/${reqClass}/surfaces?threshold=${gcThreshold.toFixed(2)}`,
        );
        if (!alive || activeJobRef.current !== reqJobId) return;
        if (payload.model !== model.id || payload.target_class !== reqClass) return;
        setGc3dData(payload);
      } catch (failure) {
        if (!alive || activeJobRef.current !== reqJobId) return;
        setGc3dData(null);
        setGc3dError((failure as Error).message);
      } finally {
        if (alive && activeJobRef.current === reqJobId) setGc3dLoading(false);
      }
    }, 120);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [gcReadyOk, supportsGradcam, jobId, model.id, gcClass, gcThreshold]);

  async function requestGradcam(targetClass: number) {
    if (!supportsGradcam) return;
    const reqJobId = jobId;
    setGcSubmitting(true);
    try {
      const entry = await api<GradcamEntry>(`/jobs/${reqJobId}/gradcam?target_class=${targetClass}`, {
        method: 'POST',
      });
      if (activeJobRef.current !== reqJobId) return;
      setGcEntries(prev => ({ ...prev, [targetClass]: entry }));
    } catch (failure) {
      if (activeJobRef.current !== reqJobId) return;
      setGcEntries(prev => ({
        ...prev,
        [targetClass]: {
          state: 'failed',
          target_class: targetClass,
          error: (failure as Error).message,
        },
      }));
    } finally {
      if (activeJobRef.current === reqJobId) setGcSubmitting(false);
    }
  }

  // Order legend items consistently (ET, NETC, SNFH, RC)
  const orderedClasses = COMPARTMENT_ORDER
    .map(code => result.classes.find(item => item.code === code))
    .filter((item): item is Label => Boolean(item));
  const displayClasses = orderedClasses.length ? orderedClasses : result.classes;
  const activeGcLabel = displayClasses.find(item => item.value === gcClass);

  // Sync top clinical context bar whenever presentation / overlay / class / layer changes
  useEffect(() => {
    onContextChange({
      presentation,
      overlay: overlayMode,
      gradcamClassCode: activeGcLabel?.code,
      gradcamLayer: activeGcEntry.result?.target_layer ?? gradcamLayerLabel,
      gradcamActive: gcReadyOk && gcVisible,
    });
  }, [
    onContextChange,
    presentation,
    overlayMode,
    activeGcLabel?.code,
    activeGcEntry.result?.target_layer,
    gradcamLayerLabel,
    gcReadyOk,
    gcVisible,
  ]);

  const activeShape =
    coordSpace === 'template' && atlasStatus.template_shape
      ? atlasStatus.template_shape
      : result.shape;
  const activeOrientation =
    coordSpace === 'template' && atlasStatus.template_orientation
      ? atlasStatus.template_orientation
      : result.orientation;
  const maxSlice = Math.max(0, (activeShape[axis] ?? 1) - 1);
  const index = Math.min(Math.max(0, slice ?? Math.floor((activeShape[axis] ?? 1) / 2)), maxSlice);
  const anyHidden = Object.values(hiddenClasses).some(Boolean);

  function toggleClassVisibility(code: string) {
    setHiddenClasses(prev => ({ ...prev, [code]: !prev[code] }));
  }

  function handleResetGradcamControls() {
    setGcThreshold(0.35);
    setGc3dOpacity(0.85);
    setOpacity(0.65);
    setGcVisible(true);
    setGcShowBackdrop(true);
  }

  function handleJumpToPeakSlice() {
    if (!gc3dData?.peak_voxel) return;
    const peakIndex = gc3dData.peak_voxel[axis];
    if (typeof peakIndex === 'number' && Number.isFinite(peakIndex)) {
      setSlice(Math.min(Math.max(0, peakIndex), maxSlice));
      setPresentation('slice');
    }
  }

  function handleSelectTemplateSpace() {
    if (atlasVerified) {
      onCoordSpaceChange('template');
    } else if (atlasStatus.state === 'idle' || atlasStatus.state === 'failed') {
      void onRequestAtlas();
    }
  }

  const show3dGradcam =
    presentation === '3d' &&
    coordSpace === 'patient' &&
    overlayMode === 'gradcam' &&
    gcReadyOk &&
    gcVisible &&
    gc3dData?.status === 'ok' &&
    (gc3dData.surfaces?.length ?? 0) > 0;

  return (
    <section className={CARD + ' overflow-hidden'} aria-label="MRI and 3D segmentation viewer">
      {/* Row 1: Title + Coordinate Space Toggle + View Presentation (3D / MRI Slices) */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 sm:px-5 py-3 border-b border-border-subtle bg-surface-card">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-8 h-8 rounded-lg bg-brand-50 border border-brand-100 grid place-items-center shrink-0">
            <Brain className="w-4 h-4 text-brand-700" />
          </div>
          <div className="min-w-0">
            <h2 className="text-sm sm:text-base font-semibold tracking-tight text-text-primary truncate">
              {overlayMode === 'gradcam'
                ? presentation === '3d'
                  ? '3D & Slice Experimental Grad-CAM'
                  : 'MRI Slice Experimental Grad-CAM'
                : overlayMode === 'difference'
                ? 'Cross-Model Disagreement Slices'
                : presentation === '3d'
                ? coordSpace === 'template'
                  ? 'Standard-Brain 3D Viewer (MNI152NLin6Asym)'
                  : 'Patient-Native 3D Anatomical Viewer'
                : coordSpace === 'template'
                ? 'Standard-Brain MRI Slices (MNI152NLin6Asym)'
                : 'Patient-Native T1c MRI Slices'}
            </h2>
            <p className="text-xs text-text-tertiary truncate">
              <span className="font-semibold text-brand-700">{model.name}</span> · <span className="font-mono">{caseId}</span> ·{' '}
              {coordSpace === 'template' ? 'Verified MNI152NLin6Asym template space' : 'Authoritative native MRI space'}
            </p>
          </div>
        </div>

        {/* Presentation (3D vs Slices) + Coordinate Space (Patient Native vs Standard Brain MNI) */}
        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="Coordinate space"
            className="inline-flex rounded-lg bg-surface-muted p-0.5 border border-border-subtle"
          >
            <button
              type="button"
              aria-pressed={coordSpace === 'patient'}
              onClick={() => onCoordSpaceChange('patient')}
              className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-semibold rounded-md transition-colors min-h-[28px] ${
                coordSpace === 'patient'
                  ? 'bg-surface-card text-brand-800 shadow-sm'
                  : 'text-text-secondary hover:text-text-primary'
              }`}
            >
              <Compass className="w-3.5 h-3.5" />
              Patient Native
            </button>
            <button
              type="button"
              aria-pressed={coordSpace === 'template'}
              disabled={atlasSubmitting || atlasStatus.state === 'queued' || atlasStatus.state === 'running' || (atlasStatus.state === 'completed' && !atlasStatus.qc_passed)}
              onClick={handleSelectTemplateSpace}
              title={
                atlasVerified
                  ? 'Switch to verified MNI152NLin6Asym standard-brain view'
                  : atlasStatus.state === 'completed' && !atlasStatus.qc_passed
                  ? 'Standard-brain view suppressed because registration QC failed'
                  : 'Run verified lesion-masked MNI152NLin6Asym registration (~75s CPU, cached)'
              }
              className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-semibold rounded-md transition-colors min-h-[28px] disabled:opacity-60 ${
                coordSpace === 'template'
                  ? 'bg-teal-700 text-white shadow-sm'
                  : 'text-text-secondary hover:text-teal-900'
              }`}
            >
              {atlasSubmitting || atlasStatus.state === 'queued' || atlasStatus.state === 'running' ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Globe className="w-3.5 h-3.5" />
              )}
              <span>
                {atlasStatus.state === 'queued' || atlasStatus.state === 'running'
                  ? 'Registering MNI…'
                  : atlasVerified
                  ? 'Standard Brain (MNI)'
                  : atlasStatus.state === 'completed' && !atlasStatus.qc_passed
                  ? 'MNI QC Failed'
                  : 'Standard Brain (MNI)'}
              </span>
            </button>
          </div>

          <div
            role="group"
            aria-label="Viewer presentation"
            className="inline-flex rounded-lg bg-surface-muted p-0.5 border border-border-subtle"
          >
            <button
              type="button"
              aria-pressed={presentation === '3d'}
              disabled={overlayMode === 'difference'}
              onClick={() => setPresentation('3d')}
              title={overlayMode === 'difference' ? 'Cross-model disagreement is shown on MRI slices' : 'Show interactive 3D surfaces'}
              className={`px-2.5 py-1 text-xs font-semibold rounded-md transition-colors min-h-[28px] disabled:opacity-45 ${
                presentation === '3d'
                  ? 'bg-surface-card text-brand-800 shadow-sm'
                  : 'text-text-secondary hover:text-text-primary'
              }`}
            >
              3D View
            </button>
            <button
              type="button"
              aria-pressed={presentation === 'slice'}
              onClick={() => setPresentation('slice')}
              className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-semibold rounded-md transition-colors min-h-[28px] ${
                presentation === 'slice'
                  ? 'bg-surface-card text-brand-800 shadow-sm'
                  : 'text-text-secondary hover:text-text-primary'
              }`}
            >
              <ScanLine className="w-3.5 h-3.5" />
              MRI Slices
            </button>
          </div>
        </div>
      </div>

      {/* Row 2: Overlay Layer Selector (Segmentation | Model Differences | Grad-CAM) + View Mode */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 px-4 sm:px-5 py-2 border-b border-border-subtle bg-slate-50/80">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-text-tertiary">
            Overlay:
          </span>
          <div
            role="group"
            aria-label="Overlay layer mode"
            className="inline-flex flex-wrap rounded-lg bg-white p-0.5 border border-border-default shadow-sm"
          >
            <button
              type="button"
              aria-pressed={overlayMode === 'segmentation'}
              onClick={() => setOverlayMode('segmentation')}
              className={`px-2.5 py-1 text-xs font-semibold rounded-md transition-colors min-h-[26px] ${
                overlayMode === 'segmentation'
                  ? 'bg-brand-600 text-white shadow-sm'
                  : 'text-text-secondary hover:text-text-primary'
              }`}
            >
              5-Label Segmentation
            </button>
            {completed >= 2 && (
              <button
                type="button"
                aria-pressed={overlayMode === 'difference'}
                disabled={coordSpace === 'template'}
                onClick={() => { setOverlayMode('difference'); setPresentation('slice'); }}
                title={coordSpace === 'template' ? 'Switch to Patient Native space to inspect voxel-level model differences' : 'Inspect disagreement across completed models'}
                className={`px-2.5 py-1 text-xs font-semibold rounded-md transition-colors min-h-[26px] disabled:opacity-45 ${
                  overlayMode === 'difference'
                    ? 'bg-pink-600 text-white shadow-sm'
                    : 'text-text-secondary hover:text-pink-800'
                }`}
              >
                Model Differences
              </button>
            )}
            {supportsGradcam ? (
              <button
                type="button"
                aria-pressed={overlayMode === 'gradcam'}
                disabled={coordSpace === 'template'}
                onClick={() => setOverlayMode('gradcam')}
                title={
                  coordSpace === 'template'
                    ? 'Template-space Grad-CAM is a separate future milestone; switch to Patient Native space'
                    : `Opt-in experimental 2D & 3D Grad-CAM (${gradcamLayerLabel}) for ${model.name} only`
                }
                className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-semibold rounded-md transition-colors min-h-[26px] disabled:opacity-45 ${
                  overlayMode === 'gradcam'
                    ? 'bg-amber-600 text-white shadow-sm'
                    : 'text-amber-900 hover:bg-amber-50'
                }`}
              >
                <Flame className="w-3.5 h-3.5" />
                Grad-CAM (Exp.)
              </button>
            ) : (
              <span
                className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium text-text-muted"
                title="SwinUNETR Grad-CAM remains withheld under predeclared C8 CPU runtime criteria."
              >
                <Flame className="w-3 h-3" />
                Grad-CAM withheld ({model.name})
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {presentation === '3d' && (
            <button
              type="button"
              onClick={() => setViewMode(viewMode === 'radiological' ? 'anatomical' : 'radiological')}
              title="Toggle between standard clinical Radiological convention (patient R on viewer left) and Anatomical mirror view."
              className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-lg border border-border-default bg-white text-text-secondary hover:border-brand-300 hover:text-text-primary capitalize transition-colors min-h-[28px]"
            >
              <Eye className="w-3.5 h-3.5" />
              {viewMode}
            </button>
          )}

          {overlayMode === 'segmentation' && (
            <label
              className={`inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-lg border cursor-pointer transition-colors min-h-[28px] ${
                show
                  ? 'bg-brand-50 text-brand-800 border-brand-200'
                  : 'bg-white text-text-tertiary border-border-default hover:border-border-strong'
              }`}
            >
              <input
                type="checkbox"
                className="accent-brand-600"
                checked={show}
                onChange={event => setShow(event.target.checked)}
              />
              Show overlay
            </label>
          )}
        </div>
      </div>

      {/* Registration status banner when MNI registration is running, failed, or in template space */}
      {(atlasStatus.state === 'queued' || atlasStatus.state === 'running') && (
        <div className="px-4 sm:px-5 py-2.5 border-b border-teal-200 bg-teal-50/70 text-xs text-teal-950 flex items-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin text-teal-700 shrink-0" />
          <span>
            Running lesion/cavity-masked ANTs SyN registration to <strong>MNI152NLin6Asym</strong> (~75s on CPU, SHA-256 cached) and independent healthy-tissue alignment QC…
          </span>
        </div>
      )}
      {atlasStatus.state === 'failed' && atlasStatus.error && (
        <div className="px-4 sm:px-5 py-2.5 border-b border-red-200 bg-red-50 text-xs text-red-900 flex items-center justify-between gap-2">
          <div className="flex items-start gap-2">
            <AlertCircle className="w-4 h-4 text-red-700 shrink-0 mt-0.5" />
            <span><strong>Standard-brain registration failed:</strong> {atlasStatus.error}</span>
          </div>
          <button
            type="button"
            onClick={() => void onRequestAtlas()}
            className="shrink-0 px-2.5 py-1 rounded-md bg-white border border-red-300 text-red-900 font-semibold hover:bg-red-100"
          >
            Retry
          </button>
        </div>
      )}
      {atlasStatus.state === 'completed' && !atlasStatus.qc_passed && (
        <div className="px-4 sm:px-5 py-2.5 border-b border-amber-300 bg-amber-50 text-xs text-amber-950 flex items-start gap-2">
          <ShieldAlert className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
          <span>
            <strong>Standard-brain view suppressed (Registration QC failed):</strong>{' '}
            {atlasStatus.qc?.failure_reasons?.join('; ') || 'Alignment did not meet independent healthy-brain QC criteria.'} Patient Native view remains authoritative.
          </span>
        </div>
      )}
      {coordSpace === 'template' && atlasVerified && (
        <div className="px-4 sm:px-5 py-2 border-b border-teal-200 bg-teal-50/70 text-xs text-teal-950 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-teal-700 shrink-0" />
            <span>
              <strong>Standard Brain (MNI152NLin6Asym, 1 mm LAS)</strong> — QC verified (Healthy Dice{' '}
              <span className="font-mono">{atlasStatus.qc?.metrics?.healthy_brain_dice?.toFixed(3) ?? '—'}</span>, Healthy NCC{' '}
              <span className="font-mono">{atlasStatus.qc?.metrics?.healthy_ncc?.toFixed(3) ?? '—'}</span>). Volumes in mL stay strictly in Patient Native space; template-space Grad-CAM is deferred.
            </span>
          </div>
          <button
            type="button"
            onClick={() => onCoordSpaceChange('patient')}
            className="shrink-0 text-[11px] font-semibold text-teal-900 underline hover:text-teal-700"
          >
            Return to Patient Native
          </button>
        </div>
      )}

      {/* Experimental Model-Specific Opt-In Grad-CAM Control Strip (2D Slices + Patient 3D) */}
      {overlayMode === 'gradcam' && supportsGradcam && coordSpace === 'patient' && (
        <div className="px-4 sm:px-5 py-3 border-b border-amber-200 bg-amber-50/70 space-y-2.5">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="text-xs text-amber-950 leading-relaxed space-y-1">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="inline-flex items-center gap-1 font-semibold uppercase tracking-wider text-[10px] bg-amber-200/80 text-amber-950 px-2 py-0.5 rounded-full">
                  Experimental · Patient Native Only
                </span>
                <span className="inline-flex items-center gap-1 text-[11px] font-semibold bg-white border border-amber-300 text-amber-950 px-2 py-0.5 rounded-md">
                  Model: {model.name}
                </span>
                <span className="inline-flex items-center gap-1 text-[11px] font-mono bg-white border border-amber-300 text-amber-950 px-2 py-0.5 rounded-md">
                  Layer: {activeGcEntry.result?.target_layer ?? gradcamLayerLabel}
                </span>
                <span className="inline-flex items-center gap-1 text-[11px] font-semibold bg-white border border-amber-300 text-amber-950 px-2 py-0.5 rounded-md">
                  Target: {activeGcLabel ? `${activeGcLabel.name} (${activeGcLabel.code})` : `Class ${gcClass}`}
                </span>
              </div>
              <p>
                {model.id === 'nnunet'
                  ? 'Single unflipped canonical-view Grad-CAM on decoder.stages.4 using nnU-Net v2’s own saved prediction as support.'
                  : 'Positive class-evidence Grad-CAM on model.1.merge using Attention U-Net M3E’s own saved prediction as support.'}{' '}
                Both <strong>MRI Slices</strong> and <strong>3D View</strong> render the exact same saved native-space float32 scalar heatmap (nested isosurfaces in physical RAS mm; never colored segmentation meshes). Values are per-case, per-class max-normalized relative positive evidence in [0, 1].
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Grad-CAM target class">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-amber-900 mr-1">Target class:</span>
              {displayClasses.map(label => {
                const isActive = label.value === gcClass;
                const absent = label.volume_ml <= 0;
                return (
                  <button
                    key={label.code}
                    type="button"
                    aria-pressed={isActive}
                    onClick={() => setGcClass(label.value)}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-medium transition-colors min-h-[28px] ${
                      isActive
                        ? 'bg-amber-700 text-white border-amber-800 shadow-sm'
                        : 'bg-white text-text-primary border-amber-200 hover:border-amber-400'
                    }`}
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-sm ring-1 ring-slate-900/25 shrink-0"
                      style={{ backgroundColor: label.color }}
                    />
                    <span>{label.code}</span>
                    <span className={`font-mono text-[10px] ${isActive ? 'text-amber-100' : 'text-text-tertiary'}`}>
                      {absent ? 'absent' : `${label.volume_ml.toFixed(1)} mL`}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {activeGcEntry.state === 'queued' || activeGcEntry.state === 'running' ? (
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-amber-900 bg-white border border-amber-300 px-3 py-1.5 rounded-lg">
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-700" />
                  Computing {model.name} {activeGcLabel?.code ?? `class ${gcClass}`} Grad-CAM (~{gradcamApproxSeconds}s CPU)…
                </span>
              ) : (
                <button
                  type="button"
                  disabled={gcSubmitting}
                  onClick={() => void requestGradcam(gcClass)}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-lg bg-amber-700 hover:bg-amber-800 text-white shadow-sm transition-colors disabled:opacity-60 min-h-[30px]"
                >
                  <Flame className="w-3.5 h-3.5" />
                  {activeGcEntry.state === 'completed' && gcMatchesActiveModel
                    ? `Refresh ${activeGcLabel?.code ?? ''} Grad-CAM`
                    : `Generate ${activeGcLabel?.code ?? ''} Grad-CAM`}
                </button>
              )}
            </div>
          </div>

          {/* 3D & Slice Grad-CAM Display Controls (Threshold, Visibility, Backdrop, Peak Jump, Reset) */}
          {gcReadyOk && (
            <div className="rounded-lg bg-white/90 border border-amber-200 px-3 py-2 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 text-xs text-amber-950">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
                <label className="inline-flex items-center gap-1.5 font-medium cursor-pointer">
                  <input
                    type="checkbox"
                    className="accent-amber-700"
                    checked={gcVisible}
                    onChange={event => setGcVisible(event.target.checked)}
                  />
                  <span>{presentation === '3d' ? 'Show 3D isosurfaces' : 'Show slice heatmap'}</span>
                </label>

                {presentation === '3d' && (
                  <>
                    <label className="inline-flex items-center gap-2 font-medium">
                      <SlidersHorizontal className="w-3.5 h-3.5 text-amber-700" />
                      <span>Threshold</span>
                      <input
                        type="range"
                        min={0.15}
                        max={0.85}
                        step={0.05}
                        value={gcThreshold}
                        className="accent-amber-700 w-24"
                        onChange={event => setGcThreshold(Number(event.target.value))}
                      />
                      <span className="font-mono tabular-nums font-semibold w-9">{gcThreshold.toFixed(2)}</span>
                    </label>
                    <label className="inline-flex items-center gap-1.5 font-medium cursor-pointer">
                      <input
                        type="checkbox"
                        className="accent-brand-600"
                        checked={gcShowBackdrop}
                        onChange={event => setGcShowBackdrop(event.target.checked)}
                      />
                      <span>Dimmed segmentation backdrop</span>
                    </label>
                  </>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {gc3dData?.peak_voxel && (
                  <button
                    type="button"
                    onClick={handleJumpToPeakSlice}
                    title={`Jump MRI slice view to exact physical peak voxel (${gc3dData.peak_voxel.join(', ')})`}
                    className="inline-flex items-center gap-1 px-2 py-1 rounded-md border border-amber-300 bg-amber-50 hover:bg-amber-100 text-amber-950 font-semibold transition-colors"
                  >
                    <Crosshair className="w-3.5 h-3.5" />
                    Jump to Peak Slice
                  </button>
                )}
                <button
                  type="button"
                  onClick={handleResetGradcamControls}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-md border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 font-medium transition-colors"
                >
                  <RotateCcw className="w-3 h-3" />
                  Reset
                </button>
              </div>
            </div>
          )}

          {gc3dLoading && presentation === '3d' && (
            <div className="text-xs text-amber-900 flex items-center gap-1.5">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Extracting nested 3D scalar isosurfaces (threshold {gcThreshold.toFixed(2)})…
            </div>
          )}

          {gc3dError && presentation === '3d' && (
            <div className="rounded-md bg-red-50 border border-red-200 px-3 py-2 text-xs text-red-900 flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-red-700 shrink-0 mt-0.5" />
              <span>{gc3dError}</span>
            </div>
          )}

          {gc3dData && gc3dData.status === 'empty_above_threshold' && presentation === '3d' && (
            <div className="rounded-md bg-slate-900 text-slate-100 border border-slate-700 px-3 py-2 text-xs flex items-start gap-2">
              <Info className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" />
              <span>{gc3dData.status_reason}</span>
            </div>
          )}

          {activeGcEntry.state === 'failed' && activeGcEntry.error && (
            <div className="rounded-md bg-red-50 border border-red-200 px-3 py-2 text-xs text-red-900 flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-red-700 shrink-0 mt-0.5" />
              <span>{activeGcEntry.error}</span>
            </div>
          )}

          {gcSuppressed && activeGcEntry.result && (
            <div className="rounded-md bg-slate-900 text-slate-100 border border-slate-700 px-3 py-2 text-xs flex items-start gap-2">
              <Info className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" />
              <div>
                <strong className="uppercase tracking-wider text-[10px] text-amber-300 mr-1.5">
                  Overlay suppressed ({activeGcEntry.result.status.replace('_', ' ')}):
                </strong>
                <span>{activeGcEntry.result.status_reason}</span>
              </div>
            </div>
          )}

          {gcReadyOk && activeGcEntry.result && model.id === 'attention_unet' && gcClass === 1 && (
            <div className="rounded-md bg-white/90 border border-amber-200 px-3 py-1.5 text-[11px] text-amber-950 flex items-start gap-1.5">
              <Info className="w-3.5 h-3.5 text-amber-700 shrink-0 mt-0.5" />
              <span>
                Note: In Fold 0 feasibility checks, Attention U-Net M3E focal <strong>NETC</strong> maps were diffuse across surrounding tissue (concentration ratio ~0.02) despite passing perturbation sensitivity; interpret with extra caution.
              </span>
            </div>
          )}

          {gcReadyOk && activeGcEntry.result && model.id === 'nnunet' && (gcClass === 4 || gcClass === 1) && (
            <div className="rounded-md bg-white/90 border border-amber-200 px-3 py-1.5 text-[11px] text-amber-950 flex items-start gap-1.5">
              <Info className="w-3.5 h-3.5 text-amber-700 shrink-0 mt-0.5" />
              <span>
                {gcClass === 4
                  ? 'Note: In Fold 0 feasibility checks, nnU-Net v2 Resection Cavity (RC) maps showed a sharp target peak alongside a diffuse low-level background tail (concentration ratio ~0.02–0.05); interpret with extra caution.'
                  : 'Note: In Fold 0 feasibility checks, nnU-Net v2 tiny NETC cores showed sharp spatial focus (SBR > 4,000) with more modest probability deletion drops at 5–10% perturbation; interpret with extra caution.'}
              </span>
            </div>
          )}
        </div>
      )}

      {/* Dark Radiology Canvas Stage */}
      <div
        className="h-[420px] sm:h-[510px] relative"
        style={{ background: 'radial-gradient(ellipse at center, #141d2e 0%, #090e17 100%)' }}
      >
        {presentation === '3d' ? (
          <Brain3DViewer
            jobId={jobId}
            correctedCaseKey={caseKey}
            modelName={model.id}
            showSegmentation={overlayMode === 'gradcam' ? (show3dGradcam ? gcShowBackdrop : show) : show}
            showHeatmap={false}
            segmentationOpacity={overlayMode === 'gradcam' && show3dGradcam ? 0.22 : opacity}
            heatmapOpacity={0}
            viewMode={viewMode}
            viewSpace={coordSpace === 'template' ? 'atlas' : 'native'}
            classLabels={COMPARTMENT_VIEWER_LABELS}
            hiddenClasses={hiddenClasses}
            gradcamSurfaces={show3dGradcam ? gc3dData?.surfaces : undefined}
            gradcamPeakWorldMm={show3dGradcam ? gc3dData?.peak_world_mm : null}
            showGradcam3d={show3dGradcam}
            gradcam3dOpacity={gc3dOpacity}
            gradcam3dLabel={
              show3dGradcam && gc3dData
                ? `${model.name} · ${gc3dData.target_class_code} · ${gc3dData.target_layer}`
                : undefined
            }
            gradcam3dThreshold={show3dGradcam ? gcThreshold : undefined}
          />
        ) : (
          <div className="w-full h-full flex items-center justify-center p-2">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              className="w-full h-full object-contain"
              src={
                overlayMode === 'gradcam'
                  ? gcReadyOk && gcVisible
                    ? `/api/jobs/${jobId}/slice?axis=${axis}&index=${index}&overlay=false&opacity=${opacity}&gradcam_class=${gcClass}&space=patient`
                    : `/api/jobs/${jobId}/slice?axis=${axis}&index=${index}&overlay=false&opacity=${opacity}&space=patient`
                  : `/api/jobs/${jobId}/slice?axis=${axis}&index=${index}&overlay=${show}&opacity=${opacity}&disagreement=${overlayMode === 'difference'}&models=${completed}&space=${coordSpace}`
              }
              alt={
                overlayMode === 'gradcam'
                  ? gcReadyOk && gcVisible
                    ? `Native T1c MRI slice ${index + 1} with experimental ${model.name} Grad-CAM (${gradcamLayerLabel}) for ${activeGcLabel?.code ?? gcClass}`
                    : `Native T1c MRI slice ${index + 1} (no Grad-CAM overlay active)`
                  : overlayMode === 'difference'
                  ? `Native T1c MRI slice highlighting disagreement across ${completed} completed models`
                  : `${coordSpace === 'template' ? 'Standard-brain MNI152NLin6Asym' : 'Native T1c'} MRI slice ${index + 1} of ${activeShape[axis]} with ${model.name} segmentation overlay`
              }
            />
            <div className="absolute top-3 left-3 bg-slate-950/75 backdrop-blur-sm border border-white/15 rounded-md px-2.5 py-1 text-[11px] font-mono text-slate-100">
              {planeNameForAxis(activeOrientation, axis)} · Slice {index + 1}/{activeShape[axis]}
            </div>
            <div className="absolute top-3 right-3 bg-slate-950/75 backdrop-blur-sm border border-white/15 rounded-md px-2.5 py-1 text-[11px] text-slate-200">
              {overlayMode === 'gradcam'
                ? gcReadyOk && gcVisible && activeGcEntry.result
                  ? `Exp. Grad-CAM · ${model.name} · ${activeGcEntry.result.target_class_code} · ${activeGcEntry.result.target_layer}`
                  : `T1c · ${model.name} · Grad-CAM ${activeGcEntry.state === 'completed' && gcMatchesActiveModel ? (gcVisible ? 'suppressed' : 'hidden') : 'not generated'}`
                : overlayMode === 'difference'
                ? `${completed} models compared (Native)`
                : `${coordSpace === 'template' ? 'MNI152NLin6Asym' : 'Native T1c'} · ${model.name}`}
            </div>
          </div>
        )}
      </div>

      {/* Consistent Segmentation / Grad-CAM Legend Strip */}
      <div className="px-4 sm:px-5 py-2.5 border-b border-border-subtle bg-surface-card-hover flex flex-wrap items-center justify-between gap-2.5">
        {overlayMode === 'gradcam' ? (
          <div className="flex flex-wrap items-center justify-between gap-3 w-full text-xs text-text-secondary">
            <div className="flex items-center gap-2.5">
              <span className="font-semibold text-amber-900">Relative positive evidence:</span>
              <span className="font-mono text-[10px]">0.0</span>
              <span
                className="inline-block w-28 h-2.5 rounded-full border border-slate-900/20"
                style={{ background: 'linear-gradient(90deg, #780a28 0%, #dc3220 35%, #fa9b14 70%, #fffaa5 100%)' }}
                aria-hidden="true"
              />
              <span className="font-mono text-[10px]">1.0</span>
            </div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-text-tertiary">
              {gcReadyOk && activeGcEntry.result && (
                <span>
                  {activeGcEntry.result.n_support_voxels.toLocaleString()} pred vox · {activeGcEntry.result.runtime_seconds.toFixed(1)}s ({activeGcEntry.result.device})
                </span>
              )}
              {show3dGradcam && gc3dData?.peak_world_mm && (
                <span>
                  · Peak RAS ({gc3dData.peak_world_mm.map(v => v.toFixed(1)).join(', ')}) mm · {gc3dData.surfaces.length} shells ({Math.round(gc3dData.payload_bytes_estimate / 1024)} KB)
                </span>
              )}
            </div>
          </div>
        ) : overlayMode === 'difference' ? (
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
              const isInteractive = presentation === '3d' && show;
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
            {presentation === '3d' && anyHidden && (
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

      {/* Persistent Orientation Caption (3D mode) */}
      {presentation === '3d' && (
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
          <span className="text-[11px] text-text-tertiary">
            {overlayMode === 'gradcam'
              ? 'Switch freely between 3D View and MRI Slices without losing attribution context'
              : 'Click any compartment chip above to isolate in 3D'}
          </span>
        </div>
      )}

      {/* Footer Controls: Opacity with live %, plus Plane + Stepper + Slice slider in 2D modes */}
      <div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-3 px-4 sm:px-5 py-3 bg-surface-card">
        {overlayMode === 'gradcam' && presentation === '3d' ? (
          <label className={`flex items-center gap-2.5 text-xs font-medium text-text-secondary ${!gcVisible ? 'opacity-50' : ''}`}>
            <span>3D Grad-CAM opacity</span>
            <input
              type="range"
              min={0.15}
              max={1}
              step={0.05}
              value={gc3dOpacity}
              disabled={!gcVisible}
              className="accent-amber-700 w-24 sm:w-28"
              onChange={event => setGc3dOpacity(Number(event.target.value))}
            />
            <span className="font-mono tabular-nums text-text-primary w-9 text-right">
              {Math.round(gc3dOpacity * 100)}%
            </span>
          </label>
        ) : (
          <label className={`flex items-center gap-2.5 text-xs font-medium text-text-secondary ${overlayMode === 'segmentation' && !show ? 'opacity-50' : ''}`}>
            <span>{overlayMode === 'difference' ? 'Highlight opacity' : overlayMode === 'gradcam' ? 'Heatmap opacity' : 'Overlay opacity'}</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={opacity}
              disabled={overlayMode === 'segmentation' && !show}
              className="accent-brand-600 w-24 sm:w-28"
              onChange={event => setOpacity(Number(event.target.value))}
            />
            <span className="font-mono tabular-nums text-text-primary w-9 text-right">
              {Math.round(opacity * 100)}%
            </span>
          </label>
        )}

        {presentation === 'slice' && (
          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-2 text-xs font-medium text-text-secondary">
              <span>Plane</span>
              <select
                className="border border-border-default rounded-lg px-2.5 py-1 text-xs bg-surface-card text-text-primary font-medium"
                value={axis}
                onChange={event => { setAxis(Number(event.target.value)); setSlice(null); }}
              >
                {activeOrientation.map((_, dimension) => (
                  <option key={dimension} value={dimension}>
                    {planeNameForAxis(activeOrientation, dimension)}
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
                className="p-1 rounded-md border border-border-default hover:bg-surface-muted disabled:opacity-40 min-h-[28px] min-w-[28px] grid place-items-center"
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
                  {index + 1} / {activeShape[axis]}
                </span>
              </label>
              <button
                type="button"
                aria-label="Next slice"
                disabled={index >= maxSlice}
                onClick={() => setSlice(Math.min(maxSlice, index + 1))}
                className="p-1 rounded-md border border-border-default hover:bg-surface-muted disabled:opacity-40 min-h-[28px] min-w-[28px] grid place-items-center"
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
  jobId, runId, caseId, activeModel, completed, totalModels, models,
}: {
  jobId: string;
  runId: string;
  caseId: string;
  activeModel: Model;
  completed: number;
  totalModels: number;
  models: Model[];
}) {
  const [rows, setRows] = useState<Agreement[]>([]);
  const [summary, setSummary] = useState<RunAgreement>();
  const [agreementError, setAgreementError] = useState(false);

  const reportUrl = `/api/runs/${runId}/report`;
  const coverageText =
    completed >= totalModels
      ? `Complete ${totalModels}-model case report (${completed}/${totalModels})`
      : `Partial case report (${completed}/${totalModels} models completed)`;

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
              <strong className="text-white">Model Differences</strong> in the viewer above to inspect boundary disagreements in pink.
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
                Research use only. The Case Comparison PDF summarizes all completed models on this scan without triggering new inference, Grad-CAM, or registration.
              </span>
            </p>
          </div>
        </div>

        {/* Right: Unified Case Comparison PDF + Active-Model NIfTI Export */}
        <div className="flex flex-col gap-2.5 lg:items-end">
          <div className="text-[11px] text-blue-100 lg:text-right">
            <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-white/15 border border-white/20 text-white font-semibold">
              {coverageText}
            </span>
          </div>
          <div className="flex flex-wrap gap-2 lg:justify-end">
            <a
              className="inline-flex items-center justify-center gap-2 bg-white text-brand-navy hover:bg-brand-50 rounded-lg px-4 py-2.5 text-sm font-semibold shadow-md transition-colors"
              href={reportUrl}
            >
              <FileText className="w-4 h-4 shrink-0" />
              Download Case PDF
            </a>
            <ResearchPdfPreview
              key={runId}
              reportUrl={reportUrl}
              model={`${caseId} · ${coverageText}`}
            />
          </div>
          <a
            className="inline-flex items-center justify-center gap-2 bg-white/10 hover:bg-white/20 border border-white/30 text-white rounded-lg px-4 py-2 text-sm font-medium transition-colors"
            href={`/api/jobs/${jobId}/prediction`}
          >
            <Download className="w-4 h-4 shrink-0" />
            Download {activeModel.name} NIfTI (.nii.gz)
          </a>
        </div>
      </div>
    </section>
  );
}

// ============================================================================
// EXPLORATORY HARVARD-OXFORD ATLAS CONTEXT PANEL (QC-GATED)
// ============================================================================

function AtlasContextPanel({
  jobId,
  activeModel,
  atlasStatus,
  atlasSubmitting,
  coordSpace,
  onRequestAtlas,
  onSwitchToTemplate,
}: {
  jobId: string;
  activeModel: Model;
  atlasStatus: AtlasRunStatus;
  atlasSubmitting: boolean;
  coordSpace: CoordSpace;
  onRequestAtlas: () => Promise<void>;
  onSwitchToTemplate: () => void;
}) {
  const [context, setContext] = useState<AtlasContextPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [ctxError, setCtxError] = useState<string | null>(null);

  const atlasReady = atlasStatus.state === 'completed';
  const qcPassed = Boolean(atlasStatus.qc_passed);

  useEffect(() => {
    if (!atlasReady) {
      setContext(null);
      setCtxError(null);
      setLoading(false);
      return;
    }
    let alive = true;
    setLoading(true);
    setCtxError(null);
    api<AtlasContextPayload>(`/jobs/${jobId}/atlas-context`)
      .then(data => {
        if (alive) setContext(data);
      })
      .catch((failure: Error) => {
        if (alive) {
          setContext(null);
          setCtxError(failure.message);
        }
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => { alive = false; };
  }, [jobId, atlasReady, qcPassed]);

  const metrics = atlasStatus.qc?.metrics;

  return (
    <section className={CARD + ' p-5 space-y-4'} aria-label="Exploratory standard-brain atlas context">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <h2 className="text-base font-semibold tracking-tight text-text-primary">
              Exploratory Standard-Brain Atlas Context
            </h2>
            <span className="inline-flex items-center text-[11px] font-semibold text-teal-900 bg-teal-50 border border-teal-200 px-2 py-0.5 rounded-full">
              MNI152NLin6Asym · Harvard–Oxford (thr25)
            </span>
            {atlasReady && (
              <span className={`inline-flex items-center gap-1 text-[11px] font-semibold px-2 py-0.5 rounded-full border ${
                qcPassed
                  ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                  : 'bg-red-50 text-red-800 border-red-200'
              }`}>
                {qcPassed ? <CheckCircle2 className="w-3 h-3" /> : <AlertCircle className="w-3 h-3" />}
                {qcPassed ? 'Registration QC Passed' : 'Registration QC Failed · Suppressed'}
              </span>
            )}
          </div>
          <p className="text-xs text-text-tertiary mt-1">
            Opt-in lesion/cavity-masked ANTs SyN alignment for <strong className="text-text-secondary">{activeModel.name}</strong>. Native mL volumes stay authoritative via inverse-warped atlas projection.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {atlasStatus.state === 'idle' || atlasStatus.state === 'failed' ? (
            <button
              type="button"
              disabled={atlasSubmitting}
              onClick={() => void onRequestAtlas()}
              className="inline-flex items-center gap-1.5 text-xs font-semibold px-3.5 py-2 rounded-lg bg-teal-700 hover:bg-teal-800 text-white shadow-sm transition-colors disabled:opacity-60"
            >
              {atlasSubmitting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Globe className="w-3.5 h-3.5" />}
              Run Verified MNI Registration (~75s CPU)
            </button>
          ) : atlasReady && qcPassed && coordSpace !== 'template' ? (
            <button
              type="button"
              onClick={onSwitchToTemplate}
              className="inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-lg bg-teal-50 hover:bg-teal-100 border border-teal-200 text-teal-900 transition-colors"
            >
              <Globe className="w-3.5 h-3.5" />
              Open Standard-Brain View
            </button>
          ) : null}
        </div>
      </div>

      {atlasStatus.state === 'idle' && (
        <div className="rounded-lg bg-surface-muted/70 border border-border-subtle p-4 text-xs sm:text-sm text-text-secondary leading-relaxed">
          Standard-brain registration is opt-in so native MRI inference stays fast. Running it aligns the scan to{' '}
          <span className="font-mono text-xs">MNI152NLin6Asym (1 mm LAS)</span> with lesion/cavity cost-function masking, checks independent healthy-brain alignment QC, and enables both the Standard Brain viewer and exploratory Harvard–Oxford (25% max-probability threshold) context.
        </div>
      )}

      {(atlasStatus.state === 'queued' || atlasStatus.state === 'running') && (
        <div className="rounded-lg bg-teal-50/70 border border-teal-200 p-4 text-xs sm:text-sm text-teal-950 flex items-center gap-2.5">
          <Loader2 className="w-4 h-4 animate-spin text-teal-700 shrink-0" />
          <span>Running lesion/cavity-masked SyN registration and independent healthy-tissue alignment QC…</span>
        </div>
      )}

      {atlasReady && metrics && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
          {[
            ['Whole-Brain Dice', typeof metrics.whole_brain_dice === 'number' && Number.isFinite(metrics.whole_brain_dice) ? metrics.whole_brain_dice.toFixed(3) : '—'],
            ['Healthy Dice', typeof metrics.healthy_brain_dice === 'number' && Number.isFinite(metrics.healthy_brain_dice) ? metrics.healthy_brain_dice.toFixed(3) : '—'],
            ['Healthy NCC', typeof metrics.healthy_ncc === 'number' && Number.isFinite(metrics.healthy_ncc) ? metrics.healthy_ncc.toFixed(3) : '—'],
            ['Centroid Shift', typeof metrics.brain_centroid_shift_mm === 'number' && Number.isFinite(metrics.brain_centroid_shift_mm) ? `${metrics.brain_centroid_shift_mm.toFixed(2)} mm` : '—'],
            ['L/R Agreement', typeof metrics.lr_hemisphere_agreement_pct === 'number' && Number.isFinite(metrics.lr_hemisphere_agreement_pct) ? `${metrics.lr_hemisphere_agreement_pct.toFixed(1)}%` : '—'],
            ['Non-pos det(J)', typeof metrics.jacobian?.pct_nonpositive_healthy === 'number' && Number.isFinite(metrics.jacobian.pct_nonpositive_healthy) ? `${metrics.jacobian.pct_nonpositive_healthy.toFixed(3)}%` : '—'],
          ].map(([label, val]) => (
            <div key={label} className="rounded-lg border border-border-subtle bg-surface-card-hover px-3 py-2">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-text-tertiary">{label}</div>
              <div className="mt-0.5 text-sm font-mono font-semibold tabular-nums text-text-primary">{val}</div>
            </div>
          ))}
        </div>
      )}

      {atlasReady && !qcPassed && (
        <div className="rounded-lg bg-red-50 border border-red-200 p-3.5 text-xs text-red-900 space-y-1">
          <div className="font-semibold flex items-center gap-1.5">
            <ShieldAlert className="w-4 h-4 text-red-700 shrink-0" />
            Atlas interpretation suppressed — registration failed independent QC gate
          </div>
          <p>{atlasStatus.qc?.failure_reasons?.join('; ') || 'Registration quality did not meet predeclared thresholds.'}</p>
        </div>
      )}

      {atlasReady && qcPassed && loading && (
        <div className="text-xs text-text-secondary flex items-center gap-2 py-2">
          <Loader2 className="w-3.5 h-3.5 animate-spin text-teal-700" />
          Loading exploratory Harvard–Oxford context for {activeModel.name}…
        </div>
      )}

      {ctxError && (
        <div className="rounded-lg bg-red-50 border border-red-200 p-3 text-xs text-red-900">{ctxError}</div>
      )}

      {atlasReady && qcPassed && context && context.atlas_available && (
        <>
          <div className="overflow-x-auto rounded-lg border border-border-subtle">
            <table className="w-full text-xs sm:text-sm text-left">
              <thead className="bg-surface-muted text-text-secondary text-xs">
                <tr className="border-b border-border-subtle">
                  <th scope="col" className="py-2 px-3 font-semibold">Compartment</th>
                  <th scope="col" className="py-2 px-3 font-semibold whitespace-nowrap">Native Vol (mL)</th>
                  <th scope="col" className="py-2 px-3 font-semibold">Hemisphere</th>
                  <th scope="col" className="py-2 px-3 font-semibold">Top Harvard–Oxford Cortical / Subcortical Regions (thr25)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-subtle">
                {COMPARTMENT_ORDER.map(code => {
                  const comp = context.compartments?.[code];
                  const desc = CLINICAL_REGIONS[code];
                  const topHits = comp?.present
                    ? [...(comp.top_cortical_regions ?? []).slice(0, 2), ...(comp.top_subcortical_regions ?? []).slice(0, 2)]
                        .sort((a, b) => b.pct_of_compartment - a.pct_of_compartment)
                        .slice(0, 3)
                    : [];
                  return (
                    <tr key={code} className="hover:bg-surface-card-hover/60">
                      <th scope="row" className="py-2 px-3 font-medium text-text-primary whitespace-nowrap">
                        <span className="inline-flex items-center gap-2">
                          <span
                            className="w-2.5 h-2.5 rounded-sm ring-1 ring-slate-900/25 shrink-0"
                            style={{ backgroundColor: desc.color }}
                          />
                          <span>{desc.shortName} ({code})</span>
                        </span>
                      </th>
                      <td className="py-2 px-3 font-mono tabular-nums text-text-primary whitespace-nowrap">
                        {comp ? `${comp.native_volume_ml.toFixed(2)} mL` : '—'}
                      </td>
                      <td className="py-2 px-3 text-text-secondary capitalize whitespace-nowrap">
                        {comp?.present
                          ? `${comp.hemisphere.lateralization.replace(/_/g, ' ')} (L ${comp.hemisphere.left_pct.toFixed(0)}% / R ${comp.hemisphere.right_pct.toFixed(0)}%)`
                          : 'Absent'}
                      </td>
                      <td className="py-2 px-3 text-text-secondary">
                        {!comp?.present ? (
                          <span className="text-text-muted">Not predicted by {activeModel.name}</span>
                        ) : topHits.length > 0 ? (
                          <div className="flex flex-wrap gap-1.5">
                            {topHits.map(hit => (
                              <span
                                key={`${code}-${hit.region_name}`}
                                className="inline-flex items-center gap-1 text-[11px] bg-surface-card border border-border-subtle px-2 py-0.5 rounded-md"
                              >
                                <span className="font-medium text-text-primary">{hit.region_name}</span>
                                <span className="font-mono text-text-tertiary">{hit.pct_of_compartment.toFixed(1)}%</span>
                              </span>
                            ))}
                            {comp.unlabeled_atlas_pct > 25 && (
                              <span className="text-[11px] text-text-tertiary">
                                ({comp.unlabeled_atlas_pct.toFixed(0)}% outside thr25 atlas)
                              </span>
                            )}
                          </div>
                        ) : (
                          <span className="text-text-tertiary">
                            Outside 25% max-probability atlas labels ({comp.unlabeled_atlas_pct.toFixed(0)}% unlabeled)
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="rounded-lg bg-amber-50/80 border border-amber-200 px-3.5 py-2.5 flex items-start gap-2.5 text-xs text-amber-950 leading-relaxed">
            <Info className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <p>
                <strong>Exploratory anatomical context only:</strong> Derived from FSL Harvard–Oxford Cortical &amp; Subcortical{' '}
                <span className="font-mono text-[11px]">maxprob-thr25-1mm</span> (25% probability threshold; FSL Academic / Non-Commercial License) in{' '}
                <span className="font-mono text-[11px]">MNI152NLin6Asym</span> (TemplateFlow CC0 1.0).
              </p>
              <p>
                <strong>Not validated functional localization or surgical risk estimation.</strong> Postoperative cavities, edema, and mass effect displace gyral anatomy relative to healthy adult templates. All compartment volumes (mL) remain strictly in native patient MRI space.
              </p>
            </div>
          </div>
        </>
      )}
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
