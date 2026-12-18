'use client';

import { useEffect, useState, type FormEvent } from 'react';
import dynamic from 'next/dynamic';
import { Activity, Brain, Download, Layers3, ScanLine, Upload } from 'lucide-react';
import './prototype.css';

const Surfaces = dynamic(() => import('./surfaces'), { ssr: false });
type Model = { id: string; name: string; checkpoint: string; available: boolean };
type Label = { value: number; code: string; name: string; color: string; volume_ml: number };
type Job = {
  status: 'queued' | 'running' | 'completed' | 'failed';
  case_id: string;
  model: string;
  error?: string;
  result?: { shape: number[]; orientation: string[]; classes: Label[]; device: string; checkpoint_sha256: string };
};

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch('/api' + path, { ...init, cache: 'no-store' });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === 'string' ? error.detail : 'Request failed (' + response.status + ').');
  }
  return response.json() as Promise<T>;
}

export default function Home() {
  const [models, setModels] = useState<Model[]>([]);
  const [cases, setCases] = useState<string[]>([]);
  const [model, setModel] = useState('');
  const [caseId, setCaseId] = useState('');
  const [mode, setMode] = useState<'demo' | 'upload'>('demo');
  const [files, setFiles] = useState<File[]>([]);
  const [jobId, setJobId] = useState('');
  const [job, setJob] = useState<Job | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [axis, setAxis] = useState(2);
  const [index, setIndex] = useState(0);
  const [overlay, setOverlay] = useState(true);
  const [view, setView] = useState<'slice' | 'surface'>('slice');

  useEffect(() => {
    let active = true;
    Promise.all([api<Model[]>('/models'), api<string[]>('/demo-cases')]).then(([models, cases]) => {
      if (!active) return;
      setModels(models);
      setCases(cases);
      setModel(models.find(item => item.id === 'nnunet' && item.available)?.id ??
        models.find(item => item.available)?.id ?? '');
      setCaseId(cases[0] ?? '');
      if (!cases.length) setMode('upload');
    }).catch((error: Error) => { if (active) setError(error.message); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!jobId) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const next = await api<Job>('/jobs/' + jobId);
        if (!active) return;
        setJob(next);
        if (next.status === 'completed' && next.result) {
          setIndex(Math.floor(next.result.shape[2] / 2));
          setBusy(false);
        } else if (next.status === 'failed') {
          setError(next.error ?? 'Inference failed.');
          setBusy(false);
        } else {
          timer = setTimeout(poll, 2000);
        }
      } catch (error) {
        if (active) {
          setError((error as Error).message);
          setBusy(false);
        }
      }
    }
    void poll();
    return () => { active = false; clearTimeout(timer); };
  }, [jobId]);

  async function run(event: FormEvent) {
    event.preventDefault();
    setError('');
    setJob(null);
    setJobId('');
    setAxis(2);
    setOverlay(true);
    setView('slice');
    setBusy(true);
    const form = new FormData();
    form.set('model', model);
    files.forEach(file => { if (mode === 'upload') form.append('files', file); });
    try {
      const path = mode === 'demo' ? '/demo-cases/' + encodeURIComponent(caseId) : '/upload';
      const { id } = await api<{ id: string }>(path, { method: 'POST', body: form });
      setJobId(id);
    } catch (error) {
      setError((error as Error).message);
      setBusy(false);
    }
  }

  const result = job?.result;
  const selected = models.find(item => item.id === job?.model);
  const jobUrl = '/api/jobs/' + jobId;
  return (
    <main className="cv">
      <header className="cv-header">
        <div className="cv-brand"><Brain aria-hidden="true" size={23} /> CranioVision</div>
        <span>Research prototype</span>
      </header>
      <div className="cv-content">
        <section className="cv-heading">
          <h1>Post-treatment glioma segmentation</h1>
          <p>Run a frozen 3D model on four co-registered MRI volumes and inspect the prediction in native space.</p>
        </section>
        <div className="cv-grid">
          <form className="cv-card cv-settings" onSubmit={run}>
            <h2>Inference setup</h2>
            <label htmlFor="model">Model</label>
            <select id="model" value={model} onChange={event => setModel(event.target.value)} disabled={busy}>
              <option value="" disabled>Select a checkpoint</option>
              {models.map(item => <option key={item.id} value={item.id} disabled={!item.available}>
                {item.name}{item.available ? '' : ' · unavailable'}
              </option>)}
            </select>
            <p className="cv-hint">{models.find(item => item.id === model)?.checkpoint ??
              'Configure the frozen artifacts to enable inference.'}</p>
            <div className="cv-toggle" aria-label="Input source">
              <button type="button" disabled={busy || !cases.length} aria-pressed={mode === 'demo'} onClick={() => setMode('demo')}>Demo case</button>
              <button type="button" disabled={busy} aria-pressed={mode === 'upload'} onClick={() => setMode('upload')}><Upload size={15} /> Upload MRI</button>
            </div>
            {mode === 'demo' ? <>
              <label htmlFor="case">Fold 0 inner-validation case</label>
              <select id="case" value={caseId} onChange={event => setCaseId(event.target.value)} disabled={busy}>
                {cases.map(item => <option key={item}>{item}</option>)}
              </select>
            </> : <>
              <label htmlFor="files">Four NIfTI volumes</label>
              <input id="files" type="file" accept=".nii,.nii.gz" multiple disabled={busy}
                onChange={event => setFiles(Array.from(event.target.files ?? []))} />
              <p className="cv-hint">Use the same case prefix with -t1n, -t1c, -t2w and -t2f suffixes. {files.length}/4 selected.</p>
            </>}
            <button className="cv-run" disabled={busy || !model || (mode === 'demo' ? !caseId : files.length !== 4)}>
              <Activity size={17} /> {busy ? 'Inference in progress' : 'Run segmentation'}
            </button>
            <p className="cv-footnote">Research use only. This prototype has no clinical validation.</p>
          </form>
          <section className="cv-card cv-workspace" aria-labelledby="prediction-title">
            <div className="cv-panel-header">
              <div><h2 id="prediction-title">Native-space prediction</h2>
                {result && <p>{job.case_id} · {selected?.name} · {result.device.toUpperCase()}</p>}
              </div>
              {result && <a className="cv-download" href={jobUrl + '/prediction'}><Download size={16} /> NIfTI</a>}
            </div>
            {error && <p className="cv-error" role="alert">{error}</p>}
            {result ? <>
              <div className="cv-toggle" aria-label="Prediction view">
                <button type="button" aria-pressed={view === 'slice'} onClick={() => setView('slice')}><ScanLine size={16} /> Slices</button>
                <button type="button" aria-pressed={view === 'surface'} onClick={() => setView('surface')}><Layers3 size={16} /> 3D surfaces</button>
              </div>
              {view === 'slice' ? <>
                <div className="cv-image">
                  {/* The image crosses a local API proxy and changes with the slice controls. */}
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={jobUrl + '/slice?axis=' + axis + '&index=' + index + '&overlay=' + overlay}
                    alt="Native T1c MRI slice with optional segmentation overlay" />
                </div>
                <div className="cv-controls">
                  <label>Voxel axis
                    <select value={axis} onChange={event => {
                      const next = Number(event.target.value);
                      setAxis(next);
                      setIndex(Math.floor(result.shape[next] / 2));
                    }}>
                      {result.orientation.map((direction, dimension) =>
                        <option key={dimension} value={dimension}>{dimension + 1} · toward {direction}</option>)}
                    </select>
                  </label>
                  <label className="cv-slice">Slice {index + 1} / {result.shape[axis]}
                    <input type="range" min={0} max={result.shape[axis] - 1} value={index}
                      onChange={event => setIndex(Number(event.target.value))} />
                  </label>
                  <label className="cv-check"><input type="checkbox" checked={overlay}
                    onChange={event => setOverlay(event.target.checked)} /> Overlay</label>
                </div>
              </> : <Surfaces url={jobUrl + '/surfaces'} />}
              <div className="cv-labels" aria-label="Predicted label volumes">
                {result.classes.map(label => <div key={label.code} title={label.name}>
                  <span><i style={{ background: label.color }} /> {label.code}</span>
                  <strong>{label.volume_ml.toFixed(2)} mL</strong>
                </div>)}
              </div>
              <p className="cv-hint">Predicted volumes · {selected?.checkpoint}</p>
            </> : <div className="cv-empty" role="status">
              <ScanLine size={35} strokeWidth={1.2} />
              <p>{busy ? (job?.status === 'queued' ? 'Waiting for the inference worker' : 'Processing the MRI volumes') : 'No prediction loaded'}</p>
              <span>{busy ? 'Full-volume inference can take several minutes.' : 'Choose a model and run segmentation to inspect the mask.'}</span>
            </div>}
          </section>
        </div>
      </div>
    </main>
  );
}
