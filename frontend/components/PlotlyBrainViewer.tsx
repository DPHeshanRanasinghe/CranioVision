'use client';

// Plotly-Mesh3d-backed interactive 3D viewer.
// Each backend mesh ships as a JSON sidecar in Plotly-Mesh3d shape:
//   { x[], y[], z[], i[], j[], k[], intensity?[] }
// We hand those arrays directly to a `mesh3d` trace.
//
// SSR: this file is mounted via next/dynamic({ ssr: false }) from page.tsx, so
// we can hit `window` and bundle plotly.js-dist-min without breaking the build.

import { useEffect, useMemo, useRef, useState } from 'react';
import dynamic from 'next/dynamic';
import type { ModelName } from '@/lib/types';
import {
  getBrainMeshJsonUrl,
  getClassMeshJsonUrl,
  getMeshManifestUrl,
  getHeatmapMeshJsonUrl,
  type MeshSpace,
} from '@/lib/api';

// react-plotly.js needs plotly.js-dist-min injected as `Plotly` (the basic
// distro lacks Mesh3d). We require the whole bundle once so every Plot uses it.
const Plot = dynamic(
  async () => {
    const factory = (await import('react-plotly.js/factory')).default;
    const plotly = await import('plotly.js-dist-min');
    return factory(plotly as any);
  },
  { ssr: false },
) as any;

// ---------------------------------------------------------------------------
// PROPS — kept identical to the Three.js viewer so swapping is a 1-line edit
// ---------------------------------------------------------------------------

export interface Gradcam3dSurface {
  level: number;
  label: string;
  color: string;
  opacity_scale: number;
  vertices: [number[], number[], number[]];
  faces: [number[], number[], number[]];
  bounds?: number[][];
  n_vertices?: number;
  n_faces?: number;
}

interface ViewerProps {
  jobId: string;
  correctedCaseKey?: string;
  modelName: ModelName;
  showSegmentation: boolean;
  showHeatmap: boolean;
  segmentationOpacity: number;
  heatmapOpacity: number;
  // Legacy prototype flag (unused when correctedCaseKey is set).
  xaiAvailable?: boolean;
  // 'radiological' (default) shows patient's R on viewer's L (clinical
  // convention). 'anatomical' mirrors x so patient's R appears on viewer's R.
  viewMode?: 'radiological' | 'anatomical';
  // 'atlas' = verified MNI152NLin6Asym standard-brain space.
  // 'native' = the patient's own native MRI shape and physical RAS coordinates.
  viewSpace?: MeshSpace;
  /** Optional clinical display names for segmentation codes (e.g., { ET: 'Enhancing tissue (ET)' }). */
  classLabels?: Record<string, string>;
  /** Optional per-compartment visibility map (true = hidden) so radiologists can isolate regions in 3D. */
  hiddenClasses?: Record<string, boolean>;
  /** Verified patient-native 3D scalar Grad-CAM isosurfaces (never colored segmentation meshes). */
  gradcamSurfaces?: Gradcam3dSurface[];
  /** Physical RAS+ world coordinates (mm) of the saved Grad-CAM peak voxel. */
  gradcamPeakWorldMm?: number[] | null;
  /** Whether to render the 3D Grad-CAM isosurfaces (patient-native space only). */
  showGradcam3d?: boolean;
  /** Global opacity multiplier [0, 1] for 3D Grad-CAM shells. */
  gradcam3dOpacity?: number;
  /** Context label for the active 3D Grad-CAM attribution (model + class + layer). */
  gradcam3dLabel?: string;
  /** Current primary relative positive-evidence threshold. */
  gradcam3dThreshold?: number;
}

// Color tokens for L / R labels — match Tailwind red-500 / blue-500 used in
// the dashboard so the orientation cue reads as a deliberate UI element.
const LABEL_COLOR_R = '#EF4444';
const LABEL_COLOR_L = '#3B82F6';

// Class colours match the Three.js viewer + the legend in the dashboard.
const CLASS_COLORS: Record<string, string> = {
  edema:     '#FFD23F', // warm yellow
  enhancing: '#FF4848', // saturated red
  necrotic:  '#3F8FFF', // cool blue
};

const BRAIN_SHELL_COLOR   = '#E5E7EB';
const BRAIN_SHELL_OPACITY = 0.11;
const SCENE_BG            = '#0d1420';

interface MeshManifest {
  model: string;
  available_classes: string[];
  brain_bounds: number[][] | null;
  // 'L' or 'R' label for each end of the +x axis. Backend derives this from
  // the MNI atlas affine so the displayed labels are correct regardless of
  // file orientation.
  axis_labels?: { x_pos: 'L' | 'R'; x_neg: 'L' | 'R' };
  source?: string;
  colors?: Record<string, string>;
}

interface MeshJson {
  x: number[];
  y: number[];
  z: number[];
  i: number[];
  j: number[];
  k: number[];
  intensity?: number[];
}

// ---------------------------------------------------------------------------
// FETCH HELPERS — silent on 404 so the viewer can render partial scenes
// ---------------------------------------------------------------------------

async function fetchMesh(url: string): Promise<MeshJson | null> {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    return (await res.json()) as MeshJson;
  } catch {
    return null;
  }
}

async function fetchManifest(url: string): Promise<MeshManifest | null> {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    return (await res.json()) as MeshManifest;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// MAIN VIEWER
// ---------------------------------------------------------------------------

export function PlotlyBrainViewer({
  jobId,
  correctedCaseKey,
  modelName,
  showSegmentation,
  showHeatmap,
  segmentationOpacity,
  heatmapOpacity,
  xaiAvailable = false,
  viewMode = 'radiological',
  viewSpace = 'atlas',
  classLabels,
  hiddenClasses,
  gradcamSurfaces,
  gradcamPeakWorldMm,
  showGradcam3d = false,
  gradcam3dOpacity = 0.85,
  gradcam3dLabel,
  gradcam3dThreshold,
}: ViewerProps) {
  const [manifest, setManifest] = useState<MeshManifest | null>(null);
  const [brainMesh, setBrainMesh] = useState<MeshJson | null>(null);
  const [classMeshes, setClassMeshes] = useState<Record<string, MeshJson>>({});
  const [heatmapMesh, setHeatmapMesh] = useState<MeshJson | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loadedKey, setLoadedKey] = useState<string | null>(null);
  const expectedLoadKey = `${jobId}:${viewSpace}`;

  const containerRef = useRef<HTMLDivElement>(null);

  // Last camera the user set (rotation / zoom / pan), preserved across
  // Atlas<->Patient toggles and model-tab switches so comparing the two is a
  // clean A/B swap instead of a viewpoint reset.
  //
  // Safe to carry between spaces even though their coordinate ranges differ
  // wildly (MNI voxel indices ~0-218 vs patient world ~-108..81): Plotly's
  // scene.camera is normalized to the scene box, not expressed in data units,
  // and with aspectmode:'data' both boxes have near-identical proportions
  // (0.80/1/0.85 vs 0.78/1/0.83), so the same vector reads as the same view.
  const cameraRef = useRef<any>(null);

  // Plotly's graph div + the Plotly module itself. We drive the camera
  // imperatively through these rather than via react-plotly.js's onRelayout
  // prop / layout diffing, both of which proved unreliable here: the prop
  // did not deliver camera updates, so every mesh swap silently fell back to
  // the default viewpoint.
  const gdRef = useRef<any>(null);
  const plotlyRef = useRef<any>(null);

  useEffect(() => {
    let alive = true;
    import('plotly.js-dist-min').then((m) => {
      if (alive) plotlyRef.current = (m as any).default ?? m;
    });
    return () => {
      alive = false;
    };
  }, []);

  // Bind to the div Plotly actually emits 'plotly_relayout' on. The div is
  // created asynchronously (dynamic import + first paint), so retry briefly
  // until it exists.
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    let el: any = null;

    const onRelayout = (u: any) => {
      const cam = (u && u['scene.camera']) || el?._fullLayout?.scene?.camera;
      if (cam?.eye) {
        cameraRef.current = {
          eye: { ...cam.eye },
          center: { ...(cam.center ?? { x: 0, y: 0, z: 0 }) },
          up: { ...(cam.up ?? { x: 0, y: 0, z: 1 }) },
        };
      }
    };

    const attach = () => {
      if (cancelled) return;
      const node = containerRef.current?.querySelector('.js-plotly-plot') as any;
      if (node?.on) {
        el = node;
        gdRef.current = node;
        node.on('plotly_relayout', onRelayout);
      } else {
        timer = setTimeout(attach, 200);
      }
    };
    timer = setTimeout(attach, 0);

    return () => {
      cancelled = true;
      clearTimeout(timer);
      if (el?.removeListener) el.removeListener('plotly_relayout', onRelayout);
      if (gdRef.current === el) gdRef.current = null;
    };
  }, [loadedKey]);

  // Brain shells keyed by space — avoids refetching a ~1MB mesh every time
  // the user switches model tabs or toggles back to a space already seen.
  const brainCacheRef = useRef<Record<string, MeshJson | null>>({});

  // A new case should start from the default viewpoint, not inherit the
  // previous patient's camera.
  useEffect(() => {
    cameraRef.current = null;
    brainCacheRef.current = {};
  }, [correctedCaseKey ?? jobId]);

  // Brain shell + manifest + per-class meshes are fetched together and
  // committed in ONE state update. Clearing first (the previous approach)
  // emptied the scene mid-toggle, which read as a reload and made the
  // Atlas/Patient comparison hard to follow; worse, committing the new brain
  // before the new tumors could briefly render one space's tumor inside the
  // other space's brain. Swapping atomically avoids both.
  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;

    (async () => {
      if (correctedCaseKey) {
        const spaceParam = viewSpace === 'atlas' ? 'template' : 'patient';
        try {
          const res = await fetch(`/api/jobs/${jobId}/surfaces?space=${spaceParam}`, { cache: 'no-store' });
          if (!res.ok) {
            const detail = await res.json().catch(() => null);
            throw new Error(
              typeof detail?.detail === 'string'
                ? detail.detail
                : 'The 3D surfaces could not be loaded.',
            );
          }
          const items: {
            name: string; color: string; bounds: number[][];
            vertices: [number[], number[], number[]]; faces: [number[], number[], number[]];
          }[] = await res.json();
          if (cancelled) return;
          const meshes: Record<string, MeshJson> = {};
          const colors: Record<string, string> = {};
          let brain: MeshJson | null = null;
          let brainBounds: number[][] | null = null;
          for (const item of items) {
            const [x, y, z] = item.vertices;
            const [i, j, k] = item.faces;
            const mesh = { x, y, z, i, j, k };
            if (item.name === 'Brain outline') {
              brain = mesh;
              brainBounds = item.bounds;
            } else {
              meshes[item.name] = mesh;
              colors[item.name] = item.color;
            }
          }
          setBrainMesh(brain);
          setClassMeshes(meshes);
          setManifest({ model: modelName, available_classes: Object.keys(meshes), colors,
            brain_bounds: brainBounds, axis_labels: { x_pos: 'R', x_neg: 'L' } });
          setError(items.length ? null : 'No renderable surfaces for this scan.');
        } catch (error) {
          if (!cancelled) {
            setBrainMesh(null);
            setManifest(null);
            setClassMeshes({});
            setError((error as Error).message);
          }
        } finally {
          if (!cancelled) setLoadedKey(expectedLoadKey);
        }
        return;
      }
      const [brain, mf] = await Promise.all([
        brainCacheRef.current[viewSpace] !== undefined
          ? Promise.resolve(brainCacheRef.current[viewSpace])
          : fetchMesh(getBrainMeshJsonUrl(jobId, viewSpace)),
        fetchManifest(getMeshManifestUrl(jobId, modelName, viewSpace)),
      ]);
      if (cancelled) return;

      brainCacheRef.current[viewSpace] = brain;

      if (!mf) {
        setError('Mesh manifest unavailable — backend may still be extracting.');
        setManifest(null);
        setClassMeshes({});
        setBrainMesh(brain);
        return;
      }

      const entries = await Promise.all(
        mf.available_classes.map(async (cls) => {
          const m = await fetchMesh(getClassMeshJsonUrl(jobId, modelName, cls, viewSpace));
          return [cls, m] as const;
        }),
      );
      if (cancelled) return;

      const populated: Record<string, MeshJson> = {};
      for (const [cls, m] of entries) {
        if (m) populated[cls] = m;
      }

      setError(
        mf.available_classes.length === 0 && mf.source === 'misaligned_unavailable'
          ? "Patient view unavailable for this case — the prediction couldn't " +
            'be aligned to native space. Try Atlas view instead.'
          : null,
      );
      setBrainMesh(brain);
      setManifest(mf);
      setClassMeshes(populated);
    })();

    return () => {
      cancelled = true;
    };
  }, [jobId, modelName, viewSpace, correctedCaseKey]);

  // Legacy prototype heatmap fetch — strictly disabled for correctedCaseKey runs
  // which render model-specific scalar Grad-CAM isosurfaces via gradcamSurfaces.
  useEffect(() => {
    if (correctedCaseKey || !jobId || !xaiAvailable) {
      setHeatmapMesh(null);
      return;
    }
    let cancelled = false;
    fetchMesh(getHeatmapMeshJsonUrl(jobId, 'ensemble', viewSpace)).then((m) => {
      if (!cancelled) setHeatmapMesh(m);
    });
    return () => {
      cancelled = true;
    };
  }, [correctedCaseKey, jobId, xaiAvailable, viewSpace]);

  // ------------------------------------------------------------------------
  // PLOTLY TRACE ASSEMBLY
  // ------------------------------------------------------------------------

  const traces = useMemo(() => {
    const out: any[] = [];

    if (brainMesh) {
      out.push({
        type: 'mesh3d',
        x: brainMesh.x, y: brainMesh.y, z: brainMesh.z,
        i: brainMesh.i, j: brainMesh.j, k: brainMesh.k,
        color: BRAIN_SHELL_COLOR,
        opacity: BRAIN_SHELL_OPACITY,
        flatshading: false,
        lighting: { ambient: 0.55, diffuse: 0.6, specular: 0.05, roughness: 0.9 },
        lightposition: { x: 200, y: 250, z: 300 },
        hoverinfo: 'skip',
        showscale: false,
        name: 'Brain',
      });
    }

    // Segmentation and heatmap are independent layers. In XAI mode the
    // segmentation acts as a dimmed backdrop (driven by segmentationOpacity
    // tweened to 0.3 by the parent), and the magma heatmap rides on top.
    if (showSegmentation) {
      for (const cls of Object.keys(classMeshes)) {
        if (hiddenClasses?.[cls]) continue;
        const m = classMeshes[cls];
        const displayName = classLabels?.[cls] ?? cls;
        out.push({
          type: 'mesh3d',
          x: m.x, y: m.y, z: m.z,
          i: m.i, j: m.j, k: m.k,
          color: manifest?.colors?.[cls] ?? CLASS_COLORS[cls] ?? '#cccccc',
          opacity: segmentationOpacity,
          flatshading: false,
          lighting: { ambient: 0.72, diffuse: 0.62, specular: 0.15, roughness: 0.48 },
          lightposition: { x: 200, y: 250, z: 300 },
          showscale: false,
          name: displayName,
          hovertemplate: `<b>${displayName}</b><extra></extra>`,
        });
      }
    }

    const gradcam3dVisible =
      Boolean(correctedCaseKey) &&
      viewSpace === 'native' &&
      showGradcam3d &&
      Array.isArray(gradcamSurfaces) &&
      gradcamSurfaces.length > 0;

    if (gradcam3dVisible && gradcamSurfaces) {
      for (const shell of gradcamSurfaces) {
        const [x, y, z] = shell.vertices;
        const [i, j, k] = shell.faces;
        const effectiveOpacity = Math.min(0.95, Math.max(0.06, shell.opacity_scale * gradcam3dOpacity));
        out.push({
          type: 'mesh3d',
          x, y, z,
          i, j, k,
          color: shell.color,
          opacity: effectiveOpacity,
          flatshading: false,
          lighting: { ambient: 0.78, diffuse: 0.58, specular: 0.14, roughness: 0.42 },
          lightposition: { x: 200, y: 250, z: 300 },
          showscale: false,
          name: `Grad-CAM ${shell.label}`,
          hovertemplate: `<b>Grad-CAM ${shell.label}</b><br>Relative positive evidence \u2265 ${shell.level.toFixed(2)}<extra></extra>`,
        });
      }

      if (gradcamPeakWorldMm && gradcamPeakWorldMm.length === 3) {
        out.push({
          type: 'scatter3d',
          mode: 'markers',
          x: [gradcamPeakWorldMm[0]],
          y: [gradcamPeakWorldMm[1]],
          z: [gradcamPeakWorldMm[2]],
          marker: {
            size: 5.5,
            color: '#FFFBEB',
            line: { color: '#DC2626', width: 2 },
            symbol: 'diamond',
          },
          name: 'Grad-CAM Peak',
          hovertemplate:
            `<b>Grad-CAM Peak</b><br>RAS: (${gradcamPeakWorldMm[0].toFixed(1)}, ${gradcamPeakWorldMm[1].toFixed(1)}, ${gradcamPeakWorldMm[2].toFixed(1)}) mm<extra></extra>`,
        });
      }
    }

    const heatmapVisible = !correctedCaseKey && showHeatmap && xaiAvailable && heatmapMesh;
    if (heatmapVisible) {
      out.push({
        type: 'mesh3d',
        x: heatmapMesh.x, y: heatmapMesh.y, z: heatmapMesh.z,
        i: heatmapMesh.i, j: heatmapMesh.j, k: heatmapMesh.k,
        intensity: heatmapMesh.intensity ?? undefined,
        intensitymode: 'vertex',
        colorscale: 'Magma',
        cmin: 0,
        cmax: 1,
        opacity: heatmapOpacity,
        flatshading: false,
        lighting: { ambient: 0.7, diffuse: 0.55, specular: 0.1 },
        showscale: true,
        colorbar: {
          title: { text: 'Grad-CAM', font: { color: '#e5e7eb', size: 11 } },
          tickfont: { color: '#e5e7eb', size: 10 },
          thickness: 12,
          len: 0.5,
          x: 1.02,
          bgcolor: 'rgba(0,0,0,0)',
          outlinewidth: 0,
        },
        name: 'Grad-CAM',
      });
    }

    return out;
  }, [
    correctedCaseKey, brainMesh, classMeshes, heatmapMesh,
    showSegmentation, showHeatmap, xaiAvailable,
    segmentationOpacity, heatmapOpacity, manifest,
    classLabels, hiddenClasses, viewSpace,
    gradcamSurfaces, gradcamPeakWorldMm, showGradcam3d, gradcam3dOpacity,
  ]);

  // Camera target = brain centre (from manifest bounds), so the user opens
  // onto a centred orbit instead of a default Plotly view.
  const layout = useMemo(() => {
    const bounds = manifest?.brain_bounds;

    // Anatomical L/R annotations — anchored in DATA coordinates so they
    // rotate with the brain. Backend tells us which end of +x is patient L
    // vs R (axis_labels), so we don't have to guess based on file orientation.
    // Labels are deliberately large (~24px text + padding) and color-coded
    // (R red, L blue) to prevent users from misreading hemisphere.
    const sceneAnnotations: any[] = [];
    if (bounds && bounds.length === 2) {
      const [mn, mx] = bounds;
      const cy = (mn[1] + mx[1]) / 2;
      const cz = (mn[2] + mx[2]) / 2;
      const pad = 12;
      const labels = manifest?.axis_labels ?? { x_pos: 'L', x_neg: 'R' };
      const colorFor = (side: 'L' | 'R') =>
        side === 'R' ? LABEL_COLOR_R : LABEL_COLOR_L;
      sceneAnnotations.push(
        {
          x: mx[0] + pad, y: cy, z: cz,
          text: `<b>${labels.x_pos}</b>`,
          showarrow: false,
          font: { color: colorFor(labels.x_pos), size: 22, family: 'Inter, system-ui, sans-serif' },
          bgcolor: 'rgba(15,23,42,0.92)',
          bordercolor: colorFor(labels.x_pos),
          borderwidth: 2,
          borderpad: 6,
        },
        {
          x: mn[0] - pad, y: cy, z: cz,
          text: `<b>${labels.x_neg}</b>`,
          showarrow: false,
          font: { color: colorFor(labels.x_neg), size: 22, family: 'Inter, system-ui, sans-serif' },
          bgcolor: 'rgba(15,23,42,0.92)',
          bordercolor: colorFor(labels.x_neg),
          borderwidth: 2,
          borderpad: 6,
        },
      );
    }

    // Anatomical view = mirror the x axis. Reversing autorange flips
    // rendering along x, so the same camera now shows patient R on the
    // viewer's R. Data-anchored L/R annotations follow the flip.
    const xaxis: any = {
      visible: false,
      showbackground: false,
      autorange: viewMode === 'anatomical' ? 'reversed' : true,
    };

    return {
      autosize: true,
      paper_bgcolor: SCENE_BG,
      plot_bgcolor: SCENE_BG,
      margin: { l: 0, r: 0, t: 0, b: 0 },
      showlegend: false,
      scene: {
        bgcolor: SCENE_BG,
        aspectmode: 'data',
        xaxis,
        yaxis: { visible: false, showbackground: false },
        zaxis: { visible: false, showbackground: false },
        // Restore the user's own viewpoint when one exists, so toggling
        // Atlas<->Patient (or switching model tabs) keeps rotation/zoom/pan
        // fixed and only the anatomy underneath changes. Falls back to the
        // default 3/4 orbit for a fresh job.
        camera: cameraRef.current ?? {
          eye: { x: 1.6, y: 1.4, z: 1.2 },
          center: { x: 0, y: 0, z: 0 },
          up: { x: 0, y: 0, z: 1 },
        },
        annotations: sceneAnnotations,
        // No native "look at point" — we centre the data via aspectmode='data'
        // and rely on the bounds-derived centre via annotations only when
        // useful. The eye vector above gives a clean 3/4 orbit.
      },
    };
  }, [manifest, viewMode]);

  // Re-apply the saved viewpoint after each atomic mesh swap. Plotly.react
  // (driven by react-plotly.js when data/layout identity changes) otherwise
  // snaps back to the layout's default camera, which is what made toggling
  // Atlas<->Patient — and switching model tabs — lose the user's view.
  useEffect(() => {
    const el = gdRef.current;
    const P = plotlyRef.current;
    if (!el?.isConnected || !P?.relayout || !cameraRef.current) return;
    P.relayout(el, { 'scene.camera': cameraRef.current });
  }, [brainMesh, classMeshes, heatmapMesh, gradcamSurfaces, showGradcam3d, viewSpace, modelName, viewMode]);

  const config = useMemo(
    () => ({
      displaylogo: false,
      responsive: true,
      modeBarButtonsToRemove: ['toImage', 'sendDataToCloud'],
    }),
    [],
  );

  const activeGradcamHud =
    Boolean(correctedCaseKey) &&
    viewSpace === 'native' &&
    showGradcam3d &&
    Array.isArray(gradcamSurfaces) &&
    gradcamSurfaces.length > 0;

  return (
    <div
      ref={containerRef}
      className="relative w-full h-full overflow-hidden"
      style={{
        background: 'radial-gradient(ellipse at center, #141d2e 0%, #090e17 100%)',
      }}
    >
      <Plot
        key={correctedCaseKey ? loadedKey ?? 'loading' : undefined}
        data={traces}
        layout={layout}
        config={config}
        style={{ width: '100%', height: '100%' }}
        useResizeHandler
      />

      {/* In-canvas 3D surface HUD legend — top-left */}
      <div className="absolute top-3 left-3 bg-slate-950/80 backdrop-blur-md border border-white/15 rounded-lg px-3 py-2 text-[11px] text-slate-100 space-y-1.5 pointer-events-none shadow-lg max-w-[260px]">
        <div className="flex items-center justify-between gap-2 text-[10px] font-semibold uppercase tracking-wider text-slate-300">
          <span>{viewSpace === 'atlas' ? 'Standard Brain (MNI)' : 'Patient Native 3D'}</span>
        </div>

        {activeGradcamHud && gradcamSurfaces && (
          <div className="space-y-1 pb-1.5 border-b border-white/15">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-amber-300">
              3D Grad-CAM Isosurfaces (Exp.)
            </div>
            {gradcam3dLabel && (
              <div className="text-[10px] text-amber-100/90 leading-snug">{gradcam3dLabel}</div>
            )}
            {gradcamSurfaces.map((shell) => (
              <div key={shell.level} className="flex items-center gap-2">
                <span
                  className="inline-block w-2.5 h-2.5 rounded-full ring-1 ring-white/40 shrink-0"
                  style={{ backgroundColor: shell.color }}
                />
                <span>{shell.label}</span>
              </div>
            ))}
            {gradcam3dThreshold !== undefined && (
              <div className="text-[10px] text-slate-300">
                Relative positive evidence (thr {gradcam3dThreshold.toFixed(2)})
              </div>
            )}
          </div>
        )}

        {showSegmentation && (
          <div className="space-y-1">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-300">
              {activeGradcamHud ? 'Segmentation Backdrop' : '3D Compartments'}
            </div>
            {manifest?.available_classes.map((cls) => {
              const isHidden = Boolean(hiddenClasses?.[cls]);
              return (
                <div key={cls} className={`flex items-center gap-2 ${isHidden ? 'opacity-40 line-through' : ''}`}>
                  <span
                    className="inline-block w-2.5 h-2.5 rounded-sm ring-1 ring-white/30 shrink-0"
                    style={{ backgroundColor: manifest?.colors?.[cls] ?? CLASS_COLORS[cls] ?? '#cccccc' }}
                  />
                  <span>{classLabels?.[cls] ?? cls}</span>
                </div>
              );
            })}
            {manifest && manifest.available_classes.length === 0 && !error && (
              <div className="text-slate-300">No foreground surfaces predicted</div>
            )}
          </div>
        )}

        {!manifest && !error && (
          <div className="text-slate-300">Loading 3D meshes…</div>
        )}
        {error && (
          <div className="text-amber-300 max-w-xs">{error}</div>
        )}
      </div>

      <div className="absolute bottom-3 left-3 bg-slate-950/60 backdrop-blur-sm border border-white/10 rounded px-2 py-1 text-[10px] text-slate-300 pointer-events-none">
        Drag to rotate · Scroll to zoom · Right-click to pan
      </div>
      {correctedCaseKey && loadedKey !== expectedLoadKey && (
        <div
          role="status"
          className="absolute inset-0 grid place-items-center bg-slate-950/75 backdrop-blur-[2px] text-sm text-slate-100"
        >
          <span className="px-4 py-2 rounded-lg bg-slate-900/90 border border-white/15 shadow-lg">
            {viewSpace === 'atlas'
              ? 'Loading standard-brain (MNI152NLin6Asym) 3D surfaces…'
              : 'Loading native-space 3D surfaces…'}
          </span>
        </div>
      )}
    </div>
  );
}

export default PlotlyBrainViewer;
