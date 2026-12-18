'use client';

import { useEffect, useState } from 'react';
import dynamic from 'next/dynamic';
import type { ComponentProps } from 'react';
import type PlotlyComponent from 'react-plotly.js';

const Plot = dynamic<ComponentProps<typeof PlotlyComponent>>(async () => {
  const [factory, plotly] = await Promise.all([
    import('react-plotly.js/factory'), import('plotly.js-dist-min'),
  ]);
  return factory.default(plotly.default);
}, { ssr: false });

type Surface = {
  name: string; color: string; opacity: number;
  vertices: [number[], number[], number[]];
  faces: [number[], number[], number[]];
};

export default function Surfaces({ url }: { url: string }) {
  const [meshes, setMeshes] = useState<Surface[]>([]);
  const [status, setStatus] = useState('Preparing native-space surfaces…');
  useEffect(() => {
    const controller = new AbortController();
    fetch(url, { signal: controller.signal }).then(response => {
      if (!response.ok) throw new Error('Surface request failed.');
      return response.json() as Promise<Surface[]>;
    }).then(items => {
      setMeshes(items);
      setStatus(items.length ? '' : 'No renderable surfaces in this scan.');
    }).catch(() => { if (!controller.signal.aborted) setStatus('Could not render the 3D surfaces. Slices and NIfTI are still available.'); });
    return () => controller.abort();
  }, [url]);
  return <div className="cv-image cv-surface">
    {status ? <p role="status">{status}</p> : <Plot
      data={meshes.map(mesh => ({
        type: 'mesh3d', name: mesh.name, color: mesh.color, opacity: mesh.opacity, showlegend: true,
        x: mesh.vertices[0], y: mesh.vertices[1], z: mesh.vertices[2],
        i: Uint32Array.from(mesh.faces[0]), j: Uint32Array.from(mesh.faces[1]), k: Uint32Array.from(mesh.faces[2]),
      }))}
      layout={{ autosize: true, paper_bgcolor: '#0c1424', font: { color: '#e2ecf9' },
        margin: { l: 0, r: 0, b: 0, t: 0 }, scene: { aspectmode: 'data',
          xaxis: { title: { text: 'World X (mm)' } }, yaxis: { title: { text: 'World Y (mm)' } },
          zaxis: { title: { text: 'World Z (mm)' } },
        } }}
      config={{ responsive: true, displaylogo: false }}
      useResizeHandler style={{ width: '100%', height: '100%' }} />}
  </div>;
}
