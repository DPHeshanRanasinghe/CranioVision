// CranioVision — shared clinical terminology, region hierarchy, and display helpers.
// Keeps colors, plain-language explanations, and composite formulas consistent across
// the 3D viewer, MRI slice legend, volume breakdown, reference table, and glossary.

export type CompartmentCode = 'ET' | 'NETC' | 'SNFH' | 'RC';
export type CompositeCode = 'TC' | 'WT';
export type RegionCode = CompartmentCode | CompositeCode;

export interface RegionDescriptor {
  code: RegionCode;
  kind: 'compartment' | 'composite';
  labelValue?: number;
  clinicalName: string;
  shortName: string;
  plainDescription: string;
  /** Exact hex color matching src/cranovision/data/labels_v2.py (for colored compartments only). */
  color?: string;
  /** Component formula badges for derived combined regions (TC and WT). */
  components?: CompartmentCode[];
  inMacro4: boolean;
}

export const COMPARTMENT_ORDER: CompartmentCode[] = ['ET', 'NETC', 'SNFH', 'RC'];
export const COMPOSITE_ORDER: CompositeCode[] = ['TC', 'WT'];
export const MACRO4_ORDER: RegionCode[] = ['ET', 'TC', 'WT', 'RC'];
export const ATOMIC_EXTRA_ORDER: RegionCode[] = ['NETC', 'SNFH'];

export const CLINICAL_REGIONS: Record<RegionCode, RegionDescriptor> = {
  ET: {
    code: 'ET',
    kind: 'compartment',
    labelValue: 3,
    clinicalName: 'Enhancing tissue',
    shortName: 'Enhancing tissue',
    plainDescription: 'Tissue that appears brighter after contrast on the post-contrast T1 (T1c) MRI.',
    color: '#FF3B30',
    inMacro4: true,
  },
  NETC: {
    code: 'NETC',
    kind: 'compartment',
    labelValue: 1,
    clinicalName: 'Non-enhancing tumor core',
    shortName: 'Non-enhancing core',
    plainDescription: 'Part of the tumor core (necrotic or cystic tissue) that does not brighten after contrast.',
    color: '#00E5FF',
    inMacro4: false,
  },
  SNFH: {
    code: 'SNFH',
    kind: 'compartment',
    labelValue: 2,
    clinicalName: 'Surrounding non-enhancing FLAIR hyperintensity',
    shortName: 'FLAIR hyperintensity',
    plainDescription: 'Bright signal around the core or cavity on FLAIR MRI; can include swelling, infiltrating tissue, or treatment change.',
    color: '#FFD700',
    inMacro4: false,
  },
  RC: {
    code: 'RC',
    kind: 'compartment',
    labelValue: 4,
    clinicalName: 'Resection cavity',
    shortName: 'Resection cavity',
    plainDescription: 'Space left after tissue was surgically removed.',
    color: '#A855F7',
    inMacro4: true,
  },
  TC: {
    code: 'TC',
    kind: 'composite',
    clinicalName: 'Tumor core',
    shortName: 'Tumor core',
    plainDescription: 'Combined enhancing and non-enhancing tumor core. Excludes the resection cavity.',
    components: ['NETC', 'ET'],
    inMacro4: true,
  },
  WT: {
    code: 'WT',
    kind: 'composite',
    clinicalName: 'Whole tumor region',
    shortName: 'Whole tumor',
    plainDescription: 'Combined tumor core and surrounding FLAIR signal change. Excludes the resection cavity.',
    components: ['NETC', 'SNFH', 'ET'],
    inMacro4: true,
  },
};

export const COMPARTMENT_VIEWER_LABELS: Record<string, string> = {
  ET: 'Enhancing tissue (ET)',
  NETC: 'Non-enhancing core (NETC)',
  SNFH: 'FLAIR hyperintensity (SNFH)',
  RC: 'Resection cavity (RC)',
};

export interface ClassVolumeLike {
  code: string;
  volume_ml: number;
  color?: string;
  name?: string;
}

export function computeCompositeVolumes(classes: ClassVolumeLike[]) {
  const byCode = (code: string) =>
    classes.find((item) => item.code === code)?.volume_ml ?? 0;
  const et = byCode('ET');
  const netc = byCode('NETC');
  const snfh = byCode('SNFH');
  const rc = byCode('RC');
  const tc = et + netc;
  const wt = tc + snfh;
  const totalLabeled = wt + rc;
  const maxCompartment = Math.max(et, netc, snfh, rc, 0.001);
  return { et, netc, snfh, rc, tc, wt, totalLabeled, maxCompartment };
}

export interface RegionStatusDisplay {
  label: string;
  shortTag: string;
  explanation: string;
  badgeClass: string;
}

export function classifyRegionStatus(
  detail?: { hd95_mm: number | null; pred_present: boolean; ref_present: boolean },
): RegionStatusDisplay {
  if (!detail) {
    return {
      label: 'Unavailable',
      shortTag: 'N/A',
      explanation: 'Region presence status was not reported.',
      badgeClass: 'bg-surface-muted text-text-secondary border-border-subtle',
    };
  }
  if (detail.pred_present && detail.ref_present) {
    return {
      label: 'Both present',
      shortTag: 'Present',
      explanation: 'Marked in both the reference annotation and the model prediction.',
      badgeClass: 'bg-emerald-50 text-emerald-800 border-emerald-200',
    };
  }
  if (!detail.pred_present && !detail.ref_present) {
    return {
      label: 'Both empty',
      shortTag: 'Absent (Dice = 1.000)',
      explanation: 'Absent in both reference and prediction; All-State Dice scores 1.000 and HD95 is undefined.',
      badgeClass: 'bg-sky-50 text-sky-900 border-sky-200',
    };
  }
  if (!detail.pred_present && detail.ref_present) {
    return {
      label: 'Prediction empty (missed)',
      shortTag: 'Missed (FN)',
      explanation: 'Present in the reference annotation but not marked by the model; HD95 is undefined.',
      badgeClass: 'bg-amber-50 text-amber-900 border-amber-200',
    };
  }
  return {
    label: 'Reference empty (extra)',
    shortTag: 'Extra (FP)',
    explanation: 'Marked by the model where the reference annotation is empty; HD95 is undefined.',
    badgeClass: 'bg-rose-50 text-rose-900 border-rose-200',
  };
}

/**
 * Derive a readable anatomical plane label from NIfTI orientation codes (e.g. ['R','A','S']).
 * Falls back cleanly to Axis N when an unusual code appears.
 */
export function planeNameForAxis(orientation: string[], axis: number): string {
  const code = (orientation[axis] || '').toUpperCase();
  if (code === 'L' || code === 'R') return `Sagittal (${code})`;
  if (code === 'A' || code === 'P') return `Coronal (${code})`;
  if (code === 'S' || code === 'I') return `Axial (${code})`;
  return `Axis ${axis + 1}${code ? ` (${code})` : ''}`;
}
