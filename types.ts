
export enum WorkflowStep {
  INPUT = 'INPUT',
  SCRAPING = 'SCRAPING',
  ANALYSIS = 'ANALYSIS',
  TRAINING = 'TRAINING',
  VALIDATION = 'VALIDATION',
  RESULT = 'RESULT'
}

export interface DataPoint {
  label: string;
  value: number;
  [key: string]: any;
}

export interface Dataset {
  name: string;
  features: string[];
  rows: {
    label: string;
    values: Record<string, number>;
  }[];
  sources: { uri: string; title: string }[];
  summary: string;
}

export interface MLModel {
  accuracy: number;
  loss: number[];
  weights: Record<string, number>;
  prediction: string;
  confidence: number;
  inference_details: string;
  top_candidates: { name: string; score: number }[];
}

export interface MLState {
  question: string;
  dataset: Dataset | null;
  model: MLModel | null;
  logs: string[];
}
