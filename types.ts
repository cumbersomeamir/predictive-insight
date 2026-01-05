
export enum WorkflowStep {
  INPUT = 'INPUT',
  SCRAPING = 'SCRAPING',
  ANALYSIS = 'ANALYSIS',
  INGESTION = 'INGESTION', // New step for scaling to 20k
  TRAINING = 'TRAINING',
  VALIDATION = 'VALIDATION',
  RESULT = 'RESULT'
}

export interface FeatureStats {
  name: string;
  mean: number;
  stdDev: number;
  min: number;
  max: number;
  correlation_with_target: number;
}

export interface Dataset {
  name: string;
  features: string[];
  totalSamples: number;
  featureStats: FeatureStats[];
  rawRows: { label: string; values: Record<string, number> }[]; // Reference points
  sources: { uri: string; title: string }[];
  summary: string;
}

export interface ModelArchitectureLayer {
  name: string;
  type: string;
  units: string;
  activation: string;
}

export interface MLModel {
  accuracy: number;
  loss: number[];
  weights: Record<string, number>;
  prediction: string;
  confidence: number;
  inference_details: string;
  top_candidates: { name: string; score: number }[];
  algorithm_choice: string;
  algorithm_reasoning: string;
  architecture: ModelArchitectureLayer[];
}

export interface MLState {
  question: string;
  dataset: Dataset | null;
  fullData: any[] | null; // The 20,000 rows
  model: MLModel | null;
  logs: string[];
}
