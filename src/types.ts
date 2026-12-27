export type Source = "Hugging Face" | "Kaggle" | "OpenML" | "UCI";

export interface Dataset {
  id: string;
  name: string;
  source: Source;
  description: string | null;
  url: string;
  task_types: string[];
  domain: string | null;
  features: string[];
  feature_count: number;
  target: string | null;
  target_status: string | null;
  data_type: string | null;
  data_format: string;
  license: string;
  size_bytes: number | null;
  rows: number;
  downloads: number | null;
  download_url: string | null;
  metadata_verified: boolean;
}

export interface Recommendation {
  dataset: Dataset;
  score: number;
  factors: {
    task_relevance: number;
    semantic_similarity: number;
    feature_compatibility: number;
    metadata_quality: number;
    domain_relevance: number;
    usability: number;
  };
  weighted_contributions: Record<string, number>;
  compatibility: { status: string; compatible: boolean; details: string };
  quality: {
    score: number;
    assessment: string;
    indicators: Record<string, boolean>;
    component_scores: Record<string, number>;
    content_inspected: boolean;
  };
  explanation: string;
}

export interface SearchResponse {
  requirements: { task_type: string; domain: string | null; keywords: string[] };
  results: Recommendation[];
  providers: Record<string, string>;
  verified_count: number;
}
