export type Source = "Hugging Face" | "Kaggle" | "OpenML" | "UCI";

export interface Dataset {
  id: string;
  name: string;
  source: Source;
  description: string;
  url: string;
  task_types: string[];
  domain: string;
  features: string[];
  target: string;
  target_type: string;
  data_type: string;
  license: string;
  size_bytes: number | null;
  rows: number;
  downloads: number | null;
  download_url: string | null;
}

export interface Recommendation {
  dataset: Dataset;
  score: number;
  factors: Record<string, number>;
  compatibility: { status: string; compatible: boolean; details: string };
  quality: {
    score: number;
    assessment: string;
    limitations: string[];
    indicators: Record<string, boolean>;
    content_inspected: boolean;
  };
  explanation: string;
}

export interface SearchResponse {
  requirements: { task_type: string; domain: string | null; keywords: string[] };
  results: Recommendation[];
  providers: Record<string, string>;
}
