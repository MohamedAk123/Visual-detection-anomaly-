export type ModelName = "isolation_forest" | "one_class_svm" | "local_similarity";
export type Metric = "auroc" | "precision" | "recall" | "f1";
export const modelLabels: Record<ModelName, string> = { isolation_forest: "Isolation Forest", one_class_svm: "One-Class SVM", local_similarity: "Comparaison avec les normales" };
export const metricLabels: Record<Metric, string> = { auroc: "AUROC", precision: "Précision", recall: "Rappel", f1: "F1-score" };
export type Tracking = { experiment_id: string; parent_run_id: string };
export type Collection = { id: string; label: string; categories: string[]; models_count: number; tracking: Tracking | null };
export type Catalog = { collections: Collection[]; total_models: number; category_count: number; mlflow_url: string };
export type MetricValue = { macro_mean: number | null; valid_categories: number; total_categories: number };
export type ResultRow = { category: string; model: ModelName; auroc: number | null; precision: number | null; recall: number | null; f1: number | null; n_test: number; threshold: number; tn: number; fp: number; fn: number; tp: number };
export type Results = { summary: { categories: string[]; n_train: number; n_validation: number; n_test: number; models: Record<ModelName, Record<Metric, MetricValue>> }; rows: ResultRow[]; exploratory: boolean };
export type Details = { category: string; profile: string; feature_schema: string; height: number; width: number; versions: Record<string, string>; counts: Record<string, number | null>; models: Record<ModelName, { threshold: number; parameters: Record<string, string | number> }> };
export type Example = { id: string; filename: string; defect_type: string; label: number; url: string; annotation_url?: string | null };
export type Annotation = { width: number; height: number; contours: [number, number][][] };
export type Region = { x: number; y: number; width: number; height: number };
export type Localization = { source: "resnet18"; boxes: Region[]; above_threshold: boolean };
export type Decision = { score: number; threshold: number; label: number; decision: string };
export type Prediction = { category: string; collection: string; profile: string; latency_ms: number; request_id: string; models: Record<ModelName, Decision>; references?: Partial<Record<ModelName, Decision>> | null; references_collection?: string; localization?: Localization | null };

export async function api<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, { ...options, cache: "no-store" });
  if (!response.ok) {
    let message = `Erreur ${response.status}`;
    try { const data = await response.json(); if (typeof data.detail === "string") message = data.detail; } catch {}
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export const number = (value: number | null | undefined, digits = 3) => value == null ? "—" : value.toLocaleString("fr-FR", { minimumFractionDigits: digits, maximumFractionDigits: digits });
