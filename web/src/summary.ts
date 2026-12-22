import type { Head } from './api'
import type { Language } from './languages'

export interface Interval {
  value: number
  low: number
  high: number
}

export interface ScoreRow {
  model: string
  regime: 'zero_shot' | 'few_shot' | 'all_targets' | 'target_only' | 'in_language' | 'overlap'
  source: string
  language: Language
  n_target: number
  seeds: number
  accuracy: Interval
  macro_f1: Interval
  macro_f1_clean: number
  ece: number
  ece_uncalibrated: number
}

export interface CoveragePoint {
  threshold: number
  coverage: number
  accuracy: number | null
}

export interface Summary {
  split: string
  utterances: number
  selected_encoder: string
  abstain_accuracy: number
  budgets: number[]
  scores: ScoreRow[]
  abstention: Record<
    Head,
    { threshold: number; languages: { language: Language; curve: CoveragePoint[] }[] }
  >
}

export type Metric = 'macro_f1' | 'accuracy'

export const MODEL_NAMES: Record<string, string> = {
  labse: 'LaBSE',
  'e5-small': 'E5-small',
  minilm: 'MiniLM',
  tfidf: 'TF-IDF',
  'tfidf-folded': 'TF-IDF, scripts folded',
  majority: 'Majority class',
  finetuned: 'Fine-tuned transformer',
}

export function modelsIn(summary: Summary): string[] {
  const present = new Set(summary.scores.map((row) => row.model))
  return Object.keys(MODEL_NAMES).filter((model) => present.has(model))
}

/** English + Hindi plus `examples` target sentences; zero examples is the zero-shot model. */
export function transferScore(
  summary: Summary,
  model: string,
  language: Language,
  examples: number,
): ScoreRow | undefined {
  const regime = examples === 0 ? 'zero_shot' : 'few_shot'
  return summary.scores.find(
    (row) =>
      row.model === model &&
      row.regime === regime &&
      row.source === 'en+hi' &&
      row.language === language &&
      row.n_target === examples,
  )
}

/** Trained on the full train split of the language it is scored on. */
export function inLanguageScore(
  summary: Summary,
  model: string,
  language: Language,
): ScoreRow | undefined {
  return summary.scores.find(
    (row) => row.model === model && row.regime === 'in_language' && row.language === language,
  )
}

export const score = (value: number) => value.toFixed(2)
