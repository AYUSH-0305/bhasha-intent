export type Head = 'zero_shot' | 'all_targets'

export interface ScoredIntent {
  intent: string
  confidence: number
}

export interface Prediction {
  abstained: boolean
  threshold: number
  intents: ScoredIntent[]
}

export const MAX_CHARACTERS = 500

/** Same rule as the API, so most mistakes are caught before a request. */
export function problemWith(text: string): string | null {
  if (text.trim() === '') return 'Type a sentence or pick one below.'
  if (!/\p{L}/u.test(text)) return 'The sentence needs at least one letter.'
  if (text.length > MAX_CHARACTERS) {
    return `Keep it under ${MAX_CHARACTERS} characters. This one has ${text.length}.`
  }
  return null
}

export async function predict(
  texts: string[],
  model: Head,
  signal: AbortSignal,
): Promise<Prediction[]> {
  const response = await fetch('/api/predict/batch', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ texts, model }),
    signal,
  })
  if (!response.ok) throw new Error(`The model service answered with status ${response.status}`)
  const body: { predictions: Prediction[] } = await response.json()
  return body.predictions
}
