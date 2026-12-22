import { useEffect, useState } from 'react'
import { type Head, type Prediction, predict } from './api'

export interface PredictionState {
  /** Kept while a new request runs, so the page does not jump. */
  predictions: Prediction[] | null
  loading: boolean
  failed: boolean
}

/** Predictions for `texts`, refetched when they or the model change. `attempt` forces a retry. */
export function usePredictions(texts: string[], model: Head, attempt: number): PredictionState {
  const [state, setState] = useState<PredictionState>({
    predictions: null,
    loading: texts.length > 0,
    failed: false,
  })
  const key = JSON.stringify([texts, model, attempt])

  useEffect(() => {
    const [wanted, head] = JSON.parse(key) as [string[], Head, number]
    if (wanted.length === 0) return
    const controller = new AbortController()
    setState((previous) => ({ ...previous, loading: true, failed: false }))
    predict(wanted, head, controller.signal).then(
      (predictions) => setState({ predictions, loading: false, failed: false }),
      () => {
        if (!controller.signal.aborted) {
          setState({ predictions: null, loading: false, failed: true })
        }
      },
    )
    return () => controller.abort()
  }, [key])

  return state
}
