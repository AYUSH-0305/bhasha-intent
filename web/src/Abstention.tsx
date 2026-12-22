import { useId, useState } from 'react'
import type { Head } from './api'
import { languageName } from './languages'
import type { Summary } from './summary'

const percent = (value: number) => `${Math.round(value * 100)}%`

/** Moves the confidence threshold and shows what each language gives up and gains. */
export function Abstention({ summary }: { summary: Summary }) {
  const [head, setHead] = useState<Head>('zero_shot')
  const block = summary.abstention[head]
  const thresholds = block.languages[0]?.curve.map((point) => point.threshold) ?? []
  const nearest = (target: number) =>
    thresholds.reduce(
      (best, value, i) =>
        Math.abs(value - target) < Math.abs((thresholds[best] ?? 0) - target) ? i : best,
      0,
    )
  const [step, setStep] = useState(() => nearest(block.threshold))
  const sliderId = useId()
  const threshold = thresholds[step] ?? 0

  return (
    <div className="abstention">
      <div className="controls">
        <fieldset>
          <legend>Trained on</legend>
          {(
            [
              ['zero_shot', 'English and Hindi'],
              ['all_targets', 'Plus target examples'],
            ] as const
          ).map(([value, label]) => (
            <label key={value}>
              <input
                type="radio"
                name="abstain-head"
                checked={head === value}
                onChange={() => {
                  setHead(value)
                  setStep(nearest(summary.abstention[value].threshold))
                }}
              />
              <span>{label}</span>
            </label>
          ))}
        </fieldset>
        <div className="slider">
          <label htmlFor={sliderId}>Answer only above {percent(threshold)} confidence</label>
          <input
            id={sliderId}
            type="range"
            min={0}
            max={thresholds.length - 1}
            value={step}
            aria-valuetext={percent(threshold)}
            onChange={(event) => setStep(Number(event.target.value))}
          />
        </div>
      </div>
      <table className="abstain-table">
        <thead>
          <tr>
            <th scope="col">Language</th>
            <th scope="col">Sentences answered</th>
            <th scope="col">Correct when answered</th>
          </tr>
        </thead>
        <tbody>
          {block.languages.map(({ language, curve }) => {
            const point = curve[step]
            if (!point) return null
            return (
              <tr key={language}>
                <th scope="row">{languageName(language)}</th>
                <td>
                  <span className="cover" aria-hidden="true">
                    <span style={{ inlineSize: percent(point.coverage) }} />
                  </span>
                  {percent(point.coverage)}
                </td>
                <td>{point.accuracy === null ? 'none answered' : percent(point.accuracy)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
