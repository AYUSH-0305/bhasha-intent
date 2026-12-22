import { languageName, TARGETS } from './languages'
import {
  inLanguageScore,
  type Metric,
  MODEL_NAMES,
  type Summary,
  score,
  transferScore,
} from './summary'

const WIDTH = 220
const HEIGHT = 230
const PAD = { top: 10, right: 12, bottom: 30, left: 30 }

const y = (value: number) => PAD.top + (1 - value) * (HEIGHT - PAD.top - PAD.bottom)

interface Props {
  summary: Summary
  models: string[]
  model: string
  metric: Metric
  examples: number
  onExamples: (examples: number) => void
}

/** One panel per unseen language. The chosen model is highlighted, the rest are context. */
export function TransferCurves({ summary, models, model, metric, examples, onExamples }: Props) {
  const steps = [0, ...summary.budgets]
  const largest = Math.max(...steps)
  // Square-root scale: the steps at 50 and 100 stay apart without hiding that 1,000 is far away.
  const x = (n: number) => PAD.left + Math.sqrt(n / largest) * (WIDTH - PAD.left - PAD.right)

  return (
    <div className="panels">
      {TARGETS.map((language) => {
        const current = transferScore(summary, model, language, examples)?.[metric]
        const ceiling = inLanguageScore(summary, model, language)?.[metric].value
        const highlighted = steps.flatMap((n) => {
          const found = transferScore(summary, model, language, n)?.[metric]
          return found ? [{ n, ...found }] : []
        })
        return (
          <figure key={language}>
            <figcaption>
              <strong>{languageName(language)}</strong>
              <span>{current ? score(current.value) : 'not measured'}</span>
            </figcaption>
            <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img">
              <title>
                {`${languageName(language)}, ${MODEL_NAMES[model]}: ${highlighted
                  .map(({ n, value }) => `${score(value)} at ${n}`)
                  .join(', ')} examples`}
              </title>
              {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
                <g key={tick}>
                  <line
                    className="grid"
                    x1={PAD.left}
                    x2={WIDTH - PAD.right}
                    y1={y(tick)}
                    y2={y(tick)}
                  />
                  {tick % 0.5 === 0 && (
                    <text className="tick" x={PAD.left - 6} y={y(tick) + 4} textAnchor="end">
                      {tick}
                    </text>
                  )}
                </g>
              ))}
              {steps
                .filter((n) => n !== 50)
                .map((n) => (
                  <text key={n} className="tick" x={x(n)} y={HEIGHT - 10} textAnchor="middle">
                    {n}
                  </text>
                ))}
              <line className="cursor" x1={x(examples)} x2={x(examples)} y1={y(1)} y2={y(0)} />
              {models
                .filter((name) => name !== model)
                .map((name) => (
                  <polyline
                    key={name}
                    className="context"
                    points={steps
                      .flatMap((n) => {
                        const found = transferScore(summary, name, language, n)
                        return found ? [`${x(n)},${y(found[metric].value)}`] : []
                      })
                      .join(' ')}
                  />
                ))}
              {ceiling !== undefined && (
                <line
                  className="ceiling"
                  x1={PAD.left}
                  x2={WIDTH - PAD.right}
                  y1={y(ceiling)}
                  y2={y(ceiling)}
                />
              )}
              <polygon
                className="interval"
                points={[
                  ...highlighted.map(({ n, high }) => `${x(n)},${y(high)}`),
                  ...highlighted.map(({ n, low }) => `${x(n)},${y(low)}`).reverse(),
                ].join(' ')}
              />
              <polyline
                className="chosen"
                points={highlighted.map(({ n, value }) => `${x(n)},${y(value)}`).join(' ')}
              />
              {highlighted.map(({ n, value }) => (
                <circle
                  key={n}
                  className="dot"
                  cx={x(n)}
                  cy={y(value)}
                  r={n === examples ? 6 : 4}
                />
              ))}
              {steps.map((n, i) => {
                const before = steps[i - 1]
                const after = steps[i + 1]
                const from = before === undefined ? 0 : (x(before) + x(n)) / 2
                const to = after === undefined ? WIDTH : (x(n) + x(after)) / 2
                return (
                  // Pointer shortcut only. The "examples" radio group does the same by keyboard.
                  <rect
                    key={n}
                    x={from}
                    width={to - from}
                    y={0}
                    height={HEIGHT}
                    fill="transparent"
                    onPointerEnter={() => onExamples(n)}
                    onPointerDown={() => onExamples(n)}
                  />
                )
              })}
            </svg>
          </figure>
        )
      })}
    </div>
  )
}
