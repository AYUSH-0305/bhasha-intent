import { LANGUAGES, TARGETS } from './languages'
import {
  type Interval,
  inLanguageScore,
  type Metric,
  type Summary,
  score,
  transferScore,
} from './summary'

const percent = (value: number) => `${value * 100}%`

interface Props {
  summary: Summary
  model: string
  metric: Metric
}

/** Each language on one line: before target data, after the largest budget, and the ceiling. */
export function LanguageScores({ summary, model, metric }: Props) {
  const most = Math.max(...summary.budgets)
  return (
    <div className="scores">
      <ul className="key">
        <li className="mark-zero">English and Hindi labels only</li>
        <li className="mark-few">Plus {most.toLocaleString('en')} examples in that language</li>
        <li className="mark-full">Trained on 11,514 examples in that language alone</li>
      </ul>
      <div className="score-grid">
        {LANGUAGES.map(({ code, name }) => {
          const zero = transferScore(summary, model, code, 0)?.[metric]
          const few = TARGETS.includes(code)
            ? transferScore(summary, model, code, most)?.[metric]
            : undefined
          const full = inLanguageScore(summary, model, code)?.[metric]
          return (
            <div className="score-row" key={code}>
              <span className="score-name">{name}</span>
              <div className="score-line" aria-hidden="true">
                {[0.25, 0.5, 0.75].map((tick) => (
                  <i key={tick} style={{ insetInlineStart: percent(tick) }} />
                ))}
                {zero && few && (
                  <span
                    className="span"
                    style={{
                      insetInlineStart: percent(Math.min(zero.value, few.value)),
                      inlineSize: percent(Math.abs(few.value - zero.value)),
                    }}
                  />
                )}
                {full && <Mark kind="full" at={full} />}
                {zero && <Mark kind="zero" at={zero} />}
                {few && <Mark kind="few" at={few} />}
              </div>
              <span className="score-values">
                {zero ? score(zero.value) : 'not measured'}
                {few && (
                  <>
                    {' '}
                    to <strong>{score(few.value)}</strong>
                  </>
                )}
              </span>
            </div>
          )
        })}
        <div className="score-row axis" aria-hidden="true">
          <span />
          <div className="score-line">
            {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
              <span key={tick} style={{ insetInlineStart: percent(tick) }}>
                {tick}
              </span>
            ))}
          </div>
          <span />
        </div>
      </div>
    </div>
  )
}

function Mark({ kind, at }: { kind: 'zero' | 'few' | 'full'; at: Interval }) {
  return (
    <span
      className={`mark mark-${kind}`}
      style={{ insetInlineStart: percent(at.value) }}
      title={`${score(at.value)}, 95% interval ${score(at.low)} to ${score(at.high)}`}
    />
  )
}
