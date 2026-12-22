import { useState } from 'react'
import { Abstention } from './Abstention'
import { LanguageScores } from './LanguageScores'
import { LANGUAGES, languageName, TARGETS } from './languages'
import {
  inLanguageScore,
  type Metric,
  MODEL_NAMES,
  modelsIn,
  type Summary,
  score,
  transferScore,
} from './summary'
import { TransferCurves } from './TransferCurves'

const METRICS: { value: Metric; label: string }[] = [
  { value: 'macro_f1', label: 'Macro-F1' },
  { value: 'accuracy', label: 'Accuracy' },
]

export function Results({ summary }: { summary: Summary }) {
  const models = modelsIn(summary)
  const [model, setModel] = useState(summary.selected_encoder)
  const [metric, setMetric] = useState<Metric>('macro_f1')
  const [examples, setExamples] = useState(100)
  const steps = [0, ...summary.budgets]
  const metricName = METRICS.find(({ value }) => value === metric)?.label

  return (
    <>
      <section aria-labelledby="transfer">
        <h2 id="transfer">How far do English and Hindi labels carry?</h2>
        <Finding summary={summary} />
        <div className="controls">
          <label className="select">
            Model
            <select value={model} onChange={(event) => setModel(event.target.value)}>
              {models.map((name) => (
                <option key={name} value={name}>
                  {MODEL_NAMES[name]}
                </option>
              ))}
            </select>
          </label>
          <fieldset>
            <legend>Score</legend>
            {METRICS.map(({ value, label }) => (
              <label key={value}>
                <input
                  type="radio"
                  name="metric"
                  checked={metric === value}
                  onChange={() => setMetric(value)}
                />
                <span>{label}</span>
              </label>
            ))}
          </fieldset>
          <fieldset>
            <legend>Examples in the new language</legend>
            {steps.map((n) => (
              <label key={n}>
                <input
                  type="radio"
                  name="examples"
                  checked={examples === n}
                  onChange={() => setExamples(n)}
                />
                <span>{n.toLocaleString('en')}</span>
              </label>
            ))}
          </fieldset>
        </div>
        <TransferCurves
          summary={summary}
          models={models}
          model={model}
          metric={metric}
          examples={examples}
          onExamples={setExamples}
        />
        <p className="caption">
          {metricName} on {summary.utterances.toLocaleString('en')} test sentences per language, for{' '}
          {MODEL_NAMES[model]} in blue with its 95% interval and the other models in grey. The
          horizontal scale is the square root of the number of examples. The dashed line is the same
          model trained on all 11,514 sentences of that language.
        </p>
      </section>

      <section aria-labelledby="languages">
        <h2 id="languages">Language by language</h2>
        <LanguageScores summary={summary} model={model} metric={metric} />
        <p className="caption">
          {metricName} for {MODEL_NAMES[model]}. English and Hindi were in the training data, so
          their first mark is not a transfer score.
        </p>
        <details>
          <summary>All {metricName} values as a table</summary>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Language</th>
                  {steps.map((n) => (
                    <th scope="col" key={n}>
                      {n.toLocaleString('en')}
                    </th>
                  ))}
                  <th scope="col">Full, in-language</th>
                </tr>
              </thead>
              <tbody>
                {models.flatMap((name) =>
                  LANGUAGES.map(({ code }) => {
                    const cells = [
                      ...steps.map((n) => transferScore(summary, name, code, n)?.[metric]),
                      inLanguageScore(summary, name, code)?.[metric],
                    ]
                    return (
                      <tr key={`${name}-${code}`}>
                        <th scope="row">{MODEL_NAMES[name]}</th>
                        <td>{languageName(code)}</td>
                        {cells.map((cell, i) => (
                          <td key={steps[i] ?? 'full'}>
                            {cell
                              ? `${score(cell.value)} (${score(cell.low)} to ${score(cell.high)})`
                              : ''}
                          </td>
                        ))}
                      </tr>
                    )
                  }),
                )}
              </tbody>
            </table>
          </div>
        </details>
      </section>

      <section aria-labelledby="unsure">
        <h2 id="unsure">What “not sure” costs</h2>
        <p>
          The board says “Not sure” below a confidence threshold. The threshold was set so that
          English and Hindi answers are {Math.round(summary.abstain_accuracy * 100)}% correct,
          because those are the only labels the team would have. Move it to see what happens in the
          other five.
        </p>
        <Abstention summary={summary} />
      </section>
    </>
  )
}

/** The headline finding, worded from the numbers so that it cannot drift from them. */
function Finding({ summary }: { summary: Summary }) {
  const model = summary.selected_encoder
  const most = Math.max(...summary.budgets)
  const range = (values: (number | undefined)[]) => {
    const known = values.filter((value) => value !== undefined)
    return `${score(Math.min(...known))} to ${score(Math.max(...known))}`
  }
  const at = (n: number) =>
    range(TARGETS.map((code) => transferScore(summary, model, code, n)?.macro_f1.value))
  const ceiling = range(
    TARGETS.map((code) => inLanguageScore(summary, model, code)?.macro_f1.value),
  )
  return (
    <p>
      With frozen {MODEL_NAMES[model]} sentence vectors and labels in English and Hindi only,
      macro-F1 on the five unseen languages is {at(0)}. Adding {most.toLocaleString('en')} labelled
      sentences in the new language gives {at(most)}. Labelling all 11,514 in that language gives{' '}
      {ceiling}.
    </p>
  )
}
