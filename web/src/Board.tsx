import { type FormEvent, type KeyboardEvent, useId, useState } from 'react'
import { type Head, MAX_CHARACTERS, type Prediction, problemWith } from './api'
import examples from './examples.json'
import { intentLabel } from './intents'
import { LANGUAGES, type Language, scriptLanguage } from './languages'
import { usePredictions } from './usePredictions'

const HEADS: { value: Head; label: string }[] = [
  { value: 'zero_shot', label: 'English and Hindi only' },
  { value: 'all_targets', label: 'Plus 1,000 examples in each of the other five' },
]

const percent = (value: number) => `${Math.round(value * 100)}%`

/** Confidence in words. A rounded 100% or 0% would claim a certainty the model does not have. */
function confidenceText(value: number) {
  if (value > 0.99) return 'over 99%'
  if (value < 0.01) return 'under 1%'
  return percent(value)
}

export function Board() {
  const [exampleIndex, setExampleIndex] = useState(0)
  const [language, setLanguage] = useState<Language | null>('ta')
  const [head, setHead] = useState<Head>('all_targets')
  const [attempt, setAttempt] = useState(0)
  const example = examples[exampleIndex] ?? examples[0]
  if (!example) throw new Error('examples.json is empty')

  const [draft, setDraft] = useState<string>(example.texts.ta)
  const [typed, setTyped] = useState<string | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const fieldId = useId()

  const lines = usePredictions(
    LANGUAGES.map(({ code }) => example.texts[code]),
    head,
    attempt,
  )
  const own = usePredictions(typed === null ? [] : [typed], head, attempt)

  const picked = LANGUAGES.findIndex(({ code }) => code === language)
  const current = typed === null ? lines : own
  const answer = current.predictions?.[typed === null ? picked : 0] ?? null

  function pick(index: number, code: Language) {
    const next = examples[index]
    if (!next) return
    setExampleIndex(index)
    setLanguage(code)
    setDraft(next.texts[code])
    setTyped(null)
    setProblem(null)
  }

  function submit(event?: FormEvent) {
    event?.preventDefault()
    const found = problemWith(draft)
    setProblem(found)
    if (found) return
    setTyped(draft.trim())
    setLanguage(null)
  }

  function submitOnEnter(event: KeyboardEvent) {
    // Enter while an input method is composing picks a character; it must not send the form.
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) submit(event)
  }

  return (
    <section className="board" aria-label="Try the model">
      <form onSubmit={submit} noValidate>
        <label htmlFor={fieldId}>A sentence in any of the seven languages</label>
        <div className="field">
          <textarea
            id={fieldId}
            lang={scriptLanguage(draft)}
            rows={1}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={submitOnEnter}
            aria-invalid={problem !== null}
            aria-describedby={`${fieldId}-problem`}
            spellCheck={false}
          />
          <button type="submit">Find the intent</button>
        </div>
        <p id={`${fieldId}-problem`} className="problem" role="alert">
          {problem}
        </p>
        {draft.length > MAX_CHARACTERS * 0.8 && (
          <p className="count">
            {draft.length} of {MAX_CHARACTERS} characters
          </p>
        )}
      </form>

      <fieldset className="heads">
        <legend>Model trained on</legend>
        {HEADS.map(({ value, label }) => (
          <label key={value}>
            <input
              type="radio"
              name="head"
              checked={head === value}
              onChange={() => setHead(value)}
            />
            <span>{label}</span>
          </label>
        ))}
      </fieldset>

      <div className="answer" aria-live="polite" aria-busy={current.loading}>
        {current.failed ? (
          <Offline retry={() => setAttempt((count) => count + 1)} />
        ) : answer ? (
          <Answer prediction={answer} stale={current.loading} />
        ) : (
          <p className="waiting">Reading…</p>
        )}
      </div>

      <div className="versions">
        <div className="versions-head">
          <h2>The same sentence on all seven lines</h2>
          <button
            type="button"
            onClick={() => pick((exampleIndex + 1) % examples.length, language ?? 'ta')}
          >
            Show another sentence
          </button>
        </div>
        <p>
          Labelled <strong>{intentLabel(example.intent)}</strong> in MASSIVE. Choose a line to read
          it above.
        </p>
        <ul>
          {LANGUAGES.map(({ code, name }, index) => (
            <li key={code}>
              <button
                type="button"
                aria-pressed={language === code}
                onClick={() => pick(exampleIndex, code)}
              >
                <span className="line-name">{name}</span>
                <span className="line-text" lang={code}>
                  {example.texts[code]}
                </span>
                <LineResult
                  prediction={lines.predictions?.[index]}
                  expected={example.intent}
                  stale={lines.loading}
                />
              </button>
            </li>
          ))}
        </ul>
      </div>
    </section>
  )
}

function Answer({ prediction, stale }: { prediction: Prediction; stale: boolean }) {
  const [top] = prediction.intents
  if (!top) return null
  const { abstained, threshold } = prediction
  return (
    <div className={stale ? 'stale' : undefined}>
      <p className="verdict">{abstained ? 'Not sure' : intentLabel(top.intent)}</p>
      <p className="verdict-note">
        {abstained
          ? `The closest guess has ${confidenceText(top.confidence)} confidence. This model answers from ${percent(threshold)}.`
          : `Confidence ${confidenceText(top.confidence)}. This model answers from ${percent(threshold)}.`}
      </p>
      <ol className={abstained ? 'guesses unsure' : 'guesses'}>
        {prediction.intents.map(({ intent, confidence }) => (
          <li key={intent}>
            <span className="guess-name">{intentLabel(intent)}</span>
            <span className="track" aria-hidden="true">
              <span style={{ inlineSize: percent(confidence) }} />
              <i style={{ insetInlineStart: percent(threshold) }} />
            </span>
            <span className="guess-value">{confidenceText(confidence)}</span>
          </li>
        ))}
      </ol>
    </div>
  )
}

function LineResult({
  prediction,
  expected,
  stale,
}: {
  prediction: Prediction | undefined
  expected: string
  stale: boolean
}) {
  const top = prediction?.intents[0]
  if (!prediction || !top) return <span className="line-result" />
  const outcome = prediction.abstained ? 'unsure' : top.intent === expected ? 'right' : 'wrong'
  return (
    <span className={`line-result ${outcome}${stale ? ' stale' : ''}`}>
      {outcome === 'unsure' ? 'Not sure' : intentLabel(top.intent)}
      <small>
        {outcome === 'wrong' && 'wrong, '}
        {confidenceText(top.confidence)}
      </small>
    </span>
  )
}

function Offline({ retry }: { retry: () => void }) {
  return (
    <div>
      <p className="verdict">The model is not running</p>
      <p className="verdict-note">
        Start it with <code>uv run uvicorn --factory bhasha.api:create_app</code>, then try again.
        The results below still work.
      </p>
      <button type="button" onClick={retry}>
        Try again
      </button>
    </div>
  )
}
