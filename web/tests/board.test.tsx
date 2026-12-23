import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, expect, test, vi } from 'vitest'
import type { Prediction } from '../src/api'
import { Board } from '../src/Board'
import examples from '../src/examples.json'
import { intentLabel } from '../src/intents'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const sure: Prediction = {
  abstained: false,
  threshold: 0.6,
  intents: [
    { intent: 'play_music', confidence: 0.91 },
    { intent: 'play_radio', confidence: 0.05 },
  ],
}
const unsure: Prediction = {
  abstained: true,
  threshold: 0.6,
  intents: [{ intent: 'alarm_set', confidence: 0.31 }],
}

function serve(answer: (texts: string[], model: string) => Prediction) {
  const fetch = vi.fn(async (_url: string, init: RequestInit) => {
    const { texts, model } = JSON.parse(String(init.body))
    return Response.json({ predictions: texts.map(() => answer(texts, model)) })
  })
  vi.stubGlobal('fetch', fetch)
  return fetch
}

const answerArea = () => document.querySelector('.answer') as HTMLElement

test('shows the intent for the picked sentence in all seven languages', async () => {
  serve(() => sure)
  render(<Board />)
  expect(await within(answerArea()).findByText('Confidence 91%.', { exact: false })).toBeTruthy()
  expect(document.querySelectorAll('.versions li')).toHaveLength(7)
})

test('extreme confidence is not rounded to certainty', async () => {
  serve(() => ({
    ...sure,
    intents: [
      { intent: 'play_music', confidence: 0.998 },
      { intent: 'play_radio', confidence: 0.001 },
    ],
  }))
  render(<Board />)
  expect(
    await within(answerArea()).findByText('Confidence over 99%.', { exact: false }),
  ).toBeTruthy()
  expect(within(answerArea()).getByText('under 1%')).toBeTruthy()
})

test('an unsure model never presents its guess as the answer', async () => {
  serve(() => unsure)
  render(<Board />)
  const verdict = await within(answerArea()).findByText('Not sure')
  expect(verdict.className).toBe('verdict')
  expect(within(answerArea()).getByText(/answers from 60%/)).toBeTruthy()
})

test('a typed sentence is sent as typed, to the chosen model', async () => {
  const fetch = serve((_texts, model) => (model === 'zero_shot' ? unsure : sure))
  render(<Board />)
  await userEvent.click(screen.getByLabelText('English and Hindi only'))
  const field = screen.getByRole('textbox')
  await userEvent.clear(field)
  await userEvent.type(field, 'பாடல் போடு{Enter}')
  await waitFor(() => {
    const bodies = fetch.mock.calls.map(([, init]) => JSON.parse(String(init.body)))
    expect(bodies).toContainEqual({ texts: ['பாடல் போடு'], model: 'zero_shot' })
  })
  expect(field.getAttribute('lang')).toBe('ta')
  expect(await within(answerArea()).findByText('Not sure')).toBeTruthy()
})

test.each([
  ['', 'Type a sentence'],
  ['123 !', 'at least one letter'],
  ['a'.repeat(501), 'This one has 501'],
])('rejects unusable text before asking the service', async (text, message) => {
  const fetch = serve(() => sure)
  render(<Board />)
  await waitFor(() => expect(fetch).toHaveBeenCalledTimes(1))
  const field = screen.getByRole('textbox')
  await userEvent.clear(field)
  if (text) await userEvent.click(field).then(() => userEvent.paste(text))
  await userEvent.click(screen.getByText('Find the intent'))
  expect(screen.getByRole('alert').textContent).toContain(message)
  expect(fetch).toHaveBeenCalledTimes(1)
})

test('explains how to start the service when it is down, and retries', async () => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')))
  render(<Board />)
  expect(await screen.findByText('The model is not running')).toBeTruthy()
  serve(() => sure)
  await userEvent.click(screen.getByText('Try again'))
  expect(await within(answerArea()).findByText(/Confidence 91%/)).toBeTruthy()
})

test('lines that disagree with the MASSIVE label are marked in words', async () => {
  serve(() => ({ ...sure, intents: [{ intent: 'not_it', confidence: 0.8 }] }))
  render(<Board />)
  expect(await screen.findAllByText(/^wrong, 80%$/)).toHaveLength(7)
})

test('intent names read as plain words', () => {
  expect(intentLabel('iot_hue_lightoff')).toBe('Smart home: lights off')
  expect(intentLabel('calendar_set')).toBe('Calendar: set')
  expect(examples.length).toBeGreaterThan(3)
})
