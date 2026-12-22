// Captures every state of the page at phone and desktop widths into docs/screenshots.
// Usage: start the API with the built page, then `npm run screenshots`. Set BROWSER_CHANNEL=msedge or
// chrome to use an installed browser instead of Playwright's own.
import { chromium, type Page } from 'playwright'

const URL = process.env.PAGE_URL ?? 'http://127.0.0.1:8000/'
const OUT = '../docs/screenshots'
const SIZES = { desktop: { width: 1360, height: 900 }, mobile: { width: 390, height: 844 } }

const LONG = 'கூகிள் காலெண்டரில் நாளை மாலை ஆறு மணிக்கு என் அம்மாவுடன் சந்திப்பை அமைத்து எனக்கு நினைவூட்டு '

async function submit(page: Page, text: string) {
  await page.getByRole('textbox').fill(text)
  await page.getByRole('button', { name: 'Find the intent' }).click()
}

const settled = (page: Page) => page.locator('.answer[aria-busy="false"] .verdict').waitFor()

const STATES: Record<string, (page: Page) => Promise<void>> = {
  page: settled,
  'not-sure': async (page) => {
    await submit(page, 'ಅದು ಹಾಗೇನಾ')
    await settled(page)
  },
  long: async (page) => {
    await submit(page, LONG.repeat(4))
    await settled(page)
  },
  invalid: async (page) => {
    await settled(page)
    await submit(page, '')
  },
  offline: async (page) => {
    await page.route('**/api/**', (route) => route.abort())
    await page.reload()
    await page.getByText('The model is not running').waitFor()
  },
  loading: async (page) => {
    await page.route('**/api/**', () => {})
    await page.reload()
    await page.getByText('Reading…').waitFor()
  },
}

async function capture(size: keyof typeof SIZES) {
  for (const [state, prepare] of Object.entries(STATES)) {
    const page = await browser.newPage({ viewport: SIZES[size] })
    page.on('pageerror', (error) => console.error(`${size} ${state}: ${error.message}`))
    await page.goto(URL)
    await prepare(page)
    await page.evaluate(() => document.fonts.ready)
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    )
    if (overflow > 0) console.error(`${size} ${state}: page is ${overflow}px too wide`)
    await page.screenshot({ path: `${OUT}/${state}-${size}.png`, fullPage: state === 'page' })
    await page.close()
  }
}

const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL })
await Promise.all([capture('desktop'), capture('mobile')])
await browser.close()
