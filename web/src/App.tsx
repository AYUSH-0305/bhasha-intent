import summary from '../../results/test/summary.json'
import { Board } from './Board'
import { Results } from './Results'
import type { Summary } from './summary'

export function App() {
  return (
    <>
      <header>
        <h1>Labels in two languages, sentences in seven</h1>
        <p>
          A voice assistant team has English and Hindi training data. Will its intent classifier
          understand Tamil, Telugu, Bengali, Kannada and Malayalam? Try it, then see the
          measurements.
        </p>
      </header>
      <main>
        <Board />
        <Results summary={summary as unknown as Summary} />
      </main>
      <footer>
        <p>
          Sentences and labels come from <a href="https://github.com/alexa/massive">MASSIVE 1.1</a>{' '}
          by Amazon, used under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>
          . Code, method and limitations are in the{' '}
          <a href="https://github.com/AYUSH-0305/bhasha-intent">project repository</a>. Set in Anek
          by Ek Type.
        </p>
      </footer>
    </>
  )
}
