# Design

## Who it is for
1. A reviewer or hiring engineer with two minutes, often on a phone, who wants to try the model and
   see whether the evaluation is serious.
2. An engineer with English and Hindi labels deciding how much Tamil (or Telugu, ...) data to buy.

## One page, two jobs
- **The board:** pick or type a sentence, see the top intents with confidence, or "Not sure".
- **The results:** see how transfer depends on language, model and labelled examples.

## The idea: the station board
Every railway station in India carries a yellow board with its name in the regional script, Hindi
and English, in black letters of the same size. It is the country's most familiar piece of
multilingual typography, and it gives no script priority. The demo is that board: one sentence,
seven scripts, equal weight, with the model's reading beside each line. Yellow is used for the board
and nowhere else.

## Colour
| Token | Value | Use |
|---|---|---|
| `--paper` | `#FFFFFF` | page |
| `--ink` | `#1A1A17` | text, board lettering, bars on the board |
| `--ink-2` | `#55554E` | secondary text, axes |
| `--rule` | `#D9D9D2` | grid lines, table rules |
| `--board` | `#FFCC1A` | the board only |
| `--signal` | `#0B4F9E` | links, focus on paper, the highlighted series |

Charts use one highlighted series in `--signal`; the others are grey with direct labels, so colour
is never the only cue. There is no dark mode: the board is an object with its own colour, and one
well-checked theme is better than two.

## Type
One superfamily, **Anek** (Ek Type, OFL), drawn for Latin and all six Indic scripts used here with
matched weight and size. Self-hosted, so no third-party request.

| Role | Size | Weight / width |
|---|---|---|
| Headline | clamp(2.25rem, 6vw, 4.25rem), line 1.02 | 700, width 85% |
| Board sentence | clamp(1.5rem, 3.4vw, 2.5rem), line 1.3 | 600 |
| Section heading | 1.75rem | 700, width 90% |
| Body | 1.125rem, line 1.55, max 66ch | 400 |
| Labels, axes | 0.9375rem | 450 |

Indic scripts need taller lines than Latin (marks above and below), so shared lines use 1.3 or more.

## Spacing and shape
Steps of 4, 8, 12, 16, 24, 40, 64, 104 px. Left aligned on one text edge; charts may run wider than
text. Corners are square except the board (6 px, as on the enamel originals). No shadows.

## States
- **Loading:** the result area keeps its size and says "Reading…"; the previous answer dims.
- **Empty:** "Type a sentence or pick one below."
- **Not sure:** no intent is presented as the answer. The heading is "Not sure", then the closest
  guesses with outlined, unfilled bars, and the confidence needed for an answer.
- **Service offline:** says the model service is not running and how to start it. Results still work,
  because they come from files built into the page.
- **Too long / no letters:** message under the field, same rule as the API.
- **Long content:** sentences wrap; 500 characters is the limit.

## Accessibility
WCAG AA contrast on both paper and board; language choice is a radio group; charts have a table
view and keyboard-readable values; visible focus everywhere; `lang` set on every Indic run so screen
readers switch voice; `prefers-reduced-motion` removes the bar transition.
