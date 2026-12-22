export const LANGUAGES = [
  { code: 'en', name: 'English', native: 'English' },
  { code: 'hi', name: 'Hindi', native: 'हिन्दी' },
  { code: 'ta', name: 'Tamil', native: 'தமிழ்' },
  { code: 'te', name: 'Telugu', native: 'తెలుగు' },
  { code: 'bn', name: 'Bengali', native: 'বাংলা' },
  { code: 'kn', name: 'Kannada', native: 'ಕನ್ನಡ' },
  { code: 'ml', name: 'Malayalam', native: 'മലയാളം' },
] as const

export type Language = (typeof LANGUAGES)[number]['code']

/** Languages the zero-shot model never saw a label for. */
export const TARGETS: readonly Language[] = ['ta', 'te', 'bn', 'kn', 'ml']

export function languageName(code: Language): string {
  return LANGUAGES.find((language) => language.code === code)?.name ?? code
}

const SCRIPTS: [RegExp, Language][] = [
  [/\p{Script=Devanagari}/u, 'hi'],
  [/\p{Script=Tamil}/u, 'ta'],
  [/\p{Script=Telugu}/u, 'te'],
  [/\p{Script=Bengali}/u, 'bn'],
  [/\p{Script=Kannada}/u, 'kn'],
  [/\p{Script=Malayalam}/u, 'ml'],
]

/** Language guessed from the script, only to set `lang` for fonts and screen readers. */
export function scriptLanguage(text: string): Language {
  return SCRIPTS.find(([pattern]) => pattern.test(text))?.[1] ?? 'en'
}
