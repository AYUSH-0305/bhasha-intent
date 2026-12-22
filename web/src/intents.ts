const SCENARIOS: Record<string, string> = {
  iot: 'Smart home',
  qa: 'Question',
  datetime: 'Date and time',
}

const ACTIONS: Record<string, string> = {
  hue_lightchange: 'change light colour',
  hue_lightdim: 'dim lights',
  hue_lightoff: 'lights off',
  hue_lighton: 'lights on',
  hue_lightup: 'brighten lights',
  wemo_off: 'plug off',
  wemo_on: 'plug on',
  cleaning: 'start vacuum',
  coffee: 'make coffee',
  createoradd: 'create or add',
  addcontact: 'add contact',
  querycontact: 'look up contact',
  sendemail: 'send',
  dislikeness: 'dislike',
  likeness: 'like',
  quirky: 'chit-chat',
  greet: 'greeting',
  maths: 'arithmetic',
}

/** `iot_hue_lightoff` becomes `Smart home: lights off`. */
export function intentLabel(intent: string): string {
  const split = intent.indexOf('_')
  const scenario = intent.slice(0, split)
  const action = intent.slice(split + 1)
  const name = SCENARIOS[scenario] ?? scenario.charAt(0).toUpperCase() + scenario.slice(1)
  return `${name}: ${ACTIONS[action] ?? action.replaceAll('_', ' ')}`
}
