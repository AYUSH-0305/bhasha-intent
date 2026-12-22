import '@fontsource-variable/anek-latin/wdth.css'
import '@fontsource-variable/anek-devanagari/wdth.css'
import '@fontsource-variable/anek-tamil/wdth.css'
import '@fontsource-variable/anek-telugu/wdth.css'
import '@fontsource-variable/anek-bangla/wdth.css'
import '@fontsource-variable/anek-kannada/wdth.css'
import '@fontsource-variable/anek-malayalam/wdth.css'
import './styles.css'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'

const root = document.getElementById('root')
if (!root) throw new Error('index.html has no #root')
createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
