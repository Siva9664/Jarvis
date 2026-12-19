import { useEffect, useRef, useState } from 'react'
import { desktop, nodeApi, nodeToken } from '../services/node'

export function Unlock({ connected }: { connected: (token: string) => void }) {
  const [value, setValue] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function connect(secret: string) {
    if (!secret.trim()) return
    setBusy(true)
    setError('')
    nodeToken.set(secret)
    try {
      await nodeApi.status()
      connected(nodeToken.get())
    } catch (e) {
      nodeToken.clear()
      setError((e as Error).message)
    } finally { setValue(''); setBusy(false) }
  }

  return <main className="j-unlock"><div className="j-intro"><div className="j-reactor" aria-hidden="true"><i/><i/><i/><b>J</b></div><p className="j-kicker">PERSONAL INTELLIGENCE SYSTEM</p><h2>Intelligence.<br/>Without boundaries.</h2><p>Local intelligence · Secure device mesh</p></div><form className="card space-y-5" onSubmit={e => {
    e.preventDefault(); void connect(value)
  }}>
    <div className="j-brand"><span>J</span> JARVIS</div>
    <h1 className="text-3xl font-semibold">Connect this device</h1>
    <p className="text-gray-300">Choose the local key file from <code>~/.jarvis/node/control.token</code>.
      On Linux, press Ctrl+H in the file picker to show hidden folders.</p>
    <label className="block text-sm">Local control key
      <input className="mt-2 block w-full text-sm" type="file" disabled={busy}
        onChange={async e => {
          const f = e.target.files?.[0]
          e.target.value = ''
          if (!f) return
          if (f.name !== 'control.token' || f.size > 512) { setError('Select the control.token file.'); return }
          try { await connect(await f.text()) } catch { setError('Cannot read the selected file.') }
        }} />
    </label>
    <p className="text-xs text-gray-400">Alternatively paste the token below. It stays in this tab until you lock or close it.</p>
    <input type="password" autoComplete="off" aria-label="Control token" value={value} disabled={busy}
      className="w-full rounded-lg bg-gray-950 p-3" placeholder="Paste local control token" onChange={e => setValue(e.target.value)} />
    {error && <p role="alert" className="text-amber-300">{error}</p>}
    <button className="btn-primary w-full" disabled={!value.trim() || busy}>{busy ? 'Connecting…' : 'Connect'}</button>
  </form></main>
}

export function Dictate({ onText }: { onText: (text: string) => void }) {
  const [state, setState] = useState<'idle'|'starting'|'listening'|'processing'>('idle')
  const [error, setError] = useState('')
  const recorder = useRef<MediaRecorder | null>(null)
  const mounted = useRef(false)
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      const active = recorder.current
      if (active && active.state !== 'inactive') active.stop()
      active?.stream.getTracks().forEach(t => t.stop())
    }
  }, [])
  if (!desktop) return null
  async function start() {
    let stream: MediaStream | undefined
    try {
      setState('starting')
      setError('')
      stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      if (!mounted.current) { stream.getTracks().forEach(t => t.stop()); return }
      const rec = new MediaRecorder(stream)
      const chunks: Blob[] = []
      recorder.current = rec
      rec.ondataavailable = e => chunks.push(e.data)
      rec.start()
      setState('listening')
      const limit = setTimeout(() => { if (rec.state === 'recording') rec.stop() }, 29000)
      rec.onstop = async () => {
        clearTimeout(limit)
        rec.stream.getTracks().forEach(t => t.stop())
        recorder.current = null
        if (!mounted.current) return
        setState('processing')
        try {
          const ctx = new OfflineAudioContext(1, 1, 16000)
          const decoded = await ctx.decodeAudioData(await new Blob(chunks).arrayBuffer())
          const samples = decoded.getChannelData(0).slice(0, 480000)
          const { text } = await nodeApi.transcribe(samples.buffer)
          if (!mounted.current) return
          if (!text) setError('No speech detected. Try again.')
          else onText(text)
        } catch (e) { if (mounted.current) setError((e as Error).message) }
        finally { if (mounted.current) setState('idle') }
      }
    } catch (e) {
      stream?.getTracks().forEach(t => t.stop())
      if (mounted.current) { setState('idle'); setError((e as Error).message) }
    }
  }
  return <div className="flex flex-wrap items-center gap-2 text-xs">
    <button className={state === 'listening' ? 'btn-primary' : 'btn-secondary'}
      disabled={state === 'starting' || state === 'processing'}
      onClick={() => state === 'listening' ? recorder.current?.stop() : void start()}>
      {{idle:'Dictate', starting:'Opening microphone…', listening:'Stop recording', processing:'Transcribing…'}[state]}
    </button>
    <span className="text-gray-400">Offline dictation · 29 seconds max · Review before sending</span>
    {error && <p role="alert" className="text-amber-300">{error}</p>}
  </div>
}

export function Speak({ text }: { text: string }) {
  const [error, setError] = useState('')
  useEffect(() => () => window.speechSynthesis?.cancel(), [text])
  if (!text || !window.speechSynthesis) return null
  const read = () => {
    const speech = window.speechSynthesis
    const lang = /[\u0b80-\u0bff]/.test(text) ? 'ta' : 'en'
    const voice = speech.getVoices().find(v => v.localService && v.lang.startsWith(lang))
    if (!voice) { setError('No local speech voice for this language.'); return }
    setError('')
    speech.cancel()
    const line = new SpeechSynthesisUtterance(text)
    line.voice = voice
    line.lang = voice.lang
    speech.speak(line)
  }
  return <div className="flex flex-wrap items-center gap-2 text-xs">
    <button className="btn-secondary" onClick={read}>Read aloud</button>
    <button className="btn-secondary" onClick={() => window.speechSynthesis.cancel()}>Stop audio</button>
    {error && <span role="alert">{error}</span>}
  </div>
}
