// src/pages/Chat.tsx
import React, { useState } from 'react'
import { useJarvisStore } from '../hooks/useJarvisStore'

export default function Chat() {
  const { chat } = useJarvisStore()
  const [input, setInput] = useState('')
  const [messages, setMessages] = useState<string[]>([])

  const send = async () => {
    if (!input.trim()) return
    const userMsg = `You: ${input}`
    setMessages(prev => [...prev, userMsg])
    try {
      const reply = await chat(input)
      setMessages(prev => [...prev, `Jarvis: ${reply}`])
    } catch (e) {
      setMessages(prev => [...prev, `Error: ${e}`])
    }
    setInput('')
  }

  const handleKey = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      send()
    }
  }

  return (
    <div className="p-6 flex flex-col h-screen">
      <h1 className="text-2xl font-bold mb-4">Chat with JARVIS</h1>
      <div className="flex-1 overflow-y-auto mb-4 space-y-2">
        {messages.map((msg, i) => (
          <div key={i} className={msg.startsWith('You:') ? 'text-gray-200' : 'text-cyan-400'}>
            {msg}
          </div>
        ))}
      </div>
      <textarea
        className="w-full p-2 rounded bg-gray-800 text-gray-100 border border-gray-700 focus:outline-none"
        rows={2}
        value={input}
        onChange={e => setInput(e.target.value)}
        onKeyDown={handleKey}
        placeholder="Type a message..."
      />
      <button
        className="mt-2 btn-primary self-end"
        onClick={send}
      >Send</button>
    </div>
  )
}
