import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import { ArrowUp, MessageCircle } from 'lucide-react'
import { LIMITS, getChatHistory, sendChat, type ChatMessage } from '../api'
import { Card, CardHeader, Spinner } from './ui'

const SUGGESTIONS = [
  'Which swing was my best?',
  'Why does that matter?',
  'What should I work on first?',
]

export function ChatPanel({ jobId }: { jobId: string }) {
  const [draft, setDraft] = useState('')
  const queryClient = useQueryClient()
  const listRef = useRef<HTMLDivElement>(null)

  const { data: messages = [] } = useQuery({
    queryKey: ['chat', jobId],
    queryFn: () => getChatHistory(jobId),
  })

  const mutation = useMutation({
    mutationFn: (message: string) => sendChat(jobId, message),
    // Show the user's message straight away rather than after the round trip --
    // the coach can take several seconds when it re-watches the video.
    onMutate: async (message) => {
      await queryClient.cancelQueries({ queryKey: ['chat', jobId] })
      const previous = queryClient.getQueryData<ChatMessage[]>(['chat', jobId]) ?? []
      queryClient.setQueryData<ChatMessage[]>(['chat', jobId], [
        ...previous,
        { role: 'user', content: message },
      ])
      return { previous }
    },
    onError: (_err, _msg, context) => {
      queryClient.setQueryData(['chat', jobId], context?.previous ?? [])
    },
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: ['chat', jobId] })
    },
  })

  // Scroll the message list itself, not the page: scrollIntoView would yank the
  // whole dashboard down to the chat whenever a results page with history loads.
  useEffect(() => {
    const el = listRef.current
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
  }, [messages.length, mutation.isPending])

  function submit(text: string) {
    const trimmed = text.trim()
    if (!trimmed || mutation.isPending) return
    mutation.mutate(trimmed)
    setDraft('')
  }

  return (
    <Card>
      <CardHeader
        icon={<MessageCircle className="h-4 w-4" />}
        title="Ask your coach"
        subtitle="Follow up on anything above. The coach can re-watch a specific swing to answer."
      />

      <div className="flex flex-col gap-4 px-5 py-5 sm:px-7">
        {messages.length === 0 && !mutation.isPending && (
          <div className="flex flex-wrap gap-2">
            {SUGGESTIONS.map((s) => (
              <button
                key={s}
                onClick={() => submit(s)}
                className="rounded-full border border-line-strong px-3.5 py-1.5 text-sm font-medium text-fg-muted transition-colors hover:border-accent hover:bg-accent-soft hover:text-accent"
              >
                {s}
              </button>
            ))}
          </div>
        )}

        {messages.length > 0 && (
          <div ref={listRef} className="flex max-h-[28rem] flex-col gap-4 overflow-y-auto pr-1">
            {messages.map((m, i) => (
              <div
                key={i}
                className={
                  m.role === 'user'
                    ? 'max-w-[85%] self-end rounded-2xl rounded-br-md bg-accent px-4 py-2.5 text-[15px] text-accent-fg'
                    : 'max-w-[92%] self-start rounded-2xl rounded-bl-md bg-subtle px-4 py-3'
                }
              >
                {m.role === 'user' ? (
                  m.content
                ) : (
                  <div className="prose prose-sm max-w-none prose-p:my-2 prose-p:leading-relaxed prose-p:text-fg prose-strong:text-fg prose-li:text-fg">
                    <Markdown>{m.content}</Markdown>
                  </div>
                )}
              </div>
            ))}
            {mutation.isPending && (
              <div className="flex items-center gap-2.5 self-start rounded-2xl rounded-bl-md bg-subtle px-4 py-3 text-sm text-fg-muted">
                <Spinner className="h-3.5 w-3.5 text-accent" />
                Thinking — may be re-watching your video…
              </div>
            )}
          </div>
        )}

        {mutation.isError && <p className="text-sm text-danger">{mutation.error.message}</p>}

        <form
          onSubmit={(e) => {
            e.preventDefault()
            submit(draft)
          }}
          className="flex items-center gap-2 rounded-full border border-line-strong bg-surface py-1.5 pl-5 pr-1.5 transition-colors focus-within:border-accent focus-within:ring-4 focus-within:ring-accent/10"
        >
          <input
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="Was my elbow bent at contact?"
            aria-label="Ask a question about your swing"
            // Matches the server's cap, so the limit is felt as the field simply
            // stopping rather than as a 422 after pressing Ask.
            maxLength={LIMITS.maxChatChars}
            disabled={mutation.isPending}
            className="min-w-0 flex-1 bg-transparent text-base text-fg placeholder:text-fg-faint focus:outline-none disabled:opacity-50 sm:text-[15px]"
          />
          <button
            type="submit"
            aria-label="Ask"
            disabled={mutation.isPending || !draft.trim()}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-accent text-accent-fg transition-colors hover:bg-accent-hover disabled:bg-subtle disabled:text-fg-faint"
          >
            <ArrowUp className="h-4 w-4" strokeWidth={2.5} />
          </button>
        </form>
      </div>
    </Card>
  )
}
