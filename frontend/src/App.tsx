import { useMutation, useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { getJob, uploadVideo } from './api'
import { Landing } from './components/Landing'
import { Footer, Nav } from './components/SiteChrome'
import { ErrorPanel, StatusView } from './components/StatusView'
import { Card, Spinner } from './components/ui'

/** The job id lives in the URL (?job=...) so a refresh, a bookmark or a shared
 *  link lands back on the same analysis instead of the empty upload page.
 *  A query param rather than a path because FastAPI serves the built frontend
 *  at / and owns /videos/* for the API. */
function jobFromUrl(): string | null {
  return new URLSearchParams(window.location.search).get('job')
}

function App() {
  const [jobId, setJobId] = useState<string | null>(jobFromUrl)
  // Only known for uploads made in this tab; a reloaded page falls back to a
  // generic label rather than storing filenames server-side just for display.
  const [fileName, setFileName] = useState<string | null>(null)

  useEffect(() => {
    const onPop = () => setJobId(jobFromUrl())
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  const uploadMutation = useMutation({
    mutationFn: uploadVideo,
    onSuccess: (data) => {
      window.history.pushState(null, '', `?job=${encodeURIComponent(data.job_id)}`)
      setJobId(data.job_id)
      window.scrollTo({ top: 0 })
    },
  })

  const jobQuery = useQuery({
    queryKey: ['job', jobId],
    queryFn: () => getJob(jobId!),
    enabled: jobId !== null,
    refetchInterval: (query) => {
      const status = query.state.data?.status
      // Stage changes are the point of the progress view, and a 3s interval
      // made the steps feel laggy.
      return status === 'done' || status === 'error' ? false : 1500
    },
  })

  function goHome() {
    if (jobId !== null) window.history.pushState(null, '', window.location.pathname)
    setJobId(null)
    setFileName(null)
    uploadMutation.reset()
    window.scrollTo({ top: 0 })
  }

  return (
    <div className="flex min-h-screen flex-col bg-canvas text-fg">
      <Nav mode={jobId === null ? 'landing' : 'app'} onHome={goHome} />

      <main className="flex-1">
        {jobId === null ? (
          <Landing
            onFileSelected={(file, hand) => {
              setFileName(file.name)
              uploadMutation.mutate({ file, hand })
            }}
            uploading={uploadMutation.isPending}
            uploadError={uploadMutation.isError ? uploadMutation.error.message : null}
          />
        ) : (
          <div className="mx-auto max-w-6xl px-5 py-10 sm:px-8 sm:py-14">
            {jobQuery.data ? (
              <StatusView job={jobQuery.data} fileName={fileName} onReset={goHome} />
            ) : jobQuery.isError ? (
              <ErrorPanel
                title="We couldn't find that analysis"
                detail={jobQuery.error.message}
                hint="Check that the link was copied in full, or start a new analysis."
                onReset={goHome}
              />
            ) : (
              <div className="mx-auto max-w-xl">
                <Card className="flex items-center justify-center gap-3 p-12 text-sm text-fg-muted">
                  <Spinner className="h-4 w-4 text-accent" />
                  Loading your analysis…
                </Card>
              </div>
            )}
          </div>
        )}
      </main>

      <Footer />
    </div>
  )
}

export default App
