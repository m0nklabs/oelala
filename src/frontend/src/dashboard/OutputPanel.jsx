import { useMemo, useState } from 'react'
import { getMediaUrl } from '../config'
import AutoPlayVideo from '../components/AutoPlayVideo'
import { useVideoHistory } from './useVideoHistory'
import { Download, ExternalLink, History, Film, X, Clock } from 'lucide-react'

function formatDuration(seconds) {
  const mins = Math.floor(seconds / 60)
  const secs = Math.floor(seconds % 60)
  return `${mins}:${secs.toString().padStart(2, '0')}`
}

export default function OutputPanel({ output, refreshToken, onSelectHistoryVideo, onClose }) {
  const [historyOpen, setHistoryOpen] = useState(false)
  const [videoDuration, setVideoDuration] = useState(null)
  const [showDuration, setShowDuration] = useState(false)
  const { videos, loading, error } = useVideoHistory(refreshToken)

  const content = useMemo(() => {
    if (!output) {
      return (
        <div className="placeholder-state">
          <div className="placeholder-icon">
            <Film />
          </div>
          <h3>Ready to Create</h3>
          <p className="muted">Configure parameters and click Generate</p>
        </div>
      )
    }

    if (output.kind === 'video') {
      return (
        <div className="media-container">
          <div
            className="video-wrapper"
            onMouseEnter={() => setShowDuration(true)}
            onMouseLeave={() => setShowDuration(false)}
          >
            <AutoPlayVideo
              className="media-preview"
              controls
              // This is the "here is your fresh result" surface: keep the sound
              // the panel had before. Browsers may refuse audible autoplay; the
              // rejected play() is swallowed and the controls remain usable.
              muted={false}
              src={output.url}
              onLoadedMetadata={(e) => setVideoDuration(e.target.duration)}
            />
            {showDuration && videoDuration && (
              <div className="video-duration-overlay">
                <Clock size={14} />
                <span>{formatDuration(videoDuration)}</span>
              </div>
            )}
          </div>
          <div className="media-info">
            <div className="media-meta">
              {output.filename || 'Generated Video'}
              {videoDuration && <span className="duration-inline"> • {formatDuration(videoDuration)}</span>}
            </div>
            <div className="media-actions">
              {output.url && (
                <a className="icon-btn" href={output.url} download={output.filename || undefined} title="Download">
                  <Download size={18} />
                </a>
              )}
              {output.backendUrl && (
                <a className="icon-btn" href={output.backendUrl} target="_blank" rel="noreferrer" title="Open in new tab">
                  <ExternalLink size={18} />
                </a>
              )}
            </div>
          </div>
        </div>
      )
    }

    if (output.kind === 'image') {
      return (
        <div className="media-container">
          <img
            className="media-preview"
            src={output.url}
            alt="Generated"
            onError={(e) => {
              console.error('Image load failed:', output.url)
              e.target.style.display = 'none'
              e.target.parentNode.innerHTML += `<div style="padding:20px;color:red">Failed to load image: ${output.url}</div>`
            }}
          />
          <div className="media-info">
            <div className="media-meta">
              {output.filename || 'Generated Image'}
            </div>
            <div className="media-actions">
              {output.url && (
                <a className="icon-btn" href={output.url} download={output.filename || undefined} title="Download">
                  <Download size={18} />
                </a>
              )}
              {output.backendUrl && (
                <a className="icon-btn" href={output.backendUrl} target="_blank" rel="noreferrer" title="Open in new tab">
                  <ExternalLink size={18} />
                </a>
              )}
            </div>
          </div>
        </div>
      )
    }

    if (output.kind === 'lora') {
      return (
        <div className="media-container" style={{ padding: '24px' }}>
          <h3>LoRA Training Complete</h3>
          <div className="media-meta" style={{ marginTop: '16px' }}>
            <p>ID: {output.training_id}</p>
            <p>Path: {output.lora_path}</p>
          </div>
        </div>
      )
    }

    return null
  }, [output])

  return (
    <section className="output-panel" style={{ alignItems: 'center', justifyContent: 'center', padding: '24px' }}>
      <div style={{ position: 'absolute', top: 20, right: 20, zIndex: 10, display: 'flex', gap: '8px' }}>
        <button
          className="icon-btn"
          onClick={() => setHistoryOpen(!historyOpen)}
          title="History"
        >
          <History size={20} />
        </button>
        {onClose && (
          <button
            className="icon-btn"
            onClick={onClose}
            title="Close & show My Media"
          >
            <X size={20} />
          </button>
        )}
      </div>

      {content}

      {historyOpen && (
        <div className="history">
          <div className="history-title" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span>History</span>
            <button className="icon-btn" onClick={() => setHistoryOpen(false)}>
              <X size={18} />
            </button>
          </div>
          <div className="history-list">
            {loading && <div style={{ padding: 20, textAlign: 'center' }} className="muted">Loading...</div>}
            {error && <div className="error">{error}</div>}
            {!loading && !error && videos.length === 0 && (
              <div style={{ padding: 20, textAlign: 'center' }} className="muted">No history yet</div>
            )}
            {videos.map((vid) => (
              <button
                key={vid.filename}
                className="history-item"
                onClick={() => {
                  // Use getMediaUrl to handle both signed URLs and relative paths
                  const videoUrl = getMediaUrl(vid.url || `/outputs/${vid.filename}`, vid.signed_url)
                  onSelectHistoryVideo({
                    kind: 'video',
                    url: videoUrl,
                    backendUrl: videoUrl,
                    filename: vid.filename,
                  })
                  // Optional: close history on select
                  // setHistoryOpen(false)
                }}
              >
                <div className="history-item-title">{vid.filename}</div>
                <div className="history-item-sub">
                  {new Date(vid.mtime * 1000).toLocaleString()}
                </div>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  )
}
