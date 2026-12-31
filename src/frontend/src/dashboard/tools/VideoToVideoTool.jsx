import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useTrackedObjectUrls } from '../../hooks/useObjectUrls'
import {
  Upload, Video as VideoIcon, Image as ImageIcon,
  Loader2, Trash2, Check, Film, Wand2, Music, Plus,
  ImagePlus, Images, RotateCcw, X,
} from 'lucide-react'
import InfoTooltip from '../../components/InfoTooltip'
import { DEBUG } from '../../config'
import { apiFetch } from '../../api'
import useGeneration from '../../hooks/useGeneration'
import { sendClientLog } from '../../logging'
import { useAuth } from '../../contexts/AuthContext'
import { useNSFW } from '../../contexts/NSFWContext'
import { h3FrameGrid, h3FramesForDuration } from '../../utils/h3Frames'
import {
  DEFAULT_H3_CONFIG,
  h3CreditCost,
  h3ModeIsFree,
  h3SceneDurationOptions,
  mergeH3Config,
} from '../../utils/h3Config'
import MyMediaTool from './MyMediaTool'

// ── MiniMax-H3 Reference-to-Video ───────────────────────────────────────────
//
// The user supplies reference images, videos and audio clips within the limits
// returned by /v2/h3/config. Both adapters (local Windows-PC ComfyUI + RunPod
// cloud) send all media as base64 data URLs.
// A reference video's soundtrack counts as an audio reference before standalone
// audio, matching the H3 Reference-to-Video node's label order.

const SEQUENCE_ACTIVE_STATUSES = ['queued', 'running', 'stitching']
const SEQUENCE_SESSION_FIELD = 'oelala_h3_sequence_id'

const isSupportedImage = (file) =>
  /^image\/(png|jpeg|webp)$/i.test(file.type || '') ||
  /\.(png|jpe?g|webp)$/i.test(file.name || '')
const isSupportedVideo = (file) =>
  /^video\//i.test(file.type || '') ||
  /\.(mp4|m4v|mov|webm|mkv|avi)$/i.test(file.name || '')
const isSupportedAudio = (file) =>
  /^audio\//i.test(file.type || '') ||
  /\.(wav|mp3|flac|m4a|aac|ogg|opus)$/i.test(file.name || '')

const creationKindFor = (item) => {
  const type = (item?.type || '').toLowerCase()
  if (type === 'video' || type.startsWith('video/')) return 'videos'
  if (type === 'audio' || type.startsWith('audio/')) return 'audios'
  if (type === 'image' || type.startsWith('image/')) return 'images'
  const source = (item?.filename || item?.url || item?.signed_url || '')
    .split('?')[0]
    .toLowerCase()
  if (/\.(mp4|m4v|mov|webm|mkv|avi)$/.test(source)) return 'videos'
  if (/\.(wav|mp3|flac|m4a|aac|ogg|opus)$/.test(source)) return 'audios'
  if (/\.(png|jpe?g|webp)$/.test(source)) return 'images'
  return 'images'
}

const CREATION_MIME_TYPES = {
  images: new Set(['image/png', 'image/jpeg', 'image/webp']),
  videos: new Set([
    'video/mp4',
    'video/webm',
    'video/quicktime',
    'video/x-matroska',
    'video/x-msvideo',
    'video/x-m4v',
  ]),
  audios: new Set([
    'audio/wav',
    'audio/x-wav',
    'audio/wave',
    'audio/mpeg',
    'audio/flac',
    'audio/x-flac',
    'audio/mp4',
    'audio/x-m4a',
    'audio/aac',
    'audio/ogg',
    'audio/opus',
  ]),
}

const CREATION_EXTENSION_MIME = {
  images: {
    png: 'image/png',
    jpg: 'image/jpeg',
    jpeg: 'image/jpeg',
    webp: 'image/webp',
  },
  videos: {
    mp4: 'video/mp4',
    m4v: 'video/x-m4v',
    mov: 'video/quicktime',
    webm: 'video/webm',
    mkv: 'video/x-matroska',
    avi: 'video/x-msvideo',
  },
  audios: {
    mp3: 'audio/mpeg',
    wav: 'audio/wav',
    flac: 'audio/flac',
    m4a: 'audio/mp4',
    aac: 'audio/aac',
    ogg: 'audio/ogg',
    opus: 'audio/opus',
  },
}

const creationMimeType = (blob, filename, kind) => {
  const allowed = CREATION_MIME_TYPES[kind]
  if (!allowed) return null
  const mime = (blob?.type || '').toLowerCase()
  if (mime && mime !== 'application/octet-stream' && mime !== 'binary/octet-stream') {
    const normalized =
      mime === 'image/jpg' ? 'image/jpeg' : mime === 'audio/mp3' ? 'audio/mpeg' : mime
    return allowed.has(normalized) ? normalized : null
  }
  const ext = (filename.split('.').pop() || '').toLowerCase()
  const mapping = CREATION_EXTENSION_MIME[kind]
  return Object.prototype.hasOwnProperty.call(mapping, ext) ? mapping[ext] : null
}

const referenceKindsFor = (config) => ({
  images: {
    max: config.max_reference_images,
    label: 'reference images',
    formatError: 'Reference images must be PNG, JPEG or WebP',
    isSupported: isSupportedImage,
  },
  videos: {
    max: config.max_reference_videos,
    label: 'reference videos',
    formatError: 'Reference videos must be MP4, WebM, MOV, M4V, MKV or AVI',
    isSupported: isSupportedVideo,
  },
  audios: {
    max: config.max_reference_audios,
    label: 'reference audio clips',
    formatError: 'Reference audio must be WAV, MP3, FLAC, M4A, AAC, OGG or Opus',
    isSupported: isSupportedAudio,
  },
})

const EMPTY_REFERENCES = { images: [], videos: [], audios: [] }

const sceneMediaInputId = (sceneId, kind) => `h3-scene-media-${sceneId}-${kind}`

// Resolve the per-scene reference override for a backend sequence scene. A
// sequence submitted from this editor carries its submitted scene ids plus a
// snapshot of each scene's submitted override: the live editor row wins while
// it exists (media can still be adjusted before regenerating), and the
// snapshot fills in after the row was removed, so a scene submitted with its
// own media never silently falls back to the shared set. A restored sequence
// has no mapping; fall back to the editor row at the same index (its reference
// media has to be re-added first).
const sequenceSceneOverrideForIndex = (
  sceneList,
  sceneIds,
  sceneOverrides,
  sceneIndex
) => {
  if (sceneIds === null) return sceneList[sceneIndex]?.references ?? null
  const sceneId = sceneIds[sceneIndex]
  const editorScene =
    sceneId == null
      ? null
      : sceneList.find((scene) => scene.id === sceneId) ?? null
  if (editorScene) return editorScene.references
  return sceneOverrides?.[sceneIndex] ?? null
}

const SCENE_MEDIA_CHIP_STYLE = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: '4px',
  padding: '2px 6px',
  borderRadius: '999px',
  border: '1px solid var(--border-color)',
  backgroundColor: 'var(--bg-primary)',
  fontSize: '0.7rem',
  color: 'var(--text-secondary)',
}

const SCENE_MEDIA_CHIP_REMOVE_STYLE = {
  display: 'inline-flex',
  alignItems: 'center',
  background: 'transparent',
  border: 'none',
  padding: 0,
  marginLeft: '2px',
  color: '#ff6b6b',
  cursor: 'pointer',
}

const createInitialScenes = () => [
  {
    id: 1,
    prompt: '',
    durationSeconds: DEFAULT_H3_CONFIG.default_scene_seconds,
    loras: null,
    continueFromPreviousFrame: null,
    references: null,
  },
  {
    id: 2,
    prompt: '',
    durationSeconds: DEFAULT_H3_CONFIG.default_scene_seconds,
    loras: null,
    continueFromPreviousFrame: null,
    references: null,
  },
]

const MODEL_MODES = [
  { value: 'local', label: '🪟 Windows PC', desc: 'Reference-to-Video on your own Windows-PC ComfyUI' },
  { value: 'cloud', label: '☁️ RunPod', desc: 'Reference-to-Video via the cloud worker (80GB+ GPU)' },
]

const ADAPTER_BY_MODE = {
  local: 'minimax-h3-local-r2v',
  cloud: 'minimax-h3-cloud-r2v',
}

const COMPUTE_TARGET_BY_MODE = {
  local: 'local',
  cloud: 'cloud',
}

// Sampling: draft = 4-step turbo, full = 20 steps
const QUALITY_MODES = [
  { value: 'draft', label: 'Draft', tag: '4 steps', note: 'Fastest and cheapest — turbo distill' },
  { value: 'full', label: 'Full', tag: '20 steps', note: 'Maximum quality — most expensive' }
]

  // MiniMax-H3 checkpoints for cloud Reference-to-Video (backend
  // MINIMAX_H3_VARIANTS). The R2V builder keeps its default official REF2VA
  // checkpoint for "official" and swaps to the variant checkpoint for
  // community finetunes (Eros Ref/Raw are the REF2VA NSFW finetunes); all are
  // downloaded on demand by the cloud worker.
const H3_VARIANTS = [
  { value: 'eros_int8_turbo', label: '🔥 Eros v1.0 Ref', tag: 'Turbo ref2va', note: 'H3 Eros Max v1.0 Ref2VA Orthfix Turbo int8 (~20 GB) — NSFW finetune trained for reference inputs' },
  { value: 'eros_int8', label: '🔥 Eros v1.0 Raw', tag: 'Non-turbo', note: 'H3 Eros Max v1.0 Raw Ref2VA int8 (~20 GB) — NSFW non-turbo, full steps' },
  { value: 'eros', label: '🔥 Eros v1.0', tag: 'Turbo hybrid', note: 'H3 Eros Max v1.0 Hybrid Turbo int8 HQ (~23 GB) — NSFW finetune with baked turbo' },
  { value: 'dasiwa_turbo', label: '⛩️ DaSiWa Turbo', tag: 'Turbo int8', note: 'DaSiWa Hybrid Turbo v2 — turbo int8 finetune' },
  { value: 'dasiwa', label: '⛩️ DaSiWa', tag: 'Full steps', note: 'DaSiWa Hybrid v2 — non-turbo, full steps' },
  { value: 'official', label: '🎬 Official', tag: 'Comfy-Org', note: 'Original MiniMax-H3 REF2VA weights, 20 steps' },
]

// Megapixels presets within the R2V 0.2–2.0 range. Low MP + upscale via the
// latent upscaler flow is the cheap-iteration pattern for swaps.
const MP_PRESETS = [
  { value: '0.2', label: '0.2 MP', tag: 'Fast preview', note: 'Cheap iteration; combine with latent upscaling' },
  { value: '0.4', label: '0.4 MP', tag: 'Fast', note: 'Template default' },
  { value: '0.98', label: '0.98 MP', tag: 'Native 768p', note: 'Recommended — full quality' },
  { value: '2.0', label: '2.0 MP', tag: '2K', note: 'Maximum, slowest' },
]

const ASPECT_RATIOS = ['16:9', '9:16', '1:1', '4:3', '3:4']

// Same math as ComfyUI's ResolutionSelector node (multiple = 32)
const h3CanvasDims = (mp, aspect) => {
  const [a, b] = aspect.split(':').map(Number)
  const scale = Math.sqrt((parseFloat(mp) * 1024 * 1024) / (a * b))
  const w = Math.round((a * scale) / 32) * 32
  const h = Math.round((b * scale) / 32) * 32
  return `${w}×${h}`
}

const readFileAsDataUrl = (file) =>
  new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = (e) => resolve(e.target.result)
    reader.onerror = reject
    reader.readAsDataURL(file)
  })

// Estimate the encoded data-URL length of a File the same way FileReader does
// (base64 expands raw bytes by 4/3 plus the data: prefix), so the combined
// request budget can be checked before reading any file.
const encodedDataUrlBytes = (file) => {
  const type = file?.type || 'application/octet-stream'
  const prefix = `data:${type};base64,`
  return 4 * Math.ceil((file?.size || 0) / 3) + prefix.length
}

const encodedReferencesBytes = (refs) =>
  refs.reduce((total, ref) => total + encodedDataUrlBytes(ref.file), 0)

const sceneCost = (durationSeconds, config, tiers) => {
  const frames = h3FramesForDuration(Number(durationSeconds), config)
  return h3CreditCost(tiers, frames)
}

// Human-readable remaining time for the sequence ETA line.
const formatRemainingDuration = (seconds) => {
  const value = Number(seconds)
  if (!Number.isFinite(value)) return ''
  const total = Math.max(0, Math.round(value))
  if (total < 60) return `${total}s`
  if (total < 3600) {
    const minutes = Math.floor(total / 60)
    const remainder = total % 60
    return remainder > 0 ? `${minutes}m ${remainder}s` : `${minutes}m`
  }
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  return minutes > 0 ? `${hours}h ${minutes}m` : `${hours}h`
}

// Local HH:MM for the ETA clock, or '' when the timestamp is missing/invalid.
const formatEtaClock = (isoValue) => {
  if (!isoValue) return ''
  const date = new Date(isoValue)
  if (Number.isNaN(date.getTime())) return ''
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

const parseApiError = async (res) => {
  try {
    const body = await res.json()
    if (typeof body?.detail === 'string') return body.detail
    if (body?.detail) return JSON.stringify(body.detail)
  } catch {
    // fall through to the HTTP status
  }
  return `HTTP ${res.status}`
}

const readStoredSequenceId = () => {
  try {
    return typeof window !== 'undefined'
      ? window.sessionStorage.getItem(SEQUENCE_SESSION_FIELD)
      : null
  } catch {
    return null
  }
}

const writeStoredSequenceId = (sequenceId) => {
  try {
    if (typeof window === 'undefined') return
    if (sequenceId) {
      window.sessionStorage.setItem(SEQUENCE_SESSION_FIELD, sequenceId)
    } else {
      window.sessionStorage.removeItem(SEQUENCE_SESSION_FIELD)
    }
  } catch {
    // Storage can be unavailable in private modes; persistence is optional.
  }
}

// Reusable LoRA slot editor shared by the global default stack and each scene
// override. `labelPrefix` names the stack in accessible labels, e.g. "Scene 1"
// yields "Scene 1 LoRA 2 name".
const LoraStackEditor = ({
  configs,
  onChange,
  filteredLoras,
  disabled = false,
  labelPrefix = 'Global',
}) => (
  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
    {configs.map((config, idx) => (
      <div
        key={idx}
        style={{
          padding: '10px',
          backgroundColor: 'var(--bg-secondary)',
          borderRadius: '6px',
          border: '1px solid var(--border-color)',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px' }}>
          <span style={{ fontSize: '0.8rem', fontWeight: 600 }}>LoRA #{idx + 1}</span>
          <button
            type="button"
            disabled={disabled}
            onClick={() => onChange(configs.filter((_, i) => i !== idx))}
            style={{
              background: 'transparent',
              border: 'none',
              color: '#ef4444',
              cursor: disabled ? 'not-allowed' : 'pointer',
              fontSize: '0.75rem',
              opacity: disabled ? 0.6 : 1,
            }}
          >
            ✕ Remove
          </button>
        </div>

        <div style={{ marginBottom: '8px' }}>
          <label style={{ display: 'block', fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '4px' }}>LoRA</label>
          <select
            aria-label={`${labelPrefix} LoRA ${idx + 1} name`}
            value={config.name || ''}
            disabled={disabled}
            onChange={(e) => {
              const nc = [...configs]
              nc[idx] = { ...config, name: e.target.value }
              onChange(nc)
            }}
            style={{
              width: '100%',
              padding: '6px 10px',
              backgroundColor: 'var(--bg-secondary)',
              border: '1px solid var(--border-color)',
              borderRadius: '4px',
              color: 'var(--text-primary)',
              fontSize: '0.8rem',
              cursor: disabled ? 'not-allowed' : 'pointer',
              opacity: disabled ? 0.6 : 1,
            }}
          >
            <option value="">None</option>
            {filteredLoras.by_category &&
              Object.keys(filteredLoras.by_category).sort().map((category) => (
                <optgroup key={category} label={category === 'root' ? 'Root' : category}>
                  {filteredLoras.by_category[category].map((lora) => (
                    <option key={lora.path} value={lora.path}>
                      {lora.name} ({lora.size_mb}MB)
                    </option>
                  ))}
                </optgroup>
              ))}
          </select>
        </div>

        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Strength</label>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{(config.strength ?? 1.0).toFixed(2)}</span>
          </div>
          <input
            type="range"
            min="0"
            max="2"
            step="0.05"
            value={config.strength ?? 1.0}
            disabled={disabled}
            aria-label={`${labelPrefix} LoRA ${idx + 1} strength`}
            onChange={(e) => {
              const nc = [...configs]
              nc[idx] = { ...config, strength: parseFloat(e.target.value) }
              onChange(nc)
            }}
            style={{ width: '100%', cursor: disabled ? 'not-allowed' : 'pointer', opacity: disabled ? 0.6 : 1 }}
          />
        </div>
      </div>
    ))}

    <button
      type="button"
      disabled={disabled}
      onClick={() => onChange([...configs, { name: '', strength: 1.0 }])}
      style={{
        padding: '8px',
        backgroundColor: 'transparent',
        border: '1px dashed var(--border-color)',
        borderRadius: '6px',
        color: 'var(--text-secondary)',
        cursor: disabled ? 'not-allowed' : 'pointer',
        fontSize: '0.85rem',
        opacity: disabled ? 0.6 : 1,
      }}
    >
      + Add LoRA
    </button>
  </div>
)

export default function VideoToVideoTool({
  onOutput: _onOutput,
  onJobSubmitted,
  pendingImport = null,
  onImportConsumed = null,
}) {
  const { user, requestLogin } = useAuth()
  const { nsfwEnabled } = useNSFW()

  // Media references, each entry: { file, previewUrl }. A single state object
  // makes the combined 12-file limit atomic across images, videos and audio.
  const [references, setReferences] = useState(EMPTY_REFERENCES)
  const referencesRef = useRef(EMPTY_REFERENCES)
  const refImages = references.images
  const refVideos = references.videos
  const refAudios = references.audios
  const refInputRef = useRef(null)
  const videoInputRef = useRef(null)
  const audioInputRef = useRef(null)

  // Single-clip vs multi-scene sequence mode. Scenes inherit the references
  // and settings above unless they override LoRAs or reference media.
  const [generationMode, setGenerationMode] = useState('single')
  const [scenes, setScenes] = useState(createInitialScenes)
  const scenesRef = useRef(scenes)
  const commitScenes = useCallback((next) => {
    scenesRef.current = next
    setScenes(next)
  }, [])
  const nextSceneIdRef = useRef(3)
  const nextSceneRefIdRef = useRef(1)
  const [sequenceJob, setSequenceJob] = useState(null)
  // Editor scene ids submitted for the sequence currently shown, in backend
  // scene order. Null when the sequence was restored after a refresh (or
  // adopted from an already running sequence): the editor list then does not
  // describe the sequence's scenes and per-scene media is not restored.
  const [sequenceSceneIds, setSequenceSceneIds] = useState(null)
  // Submitted per-scene overrides aligned with the backend scene order, used
  // when the matching editor row was removed after the sequence completed.
  // Null for restored sequences (their reference media is not restored).
  const [sequenceSceneOverrides, setSequenceSceneOverrides] = useState(null)
  const [continueFromPreviousFrame, setContinueFromPreviousFrame] = useState(false)
  // Which scene cards currently show their expanded per-scene LoRA editor,
  // keyed by scene id so removing a scene does not shift another's state.
  const [expandedSceneLoras, setExpandedSceneLoras] = useState({})
  // Per-scene prompt regeneration in the sequence result card. Only one
  // scene's inline editor is open at a time, keyed by backend scene index.
  const [editingSceneIndex, setEditingSceneIndex] = useState(null)
  const [scenePromptDraft, setScenePromptDraft] = useState('')
  const [sceneRegenerateError, setSceneRegenerateError] = useState('')
  const [regeneratingScene, setRegeneratingScene] = useState(false)

  // Generation settings
  const [prompt, setPrompt] = useState('')
  const [modelMode, setModelMode] = useState('cloud')
  const [frames, setFrames] = useState(DEFAULT_H3_CONFIG.min_frames)
  const [h3Config, setH3Config] = useState(DEFAULT_H3_CONFIG)
  const [qualityMode, setQualityMode] = useState('draft')
  const [h3Variant, setH3Variant] = useState('eros_int8_turbo')
  const [megapixels, setMegapixels] = useState('0.4')
  const [aspectRatio, setAspectRatio] = useState('16:9')
  const [seed, setSeed] = useState(-1)

  // LoRA stack — MiniMax-H3 category only (single-stage LoRAs)
  const [availableLoras, setAvailableLoras] = useState({})
  const [loraConfigs, setLoraConfigs] = useState([]) // [{ name, strength }]
  const [showLoraPanel, setShowLoraPanel] = useState(false)

  // Media picker (My Creations / gallery)
  const [mediaPickerKind, setMediaPickerKind] = useState(null)
  // Scene id whose media is being picked for a per-scene override, or null for
  // the shared reference cards.
  const [mediaPickerSceneId, setMediaPickerSceneId] = useState(null)

  // Submit state
  const [error, setError] = useState('')
  const [sequencePollError, setSequencePollError] = useState('')
  const [queued, setQueued] = useState(null)
  const { generate, loading } = useGeneration()

  // Reading a source video to a data URL is asynchronous and can take a while
  // for a large file. While that runs `loading` is still false, so the button
  // stayed live and a double click submitted the same input twice — the second
  // request could even start after the first one finished. The lock covers the
  // whole submit, not just the network call.
  const [submitting, setSubmitting] = useState(false)
  const submittingRef = useRef(false)
  const busy = loading || submitting
  const totalReferences = refImages.length + refVideos.length + refAudios.length
  const hasVisualReference = refImages.length + refVideos.length > 0
  const referenceKinds = useMemo(() => referenceKindsFor(h3Config), [h3Config])
  const sceneSeconds = useMemo(() => h3SceneDurationOptions(h3Config), [h3Config])
  const pickerSceneIndex = scenes.findIndex((scene) => scene.id === mediaPickerSceneId)
  const pickerSceneNumber = pickerSceneIndex >= 0 ? pickerSceneIndex + 1 : null
  const modeTiers = useMemo(
    () => h3Config.credit_tiers?.[modelMode] || [],
    [h3Config, modelMode]
  )
  const modeIsFree = h3ModeIsFree(modeTiers)
  const frameBounds = useMemo(() => h3FrameGrid(h3Config), [h3Config])
  const referenceLimitExceeded =
    refImages.length > h3Config.max_reference_images ||
    refVideos.length > h3Config.max_reference_videos ||
    refAudios.length > h3Config.max_reference_audios ||
    totalReferences > h3Config.max_reference_total
  const referenceLimitMessage =
    `Too many reference files — use at most ${h3Config.max_reference_images} images, ` +
    `${h3Config.max_reference_videos} videos, ${h3Config.max_reference_audios} audio clips and ` +
    `${h3Config.max_reference_total} files in total`
  const sequenceActive =
    !!sequenceJob && SEQUENCE_ACTIVE_STATUSES.includes(sequenceJob.status)
  // Regenerating one scene submits a request too; block a parallel sequence
  // submit until that request settles and the result polling takes over.
  const canSubmit =
    hasVisualReference &&
    !referenceLimitExceeded &&
    !busy &&
    !sequenceActive &&
    !regeneratingScene
  const sequenceHasVisualReferences = scenes.every((scene) => {
    const refs = scene.references ?? {
      images: refImages,
      videos: refVideos,
      audios: refAudios,
    }
    return refs.images.length + refs.videos.length > 0
  })
  const canSubmitSequence =
    (hasVisualReference || sequenceHasVisualReferences) &&
    !referenceLimitExceeded &&
    !busy &&
    !sequenceActive &&
    !regeneratingScene
  const estimatedSequenceCredits = useMemo(
    () =>
      scenes.reduce(
        (total, scene) => total + sceneCost(scene.durationSeconds, h3Config, modeTiers),
        0
      ),
    [scenes, h3Config, modeTiers]
  )

  // Fetch available LoRAs on mount
  useEffect(() => {
    const fetchLoras = async () => {
      try {
        const res = await apiFetch('/loras')
        if (res.ok) {
          const data = await res.json()
          setAvailableLoras(data)
          if (DEBUG) console.debug('🐛 loaded LoRAs:', data.count)
        }
      } catch (e) {
        console.error('Failed to fetch LoRAs:', e)
      }
    }
    fetchLoras()
  }, [])

  // Runtime limits and credit pricing come from the backend. Defaults keep the
  // first render usable; the response overrides every policy value.
  useEffect(() => {
    let cancelled = false
    const fetchH3Config = async () => {
      try {
        const res = await apiFetch('/v2/h3/config')
        if (!res.ok) return
        const data = await res.json()
        if (cancelled) return
        const next = mergeH3Config(data)
        setH3Config(next)
        commitScenes(
          scenesRef.current.map((scene) =>
            scene.durationSeconds === DEFAULT_H3_CONFIG.default_scene_seconds
              ? { ...scene, durationSeconds: next.default_scene_seconds }
              : scene
          )
        )
        setFrames((prev) =>
          prev === DEFAULT_H3_CONFIG.min_frames ? h3FrameGrid(next).min : prev
        )
      } catch {
        // Fall back to the defaults when configuration cannot be fetched.
      }
    }
    fetchH3Config()
    return () => {
      cancelled = true
    }
  }, [commitScenes])

  // Restore a sequence after a page refresh. The backend remains the source of
  // truth; sessionStorage only keeps the id of the user's current sequence.
  useEffect(() => {
    const storedId = readStoredSequenceId()
    if (!storedId) return undefined
    let cancelled = false
    const restore = async () => {
      try {
        const res = await apiFetch(`/v2/h3/sequence/${storedId}`)
        if (res.ok) {
          const data = await res.json()
          if (!cancelled) {
            setSequenceSceneIds(null)
            setSequenceSceneOverrides(null)
            setSequenceJob(data)
            setGenerationMode('sequence')
          }
        } else if (res.status === 404) {
          writeStoredSequenceId(null)
        }
      } catch {
        // Leave the tool usable when restore fails; a new submit can retry.
      }
    }
    restore()
    return () => {
      cancelled = true
    }
  }, [])

  // Mirror the continuation setting of a restored or freshly submitted
  // sequence so the checkbox shows the option that sequence actually used.
  // Keyed on the sequence id/echoed flag, so a user toggle after completion is
  // never overwritten by a poll response.
  useEffect(() => {
    if (typeof sequenceJob?.continue_from_previous_frame === 'boolean') {
      setContinueFromPreviousFrame(sequenceJob.continue_from_previous_frame)
    }
  }, [sequenceJob?.sequence_id, sequenceJob?.continue_from_previous_frame])

  // Switching to a different sequence (or starting a new one) invalidates any
  // open scene editor or regenerate error from the previous sequence.
  useEffect(() => {
    setEditingSceneIndex(null)
    setScenePromptDraft('')
    setSceneRegenerateError('')
    setRegeneratingScene(false)
  }, [sequenceJob?.sequence_id])

  // Poll the backend sequence while it runs/stitches. The full sequence state is
  // owned by the backend and restored from sessionStorage after a refresh.
  useEffect(() => {
    if (!sequenceJob?.sequence_id) return undefined
    if (!SEQUENCE_ACTIVE_STATUSES.includes(sequenceJob.status)) return undefined
    let cancelled = false
      const poll = async () => {
        try {
          const res = await apiFetch(`/v2/h3/sequence/${sequenceJob.sequence_id}`)
          if (!res.ok) {
            const message = await parseApiError(res)
            if (res.status === 404) {
              // The backend lost this sequence (restart or pruning): stop
              // polling and release the form instead of locking the tool.
              if (!cancelled) {
                writeStoredSequenceId(null)
                setSequenceSceneIds(null)
                setSequenceSceneOverrides(null)
                setSequenceJob(null)
                setSequencePollError(`Sequence status failed: ${message}`)
              }
              return
            }
            throw new Error(message)
          }
          const data = await res.json()
          if (!cancelled) {
            setSequencePollError('')
            setSequenceJob(data)
          }
        } catch (err) {
          if (!cancelled) {
            setSequencePollError(
              `Sequence status failed: ${err?.message || 'unknown error'}`
            )
          }
        }
    }
    poll()
    const pollMs = Math.max(
      100,
      Number(h3Config.sequence_status_poll_seconds) * 1000 || 3000
    )
    const timer = setInterval(poll, pollMs)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [sequenceJob?.sequence_id, sequenceJob?.status, h3Config.sequence_status_poll_seconds])

  // R2V only sees MiniMax-H3 LoRAs (single-stage, same category rule as the
  // isH3 branch in ImageToVideoTool's filteredLoras)
  const filteredLoras = useMemo(() => {
    const filterList = (list) => {
      let items = list || []
      if (!nsfwEnabled) items = items.filter((l) => !l.nsfw)
      return items
    }
    const byCategory = {}
    if (availableLoras.by_category) {
      Object.keys(availableLoras.by_category).forEach((cat) => {
        if (cat !== 'minimax-h3') return
        const filtered = filterList(availableLoras.by_category[cat])
        if (filtered.length > 0) {
          byCategory[cat] = filtered
        }
      })
    }
    return { by_category: byCategory }
  }, [availableLoras, nsfwEnabled])

  // Object URLs hold each file in memory until revoked. The lifecycle rules
  // live in hooks/useObjectUrls.js, where they are covered by tests.
  const previewUrls = useMemo(
    () => [...refImages, ...refVideos, ...refAudios].map((ref) => ref.previewUrl),
    [refImages, refVideos, refAudios]
  )
  useTrackedObjectUrls(previewUrls)

  const commitReferences = useCallback((next) => {
    referencesRef.current = next
    setReferences(next)
  }, [])

  // ── Reference media add/remove ─────────────────────────────────────────
  const addReferences = useCallback((kind, fileList) => {
    const files = Array.from(fileList || [])
    if (!files.length) return
    const config = referenceKinds[kind]
    const validFiles = files.filter(config.isSupported)
    if (!validFiles.length) {
      setError(config.formatError)
      return
    }
    const prev = referencesRef.current
    if (kind === 'audios' && prev.images.length + prev.videos.length === 0) {
      setError('Reference audio requires at least one reference image or video')
      return
    }
    const total = prev.images.length + prev.videos.length + prev.audios.length
    const roomByType = config.max - prev[kind].length
    const roomByTotal = h3Config.max_reference_total - total
    const room = Math.max(0, Math.min(roomByType, roomByTotal))
    if (room <= 0) {
      setError(
        roomByType <= 0
          ? `Maximum ${config.max} ${config.label}`
          : `Maximum ${h3Config.max_reference_total} reference files in total`
      )
      return
    }
    const incoming = validFiles.slice(0, room)
    const existingBytes = [...prev.images, ...prev.videos, ...prev.audios].reduce(
      (sum, ref) => sum + (ref.file?.size || 0),
      0
    )
    const incomingBytes = incoming.reduce((sum, file) => sum + (file.size || 0), 0)
    if (existingBytes + incomingBytes > h3Config.max_reference_raw_bytes) {
      setError(
        `Reference media is too large (limit ${h3Config.max_reference_raw_bytes / (1024 * 1024)} MB total)`
      )
      return
    }
    const accepted = incoming.map((file) => ({
      file,
      previewUrl: URL.createObjectURL(file),
    }))
    commitReferences({ ...prev, [kind]: [...prev[kind], ...accepted] })
    setQueued(null)
    const skipped = files.length - accepted.length
    if (skipped > 0) {
      const reason =
        validFiles.length > accepted.length
          ? roomByTotal < validFiles.length
            ? `maximum ${h3Config.max_reference_total} files total`
            : `maximum ${config.max} ${config.label}`
          : 'unsupported format'
      setError(`${skipped} file${skipped === 1 ? '' : 's'} ignored (${reason})`)
    } else {
      setError('')
    }
  }, [
    commitReferences,
    referenceKinds,
    h3Config.max_reference_total,
    h3Config.max_reference_raw_bytes,
  ])

  const removeReference = useCallback((kind, idx) => {
    const prev = referencesRef.current
    const remaining = prev[kind].filter((_, i) => i !== idx)
    let next = { ...prev, [kind]: remaining }
    let message = ''
    if (
      kind !== 'audios' &&
      next.images.length === 0 &&
      next.videos.length === 0 &&
      next.audios.length > 0
    ) {
      next = { ...next, audios: [] }
      message = 'Reference audio removed: audio requires an image or video reference'
    }
    commitReferences(next)
    setQueued(null)
    setError(message)
  }, [commitReferences])

  // ── Pick reference media from My Creations / the gallery ───────────────
  //
  // The R2V adapters take references as raw base64 data URLs, so picked items
  // become the same Files the upload path produces: fetch each once and hand
  // them to addReferences. Everything downstream stays unchanged. Fetching
  // creations takes time, so picking A and then B can finish in the wrong
  // order. Every pick claims a ticket; only the newest one may write to state,
  // and nothing writes after the tool unmounts.
  const pickTicketRef = useRef(0)
  const mountedRef = useRef(true)
  // Strict Mode (main.jsx) runs setup → cleanup → setup in development, so the
  // flag has to be restored on setup: a cleanup-only version left it false and
  // every later pick was dropped as if the tool had been unmounted.
  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  const handleMediaSelectItems = useCallback(async (items, kind) => {
    const picked = Array.from(items || []).filter(Boolean)
    if (picked.length === 0) return
    setMediaPickerKind(null)
    setMediaPickerSceneId(null)
    const current = referencesRef.current
    if (kind === 'audios' && current.images.length + current.videos.length === 0) {
      setError('Reference audio requires at least one reference image or video')
      return
    }
    const typeLimit = referenceKinds[kind]
    const referenceState = () => {
      const live = referencesRef.current
      const total = live.images.length + live.videos.length + live.audios.length
      const roomByType = typeLimit.max - live[kind].length
      const roomByTotal = h3Config.max_reference_total - total
      return {
        live,
        roomByType,
        roomByTotal,
        room: Math.max(0, Math.min(roomByType, roomByTotal)),
      }
    }
    const initial = referenceState()
    if (initial.room <= 0) {
      setError(
        initial.roomByType <= 0
          ? `Maximum ${typeLimit.max} ${typeLimit.label}`
          : `Maximum ${h3Config.max_reference_total} reference files in total`
      )
      return
    }
    const ticket = pickTicketRef.current + 1
    pickTicketRef.current = ticket
    const fallbackName =
      kind === 'images' ? 'source.png' : kind === 'audios' ? 'source.mp3' : 'source.mp4'
    const files = []
    let failed = 0
    let unsupported = 0
    let oversized = 0
    let acceptedFileBytes = 0
    let skipped = 0
    let skipReason = ''
    for (let index = 0; index < picked.length; index++) {
      if (ticket !== pickTicketRef.current || !mountedRef.current) return
      const state = referenceState()
      if (files.length >= state.room) {
        skipped = picked.length - index
        skipReason =
          state.roomByTotal < state.roomByType
            ? `maximum ${h3Config.max_reference_total} files total`
            : `maximum ${typeLimit.max} ${typeLimit.label}`
        break
      }
      const existingBytes = [
        ...state.live.images,
        ...state.live.videos,
        ...state.live.audios,
      ].reduce((sum, ref) => sum + (ref.file?.size || 0), 0)
      const acceptedBytes = existingBytes + acceptedFileBytes
      const item = picked[index]
      if (
        typeof item.size === 'number' &&
        item.size > 0 &&
        acceptedBytes + item.size > h3Config.max_reference_raw_bytes
      ) {
        oversized += 1
        continue
      }
      const rawUrl = item.signed_url || item.url || ''
      if (!rawUrl) {
        failed += 1
        continue
      }
      const fetchUrl = /^https?:/i.test(rawUrl) ? rawUrl : `/${rawUrl.replace(/^\//, '')}`
      try {
        const res = await apiFetch(fetchUrl)
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        const blob = await res.blob()
        if (ticket !== pickTicketRef.current || !mountedRef.current) return
        const latest = referenceState()
        if (files.length >= latest.room) {
          skipped = picked.length - index
          skipReason =
            latest.roomByTotal < latest.roomByType
              ? `maximum ${h3Config.max_reference_total} files total`
              : `maximum ${typeLimit.max} ${typeLimit.label}`
          break
        }
        const latestExistingBytes = [
          ...latest.live.images,
          ...latest.live.videos,
          ...latest.live.audios,
        ].reduce((sum, ref) => sum + (ref.file?.size || 0), 0)
        const sourceFilename =
          item.filename || rawUrl.split('/').pop()?.split('?')[0] || ''
        const type = creationMimeType(blob, sourceFilename, kind)
        if (!type) {
          unsupported += 1
          continue
        }
        if (
          latestExistingBytes + acceptedFileBytes + (blob.size || 0) >
          h3Config.max_reference_raw_bytes
        ) {
          oversized += 1
          continue
        }
        acceptedFileBytes += blob.size || 0
        const filename = sourceFilename || fallbackName
        files.push(new File([blob], filename, { type }))
      } catch (err) {
        failed += 1
        console.warn('⚠️ R2V: could not load the picked creation', err)
      }
    }
    if (ticket !== pickTicketRef.current || !mountedRef.current) return
    if (files.length > 0) addReferences(kind, files)
    const warnings = []
    if (skipped > 0) {
      warnings.push(
        `${skipped} file${skipped === 1 ? '' : 's'} ignored (${skipReason})`
      )
    }
    if (failed > 0) {
      warnings.push(
        `${failed} creation${failed === 1 ? '' : 's'} could not be loaded`
      )
    }
    if (unsupported > 0) {
      warnings.push(
        `${unsupported} creation${unsupported === 1 ? '' : 's'} ignored (unsupported format)`
      )
    }
    if (oversized > 0) {
      warnings.push(
        `${oversized} creation${oversized === 1 ? '' : 's'} ignored (reference media is too large)`
      )
    }
    if (warnings.length > 0) {
      const message = warnings.join('; ')
      if (files.length > 0) {
        setError((prev) => prev || message)
      } else {
        setError(message)
      }
    }
  }, [
    addReferences,
    h3Config.max_reference_raw_bytes,
    h3Config.max_reference_total,
    referenceKinds,
  ])

  const handleMediaSelect = useCallback(
    (item) => {
      if (!item) return
      return handleMediaSelectItems([item], creationKindFor(item))
    },
    [handleMediaSelectItems]
  )

  // Dashboard hand-off: MyMedia / Gallery "Use in tool" sends { item, workflow }.
  const pendingImportRef = useRef(null)
  useEffect(() => {
    if (!pendingImport) {
      pendingImportRef.current = null
      return
    }
    if (pendingImportRef.current === pendingImport) return
    pendingImportRef.current = pendingImport
    const item = pendingImport.item || pendingImport
    if (item) handleMediaSelect(item)
    if (onImportConsumed) onImportConsumed()
  }, [pendingImport, handleMediaSelect, onImportConsumed])

  // ── Submit ─────────────────────────────────────────────────────────────
  const updateScene = (idx, changes) => {
    commitScenes(
      scenesRef.current.map((scene, i) =>
        i === idx ? { ...scene, ...changes } : scene
      )
    )
  }

  const addScene = () => {
    const prev = scenesRef.current
    if (prev.length >= h3Config.max_scenes) return
    commitScenes([
      ...prev,
      {
        id: nextSceneIdRef.current++,
        prompt: '',
        durationSeconds: h3Config.default_scene_seconds,
        loras: null,
        continueFromPreviousFrame: null,
        references: null,
      },
    ])
  }

  const removeScene = (idx) => {
    const prev = scenesRef.current
    if (prev.length <= h3Config.min_scenes) return
    commitScenes(prev.filter((_, i) => i !== idx))
  }

  // ── Per-scene reference media overrides ─────────────────────────────────
  const overrideSceneMedia = (idx) => {
    const shared = referencesRef.current
    updateScene(idx, {
      references: {
        images: shared.images.map((ref) => ({
          file: ref.file,
          id: nextSceneRefIdRef.current++,
        })),
        videos: shared.videos.map((ref) => ({
          file: ref.file,
          id: nextSceneRefIdRef.current++,
        })),
        audios: shared.audios.map((ref) => ({
          file: ref.file,
          id: nextSceneRefIdRef.current++,
        })),
      },
    })
    setError('')
    setQueued(null)
  }

  const resetSceneMedia = (idx) => {
    updateScene(idx, { references: null })
    setError('')
    setQueued(null)
  }

  // Add files to a scene override and return the message to show ('' when
  // everything was accepted, null when nothing was attempted). Callers that
  // add several kinds in one batch accumulate messages before setting the
  // error once, so a succeeding kind cannot clobber a rejected one.
  const applySceneReferences = (idx, kind, fileList) => {
    const files = Array.from(fileList || [])
    if (!files.length) return null
    const scene = scenesRef.current[idx]
    if (!scene?.references) return null
    const config = referenceKinds[kind]
    const validFiles = files.filter(config.isSupported)
    if (!validFiles.length) {
      return `Scene ${idx + 1}: ${config.formatError}`
    }
    const prev = scene.references
    if (kind === 'audios' && prev.images.length + prev.videos.length === 0) {
      return `Scene ${idx + 1}: reference audio requires at least one reference image or video`
    }
    const total = prev.images.length + prev.videos.length + prev.audios.length
    const roomByType = config.max - prev[kind].length
    const roomByTotal = h3Config.max_reference_total - total
    const room = Math.max(0, Math.min(roomByType, roomByTotal))
    if (room <= 0) {
      return roomByType <= 0
        ? `Scene ${idx + 1}: maximum ${config.max} ${config.label}`
        : `Scene ${idx + 1}: maximum ${h3Config.max_reference_total} reference files in total`
    }
    const incoming = validFiles.slice(0, room)
    const existingBytes = [...prev.images, ...prev.videos, ...prev.audios].reduce(
      (sum, ref) => sum + (ref.file?.size || 0),
      0
    )
    const incomingBytes = incoming.reduce((sum, file) => sum + (file.size || 0), 0)
    if (existingBytes + incomingBytes > h3Config.max_reference_raw_bytes) {
      return `Scene ${idx + 1}: reference media is too large (limit ${h3Config.max_reference_raw_bytes / (1024 * 1024)} MB total)`
    }
    const accepted = incoming.map((file) => ({
      file,
      id: nextSceneRefIdRef.current++,
    }))
    const next = { ...prev, [kind]: [...prev[kind], ...accepted] }
    commitScenes(
      scenesRef.current.map((sceneItem, i) =>
        i === idx ? { ...sceneItem, references: next } : sceneItem
      )
    )
    setQueued(null)
    const skipped = files.length - accepted.length
    if (skipped === 0) return ''
    const reason =
      validFiles.length > accepted.length
        ? roomByTotal < validFiles.length
          ? `maximum ${h3Config.max_reference_total} files total`
          : `maximum ${config.max} ${config.label}`
        : 'unsupported format'
    return `Scene ${idx + 1}: ${skipped} file${skipped === 1 ? '' : 's'} ignored (${reason})`
  }

  const addSceneReferences = (idx, kind, fileList) => {
    const message = applySceneReferences(idx, kind, fileList)
    if (message !== null) setError(message)
    return message
  }

  const removeSceneReference = (idx, kind, refIdx) => {
    const scene = scenesRef.current[idx]
    if (!scene?.references) return
    const prev = scene.references
    const remaining = prev[kind].filter((_, i) => i !== refIdx)
    let next = { ...prev, [kind]: remaining }
    let message = ''
    if (
      kind !== 'audios' &&
      next.images.length === 0 &&
      next.videos.length === 0 &&
      next.audios.length > 0
    ) {
      next = { ...next, audios: [] }
      message = 'Reference audio removed: audio requires an image or video reference'
    }
    commitScenes(
      scenesRef.current.map((sceneItem, i) =>
        i === idx ? { ...sceneItem, references: next } : sceneItem
      )
    )
    setQueued(null)
    setError(message)
  }

  // Convert My Creations picks into Files and add them to a scene override.
  // `sceneId` is the editor scene id captured when the picker opened. The
  // modal closes immediately, so the index is re-resolved after the download
  // awaits: removing or resetting the target scene meanwhile must not attach
  // the picked media to whichever scene shifted into that index.
  const handleSceneMediaSelectItems = async (sceneId, items, kind = null) => {
    setMediaPickerKind(null)
    setMediaPickerSceneId(null)
    const picked = Array.from(items || []).filter(Boolean)
    if (picked.length === 0) return
    const filesByKind = { images: [], videos: [], audios: [] }
    let failed = 0
    let unsupported = 0
    for (const item of picked) {
      const itemKind = kind || creationKindFor(item)
      const rawUrl = item.signed_url || item.url || ''
      if (!rawUrl) {
        failed += 1
        continue
      }
      const fetchUrl = /^https?:/i.test(rawUrl)
        ? rawUrl
        : `/${rawUrl.replace(/^\//, '')}`
      try {
        const res = await apiFetch(fetchUrl)
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        const blob = await res.blob()
        const sourceFilename =
          item.filename || rawUrl.split('/').pop()?.split('?')[0] || ''
        const type = creationMimeType(blob, sourceFilename, itemKind)
        if (!type) {
          unsupported += 1
          continue
        }
        const fallbackName =
          itemKind === 'images'
            ? 'source.png'
            : itemKind === 'audios'
              ? 'source.mp3'
              : 'source.mp4'
        filesByKind[itemKind].push(
          new File([blob], sourceFilename || fallbackName, { type })
        )
      } catch (err) {
        failed += 1
        console.warn('⚠️ H3 scene media: could not load the picked creation', err)
      }
    }
    const sceneIdx = scenesRef.current.findIndex((scene) => scene.id === sceneId)
    if (sceneIdx < 0) {
      setError(
        'The target scene was removed before its picked media finished loading; nothing was added'
      )
      return
    }
    if (!scenesRef.current[sceneIdx]?.references) {
      setError(
        `Scene ${sceneIdx + 1} is using shared references again; the picked media was not added — choose Override for this scene and pick again`
      )
      return
    }
    const messages = []
    for (const [itemKind, files] of Object.entries(filesByKind)) {
      if (files.length === 0) continue
      const message = applySceneReferences(sceneIdx, itemKind, files)
      if (message) messages.push(message)
    }
    if (failed > 0) {
      messages.push(
        `${failed} creation${failed === 1 ? '' : 's'} could not be loaded`
      )
    }
    if (unsupported > 0) {
      messages.push(
        `${unsupported} creation${unsupported === 1 ? '' : 's'} ignored (unsupported format)`
      )
    }
    setError(messages.join('; '))
  }

  const effectiveSceneReferences = useCallback(
    (sceneIndex) =>
      sequenceSceneOverrideForIndex(
        scenesRef.current,
        sequenceSceneIds,
        sequenceSceneOverrides,
        sceneIndex
      ) || referencesRef.current,
    [sequenceSceneIds, sequenceSceneOverrides]
  )

  const readReferencesPayload = async (refs) => {
    const inputImages = []
    for (const ref of refs.images) {
      inputImages.push(await readFileAsDataUrl(ref.file))
    }
    const inputVideos = []
    for (const ref of refs.videos) {
      inputVideos.push(await readFileAsDataUrl(ref.file))
    }
    const inputAudios = []
    for (const ref of refs.audios) {
      inputAudios.push(await readFileAsDataUrl(ref.file))
    }
    return { inputImages, inputVideos, inputAudios }
  }

  const readReferencePayload = () =>
    readReferencesPayload({
      images: refImages,
      videos: refVideos,
      audios: refAudios,
    })

  const closeMediaPicker = () => {
    setMediaPickerKind(null)
    setMediaPickerSceneId(null)
  }

  const closeSceneEditor = () => {
    setEditingSceneIndex(null)
    setScenePromptDraft('')
  }

  const openSceneEditor = (scene) => {
    if (sequenceActive || regeneratingScene) return
    setSceneRegenerateError('')
    setEditingSceneIndex(scene.index)
    setScenePromptDraft(scene.prompt || '')
  }

  const handleRegenerateScene = async (scene) => {
    if (!sequenceJob?.sequence_id || sequenceActive || regeneratingScene) return
    const trimmed = scenePromptDraft.trim()
    if (!trimmed) return
    const effectiveRefs = effectiveSceneReferences(scene.index)
    if (effectiveRefs.images.length + effectiveRefs.videos.length === 0) {
      setSceneRegenerateError(
        'Add a reference image or video to regenerate this scene'
      )
      return
    }
    setRegeneratingScene(true)
    setSceneRegenerateError('')
    try {
      const { inputImages, inputVideos, inputAudios } =
        await readReferencesPayload(effectiveRefs)
      const res = await apiFetch(
        `/v2/h3/sequence/${sequenceJob.sequence_id}/scenes/${scene.index}/regenerate`,
        {
          method: 'POST',
          body: JSON.stringify({
            prompt: trimmed,
            input_images: inputImages,
            input_videos: inputVideos,
            input_audios: inputAudios,
          }),
        }
      )
      if (!res.ok) {
        throw new Error(await parseApiError(res))
      }
      const data = await res.json()
      // The polled sequence status drives the result card; a running status
      // makes the polling effect fetch the regenerated scene and stitched file.
      setSequenceJob((prev) =>
        prev
          ? {
              ...prev,
              status: data.status || 'running',
              // The stitched video is being rebuilt; do not show the stale one.
              result: null,
              error: null,
              scenes: Array.isArray(prev.scenes)
                ? prev.scenes.map((s) =>
                    s.index === scene.index ? { ...s, prompt: trimmed, status: 'queued' } : s
                  )
                : prev.scenes,
            }
          : prev
      )
      closeSceneEditor()
    } catch (e) {
      setSceneRegenerateError(
        `Regenerate scene failed: ${e?.message || 'unknown error'}`
      )
    } finally {
      setRegeneratingScene(false)
    }
  }

  const handleSubmit = async () => {
    if (busy || submittingRef.current || sequenceActive) return
    if (!user) {
      requestLogin('Log in to generate videos')
      return
    }

    if (!hasVisualReference) {
      setError('Add at least one reference image or video')
      return
    }
    if (referenceLimitExceeded) {
      setError(referenceLimitMessage)
      return
    }

    // Claim the lock only after the validations: an early return above must not
    // leave it set, or the button stays dead for the rest of the session.
    submittingRef.current = true
    setError('')
    setQueued(null)
    setSubmitting(true)

    try {
      const { inputImages, inputVideos, inputAudios } = await readReferencePayload()

      const reqPayload = {
        operation: 'generate',
        target_type: 'video',
        adapter_hint: ADAPTER_BY_MODE[modelMode] || ADAPTER_BY_MODE.cloud,
        input_videos: inputVideos,
        input_images: inputImages,
        input_audios: inputAudios,
        prompt: prompt.trim() || h3Config.default_prompt,
        frames: Number(frames) || frameBounds.min,
        fps: h3Config.fps,
        aspect_ratio: aspectRatio,
          megapixels: parseFloat(megapixels),
          seed: seed === -1 ? Math.floor(Math.random() * 1000000) : seed,
          steps: qualityMode === 'full' ? 20 : 4,
          quality_mode: qualityMode,
          compute_target: COMPUTE_TARGET_BY_MODE[modelMode] || 'cloud',
        }

        if (modelMode === 'cloud') {
          reqPayload.model_variant = h3Variant
        }

        if (loraConfigs.length > 0) {
          reqPayload.loras = loraConfigs
        }

      if (DEBUG) console.debug('🐛 submit H3 reference-to-video:', {
        adapter: reqPayload.adapter_hint,
        modelMode,
        images: inputImages.length,
        videos: inputVideos.length,
        audios: inputAudios.length,
        prompt: reqPayload.prompt.slice(0, 120),
      })

      const result = await generate(reqPayload)

      if (result) {
        if (DEBUG) {
          const isCloud = result.compute_target === 'cloud'
          console.debug(`🐛 Job queued (${isCloud ? 'cloud' : 'local'}):`, result.prompt_id || result.runpod_job_id)
        }
        setQueued({ jobId: result.prompt_id || result.runpod_job_id, compute: result.compute_target })
        if (onJobSubmitted) {
          onJobSubmitted(result)
        }
      }
    } catch (e) {
      const message = e?.message || 'Failed to generate video'
      setError(message)
      await sendClientLog({
        level: 'error',
        message: 'Reference-to-video (H3) failed',
        timestamp: new Date().toISOString(),
        meta: { message, modelMode },
      })
    } finally {
      submittingRef.current = false
      setSubmitting(false)
    }
  }

  const handleSequenceSubmit = async () => {
    if (busy || submittingRef.current || sequenceActive) return
    if (!user) {
      requestLogin('Log in to generate videos')
      return
    }
    if (referenceLimitExceeded) {
      setError(referenceLimitMessage)
      return
    }
    if (scenes.length < h3Config.min_scenes) {
      setError(`A sequence needs at least ${h3Config.min_scenes} scenes`)
      return
    }
    if (scenes.length > h3Config.max_scenes) {
      setError(`A sequence can contain at most ${h3Config.max_scenes} scenes`)
      return
    }
    const emptyScene = scenes.findIndex((scene) => !scene.prompt.trim())
    if (emptyScene >= 0) {
      setError(`Give scene ${emptyScene + 1} a prompt`)
      return
    }
    for (let idx = 0; idx < scenes.length; idx += 1) {
      const refs = scenes[idx].references ?? {
        images: refImages,
        videos: refVideos,
        audios: refAudios,
      }
      if (refs.images.length + refs.videos.length === 0) {
        setError(`Scene ${idx + 1} needs at least one reference image or video`)
        return
      }
      if (
        refs.images.length > h3Config.max_reference_images ||
        refs.videos.length > h3Config.max_reference_videos ||
        refs.audios.length > h3Config.max_reference_audios ||
        refs.images.length + refs.videos.length + refs.audios.length >
          h3Config.max_reference_total
      ) {
        setError(`Scene ${idx + 1}: ${referenceLimitMessage}`)
        return
      }
    }

      const submittedSceneIds = scenes.map((scene) => scene.id)
      const submittedSceneOverrides = scenes.map((scene) => scene.references ?? null)
      submittingRef.current = true
      setError('')
      setSequencePollError('')
      setSequenceSceneIds(null)
      setSequenceSceneOverrides(null)
      setSequenceJob(null)
    writeStoredSequenceId(null)
    setQueued(null)
    setSubmitting(true)
    try {
      // A scene override copied from the shared references may equal the shared
      // list for some kinds: those kinds stay inherited (omitted from the scene
      // payload) so duplicated media is neither shipped nor counted twice
      // against the backend's combined reference budget. Shared kinds are sent
      // only when at least one scene still inherits them.
      const sharedReferenceLists = {
        images: refImages,
        videos: refVideos,
        audios: refAudios,
      }
      const sceneOverrideSpecs = scenes.map((scene) => {
        if (!scene.references) return null
        const spec = {}
        for (const kind of ['images', 'videos', 'audios']) {
          const sceneList = scene.references[kind]
          const sharedList = sharedReferenceLists[kind]
          const matchesShared =
            sceneList.length === sharedList.length &&
            sceneList.every((ref, refIdx) => ref.file === sharedList[refIdx]?.file)
          spec[kind] = matchesShared ? null : sceneList
        }
        return spec
      })
      const sharedKindNeeded = {
        images: scenes.some(
          (scene, idx) =>
            !sceneOverrideSpecs[idx] || sceneOverrideSpecs[idx].images === null
        ),
        videos: scenes.some(
          (scene, idx) =>
            !sceneOverrideSpecs[idx] || sceneOverrideSpecs[idx].videos === null
        ),
        audios: scenes.some(
          (scene, idx) =>
            !sceneOverrideSpecs[idx] || sceneOverrideSpecs[idx].audios === null
        ),
      }
      const combinedEncodedBytes = ['images', 'videos', 'audios'].reduce(
        (total, kind) =>
          total +
          encodedReferencesBytes(
            sharedKindNeeded[kind] ? sharedReferenceLists[kind] : []
          ) +
          sceneOverrideSpecs.reduce(
            (sceneTotal, spec) =>
              sceneTotal + encodedReferencesBytes(spec?.[kind] ?? []),
            0
          ),
        0
      )
      if (combinedEncodedBytes > h3Config.max_reference_total_bytes) {
        setError(
          'The shared and per-scene reference media together are too large: ' +
            `about ${(combinedEncodedBytes / (1024 * 1024)).toFixed(1)} MB encoded ` +
            `(limit ${(h3Config.max_reference_total_bytes / (1024 * 1024)).toFixed(0)} MB)`
        )
        return
      }
      const { inputImages, inputVideos, inputAudios } = await readReferencesPayload({
        images: sharedKindNeeded.images ? refImages : [],
        videos: sharedKindNeeded.videos ? refVideos : [],
        audios: sharedKindNeeded.audios ? refAudios : [],
      })
      const sceneOverridePayloads = await Promise.all(
        sceneOverrideSpecs.map((spec) =>
          spec
            ? readReferencesPayload({
                images: spec.images ?? [],
                videos: spec.videos ?? [],
                audios: spec.audios ?? [],
              })
            : null
        )
      )
      const reqPayload = {
        scenes: scenes.map((scene, idx) => {
          const payloadScene = {
            prompt: scene.prompt.trim(),
            duration_seconds: Number(scene.durationSeconds),
            // null = inherit the global stack; [] = explicitly no LoRAs.
            loras: scene.loras,
            continue_from_previous_frame: scene.continueFromPreviousFrame,
          }
          const override = sceneOverridePayloads[idx]
          const overrideSpec = sceneOverrideSpecs[idx]
          if (override && overrideSpec) {
            if (overrideSpec.images) {
              payloadScene.input_images = override.inputImages
            }
            if (overrideSpec.videos) {
              payloadScene.input_videos = override.inputVideos
            }
            if (overrideSpec.audios) {
              payloadScene.input_audios = override.inputAudios
            }
          }
          return payloadScene
        }),
        input_images: inputImages,
        input_videos: inputVideos,
        input_audios: inputAudios,
        adapter_hint: ADAPTER_BY_MODE[modelMode] || ADAPTER_BY_MODE.cloud,
          aspect_ratio: aspectRatio,
          megapixels: parseFloat(megapixels),
          seed,
          quality_mode: qualityMode,
          steps: qualityMode === 'full' ? 20 : 4,
          continue_from_previous_frame: continueFromPreviousFrame,
        }
        if (modelMode === 'cloud') {
          reqPayload.model_variant = h3Variant
        }
        if (loraConfigs.length > 0) {
        reqPayload.loras = loraConfigs
      }
      if (DEBUG) console.debug('🐛 submit H3 sequence:', {
        scenes: reqPayload.scenes.length,
        images: inputImages.length,
        videos: inputVideos.length,
        audios: inputAudios.length,
        estimatedCredits: estimatedSequenceCredits,
      })
      const res = await apiFetch('/v2/h3/sequence', {
        method: 'POST',
        body: JSON.stringify(reqPayload),
      })
      if (!res.ok) {
        throw new Error(await parseApiError(res))
      }
      const data = await res.json()
      writeStoredSequenceId(data.sequence_id)
      setSequenceSceneIds(submittedSceneIds)
      setSequenceSceneOverrides(submittedSceneOverrides)
      setSequenceJob({ ...data, status: data.status || 'queued' })
    } catch (e) {
      const message = e?.message || 'Failed to start sequence'
      const activeId = String(message).match(/h3seq-[A-Za-z0-9_-]+/)?.[0]
      if (activeId) {
        writeStoredSequenceId(activeId)
        try {
          const res = await apiFetch(`/v2/h3/sequence/${activeId}`)
          if (res.ok) {
            setSequenceJob(await res.json())
            setGenerationMode('sequence')
            return
          }
        } catch {
          // Fall through to the original submit error.
        }
      }
      setError(message)
      await sendClientLog({
        level: 'error',
        message: 'H3 sequence submit failed',
        timestamp: new Date().toISOString(),
        meta: { message, modelMode, sceneCount: scenes.length },
      })
    } finally {
      submittingRef.current = false
      setSubmitting(false)
    }
  }

  return (
    <div className="tool-container">
      <style>{`
        .animate-spin {
          animation: spin 1s linear infinite;
        }
        @keyframes spin {
          from { transform: rotate(0deg); }
          to { transform: rotate(360deg); }
        }
      `}</style>

      {/* Header hint */}
      <div className="grok-card" style={{ padding: '12px 16px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
          <Film size={16} />
          <span style={{ fontWeight: 600, fontSize: '0.95rem' }}>MiniMax-H3 Reference-to-Video</span>
            <span style={{ marginLeft: 'auto', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              {totalReferences}/{h3Config.max_reference_total} files
            </span>
          </div>
          <p style={{ margin: 0, fontSize: '0.8rem', color: 'var(--text-muted, #999)' }}>
            Combine up to {h3Config.max_reference_images} pictures, {h3Config.max_reference_videos} videos and{' '}
            {h3Config.max_reference_audios} audio clips ({h3Config.max_reference_total} files total). Refer to them
          in the prompt as <code>&lt;Picture N&gt;</code>, <code>&lt;Video N&gt;</code> and{' '}
          <code>&lt;Audio N&gt;</code>. A video&apos;s soundtrack counts as an audio reference
          before standalone audio; at least one picture or video is required. Use sequence mode
          to generate multiple scenes with the same references and stitch them automatically.
        </p>
      </div>

      {/* Mode */}
      <div
        className="grok-card"
        style={{ padding: '10px 16px', display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}
      >
        <span style={{ fontSize: '0.85rem', fontWeight: 600 }}>Generation mode</span>
        <div className="grok-toggle-group">
          {[
            { value: 'single', label: 'Single clip' },
            { value: 'sequence', label: 'Multi-scene sequence' },
          ].map((mode) => (
            <button
              key={mode.value}
              type="button"
              className={`grok-toggle-btn ${generationMode === mode.value ? 'active' : ''}`}
              disabled={sequenceActive || busy}
              onClick={() => {
                setGenerationMode(mode.value)
                setError('')
              }}
            >
              {mode.label}
            </button>
          ))}
        </div>
        <span style={{ marginLeft: 'auto', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
          {generationMode === 'single'
            ? 'One H3 reference clip'
            : `${scenes.length} scenes · shared references · automatic stitch`}
        </span>
      </div>

      {/* Reference Videos */}
      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <VideoIcon size={16} />
            Reference Videos (motion, camera, soundtrack)
          </div>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              {refVideos.length}/{h3Config.max_reference_videos}
            </span>
        </div>

        {refVideos.length > 0 && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', marginBottom: '10px' }}>
            {refVideos.map((ref, idx) => (
              <div
                key={ref.previewUrl}
                style={{
                  position: 'relative',
                  border: '1px solid var(--border-color)',
                  borderRadius: '8px',
                  padding: '8px',
                }}
              >
                <video
                  src={ref.previewUrl}
                  controls
                  style={{
                    width: '100%',
                    maxHeight: '260px',
                    borderRadius: '6px',
                    background: '#000',
                    display: 'block',
                  }}
                />
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px', marginTop: '6px' }}>
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    <strong style={{ color: 'var(--text-primary)' }}>Video {idx + 1}</strong>
                    {' · '}
                    {ref.file.name}
                  </span>
                  <button
                    type="button"
                    onClick={() => removeReference('videos', idx)}
                    title="Remove reference video"
                    className="btn ghost sm"
                    style={{ color: '#ff6b6b', flexShrink: 0 }}
                  >
                    <Trash2 size={12} /> Remove
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}

          {refVideos.length < h3Config.max_reference_videos && totalReferences < h3Config.max_reference_total ? (
          <div
            className="drop-zone"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              addReferences('videos', e.dataTransfer?.files)
            }}
            onClick={() => videoInputRef.current?.click()}
            style={{ textAlign: 'center', padding: '24px 16px', cursor: 'pointer' }}
          >
            <Upload size={24} style={{ margin: '0 auto 8px', opacity: 0.6 }} />
            <p style={{ margin: 0, fontSize: '0.9rem' }}>
              Drag &amp; drop reference videos here, or click to browse
            </p>
            <p style={{ margin: '4px 0 0', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              MP4, WebM, MOV, M4V, MKV or AVI — each video&apos;s soundtrack is used automatically
            </p>
            <input
              ref={videoInputRef}
              type="file"
              accept="video/*"
              multiple
              style={{ display: 'none' }}
              onChange={(e) => {
                addReferences('videos', e.target.files)
                e.target.value = ''
              }}
            />
          </div>
        ) : (
          <p style={{ margin: 0, fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              {totalReferences >= h3Config.max_reference_total
                ? `Maximum ${h3Config.max_reference_total} reference files reached`
                : `Maximum ${h3Config.max_reference_videos} reference videos reached`}
          </p>
        )}

        <button
          type="button"
          onClick={() => {
            setMediaPickerSceneId(null)
            setMediaPickerKind('videos')
          }}
          className="btn-secondary"
            disabled={
              refVideos.length >= h3Config.max_reference_videos ||
              totalReferences >= h3Config.max_reference_total
            }
          style={{ width: '100%', marginTop: '12px' }}
        >
          📁 Select reference videos from My Creations
        </button>
        <p style={{ margin: '8px 0 0', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
          H3 labels the videos <code>&lt;Video 1&gt;</code>, <code>&lt;Video 2&gt;</code>, ...
          A video soundtrack is labeled <code>&lt;Audio N&gt;</code> before standalone audio;
          audio-only references are not accepted.
        </p>
      </div>

      {/* Creations / gallery picker */}
      {mediaPickerKind && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            backgroundColor: 'rgba(0,0,0,0.8)',
            zIndex: 1000,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '20px',
          }}
        >
          <div
            style={{
              backgroundColor: 'var(--bg-primary)',
              borderRadius: '12px',
              width: '100%',
              maxWidth: '1200px',
              maxHeight: '80vh',
              overflow: 'auto',
              position: 'relative',
            }}
          >
            <div
              style={{
                position: 'sticky',
                top: 0,
                padding: '16px',
                backgroundColor: 'var(--bg-primary)',
                borderBottom: '1px solid var(--border-color)',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
              }}
            >
              <h3 style={{ margin: 0 }}>
                {mediaPickerSceneId != null
                  ? `Select reference media${pickerSceneNumber ? ` for scene ${pickerSceneNumber}` : ''}`
                  : mediaPickerKind === 'images'
                    ? 'Select reference images'
                    : mediaPickerKind === 'audios'
                      ? 'Select reference audio'
                      : 'Select reference videos'}
              </h3>
              <button
                type="button"
                onClick={closeMediaPicker}
                aria-label="Close"
                style={{
                  background: 'none',
                  border: 'none',
                  color: 'var(--text-muted)',
                  cursor: 'pointer',
                  fontSize: '1.5rem',
                }}
              >
                ×
              </button>
            </div>
            <div style={{ padding: '16px' }}>
              <p style={{ margin: '0 0 12px', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                Click one or more items to select them, then choose <strong>Add selected</strong>.
              </p>
              <MyMediaTool
                filter={
                  mediaPickerKind === 'images'
                    ? 'image'
                    : mediaPickerKind === 'audios'
                      ? 'audio'
                      : mediaPickerKind === 'all'
                        ? 'all'
                        : 'video'
                }
                selectionMode
                multiSelect
                onSelectItems={(items) => {
                  if (mediaPickerSceneId != null) {
                    handleSceneMediaSelectItems(
                      mediaPickerSceneId,
                      items,
                      mediaPickerKind === 'all' ? null : mediaPickerKind
                    )
                    return
                  }
                  handleMediaSelectItems(items, mediaPickerKind)
                }}
              />
            </div>
          </div>
        </div>
      )}

      {/* Reference Images */}
      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <ImageIcon size={16} />
            Reference Images (identity, appearance, style)
          </div>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              {refImages.length}/{h3Config.max_reference_images}
            </span>
        </div>

        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          {refImages.map((ref, idx) => (
            <div
              key={idx}
              style={{
                position: 'relative',
                width: '96px',
                height: '96px',
                borderRadius: '6px',
                overflow: 'hidden',
                border: '1px solid var(--border-color)',
              }}
            >
              <img
                src={ref.previewUrl}
                alt={`Reference ${idx + 1}`}
                style={{ width: '100%', height: '100%', objectFit: 'cover' }}
              />
              <button
                onClick={() => removeReference('images', idx)}
                title="Remove reference image"
                style={{
                  position: 'absolute',
                  top: '4px',
                  right: '4px',
                  background: 'rgba(0,0,0,0.7)',
                  border: 'none',
                  color: '#ff6b6b',
                  borderRadius: '50%',
                  width: '22px',
                  height: '22px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  cursor: 'pointer',
                }}
              >
                <Trash2 size={12} />
              </button>
              <div
                style={{
                  position: 'absolute',
                  bottom: 0,
                  left: 0,
                  right: 0,
                  background: 'linear-gradient(transparent, rgba(0,0,0,0.7))',
                  padding: '10px 4px 2px',
                  fontSize: '0.65rem',
                  color: '#fff',
                  textAlign: 'center',
                }}
              >
                Picture {idx + 1}
              </div>
            </div>
          ))}

            {refImages.length < h3Config.max_reference_images && totalReferences < h3Config.max_reference_total && (
            <button
              onClick={() => refInputRef.current?.click()}
              style={{
                width: '96px',
                height: '96px',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                gap: '4px',
                background: 'transparent',
                border: '1px dashed var(--border-color)',
                borderRadius: '6px',
                color: 'var(--text-muted)',
                cursor: 'pointer',
                fontSize: '0.7rem',
              }}
            >
              <Upload size={18} />
              Add
            </button>
          )}
        </div>

        <input
          ref={refInputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          multiple
          style={{ display: 'none' }}
          onChange={(e) => {
            addReferences('images', e.target.files)
            e.target.value = ''
          }}
        />

        <button
          type="button"
          onClick={() => {
            setMediaPickerSceneId(null)
            setMediaPickerKind('images')
          }}
          className="btn-secondary"
          disabled={
            refImages.length >= h3Config.max_reference_images ||
            totalReferences >= h3Config.max_reference_total
          }
          style={{ width: '100%', marginTop: '12px' }}
        >
          📁 Select reference images from My Creations
        </button>

          <p style={{ margin: '8px 0 0', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
            Up to {h3Config.max_reference_images} images — <code>&lt;Picture 1&gt;</code>,{' '}
            <code>&lt;Picture 2&gt;</code>, ... in the prompt, within the {h3Config.max_reference_total}-file
          combined limit.
        </p>
      </div>

      {/* Reference Audio */}
      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <Music size={16} />
            Reference Audio (optional)
          </div>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              {refAudios.length}/{h3Config.max_reference_audios}
            </span>
        </div>

        {refAudios.length > 0 && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', marginBottom: '10px' }}>
            {refAudios.map((ref, idx) => (
              <div
                key={ref.previewUrl}
                style={{
                  border: '1px solid var(--border-color)',
                  borderRadius: '8px',
                  padding: '8px',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    <strong style={{ color: 'var(--text-primary)' }}>Audio {idx + 1}</strong>
                    {' · '}
                    {ref.file.name}
                  </span>
                  <button
                    type="button"
                    onClick={() => removeReference('audios', idx)}
                    title="Remove reference audio"
                    className="btn ghost sm"
                    style={{ color: '#ff6b6b', flexShrink: 0 }}
                  >
                    <Trash2 size={12} /> Remove
                  </button>
                </div>
                <audio src={ref.previewUrl} controls style={{ width: '100%', marginTop: '6px' }} />
              </div>
            ))}
          </div>
        )}

          {refAudios.length < h3Config.max_reference_audios && totalReferences < h3Config.max_reference_total ? (
          <button
            type="button"
            onClick={() => audioInputRef.current?.click()}
            disabled={!hasVisualReference}
            className="btn-secondary"
            title={
              hasVisualReference
                ? 'Add standalone reference audio'
                : 'Add a reference image or video first'
            }
            style={{ width: '100%', opacity: hasVisualReference ? 1 : 0.5 }}
          >
            <Upload size={14} /> Add reference audio
          </button>
        ) : (
          <p style={{ margin: 0, fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              {totalReferences >= h3Config.max_reference_total
                ? `Maximum ${h3Config.max_reference_total} reference files reached`
                : `Maximum ${h3Config.max_reference_audios} reference audio clips reached`}
          </p>
        )}

        <input
          ref={audioInputRef}
          type="file"
          accept="audio/*"
          multiple
          style={{ display: 'none' }}
          onChange={(e) => {
            addReferences('audios', e.target.files)
            e.target.value = ''
          }}
        />

        <button
          type="button"
          onClick={() => {
            setMediaPickerSceneId(null)
            setMediaPickerKind('audios')
          }}
          className="btn-secondary"
          disabled={
            !hasVisualReference ||
            refAudios.length >= h3Config.max_reference_audios ||
            totalReferences >= h3Config.max_reference_total
          }
          title={
            hasVisualReference
              ? 'Select standalone reference audio from My Creations'
              : 'Add a reference image or video first'
          }
          style={{ width: '100%', marginTop: '12px', opacity: hasVisualReference ? 1 : 0.5 }}
        >
          📁 Select reference audio from My Creations
        </button>

        <p style={{ margin: '8px 0 0', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
          Audio requires at least one reference image or video. Standalone clips use{' '}
          <code>&lt;Audio N&gt;</code>, numbered after any video soundtracks.
        </p>
      </div>

        {/* Prompt (single) / Scenes (sequence) */}
        {generationMode === 'single' ? (
          <div className="grok-card">
            <div className="form-group">
              <label className="grok-section-label">
                Reference Prompt
                <InfoTooltip text="Describe the generation in H3 prompt style: reference <Picture N>, <Video N>, <Audio N> and <Subject N>. Bind every label you use to a source reference. Video soundtracks are counted as audio references before standalone audio." />
              </label>
              <textarea
                className="form-textarea"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                rows={6}
                placeholder={'Use <Picture 1> for the person in <Video 1>; keep camera, framing and timing unchanged, with the soundtrack from <Audio 1>.\n\nExample: <Video 1> is the motion and camera reference. <Picture 1> supplies the identity for <Subject 1>. <Audio 1> supplies the voice timbre. Preserve the framing, timing and environment of <Video 1>.'}
                style={{
                  width: '100%',
                  boxSizing: 'border-box',
                  padding: '10px',
                  backgroundColor: '#0f0f0f',
                  border: '1px solid var(--border-color)',
                  borderRadius: '8px',
                  resize: 'vertical',
                  fontSize: '0.85rem',
                }}
              />
              <p style={{ margin: '6px 0 0', fontSize: '0.72rem', color: 'var(--text-muted, #666)' }}>
                💡 H3 obeys structured prompts: bind every <code>&lt;Picture N&gt;</code>,{' '}
                <code>&lt;Video N&gt;</code> and <code>&lt;Audio N&gt;</code> you use and keep the
                retention rules (camera, timing, identity) explicit.
              </p>
            </div>
          </div>
        ) : (
          <div className="grok-card">
            <div className="grok-card-header">
                <div className="grok-card-title">
                  Sequence Scenes
                  <InfoTooltip text="Each scene is generated as its own H3 reference clip with the shared references above, or with its own per-scene media override, in order. The backend stitches the clips into one video with ffmpeg when all scenes finish. Credits follow the configured adapter pricing; stitching itself is free." />
                </div>
                <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                  {scenes.length}/{h3Config.max_scenes} scenes
                </span>
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  marginTop: '10px',
                  fontSize: '0.8rem',
                  opacity: sequenceActive ? 0.6 : 1,
                }}
              >
                <input
                  id="h3-continue-from-previous-frame"
                  type="checkbox"
                  checked={continueFromPreviousFrame}
                  onChange={(e) => setContinueFromPreviousFrame(e.target.checked)}
                  disabled={sequenceActive}
                  style={{
                    accentColor: 'var(--accent-color, #a78bfa)',
                    cursor: sequenceActive ? 'not-allowed' : 'pointer',
                  }}
                />
                <label
                  htmlFor="h3-continue-from-previous-frame"
                  style={{ cursor: sequenceActive ? 'not-allowed' : 'pointer' }}
                >
                  Continue from previous scene&apos;s last frame — default for all scenes
                </label>
                <InfoTooltip text="Default for every scene after the first: each scene starts from the previous scene's last frame via the H3 guide keyframe. Override it per scene below. No extra credits are charged." />
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginTop: '10px' }}>
                {scenes.map((scene, idx) => {
                  const framesForScene = h3FramesForDuration(scene.durationSeconds, h3Config)
                  const effectiveContinueFromPreviousFrame =
                    scene.continueFromPreviousFrame === null
                      ? continueFromPreviousFrame
                      : scene.continueFromPreviousFrame
                  const sceneReferences = scene.references
                  const sceneReferenceTotal = sceneReferences
                    ? sceneReferences.images.length +
                      sceneReferences.videos.length +
                      sceneReferences.audios.length
                    : 0
                  const sceneHasVisualReference = sceneReferences
                    ? sceneReferences.images.length + sceneReferences.videos.length > 0
                    : hasVisualReference
                  const sceneImageLimitReached = sceneReferences
                    ? sceneReferences.images.length >= h3Config.max_reference_images ||
                      sceneReferenceTotal >= h3Config.max_reference_total
                    : false
                  const sceneVideoLimitReached = sceneReferences
                    ? sceneReferences.videos.length >= h3Config.max_reference_videos ||
                      sceneReferenceTotal >= h3Config.max_reference_total
                    : false
                  const sceneAudioLimitReached = sceneReferences
                    ? sceneReferences.audios.length >= h3Config.max_reference_audios ||
                      sceneReferenceTotal >= h3Config.max_reference_total
                    : false
                return (
                  <div
                    key={scene.id}
                    style={{
                      border: '1px solid var(--border-color)',
                      borderRadius: '8px',
                      padding: '12px',
                      backgroundColor: 'var(--bg-secondary)',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px', flexWrap: 'wrap' }}>
                      <span style={{ fontSize: '0.85rem', fontWeight: 600 }}>Scene {idx + 1}</span>
                      <input
                        type="range"
                        min={sceneSeconds[0]}
                        max={sceneSeconds[sceneSeconds.length - 1]}
                        step={sceneSeconds.every((seconds) => Number.isInteger(seconds)) ? 1 : 'any'}
                        value={scene.durationSeconds}
                        onChange={(e) => {
                          const rawValue = Number(e.target.value)
                          const nearest = sceneSeconds.reduce(
                            (best, seconds) =>
                              Math.abs(seconds - rawValue) < Math.abs(best - rawValue)
                                ? seconds
                                : best,
                            sceneSeconds[0]
                          )
                          updateScene(idx, { durationSeconds: nearest })
                        }}
                        disabled={sequenceActive}
                        style={{
                          flex: 1,
                          minWidth: '120px',
                          accentColor: 'var(--accent-color, #a78bfa)',
                          cursor: sequenceActive ? 'not-allowed' : 'pointer',
                        }}
                        aria-label={`Scene ${idx + 1} duration`}
                      />
                      <span
                        style={{
                          fontSize: '0.78rem',
                          color: 'var(--text-muted)',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {scene.durationSeconds}s · {framesForScene}f
                        {modeIsFree
                          ? modelMode === 'local'
                            ? ' · local'
                            : ' · no credits'
                          : ` · ~${sceneCost(scene.durationSeconds, h3Config, modeTiers)} credits`}
                      </span>
                      <button
                        type="button"
                        className="btn ghost sm"
                          onClick={() => removeScene(idx)}
                          disabled={sequenceActive || scenes.length <= h3Config.min_scenes}
                          title={
                            scenes.length <= h3Config.min_scenes
                              ? `A sequence needs at least ${h3Config.min_scenes} scenes`
                              : 'Remove this scene'
                        }
                        style={{ marginLeft: 'auto', whiteSpace: 'nowrap' }}
                      >
                        <Trash2 size={14} /> Remove
                      </button>
                    </div>
                    <textarea
                      className="form-textarea"
                      value={scene.prompt}
                      onChange={(e) => updateScene(idx, { prompt: e.target.value })}
                      rows={3}
                      disabled={sequenceActive}
                      placeholder={`Describe scene ${idx + 1} using its <Picture N>, <Video N> and <Audio N> references.`}
                      style={{
                        width: '100%',
                        boxSizing: 'border-box',
                        padding: '10px',
                        backgroundColor: '#0f0f0f',
                        border: '1px solid var(--border-color)',
                        borderRadius: '8px',
                        resize: 'vertical',
                        fontSize: '0.85rem',
                      }}
                    />
                      <p style={{ margin: '6px 0 0', fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                        {framesForScene} frames · {(framesForScene / h3Config.fps).toFixed(1)}s at {h3Config.fps} fps
                      </p>
                      {idx === 0 ? (
                        <p style={{ margin: '6px 0 0', fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                          First scene — no previous frame to continue from.
                        </p>
                      ) : (
                        <div
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            gap: '8px',
                            flexWrap: 'wrap',
                            marginTop: '8px',
                            fontSize: '0.78rem',
                            opacity: sequenceActive ? 0.6 : 1,
                          }}
                        >
                          <input
                            type="checkbox"
                            aria-label={`Continue from previous scene for scene ${idx + 1}`}
                            checked={effectiveContinueFromPreviousFrame}
                            onChange={(e) => {
                              const next = e.target.checked
                              updateScene(idx, {
                                continueFromPreviousFrame: next === continueFromPreviousFrame ? null : next,
                              })
                            }}
                            disabled={sequenceActive}
                            style={{
                              accentColor: 'var(--accent-color, #a78bfa)',
                              cursor: sequenceActive ? 'not-allowed' : 'pointer',
                            }}
                          />
                          <span style={{ color: 'var(--text-muted)' }}>
                            Continue from previous scene&apos;s last frame
                            {scene.continueFromPreviousFrame === null
                              ? ' — using default'
                              : ' — overridden for this scene'}
                          </span>
                          {scene.continueFromPreviousFrame !== null && (
                            <button
                              type="button"
                              className="btn ghost sm"
                              aria-label={`Use default continuity for scene ${idx + 1}`}
                              disabled={sequenceActive}
                              onClick={() =>
                                updateScene(idx, { continueFromPreviousFrame: null })
                              }
                              style={{ marginLeft: 'auto', whiteSpace: 'nowrap' }}
                            >
                              Use default
                            </button>
                          )}
                        </div>
                      )}
                      <div
                        style={{
                          marginTop: '10px',
                          paddingTop: '10px',
                          borderTop: '1px solid var(--border-color)',
                          opacity: sequenceActive ? 0.7 : 1,
                        }}
                      >
                        {scene.loras === null ? (
                          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                            <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                              LoRA Stack — using default ({loraConfigs.length > 0 ? `${loraConfigs.length} active` : 'none'})
                            </span>
                            <button
                              type="button"
                              className="btn ghost sm"
                              aria-label={`Override LoRAs for scene ${idx + 1}`}
                              disabled={sequenceActive}
                              onClick={() => {
                                updateScene(idx, {
                                  loras: loraConfigs.map((config) => ({ ...config })),
                                })
                                setExpandedSceneLoras((prev) => ({ ...prev, [scene.id]: true }))
                              }}
                              style={{ marginLeft: 'auto', whiteSpace: 'nowrap' }}
                            >
                              Override for this scene
                            </button>
                          </div>
                        ) : (
                          <div>
                            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                              <button
                                type="button"
                                aria-label={`Toggle LoRAs for scene ${idx + 1}`}
                                aria-expanded={!!expandedSceneLoras[scene.id]}
                                disabled={sequenceActive}
                                onClick={() =>
                                  setExpandedSceneLoras((prev) => ({
                                    ...prev,
                                    [scene.id]: !prev[scene.id],
                                  }))
                                }
                                style={{
                                  display: 'flex',
                                  alignItems: 'center',
                                  gap: '6px',
                                  background: 'transparent',
                                  border: 'none',
                                  padding: 0,
                                  color: 'var(--text-primary)',
                                  cursor: sequenceActive ? 'not-allowed' : 'pointer',
                                  fontSize: '0.82rem',
                                  fontWeight: 500,
                                  opacity: sequenceActive ? 0.7 : 1,
                                }}
                              >
                                <span>🎨 LoRA Stack — {scene.loras.length} active</span>
                                <span style={{ opacity: 0.5, fontSize: '0.75rem' }}>
                                  {expandedSceneLoras[scene.id] ? '▼' : '▶'}
                                </span>
                              </button>
                              <button
                                type="button"
                                className="btn ghost sm"
                                aria-label={`Use default LoRAs for scene ${idx + 1}`}
                                disabled={sequenceActive}
                                onClick={() => {
                                  updateScene(idx, { loras: null })
                                  setExpandedSceneLoras((prev) => ({ ...prev, [scene.id]: false }))
                                }}
                                style={{ marginLeft: 'auto', whiteSpace: 'nowrap' }}
                              >
                                Use default
                              </button>
                            </div>
                            {expandedSceneLoras[scene.id] && (
                              <div style={{ marginTop: '8px' }}>
                                <LoraStackEditor
                                  configs={scene.loras}
                                  onChange={(next) => updateScene(idx, { loras: next })}
                                  filteredLoras={filteredLoras}
                                  disabled={sequenceActive}
                                  labelPrefix={`Scene ${idx + 1}`}
                                />
                                <div
                                  style={{
                                    marginTop: '6px',
                                    fontSize: '0.72rem',
                                    color: 'var(--text-muted)',
                                    fontStyle: 'italic',
                                  }}
                                >
                                  💡 MiniMax-H3 LoRAs only (minimax-h3 category) — single-stage, one selector per slot.
                                </div>
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                      <div
                        style={{
                          marginTop: '10px',
                          paddingTop: '10px',
                          borderTop: '1px solid var(--border-color)',
                          opacity: sequenceActive ? 0.7 : 1,
                        }}
                      >
                        {sceneReferences === null ? (
                          <div
                            style={{
                              display: 'flex',
                              alignItems: 'center',
                              gap: '8px',
                              flexWrap: 'wrap',
                            }}
                          >
                            <span
                              style={{
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: '6px',
                                fontSize: '0.78rem',
                                color: 'var(--text-muted)',
                              }}
                            >
                              <ImageIcon size={14} aria-hidden="true" />
                              Media — using shared references
                              <InfoTooltip text="This scene uses the shared reference images, videos and audio above. Override it to give this scene its own media set." />
                            </span>
                            <button
                              type="button"
                              className="btn ghost sm"
                              aria-label={`Override media for scene ${idx + 1}`}
                              title="Copy the shared references and override them for this scene"
                              disabled={sequenceActive}
                              onClick={() => overrideSceneMedia(idx)}
                              style={{ marginLeft: 'auto', whiteSpace: 'nowrap' }}
                            >
                              <ImagePlus size={14} /> Override for this scene
                            </button>
                          </div>
                        ) : (
                          <div
                            style={{
                              display: 'flex',
                              flexDirection: 'column',
                              gap: '6px',
                            }}
                          >
                            <div
                              style={{
                                display: 'flex',
                                alignItems: 'center',
                                gap: '6px',
                                flexWrap: 'wrap',
                              }}
                            >
                              <span
                                style={{
                                  display: 'inline-flex',
                                  alignItems: 'center',
                                  gap: '6px',
                                  fontSize: '0.78rem',
                                  color: 'var(--text-muted)',
                                }}
                              >
                                <ImageIcon size={14} aria-hidden="true" />
                                Media — scene override
                                <InfoTooltip text="This scene uses its own reference media instead of the shared references above. Picture/Video/Audio numbers in this scene's prompt refer to these lists." />
                              </span>
                              <span
                                style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}
                              >
                                {sceneReferences.images.length}/{h3Config.max_reference_images} img ·{' '}
                                {sceneReferences.videos.length}/{h3Config.max_reference_videos} vid ·{' '}
                                {sceneReferences.audios.length}/{h3Config.max_reference_audios} aud
                              </span>
                              <button
                                type="button"
                                className="btn ghost sm"
                                aria-label={`Use shared media for scene ${idx + 1}`}
                                title="Reset this scene to the shared references"
                                disabled={sequenceActive}
                                onClick={() => resetSceneMedia(idx)}
                                style={{ marginLeft: 'auto', whiteSpace: 'nowrap' }}
                              >
                                <RotateCcw size={14} /> Use shared references
                              </button>
                            </div>
                            <div
                              style={{
                                display: 'flex',
                                alignItems: 'center',
                                gap: '6px',
                                flexWrap: 'wrap',
                              }}
                            >
                              {sceneReferences.images.map((ref, refIdx) => (
                                <span
                                  key={ref.id}
                                  title={ref.file?.name}
                                  style={SCENE_MEDIA_CHIP_STYLE}
                                >
                                  <ImageIcon size={11} aria-hidden="true" />
                                  Picture {refIdx + 1}
                                  <button
                                    type="button"
                                    aria-label={`Remove image ${refIdx + 1} from scene ${idx + 1}`}
                                    title={`Remove ${ref.file?.name || 'reference image'}`}
                                    disabled={sequenceActive}
                                    onClick={() => removeSceneReference(idx, 'images', refIdx)}
                                    style={SCENE_MEDIA_CHIP_REMOVE_STYLE}
                                  >
                                    <X size={10} />
                                  </button>
                                </span>
                              ))}
                              {sceneReferences.videos.map((ref, refIdx) => (
                                <span
                                  key={ref.id}
                                  title={ref.file?.name}
                                  style={SCENE_MEDIA_CHIP_STYLE}
                                >
                                  <VideoIcon size={11} aria-hidden="true" />
                                  Video {refIdx + 1}
                                  <button
                                    type="button"
                                    aria-label={`Remove video ${refIdx + 1} from scene ${idx + 1}`}
                                    title={`Remove ${ref.file?.name || 'reference video'}`}
                                    disabled={sequenceActive}
                                    onClick={() => removeSceneReference(idx, 'videos', refIdx)}
                                    style={SCENE_MEDIA_CHIP_REMOVE_STYLE}
                                  >
                                    <X size={10} />
                                  </button>
                                </span>
                              ))}
                              {sceneReferences.audios.map((ref, refIdx) => (
                                <span
                                  key={ref.id}
                                  title={ref.file?.name}
                                  style={SCENE_MEDIA_CHIP_STYLE}
                                >
                                  <Music size={11} aria-hidden="true" />
                                  Audio {refIdx + 1}
                                  <button
                                    type="button"
                                    aria-label={`Remove audio ${refIdx + 1} from scene ${idx + 1}`}
                                    title={`Remove ${ref.file?.name || 'reference audio'}`}
                                    disabled={sequenceActive}
                                    onClick={() => removeSceneReference(idx, 'audios', refIdx)}
                                    style={SCENE_MEDIA_CHIP_REMOVE_STYLE}
                                  >
                                    <X size={10} />
                                  </button>
                                </span>
                              ))}
                              <button
                                type="button"
                                className="btn ghost sm"
                                aria-label={`Add image to scene ${idx + 1}`}
                                title={
                                  sceneImageLimitReached
                                    ? `Scene ${idx + 1} reached the reference image or ${h3Config.max_reference_total}-file total limit`
                                    : `Add a reference image for scene ${idx + 1} (${sceneReferences.images.length}/${h3Config.max_reference_images})`
                                }
                                disabled={sequenceActive || sceneImageLimitReached}
                                onClick={() =>
                                  document
                                    .getElementById(sceneMediaInputId(scene.id, 'images'))
                                    ?.click()
                                }
                                style={{ padding: '4px 6px' }}
                              >
                                <ImagePlus size={14} />
                              </button>
                              <button
                                type="button"
                                className="btn ghost sm"
                                aria-label={`Add video to scene ${idx + 1}`}
                                title={
                                  sceneVideoLimitReached
                                    ? `Scene ${idx + 1} reached the reference video or ${h3Config.max_reference_total}-file total limit`
                                    : `Add a reference video for scene ${idx + 1} (${sceneReferences.videos.length}/${h3Config.max_reference_videos})`
                                }
                                disabled={sequenceActive || sceneVideoLimitReached}
                                onClick={() =>
                                  document
                                    .getElementById(sceneMediaInputId(scene.id, 'videos'))
                                    ?.click()
                                }
                                style={{ padding: '4px 6px' }}
                              >
                                <VideoIcon size={14} />
                              </button>
                              <button
                                type="button"
                                className="btn ghost sm"
                                aria-label={`Add audio to scene ${idx + 1}`}
                                title={
                                  !sceneHasVisualReference
                                    ? 'Add a reference image or video first'
                                    : sceneAudioLimitReached
                                      ? `Scene ${idx + 1} reached the reference audio or ${h3Config.max_reference_total}-file total limit`
                                      : `Add reference audio for scene ${idx + 1} (${sceneReferences.audios.length}/${h3Config.max_reference_audios})`
                                }
                                disabled={
                                  sequenceActive ||
                                  !sceneHasVisualReference ||
                                  sceneAudioLimitReached
                                }
                                onClick={() =>
                                  document
                                    .getElementById(sceneMediaInputId(scene.id, 'audios'))
                                    ?.click()
                                }
                                style={{ padding: '4px 6px' }}
                              >
                                <Music size={14} />
                              </button>
                              <button
                                type="button"
                                className="btn ghost sm"
                                aria-label={`Pick media for scene ${idx + 1} from My Creations`}
                                title={`Select reference media for scene ${idx + 1} from My Creations`}
                                disabled={sequenceActive}
                                onClick={() => {
                                  setMediaPickerSceneId(scene.id)
                                  setMediaPickerKind('all')
                                }}
                                style={{ padding: '4px 6px' }}
                              >
                                <Images size={14} />
                              </button>
                            </div>
                            <input
                              id={sceneMediaInputId(scene.id, 'images')}
                              type="file"
                              accept="image/png,image/jpeg,image/webp"
                              multiple
                              style={{ display: 'none' }}
                              onChange={(e) => {
                                addSceneReferences(idx, 'images', e.target.files)
                                e.target.value = ''
                              }}
                            />
                            <input
                              id={sceneMediaInputId(scene.id, 'videos')}
                              type="file"
                              accept="video/*"
                              multiple
                              style={{ display: 'none' }}
                              onChange={(e) => {
                                addSceneReferences(idx, 'videos', e.target.files)
                                e.target.value = ''
                              }}
                            />
                            <input
                              id={sceneMediaInputId(scene.id, 'audios')}
                              type="file"
                              accept="audio/*"
                              multiple
                              style={{ display: 'none' }}
                              onChange={(e) => {
                                addSceneReferences(idx, 'audios', e.target.files)
                                e.target.value = ''
                              }}
                            />
                          </div>
                        )}
                      </div>
                  </div>
                )
              })}
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginTop: '12px', flexWrap: 'wrap' }}>
              <button
                  type="button"
                  className="btn ghost sm"
                  onClick={addScene}
                  disabled={sequenceActive || scenes.length >= h3Config.max_scenes}
                  title={
                    scenes.length >= h3Config.max_scenes
                      ? `Maximum ${h3Config.max_scenes} scenes`
                      : 'Add another scene'
                }
              >
                <Plus size={14} /> Add scene
                  </button>
                  <span style={{ marginLeft: 'auto', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                    {modeIsFree ? (
                      modelMode === 'local' ? 'Local run · no credits · ' : 'No credits · '
                    ) : (
                      <>
                        Total ≈ <strong>{estimatedSequenceCredits}</strong> credits ·{' '}
                      </>
                    )}
                    {scenes.reduce((total, scene) => total + Number(scene.durationSeconds), 0)}s
                  </span>
              </div>

              <p style={{ margin: '8px 0 0', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                Scenes run one at a time on the H3 reference adapter. Credits follow the configured
                adapter pricing as each scene completes; the automatic ffmpeg stitch adds no extra
                charge.
            </p>
          </div>
        )}

      {/* Settings */}
      <div className="grok-card">
        <div className="form-group">
          <label className="grok-section-label">Model</label>
          <div className="grok-toggle-group vertical">
            {MODEL_MODES.map((m) => (
              <button
                key={m.value}
                type="button"
                className={`grok-toggle-btn ${modelMode === m.value ? 'active' : ''}`}
                onClick={() => setModelMode(m.value)}
                title={m.desc}
              >
                {m.label}
                <span style={{ fontSize: '0.7rem', opacity: 0.7, display: 'block' }}>
                  {ADAPTER_BY_MODE[m.value]}
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="form-group">
          <label className="grok-section-label">
            Checkpoint
            <InfoTooltip text="Checkpoint used for cloud Reference-to-Video. Community finetunes are downloaded on demand by the cloud worker; local mode always runs the official weights." />
          </label>
          {modelMode === 'cloud' ? (
            <>
              <select
                className="form-select"
                value={h3Variant}
                onChange={(e) => setH3Variant(e.target.value)}
                aria-label="MiniMax-H3 checkpoint"
              >
                {H3_VARIANTS.map((v) => (
                  <option key={v.value} value={v.value}>
                    {v.label} — {v.tag}
                  </option>
                ))}
              </select>
              <p style={{ fontSize: '0.78rem', opacity: 0.75, margin: '6px 0 0' }}>
                {H3_VARIANTS.find((v) => v.value === h3Variant)?.note}
              </p>
            </>
          ) : (
            <p style={{ fontSize: '0.8rem', opacity: 0.75, margin: 0 }}>
              Local mode always runs the official weights — choose RunPod for Eros/DaSiWa checkpoints.
            </p>
          )}
        </div>

        <div className="form-group">
          <label className="grok-section-label">Quality</label>
          <div className="grok-toggle-group">
            {QUALITY_MODES.map((q) => (
              <button
                key={q.value}
                className={`grok-toggle-btn ${qualityMode === q.value ? 'active' : ''}`}
                onClick={() => setQualityMode(q.value)}
                type="button"
                title={q.note}
              >
                {q.label}
                <span style={{ fontSize: '0.7rem', opacity: 0.7, display: 'block' }}>{q.tag}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="form-group">
          <label className="grok-section-label">Aspect Ratio</label>
          <div className="grok-toggle-group">
            {ASPECT_RATIOS.map((ar) => (
              <button
                key={ar}
                className={`grok-toggle-btn ${aspectRatio === ar ? 'active' : ''}`}
                onClick={() => setAspectRatio(ar)}
              >
                {ar}
              </button>
            ))}
          </div>
        </div>

        <div className="form-group">
          <label className="grok-section-label">
            Quality (megapixels)
            <InfoTooltip text="Target canvas via the official H3 ResolutionSelector formula. Low MP (0.2–0.4) is the cheap iteration loop for reference runs; sharper results come from latent upscaling in a second pass." />
          </label>
          <div className="grok-toggle-group">
            {MP_PRESETS.map((q) => (
              <button
                key={q.value}
                className={`grok-toggle-btn ${megapixels === q.value ? 'active' : ''}`}
                onClick={() => setMegapixels(q.value)}
                title={q.note}
              >
                {q.label}
                <span style={{ fontSize: '0.7rem', opacity: 0.7, display: 'block' }}>
                  {h3CanvasDims(q.value, aspectRatio)}
                </span>
              </button>
            ))}
          </div>
        </div>

        {generationMode === 'single' && (
        <div className="form-group">
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
              <label className="grok-section-label">
                Frames
                <InfoTooltip text={`MiniMax-H3 snaps the frame count to its configured ${h3Config.frame_step}k+${h3Config.frame_offset} grid at ${h3Config.fps} fps; the effective range is ${frameBounds.min}–${frameBounds.max} frames.`} />
              </label>
              <span className="nav-badge" style={{ fontSize: '0.8rem' }}>
                {frames}f · ~{(frames / h3Config.fps).toFixed(1)}s · {h3Config.fps} fps fixed
              </span>
          </div>
          <div style={{ position: 'relative', height: '24px', marginBottom: '8px' }}>
            <input
                type="range"
                min={frameBounds.min}
                max={frameBounds.max}
                step={h3Config.frame_step}
              value={frames}
              onChange={(e) => setFrames(parseInt(e.target.value, 10))}
              style={{ width: '100%', opacity: 0, position: 'absolute', zIndex: 2, cursor: 'pointer' }}
            />
            <div
              style={{
                position: 'absolute',
                top: '10px',
                left: 0,
                right: 0,
                height: '4px',
                backgroundColor: '#333',
                borderRadius: '2px',
              }}
            >
              <div
                style={{
                  position: 'absolute',
                  top: 0,
                  left: 0,
                    height: '100%',
                    width: `${((frames - frameBounds.min) / Math.max(1, frameBounds.max - frameBounds.min)) * 100}%`,
                  backgroundColor: 'var(--accent-color, #a78bfa)',
                  borderRadius: '2px',
                }}
              />
            </div>
          </div>
          <input
              className="form-input"
              type="number"
              min={frameBounds.min}
              max={frameBounds.max}
              step={h3Config.frame_step}
            value={frames}
            onChange={(e) => {
                const v = parseInt(e.target.value, 10)
                if (!Number.isNaN(v)) {
                  // Snap to the configured grid and clamp to the valid range
                  let f = Math.min(frameBounds.max, Math.max(frameBounds.min, v))
                  while (
                    (((f - h3Config.frame_offset) % h3Config.frame_step) +
                      h3Config.frame_step) %
                      h3Config.frame_step !==
                    0
                  ) {
                    f -= 1
                  }
                  setFrames(f)
              }
            }}
            style={{ width: '120px' }}
          />
        </div>
        )}

        <div className="form-group">
          <label className="grok-section-label">Seed</label>
          <div style={{ display: 'flex', gap: '4px' }}>
            <input
              className="form-input"
              type="number"
              value={seed}
              onChange={(e) => {
                const value = parseInt(e.target.value, 10)
                setSeed(Number.isNaN(value) ? -1 : value)
              }}
              style={{ flex: 1 }}
            />
            <button className="btn ghost sm" onClick={() => setSeed(-1)} style={{ whiteSpace: 'nowrap' }}>
              Random
            </button>
          </div>
        </div>

        {/* LoRA Settings — MiniMax-H3 single-stage LoRAs only */}
        <div style={{ marginTop: '4px', paddingTop: '12px', borderTop: '1px solid var(--border-color)' }}>
          <div
            onClick={() => setShowLoraPanel(!showLoraPanel)}
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              cursor: 'pointer',
              marginBottom: showLoraPanel ? '12px' : 0,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span style={{ fontSize: '0.9rem', fontWeight: 500 }}>🎨 LoRA Stack</span>
              {loraConfigs.length > 0 && (
                <span
                  style={{
                    fontSize: '0.7rem',
                    padding: '2px 6px',
                    backgroundColor: 'rgba(var(--accent-rgb), 0.2)',
                    borderRadius: '10px',
                    color: 'var(--accent-color)',
                  }}
                >
                  {loraConfigs.length} active
                </span>
              )}
            </div>
            <span style={{ opacity: 0.5, fontSize: '0.8rem' }}>{showLoraPanel ? '▼' : '▶'}</span>
          </div>

          {showLoraPanel && (
            <div>
              <LoraStackEditor
                configs={loraConfigs}
                onChange={setLoraConfigs}
                filteredLoras={filteredLoras}
                disabled={sequenceActive}
                labelPrefix="Global"
              />

              <div style={{ marginTop: '8px', fontSize: '0.75rem', color: 'var(--text-muted)', fontStyle: 'italic' }}>
                💡 MiniMax-H3 LoRAs only (minimax-h3 category) — single-stage, one selector per slot.
              </div>
              {generationMode === 'sequence' && (
                <div style={{ marginTop: '4px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                  Scenes without an override use this default stack.
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {(error || sequencePollError) && (
        <div
          style={{
            padding: '12px',
            backgroundColor: 'rgba(239, 68, 68, 0.1)',
            border: '1px solid rgba(239, 68, 68, 0.2)',
            borderRadius: '8px',
            color: '#ef4444',
            marginBottom: '16px',
            fontSize: '0.9rem',
          }}
        >
          {error}
          {error && sequencePollError && <br />}
          {sequencePollError}
        </div>
      )}

      {sequenceJob && (
        <div
          className="grok-card"
          style={{ border: '1px solid var(--border-color)', marginBottom: '16px' }}
        >
          <div className="grok-card-header">
            <div className="grok-card-title" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              {sequenceActive ? (
                <Loader2 size={16} className="animate-spin" />
              ) : sequenceJob.status === 'completed' ? (
                <Check size={16} />
              ) : (
                <Film size={16} />
              )}
              <span>
                Sequence{' '}
                <code style={{ fontSize: '0.75rem' }}>{sequenceJob.sequence_id}</code>
              </span>
            </div>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              {sequenceJob.status}
              {sequenceJob.progress
                ? ` · ${sequenceJob.progress.completed_scenes}/${sequenceJob.progress.total_scenes} scenes`
                : ''}
            </span>
          </div>

          {sequenceSceneIds === null && (
            <p
              style={{
                margin: '10px 0 0',
                padding: '8px 10px',
                borderRadius: '6px',
                backgroundColor: 'rgba(167, 139, 250, 0.12)',
                border: '1px solid rgba(167, 139, 250, 0.3)',
                fontSize: '0.78rem',
                color: 'var(--text-muted)',
              }}
            >
              Restored sequence: reference media is not stored with the sequence. Re-add
              the shared references above or set per-scene media on the matching editor
              scenes (add scenes to match a longer sequence) before regenerating a scene.
              Scenes that originally used their own media are not restored and fall back
              to the shared set.
            </p>
          )}

          {sequenceJob.progress && (
            <div style={{ marginTop: '8px' }}>
              <div
                style={{
                  height: '6px',
                  backgroundColor: 'var(--bg-secondary)',
                  borderRadius: '3px',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    height: '100%',
                    width: `${
                      sequenceJob.status === 'completed'
                        ? 100
                        : Math.round(
                            (100 * sequenceJob.progress.completed_scenes) /
                              Math.max(1, sequenceJob.progress.total_scenes)
                          )
                    }%`,
                    backgroundColor: 'var(--accent-color, #a78bfa)',
                    transition: 'width 0.3s ease',
                  }}
                />
              </div>
              <p style={{ margin: '6px 0 0', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                {Number(sequenceJob.progress.completed_duration_seconds || 0).toFixed(1)}s of{' '}
                {Number(sequenceJob.progress.total_duration_seconds || 0).toFixed(1)}s done ·{' '}
                {sequenceJob.credits_used ?? 0} credits charged
              </p>
              {(() => {
                if (!sequenceActive) return null
                const eta = sequenceJob.eta
                const completedScenes = Number(sequenceJob.progress.completed_scenes ?? 0)
                const totalScenes = Number(sequenceJob.progress.total_scenes ?? completedScenes)
                const etaStyle = {
                  margin: '4px 0 0',
                  fontSize: '0.75rem',
                  color: 'var(--text-muted)',
                }
                if (sequenceJob.status === 'stitching' || eta?.phase === 'stitching') {
                  return (
                    <p style={etaStyle} aria-live="polite">
                      Stitching final video…
                    </p>
                  )
                }
                if (eta?.available) {
                  const remaining = formatRemainingDuration(eta.estimated_remaining_seconds)
                  const scenesRemaining = Number(eta.scenes_remaining ?? 0)
                  const completedSamples = Number(eta.completed_scene_samples ?? 0)
                  const etaClock = formatEtaClock(eta.estimated_completion_at)
                  return (
                    <p
                      style={etaStyle}
                      aria-live="polite"
                      title={
                        completedSamples > 0
                          ? `Estimated from ${completedSamples} completed ${
                              completedSamples === 1 ? 'scene' : 'scenes'
                            }`
                          : undefined
                      }
                    >
                      {remaining
                        ? `~${remaining} remaining for ${scenesRemaining} ${
                            scenesRemaining === 1 ? 'scene' : 'scenes'
                          }`
                        : 'Estimating remaining time…'}
                      {etaClock ? ` · ETA ${etaClock}` : ''}
                    </p>
                  )
                }
                if (completedScenes === 0) {
                  return (
                    <p style={etaStyle} aria-live="polite">
                      Time estimate appears after the first scene finishes.
                    </p>
                  )
                }
                if (completedScenes >= totalScenes) {
                  return (
                    <p style={etaStyle} aria-live="polite">
                      Finalizing sequence…
                    </p>
                  )
                }
                return (
                  <p style={etaStyle} aria-live="polite">
                    Estimating remaining time…
                  </p>
                )
              })()}
            </div>
          )}

          {Array.isArray(sequenceJob.scenes) && sequenceJob.scenes.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', marginTop: '10px' }}>
              {sequenceJob.scenes.map((scene, idx) => {
                const sceneIndex = scene.index ?? idx
                const sceneNumber = sceneIndex + 1
                const isEditing = editingSceneIndex === sceneIndex
                const sceneMediaReferences =
                  sequenceSceneOverrideForIndex(
                    scenes,
                    sequenceSceneIds,
                    sequenceSceneOverrides,
                    sceneIndex
                  ) ?? {
                    images: refImages,
                    videos: refVideos,
                    audios: refAudios,
                  }
                const sceneHasVisualReference =
                  sceneMediaReferences.images.length +
                    sceneMediaReferences.videos.length >
                  0
                return (
                  <div
                    key={sceneIndex}
                    style={{
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '6px',
                      padding: '4px 0',
                    }}
                  >
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '8px',
                        fontSize: '0.78rem',
                      }}
                    >
                      <span style={{ width: '20px', opacity: 0.7 }}>{idx + 1}.</span>
                      <span style={{ fontWeight: 600, minWidth: '58px' }}>
                        {scene.duration_seconds}s ·{' '}
                        {scene.frames ?? h3FramesForDuration(scene.duration_seconds, h3Config)}f
                      </span>
                      <span
                        style={{
                          color:
                            scene.status === 'failed'
                              ? '#ef4444'
                              : scene.status === 'completed'
                                ? '#22c55e'
                                : 'var(--text-muted)',
                        }}
                      >
                        {scene.status}
                      </span>
                      <span
                        style={{
                          flex: 1,
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                          color: 'var(--text-muted)',
                        }}
                        title={scene.prompt}
                      >
                        {scene.prompt}
                      </span>
                      <button
                        type="button"
                        className="btn ghost sm"
                        aria-label={`Edit prompt for scene ${sceneNumber}`}
                        disabled={sequenceActive}
                        onClick={() => openSceneEditor(scene)}
                        style={{ whiteSpace: 'nowrap' }}
                      >
                        Edit prompt
                      </button>
                    </div>
                    {isEditing && (
                      <div
                        style={{
                          display: 'flex',
                          flexDirection: 'column',
                          gap: '6px',
                          padding: '8px',
                          borderRadius: '6px',
                          backgroundColor: 'var(--bg-secondary)',
                          opacity: sequenceActive ? 0.7 : 1,
                        }}
                      >
                        <textarea
                          className="form-textarea"
                          aria-label={`Scene ${sceneNumber} prompt`}
                          value={scenePromptDraft}
                          onChange={(e) => setScenePromptDraft(e.target.value)}
                          rows={2}
                          disabled={sequenceActive}
                          style={{
                            width: '100%',
                            boxSizing: 'border-box',
                            padding: '8px',
                            backgroundColor: '#0f0f0f',
                            border: '1px solid var(--border-color)',
                            borderRadius: '8px',
                            resize: 'vertical',
                            fontSize: '0.82rem',
                          }}
                        />
                        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                          <button
                            type="button"
                            className="btn ghost sm"
                            aria-label={`Regenerate scene ${sceneNumber}`}
                            disabled={
                              sequenceActive ||
                              regeneratingScene ||
                              !scenePromptDraft.trim() ||
                              !sceneHasVisualReference
                            }
                            onClick={() => handleRegenerateScene(scene)}
                            style={{ whiteSpace: 'nowrap' }}
                          >
                            Regenerate scene
                          </button>
                          <button
                            type="button"
                            className="btn ghost sm"
                            aria-label={`Cancel editing scene ${sceneNumber}`}
                            disabled={sequenceActive}
                            onClick={closeSceneEditor}
                            style={{ whiteSpace: 'nowrap' }}
                          >
                            Cancel
                          </button>
                        </div>
                        {!sceneHasVisualReference && (
                          <p
                            style={{
                              margin: '6px 0 0',
                              fontSize: '0.72rem',
                              color: 'var(--text-muted)',
                            }}
                          >
                            Add a reference image or video to regenerate this scene.
                          </p>
                        )}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          )}

          {sequenceJob.error && (
            <div
              style={{
                marginTop: '10px',
                padding: '8px',
                borderRadius: '6px',
                backgroundColor: 'rgba(239, 68, 68, 0.1)',
                color: '#ef4444',
                fontSize: '0.85rem',
              }}
            >
              {sequenceJob.error}
            </div>
          )}

          {sceneRegenerateError && (
            <div
              role="alert"
              style={{
                marginTop: '10px',
                padding: '8px',
                borderRadius: '6px',
                backgroundColor: 'rgba(239, 68, 68, 0.1)',
                color: '#ef4444',
                fontSize: '0.85rem',
              }}
            >
              {sceneRegenerateError}
            </div>
          )}

          {sequenceJob.result && (
            <div style={{ marginTop: '12px' }}>
              <video
                src={sequenceJob.result.signed_url || sequenceJob.result.url}
                controls
                playsInline
                style={{ width: '100%', borderRadius: '8px', backgroundColor: '#000' }}
              />
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '10px',
                  marginTop: '8px',
                  fontSize: '0.8rem',
                }}
              >
                <span style={{ color: 'var(--text-muted)' }}>
                  {sequenceJob.result.scene_count} scenes ·{' '}
                  {Number(sequenceJob.result.duration_seconds || 0).toFixed(1)}s ·{' '}
                  {(Number(sequenceJob.result.size_bytes || 0) / (1024 * 1024)).toFixed(1)} MB
                </span>
                <a
                  href={sequenceJob.result.signed_url || sequenceJob.result.url}
                  download={sequenceJob.result.filename}
                  target="_blank"
                  rel="noreferrer"
                  style={{ marginLeft: 'auto', color: 'var(--accent-color, #a78bfa)' }}
                >
                  Download stitched video
                </a>
              </div>
            </div>
          )}

          {sequenceJob.status === 'completed' && (
            <p style={{ margin: '8px 0 0', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              All scenes completed and stitched. Edit a scene prompt and regenerate that scene, or
              change scenes or references and generate again to start a new sequence.
            </p>
          )}
        </div>
      )}

      {generationMode === 'single' && queued && (
        <div
          style={{
            padding: '12px',
            backgroundColor: 'rgba(34, 197, 94, 0.1)',
            border: '1px solid rgba(34, 197, 94, 0.2)',
            borderRadius: '8px',
            color: '#22c55e',
            marginBottom: '16px',
            fontSize: '0.85rem',
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
          }}
        >
          <Check size={16} />
          <span>
            Job queued ({queued.compute === 'cloud' ? '☁️ cloud' : '🪟 local'}) —{' '}
            {queued.jobId ? <code style={{ fontSize: '0.75rem' }}>{queued.jobId}</code> : 'watch the queue panel for progress'}
          </span>
        </div>
      )}

      {generationMode === 'single' ? (
        <button
          className="primary-btn"
          disabled={!canSubmit}
          onClick={handleSubmit}
          style={{
            height: '48px',
            fontSize: '1rem',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: '8px',
            backgroundColor: '#e5e5e5',
            color: 'black',
          }}
        >
          {busy ? (
            <>
              <Loader2 size={18} className="animate-spin" />
              Queuing...
            </>
          ) : (
            <>
              <Wand2 size={18} />
              Generate Reference Video
            </>
          )}
        </button>
      ) : (
        <button
          className="primary-btn"
          disabled={!canSubmitSequence || !scenes.every((scene) => scene.prompt.trim())}
          onClick={handleSequenceSubmit}
          style={{
            height: '48px',
            fontSize: '1rem',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: '8px',
            backgroundColor: '#e5e5e5',
            color: 'black',
          }}
        >
          {submitting ? (
            <>
              <Loader2 size={18} className="animate-spin" />
              Starting sequence...
            </>
          ) : (
                <>
                  <Wand2 size={18} />
                  Generate Sequence ({scenes.length} scenes ·{' '}
                  {modeIsFree
                    ? modelMode === 'local'
                      ? 'local, no credits'
                      : 'no credits'
                    : `~${estimatedSequenceCredits} credits`})
                </>
          )}
        </button>
      )}

      {busy && generationMode === 'single' && (
        <div className="progress-container">
          <div className="progress-indeterminate"></div>
        </div>
      )}
    </div>
  )
}
