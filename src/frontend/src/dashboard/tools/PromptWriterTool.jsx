import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  AudioLines,
  Brain,
  Check,
  CheckCircle2,
  ChevronDown,
  Clapperboard,
  Copy,
  Film,
  Image as ImageIcon,
  ImagePlay,
  Images,
  Layers,
  Loader2,
  MicVocal,
  Minus,
  Music,
  Pencil,
  PenLine,
  Plus,
  RectangleHorizontal,
  RefreshCw,
  Send,
  Tag,
  Timer,
  Trash2,
  Video,
  Wand2,
} from 'lucide-react'
import { apiFetch, uploadUserMedia } from '../../api'
import { getMediaUrl } from '../../config'
import InfoTooltip from '../../components/InfoTooltip'
import { TOOL_IDS } from '../nav'

const POLL_INTERVAL_MS = 1000
const POLL_TIMEOUT_MS = 30 * 60 * 1000
const REQUEST_TIMEOUT_MS = 30 * 1000
const UPLOAD_TIMEOUT_MS = 5 * 60 * 1000
const PENDING_JOB_STATUSES = ['queued', 'processing']
const MIN_DURATION_S = 1
const FALLBACK_MAX_DURATION_S = 15
const FALLBACK_DURATION_S = 5
const ANALYSIS_LABELS = {
  analysing: 'analysing…',
  analysed: 'analysed',
  not_analysed: 'not analysed',
}

const FAMILY_LABELS = {
  h3_video: 'H3 Video',
  h3_image: 'H3 Image',
  sequence: 'Sequence',
  music3: 'Music 3',
  music: 'Music 3',
}
const FAMILY_ORDER = ['h3_video', 'h3_image', 'sequence', 'music3', 'music']
const FAMILY_ICONS = {
  h3_video: Video,
  h3_image: ImageIcon,
  sequence: Film,
  music3: Music,
  music: Music,
}

const MEDIA_ORDER = ['image', 'video', 'audio']
const MEDIA_CONFIG = {
  image: {
    singular: 'image',
    plural: 'images',
    short: 'img',
    accept: 'image/*',
    uploadType: 'images',
    maxKey: 'max_images',
    tag: 'Picture',
    icon: ImageIcon,
  },
  video: {
    singular: 'video',
    plural: 'videos',
    short: 'vid',
    accept: 'video/*',
    uploadType: 'videos',
    maxKey: 'max_videos',
    tag: 'Video',
    icon: Video,
  },
  audio: {
    singular: 'audio',
    plural: 'audio',
    short: 'aud',
    accept: 'audio/*',
    uploadType: 'audio',
    maxKey: 'max_audios',
    tag: 'Audio',
    icon: Music,
  },
}

// Race a request against a deadline so a stalled modes GET, generate POST or
// response body cannot leave the tool spinning forever (apiFetch has no
// timeout of its own). Invalid/zero overrides fall back to the default.
async function withDeadline(run, timeoutMs, message) {
  const ms =
    Number.isFinite(Number(timeoutMs)) && Number(timeoutMs) > 0
      ? Number(timeoutMs)
      : REQUEST_TIMEOUT_MS
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), ms)
  try {
    return await run(controller.signal)
  } catch (error) {
    if (error?.name === 'AbortError') throw new Error(message)
    throw error
  } finally {
    clearTimeout(timer)
  }
}

const ROLE_OPTIONS = [
  { value: '', label: 'No role', description: 'No specific role — general context' },
  { value: 'subject', label: 'Subject', description: 'Who or what appears: person, character, object or clothes' },
  { value: 'setting', label: 'Setting', description: 'Environment, background and lighting' },
  { value: 'motion', label: 'Motion', description: 'Movement, action or pacing to borrow' },
  { value: 'camera', label: 'Camera', description: 'Camera move, framing or shot style' },
  { value: 'style', label: 'Style', description: 'Look, colour grade or rendering style' },
  { value: 'sound', label: 'Sound', description: 'What the audio reference contributes (context only)' },
]

const MODE_ICON_RULES = [
  { match: 'music3_lyrics', icon: MicVocal },
  { match: 'music', icon: Music },
  { match: 'sequence', icon: Clapperboard },
  { match: 'image_edit', icon: Pencil },
  { match: 'image', icon: ImageIcon },
  { match: 'fl2va', icon: Images },
  { match: 'i2va', icon: ImagePlay },
  { match: 'reference', icon: Layers },
  { match: 'audio', icon: AudioLines },
  { match: 'video', icon: Video },
]

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

function normalizeFamily(family) {
  return String(family || '')
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '_')
}

function familyLabel(key) {
  if (!key) return 'Other modes'
  if (FAMILY_LABELS[key]) return FAMILY_LABELS[key]
  return key
    .split('_')
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

async function readErrorDetail(res, fallback) {
  try {
    const data = await res.json()
    if (typeof data?.detail === 'string') return data.detail
    if (Array.isArray(data?.detail)) {
      const first = data.detail.find((item) => item && typeof item.msg === 'string')
      return first ? first.msg : JSON.stringify(data.detail)
    }
    if (data?.detail && typeof data.detail === 'object') {
      if (typeof data.detail.error === 'string') return data.detail.error
      return JSON.stringify(data.detail)
    }
    if (typeof data?.error === 'string') return data.error
    if (typeof data?.message === 'string') return data.message
  } catch {
    // Error body was not JSON; use the fallback below.
  }
  return fallback
}

function clampDuration(value, maxDuration) {
  const numeric = Number(value)
  const safeMax = Number.isFinite(maxDuration) && maxDuration > 0 ? maxDuration : FALLBACK_MAX_DURATION_S
  if (!Number.isFinite(numeric)) return Math.min(FALLBACK_DURATION_S, safeMax)
  return Math.min(Math.max(MIN_DURATION_S, Math.round(numeric)), safeMax)
}

function modeIcon(mode) {
  const key = `${mode?.id || ''} ${mode?.label || ''}`.toLowerCase()
  for (const rule of MODE_ICON_RULES) {
    if (key.includes(rule.match)) return rule.icon
  }
  return FAMILY_ICONS[normalizeFamily(mode?.family)] || PenLine
}

function modeTooltip(mode) {
  const parts = [mode.label || mode.id]
  if (mode.requires_images) parts.push('requires an image')
  const limits = []
  for (const kind of MEDIA_ORDER) {
    const raw = Number(mode[MEDIA_CONFIG[kind].maxKey])
    if (Number.isFinite(raw) && raw > 0) limits.push(`${raw} ${MEDIA_CONFIG[kind].short}`)
  }
  if (limits.length) parts.push(`refs: ${limits.join(', ')}`)
  if (mode.supports_duration) parts.push('duration')
  if (mode.supports_aspect) parts.push('aspect ratio')
  return parts.join(' · ')
}

function roleDescription(role) {
  return ROLE_OPTIONS.find((option) => option.value === role)?.description || ROLE_OPTIONS[0].description
}

function ratioBoxStyle(ratio) {
  const [width, height] = String(ratio).split(':').map(Number)
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return { width: '12px', height: '12px' }
  }
  const scale = 16 / Math.max(width, height)
  return {
    width: `${Math.max(6, Math.round(width * scale))}px`,
    height: `${Math.max(6, Math.round(height * scale))}px`,
  }
}

function analysisTitle(entry) {
  if (!entry || entry.status === 'not_analysed') {
    return 'Not analysed — image and video references are analysed by Guardian vision when you generate.'
  }
  if (entry.status === 'analysing') {
    return 'Guardian vision is analysing this reference…'
  }
  if (entry.status === 'analysed') {
    return entry.analysis
      ? `Guardian vision analysis: ${entry.analysis}`
      : 'Analysed by Guardian vision.'
  }
  return ''
}

/**
 * H3 Prompt Writer — mode-driven prompt generation for H3 video/image,
 * sequence and Music 3, with reference media uploads and an editable result.
 *
 * API contract (backend routes owned by the prompt-writer backend PR):
 *   GET  /v2/prompt-writer/modes
 *   POST /v2/prompt-writer/generate
 *   GET  /llm-job/{job_id}
 */
export default function PromptWriterTool({
  onSendToTool,
  pollIntervalMs = POLL_INTERVAL_MS,
  pollTimeoutMs = POLL_TIMEOUT_MS,
  requestTimeoutMs = REQUEST_TIMEOUT_MS,
  uploadTimeoutMs = UPLOAD_TIMEOUT_MS,
}) {
  const mountedRef = useRef(true)
  const copyTimerRef = useRef(null)
  const pollAbortRef = useRef(null)
  const refIdRef = useRef(0)
  const objectUrlsRef = useRef(new Set())
  const briefRef = useRef(null)

  const [config, setConfig] = useState({
    maxDuration: FALLBACK_MAX_DURATION_S,
    aspectRatios: [],
    models: [],
    defaultModel: '',
  })
  const [modes, setModes] = useState([])
  const [modesLoading, setModesLoading] = useState(true)
  const [modesError, setModesError] = useState(null)
  const [modeId, setModeId] = useState('')
  const [brief, setBrief] = useState('')
  const [duration, setDuration] = useState(FALLBACK_DURATION_S)
  const [aspect, setAspect] = useState('')
  const [refs, setRefs] = useState([])
  const [model, setModel] = useState('')
  const [refineInstruction, setRefineInstruction] = useState('')
  const [loading, setLoading] = useState(false)
  const [queuePosition, setQueuePosition] = useState(null)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)
  const [analysisByRef, setAnalysisByRef] = useState({})
  const [promptText, setPromptText] = useState('')
  const [negativeText, setNegativeText] = useState('')
  const [copied, setCopied] = useState(false)
  const [sendMenuOpen, setSendMenuOpen] = useState(false)
  const sendMenuRef = useRef(null)

  useEffect(() => {
    if (!sendMenuOpen) return undefined
    const handlePointerDown = (event) => {
      if (sendMenuRef.current?.contains(event.target)) return
      setSendMenuOpen(false)
    }
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') setSendMenuOpen(false)
    }
    document.addEventListener('pointerdown', handlePointerDown)
    document.addEventListener('keydown', handleKeyDown)
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown)
      document.removeEventListener('keydown', handleKeyDown)
    }
  }, [sendMenuOpen])

  useEffect(() => {
    mountedRef.current = true
    const objectUrls = objectUrlsRef.current
    return () => {
      mountedRef.current = false
      if (pollAbortRef.current) {
        pollAbortRef.current.abort()
        pollAbortRef.current = null
      }
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
      for (const url of objectUrls) {
        if (typeof URL.revokeObjectURL === 'function') URL.revokeObjectURL(url)
      }
      objectUrls.clear()
    }
  }, [])

  const autoGrowBrief = useCallback(() => {
    const el = briefRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(Math.max(el.scrollHeight, 64), 220)}px`
  }, [])

  useEffect(() => {
    autoGrowBrief()
  }, [brief, autoGrowBrief])

  const loadModes = useCallback(async () => {
    setModesLoading(true)
    setModesError(null)
    try {
      const data = await withDeadline(
        async (signal) => {
          const res = await apiFetch('/v2/prompt-writer/modes', { signal })
          if (!res.ok) {
            const detail = await readErrorDetail(res, '')
            throw new Error(
              detail
                ? `Could not load the H3 Prompt Writer modes: ${detail}`
                : 'Could not load the H3 Prompt Writer modes.'
            )
          }
          return res.json()
        },
        requestTimeoutMs,
        'Could not load the H3 Prompt Writer modes: the request timed out.'
      )
      const list = Array.isArray(data?.modes) ? data.modes.filter((mode) => mode && mode.id) : []
      if (!list.length) {
        throw new Error('No H3 Prompt Writer modes are configured on the backend.')
      }

      const aspects = Array.isArray(data.aspect_ratios) ? data.aspect_ratios.filter(Boolean) : []
      const rawMax = Number(data.max_duration_s)
      const maxDuration = Number.isFinite(rawMax) && rawMax > 0 ? rawMax : FALLBACK_MAX_DURATION_S
      const rawDefault = Number(data.default_duration_s)
      const defaultDuration = clampDuration(
        Number.isFinite(rawDefault) && rawDefault > 0 ? rawDefault : FALLBACK_DURATION_S,
        maxDuration
      )
      const modelList = Array.isArray(data.models)
        ? data.models.filter((entry) => entry && entry.id)
        : []
      const defaultModel = modelList.length ? (data.default_model || modelList[0].id) : ''

      if (!mountedRef.current) return
      setConfig({ maxDuration, aspectRatios: aspects, models: modelList, defaultModel })
      setModes(list)
      setModeId(list[0].id)
      setDuration(defaultDuration)
      setAspect(aspects[0] || '')
      setModel(defaultModel)
    } catch (err) {
      if (!mountedRef.current) return
      const message = err?.message || ''
      setModesError(
        message.startsWith('Could not load') || message.startsWith('No H3 Prompt Writer')
          ? message
          : `Could not load the H3 Prompt Writer modes. ${message || 'Check the backend connection and try again.'}`
      )
    } finally {
      if (mountedRef.current) setModesLoading(false)
    }
  }, [requestTimeoutMs])

  useEffect(() => {
    loadModes()
  }, [loadModes])

  const currentMode = useMemo(
    () => modes.find((mode) => mode.id === modeId) || null,
    [modes, modeId]
  )

  const modeGroups = useMemo(() => {
    const groups = new Map()
    for (const mode of modes) {
      const key = normalizeFamily(mode.family) || 'other'
      if (!groups.has(key)) {
        groups.set(key, { id: key, label: familyLabel(key), modes: [] })
      }
      groups.get(key).modes.push(mode)
    }
    const list = [...groups.values()]
    const orderOf = (group) => {
      const index = FAMILY_ORDER.indexOf(group.id)
      return index === -1 ? Number.MAX_SAFE_INTEGER : index
    }
    return list
      .map((group, index) => ({ group, index }))
      .sort((a, b) => orderOf(a.group) - orderOf(b.group) || a.index - b.index)
      .map(({ group }) => group)
  }, [modes])

  const supportsDuration = Boolean(currentMode?.supports_duration)
  const supportsAspect = Boolean(currentMode?.supports_aspect)

  // Mode-driven reference limits and validation. References that the selected
  // mode does not accept are kept (so switching back restores them) but are
  // never sent in the request.
  const media = useMemo(() => {
    const maxByKind = {}
    for (const kind of MEDIA_ORDER) {
      const raw = currentMode ? currentMode[MEDIA_CONFIG[kind].maxKey] : 0
      const value = Number(raw)
      maxByKind[kind] = Number.isFinite(value) && value > 0 ? value : 0
    }
    const rawTotal = currentMode ? Number(currentMode.max_total) : 0
    const totalMax = Number.isFinite(rawTotal) && rawTotal > 0 ? rawTotal : null

    const counts = { image: 0, video: 0, audio: 0 }
    let acceptedTotal = 0
    for (const ref of refs) {
      if (counts[ref.kind] !== undefined) counts[ref.kind] += 1
      if (maxByKind[ref.kind] > 0) acceptedTotal += 1
    }

    const acceptedKinds = MEDIA_ORDER.filter((kind) => maxByKind[kind] > 0)
    let limitProblem = null
    for (const kind of acceptedKinds) {
      if (counts[kind] > maxByKind[kind]) {
        const excess = counts[kind] - maxByKind[kind]
        const noun =
          maxByKind[kind] === 1 ? MEDIA_CONFIG[kind].singular : MEDIA_CONFIG[kind].plural
        limitProblem = `${currentMode?.label || 'This mode'} allows at most ${maxByKind[kind]} ${noun}. Remove ${excess} to continue.`
        break
      }
    }
    if (!limitProblem && totalMax !== null && acceptedTotal > totalMax) {
      limitProblem = `${currentMode?.label || 'This mode'} allows at most ${totalMax} ${totalMax === 1 ? 'reference' : 'references'} in total. Remove ${acceptedTotal - totalMax} to continue.`
    }

    const uploadingAccepted = refs.some(
      (ref) => maxByKind[ref.kind] > 0 && ref.status === 'uploading'
    )
    const readyImages = refs.some(
      (ref) => ref.kind === 'image' && ref.status === 'ready' && maxByKind.image > 0
    )
    const acceptedRefs = refs.filter((ref) => maxByKind[ref.kind] > 0)

    return {
      maxByKind,
      totalMax,
      counts,
      acceptedTotal,
      acceptedKinds,
      acceptedRefs,
      limitProblem,
      uploadingAccepted,
      readyImages,
      acceptsMedia: acceptedKinds.length > 0 || Boolean(currentMode?.requires_images),
    }
  }, [currentMode, refs])

  const tagMap = useMemo(() => {
    const counters = { image: 0, video: 0, audio: 0 }
    const map = {}
    for (const ref of refs) {
      counters[ref.kind] += 1
      map[ref.id] = `<${MEDIA_CONFIG[ref.kind].tag} ${counters[ref.kind]}>`
    }
    return map
  }, [refs])

  const sendTargets = useMemo(() => {
    const key = `${normalizeFamily(currentMode?.family)} ${currentMode?.id || ''}`.toLowerCase()
    if (key.includes('music') || key.includes('audio')) return []
    if (key.includes('image')) return [{ id: TOOL_IDS.TEXT_TO_IMAGE, label: 'Text to Image' }]
    if (key.includes('video') || key.includes('sequence')) {
      return [{ id: TOOL_IDS.TEXT_TO_VIDEO, label: 'Text to Video' }]
    }
    return [
      { id: TOOL_IDS.TEXT_TO_VIDEO, label: 'Text to Video' },
      { id: TOOL_IDS.TEXT_TO_IMAGE, label: 'Text to Image' },
    ]
  }, [currentMode])

  function handleSelectMode(nextId) {
    if (loading || nextId === modeId) return
    const next = modes.find((mode) => mode.id === nextId)
    if (!next) return
    setModeId(nextId)
    setError(null)
    setSendMenuOpen(false)
    setCopied(false)
    setResult(null)
    setPromptText('')
    setNegativeText('')
    if (next.supports_duration) {
      setDuration((previous) => clampDuration(previous, config.maxDuration))
    }
    if (next.supports_aspect && config.aspectRatios.length && !config.aspectRatios.includes(aspect)) {
      setAspect(config.aspectRatios[0])
    }
  }

  function updateReference(id, patch) {
    setRefs((previous) => previous.map((ref) => (ref.id === id ? { ...ref, ...patch } : ref)))
  }

  function removeReference(id) {
    const target = refs.find((ref) => ref.id === id)
    if (target?.localPreview) {
      if (typeof URL.revokeObjectURL === 'function') URL.revokeObjectURL(target.localPreview)
      objectUrlsRef.current.delete(target.localPreview)
    }
    setRefs((previous) => previous.filter((ref) => ref.id !== id))
  }

  function moveReference(id, direction) {
    setRefs((previous) => {
      const index = previous.findIndex((ref) => ref.id === id)
      if (index === -1) return previous
      const nextIndex = index + direction
      if (nextIndex < 0 || nextIndex >= previous.length) return previous
      const next = [...previous]
      const [item] = next.splice(index, 1)
      next.splice(nextIndex, 0, item)
      return next
    })
  }

  async function uploadReference(kind, file) {
    const meta = MEDIA_CONFIG[kind]
    const id = `ref-${++refIdRef.current}`
    let localPreview = null
    if (kind === 'image' && typeof URL.createObjectURL === 'function') {
      try {
        localPreview = URL.createObjectURL(file)
        objectUrlsRef.current.add(localPreview)
      } catch {
        localPreview = null
      }
    }
    setRefs((previous) => [
      ...previous,
      {
        id,
        kind,
        name: file.name || `${meta.singular} reference`,
        role: '',
        url: '',
        status: 'uploading',
        progress: 0,
        localPreview,
      },
    ])
    let uploadTimer
    try {
      const timeout =
        Number.isFinite(Number(uploadTimeoutMs)) && Number(uploadTimeoutMs) > 0
          ? Number(uploadTimeoutMs)
          : UPLOAD_TIMEOUT_MS
      // uploadUserMedia uses XMLHttpRequest without a timeout/abort hook, so a
      // stalled upload is abandoned at the deadline and routed through the
      // catch path (which removes the card and revokes the preview).
      const data = await Promise.race([
        uploadUserMedia(meta.uploadType, file, (progress) => {
          if (!mountedRef.current) return
          setRefs((previous) =>
            previous.map((ref) => (ref.id === id ? { ...ref, progress } : ref))
          )
        }),
        new Promise((_, reject) => {
          uploadTimer = setTimeout(
            () => reject(new Error('the upload timed out')),
            timeout
          )
        }),
      ])
      if (!data || typeof data.url !== 'string' || !data.url) {
        throw new Error('upload did not return a media URL')
      }
      if (!mountedRef.current) return
      setRefs((previous) =>
        previous.map((ref) =>
          ref.id === id
            ? {
                ...ref,
                status: 'ready',
                url: data.url,
                name: data.filename || ref.name,
                progress: 100,
              }
            : ref
        )
      )
    } catch (err) {
      if (!mountedRef.current) return
      setRefs((previous) => previous.filter((ref) => ref.id !== id))
      if (localPreview) {
        if (typeof URL.revokeObjectURL === 'function') URL.revokeObjectURL(localPreview)
        objectUrlsRef.current.delete(localPreview)
      }
      setError(`Could not upload ${file.name || 'the file'}: ${err?.message || 'upload failed'}`)
    } finally {
      clearTimeout(uploadTimer)
    }
  }

  async function handleAddFiles(kind, fileList) {
    const files = Array.from(fileList || []).filter(Boolean)
    if (!files.length || loading || !currentMode) return
    if (media.uploadingAccepted) {
      setError('Wait for the reference uploads to finish.')
      return
    }
    setError(null)
    const meta = MEDIA_CONFIG[kind]
    const remainingKind = Math.max(0, media.maxByKind[kind] - media.counts[kind])
    const remainingTotal =
      media.totalMax === null ? Infinity : Math.max(0, media.totalMax - media.acceptedTotal)
    const capacity = Math.max(0, Math.min(remainingKind, remainingTotal))
    if (capacity <= 0) {
      setError(`${currentMode.label} does not accept more ${meta.plural}.`)
      return
    }
    const toUpload = files.slice(0, capacity)
    if (files.length > capacity) {
      setError(
        `Only ${capacity} more ${capacity === 1 ? meta.singular : meta.plural} fit in ${currentMode.label}; ${files.length - capacity} ${files.length - capacity === 1 ? 'was' : 'were'} not added.`
      )
    }
    for (const file of toUpload) {
      await uploadReference(kind, file)
    }
  }

  function buildReferences(refsToSend) {
    return refsToSend.map((ref) => ({
      kind: ref.kind,
      url: ref.url,
      role: ref.role || null,
      name: ref.name?.trim() ? ref.name.trim() : null,
    }))
  }

  function validationProblem(isRefine) {
    if (!currentMode) return 'Choose a writing mode.'
    if (!brief.trim()) return 'Describe what you want in the creative brief.'
    if (media.limitProblem) return media.limitProblem
    if (media.uploadingAccepted) return 'Wait for the reference uploads to finish.'
    if (currentMode.requires_images && !media.readyImages) {
      return `${currentMode.label} needs at least one image reference.`
    }
    if (isRefine) {
      if (!result) return 'Generate a prompt before refining it.'
      if (!promptText.trim()) return 'There is no prompt to refine.'
      if (!refineInstruction.trim()) return 'Enter a refine instruction above first.'
    }
    return null
  }

  async function handleGenerate(isRefine = false) {
    if (loading) return
    const problem = validationProblem(isRefine)
    if (problem) {
      // The reference-limit warning is already rendered inline; avoid a
      // duplicate alert for the same message.
      if (problem !== media.limitProblem) setError(problem)
      return
    }
    setError(null)
    setLoading(true)
    setQueuePosition(null)
    setCopied(false)
    setSendMenuOpen(false)

    const sentRefs = media.acceptedRefs.filter((ref) => ref.status === 'ready' && ref.url)
    const visualSentRefs = sentRefs.filter((ref) => ref.kind !== 'audio')
    const previousAnalysis = analysisByRef
    const pendingAnalysis = {}
    for (const ref of visualSentRefs) {
      pendingAnalysis[ref.id] = { status: 'analysing', analysis: null }
    }
    setAnalysisByRef(pendingAnalysis)

    try {
      const payload = {
        mode: currentMode.id,
        brief: brief.trim(),
        duration_s: supportsDuration ? duration : null,
        aspect_ratio: supportsAspect && aspect ? aspect : null,
        references: buildReferences(sentRefs),
        model: model || null,
        refine_instruction: isRefine ? refineInstruction.trim() : null,
        base_prompt: isRefine ? promptText.trim() : null,
      }
      const data = await withDeadline(
        async (signal) => {
          const res = await apiFetch('/v2/prompt-writer/generate', {
            method: 'POST',
            body: JSON.stringify(payload),
            signal,
          })
          if (!res.ok) {
            throw new Error(
              (await readErrorDetail(res, '')) || 'Could not start prompt generation.'
            )
          }
          return res.json()
        },
        requestTimeoutMs,
        'Prompt generation timed out while starting the job. Try again.'
      )
      if (!data?.job_id) throw new Error('Prompt generation did not return a job id.')
      if (typeof data.queue_position === 'number') setQueuePosition(data.queue_position)

      const interval =
        Number.isFinite(Number(pollIntervalMs)) && Number(pollIntervalMs) > 0
          ? Number(pollIntervalMs)
          : POLL_INTERVAL_MS
      const timeout =
        Number.isFinite(Number(pollTimeoutMs)) && Number(pollTimeoutMs) > 0
          ? Number(pollTimeoutMs)
          : POLL_TIMEOUT_MS
      const maxPolls = Math.max(1, Math.ceil(timeout / Math.max(interval, 1)))
      const deadline = Date.now() + timeout
      let polls = 0
      let finalResult = null
      while (mountedRef.current) {
        const remaining = Math.max(1, deadline - Date.now())
        const pollController = new AbortController()
        pollAbortRef.current = pollController
        const pollTimer = setTimeout(() => pollController.abort(), remaining)
        let job
        try {
          const pollRes = await apiFetch(`/llm-job/${data.job_id}`, {
            signal: pollController.signal,
          })
          if (!pollRes.ok) {
            throw new Error(
              (await readErrorDetail(pollRes, '')) || 'Could not read the prompt job.'
            )
          }
          // Keep the deadline armed through the body read: apiFetch returns an
          // unread Response, so a stalled JSON body would otherwise hang here.
          job = await pollRes.json()
        } catch (error) {
          if (error?.name === 'AbortError') {
            throw new Error('Prompt generation timed out while waiting for the job. Try again.')
          }
          throw error
        } finally {
          clearTimeout(pollTimer)
          if (pollAbortRef.current === pollController) pollAbortRef.current = null
        }
        if (!mountedRef.current) return
        polls += 1
        if (job.status === 'completed') {
          finalResult = job.result || {}
          break
        }
        if (job.status === 'failed') {
          throw new Error(job.error || 'Prompt generation failed.')
        }
        if (!PENDING_JOB_STATUSES.includes(job.status)) {
          throw new Error(
            job.error || `Prompt generation failed (${job.status || 'unknown status'}).`
          )
        }
        if (typeof job.queue_position === 'number') setQueuePosition(job.queue_position)
        if (Date.now() >= deadline || polls >= maxPolls) {
          throw new Error('Prompt generation timed out while waiting for the job. Try again.')
        }
        await sleep(interval)
      }
      if (!mountedRef.current) return

      // The backend returns one record per sent reference with its request tag
      // (<Picture N>/<Video N>) and url. Match records by that tag (counting
      // per kind in sent order, as the backend tags them), falling back to the
      // url, so a missing or reordered record can never shift another
      // reference's analysis onto a card.
      const recordsByKind = { image: [], video: [] }
      if (Array.isArray(finalResult.reference_analyses)) {
        for (const record of finalResult.reference_analyses) {
          if (record && (record.kind === 'image' || record.kind === 'video')) {
            recordsByKind[record.kind].push(record)
          }
        }
      }
      const completedAnalysis = {}
      const sentCounters = { image: 0, video: 0 }
      const usedRecords = new Set()
      for (const ref of visualSentRefs) {
        sentCounters[ref.kind] += 1
        const tag = `<${MEDIA_CONFIG[ref.kind].tag} ${sentCounters[ref.kind]}>`
        const candidates = recordsByKind[ref.kind]
        const record =
          candidates.find((entry) => entry.reference === tag) ||
          candidates.find(
            (entry) => !usedRecords.has(entry) && entry.url && entry.url === ref.url
          )
        if (record) usedRecords.add(record)
        const analyzed = Boolean(record?.analyzed)
        completedAnalysis[ref.id] = {
          status: analyzed ? 'analysed' : 'not_analysed',
          analysis:
            analyzed && typeof record.analysis === 'string' && record.analysis.trim()
              ? record.analysis.trim()
              : null,
        }
      }
      setAnalysisByRef(completedAnalysis)

      const prompt = typeof finalResult.prompt === 'string' ? finalResult.prompt : ''
      const negative = typeof finalResult.negative_prompt === 'string' ? finalResult.negative_prompt : ''
      setResult({ ...finalResult, prompt, negative_prompt: negative })
      setPromptText(prompt)
      setNegativeText(negative)
      if (!prompt.trim()) setError('The prompt writer returned an empty prompt. Try again.')
    } catch (err) {
      if (mountedRef.current) {
        setError(err?.message || 'Prompt generation failed.')
        setAnalysisByRef(previousAnalysis)
      }
    } finally {
      if (mountedRef.current) {
        setLoading(false)
        setQueuePosition(null)
      }
    }
  }

  async function handleCopy() {
    if (!promptText.trim()) return
    try {
      await navigator.clipboard.writeText(promptText)
      setCopied(true)
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
      copyTimerRef.current = setTimeout(() => {
        if (mountedRef.current) setCopied(false)
      }, 1800)
    } catch {
      setError('Could not copy the prompt to the clipboard.')
    }
  }

  function handleSend(toolId) {
    if (!onSendToTool || !promptText.trim() || loading) return
    const workflow = { positive: promptText.trim() }
    if (negativeText.trim()) workflow.negative = negativeText.trim()
    onSendToTool(toolId, {
      item: {
        filename: `prompt-writer-${currentMode?.id || 'prompt'}.txt`,
        type: 'text',
      },
      workflow,
    })
    setSendMenuOpen(false)
  }

  if (modesLoading && modes.length === 0) {
    return (
      <div className="tool-container">
        <div className="grok-card pw-state" role="status">
          <Loader2 size={18} className="pw-spin" />
          <span>Loading H3 Prompt Writer modes…</span>
        </div>
        <style>{PW_STYLES}</style>
      </div>
    )
  }

  if (modesError && modes.length === 0) {
    return (
      <div className="tool-container">
        <div className="grok-card pw-state" role="alert">
          <AlertCircle size={18} />
          <div className="pw-state-body">
            <p>{modesError}</p>
            <button type="button" className="pw-action-btn" onClick={loadModes}>
              <RefreshCw size={14} />
              Retry
            </button>
          </div>
        </div>
        <style>{PW_STYLES}</style>
      </div>
    )
  }

  if (!currentMode) {
    return (
      <div className="tool-container">
        <div className="grok-card pw-state">
          <div className="pw-state-body">
            <p>No writing modes are available.</p>
            <button type="button" className="pw-action-btn" onClick={loadModes}>
              <RefreshCw size={14} />
              Reload modes
            </button>
          </div>
        </div>
        <style>{PW_STYLES}</style>
      </div>
    )
  }

  return (
    <div className="tool-container pw-tool">
      <div className="pw-intro">
        <span className="pw-intro-title">
          <PenLine size={14} aria-hidden="true" />
          <span>{currentMode.label}</span>
        </span>
        <InfoTooltip
          size={13}
          width={260}
          text="Pick a writing mode, describe the brief and add reference media. Prompts are generated through Oelala's Guardian gateway, then you can edit, refine, copy and send them to a generation tool."
        />
      </div>

      <div className="grok-card pw-card">
        <div className="grok-card-header">
          <div className="grok-card-title">Writing mode</div>
        </div>
        <div className="pw-mode-groups">
          {modeGroups.map((group) => (
            <div key={group.id} className="pw-mode-group" role="group" aria-label={group.label}>
              <div className="pw-mode-group-title">{group.label}</div>
              <div className="pw-mode-grid">
                {group.modes.map((mode) => {
                  const ModeIcon = modeIcon(mode)
                  return (
                    <button
                      key={mode.id}
                      type="button"
                      className={`pw-mode-btn${mode.id === modeId ? ' active' : ''}`}
                      aria-label={mode.label || mode.id}
                      title={modeTooltip(mode)}
                      aria-pressed={mode.id === modeId}
                      onClick={() => handleSelectMode(mode.id)}
                      disabled={loading}
                    >
                      <ModeIcon size={15} aria-hidden="true" />
                    </button>
                  )
                })}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="grok-card pw-card">
        <div className="grok-card-header">
          <label className="grok-card-title" htmlFor="pw-brief">
            Creative brief
          </label>
        </div>
        <textarea
          id="pw-brief"
          ref={briefRef}
          className="form-textarea pw-brief"
          placeholder="Describe the scene, characters, action, camera and sound…"
          value={brief}
          onChange={(event) => setBrief(event.target.value)}
          rows={2}
          title="Describe what you want to see and hear. The prompt writer turns this into a structured H3 prompt."
          disabled={loading}
        />
      </div>

      {(supportsDuration || (supportsAspect && config.aspectRatios.length > 0)) && (
        <div className="grok-card pw-card">
          <div className="grok-card-header">
            <div className="grok-card-title">Format</div>
          </div>

          {supportsDuration && (
            <div className="pw-row">
              <div className="pw-row-head">
                <label htmlFor="pw-duration" className="pw-row-label">
                  <Timer size={13} aria-hidden="true" />
                  Duration
                </label>
                <span className="pw-field-value" title="Duration in seconds">
                  {duration}s
                </span>
              </div>
              <div className="pw-duration-controls">
                <button
                  type="button"
                  className="pw-icon-btn"
                  aria-label="Decrease duration"
                  title="Decrease duration"
                  onClick={() =>
                    setDuration((previous) => clampDuration(previous - 1, config.maxDuration))
                  }
                  disabled={loading || duration <= MIN_DURATION_S}
                >
                  <Minus size={13} aria-hidden="true" />
                </button>
                <input
                  id="pw-duration"
                  type="range"
                  className="form-range pw-duration-slider"
                  min={MIN_DURATION_S}
                  max={config.maxDuration}
                  step={1}
                  value={duration}
                  title={`Duration: ${duration}s (${MIN_DURATION_S}–${config.maxDuration}s)`}
                  onChange={(event) =>
                    setDuration(clampDuration(event.target.value, config.maxDuration))
                  }
                  disabled={loading}
                />
                <button
                  type="button"
                  className="pw-icon-btn"
                  aria-label="Increase duration"
                  title="Increase duration"
                  onClick={() =>
                    setDuration((previous) => clampDuration(previous + 1, config.maxDuration))
                  }
                  disabled={loading || duration >= config.maxDuration}
                >
                  <Plus size={13} aria-hidden="true" />
                </button>
              </div>
            </div>
          )}

          {supportsAspect && config.aspectRatios.length > 0 && (
            <div className="pw-row">
              <div className="pw-row-head">
                <span id="pw-aspect-label" className="pw-row-label">
                  <RectangleHorizontal size={13} aria-hidden="true" />
                  Aspect ratio
                </span>
                <span className="pw-field-value" title="Selected aspect ratio">
                  {aspect}
                </span>
              </div>
              <div className="pw-icon-row" role="group" aria-labelledby="pw-aspect-label">
                {config.aspectRatios.map((ratio) => (
                  <button
                    key={ratio}
                    type="button"
                    className={`pw-ratio-btn${aspect === ratio ? ' active' : ''}`}
                    aria-label={ratio}
                    title={`Aspect ratio ${ratio}`}
                    aria-pressed={aspect === ratio}
                    onClick={() => setAspect(ratio)}
                    disabled={loading}
                  >
                    <span
                      className="pw-ratio-icon"
                      style={ratioBoxStyle(ratio)}
                      aria-hidden="true"
                    />
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {(media.acceptsMedia || refs.length > 0) && (
        <div className="grok-card pw-card">
          <div className="grok-card-header">
            <div className="grok-card-title pw-title-with-info">
              Reference media
              <InfoTooltip
                size={13}
                width={250}
                text="Images and videos are analysed for this request via Guardian vision. Audio stays declared context only — not analysed. Reference tags (<Picture N>, <Video N>, <Audio N>) follow the order below."
              />
            </div>
            {media.acceptedKinds.length > 0 && (
              <span className="pw-counts">
                {media.acceptedKinds
                  .map(
                    (kind) =>
                      `${media.counts[kind]}/${media.maxByKind[kind]} ${MEDIA_CONFIG[kind].short}`
                  )
                  .join(' · ')}
                {media.totalMax !== null
                  ? ` · ${media.acceptedTotal}/${media.totalMax} refs`
                  : ''}
              </span>
            )}
          </div>

          {currentMode.requires_images && (
            <p className="pw-hint pw-required">This mode requires at least one image reference.</p>
          )}

          {media.acceptedKinds.length > 0 ? (
            <div className="pw-add-row">
              {media.acceptedKinds.map((kind) => {
                const meta = MEDIA_CONFIG[kind]
                const Icon = meta.icon
                const remainingKind = Math.max(0, media.maxByKind[kind] - media.counts[kind])
                const remainingTotal =
                  media.totalMax === null
                    ? Infinity
                    : Math.max(0, media.totalMax - media.acceptedTotal)
                const atCapacity =
                  loading || media.uploadingAccepted || remainingKind <= 0 || remainingTotal <= 0
                return (
                  <label
                    key={kind}
                    className={`pw-add-btn${atCapacity ? ' disabled' : ''}`}
                    htmlFor={`pw-file-${kind}`}
                    title={
                      atCapacity
                        ? `No more ${meta.plural} fit in ${currentMode.label}`
                        : `Add ${meta.plural} (${remainingKind} left${
                            media.totalMax !== null ? `, ${remainingTotal} slots` : ''
                          })`
                    }
                  >
                    <Icon size={15} aria-hidden="true" />
                    <span className="pw-sr-only">Add {meta.plural}</span>
                    <input
                      id={`pw-file-${kind}`}
                      className="pw-file-input"
                      type="file"
                      accept={meta.accept}
                      multiple
                      aria-label={`Add ${meta.plural}`}
                      onChange={(event) => {
                        const files = event.target.files
                        handleAddFiles(kind, files)
                        event.target.value = ''
                      }}
                      disabled={atCapacity}
                    />
                  </label>
                )
              })}
            </div>
          ) : (
            refs.length > 0 && (
              <p className="pw-hint">Not used in this mode; saved for modes that accept references.</p>
            )
          )}

          {refs.length > 0 && (
            <ul className="pw-ref-list">
              {refs.map((ref, index) => {
                const meta = MEDIA_CONFIG[ref.kind]
                const Icon = meta.icon
                const tag = tagMap[ref.id]
                const unused = media.maxByKind[ref.kind] <= 0
                const analysis = analysisByRef[ref.id] || null
                return (
                  <li key={ref.id} className={`pw-ref-row${unused ? ' unused' : ''}`}>
                    <div className="pw-ref-preview">
                      {ref.kind === 'image' && (ref.url || ref.localPreview) ? (
                        <img
                          src={ref.url ? getMediaUrl(ref.url) : ref.localPreview}
                          alt={ref.name || 'Image reference'}
                          title={ref.name || 'Image reference'}
                        />
                      ) : (
                        <Icon size={15} aria-hidden="true" />
                      )}
                    </div>
                    <div className="pw-ref-body">
                      <div className="pw-ref-top">
                        <span className="pw-ref-tag">{tag}</span>
                        {ref.status === 'uploading' ? (
                          <span className="pw-ref-uploading" role="status">
                            <Loader2 size={11} className="pw-spin" aria-hidden="true" />
                            Uploading {ref.progress ?? 0}%
                          </span>
                        ) : (
                          <input
                            className="form-input pw-ref-name"
                            aria-label={`Name for ${tag}`}
                            title="Reference name"
                            value={ref.name}
                            onChange={(event) =>
                              updateReference(ref.id, { name: event.target.value })
                            }
                            disabled={loading}
                          />
                        )}
                      </div>
                      <div className="pw-ref-controls">
                        <span
                          className="pw-ref-role-wrap"
                          title={`Role: ${roleDescription(ref.role)}`}
                        >
                          <Tag size={13} aria-hidden="true" />
                          <select
                            className="form-select pw-ref-role"
                            aria-label={`Role for ${tag}`}
                            title={roleDescription(ref.role)}
                            value={ref.role}
                            onChange={(event) =>
                              updateReference(ref.id, { role: event.target.value })
                            }
                            disabled={loading}
                          >
                            {ROLE_OPTIONS.map((option) => (
                              <option
                                key={option.value}
                                value={option.value}
                                title={option.description}
                              >
                                {option.label}
                              </option>
                            ))}
                          </select>
                        </span>
                        <div className="pw-ref-buttons">
                          <button
                            type="button"
                            className="pw-icon-btn"
                            aria-label={`Move ${tag} up`}
                            title="Move up — reorders the reference tags"
                            onClick={() => moveReference(ref.id, -1)}
                            disabled={loading || index === 0}
                          >
                            <ArrowUp size={13} aria-hidden="true" />
                          </button>
                          <button
                            type="button"
                            className="pw-icon-btn"
                            aria-label={`Move ${tag} down`}
                            title="Move down — reorders the reference tags"
                            onClick={() => moveReference(ref.id, 1)}
                            disabled={loading || index === refs.length - 1}
                          >
                            <ArrowDown size={13} aria-hidden="true" />
                          </button>
                          <button
                            type="button"
                            className="pw-icon-btn"
                            aria-label={`Remove ${tag}`}
                            title="Remove reference"
                            onClick={() => removeReference(ref.id)}
                            disabled={loading || ref.status === 'uploading'}
                          >
                            <Trash2 size={13} aria-hidden="true" />
                          </button>
                        </div>
                      </div>
                      {!unused && ref.status === 'ready' && ref.kind === 'audio' && (
                        <p className="pw-ref-note">context only — not analysed</p>
                      )}
                      {!unused && ref.status === 'ready' && ref.kind !== 'audio' && (
                        <p
                          className={`pw-ref-note pw-ref-analysis ${analysis?.status || 'not_analysed'}`}
                          title={analysisTitle(analysis)}
                        >
                          {analysis?.status === 'analysing' && (
                            <Loader2 size={11} className="pw-spin" aria-hidden="true" />
                          )}
                          {ANALYSIS_LABELS[analysis?.status] || ANALYSIS_LABELS.not_analysed}
                        </p>
                      )}
                      {unused && <p className="pw-ref-note">not used in this mode</p>}
                    </div>
                  </li>
                )
              })}
            </ul>
          )}

          {media.limitProblem && (
            <p className="pw-inline-error" role="alert">
              {media.limitProblem}
            </p>
          )}
        </div>
      )}

      <details className="grok-card pw-card pw-advanced">
        <summary className="pw-advanced-summary" title="Model and refinement options">
          <span className="pw-advanced-title">
            <Brain size={14} aria-hidden="true" />
            Model &amp; refinement
          </span>
          <span className="pw-advanced-current">
            {config.models.find((entry) => entry.id === model)?.label || model || 'Default'}
          </span>
          <ChevronDown size={14} className="pw-advanced-chevron" aria-hidden="true" />
        </summary>
        <div className="pw-advanced-body">
          {config.models.length > 0 && (
            <div className="pw-compact-field">
              <label htmlFor="pw-model" className="pw-label">
                Model
              </label>
              <select
                id="pw-model"
                className="form-select"
                title="Text generation model routed through Guardian"
                value={model}
                onChange={(event) => setModel(event.target.value)}
                disabled={loading}
              >
                {config.models.map((entry) => (
                  <option key={entry.id} value={entry.id}>
                    {entry.label || entry.id}
                  </option>
                ))}
              </select>
            </div>
          )}
          <div className="pw-compact-field">
            <label htmlFor="pw-refine" className="pw-label">
              Refine instruction (optional)
            </label>
            <textarea
              id="pw-refine"
              className="form-textarea pw-refine"
              rows={2}
              placeholder="e.g. Make the ending a slow close-up and keep the soundscape…"
              title="Used by Refine on a generated prompt. Your edited prompt is sent as the base prompt."
              value={refineInstruction}
              onChange={(event) => setRefineInstruction(event.target.value)}
              disabled={loading}
            />
          </div>
        </div>
      </details>

      <div className="pw-generate-block">
        <button
          type="button"
          className="pw-generate-btn"
          onClick={() => handleGenerate(false)}
          disabled={loading || !currentMode}
          aria-busy={loading}
          title="Generate a prompt from this brief and the selected references"
        >
          {loading ? (
            <>
              <Loader2 size={16} className="pw-spin" aria-hidden="true" />
              Generating…
            </>
          ) : (
            <>
              <Wand2 size={16} aria-hidden="true" />
              Generate prompt
            </>
          )}
        </button>
        {loading && queuePosition !== null && (
          <p className="pw-queue" role="status">
            Queue position: {queuePosition}
          </p>
        )}
      </div>

      {error && (
        <div className="pw-error" role="alert">
          <AlertCircle size={16} aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {result && (
        <div className="grok-card pw-result-card">
          <div className="grok-card-header">
            <div className="grok-card-title">
              <CheckCircle2 size={16} aria-hidden="true" />
              Generated prompt
            </div>
            {(result.mode || result.model || currentMode) && (
              <span className="pw-result-meta">
                {[result.mode, result.model].filter(Boolean).join(' · ') || currentMode.label}
              </span>
            )}
          </div>

          <textarea
            className="form-textarea pw-result-text"
            aria-label="Generated prompt"
            value={promptText}
            onChange={(event) => setPromptText(event.target.value)}
            rows={8}
            disabled={loading}
          />

          <div className="pw-result-actions">
            <button
              type="button"
              className="pw-action-btn pw-action-icon"
              onClick={handleCopy}
              disabled={!promptText.trim()}
              aria-label={copied ? 'Copied' : 'Copy prompt'}
              title={copied ? 'Copied to clipboard' : 'Copy prompt to clipboard'}
            >
              {copied ? (
                <Check size={14} aria-hidden="true" />
              ) : (
                <Copy size={14} aria-hidden="true" />
              )}
            </button>
            <button
              type="button"
              className="pw-action-btn pw-action-icon"
              onClick={() => handleGenerate(true)}
              disabled={loading || !refineInstruction.trim()}
              aria-label="Refine"
              title={
                refineInstruction.trim()
                  ? 'Refine the edited prompt with the refine instruction'
                  : 'Enter a refine instruction in Model & refinement first'
              }
            >
              <Wand2 size={14} aria-hidden="true" />
            </button>
            {onSendToTool && sendTargets.length > 0 && (
              <div
                className="pw-send"
                ref={sendMenuRef}
                onBlur={(event) => {
                  if (!event.currentTarget.contains(event.relatedTarget)) setSendMenuOpen(false)
                }}
              >
                <button
                  type="button"
                  className="pw-action-btn pw-action-icon pw-send-toggle"
                  onClick={() => setSendMenuOpen((open) => !open)}
                  disabled={loading || !promptText.trim()}
                  aria-expanded={sendMenuOpen}
                  aria-label="Send to…"
                  title="Send this prompt to a generation tool"
                >
                  <Send size={14} aria-hidden="true" />
                  <ChevronDown size={12} aria-hidden="true" />
                </button>
                {sendMenuOpen && (
                  <div className="pw-send-menu" role="menu">
                    {sendTargets.map((target) => (
                      <button
                        key={target.id}
                        type="button"
                        role="menuitem"
                        className="pw-send-item"
                        onClick={() => handleSend(target.id)}
                      >
                        {target.label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          {result.negative_prompt && (
            <div className="pw-negative">
              <label htmlFor="pw-negative" className="pw-label">
                Negative prompt
              </label>
              <textarea
                id="pw-negative"
                className="form-textarea"
                value={negativeText}
                onChange={(event) => setNegativeText(event.target.value)}
                rows={2}
                disabled={loading}
              />
            </div>
          )}
        </div>
      )}

      <style>{PW_STYLES}</style>
    </div>
  )
}

const PW_STYLES = `
.pw-tool {
    min-width: 0;
    max-width: 100%;
  }
  .pw-tool .grok-card {
    padding: 10px 12px;
    margin-bottom: 9px;
    border-radius: 10px;
  }
  .pw-tool .grok-card-header {
    margin-bottom: 7px;
    gap: 4px 8px;
  }
  .pw-tool .grok-card-title {
    font-size: 0.79rem;
  }
  .pw-tool .form-textarea {
    padding: 6px 8px;
    font-size: 0.78rem;
  }
  .pw-tool .form-select {
    padding: 5px 8px;
    font-size: 0.75rem;
  }
  .pw-tool .form-input {
    padding: 4px 8px;
    font-size: 0.75rem;
  }
  .pw-intro {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
    margin-bottom: 8px;
  }
  .pw-intro-title {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    min-width: 0;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-primary, #eee);
  }
  .pw-intro-title span {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .pw-state {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    font-size: 0.82rem;
  }
  .pw-state-body {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 8px;
    min-width: 0;
  }
  .pw-state-body p {
    margin: 0;
    line-height: 1.45;
    overflow-wrap: anywhere;
  }
  .pw-sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
  }
  .pw-mode-groups {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px 10px;
  }
  .pw-mode-group {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .pw-mode-group-title {
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    white-space: nowrap;
    color: var(--text-muted, #888);
  }
  .pw-mode-grid {
    display: inline-flex;
    gap: 4px;
  }
  .pw-mode-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    padding: 0;
    border: 1px solid var(--border-color, #444);
    border-radius: 7px;
    background: transparent;
    color: var(--text-primary, #eee);
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .pw-mode-btn:hover:not(:disabled) {
    border-color: var(--accent-color, #7c3aed);
    background: rgba(124, 58, 237, 0.1);
  }
  .pw-mode-btn.active {
    background: var(--accent-color, #7c3aed);
    border-color: var(--accent-color, #7c3aed);
    color: #fff;
  }
  .pw-mode-btn:disabled {
    opacity: 0.55;
    cursor: not-allowed;
  }
  .pw-hint {
    margin: 5px 0 0;
    font-size: 0.68rem;
    line-height: 1.4;
    color: var(--text-muted, #888);
  }
  .pw-required {
    color: #fbbf24;
  }
  .pw-brief {
    min-height: 64px;
    max-height: 220px;
    overflow-y: auto;
    resize: none;
    line-height: 1.45;
  }
  .pw-refine {
    min-height: 48px;
  }
  .pw-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px 10px;
    margin-bottom: 6px;
  }
  .pw-row:last-child {
    margin-bottom: 0;
  }
  .pw-row-head {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    white-space: nowrap;
  }
  .pw-row-label {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.73rem;
    font-weight: 500;
    color: var(--text-secondary, #bbb);
  }
  .pw-field-value {
    font-size: 0.73rem;
    font-weight: 600;
    color: var(--text-primary, #eee);
  }
  .pw-duration-controls {
    display: flex;
    flex: 1;
    align-items: center;
    gap: 5px;
    min-width: 165px;
  }
  .pw-duration-slider {
    flex: 1;
    min-width: 70px;
  }
  .pw-icon-row {
    display: inline-flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .pw-ratio-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    padding: 0;
    border: 1px solid var(--border-color, #444);
    border-radius: 7px;
    background: transparent;
    color: var(--text-primary, #eee);
    cursor: pointer;
  }
  .pw-ratio-btn:hover:not(:disabled) {
    border-color: var(--accent-color, #7c3aed);
  }
  .pw-ratio-btn.active {
    background: var(--accent-color, #7c3aed);
    border-color: var(--accent-color, #7c3aed);
    color: #fff;
  }
  .pw-ratio-btn:disabled {
    opacity: 0.55;
    cursor: not-allowed;
  }
  .pw-ratio-icon {
    display: block;
    box-sizing: border-box;
    border: 1.5px solid currentColor;
    border-radius: 2px;
  }
  .pw-title-with-info {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .pw-counts {
    font-size: 0.65rem;
    line-height: 1.3;
    text-align: right;
    color: var(--text-muted, #888);
  }
  .pw-add-row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-bottom: 8px;
  }
  .pw-add-btn {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border: 1px dashed var(--border-color, #444);
    border-radius: 8px;
    color: var(--text-primary, #eee);
    cursor: pointer;
  }
  .pw-add-btn:hover {
    border-color: var(--accent-color, #7c3aed);
  }
  .pw-add-btn.disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .pw-file-input {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
  }
  .pw-ref-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    margin: 0;
    padding: 0;
    list-style: none;
  }
  .pw-ref-row {
    display: flex;
    gap: 7px;
    min-width: 0;
    padding: 6px;
    border: 1px solid var(--border-color, #333);
    border-radius: 8px;
    background: var(--bg-secondary, #1a1a1a);
  }
  .pw-ref-row.unused {
    opacity: 0.72;
  }
  .pw-ref-preview {
    display: flex;
    flex: 0 0 34px;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    overflow: hidden;
    border-radius: 5px;
    background: #000;
    color: var(--text-muted, #888);
  }
  .pw-ref-preview img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: cover;
  }
  .pw-ref-body {
    display: flex;
    flex: 1;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
  }
  .pw-ref-top {
    display: flex;
    align-items: center;
    gap: 5px;
    min-width: 0;
  }
  .pw-ref-tag {
    flex-shrink: 0;
    font-size: 0.67rem;
    font-weight: 600;
    white-space: nowrap;
    color: var(--accent-2, #60a5fa);
  }
  .pw-ref-name {
    flex: 1;
    min-width: 0;
    height: 24px;
    padding: 2px 5px;
    font-size: 0.7rem;
    line-height: 1.2;
  }
  .pw-ref-uploading {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.68rem;
    color: var(--text-muted, #888);
  }
  .pw-ref-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px;
  }
  .pw-ref-role-wrap {
    display: inline-flex;
    flex: 1;
    align-items: center;
    gap: 4px;
    min-width: 100px;
    color: var(--text-muted, #888);
  }
  .pw-ref-role {
    flex: 1;
    min-width: 0;
    height: 24px;
    padding: 2px 4px;
    font-size: 0.7rem;
  }
  .pw-ref-buttons {
    display: inline-flex;
    gap: 2px;
  }
  .pw-icon-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 25px;
    height: 25px;
    padding: 0;
    border: 1px solid var(--border-color, #444);
    border-radius: 6px;
    background: transparent;
    color: var(--text-secondary, #bbb);
    cursor: pointer;
  }
  .pw-icon-btn:hover:not(:disabled) {
    border-color: var(--accent-color, #7c3aed);
    color: var(--text-primary, #fff);
  }
  .pw-icon-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }
  .pw-ref-note {
    margin: 0;
    font-size: 0.64rem;
    color: var(--text-muted, #888);
  }
  .pw-ref-analysis {
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }
  .pw-ref-analysis.analysing {
    color: var(--accent-2, #60a5fa);
  }
  .pw-ref-analysis.analysed {
    color: #4ade80;
  }
  .pw-inline-error {
    margin: 6px 0 0;
    padding: 6px 8px;
    border: 1px solid rgba(239, 68, 68, 0.3);
    border-radius: 8px;
    background: rgba(239, 68, 68, 0.1);
    color: #f87171;
    font-size: 0.72rem;
    line-height: 1.4;
  }
  .pw-advanced summary {
    display: flex;
    align-items: center;
    gap: 8px;
    min-height: 24px;
    list-style: none;
    cursor: pointer;
  }
  .pw-advanced summary::-webkit-details-marker {
    display: none;
  }
  .pw-advanced-title {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.79rem;
    font-weight: 600;
    color: var(--text-primary, #eee);
  }
  .pw-advanced-current {
    margin-left: auto;
    overflow-wrap: anywhere;
    text-align: right;
    font-size: 0.65rem;
    color: var(--text-muted, #888);
  }
  .pw-advanced-chevron {
    flex-shrink: 0;
    color: var(--text-muted, #888);
    transition: transform 0.15s ease;
  }
  .pw-advanced[open] .pw-advanced-chevron {
    transform: rotate(180deg);
  }
  .pw-advanced-body {
    display: flex;
    flex-direction: column;
    gap: 7px;
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid var(--border-color, #333);
  }
  .pw-compact-field {
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .pw-label {
    display: block;
    font-size: 0.71rem;
    font-weight: 500;
    color: var(--text-secondary, #bbb);
  }
  .pw-generate-block {
    display: flex;
    flex-direction: column;
    gap: 5px;
    margin-top: 2px;
  }
  .pw-generate-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 7px;
    width: 100%;
    min-height: 38px;
    padding: 8px 12px;
    border: none;
    border-radius: 9px;
    background: var(--accent-color, #7c3aed);
    color: #fff;
    font-family: inherit;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 0.15s ease;
  }
  .pw-generate-btn:hover:not(:disabled) {
    opacity: 0.92;
  }
  .pw-generate-btn:disabled {
    opacity: 0.55;
    cursor: not-allowed;
  }
  .pw-queue {
    margin: 0;
    font-size: 0.67rem;
    text-align: center;
    color: var(--text-muted, #888);
  }
  .pw-error {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    margin-top: 9px;
    padding: 8px 10px;
    border: 1px solid rgba(239, 68, 68, 0.35);
    border-radius: 8px;
    background: rgba(239, 68, 68, 0.1);
    color: #f87171;
    font-size: 0.74rem;
    line-height: 1.4;
    overflow-wrap: anywhere;
  }
  .pw-error svg {
    flex-shrink: 0;
    margin-top: 1px;
  }
  .pw-result-card {
    margin-top: 10px;
  }
  .pw-result-card .grok-card-title {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .pw-result-meta {
    overflow-wrap: anywhere;
    font-size: 0.63rem;
    color: var(--text-muted, #888);
  }
  .pw-result-text {
    width: 100%;
    min-height: 140px;
    font-size: 0.78rem;
    line-height: 1.45;
  }
  .pw-result-actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
    margin-top: 7px;
  }
  .pw-action-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    min-height: 30px;
    padding: 5px 9px;
    border: 1px solid var(--border-color, #444);
    border-radius: 7px;
    background: transparent;
    color: var(--text-primary, #eee);
    font-family: inherit;
    font-size: 0.73rem;
    cursor: pointer;
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .pw-action-btn:hover:not(:disabled) {
    border-color: var(--accent-color, #7c3aed);
    background: rgba(124, 58, 237, 0.1);
  }
  .pw-action-btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .pw-action-btn.pw-action-icon {
    width: 32px;
    height: 32px;
    min-height: 32px;
    padding: 0;
  }
  .pw-action-btn.pw-send-toggle {
    width: auto;
    gap: 2px;
    padding: 0 6px;
  }
  .pw-send {
    position: relative;
  }
  .pw-send-menu {
    position: absolute;
    top: calc(100% + 4px);
    left: 0;
    z-index: 20;
    display: flex;
    flex-direction: column;
    min-width: 160px;
    padding: 3px;
    border: 1px solid var(--border-color, #444);
    border-radius: 9px;
    background: var(--bg-card, #1e1e1e);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
  }
  .pw-send-item {
    padding: 6px 8px;
    border: none;
    border-radius: 6px;
    background: transparent;
    color: var(--text-primary, #eee);
    font-family: inherit;
    font-size: 0.74rem;
    text-align: left;
    cursor: pointer;
  }
  .pw-send-item:hover {
    background: rgba(124, 58, 237, 0.15);
  }
  .pw-negative {
    display: flex;
    flex-direction: column;
    gap: 3px;
    margin-top: 7px;
  }
  .pw-spin {
    animation: pw-spin 1s linear infinite;
  }
  @keyframes pw-spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
  }
  @media (max-width: 520px) {
    .pw-ref-row {
      gap: 6px;
      padding: 5px;
    }
    .pw-ref-preview {
      flex-basis: 30px;
      width: 30px;
      height: 30px;
    }
    .pw-icon-btn {
      width: 30px;
      height: 30px;
    }
    .pw-send-menu {
      right: 0;
      left: 0;
      min-width: 0;
    }
  }
`
