import { useState, useCallback, useMemo, useEffect } from 'react'
import { Sparkles, Copy, Loader2, Wand2, Send, Flame } from 'lucide-react'
import { DEBUG } from '../../config'
import { apiFetch } from '../../api'
import useLLMEnhance from '../../hooks/useLLMEnhance'
import LLMQueueIndicator from '../../components/LLMQueueIndicator'
import { PROMPT_LLM_MODELS, NSFW_LLM_MODELS, DEFAULT_PROMPT_LLM, DEFAULT_NSFW_LLM, MINIMAX_H3_TARGET } from '../../constants/llmModels'
import { useNSFW } from '../../contexts/NSFWContext'
import { useAuth } from '../../contexts/AuthContext'
import { useToolSettings } from '../../hooks/useToolSettings'
import ResetDefaultsButton from '../../components/ResetDefaultsButton'
import CameraMotionSelector, { getCameraMotionPrefix } from '../../components/CameraMotionSelector'

const STYLE_PRESETS = [
  { id: 'cinematic', label: '🎬 Cinematic', keywords: 'cinematic lighting, film grain, dramatic shadows, professional photography' },
  { id: 'anime', label: '🎌 Anime', keywords: 'anime style, vibrant colors, cel shading, Japanese animation' },
  { id: 'photorealistic', label: '📸 Photorealistic', keywords: 'photorealistic, highly detailed, 8k, sharp focus, professional photo' },
  { id: 'abstract', label: '🎨 Abstract', keywords: 'abstract art, geometric shapes, vibrant colors, artistic' },
  { id: 'vintage', label: '📼 Vintage', keywords: 'vintage aesthetic, retro, film photography, nostalgic, 1970s' },
  { id: 'cyberpunk', label: '🤖 Cyberpunk', keywords: 'cyberpunk, neon lights, futuristic, dystopian, high tech low life' },
  { id: 'fantasy', label: '🧙 Fantasy', keywords: 'fantasy art, magical, ethereal lighting, mystical, enchanted' },
  { id: 'minimalist', label: '⬜ Minimalist', keywords: 'minimalist, clean, simple, negative space, modern' },
  { id: 'horror', label: '👻 Horror', keywords: 'dark atmosphere, eerie, horror, unsettling, creepy' },
  { id: 'scifi', label: '🚀 Sci-Fi', keywords: 'science fiction, futuristic, space, advanced technology' },
]

const NSFW_STYLE_PRESETS = [
  { id: 'sensual', label: '💋 Sensual', keywords: 'sensual, intimate, soft lighting, romantic atmosphere' },
  { id: 'glamour', label: '✨ Glamour', keywords: 'glamour photography, studio lighting, alluring, provocative pose' },
  { id: 'boudoir', label: '🛏️ Boudoir', keywords: 'boudoir photography, intimate setting, soft fabrics, warm lighting' },
  { id: 'artistic_nude', label: '🎨 Art Nude', keywords: 'artistic nude, fine art, dramatic lighting, sculptural body' },
  { id: 'fetish', label: '⛓️ Fetish', keywords: 'fetish, leather, latex, dominant, submissive, dark aesthetic' },
  { id: 'hentai', label: '🎌 Hentai', keywords: 'hentai, anime style, ecchi, explicit, Japanese illustration' },
]

const NSFW_INTENSITY_LABELS = [
  '', // 0 unused
  '💋 Suggestive',
  '🔥 Softcore',
  '🔞 Nude',
  '💥 Hardcore',
  '⚡ Extreme',
]

// PROMPT_LLM_MODELS imported from shared constants/llmModels.js

const PROMPTGEN_DEFAULTS = {
  input: '', style: '', enhanceMode: 'expand', includeNegative: true,
  includeMotion: false, cameraMotion: '', nsfwMode: false, nsfwIntensity: 3, enhanceModel: DEFAULT_PROMPT_LLM,
  targetModel: '', h3I2v: false, sceneMode: 'off', temperature: 1.2,
}

export default function PromptGeneratorTool({ onSendToTool }) {
  const { nsfwEnabled } = useNSFW()
  const { user, requestLogin } = useAuth()
  const { initial, save: saveSettings, resetDefaults } = useToolSettings('prompt_generator', PROMPTGEN_DEFAULTS)
  const [input, setInput] = useState(initial.input)
  const [style, setStyle] = useState(initial.style)
  const [enhanceMode, setEnhanceMode] = useState(initial.enhanceMode)
  const [includeNegative, setIncludeNegative] = useState(initial.includeNegative)
  const [includeMotion, setIncludeMotion] = useState(initial.includeMotion)
  const [cameraMotion, setCameraMotion] = useState(initial.cameraMotion || '')
  const [nsfwMode, setNsfwMode] = useState(initial.nsfwMode)
  const [nsfwIntensity, setNsfwIntensity] = useState(initial.nsfwIntensity)
  const [targetModel, setTargetModel] = useState(initial.targetModel || '')
  const [h3I2v, setH3I2v] = useState(initial.h3I2v || false)
  const [sceneMode, setSceneMode] = useState(initial.sceneMode || 'off')
  const [temperature, setTemperature] = useState(initial.temperature ?? 1.2)
  const [compareMode, setCompareMode] = useState(false)
  const [compareModels, setCompareModels] = useState([])
  const [compareResults, setCompareResults] = useState(null)

  const targetIsH3 = targetModel === MINIMAX_H3_TARGET

  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [enhanceModel, setEnhanceModel] = useState(initial.enhanceModel)
  const [guardianModels, setGuardianModels] = useState(null)

  // ── Auto-save settings ──────────────────────────────────────────
  const settingsSnapshot = useMemo(() => ({
    input, style, enhanceMode, includeNegative, includeMotion, cameraMotion,
    nsfwMode, nsfwIntensity, enhanceModel, targetModel, h3I2v, sceneMode, temperature,
  }), [input, style, enhanceMode, includeNegative, includeMotion, cameraMotion,
    nsfwMode, nsfwIntensity, enhanceModel, targetModel, h3I2v, sceneMode, temperature])
  useEffect(() => { saveSettings(settingsSnapshot) }, [settingsSnapshot, saveSettings])

  useEffect(() => {
    if (!user) return undefined
    let active = true
    apiFetch('/guardian/models')
      .then(async (res) => {
        if (!res.ok) return
        const data = await res.json()
        if (active) setGuardianModels(data)
      })
      .catch(() => {})
    return () => { active = false }
  }, [user])

  const llmModels = useMemo(
    () => guardianModels?.llm?.models || [],
    [guardianModels]
  )
  const llmDefaultModel = guardianModels?.llm?.default || llmModels[0]?.id || ''

  const handleResetDefaults = useCallback(() => {
    const d = resetDefaults()
    setInput(d.input); setStyle(d.style); setEnhanceMode(d.enhanceMode)
    setIncludeNegative(d.includeNegative); setIncludeMotion(d.includeMotion)
    setCameraMotion(d.cameraMotion || '')
    setNsfwMode(d.nsfwMode); setNsfwIntensity(d.nsfwIntensity); setEnhanceModel(llmDefaultModel || d.enhanceModel)
    setTargetModel(d.targetModel || ''); setH3I2v(d.h3I2v || false)
    setSceneMode(d.sceneMode || 'off'); setTemperature(d.temperature ?? 1.2)
  }, [resetDefaults, llmDefaultModel])

  const h3Models = useMemo(
    () => guardianModels?.prompt?.models || [],
    [guardianModels]
  )
  const h3DefaultModel = guardianModels?.prompt?.default || h3Models[0]?.id || ''

  useEffect(() => {
    if (!targetIsH3 || !h3Models.length) return
    if (!h3Models.some((m) => m.id === enhanceModel)) {
      setEnhanceModel(h3DefaultModel)
    }
  }, [targetIsH3, h3Models, h3DefaultModel, enhanceModel])

  useEffect(() => {
    if (targetIsH3 || !llmModels.length) return
    if (!llmModels.some((m) => m.id === enhanceModel)) {
      setEnhanceModel(llmDefaultModel)
    }
  }, [targetIsH3, llmModels, llmDefaultModel, enhanceModel])

  // Auto-switch model list when toggling NSFW
  const legacyModels = useMemo(
    () => (llmModels.length ? llmModels : (nsfwMode ? NSFW_LLM_MODELS : PROMPT_LLM_MODELS)),
    [llmModels, nsfwMode]
  )
  const activeModels = useMemo(
    () => (targetIsH3 ? h3Models : legacyModels),
    [targetIsH3, h3Models, legacyModels]
  )
  // All distinct selectable models, current choice first. The three-model cap
  // is enforced when the selection changes and again in handleCompare.
  const compareCandidates = useMemo(() => {
    const ids = activeModels.map((model) => model.id).filter(Boolean)
    const ordered = ids.includes(enhanceModel)
      ? [enhanceModel, ...ids.filter((id) => id !== enhanceModel)]
      : ids
    return [...new Set(ordered)]
  }, [activeModels, enhanceModel])
  const compareSeed = useMemo(() => compareCandidates.slice(0, 2), [compareCandidates])

  useEffect(() => {
    if (!compareMode) return
    if (compareCandidates.length < 2) {
      setCompareMode(false)
      setCompareModels([])
      return
    }
    setCompareModels((prev) => {
      const selected = prev.filter((id) => compareCandidates.includes(id)).slice(0, 3)
      if (selected.length >= 2) return selected
      const seeded = compareSeed.slice()
      if (seeded.length === prev.length && seeded.every((id, index) => id === prev[index])) return prev
      return seeded
    })
  }, [compareMode, compareCandidates, compareSeed])

  const activeStyles = nsfwMode ? NSFW_STYLE_PRESETS : STYLE_PRESETS

  const handleNsfwToggle = (enabled) => {
    setNsfwMode(enabled)
    setStyle('') // reset style when switching
    // Keep the H3 skill model when an H3 target is selected
    if (targetIsH3) return
    setEnhanceModel(llmDefaultModel || (enabled ? DEFAULT_NSFW_LLM : DEFAULT_PROMPT_LLM))
  }

  const handleTargetModelChange = (value) => {
    setTargetModel(value)
    if (value === MINIMAX_H3_TARGET) {
      if (h3DefaultModel) setEnhanceModel(h3DefaultModel)
    } else if (targetIsH3) {
      setEnhanceModel(llmDefaultModel || (nsfwMode ? DEFAULT_NSFW_LLM : DEFAULT_PROMPT_LLM))
    }
  }

  // LLM prompt enhancement queue
  const llm = useLLMEnhance()

  const handleGenerate = async () => {
    if (!user) { requestLogin('Log in om prompts te genereren'); return }
    if (!input.trim()) return

    setLoading(true)
    setError(null)

    const result = await llm.enhance({
      input: input.trim(),
      style: style || null,
      mode: enhanceMode,
      include_negative: targetIsH3 ? false : includeNegative,
      include_motion: includeMotion,
      model: enhanceModel,
      ...(nsfwMode && { nsfw_intensity: nsfwIntensity }),
      ...(targetIsH3 && { target_model: MINIMAX_H3_TARGET, target_i2v: h3I2v }),
      ...(targetIsH3 && sceneMode !== 'off' && { scene_mode: sceneMode, randomize: sceneMode === 'random' }),
      ...(temperature !== 1.2 && { temperature }),
    })

    if (result) {
      // Prepend camera motion prefix to generated prompt if selected
      const motionPrefix = getCameraMotionPrefix(cameraMotion)
      if (motionPrefix && result.prompt) {
        result.prompt = motionPrefix + result.prompt
      }
      setResult(result)
      if (DEBUG) console.log('✨ Prompt result:', result)
    } else if (llm.error) {
      setError(llm.error)
    }
    setLoading(false)
  }

  const handleCompare = async () => {
    if (!user) { requestLogin('Log in om prompts te vergelijken'); return }
    if (!input.trim()) return
    const models = compareModels.filter((id) => compareCandidates.includes(id)).slice(0, 3)
    if (models.length < 2) {
      setError('Select at least two available models to compare')
      return
    }
    setLoading(true); setError(null); setCompareResults(null)
    try {
      const res = await apiFetch('/generate-prompt/compare', {
        method: 'POST',
        body: JSON.stringify({
          input: input.trim(),
          models,
          style: style || null,
          mode: enhanceMode,
          include_motion: includeMotion,
          target_model: targetIsH3 ? MINIMAX_H3_TARGET : null,
          target_i2v: targetIsH3 ? h3I2v : false,
          ...(nsfwMode && { nsfw_intensity: nsfwIntensity }),
          ...(targetIsH3 && sceneMode !== 'off' && { scene_mode: sceneMode }),
          ...(temperature !== 1.2 && { temperature }),
        }),
      })
      const data = await res.json()
      const jobs = data.jobs || []
      const settled = await Promise.all(jobs.map(async (job) => {
        if (!job.job_id) return { model: job.model, result: job.result, error: null }
        for (let attempt = 0; attempt < 400; attempt += 1) {
          await new Promise((r) => setTimeout(r, 3000))
          const poll = await apiFetch(`/llm-job/${job.job_id}`)
          if (!poll.ok) return { model: job.model, error: `HTTP ${poll.status}` }
          const status = await poll.json()
          if (status.status === 'completed') return { model: job.model, result: status.result, error: null }
          if (status.status === 'failed') return { model: job.model, error: status.error || 'failed' }
        }
        return { model: job.model, error: 'timeout' }
      }))
      setCompareResults(settled)
    } catch (err) {
      setError(`Compare failed: ${err.message}`)
    }
    setLoading(false)
  }

  // Quick template-based generation (no API needed)
  const handleQuickGenerate = () => {
    if (!input.trim()) return

    const basePrompt = input.trim()
    const allStyles = [...STYLE_PRESETS, ...NSFW_STYLE_PRESETS]
    const stylePreset = allStyles.find(s => s.id === style)
    const styleKeywords = stylePreset ? `, ${stylePreset.keywords}` : ''

    // Prepend camera motion prefix if selected
    const motionPrefix = getCameraMotionPrefix(cameraMotion)

    if (targetIsH3) {
      // H3: one positive prompt drives video + audio; no negative prompt,
      // no abstract quality boosters (official H3-Context-IR guidance)
      setResult({
        prompt: `${motionPrefix}${basePrompt}${styleKeywords}`,
        negative_prompt: '',
        motion_prompt: '',
        variations: null,
      })
      return
    }

    const enhancedPrompt = `${motionPrefix}${basePrompt}${styleKeywords}, masterpiece, best quality, highly detailed`

    const negativePrompt = includeNegative
      ? 'ugly, deformed, blurry, low quality, bad anatomy, watermark, signature, text, cropped, worst quality'
      : ''

    const motionPrompt = includeMotion
      ? 'smooth camera motion, cinematic movement, fluid animation'
      : ''

    setResult({
      prompt: enhancedPrompt,
      negative_prompt: negativePrompt,
      motion_prompt: motionPrompt,
      variations: null,
    })
  }

  const handleCopy = (text) => {
    navigator.clipboard.writeText(text)
  }

  return (
    <div className="tool-container">
      {/* NSFW Toggle — only visible when NSFW is enabled globally */}
      {nsfwEnabled && (
        <div className="grok-card">
          <div className="grok-card-header">
            <div className="grok-card-title" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <Flame size={16} color={nsfwMode ? '#ef4444' : undefined} />
              NSFW Mode
            </div>
            <button
              onClick={() => handleNsfwToggle(!nsfwMode)}
              style={{
                padding: '6px 14px', borderRadius: '20px',   cursor: 'pointer',
                fontSize: '12px', fontWeight: 600, transition: 'all 0.2s',
                background: nsfwMode ? '#ef4444' : 'var(--bg-secondary, #1a1a1a)',
                color: nsfwMode ? '#fff' : 'var(--text-muted, #888)',
                border: `1px solid ${nsfwMode ? '#ef4444' : 'var(--border-color, #444)'}`,
              }}
            >
              {nsfwMode ? '🔥 ON' : 'OFF'}
            </button>
          </div>
          {nsfwMode && (
            <div style={{ marginTop: '12px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px' }}>
                <span style={{ fontSize: '12px', color: 'var(--text-muted, #888)' }}>Intensity</span>
                <span style={{ fontSize: '13px', fontWeight: 600, color: nsfwIntensity >= 4 ? '#ef4444' : nsfwIntensity >= 2 ? '#f59e0b' : 'var(--text-color)' }}>
                  {NSFW_INTENSITY_LABELS[nsfwIntensity]}
                </span>
              </div>
              <input
                type="range" min={1} max={5} value={nsfwIntensity}
                onChange={(e) => setNsfwIntensity(parseInt(e.target.value))}
                style={{ width: '100%', accentColor: '#ef4444' }}
              />
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '10px', color: 'var(--text-muted, #666)', marginTop: '2px' }}>
                <span>Suggestive</span><span>Extreme</span>
              </div>
            </div>
          )}
        </div>
      )}

      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <Sparkles size={16} />
            Input Idea
          </div>
          <ResetDefaultsButton onReset={handleResetDefaults} />
        </div>
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder={nsfwMode
            ? 'Describe your NSFW scene idea... (e.g., "woman in lingerie, bedroom")'
            : 'Describe your image or video idea... (e.g., \'a cat wearing sunglasses\')'}
          rows={3}
          className="form-textarea"
        />
      </div>

      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title">Style Preset</div>
        </div>
        <div className="style-grid">
          {activeStyles.map((s) => (
            <button
              key={s.id}
              className={`style-btn ${style === s.id ? 'active' : ''}`}
              onClick={() => setStyle(style === s.id ? '' : s.id)}
              style={nsfwMode && style === s.id ? { background: '#ef4444', borderColor: '#ef4444' } : {}}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title">Options</div>
        </div>
        <div className="options-row">
          {!targetIsH3 && (
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={includeNegative}
                onChange={(e) => setIncludeNegative(e.target.checked)}
              />
              Generate negative prompt
            </label>
          )}
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={includeMotion}
              onChange={(e) => setIncludeMotion(e.target.checked)}
            />
            Include motion prompts (for video)
          </label>
        </div>
      </div>

      {/* Target Model — picks the prompt-writing skill (e.g. MiniMax-H3) */}
      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title">Target Model</div>
        </div>
        <select
          value={targetModel}
          onChange={(e) => handleTargetModelChange(e.target.value)}
          className="form-select"
        >
          <option value="">Generic — image / video prompts</option>
          <option value={MINIMAX_H3_TARGET}>🎥 MiniMax-H3 — video + audio (H3-Context-IR skill)</option>
        </select>
        {targetIsH3 && (
          <div style={{ marginTop: '10px' }}>
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={h3I2v}
                onChange={(e) => setH3I2v(e.target.checked)}
              />
              Use as first keyframe (image-to-video)
            </label>
            <label className="checkbox-label" style={{ marginTop: '6px' }}>
              Scene
              <select
                value={sceneMode}
                onChange={(e) => setSceneMode(e.target.value)}
                className="form-select"
                style={{ marginLeft: '8px', display: 'inline-block', width: 'auto' }}
              >
                <option value="off">off — model invents the scene</option>
                <option value="random">🎲 dice roll — random concrete scene</option>
                <option value="creative">🧠 model picks — guided by my idea</option>
              </select>
            </label>
            <p style={{ margin: '6px 0 0', fontSize: '11px', color: 'var(--text-muted, #666)' }}>
              Official H3-Context-IR format: one prompt drives video and its synchronized
              soundtrack (shots, camera moves, soundscape, music). No negative prompt — H3 ignores them.
              {sceneMode === 'random' && ' The dice picks place, light, wardrobe, act arc and per-shot camera, then the model writes the shots.'}
              {sceneMode === 'creative' && ' The model chooses the setting from the vocabulary first, then writes the shots around it.'}
            </p>
          </div>
        )}
      </div>

      {/* Camera Motion Selector — available for both SFW and NSFW */}
      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title">Camera Motion</div>
        </div>
        <CameraMotionSelector
          value={cameraMotion}
          onChange={setCameraMotion}
        />
        <p style={{ margin: '6px 0 0', fontSize: '11px', color: 'var(--text-muted, #666)' }}>
          Selected motion is prepended to the generated prompt — ready for T2V / I2V.
        </p>
      </div>

      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title">AI Model</div>
        </div>
        <select
          value={enhanceModel}
          onChange={(e) => setEnhanceModel(e.target.value)}
          className="form-select"
        >
          {activeModels.length === 0 && (
            <option value="">No prompt models configured</option>
          )}
          {activeModels.map((m) => (
            <option key={m.id} value={m.id}>{m.label}</option>
          ))}
        </select>
        <p style={{ margin: '6px 0 0', fontSize: '12px', color: 'var(--text-muted, #888)' }}>
          {activeModels.find((m) => m.id === enhanceModel)?.description}
        </p>
        <div style={{ marginTop: '10px', display: 'flex', alignItems: 'center', gap: '10px' }}>
          <label className="checkbox-label" style={{ minWidth: '110px' }}>
            Temperature {temperature.toFixed(2)}
          </label>
          <input
            type="range"
            min="0.2"
            max="1.6"
            step="0.05"
            value={temperature}
            onChange={(e) => setTemperature(parseFloat(e.target.value))}
            style={{ flex: 1 }}
          />
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setTemperature(1.2)}
            title="Back to the H3 skill default"
          >
            reset
          </button>
        </div>
        <label className="checkbox-label" style={{ marginTop: '10px' }}>
          <input
            type="checkbox"
            checked={compareMode}
            disabled={compareCandidates.length < 2}
            title={compareCandidates.length < 2 ? 'At least two available models are required to compare' : undefined}
            onChange={(e) => {
              setCompareMode(e.target.checked)
              setCompareResults(null)
              if (e.target.checked) {
                const selected = compareModels.filter((id) => compareCandidates.includes(id)).slice(0, 3)
                setCompareModels(selected.length >= 2 ? selected : compareSeed)
              }
            }}
          />
          ⚖️ Compare models (2–3 side by side)
        </label>
        {compareMode && (
          <div style={{ marginTop: '8px', display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
            {activeModels.map((m) => (
              <label key={m.id} className="checkbox-label" style={{ fontSize: '12px' }}>
                <input
                  type="checkbox"
                  checked={compareModels.includes(m.id)}
                  onChange={(e) => {
                    setCompareModels((prev) => {
                      const current = prev.filter((id) => compareCandidates.includes(id)).slice(0, 3)
                      if (!e.target.checked) return current.filter((id) => id !== m.id)
                      if (current.length >= 3 || current.includes(m.id)) return current
                      return [...current, m.id]
                    })
                  }}
                />
                {m.label}
              </label>
            ))}
          </div>
        )}
      </div>

      {compareMode && (
        <div className="button-row">
          <button
            type="button"
            className="btn-primary"
            onClick={handleCompare}
            disabled={loading || !input.trim() || compareCandidates.length < 2 || compareModels.length < 2}
          >
            ⚖️ Compare {compareModels.length >= 2 ? compareModels.length : 2} models
          </button>
        </div>
      )}

      {compareResults && (
        <div className="results-section">
          {compareResults.map((entry) => (
            <div className="result-card" key={entry.model}>
              <div className="result-header">
                <h4>{entry.model}</h4>
                {entry.result?.prompt && (
                  <button className="btn-icon" onClick={() => handleCopy(entry.result.prompt)}>
                    <Copy size={16} />
                  </button>
                )}
              </div>
              {entry.error && <p className="result-text muted">⚠️ {entry.error}</p>}
              {entry.result?.prompt && <p className="result-text">{entry.result.prompt}</p>}
            </div>
          ))}
        </div>
      )}

      <div className="button-row">
        <button
          className="btn-primary btn-large"
          onClick={handleQuickGenerate}
          disabled={!input.trim()}
        >
          <Wand2 size={18} />
          Quick Generate
        </button>
        <button
          className="btn-secondary btn-large"
          onClick={handleGenerate}
          disabled={!input.trim() || loading}
          title="Uses AI for smarter enhancement (requires LLM)"
        >
          {loading ? (
            <>
              <Loader2 size={18} className="spin" />
              Generating...
              <LLMQueueIndicator queuePosition={llm.queuePosition} isLoading={llm.isLoading} />
            </>
          ) : (
            <>
              <Sparkles size={18} />
              AI Enhance
            </>
          )}
        </button>
      </div>

      {error && (
        <div className="error-message">
          ⚠️ {error}
        </div>
      )}

      {result && (
        <div className="results-section">
          {result.llm_used === false && (
            <div className="error-message">
              ⚠️ LLM unreachable or timed out — this is a template fallback, the output is
              barely enhanced. Try again.
            </div>
          )}
          <div className="result-card">
            <div className="result-header">
              <h4>✨ Enhanced Prompt</h4>
              <button className="btn-icon" onClick={() => handleCopy(result.prompt)}>
                <Copy size={16} />
              </button>
            </div>
            <p className="result-text">{result.prompt}</p>
          </div>

          {result.scene && (
            <div className="result-card">
              <div className="result-header">
                <h4>🎲 Rolled scene</h4>
              </div>
              <p className="result-text muted" style={{ fontSize: '12px' }}>
                {[result.scene.place, result.scene.lighting, result.scene.clothes, result.scene.style_pack]
                  .filter(Boolean)
                  .join(' · ')}
              </p>
              <ul style={{ margin: '6px 0 0', paddingLeft: '18px', fontSize: '12px' }}>
                {(result.scene.shots || []).map((shot) => (
                  <li key={shot.index}>
                    <strong>{shot.stage}</strong> {shot.start_s}–{shot.end_s}s:{' '}
                    {(shot.actions || []).join('; ') || 'hold the moment'}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {result.negative_prompt && (
            <div className="result-card">
              <div className="result-header">
                <h4>🚫 Negative Prompt</h4>
                <button className="btn-icon" onClick={() => handleCopy(result.negative_prompt)}>
                  <Copy size={16} />
                </button>
              </div>
              <p className="result-text muted">{result.negative_prompt}</p>
            </div>
          )}

          {result.motion_prompt && (
            <div className="result-card">
              <div className="result-header">
                <h4>🎬 Motion Prompt</h4>
                <button className="btn-icon" onClick={() => handleCopy(result.motion_prompt)}>
                  <Copy size={16} />
                </button>
              </div>
              <p className="result-text">{result.motion_prompt}</p>
            </div>
          )}

          {result.variations && result.variations.length > 0 && (
            <div className="result-card">
              <h4>🔄 Variations</h4>
              {result.variations.map((v, i) => (
                <div key={i} className="variation-item">
                  <p className="result-text">{v}</p>
                  <button className="btn-icon" onClick={() => handleCopy(v)}>
                    <Copy size={16} />
                  </button>
                </div>
              ))}
            </div>
          )}

          {onSendToTool && (
            <button className="btn-primary" onClick={() => onSendToTool(result)}>
              <Send size={16} />
              Send to Generator
            </button>
          )}
        </div>
      )}

      <style>{`
        .prompt-input {
          width: 100%;
          padding: 12px;
          border-radius: 8px;
          border: 1px solid var(--border-color, #444);
          background: var(--bg-secondary, #1a1a1a);
          color: var(--text-color, #fff);
          font-family: inherit;
          font-size: 14px;
          resize: vertical;
        }
        .style-grid {
          display: grid;
          grid-template-columns: repeat(auto-fill, minmax(120px, 1fr));
          gap: 8px;
        }
        .style-btn {
          padding: 10px 12px;
          border: 1px solid var(--border-color, #444);
          border-radius: 8px;
          background: transparent;
          color: var(--text-color, #fff);
          cursor: pointer;
          transition: all 0.2s;
          font-size: 13px;
        }
        .style-btn:hover {
          border-color: var(--accent-color, #7c3aed);
          background: rgba(124, 58, 237, 0.1);
        }
        .style-btn.active {
          background: var(--accent-color, #7c3aed);
          border-color: var(--accent-color, #7c3aed);
        }
        .options-row {
          display: flex;
          flex-direction: column;
          gap: 8px;
        }
        .checkbox-label {
          display: flex;
          align-items: center;
          gap: 8px;
          cursor: pointer;
        }
        .checkbox-label input {
          width: 16px;
          height: 16px;
        }
        .button-row {
          display: flex;
          gap: 12px;
          margin-top: 16px;
        }
        .btn-large {
          flex: 1;
          padding: 14px 20px;
          font-size: 15px;
        }
        .results-section {
          margin-top: 24px;
          display: flex;
          flex-direction: column;
          gap: 16px;
        }
        .result-card {
          background: var(--bg-secondary, #1a1a1a);
          border: 1px solid var(--border-color, #444);
          border-radius: 12px;
          padding: 16px;
        }
        .result-header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 8px;
        }
        .result-header h4 {
          margin: 0;
          font-size: 14px;
        }
        .result-text {
          margin: 0;
          line-height: 1.5;
          word-break: break-word;
        }
        .result-text.muted {
          color: var(--text-muted, #888);
        }
        .variation-item {
          display: flex;
          justify-content: space-between;
          align-items: flex-start;
          gap: 12px;
          padding: 8px 0;
          border-bottom: 1px solid var(--border-color, #333);
        }
        .variation-item:last-child {
          border-bottom: none;
        }
        .btn-icon {
          background: none;
          border: none;
          color: var(--text-muted, #888);
          cursor: pointer;
          padding: 4px;
          border-radius: 4px;
        }
        .btn-icon:hover {
          color: var(--text-color, #fff);
          background: var(--bg-hover, #333);
        }
        .error-message {
          padding: 12px;
          background: rgba(239, 68, 68, 0.1);
          border: 1px solid rgba(239, 68, 68, 0.3);
          border-radius: 8px;
          color: #ef4444;
          margin-top: 12px;
        }
        .spin {
          animation: spin 1s linear infinite;
        }
        @keyframes spin {
          from { transform: rotate(0deg); }
          to { transform: rotate(360deg); }
        }
      `}</style>
    </div>
  )
}
