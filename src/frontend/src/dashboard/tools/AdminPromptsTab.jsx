import { useState, useEffect, useCallback } from 'react'
import { useAuth } from '../../contexts/AuthContext'
import { apiFetch } from '../../api'
import {
  ScrollText, RefreshCw, Plus, RotateCcw, AlertCircle,
} from 'lucide-react'

const EMPTY_FORM = {
  key: '',
  name: '',
  description: '',
  text: '',
}

// Prompt keys must be lowercase-kebab: lowercase letters/digits separated by
// single hyphens (e.g. "h3-scene-style"). Validated client-side on creation;
// the key is immutable once the prompt exists (it is the URL parameter).
const KEY_PATTERN = /^[a-z0-9]+(-[a-z0-9]+)*$/

export default function AdminPromptsTab() {
  const { isAdmin } = useAuth()
  const [prompts, setPrompts] = useState([]) // [{ key, name, description, text, customized }]
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState(null)
  const [ok, setOk] = useState(null)
  const [showForm, setShowForm] = useState(false)
  const [editing, setEditing] = useState(null) // prompt key being edited
  const [form, setForm] = useState({ ...EMPTY_FORM })
  const [keyInvalid, setKeyInvalid] = useState(false)

  const fetchPrompts = useCallback(async () => {
    try {
      setLoading(true)
      const resp = await apiFetch('/api/admin/prompts')
      if (!resp.ok) throw new Error('Failed to fetch system prompts')
      const data = await resp.json()
      const entries = Object.entries(data.prompts || {})
        .map(([key, p]) => ({ key, ...p }))
        .sort((a, b) => a.key.localeCompare(b.key))
      setPrompts(entries)
      setError(null)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (isAdmin) fetchPrompts()
  }, [isAdmin, fetchPrompts])

  const openCreate = () => {
    setForm({ ...EMPTY_FORM })
    setEditing(null)
    setKeyInvalid(false)
    setShowForm(true)
  }

  const openEdit = (p) => {
    setForm({
      key: p.key,
      name: p.name || '',
      description: p.description || '',
      text: p.text || '',
    })
    setEditing(p.key)
    setKeyInvalid(false)
    setShowForm(true)
  }

  const closeForm = () => {
    setShowForm(false)
    setEditing(null)
    setKeyInvalid(false)
  }

  const save = async (e) => {
    e.preventDefault()
    setError(null)
    setOk(null)

    const key = editing || form.key.trim()
    // Client-side validation: key format on creation, name and text required.
    if (!editing && !KEY_PATTERN.test(key)) {
      setKeyInvalid(true)
      setError('Key must be lowercase kebab-case (a-z, 0-9, single hyphens), e.g. "h3-scene-style"')
      return
    }
    if (!form.name.trim() || !form.text.trim()) {
      setError('Name and prompt text are required')
      return
    }

    setSaving(true)
    try {
      const resp = await apiFetch(`/api/admin/prompts/${encodeURIComponent(key)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: form.name.trim(),
          description: form.description.trim(),
          text: form.text,
        }),
      })
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}))
        // FastAPI validation errors (HTTP 422) surface as { detail: [{ msg, loc }, ...] },
        // whereas custom HTTPException uses { detail: "..." }. Handle both so the user
        // sees the actual field-level message instead of a generic failure.
        let message = body.detail
        if (Array.isArray(body.detail)) {
          message = body.detail
            .map(d => (d.loc ? `${d.loc.slice(-1)[0]}: ${d.msg}` : d.msg))
            .join('; ')
        }
        throw new Error(message || 'Failed to save prompt')
      }
      setOk(editing ? 'Prompt saved' : 'Prompt created')
      closeForm()
      fetchPrompts()
    } catch (err) {
      setError(err.message)
    } finally {
      setSaving(false)
    }
  }

  const resetToDefault = async (p) => {
    if (!window.confirm(`Reset prompt '${p.name || p.key}' to the built-in default?`)) return
    try {
      const resp = await apiFetch(`/api/admin/prompts/${encodeURIComponent(p.key)}`, {
        method: 'DELETE',
      })
      if (!resp.ok) throw new Error('Failed to reset prompt')
      setOk('Prompt reset to the built-in default')
      if (editing === p.key) closeForm()
      fetchPrompts()
    } catch (err) {
      setError(err.message)
    }
  }

  if (!isAdmin) {
    return (
      <div style={{ padding: '2rem', textAlign: 'center' }}>
        <AlertCircle size={48} style={{ color: '#ef4444', marginBottom: '1rem' }} />
        <h3>Access Denied</h3>
      </div>
    )
  }

  const editingEntry = editing ? prompts.find(p => p.key === editing) : null

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem', marginTop: '1rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <h3 style={{ margin: 0 }}>System Prompts</h3>
        <div style={{ display: 'flex', gap: '0.5rem' }}>
          <button
            onClick={fetchPrompts}
            style={{
              background: 'var(--bg-input)', border: '1px solid var(--border-color)',
              color: 'var(--text-primary)', padding: '0.5rem 0.9rem', borderRadius: '6px',
              cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '0.4rem',
            }}
          >
            <RefreshCw size={15} /> Refresh
          </button>
          <button
            onClick={openCreate}
            style={{
              background: 'var(--accent-color)', border: 'none', color: 'white',
              padding: '0.5rem 0.9rem', borderRadius: '6px', cursor: 'pointer',
              display: 'flex', alignItems: 'center', gap: '0.4rem', fontWeight: 600,
            }}
          >
            <Plus size={15} /> New Prompt
          </button>
        </div>
      </div>

      {error && (
        <div style={{ padding: '0.75rem 1rem', background: 'rgba(239,68,68,0.12)', border: '1px solid #ef4444', borderRadius: '6px', color: '#ef4444', fontSize: '0.85rem' }}>
          ⚠️ {error}
        </div>
      )}
      {ok && (
        <div style={{ padding: '0.75rem 1rem', background: 'rgba(16,185,129,0.12)', border: '1px solid #10b981', borderRadius: '6px', color: '#10b981', fontSize: '0.85rem' }}>
          ✅ {ok}
        </div>
      )}

      {/* Create/Edit form */}
      {showForm && (
        <form onSubmit={save} style={{
          background: 'var(--bg-card)', border: '1px solid var(--border-color)',
          borderRadius: '8px', padding: '1.25rem', display: 'flex', flexDirection: 'column', gap: '0.9rem',
        }}>
          <div style={{ fontWeight: 600 }}>
            {editing ? `Edit prompt: ${editing}` : 'New prompt'}
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.9rem' }}>
            <label style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem', fontSize: '0.8rem' }}>
              Key (unique, immutable)
              <input
                value={form.key}
                disabled={!!editing}
                onChange={(e) => {
                  setForm({ ...form, key: e.target.value })
                  setKeyInvalid(false)
                }}
                style={{ ...inputStyle, opacity: editing ? 0.5 : 1 }}
                placeholder="my-custom-prompt"
              />
              {keyInvalid && (
                <span style={{ color: '#ef4444', fontSize: '0.72rem' }}>
                  Must be lowercase kebab-case: a-z, 0-9, single hyphens.
                </span>
              )}
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem', fontSize: '0.8rem' }}>
              Name
              <input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })}
                style={inputStyle} placeholder="H3 Cinematic Scenes" />
            </label>
          </div>
          <label style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem', fontSize: '0.8rem' }}>
            Description
            <input value={form.description} onChange={(e) => setForm({ ...form, description: e.target.value })}
              style={inputStyle} placeholder="Short description shown in the admin list" />
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem', fontSize: '0.8rem' }}>
            Prompt text
            <textarea
              value={form.text}
              onChange={(e) => setForm({ ...form, text: e.target.value })}
              rows={14}
              style={textareaStyle}
              placeholder={'Full system prompt text — multi-line supported.'}
            />
          </label>

          <div style={{ display: 'flex', gap: '0.6rem', justifyContent: 'space-between', alignItems: 'center' }}>
            {editingEntry?.customized ? (
              <button type="button" onClick={() => resetToDefault(editingEntry)}
                style={{
                  background: 'transparent', border: '1px solid var(--border-color)',
                  padding: '0.5rem 0.9rem', borderRadius: '6px', cursor: 'pointer',
                  color: '#f59e0b', display: 'flex', alignItems: 'center', gap: '0.4rem',
                }}
                title="Delete the stored override and restore the built-in default">
                <RotateCcw size={14} /> Reset to default
              </button>
            ) : <span />}
            <div style={{ display: 'flex', gap: '0.6rem' }}>
              <button type="button" onClick={closeForm}
                style={{ background: 'transparent', border: '1px solid var(--border-color)', padding: '0.5rem 1rem', borderRadius: '6px', cursor: 'pointer', color: 'var(--text-primary)' }}>
                Cancel
              </button>
              <button type="submit" disabled={saving}
                style={{ background: 'var(--accent-color)', border: 'none', padding: '0.5rem 1.2rem', borderRadius: '6px', cursor: 'pointer', color: 'white', fontWeight: 600 }}>
                {saving ? 'Saving...' : 'Save'}
              </button>
            </div>
          </div>
        </form>
      )}

      {/* List */}
      {loading ? (
        <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>Loading...</div>
      ) : prompts.length === 0 ? (
        <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>No system prompts found.</div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
          {prompts.map((p) => (
            <div key={p.key} onClick={() => openEdit(p)} style={{
              background: 'var(--bg-card)', border: '1px solid var(--border-color)',
              borderRadius: '8px', padding: '1rem', cursor: 'pointer',
            }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '1rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', minWidth: 0 }}>
                  <ScrollText size={18} style={{ color: 'var(--text-muted)', flexShrink: 0 }} />
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontWeight: 600, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      {p.name || p.key}
                      {p.customized && (
                        <span style={{
                          padding: '0.1rem 0.5rem', borderRadius: '20px', fontSize: '0.65rem',
                          fontWeight: 600, background: 'rgba(245,158,11,0.15)',
                          border: '1px solid #f59e0b', color: '#f59e0b',
                        }}>
                          customized
                        </span>
                      )}
                    </div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                      key: {p.key}
                    </div>
                  </div>
                </div>
                {p.customized && (
                  <button
                    onClick={(e) => { e.stopPropagation(); resetToDefault(p) }}
                    title="Reset to default"
                    style={{ background: 'transparent', border: '1px solid var(--border-color)', borderRadius: '6px', padding: '0.35rem 0.6rem', cursor: 'pointer', color: '#f59e0b', flexShrink: 0 }}>
                    <RotateCcw size={14} />
                  </button>
                )}
              </div>
              {p.description && (
                <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: '0.5rem' }}>
                  {p.description}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

const inputStyle = {
  background: 'var(--bg-input)',
  border: '1px solid var(--border-color)',
  color: 'var(--text-primary)',
  padding: '0.5rem 0.7rem',
  borderRadius: '6px',
  fontSize: '0.85rem',
  boxSizing: 'border-box',
}

// Prompt texts are long multi-line strings: a large monospace textarea with
// vertical resize. Textareas preserve newlines in the controlled value.
const textareaStyle = {
  ...inputStyle,
  minHeight: '320px',
  resize: 'vertical',
  fontFamily: 'monospace',
  lineHeight: 1.5,
  width: '100%',
}
