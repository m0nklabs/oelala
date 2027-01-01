/** H3 reference-to-video limits, labels and payload. */
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

const { generateMock } = vi.hoisted(() => ({ generateMock: vi.fn() }))

vi.mock('../../../api', () => ({
  apiFetch: vi.fn(),
}))
vi.mock('../../../contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'user-1' }, requestLogin: vi.fn() }),
}))
vi.mock('../../../contexts/NSFWContext', () => ({
  useNSFW: () => ({ nsfwEnabled: false }),
}))
vi.mock('../../../hooks/useGeneration', () => ({
  default: () => ({ generate: generateMock, loading: false, error: null }),
}))
vi.mock('../../../components/InfoTooltip', () => ({
  default: ({ text, ariaLabel }) => (
    <span
      data-testid="info-tooltip"
      title={text}
      role="button"
      tabIndex={0}
      aria-label={ariaLabel || 'More information'}
    />
  ),
}))
vi.mock('../MyMediaTool', () => ({
  default: ({ filter, selectionMode, multiSelect, onSelectItems }) => {
    if (!selectionMode || !multiSelect || !onSelectItems) return null
    const itemsByFilter = {
      image: [
        { filename: 'creation-a.png', url: '/media/creation-a.png', type: 'image' },
        { filename: 'creation-b.jpg', url: '/media/creation-b.jpg', type: 'image' },
      ],
      video: [
        { filename: 'creation-a.mp4', url: '/media/creation-a.mp4', type: 'video' },
        { filename: 'creation-b.webm', url: '/media/creation-b.webm', type: 'video' },
      ],
      audio: [
        { filename: 'creation-a.wav', url: '/media/creation-a.wav', type: 'audio' },
        { filename: 'creation-b.mp3', url: '/media/creation-b.mp3', type: 'audio' },
      ],
    }
    return (
      <>
        <button type="button" onClick={() => onSelectItems(itemsByFilter[filter] || [])}>
          mock-add-selected
        </button>
        <button
          type="button"
          onClick={() =>
            onSelectItems([
              {
                filename:
                  filter === 'image' ? 'bad.gif' : filter === 'video' ? 'bad.ogg' : 'bad.wma',
                url: `/media/${filter === 'image' ? 'bad.gif' : filter === 'video' ? 'bad.ogg' : 'bad.wma'}`,
                type: filter === 'video' ? 'video' : filter === 'audio' ? 'audio' : 'image',
              },
            ])
          }
        >
          mock-add-unsupported
        </button>
        <button
          type="button"
          onClick={() =>
            onSelectItems([
              {
                filename: 'bad.png',
                url: '/media/bad.png',
                type: 'image',
              },
            ])
          }
        >
          mock-add-bad-mime
        </button>
        <button
          type="button"
          onClick={() =>
            onSelectItems([
              {
                filename: 'bad.gif',
                url: '/media/bad.gif',
                type: 'image',
              },
              {
                filename: 'creation-a.png',
                url: '/media/creation-a.png',
                type: 'image',
              },
            ])
          }
        >
          mock-add-first-bad
        </button>
        <button
          type="button"
          onClick={() =>
            onSelectItems([
              {
                filename: 'huge.png',
                url: '/media/huge.png',
                type: 'image',
              },
              {
                filename: 'creation-a.png',
                url: '/media/creation-a.png',
                type: 'image',
              },
            ])
          }
        >
          mock-add-oversized-first
        </button>
        <button
          type="button"
          onClick={() =>
            onSelectItems([
              {
                filename: 'cross.mp4',
                url: '/media/cross.mp4',
                type: 'video',
              },
            ])
          }
        >
          mock-add-alias-cross
        </button>
        <button
          type="button"
          onClick={() =>
            onSelectItems([
              {
                filename: 'medium.png',
                url: '/media/medium.png',
                type: 'image',
              },
            ])
          }
        >
          mock-add-medium
        </button>
        <button
          type="button"
          onClick={() =>
            onSelectItems([
              {
                filename: 'huge-sized.png',
                url: '/media/huge-sized.png',
                type: 'image',
                size: 191 * 1024 * 1024,
              },
              {
                filename: 'creation-a.png',
                url: '/media/creation-a.png',
                type: 'image',
              },
            ])
          }
        >
          mock-add-oversized-sized-first
        </button>
        <button
          type="button"
          onClick={() =>
            onSelectItems([
              {
                url: '/media/abc123',
                type: 'image',
              },
            ])
          }
        >
          mock-add-no-filename
        </button>
        <button
          type="button"
          onClick={() =>
            onSelectItems([
              {
                url: '/media/constructor',
                type: 'image',
              },
            ])
          }
        >
          mock-add-prototype
        </button>
      </>
    )
  },
}))

import { apiFetch } from '../../../api'
import VideoToVideoTool from '../VideoToVideoTool'

const fileInput = (container, accept) =>
  container.querySelector(`input[type="file"][accept="${accept}"]`)

const makeFile = (name, type) => new File(['test-media'], name, { type })

const addFiles = (container, accept, files) => {
  const input = fileInput(container, accept)
  expect(input).toBeTruthy()
  fireEvent.change(input, { target: { files } })
}

const images = (count) =>
  Array.from({ length: count }, (_, i) =>
    makeFile(`picture-${i + 1}.png`, 'image/png')
  )
const videos = (count) =>
  Array.from({ length: count }, (_, i) =>
    makeFile(`video-${i + 1}.mp4`, 'video/mp4')
  )
const audios = (count) =>
  Array.from({ length: count }, (_, i) =>
    makeFile(`audio-${i + 1}.wav`, 'audio/wav')
  )

describe('VideoToVideoTool H3 reference inputs', () => {
  beforeEach(() => {
    apiFetch.mockReset()
    apiFetch.mockImplementation(async (url) => {
      if (typeof url === 'string' && url.startsWith('/media/')) {
        if (url === '/media/huge.png') {
          const blob = new Blob(['media'], { type: 'image/png' })
          Object.defineProperty(blob, 'size', { value: 191 * 1024 * 1024 })
          return { ok: true, blob: async () => blob }
        }
        if (url === '/media/medium.png' || url === '/media/huge-sized.png') {
          const blob = new Blob(['media'], { type: 'image/png' })
          Object.defineProperty(blob, 'size', {
            value:
              url === '/media/medium.png'
                ? 20 * 1024 * 1024
                : 191 * 1024 * 1024,
          })
          return { ok: true, blob: async () => blob }
        }
        // creation-a has a real Content-Type (primary MIME path); creation-b
        // comes back as octet-stream (extension fallback); bad.png is served
        // with an unsupported MIME despite its supported extension.
        const mime =
          {
            '/media/creation-a.png': 'image/png',
            '/media/creation-a.mp4': 'video/mp4',
            '/media/creation-a.wav': 'audio/wav',
            '/media/bad.png': 'image/gif',
            '/media/cross.mp4': 'image/jpg',
          }[url] || 'application/octet-stream'
        return {
          ok: true,
          blob: async () => new Blob(['media'], { type: mime }),
        }
      }
      return { ok: true, json: async () => ({}) }
    })
    generateMock.mockReset()
    generateMock.mockResolvedValue({
      prompt_id: 'prompt-1',
      compute_target: 'cloud',
    })
  })

  it('accepts 6 images, 3 videos and 3 audio within the 12-file total', async () => {
    const { container } = render(<VideoToVideoTool />)

    addFiles(container, 'image/png,image/jpeg,image/webp', images(6))
    addFiles(container, 'video/*', videos(3))
    addFiles(container, 'audio/*', audios(3))

    expect(screen.getAllByText('Picture 6').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Video 3').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Audio 3').length).toBeGreaterThan(0)
    expect(screen.getByText('12/12 files')).toBeTruthy()

    const prompt = screen.getByPlaceholderText(/Use <Picture 1>/)
    fireEvent.change(prompt, { target: { value: 'Keep <Video 1> camera and <Audio 1> voice' } })
    fireEvent.click(screen.getByRole('button', { name: /Generate Reference Video/i }))

    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    const payload = generateMock.mock.calls[0][0]
    expect(payload.input_images).toHaveLength(6)
    expect(payload.input_videos).toHaveLength(3)
    expect(payload.input_audios).toHaveLength(3)
    expect(payload.input_video).toBeUndefined()
    expect(payload.input_audio).toBeUndefined()
    expect(payload.adapter_hint).toBe('minimax-h3-cloud-r2v')
    expect(payload.frames).toBe(124)
    expect(payload.fps).toBe(24)
    expect(payload.steps).toBe(4)
    expect(payload.prompt).toBe('Keep <Video 1> camera and <Audio 1> voice')
  })

  it('accepts the per-type maximum of 9 images when no other media is present', async () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'image/png,image/jpeg,image/webp', images(10))

    expect(screen.getAllByText('Picture 9').length).toBeGreaterThan(0)
    expect(screen.queryByText('Picture 10')).toBeNull()
    expect(screen.getByText(/1 file ignored \(maximum 9 reference images\)/)).toBeTruthy()
    expect(screen.getByText('9/12 files')).toBeTruthy()
  })

  it('rejects a fourth reference video and keeps the first three', async () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'video/*', videos(4))

    expect(screen.getAllByText('Video 3').length).toBeGreaterThan(0)
    expect(screen.queryByText('Video 4')).toBeNull()
    expect(screen.getByText(/1 file ignored \(maximum 3 reference videos\)/)).toBeTruthy()
    expect(screen.getByText('3/12 files')).toBeTruthy()
  })

  it('rejects extra files once the 12-file total is reached', () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'image/png,image/jpeg,image/webp', images(9))
    addFiles(container, 'video/*', videos(3))
    expect(screen.getByText('12/12 files')).toBeTruthy()

    addFiles(container, 'audio/*', audios(1))
    expect(screen.queryByText('Audio 1')).toBeNull()
    expect(screen.getByText(/Maximum 12 reference files in total/)).toBeTruthy()
  })

  it('rejects audio without a visual reference', () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'audio/*', audios(1))

    expect(screen.getByText(/Reference audio requires at least one reference image or video/)).toBeTruthy()
    expect(screen.queryByText('Audio 1')).toBeNull()
    expect(screen.getByRole('button', { name: /Generate Reference Video/i }).disabled).toBe(true)
  })

  it('removes dependent audio when the last visual reference is removed', () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'image/png,image/jpeg,image/webp', images(1))
    addFiles(container, 'audio/*', audios(1))
    expect(screen.getAllByText('Audio 1').length).toBeGreaterThan(0)

    fireEvent.click(screen.getByTitle('Remove reference image'))
    expect(screen.queryByText('Audio 1')).toBeNull()
    expect(screen.getByText(/Reference audio removed: audio requires an image or video reference/)).toBeTruthy()
  })

  it('rejects references that exceed the total size limit', () => {
    const { container } = render(<VideoToVideoTool />)
    const huge = makeFile('huge.png', 'image/png')
    Object.defineProperty(huge, 'size', { value: 191 * 1024 * 1024 })
    addFiles(container, 'image/png,image/jpeg,image/webp', [huge])

    expect(screen.getByText(/Reference media is too large/)).toBeTruthy()
    expect(screen.queryByText('Picture 1')).toBeNull()
    expect(screen.getByText('0/12 files')).toBeTruthy()
  })

  it('adds multiple reference images picked from My Creations', async () => {
    render(<VideoToVideoTool />)

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    expect(screen.getByText('Select reference images')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-selected' }))

    await waitFor(() => expect(screen.getByText('2/12 files')).toBeTruthy())
    expect(screen.getAllByText('Picture 2').length).toBeGreaterThan(0)
    expect(screen.queryByText('Select reference images')).toBeNull()

    const prompt = screen.getByPlaceholderText(/Use <Picture 1>/)
    fireEvent.change(prompt, { target: { value: 'Use <Picture 1> and <Picture 2>' } })
    fireEvent.click(screen.getByRole('button', { name: /Generate Reference Video/i }))
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    const payload = generateMock.mock.calls[0][0]
    expect(payload.input_images).toHaveLength(2)
    expect(payload.input_images[0]).toMatch(/^data:image\/png;base64,/)
    expect(payload.input_images[1]).toMatch(/^data:image\/jpeg;base64,/)
  })

  it('adds multiple reference videos picked from My Creations', async () => {
    render(<VideoToVideoTool />)

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference videos from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-selected' }))

    await waitFor(() => expect(screen.getByText('2/12 files')).toBeTruthy())
    expect(screen.getAllByText('Video 2').length).toBeGreaterThan(0)

    const prompt = screen.getByPlaceholderText(/Use <Picture 1>/)
    fireEvent.change(prompt, { target: { value: 'Use <Video 1> and <Video 2>' } })
    fireEvent.click(screen.getByRole('button', { name: /Generate Reference Video/i }))
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    const payload = generateMock.mock.calls[0][0]
    expect(payload.input_videos).toHaveLength(2)
    expect(payload.input_videos[0]).toMatch(/^data:video\/mp4;base64,/)
    expect(payload.input_videos[1]).toMatch(/^data:video\/webm;base64,/)
  })

  it('adds multiple audio clips from My Creations after a visual reference', async () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'image/png,image/jpeg,image/webp', images(1))

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference audio from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-selected' }))

    await waitFor(() => expect(screen.getByText('3/12 files')).toBeTruthy())
    expect(screen.getAllByText('Audio 2').length).toBeGreaterThan(0)

    const prompt = screen.getByPlaceholderText(/Use <Picture 1>/)
    fireEvent.change(prompt, { target: { value: 'Use <Audio 1> and <Audio 2>' } })
    fireEvent.click(screen.getByRole('button', { name: /Generate Reference Video/i }))
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    const payload = generateMock.mock.calls[0][0]
    expect(payload.input_audios).toHaveLength(2)
    expect(payload.input_audios[0]).toMatch(/^data:audio\/wav;base64,/)
    expect(payload.input_audios[1]).toMatch(/^data:audio\/mpeg;base64,/)
  })

  it('clamps My Creations picks to the remaining per-kind room before fetching', async () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'image/png,image/jpeg,image/webp', images(8))

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-selected' }))

    await waitFor(() => expect(screen.getByText('9/12 files')).toBeTruthy())
    expect(screen.getByText(/1 file ignored \(maximum 9 reference images\)/)).toBeTruthy()
    const mediaFetches = apiFetch.mock.calls.filter(
      ([url]) => typeof url === 'string' && url.startsWith('/media/')
    )
    expect(mediaFetches).toHaveLength(1)
  })

  it('clamps My Creations picks to the remaining total room before fetching', async () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'image/png,image/jpeg,image/webp', images(5))
    addFiles(container, 'video/*', videos(3))
    addFiles(container, 'audio/*', audios(3))

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-selected' }))

    await waitFor(() => expect(screen.getByText('12/12 files')).toBeTruthy())
    expect(screen.getByText(/1 file ignored \(maximum 12 files total\)/)).toBeTruthy()
    const mediaFetches = apiFetch.mock.calls.filter(
      ([url]) => typeof url === 'string' && url.startsWith('/media/')
    )
    expect(mediaFetches).toHaveLength(1)
  })

  it('rejects unsupported creation formats instead of relabelling them', async () => {
    render(<VideoToVideoTool />)

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-unsupported' }))

    await waitFor(() =>
      expect(screen.getByText(/1 creation ignored \(unsupported format\)/)).toBeTruthy()
    )
    expect(screen.queryByText('Picture 1')).toBeNull()
    expect(screen.getByText('0/12 files')).toBeTruthy()
  })

  it('rejects a supported extension served with an unsupported MIME type', async () => {
    render(<VideoToVideoTool />)

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-bad-mime' }))

    await waitFor(() =>
      expect(screen.getByText(/1 creation ignored \(unsupported format\)/)).toBeTruthy()
    )
    expect(screen.queryByText('Picture 1')).toBeNull()
    expect(screen.getByText('0/12 files')).toBeTruthy()
  })

  it('keeps scanning picks when an unsupported early pick does not consume room', async () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'image/png,image/jpeg,image/webp', images(8))

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-first-bad' }))

    await waitFor(() => expect(screen.getByText('9/12 files')).toBeTruthy())
    expect(screen.getAllByText('Picture 9').length).toBeGreaterThan(0)
    expect(screen.getByText(/1 creation ignored \(unsupported format\)/)).toBeTruthy()
    expect(screen.queryByText(/maximum 9 reference images/)).toBeNull()
    const mediaFetches = apiFetch.mock.calls.filter(
      ([url]) => typeof url === 'string' && url.startsWith('/media/')
    )
    expect(mediaFetches).toHaveLength(2)
  })

  it('stops a superseded pick before fetching its remaining items', async () => {
    let rejectFirst
    const firstFetch = new Promise((_, reject) => {
      rejectFirst = reject
    })
    let mediaCalls = 0
    apiFetch.mockImplementation(async (url) => {
      if (typeof url === 'string' && url.startsWith('/media/')) {
        mediaCalls += 1
        if (mediaCalls === 1) return firstFetch
        return {
          ok: true,
          blob: async () => new Blob(['media'], { type: 'application/octet-stream' }),
        }
      }
      return { ok: true, json: async () => ({}) }
    })
    render(<VideoToVideoTool />)

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-selected' }))
    await waitFor(() => expect(mediaCalls).toBe(1))

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-selected' }))
    await waitFor(() => expect(screen.getByText('2/12 files')).toBeTruthy())
    expect(mediaCalls).toBe(3)

    rejectFirst(new Error('stale pick failed'))
    await new Promise((resolve) => setTimeout(resolve, 25))
    expect(mediaCalls).toBe(3)
    expect(screen.getByText('2/12 files')).toBeTruthy()
  })

  it('skips an oversized creation and keeps scanning for a valid pick', async () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'image/png,image/jpeg,image/webp', images(8))

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-oversized-first' }))

    await waitFor(() => expect(screen.getByText('9/12 files')).toBeTruthy())
    expect(screen.getAllByText('Picture 9').length).toBeGreaterThan(0)
    expect(
      screen.getByText(/1 creation ignored \(reference media is too large\)/)
    ).toBeTruthy()
    expect(screen.queryByText(/maximum 9 reference images/)).toBeNull()
    const mediaFetches = apiFetch.mock.calls.filter(
      ([url]) => typeof url === 'string' && url.startsWith('/media/')
    )
    expect(mediaFetches).toHaveLength(2)
  })

  it('rejects cross-kind MIME aliases', async () => {
    render(<VideoToVideoTool />)

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference videos from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-alias-cross' }))

    await waitFor(() =>
      expect(screen.getByText(/1 creation ignored \(unsupported format\)/)).toBeTruthy()
    )
    expect(screen.queryByText('Video 1')).toBeNull()
    expect(screen.getByText('0/12 files')).toBeTruthy()
  })

  it('rejects an audio creation import without a visual reference', async () => {
    const onImportConsumed = vi.fn()
    render(
      <VideoToVideoTool
        pendingImport={{
          item: { filename: 'handoff.wav', url: '/media/handoff.wav' },
        }}
        onImportConsumed={onImportConsumed}
      />
    )

    await waitFor(() =>
      expect(
        screen.getByText(/Reference audio requires at least one reference image or video/)
      ).toBeTruthy()
    )
    expect(screen.queryByText('Audio 1')).toBeNull()
    const mediaFetches = apiFetch.mock.calls.filter(
      ([url]) => typeof url === 'string' && url.startsWith('/media/')
    )
    expect(mediaFetches).toHaveLength(0)
  })

  it('imports an image creation through the dashboard hand-off', async () => {
    const onImportConsumed = vi.fn()
    render(
      <VideoToVideoTool
        pendingImport={{
          item: { filename: 'handoff.png', url: '/media/handoff.png', type: 'image' },
        }}
        onImportConsumed={onImportConsumed}
      />
    )

    await waitFor(() => expect(screen.getByText('1/12 files')).toBeTruthy())
    expect(screen.getAllByText('Picture 1').length).toBeGreaterThan(0)
    expect(onImportConsumed).toHaveBeenCalled()

    const prompt = screen.getByPlaceholderText(/Use <Picture 1>/)
    fireEvent.change(prompt, { target: { value: 'Use <Picture 1>' } })
    fireEvent.click(screen.getByRole('button', { name: /Generate Reference Video/i }))
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    const payload = generateMock.mock.calls[0][0]
    expect(payload.input_images).toHaveLength(1)
    expect(payload.input_images[0]).toMatch(/^data:image\/png;base64,/)
  })

  it('imports an audio creation through the dashboard hand-off after a visual reference', async () => {
    const onImportConsumed = vi.fn()
    const { container, rerender } = render(
      <VideoToVideoTool pendingImport={null} onImportConsumed={onImportConsumed} />
    )
    addFiles(container, 'image/png,image/jpeg,image/webp', images(1))

    rerender(
      <VideoToVideoTool
        pendingImport={{
          item: { filename: 'handoff.wav', url: '/media/handoff.wav' },
        }}
        onImportConsumed={onImportConsumed}
      />
    )

    await waitFor(() => expect(screen.getByText('2/12 files')).toBeTruthy())
    expect(screen.getAllByText('Audio 1').length).toBeGreaterThan(0)

    const prompt = screen.getByPlaceholderText(/Use <Picture 1>/)
    fireEvent.change(prompt, { target: { value: 'Use <Audio 1>' } })
    fireEvent.click(screen.getByRole('button', { name: /Generate Reference Video/i }))
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    const payload = generateMock.mock.calls[0][0]
    expect(payload.input_audios).toHaveLength(1)
    expect(payload.input_audios[0]).toMatch(/^data:audio\/wav;base64,/)
    expect(payload.input_videos).toHaveLength(0)
  })

  it('imports a video creation through the dashboard hand-off', async () => {
    const onImportConsumed = vi.fn()
    render(
      <VideoToVideoTool
        pendingImport={{
          item: { filename: 'handoff.mp4', url: '/media/handoff.mp4', type: 'video/mp4' },
        }}
        onImportConsumed={onImportConsumed}
      />
    )

    await waitFor(() => expect(screen.getByText('1/12 files')).toBeTruthy())
    expect(screen.getAllByText('Video 1').length).toBeGreaterThan(0)

    const prompt = screen.getByPlaceholderText(/Use <Picture 1>/)
    fireEvent.change(prompt, { target: { value: 'Use <Video 1>' } })
    fireEvent.click(screen.getByRole('button', { name: /Generate Reference Video/i }))
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    const payload = generateMock.mock.calls[0][0]
    expect(payload.input_videos).toHaveLength(1)
    expect(payload.input_videos[0]).toMatch(/^data:video\/mp4;base64,/)
    expect(payload.input_images).toHaveLength(0)
  })

  it('counts existing reference bytes when rejecting a picked creation', async () => {
    const { container } = render(<VideoToVideoTool />)
    const largeImage = (name) => {
      const file = makeFile(name, 'image/png')
      Object.defineProperty(file, 'size', { value: 90 * 1024 * 1024 })
      return file
    }
    addFiles(container, 'image/png,image/jpeg,image/webp', [
      largeImage('large-1.png'),
      largeImage('large-2.png'),
    ])
    expect(screen.getByText('2/12 files')).toBeTruthy()

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-medium' }))

    await waitFor(() =>
      expect(
        screen.getByText(/1 creation ignored \(reference media is too large\)/)
      ).toBeTruthy()
    )
    expect(screen.getByText('2/12 files')).toBeTruthy()
    expect(screen.queryByText('Picture 3')).toBeNull()
  })

  it('skips an oversized creation from metadata before fetching it', async () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'image/png,image/jpeg,image/webp', images(8))

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(
      screen.getByRole('button', { name: 'mock-add-oversized-sized-first' })
    )

    await waitFor(() => expect(screen.getByText('9/12 files')).toBeTruthy())
    expect(screen.getAllByText('Picture 9').length).toBeGreaterThan(0)
    expect(
      screen.getByText(/1 creation ignored \(reference media is too large\)/)
    ).toBeTruthy()
    const mediaFetches = apiFetch.mock.calls.filter(
      ([url]) => typeof url === 'string' && url.startsWith('/media/')
    )
    expect(mediaFetches).toHaveLength(1)
  })

  it('recomputes room when references change during a pick', async () => {
    let resolveFirst
    const firstFetch = new Promise((resolve) => {
      resolveFirst = resolve
    })
    let mediaCalls = 0
    apiFetch.mockImplementation(async (url) => {
      if (typeof url === 'string' && url.startsWith('/media/')) {
        mediaCalls += 1
        if (mediaCalls === 1) return firstFetch
        return {
          ok: true,
          blob: async () => new Blob(['media'], { type: 'application/octet-stream' }),
        }
      }
      return { ok: true, json: async () => ({}) }
    })
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'image/png,image/jpeg,image/webp', images(8))

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-selected' }))
    await waitFor(() => expect(mediaCalls).toBe(1))

    fireEvent.click(screen.getAllByTitle('Remove reference image')[0])
    expect(screen.getByText('7/12 files')).toBeTruthy()
    resolveFirst({
      ok: true,
      blob: async () => new Blob(['media'], { type: 'image/png' }),
    })

    await waitFor(() => expect(screen.getByText('9/12 files')).toBeTruthy())
    expect(screen.getAllByText('Picture 9').length).toBeGreaterThan(0)
    expect(screen.queryByText(/maximum 9 reference images/)).toBeNull()
    expect(mediaCalls).toBe(2)
  })

  it('rejects an extensionless creation without a filename when storage returns octet-stream', async () => {
    render(<VideoToVideoTool />)

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-no-filename' }))

    await waitFor(() =>
      expect(screen.getByText(/1 creation ignored \(unsupported format\)/)).toBeTruthy()
    )
    expect(screen.queryByText('Picture 1')).toBeNull()
    expect(screen.getByText('0/12 files')).toBeTruthy()
  })

  it('does not resolve prototype names as creation extensions', async () => {
    render(<VideoToVideoTool />)

    fireEvent.click(
      screen.getByRole('button', { name: /Select reference images from My Creations/i })
    )
    fireEvent.click(screen.getByRole('button', { name: 'mock-add-prototype' }))

    await waitFor(() =>
      expect(screen.getByText(/1 creation ignored \(unsupported format\)/)).toBeTruthy()
    )
    expect(screen.queryByText('Picture 1')).toBeNull()
    expect(screen.getByText('0/12 files')).toBeTruthy()
  })

  it('submits the selected cloud checkpoint', async () => {
    const { container } = render(<VideoToVideoTool />)
    addFiles(container, 'image/png,image/jpeg,image/webp', images(1))

    const checkpoint = screen.getByLabelText('MiniMax-H3 checkpoint')
    const checkpointLabel = container.querySelector('label[for="h3-checkpoint"]')
    expect(checkpointLabel).toBeTruthy()
    expect(checkpointLabel.textContent).toBe('Checkpoint')
    expect(checkpoint.value).toBe('eros_int8_turbo')
    expect(screen.getByText(/NSFW finetune trained for reference inputs/)).toBeTruthy()
    const checkpointValues = [...checkpoint.options].map((option) => option.value)
    expect(checkpointValues).not.toContain('sulphur')
    expect(checkpointValues).not.toContain('sulphur_w4a8')

    fireEvent.change(checkpoint, { target: { value: 'eros_int8' } })
    const prompt = screen.getByPlaceholderText(/Use <Picture 1>/)
    fireEvent.change(prompt, { target: { value: 'Use <Picture 1>' } })
    fireEvent.click(screen.getByRole('button', { name: /Generate Reference Video/i }))

    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    const payload = generateMock.mock.calls[0][0]
    expect(payload.adapter_hint).toBe('minimax-h3-cloud-r2v')
    expect(payload.model_variant).toBe('eros_int8')
  })

  it('keeps local mode on the official weights without a checkpoint selector', async () => {
    const { container } = render(<VideoToVideoTool />)
    fireEvent.click(screen.getByRole('button', { name: /Windows PC/i }))
    addFiles(container, 'image/png,image/jpeg,image/webp', images(1))

    expect(screen.queryByLabelText('MiniMax-H3 checkpoint')).toBeNull()
    expect(container.querySelector('label[for="h3-checkpoint"]')).toBeNull()
    expect(
      screen.getByText(/Local mode always runs the official weights/i)
    ).toBeTruthy()

    const prompt = screen.getByPlaceholderText(/Use <Picture 1>/)
    fireEvent.change(prompt, { target: { value: 'Use <Picture 1>' } })
    fireEvent.click(screen.getByRole('button', { name: /Generate Reference Video/i }))

    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    const payload = generateMock.mock.calls[0][0]
    expect(payload.adapter_hint).toBe('minimax-h3-local-r2v')
    expect(payload.model_variant).toBeUndefined()
  })

  const submitSequence = async (container, { variant, local = false } = {}) => {
    apiFetch.mockImplementation(async (url, options) => {
      if (url === '/v2/h3/sequence' && options?.method === 'POST') {
        return {
          ok: true,
          json: async () => ({ sequence_id: 'h3seq-1', status: 'completed' }),
        }
      }
      return { ok: true, json: async () => ({}) }
    })
    if (local) {
      fireEvent.click(screen.getByRole('button', { name: /Windows PC/i }))
    } else if (variant) {
      fireEvent.change(screen.getByLabelText('MiniMax-H3 checkpoint'), {
        target: { value: variant },
      })
    }
    addFiles(container, 'image/png,image/jpeg,image/webp', images(1))
    fireEvent.click(screen.getByRole('button', { name: 'Multi-scene sequence' }))
    fireEvent.change(screen.getByPlaceholderText(/Describe scene 1/), {
      target: { value: 'Scene one with <Picture 1>' },
    })
    fireEvent.change(screen.getByPlaceholderText(/Describe scene 2/), {
      target: { value: 'Scene two with <Picture 1>' },
    })
    fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

    await waitFor(() =>
      expect(
        apiFetch.mock.calls.some(
          ([url, options]) => url === '/v2/h3/sequence' && options?.method === 'POST'
        )
      ).toBe(true)
    )
    const call = apiFetch.mock.calls.find(
      ([url, options]) => url === '/v2/h3/sequence' && options?.method === 'POST'
    )
    return JSON.parse(call[1].body)
  }

  it('submits the selected cloud checkpoint in sequence mode', async () => {
    const { container } = render(<VideoToVideoTool />)
    const body = await submitSequence(container, { variant: 'eros' })
    expect(body.adapter_hint).toBe('minimax-h3-cloud-r2v')
    expect(body.model_variant).toBe('eros')
  })

  it('omits model_variant for local sequence submissions', async () => {
    const { container } = render(<VideoToVideoTool />)
    const body = await submitSequence(container, { local: true })
    expect(body.adapter_hint).toBe('minimax-h3-local-r2v')
    expect(body.model_variant).toBeUndefined()
  })

  it('renders compact reference cards with icon-only pickers and tooltip guidance', () => {
    const { container } = render(<VideoToVideoTool />)

    expect(screen.queryByText('Reference Images (identity, appearance, style)')).toBeNull()
    expect(screen.queryByText('Reference Videos (motion, camera, soundtrack)')).toBeNull()
    expect(screen.queryByText('Reference Audio (optional)')).toBeNull()

    expect(
      screen.getByTitle(/Combine up to 9 pictures, 3 videos and 3 audio clips \(12 files total\)/)
    ).toBeTruthy()
    expect(screen.getByTitle(/Motion, camera and soundtrack references/)).toBeTruthy()
    expect(screen.getByTitle(/Identity, appearance and style references/)).toBeTruthy()
    expect(screen.getByTitle(/Optional standalone audio/)).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Reference Videos help' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Reference Prompt help' })).toBeTruthy()

    for (const name of [
      'Select reference images from My Creations',
      'Select reference videos from My Creations',
    ]) {
      const picker = screen.getByRole('button', { name })
      expect(picker.textContent).toBe('')
      expect(picker.title).toBe(name)
      expect(picker.className).toContain('compact-icon-btn')
    }

    const audioPicker = screen.getByRole('button', {
      name: 'Select reference audio from My Creations',
    })
    expect(audioPicker.textContent).toBe('')
    expect(audioPicker.disabled).toBe(true)
    expect(audioPicker.title).toBe('Add a reference image or video first')

    const uploadAudio = screen.getByRole('button', { name: 'Add reference audio' })
    expect(uploadAudio.textContent).toBe('')
    expect(uploadAudio.disabled).toBe(true)
    expect(uploadAudio.title).toBe('Add a reference image or video first')

    const dropVideos = screen.getByRole('button', { name: /Drop or upload videos/i })
    expect(dropVideos.className).toContain('compact-drop-btn')
    expect(
      screen.getByText(
        /MP4, WebM, MOV, M4V, MKV or AVI — each video's soundtrack is used automatically/
      )
    ).toBeTruthy()

    const addImages = screen.getByRole('button', { name: 'Add reference images' })
    expect(addImages.className).toContain('compact-add-tile')
    expect(addImages.textContent).toContain('Add')

    addFiles(container, 'image/png,image/jpeg,image/webp', images(1))

    expect(container.querySelectorAll('.compact-thumb')).toHaveLength(1)
    expect(screen.getByText('Picture 1')).toBeTruthy()
    expect(screen.getByTitle('Remove reference image')).toBeTruthy()

    const enabledAudioPicker = screen.getByRole('button', {
      name: 'Select reference audio from My Creations',
    })
    expect(enabledAudioPicker.disabled).toBe(false)
    expect(enabledAudioPicker.title).toBe('Select standalone reference audio from My Creations')
    const enabledUploadAudio = screen.getByRole('button', { name: 'Add reference audio' })
    expect(enabledUploadAudio.disabled).toBe(false)
    expect(enabledUploadAudio.title).toBe('Add standalone reference audio')
  })
})
