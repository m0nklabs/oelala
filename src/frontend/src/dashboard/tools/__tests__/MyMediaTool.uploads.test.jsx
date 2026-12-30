/** Uploads library + upload action in the selection-mode picker (issue #401). */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'

const { listUnifiedMediaMock, uploadUserMediaMock } = vi.hoisted(() => ({
  listUnifiedMediaMock: vi.fn(),
  uploadUserMediaMock: vi.fn(),
}))

vi.mock('../../../api', () => ({
  listUnifiedMedia: listUnifiedMediaMock,
  deleteUserMedia: vi.fn(),
  uploadUserMedia: uploadUserMediaMock,
  apiFetch: vi.fn().mockResolvedValue({ ok: false, json: async () => ({}) }),
}))
vi.mock('../../../contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'user-1' }, isAdmin: false }),
}))
vi.mock('../../../components/PublishModal', () => ({ default: () => null }))
vi.mock('../../../components/AutoPlayVideo', () => ({ default: () => null }))
vi.mock('../../../config', () => ({
  BACKEND_BASE: '',
  getMediaUrl: (url) => url,
}))

import MyMediaTool from '../MyMediaTool'

const uploadedItem = {
  filename: 'upload-photo.png',
  name: 'upload-photo.png',
  type: 'image',
  size: 321,
  mtime: 5,
  url: '/user/media/uploads/upload-photo.png',
  source: 'user',
  visibility: 'private',
}

const freshItem = {
  filename: 'fresh.png',
  name: 'fresh.png',
  type: 'image',
  size: 42,
  mtime: 6,
  url: '/user/media/images/fresh.png',
  source: 'user',
  visibility: 'private',
}

const emptyResponse = {
  media: [],
  stats: { videos: 0, images: 0, audio: 0 },
  source_stats: {},
}

class FakeIntersectionObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

const renderPicker = (props = {}) => {
  const onSelectItems = vi.fn()
  const view = render(
    <MyMediaTool
      filter="image"
      selectionMode
      multiSelect
      onSelectItems={onSelectItems}
      {...props}
    />
  )
  return { ...view, onSelectItems }
}

describe('MyMediaTool picker uploads', () => {
  beforeEach(() => {
    globalThis.IntersectionObserver = FakeIntersectionObserver
    window.localStorage.clear()
    listUnifiedMediaMock.mockReset()
    uploadUserMediaMock.mockReset()
    listUnifiedMediaMock.mockResolvedValue({
      media: [uploadedItem],
      stats: { videos: 0, images: 1, audio: 0 },
      source_stats: {},
    })
  })

  it('lists an uploaded library file and delivers it as a reference item', async () => {
    const { container, onSelectItems } = renderPicker()

    await screen.findByText('upload-photo.png')
    expect(listUnifiedMediaMock).toHaveBeenCalledWith('image', 'all', {})

    fireEvent.click(container.querySelector('.thumb-card'))
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))

    expect(onSelectItems).toHaveBeenCalledTimes(1)
    const picked = onSelectItems.mock.calls[0][0]
    expect(picked).toHaveLength(1)
    expect(picked[0].filename).toBe('upload-photo.png')
    expect(picked[0].type).toBe('image')
    expect(picked[0].url).toBe('/user/media/uploads/upload-photo.png')
  })

  it('pins the picker filter to its prop even when another filter was saved', async () => {
    window.localStorage.setItem('oelala_media_type_filter', 'video')
    const { onSelectItems } = renderPicker({ filter: 'audio' })

    await waitFor(() =>
      expect(listUnifiedMediaMock).toHaveBeenCalledWith('audio', 'all', {})
    )
    expect(onSelectItems).not.toHaveBeenCalled()
  })

  it('uploads a picked image to the typed prefix, refreshes and selects it', async () => {
    listUnifiedMediaMock
      .mockResolvedValueOnce(emptyResponse)
      .mockResolvedValueOnce({
        media: [freshItem],
        stats: { videos: 0, images: 1, audio: 0 },
        source_stats: {},
      })

    let resolveUpload
    uploadUserMediaMock.mockImplementation((mediaType, file, onProgress) => {
      onProgress?.(50)
      return new Promise((resolve) => {
        resolveUpload = resolve
      })
    })

    const { container, onSelectItems } = renderPicker()
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    expect(input.accept).toBe('image/png,image/jpeg,image/webp')
    const file = new File(['fresh-bytes'], 'fresh.png', { type: 'image/png' })
    fireEvent.change(input, { target: { files: [file] } })

    await waitFor(() => expect(uploadUserMediaMock).toHaveBeenCalledTimes(1))
    expect(uploadUserMediaMock.mock.calls[0][0]).toBe('images')
    expect(uploadUserMediaMock.mock.calls[0][1]).toBe(file)
    expect(typeof uploadUserMediaMock.mock.calls[0][2]).toBe('function')
    expect(screen.getByText('50%')).toBeTruthy()

    resolveUpload({
      success: true,
      filename: 'fresh.png',
      url: '/user/media/images/fresh.png',
    })

    await screen.findByText('fresh.png')
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(2))
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))

    expect(onSelectItems).toHaveBeenCalledTimes(1)
    expect(onSelectItems.mock.calls[0][0].map((item) => item.filename)).toEqual([
      'fresh.png',
    ])
    expect(screen.queryByRole('button', { name: 'Uploading 50%' })).toBeNull()
  })

  it('shows an error when the upload fails and keeps the list unchanged', async () => {
    listUnifiedMediaMock.mockResolvedValue(emptyResponse)
    uploadUserMediaMock.mockRejectedValue(new Error('Upload failed: 500'))

    const { container } = renderPicker()
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    fireEvent.change(input, {
      target: {
        files: [new File(['x'], 'fresh.png', { type: 'image/png' })],
      },
    })

    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toBe('Upload failed: 500')
    expect(uploadUserMediaMock).toHaveBeenCalledTimes(1)
    expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1)
  })

  it('rejects a file whose kind does not match the picker filter', async () => {
    const { container } = renderPicker()
    await screen.findByText('upload-photo.png')

    const input = container.querySelector('input[type="file"]')
    fireEvent.change(input, {
      target: {
        files: [new File(['x'], 'clip.mp4', { type: 'video/mp4' })],
      },
    })

    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toBe('Only image files can be uploaded here')
    expect(uploadUserMediaMock).not.toHaveBeenCalled()
  })
})
