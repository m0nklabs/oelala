/** Uploads library + upload action in the selection-mode picker (issue #401). */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'

const { listUnifiedMediaMock, uploadUserMediaMock, authRef } = vi.hoisted(() => ({
  listUnifiedMediaMock: vi.fn(),
  uploadUserMediaMock: vi.fn(),
  authRef: { value: { user: { id: 'user-1' }, isAdmin: false } },
}))

vi.mock('../../../api', () => ({
  listUnifiedMedia: listUnifiedMediaMock,
  deleteUserMedia: vi.fn(),
  uploadUserMedia: uploadUserMediaMock,
  apiFetch: vi.fn().mockResolvedValue({ ok: false, json: async () => ({}) }),
}))
vi.mock('../../../contexts/AuthContext', () => ({
  useAuth: () => authRef.value,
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
    authRef.value = { user: { id: 'user-1' }, isAdmin: false }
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
    expect(input.accept).toBe(
      'image/*,.png,.jpg,.jpeg,.webp,.gif,.bmp,.tif,.tiff,.avif,.heic,.heif'
    )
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

  it('delivers a single-select upload immediately through onSelectItem', async () => {
    listUnifiedMediaMock
      .mockResolvedValueOnce(emptyResponse)
      .mockResolvedValueOnce({
        media: [freshItem],
        stats: { videos: 0, images: 1, audio: 0 },
        source_stats: {},
      })
    uploadUserMediaMock.mockResolvedValue({
      success: true,
      filename: 'fresh.png',
      url: '/user/media/images/fresh.png',
    })
    const onSelectItem = vi.fn()
    const { container } = renderPicker({ multiSelect: false, onSelectItem })
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    expect(input.multiple).toBe(false)
    fireEvent.change(input, {
      target: {
        files: [new File(['fresh-bytes'], 'fresh.png', { type: 'image/png' })],
      },
    })

    await waitFor(() => expect(onSelectItem).toHaveBeenCalledTimes(1))
    expect(onSelectItem.mock.calls[0][0].filename).toBe('fresh.png')
    expect(onSelectItem.mock.calls[0][0].url).toBe('/user/media/images/fresh.png')
    expect(listUnifiedMediaMock).toHaveBeenCalledTimes(2)
  })

  it('aggregates progress across a multi-file upload and selects every uploaded file', async () => {
    const firstItem = {
      ...freshItem,
      filename: 'first.png',
      name: 'first.png',
      url: '/user/media/images/first.png',
      mtime: 7,
    }
    const secondItem = {
      ...freshItem,
      filename: 'second.png',
      name: 'second.png',
      url: '/user/media/images/second.png',
      mtime: 8,
    }
    listUnifiedMediaMock
      .mockResolvedValueOnce(emptyResponse)
      .mockResolvedValueOnce({
        media: [firstItem, secondItem],
        stats: { videos: 0, images: 2, audio: 0 },
        source_stats: {},
      })
    const uploads = []
    uploadUserMediaMock.mockImplementation((mediaType, file, onProgress) =>
      new Promise((resolve) => {
        uploads.push({ mediaType, file, onProgress, resolve })
      })
    )

    const { container, onSelectItems } = renderPicker()
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    fireEvent.change(input, {
      target: {
        files: [
          new File(['a'], 'first.png', { type: 'image/png' }),
          new File(['b'], 'second.png', { type: 'image/png' }),
        ],
      },
    })

    await waitFor(() => expect(uploads).toHaveLength(1))
    uploads[0].onProgress(50)
    await waitFor(() => expect(screen.getByText('25%')).toBeTruthy())
    uploads[0].resolve({ success: true, filename: 'first.png' })

    await waitFor(() => expect(uploads).toHaveLength(2))
    expect(uploads[1].mediaType).toBe('images')
    uploads[1].onProgress(50)
    await waitFor(() => expect(screen.getByText('75%')).toBeTruthy())
    uploads[1].resolve({ success: true, filename: 'second.png' })

    await screen.findByText('second.png')
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(2))
    expect(screen.getByText('2 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))
    expect(onSelectItems.mock.calls[0][0].map((item) => item.filename)).toEqual([
      'first.png',
      'second.png',
    ])
  })

  it('refreshes and selects the files that uploaded before a later failure', async () => {
    listUnifiedMediaMock
      .mockResolvedValueOnce(emptyResponse)
      .mockResolvedValueOnce({
        media: [freshItem],
        stats: { videos: 0, images: 1, audio: 0 },
        source_stats: {},
      })
    uploadUserMediaMock
      .mockResolvedValueOnce({ success: true, filename: 'fresh.png' })
      .mockRejectedValueOnce(new Error('Upload failed: 500'))

    const { container, onSelectItems } = renderPicker()
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    fireEvent.change(input, {
      target: {
        files: [
          new File(['a'], 'fresh.png', { type: 'image/png' }),
          new File(['b'], 'second.png', { type: 'image/png' }),
        ],
      },
    })

    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toBe('Upload failed: 500')
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(2))
    await screen.findByText('fresh.png')
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))
    expect(onSelectItems.mock.calls[0][0].map((item) => item.filename)).toEqual([
      'fresh.png',
    ])
  })

  it('accepts backend-classified extensions when the browser reports no MIME type', async () => {
    const heicItem = {
      ...freshItem,
      filename: 'photo.heic',
      name: 'photo.heic',
      url: '/user/media/images/photo.heic',
    }
    listUnifiedMediaMock
      .mockResolvedValueOnce(emptyResponse)
      .mockResolvedValueOnce({
        media: [heicItem],
        stats: { videos: 0, images: 1, audio: 0 },
        source_stats: {},
      })
    uploadUserMediaMock.mockResolvedValue({
      success: true,
      filename: 'photo.heic',
      url: '/user/media/images/photo.heic',
    })

    const { container } = renderPicker()
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    fireEvent.change(input, {
      target: {
        files: [new File(['heic-bytes'], 'photo.heic', { type: '' })],
      },
    })

    await waitFor(() => expect(uploadUserMediaMock).toHaveBeenCalledTimes(1))
    expect(uploadUserMediaMock.mock.calls[0][0]).toBe('images')
    await screen.findByText('photo.heic')
    expect(screen.getByText('1 selected')).toBeTruthy()
  })

  it('selects the new upload in an admin listing, not an older same-named upload', async () => {
    const oldUpload = {
      ...freshItem,
      filename: 'cat.jpg',
      name: 'cat.jpg',
      url: '/admin/user-media/user-1/uploads/cat.jpg',
      mtime: 10,
    }
    const newUpload = {
      ...freshItem,
      filename: 'cat.jpg',
      name: 'cat.jpg',
      url: '/admin/user-media/user-1/images/cat.jpg',
      mtime: 11,
    }
    listUnifiedMediaMock
      .mockResolvedValueOnce(emptyResponse)
      .mockResolvedValueOnce({
        media: [oldUpload, newUpload],
        stats: { videos: 0, images: 2, audio: 0 },
        source_stats: {},
      })
    uploadUserMediaMock.mockResolvedValue({
      success: true,
      filename: 'cat.jpg',
      url: '/user/media/images/cat.jpg',
    })

    const { container, onSelectItems } = renderPicker()
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    fireEvent.change(input, {
      target: {
        files: [new File(['cat'], 'cat.jpg', { type: 'image/jpeg' })],
      },
    })

    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(2))
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))
    expect(onSelectItems).toHaveBeenCalledTimes(1)
    expect(onSelectItems.mock.calls[0][0].map((item) => item.url)).toEqual([
      '/admin/user-media/user-1/images/cat.jpg',
    ])
  })

  it('pre-selects the upload in an admin all-users listing with admin URLs', async () => {
    const adminFreshItem = {
      ...freshItem,
      url: '/admin/user-media/user-1/images/fresh.png',
    }
    listUnifiedMediaMock
      .mockResolvedValueOnce(emptyResponse)
      .mockResolvedValueOnce({
        media: [adminFreshItem],
        stats: { videos: 0, images: 1, audio: 0 },
        source_stats: {},
      })
    uploadUserMediaMock.mockResolvedValue({
      success: true,
      filename: 'fresh.png',
      url: '/user/media/images/fresh.png',
    })

    const { container, onSelectItems } = renderPicker()
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    fireEvent.change(input, {
      target: {
        files: [new File(['fresh-bytes'], 'fresh.png', { type: 'image/png' })],
      },
    })

    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(2))
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))
    expect(onSelectItems).toHaveBeenCalledTimes(1)
    expect(onSelectItems.mock.calls[0][0].map((item) => item.url)).toEqual([
      '/admin/user-media/user-1/images/fresh.png',
    ])
  })

  it('auto-delivers the new upload, not an older same-named upload, in single-select', async () => {
    const oldUpload = {
      ...freshItem,
      filename: 'cat.jpg',
      name: 'cat.jpg',
      url: '/user/media/uploads/cat.jpg',
      mtime: 10,
    }
    const newUpload = {
      ...freshItem,
      filename: 'cat.jpg',
      name: 'cat.jpg',
      url: '/user/media/images/cat.jpg',
      mtime: 11,
    }
    listUnifiedMediaMock
      .mockResolvedValueOnce(emptyResponse)
      .mockResolvedValueOnce({
        media: [oldUpload, newUpload],
        stats: { videos: 0, images: 2, audio: 0 },
        source_stats: {},
      })
    uploadUserMediaMock.mockResolvedValue({
      success: true,
      filename: 'cat.jpg',
      url: '/user/media/images/cat.jpg',
    })
    const onSelectItem = vi.fn()

    const { container } = renderPicker({ multiSelect: false, onSelectItem })
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    fireEvent.change(input, {
      target: {
        files: [new File(['cat'], 'cat.jpg', { type: 'image/jpeg' })],
      },
    })

    await waitFor(() => expect(onSelectItem).toHaveBeenCalledTimes(1))
    expect(onSelectItem.mock.calls[0][0].url).toBe('/user/media/images/cat.jpg')
  })

  it('does not select another user’s same-named file when an admin filters to that user', async () => {
    const otherUserItem = {
      ...freshItem,
      filename: 'cat.jpg',
      name: 'cat.jpg',
      url: '/user/media/images/cat.jpg',
      owner_id: 'user-b',
      mtime: 12,
    }
    listUnifiedMediaMock
      .mockResolvedValueOnce(emptyResponse)
      .mockResolvedValueOnce({
        media: [otherUserItem],
        stats: { videos: 0, images: 1, audio: 0 },
        source_stats: {},
      })
    uploadUserMediaMock.mockResolvedValue({
      success: true,
      filename: 'cat.jpg',
      url: '/user/media/images/cat.jpg',
    })

    const { container } = renderPicker()
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    fireEvent.change(input, {
      target: {
        files: [new File(['cat'], 'cat.jpg', { type: 'image/jpeg' })],
      },
    })

    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(2))
    await screen.findByText('cat.jpg')
    expect(screen.queryByText('1 selected')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Add selected' })).toBeNull()
  })

  it('picks the uploader’s own row in an admin all-users listing, not another user’s', async () => {
    const otherUser = {
      ...freshItem,
      filename: 'cat.jpg',
      name: 'cat.jpg',
      url: '/admin/user-media/user-b/images/cat.jpg',
      owner_id: 'user-b',
      mtime: 12,
    }
    const own = {
      ...freshItem,
      filename: 'cat.jpg',
      name: 'cat.jpg',
      url: '/admin/user-media/user-1/images/cat.jpg',
      owner_id: 'user-1',
      mtime: 11,
    }
    listUnifiedMediaMock
      .mockResolvedValueOnce(emptyResponse)
      .mockResolvedValueOnce({
        media: [otherUser, own],
        stats: { videos: 0, images: 2, audio: 0 },
        source_stats: {},
      })
    uploadUserMediaMock.mockResolvedValue({
      success: true,
      filename: 'cat.jpg',
      url: '/user/media/images/cat.jpg',
    })

    const { container, onSelectItems } = renderPicker()
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    fireEvent.change(input, {
      target: {
        files: [new File(['cat'], 'cat.jpg', { type: 'image/jpeg' })],
      },
    })

    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(2))
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))
    expect(onSelectItems).toHaveBeenCalledTimes(1)
    expect(onSelectItems.mock.calls[0][0].map((item) => item.url)).toEqual([
      '/admin/user-media/user-1/images/cat.jpg',
    ])
  })

  it('maps the prompts gallery filter to type=all when listing media', async () => {
    window.localStorage.setItem('oelala_media_type_filter', 'prompts')
    listUnifiedMediaMock.mockResolvedValue(emptyResponse)

    // No filter prop: the saved gallery filter drives the component state, so the
    // prompts -> all mapping in fetchMedia is what this test exercises.
    render(<MyMediaTool />)

    await waitFor(() =>
      expect(listUnifiedMediaMock).toHaveBeenCalledWith('all', 'all', {})
    )
    expect(screen.getByRole('combobox', { name: 'Media type' }).value).toBe(
      'prompts'
    )
  })

  it('does not report a throwing onSelectItem as an upload failure or call it twice', async () => {
    listUnifiedMediaMock
      .mockResolvedValueOnce(emptyResponse)
      .mockResolvedValueOnce({
        media: [freshItem],
        stats: { videos: 0, images: 1, audio: 0 },
        source_stats: {},
      })
    uploadUserMediaMock.mockResolvedValue({
      success: true,
      filename: 'fresh.png',
      url: '/user/media/images/fresh.png',
    })
    const onSelectItem = vi.fn(() => {
      throw new Error('host rejected')
    })

    const { container } = renderPicker({ multiSelect: false, onSelectItem })
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(1))

    const input = container.querySelector('input[type="file"]')
    fireEvent.change(input, {
      target: {
        files: [new File(['fresh-bytes'], 'fresh.png', { type: 'image/png' })],
      },
    })

    await waitFor(() => expect(onSelectItem).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(listUnifiedMediaMock).toHaveBeenCalledTimes(2))
    await waitFor(() =>
      expect(screen.queryByRole('button', { name: /Uploading/ })).toBeNull()
    )
    expect(screen.queryByRole('alert')).toBeNull()
    expect(onSelectItem).toHaveBeenCalledTimes(1)
    expect(listUnifiedMediaMock).toHaveBeenCalledTimes(2)
  })

  it('disables upload while an admin filters the listing to another user', async () => {
    authRef.value = { user: { id: 'user-1' }, isAdmin: true }
    const { container } = renderPicker()
    await screen.findByText('upload-photo.png')

    const uploadButton = screen.getByRole('button', { name: 'Upload file' })
    expect(uploadButton.disabled).toBe(false)
    fireEvent.click(screen.getByTitle('Toggle Admin Panel'))
    fireEvent.change(screen.getByPlaceholderText('Filter by user...'), {
      target: { value: 'user-b' },
    })

    await waitFor(() => expect(uploadButton.disabled).toBe(true))
    expect(container.querySelector('input[type="file"]').disabled).toBe(true)
    expect(uploadButton.title).toContain('clear the admin filters')

    fireEvent.change(screen.getByPlaceholderText('Filter by user...'), {
      target: { value: '' },
    })
    await waitFor(() => expect(uploadButton.disabled).toBe(false))

    fireEvent.change(screen.getByRole('combobox', { name: 'Admin source filter' }), {
      target: { value: 'generated' },
    })
    await waitFor(() => expect(uploadButton.disabled).toBe(true))
    fireEvent.change(screen.getByRole('combobox', { name: 'Admin source filter' }), {
      target: { value: 'all' },
    })
    await waitFor(() => expect(uploadButton.disabled).toBe(false))

    fireEvent.change(
      screen.getByRole('combobox', { name: 'Admin visibility filter' }),
      { target: { value: 'public' } }
    )
    await waitFor(() => expect(uploadButton.disabled).toBe(true))
    fireEvent.change(
      screen.getByRole('combobox', { name: 'Admin visibility filter' }),
      { target: { value: 'all' } }
    )
    await waitFor(() => expect(uploadButton.disabled).toBe(false))
  })
})
