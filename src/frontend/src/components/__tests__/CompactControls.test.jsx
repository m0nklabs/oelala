/** Compact parameters pattern: icon actions keep accessible names + hover info. */
import { describe, expect, it, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { Image, Trash2 } from 'lucide-react'

import { CompactCard, CompactField, CompactIconButton } from '../CompactControls'

describe('CompactIconButton', () => {
  it('keeps an accessible name and hover title with an icon-only body', () => {
    const onClick = vi.fn()
    render(
      <CompactIconButton
        icon={Trash2}
        label="Remove reference image 1"
        tooltip="Remove reference image"
        danger
        onClick={onClick}
      />
    )
    const button = screen.getByRole('button', { name: 'Remove reference image 1' })

    expect(button.title).toBe('Remove reference image')
    expect(button.textContent).toBe('')
    expect(button.querySelector('svg').getAttribute('aria-hidden')).toBe('true')
    expect(button.className).toContain('compact-icon-btn')
    expect(button.className).toContain('danger')
    expect(button.getAttribute('aria-pressed')).toBeNull()

    fireEvent.click(button)
    expect(onClick).toHaveBeenCalledTimes(1)
  })

  it('falls back to the label as title and exposes pressed/disabled state', () => {
    render(<CompactIconButton icon={Trash2} label="Clear stack" active disabled />)
    const button = screen.getByRole('button', { name: 'Clear stack' })

    expect(button.title).toBe('Clear stack')
    expect(button.getAttribute('aria-pressed')).toBe('true')
    expect(button.disabled).toBe(true)
  })

  it('keeps an explicit off-state toggle distinct from a plain button', () => {
    render(<CompactIconButton icon={Trash2} label="Toggle stack" active={false} />)
    const button = screen.getByRole('button', { name: 'Toggle stack' })

    expect(button.getAttribute('aria-pressed')).toBe('false')
    expect(button.className).not.toContain('active')
  })

  it('resolves a call-site title without letting rest props override button semantics', () => {
    render(
      <CompactIconButton
        icon={Trash2}
        label="Clear stack"
        tooltip="Tooltip prop"
        title="Call-site title"
        type="submit"
        aria-label="Forged label"
      />
    )
    const button = screen.getByRole('button', { name: 'Clear stack' })

    expect(button.title).toBe('Call-site title')
    expect(button.type).toBe('button')
  })
})

describe('CompactCard', () => {
  it('renders title, badge, actions and passes the long info to the tooltip', () => {
    render(
      <CompactCard
        icon={Image}
        title="Reference Images"
        tooltip="Identity, appearance and style references."
        badge="2/9"
        actions={<button type="button">action</button>}
      >
        <p>body</p>
      </CompactCard>
    )

    expect(screen.getByText('Reference Images')).toBeTruthy()
    expect(screen.getByText('2/9')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'action' })).toBeTruthy()
    expect(screen.getByText('body')).toBeTruthy()

    const trigger = screen.getByRole('button', { name: 'Reference Images help' })
    const tooltip = document.getElementById(trigger.getAttribute('aria-describedby'))
    expect(tooltip.textContent).toContain('Identity, appearance and style references.')
  })

  it('omits the body when no children are provided', () => {
    const { container } = render(<CompactCard title="Header only" badge="0/3 files" />)

    expect(container.querySelector('.compact-card-header')).toBeTruthy()
    expect(container.querySelector('.compact-card-header-only')).toBeTruthy()
    expect(container.querySelector('.compact-card-body')).toBeNull()
  })
})

describe('CompactField', () => {
  it('links its label to the control and keeps the tooltip out of the label text', () => {
    render(
      <CompactField label="Seed" htmlFor="seed-input" tooltip="Seed help text" value="42">
        <input id="seed-input" />
      </CompactField>
    )

    const input = screen.getByLabelText('Seed')
    expect(input.id).toBe('seed-input')
    expect(screen.getByText('42')).toBeTruthy()

    const trigger = screen.getByRole('button', { name: 'Seed help' })
    const tooltip = document.getElementById(trigger.getAttribute('aria-describedby'))
    expect(tooltip.textContent).toContain('Seed help text')
  })
})
