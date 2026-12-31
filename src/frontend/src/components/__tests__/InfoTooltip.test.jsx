/** InfoTooltip: hover text is also reachable by keyboard and assistive tech. */
import { describe, expect, it, vi } from 'vitest'
import { act, render, screen, fireEvent } from '@testing-library/react'

import InfoTooltip from '../InfoTooltip'

describe('InfoTooltip', () => {
  it('exposes its tooltip text to focus and aria-describedby', () => {
    render(<InfoTooltip text="Helpful detail" />)
    const trigger = screen.getByRole('button', { name: 'More information' })
    const tooltip = document.getElementById(trigger.getAttribute('aria-describedby'))

    expect(trigger.tabIndex).toBe(0)
    expect(tooltip).toBeTruthy()
    expect(tooltip.textContent).toContain('Helpful detail')
    expect(tooltip.style.visibility).toBe('hidden')

    fireEvent.focus(trigger)
    expect(tooltip.style.visibility).toBe('visible')

    fireEvent.keyDown(trigger, { key: 'Escape' })
    expect(tooltip.style.visibility).toBe('hidden')

    fireEvent.focus(trigger)
    fireEvent.blur(trigger)
    expect(tooltip.style.visibility).toBe('hidden')
  })

  it('honors a custom accessible name', () => {
    render(<InfoTooltip text="Limits apply" ariaLabel="Reference limits" />)

    expect(screen.getByRole('button', { name: 'Reference limits' })).toBeTruthy()
  })

  it('keeps the tooltip open on pointer leave while the trigger still has focus', () => {
    render(<InfoTooltip text="Helpful detail" />)
    const trigger = screen.getByRole('button', { name: 'More information' })
    const tooltip = document.getElementById(trigger.getAttribute('aria-describedby'))

    fireEvent.mouseEnter(trigger)
    expect(tooltip.style.visibility).toBe('visible')
    fireEvent.mouseLeave(trigger)
    expect(tooltip.style.visibility).toBe('hidden')

    act(() => trigger.focus())
    expect(tooltip.style.visibility).toBe('visible')
    fireEvent.mouseEnter(trigger)
    fireEvent.mouseLeave(trigger)
    expect(tooltip.style.visibility).toBe('visible')

    act(() => trigger.blur())
    expect(tooltip.style.visibility).toBe('hidden')
  })

  it('is an interactive button that toggles on click and keyboard activation', () => {
    render(<InfoTooltip text="Helpful detail" />)
    const trigger = screen.getByRole('button', { name: 'More information' })
    const tooltip = document.getElementById(trigger.getAttribute('aria-describedby'))

    fireEvent.click(trigger)
    expect(tooltip.style.visibility).toBe('visible')
    fireEvent.click(trigger)
    expect(tooltip.style.visibility).toBe('hidden')

    fireEvent.mouseEnter(trigger)
    expect(tooltip.style.visibility).toBe('visible')
    fireEvent.click(trigger)
    expect(tooltip.style.visibility).toBe('visible')
    fireEvent.click(trigger)
    expect(tooltip.style.visibility).toBe('hidden')

    fireEvent.keyDown(trigger, { key: 'Enter' })
    expect(tooltip.style.visibility).toBe('visible')
    fireEvent.keyDown(trigger, { key: ' ' })
    expect(tooltip.style.visibility).toBe('hidden')
  })

  it('does not forward a tooltip click to a control in the surrounding label', () => {
    render(
      <label>
        <input type="checkbox" />
        <InfoTooltip text="Helpful detail" />
      </label>
    )
    const trigger = screen.getByRole('button', { name: 'More information' })
    const checkbox = screen.getByRole('checkbox')

    const notCancelled = fireEvent.click(trigger)

    expect(checkbox.checked).toBe(false)
    expect(notCancelled).toBe(false)
  })

  it('lets clicks on interactive tooltip children through without toggling', () => {
    const onClick = vi.fn()
    render(
      <InfoTooltip text="Helpful detail">
        <button type="button" onClick={onClick}>
          Open docs
        </button>
      </InfoTooltip>
    )
    const trigger = screen.getByRole('button', { name: 'More information' })
    const tooltip = document.getElementById(trigger.getAttribute('aria-describedby'))

    fireEvent.click(trigger)
    expect(tooltip.style.visibility).toBe('visible')
    const child = screen.getByRole('button', { name: 'Open docs' })

    const notCancelled = fireEvent.click(child)

    expect(onClick).toHaveBeenCalledTimes(1)
    expect(notCancelled).toBe(true)
    expect(tooltip.style.visibility).toBe('visible')
  })

  it('stays open when blur moves focus to a child inside the popup', () => {
    render(
      <InfoTooltip text="Helpful detail">
        <button type="button">Child action</button>
      </InfoTooltip>
    )
    const trigger = screen.getByRole('button', { name: 'More information' })
    const tooltip = document.getElementById(trigger.getAttribute('aria-describedby'))

    fireEvent.click(trigger)
    expect(tooltip.style.visibility).toBe('visible')
    const child = screen.getByRole('button', { name: 'Child action' })

    fireEvent.blur(trigger, { relatedTarget: child })
    expect(tooltip.style.visibility).toBe('visible')

    fireEvent.blur(trigger, { relatedTarget: document.body })
    expect(tooltip.style.visibility).toBe('hidden')
  })
})
