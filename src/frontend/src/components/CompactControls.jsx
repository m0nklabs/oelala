import InfoTooltip from './InfoTooltip'

/**
 * Compact parameters pattern for the dashboard tools.
 *
 * Icon-only actions carry an explicit aria-label (never hover info alone) and a
 * title for the pointer tooltip; cards keep a short visible title with the long
 * explanation in an InfoTooltip.
 */

/** Small icon-only button with an explicit accessible label and hover title. */
export function CompactIconButton({
  icon: Icon,
  label,
  tooltip,
  onClick,
  disabled = false,
  active,
  danger = false,
  size = 14,
  className = '',
  ...rest
}) {
  const classes = [
    'compact-icon-btn',
    active ? 'active' : '',
    danger ? 'danger' : '',
    className,
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <button
      {...rest}
      type="button"
      className={classes}
      aria-label={label}
      title={rest.title ?? tooltip ?? label}
      disabled={disabled}
      onClick={onClick}
      aria-pressed={active === undefined ? undefined : active}
    >
      <Icon size={size} aria-hidden="true" />
    </button>
  )
}

/** Dense parameters card: short icon + title, count badge and optional tooltip. */
export function CompactCard({
  icon: Icon,
  title,
  tooltip,
  badge,
  actions,
  children,
  className = '',
  bodyClassName = '',
}) {
  const hasBody = children != null
  const classes = ['grok-card', 'compact-card', className].filter(Boolean).join(' ')

  return (
    <div className={classes}>
      <div
        className={`compact-card-header${hasBody ? '' : ' compact-card-header-only'}`}
      >
        <div className="compact-card-title">
          {Icon && <Icon size={14} aria-hidden="true" />}
          <span>{title}</span>
          {tooltip && (
            <InfoTooltip
              text={tooltip}
              size={12}
              width={250}
              ariaLabel={title ? `${title} help` : undefined}
            />
          )}
        </div>
        {(badge != null || actions) && (
          <div className="compact-card-meta">
            {badge != null && <span className="compact-badge">{badge}</span>}
            {actions}
          </div>
        )}
      </div>
      {hasBody && (
        <div className={['compact-card-body', bodyClassName].filter(Boolean).join(' ')}>
          {children}
        </div>
      )}
    </div>
  )
}

/** Dense field row: short label with optional icon/tooltip and a value slot. */
export function CompactField({
  icon: Icon,
  label,
  htmlFor,
  tooltip,
  value,
  children,
  className = '',
}) {
  const labelContent = (
    <>
      {Icon && <Icon size={12} aria-hidden="true" />}
      <span>{label}</span>
    </>
  )

  return (
    <div className={`compact-field${className ? ` ${className}` : ''}`}>
      <div className="compact-field-head">
        <span className="compact-field-title">
          {htmlFor ? (
            <label htmlFor={htmlFor} className="compact-field-label">
              {labelContent}
            </label>
          ) : (
            <span className="compact-field-label">{labelContent}</span>
          )}
          {tooltip && (
            <InfoTooltip
              text={tooltip}
              size={12}
              width={240}
              ariaLabel={label ? `${label} help` : undefined}
            />
          )}
        </span>
        {value != null && <span className="compact-field-value">{value}</span>}
      </div>
      {children}
    </div>
  )
}
