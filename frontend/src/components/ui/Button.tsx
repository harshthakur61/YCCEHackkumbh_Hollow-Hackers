import type { ButtonHTMLAttributes, ReactNode } from 'react';
import { Loader2 } from 'lucide-react';

export type ButtonVariant = 'primary' | 'secondary' | 'danger' | 'warning' | 'ghost';
export type ButtonSize = 'md' | 'lg';

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  pill?: boolean;
  loading?: boolean;
  icon?: ReactNode;
}

export function Button({
  variant = 'primary',
  size = 'md',
  pill = false,
  loading = false,
  icon,
  disabled,
  className = '',
  children,
  type = 'button',
  ...rest
}: ButtonProps) {
  const isDisabled = Boolean(disabled || loading);
  const sizeClass = size === 'lg' ? 'ui-btn--lg' : '';
  const pillClass = pill ? 'ui-btn--pill' : '';
  const classes = ['ui-btn', `ui-btn--${variant}`, sizeClass, pillClass, className]
    .filter(Boolean)
    .join(' ');

  return (
    <button
      type={type}
      className={classes}
      disabled={isDisabled}
      aria-busy={loading || undefined}
      aria-disabled={isDisabled || undefined}
      {...rest}
    >
      {loading ? (
        <Loader2 size={18} className="ui-spin" aria-hidden="true" />
      ) : (
        icon && (
          <span aria-hidden="true" style={{ display: 'inline-flex', alignItems: 'center' }}>
            {icon}
          </span>
        )
      )}
      {children}
    </button>
  );
}
