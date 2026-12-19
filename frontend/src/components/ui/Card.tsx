import type { HTMLAttributes, ReactNode } from 'react';

export type CardPadding = 'md' | 'lg';
export type CardState = 'default' | 'error' | 'empty' | 'selected';

export interface CardProps extends Omit<HTMLAttributes<HTMLElement>, 'title'> {
  padding?: CardPadding;
  spotlight?: boolean;
  state?: CardState;
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}

export function Card({
  padding = 'lg',
  spotlight = false,
  state = 'default',
  title,
  subtitle,
  actions,
  className = '',
  children,
  ...rest
}: CardProps) {
  const stateClass = state !== 'default' ? `ui-card--${state}` : '';
  const classes = [
    'ui-card',
    `ui-card--${padding}`,
    spotlight ? 'ui-card--spotlight' : '',
    stateClass,
    className,
  ]
    .filter(Boolean)
    .join(' ');

  const hasHeader = Boolean(title || subtitle || actions);

  return (
    <section className={classes} {...rest}>
      {hasHeader && (
        <header className="ui-card__header">
          <div className="ui-card__titles">
            {title && <h2 className="ui-card__title">{title}</h2>}
            {subtitle && <p className="ui-card__subtitle">{subtitle}</p>}
          </div>
          {actions && <div className="ui-card__actions">{actions}</div>}
        </header>
      )}
      <div className="ui-card__body">{children}</div>
    </section>
  );
}
