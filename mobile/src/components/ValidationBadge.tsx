import React from 'react';
import { Badge } from './ui';

export function ValidationBadge({ validated, compact }: { validated?: boolean; compact?: boolean }) {
  if (validated) {
    return <Badge label={compact ? 'Validated' : 'Validated measurement'} tone="success" dot />;
  }
  return <Badge label={compact ? 'Research est.' : 'Unvalidated research estimate'} tone="warn" />;
}
