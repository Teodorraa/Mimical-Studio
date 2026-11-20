export function getRouteParam(value: string | string[] | undefined) {
  if (Array.isArray(value)) {
    return value[0];
  }

  return value;
}

export function parseExerciseQueue(value: string | string[] | undefined) {
  const rawValue = getRouteParam(value);
  if (!rawValue) {
    return [];
  }

  try {
    const parsed = JSON.parse(rawValue);
    if (Array.isArray(parsed)) {
      return parsed
        .map((item) => Number(item))
        .filter((item) => Number.isInteger(item));
    }
  } catch {}

  return rawValue
    .split(',')
    .map((item) => Number(item.trim()))
    .filter((item) => Number.isInteger(item));
}

export function parseQueueIndex(value: string | string[] | undefined) {
  const rawValue = getRouteParam(value);
  if (!rawValue) {
    return -1;
  }

  const parsed = Number.parseInt(rawValue, 10);
  return Number.isInteger(parsed) ? parsed : -1;
}

export function normalizeSignText(value: string | null | undefined) {
  return (value ?? '')
    .trim()
    .toLowerCase()
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ');
}

export function formatSignText(value: string | null | undefined) {
  const normalized = normalizeSignText(value);
  if (!normalized) {
    return 'Unknown sign';
  }

  return normalized.replace(/\b\w/g, (letter) => letter.toUpperCase());
}

export function toNumericValue(value: unknown) {
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : null;
  }

  if (typeof value === 'string') {
    const parsed = Number.parseFloat(value);
    return Number.isFinite(parsed) ? parsed : null;
  }

  return null;
}

export function formatPercent(value: unknown, digits = 0) {
  const numericValue = toNumericValue(value);
  return `${(numericValue ?? 0).toFixed(digits)}%`;
}

export function isAlphabetDetectionError(message: string) {
  const normalized = message.toLowerCase();
  return (
    normalized.includes('no hand detected') ||
    normalized.includes('could not identify the hand sign')
  );
}

export function getAlphabetDetectionWarning(message: string) {
  if (message.toLowerCase().includes('no hand detected')) {
    return 'The photo was taken, but no hand sign was detected. Keep your whole hand inside the frame, use good lighting, and try again.';
  }

  return 'The photo was taken, but the sign could not be recognized. Try again with a clearer handshape, better lighting, or a slightly different angle.';
}
