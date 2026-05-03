import '@testing-library/jest-dom/vitest'

class ResizeObserverPolyfill {
  observe() {}
  unobserve() {}
  disconnect() {}
}
;(globalThis as { ResizeObserver?: unknown }).ResizeObserver = ResizeObserverPolyfill
