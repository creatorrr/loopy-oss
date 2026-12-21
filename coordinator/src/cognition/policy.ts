/** Deterministic interaction policy; no model or transport work on admission. */
export type Mode = 'shadow' | 'chord';
export type Source = 'primary' | 'embodied' | 'local_behavior';
export type Grant = {
  version: number;
  allowed_sources: Source[];
  priority: Source[];
  primary_preempts: true;
};

export class InteractionPolicy {
  private version = 0;
  private capabilities = new Set<string>();
  private mode: Mode;
  constructor(mode: Mode) {
    this.mode = mode;
  }
  configure(mode: Mode, capabilities: readonly string[]) {
    this.mode = mode;
    this.capabilities = new Set(capabilities);
  }
  promoted(capability: string) {
    return this.mode === 'chord' && this.capabilities.has(capability);
  }
  grant(): Grant {
    return {
      version: ++this.version,
      allowed_sources: this.promoted('interaction')
        ? ['primary', 'embodied', 'local_behavior']
        : ['primary'],
      priority: ['primary', 'embodied', 'local_behavior'],
      primary_preempts: true,
    };
  }
  snapshot() {
    return {
      mode: this.mode,
      capabilities: [...this.capabilities],
      version: this.version,
      authority: 'Python final admission',
      physical_completion: 'unconfirmed',
    };
  }
}
