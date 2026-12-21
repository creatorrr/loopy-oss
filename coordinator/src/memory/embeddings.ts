/** One versioned space for selected text, images, audio and video. */
export type Modality = 'image' | 'audio' | 'video';
export type EmbeddingPart =
  { text: string } | { kind: Modality; mimeType: string; data: Uint8Array };
export interface Embedder {
  readonly space: string;
  readonly dimensions: number;
  embed(
    parts: EmbeddingPart[],
    purpose: 'query' | 'document',
    signal: AbortSignal,
  ): Promise<number[]>;
}
export function normalize(values: unknown, dimensions: number): number[] {
  if (
    !Array.isArray(values) ||
    values.length !== dimensions ||
    values.some((v) => typeof v !== 'number' || !Number.isFinite(v))
  )
    throw new Error('Invalid embedding dimensions or values');
  const norm = Math.hypot(...values);
  if (norm < 1e-12) throw new Error('Empty embedding');
  return values.map((v) => v / norm);
}
export class GeminiEmbeddings implements Embedder {
  readonly dimensions = 768;
  readonly space = 'google:gemini-embedding-2:768:retrieval-v1';
  constructor(
    private key: string,
    private transport: typeof fetch = fetch,
  ) {
    if (!key) throw new Error('Embedding credentials unavailable');
  }
  async embed(parts: EmbeddingPart[], purpose: 'query' | 'document', signal: AbortSignal) {
    const textual = parts.every((p) => 'text' in p);
    const contents = parts.map((part) =>
      'text' in part
        ? {
            text: textual
              ? purpose === 'query'
                ? `task: search result | query: ${part.text}`
                : `title: none | text: ${part.text}`
              : part.text,
          }
        : {
            inlineData: {
              mimeType: part.mimeType,
              data: Buffer.from(part.data).toString('base64'),
            },
          },
    );
    const response = await this.transport(
      'https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent',
      {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-goog-api-key': this.key },
        body: JSON.stringify({
          model: 'models/gemini-embedding-2',
          content: { parts: contents },
          outputDimensionality: this.dimensions,
        }),
        signal,
      },
    );
    // Provider error bodies may contain submitted content. Never journal them.
    if (!response.ok) throw new Error(`Embedding provider HTTP ${response.status}`);
    const result = (await response.json()) as any;
    return normalize(result.embedding?.values, this.dimensions);
  }
}
