import { Flag, type Frame } from './protocol'

/**
 * Low-latency WebCodecs H.264 Annex B decoder for a single stream.
 * Waits for the first IDR keyframe before feeding frames and outputs `ImageBitmap`s.
 */
export class H264FrameDecoder {
  private dec: VideoDecoder | null = null
  private needKey = true
  private configuredW = 0
  private configuredH = 0
  private queue: Array<{ resolve: (b: ImageBitmap) => void; reject: (e: Error) => void }> = []
  private closed = false

  decode(frame: Frame): Promise<ImageBitmap> {
    if (this.closed || typeof VideoDecoder === 'undefined') {
      return Promise.reject(new Error('WebCodecs VideoDecoder unavailable'))
    }
    const isKey = (frame.header.flags & Flag.KEYFRAME) !== 0
    if (this.needKey && !isKey) {
      return Promise.reject(new Error('waiting for H.264 keyframe'))
    }
    const { width, height } = frame.header
    if (!this.dec || this.dec.state === 'closed' || this.configuredW !== width || this.configuredH !== height) {
      if (!isKey) {
        this.needKey = true
        return Promise.reject(new Error('waiting for H.264 keyframe after resize'))
      }
      this.resetDecoder(width, height)
    }
    this.needKey = false
    return new Promise<ImageBitmap>((resolve, reject) => {
      this.queue.push({ resolve, reject })
      try {
        this.dec!.decode(
          new EncodedVideoChunk({
            type: isKey ? 'key' : 'delta',
            timestamp: frame.header.frameSeq * 8_333,
            data: frame.payload,
          }),
        )
      } catch (e) {
        const item = this.queue.pop()
        this.needKey = true
        item?.reject(e instanceof Error ? e : new Error('decode failed'))
      }
    })
  }

  close(): void {
    this.closed = true
    this.rejectAll(new Error('decoder closed'))
    if (this.dec && this.dec.state !== 'closed') {
      try {
        this.dec.close()
      } catch {
        // ignore close errors
      }
    }
    this.dec = null
  }

  private resetDecoder(w: number, h: number): void {
    this.rejectAll(new Error('decoder reset'))
    if (this.dec && this.dec.state !== 'closed') {
      try {
        this.dec.close()
      } catch {
        // ignore
      }
    }
    this.configuredW = w
    this.configuredH = h
    this.dec = new VideoDecoder({
      output: (vf) => {
        const item = this.queue.shift()
        createImageBitmap(vf)
          .then((bmp) => {
            vf.close()
            if (item && !this.closed) item.resolve(bmp)
            else bmp.close()
          })
          .catch((e) => {
            vf.close()
            item?.reject(e instanceof Error ? e : new Error('createImageBitmap failed'))
          })
      },
      error: (err) => {
        this.needKey = true
        this.rejectAll(err instanceof Error ? err : new Error('VideoDecoder error'))
      },
    })
    this.dec.configure({
      codec: 'avc1.42E033',
      optimizeForLatency: true,
      // PyAV produces Annex B start-code NALUs; explicit format is required by Firefox WebCodecs.
      avc: { format: 'annexb' },
    } as VideoDecoderConfig)
  }

  private rejectAll(err: Error): void {
    while (this.queue.length) {
      this.queue.shift()!.reject(err)
    }
  }
}
